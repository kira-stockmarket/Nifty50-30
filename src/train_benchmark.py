import json
import warnings
from pathlib import Path

import gymnasium as gym
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from gymnasium import spaces
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from stable_baselines3 import PPO
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

DATASET_PATH = Path("data/processed/nifty_dataset.parquet")
SPLITS_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
EPS = 1e-12


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TemporalAttnNet(nn.Module):
    def __init__(self, n_features: int, d_model: int = 64, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv1d(n_features, d_model, kernel_size=3, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2),
            nn.GELU(),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3),  # 0=Sell(-1), 1=Hold(0), 2=Buy(+1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.size(1)
        h = self.input_proj(x.transpose(1, 2))[:, :, :t_len].transpose(1, 2)
        h = self.norm1(h)
        mask = torch.triu(torch.ones(t_len, t_len, device=x.device), diagonal=1).bool()
        attn_out, _ = self.attn(h, h, h, attn_mask=mask)
        h = self.norm2(h + attn_out)
        return self.head(h[:, -1, :])


def make_sequences(X: np.ndarray, seq_len: int = 20) -> np.ndarray:
    padded = np.vstack([np.repeat(X[0:1], seq_len - 1, axis=0), X])
    seqs = np.lib.stride_tricks.sliding_window_view(padded, seq_len, axis=0)
    return np.ascontiguousarray(seqs.transpose(0, 2, 1), dtype=np.float32)


def train_dl_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    seq_len: int = 20,
    epochs: int = 18,
    batch_size: int = 64,
) -> np.ndarray:
    set_seed(SEED)
    seq_tr = make_sequences(X_tr, seq_len)

    X_te_ctx = np.vstack([X_tr[-(seq_len - 1) :], X_te])
    seq_te = make_sequences(X_te_ctx, seq_len)[seq_len - 1 :]

    val_cut = int(len(seq_tr) * 0.85)
    ds_train = TensorDataset(
        torch.tensor(seq_tr[:val_cut], dtype=torch.float32),
        torch.tensor(y_tr[:val_cut], dtype=torch.long),
        torch.tensor(w_tr[:val_cut], dtype=torch.float32),
    )
    loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(seq_tr[val_cut:], dtype=torch.float32, device=DEVICE)
    y_val_t = torch.tensor(y_tr[val_cut:], dtype=torch.long, device=DEVICE)

    model = TemporalAttnNet(n_features=X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(reduction="none")

    best_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(DEVICE), yb.to(DEVICE), wb.to(DEVICE)
            opt.zero_grad()
            loss = (crit(model(xb), yb) * wb).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = nn.functional.cross_entropy(model(X_val_t), y_val_t).item()
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(seq_te, dtype=torch.float32, device=DEVICE))
        return torch.softmax(logits, dim=-1).cpu().numpy()


class NiftyTradingEnv(gym.Env):
    """Discrete actions: 0 -> Short (-1), 1 -> Flat (0), 2 -> Long (+1)."""

    def __init__(self, features: np.ndarray, next_rets: np.ndarray, cost_bps: float = 10.0):
        super().__init__()
        self.features = features.astype(np.float32)
        self.next_rets = next_rets.astype(np.float32)
        self.cost = cost_bps / 10_000.0
        self.n_steps = len(features) - 1

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(features.shape[1] + 1,), dtype=np.float32
        )
        self.pos = 0.0
        self.idx = 0

    def _get_obs(self) -> np.ndarray:
        return np.append(self.features[self.idx], np.float32(self.pos))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx = 0
        self.pos = 0.0
        return self._get_obs(), {}

    def step(self, action: int):
        target_pos = float(action - 1)
        turnover = abs(target_pos - self.pos)
        step_ret = target_pos * self.next_rets[self.idx] - self.cost * turnover

        downside_pen = 0.5 * (min(step_ret, 0.0) ** 2) * 100.0
        reward = float(step_ret * 100.0 - downside_pen)

        self.pos = target_pos
        self.idx += 1
        terminated = self.idx >= self.n_steps
        obs = self._get_obs() if not terminated else np.zeros_like(self._get_obs())
        return obs, reward, terminated, False, {"position": self.pos}


def train_rl_fold(
    X_tr: np.ndarray,
    ret_tr: np.ndarray,
    X_te: np.ndarray,
    ret_te: np.ndarray,
    cost_bps: float = 10.0,
    total_timesteps: int = 35_000,
) -> np.ndarray:
    env_tr = NiftyTradingEnv(X_tr, ret_tr, cost_bps=cost_bps)
    model = PPO(
        "MlpPolicy",
        env_tr,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[64, 64]),
        seed=SEED,
        verbose=0,
        device="cpu",
    )
    model.learn(total_timesteps=total_timesteps)

    positions = np.zeros(len(X_te), dtype=np.float64)
    curr_pos = 0.0
    for i in range(len(X_te)):
        obs = np.append(X_te[i].astype(np.float32), np.float32(curr_pos))
        action, _ = model.predict(obs, deterministic=True)
        curr_pos = float(int(action) - 1)
        positions[i] = curr_pos
    return positions


def probs_to_position(probs: np.ndarray, threshold: float = 0.10) -> np.ndarray:
    edge = probs[:, 2] - probs[:, 0]
    return np.where(edge > threshold, 1.0, np.where(edge < -threshold, -1.0, 0.0))


def evaluate_strategy(dates: pd.Series, daily_ret: pd.Series, positions: pd.Series, cost_bps: float = 10.0) -> dict:
    pos = positions.fillna(0.0).astype(float)
    exec_pos = pos.shift(1).fillna(0.0)
    turnover = pos.diff().abs().fillna(0.0)

    net_ret = exec_pos * daily_ret - (cost_bps / 10_000.0) * turnover
    equity = (1.0 + net_ret).cumprod()

    years = max(len(net_ret) / 252.0, EPS)
    cagr = (equity.iloc[-1] ** (1.0 / years)) - 1.0
    ann_vol = net_ret.std() * np.sqrt(252.0)
    sharpe = (net_ret.mean() * 252.0) / (ann_vol + EPS)

    down_vol = np.sqrt((net_ret.clip(upper=0.0) ** 2).mean()) * np.sqrt(252.0)
    sortino = (net_ret.mean() * 252.0) / (down_vol + EPS)

    drawdown = equity / equity.cummax() - 1.0
    max_dd = drawdown.min()
    calmar = cagr / (abs(max_dd) + EPS)

    active_days = exec_pos != 0
    win_rate = (net_ret[active_days] > 0).mean() if active_days.any() else 0.0
    trades_per_yr = (turnover > 0).sum() / years

    return {
        "CAGR_%": round(cagr * 100, 2),
        "AnnVol_%": round(ann_vol * 100, 2),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "Calmar": round(calmar, 3),
        "MaxDD_%": round(max_dd * 100, 2),
        "WinRate_%": round(win_rate * 100, 2),
        "Trades_Yr": round(trades_per_yr, 1),
        "Exposure_%": round(active_days.mean() * 100, 1),
    }


def run_benchmark(horizon: int = 20, cost_bps: float = 10.0):
    set_seed(SEED)
    df = pd.read_parquet(DATASET_PATH).sort_values("date").reset_index(drop=True)
    df = df.iloc[504:].reset_index(drop=True)
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["daily_ret"] = df["close"].pct_change().fillna(0.0)
    df["next_day_ret"] = df["daily_ret"].shift(-1).fillna(0.0)

    with open(SPLITS_DIR / f"wf_splits_{horizon}d.json") as f:
        folds = json.load(f)

    label_col = f"tb_{horizon}d_label"
    weight_col = f"tb_{horizon}d_weight"

    oos_records = []
    print(f"Benchmarking Nifty 50 ML / DL / RL across {len(folds)} purged folds on {DEVICE} (cost={cost_bps} bps)...\n")

    for fold in folds:
        feats = fold["selected_features"]
        tr_mask = (df["date_str"] >= fold["train_start"]) & (df["date_str"] <= fold["train_end"]) & df[label_col].notna()
        te_mask = (df["date_str"] >= fold["test_start"]) & (df["date_str"] <= fold["test_end"]) & df[label_col].notna()

        tr_df = df.loc[tr_mask]
        te_df = df.loc[te_mask]

        medians = tr_df[feats].median()
        X_tr_raw = tr_df[feats].fillna(medians).to_numpy(dtype=np.float32)
        X_te_raw = te_df[feats].fillna(medians).to_numpy(dtype=np.float32)

        scaler = RobustScaler()
        X_tr_sc = np.clip(scaler.fit_transform(X_tr_raw), -5.0, 5.0)
        X_te_sc = np.clip(scaler.transform(X_te_raw), -5.0, 5.0)

        y_tr = tr_df[label_col].to_numpy(dtype=np.int64) + 1
        w_tr = tr_df[weight_col].fillna(1.0).to_numpy(dtype=np.float32)
        val_cut = int(len(X_tr_raw) * 0.85)

        lin = LogisticRegression(C=0.05, max_iter=500, random_state=SEED)
        lin.fit(X_tr_sc, y_tr, sample_weight=w_tr)
        p_lin = lin.predict_proba(X_te_sc)

        lgbm = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=600,
            learning_rate=0.02, num_leaves=15, max_depth=4, min_child_samples=40,
            subsample=0.75, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=5.0,
            random_state=SEED, verbose=-1,
        )
        lgbm.fit(
            X_tr_raw[:val_cut], y_tr[:val_cut], sample_weight=w_tr[:val_cut],
            eval_set=[(X_tr_raw[val_cut:], y_tr[val_cut:])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p_lgb = lgbm.predict_proba(X_te_raw)

        cat = CatBoostClassifier(
            loss_function="MultiClass", iterations=600, learning_rate=0.03,
            depth=5, l2_leaf_reg=8.0, random_seed=SEED, verbose=False,
        )
        cat.fit(
            X_tr_raw[:val_cut], y_tr[:val_cut], sample_weight=w_tr[:val_cut],
            eval_set=(X_tr_raw[val_cut:], y_tr[val_cut:]),
            early_stopping_rounds=40, verbose=False,
        )
        p_cat = cat.predict_proba(X_te_raw)

        p_dl = train_dl_fold(X_tr_sc, y_tr, w_tr, X_te_sc, seq_len=20, epochs=18)

        pos_rl = train_rl_fold(
            X_tr_sc, tr_df["next_day_ret"].to_numpy(),
            X_te_sc, te_df["next_day_ret"].to_numpy(),
            cost_bps=cost_bps,
        )

        pos_lin = probs_to_position(p_lin, threshold=0.10)
        pos_lgb = probs_to_position(p_lgb, threshold=0.10)
        pos_cat = probs_to_position(p_cat, threshold=0.10)
        pos_dl = probs_to_position(p_dl, threshold=0.10)

        ens_score = (
            (p_lgb[:, 2] - p_lgb[:, 0])
            + (p_cat[:, 2] - p_cat[:, 0])
            + (p_dl[:, 2] - p_dl[:, 0])
            + 0.5 * pos_rl
        ) / 3.5
        pos_ens = np.where(ens_score > 0.12, 1.0, np.where(ens_score < -0.12, -1.0, 0.0))

        oos_records.append(
            pd.DataFrame(
                {
                    "date": te_df["date"].values,
                    "fold_id": fold["fold_id"],
                    "close": te_df["close"].values,
                    "daily_ret": te_df["daily_ret"].values,
                    "pos_buy_hold": 1.0,
                    "pos_linear": pos_lin,
                    "pos_lgbm": pos_lgb,
                    "pos_catboost": pos_cat,
                    "pos_tcn_attn": pos_dl,
                    "pos_ppo_rl": pos_rl,
                    "pos_ensemble": pos_ens,
                    "ens_edge": ens_score,
                }
            )
        )
        print(f"Fold {fold['fold_id']:02d} ({fold['test_start']} -> {fold['test_end']}) complete.")

    oos_df = pd.concat(oos_records, ignore_index=True).sort_values("date").reset_index(drop=True)

    model_cols = {
        "Buy_and_Hold_Nifty50": "pos_buy_hold",
        "Linear_L2_Baseline": "pos_linear",
        "LightGBM": "pos_lgbm",
        "CatBoost": "pos_catboost",
        "DeepLearning_TCN_Attn": "pos_tcn_attn",
        "RL_PPO_CostAware": "pos_ppo_rl",
        "Meta_Ensemble": "pos_ensemble",
    }

    rows = []
    for name, col in model_cols.items():
        metrics = evaluate_strategy(oos_df["date"], oos_df["daily_ret"], oos_df[col], cost_bps=cost_bps)
        metrics["Model"] = name
        rows.append(metrics)

    leaderboard = (
        pd.DataFrame(rows)
        .set_index("Model")
        .sort_values("Sharpe", ascending=False)
        .reset_index()
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lb_path = REPORTS_DIR / f"model_leaderboard_{horizon}d.csv"
    sig_path = REPORTS_DIR / f"oos_signals_{horizon}d.parquet"

    leaderboard.to_csv(lb_path, index=False)
    oos_df.to_parquet(sig_path, engine="pyarrow", index=False)

    print("\n================ NIFTY 50 OOS LEADERBOARD (NET OF COSTS) ================")
    print(leaderboard.to_string(index=False))
    print(f"\nSaved leaderboard -> {lb_path}")
    print(f"Saved OOS signals -> {sig_path}")


if __name__ == "__main__":
    run_benchmark(horizon=20, cost_bps=10.0)
