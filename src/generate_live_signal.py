import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.preprocessing import RobustScaler

# Ensure sibling imports work regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_and_pruning import LeakageFreeFeaturePruner, get_feature_columns
from train_benchmark import SEED, set_seed, train_dl_fold, train_rl_fold

warnings.filterwarnings("ignore")

DATASET_PATH = Path("data/processed/nifty_dataset.parquet")
SIGNALS_DIR = Path("signals")
HISTORY_PATH = SIGNALS_DIR / "signal_history.parquet"
LATEST_JSON = SIGNALS_DIR / "latest_signal.json"
LATEST_MD = SIGNALS_DIR / "LATEST_SIGNAL.md"


def compute_vol_targeted_weight(
    edge: float,
    realized_vol: float,
    vol_ratio: float,
    target_vol: float = 0.15,
    vol_floor: float = 0.08,
    deadzone: float = 0.12,
    max_weight: float = 1.0,
    allow_shorts: bool = True,
) -> tuple[str, float]:
    if abs(edge) < deadzone:
        return "HOLD / FLAT", 0.0

    conviction = np.sign(edge) * min((abs(edge) - deadzone) / (0.50 - deadzone), 1.0)
    if not allow_shorts and conviction < 0:
        return "HOLD / FLAT", 0.0

    vol_scalar = target_vol / max(realized_vol, vol_floor)
    raw_weight = conviction * vol_scalar

    # Stress circuit-breaker: halve exposure if 21d vol exceeds 1.8x 252d vol
    if np.isfinite(vol_ratio) and vol_ratio > 1.8:
        raw_weight *= 0.5

    min_w = -max_weight if allow_shorts else 0.0
    weight = float(np.clip(raw_weight, min_w, max_weight))
    signal_label = "BUY" if weight > 0 else ("SELL" if weight < 0 else "HOLD / FLAT")
    return signal_label, round(weight, 4)


def generate_live_signal(
    horizon: int = 20,
    target_vol: float = 0.15,
    allow_shorts: bool = True,
    rebalance_buffer: float = 0.10,
    include_rl: bool = False,
) -> dict:
    set_seed(SEED)
    df = pd.read_parquet(DATASET_PATH).sort_values("date").reset_index(drop=True)
    df = df.iloc[504:].reset_index(drop=True)

    df["daily_ret"] = df["close"].pct_change().fillna(0.0)
    df["next_day_ret"] = df["daily_ret"].shift(-1).fillna(0.0)

    feat_cols = get_feature_columns(df)
    label_col = f"tb_{horizon}d_label"
    t1_col = f"tb_{horizon}d_t1"
    weight_col = f"tb_{horizon}d_weight"
    reg_col = f"fwd_vol_adj_ret_{horizon}d"

    live_row = df.iloc[[-1]]
    live_date = pd.to_datetime(live_row["date"].iloc[0])

    tr_mask = df[label_col].notna() & (pd.to_datetime(df[t1_col]) < live_date)
    tr_df = df.loc[tr_mask].copy()

    pruner = LeakageFreeFeaturePruner(max_corr=0.85, top_k=60)
    pruner.fit(tr_df[feat_cols], tr_df[reg_col], tr_df["date"])
    selected = pruner.selected_features_

    medians = tr_df[selected].median()
    X_tr_raw = tr_df[selected].fillna(medians).to_numpy(dtype=np.float32)
    X_live_raw = live_row[selected].fillna(medians).to_numpy(dtype=np.float32)

    scaler = RobustScaler()
    X_tr_sc = np.clip(scaler.fit_transform(X_tr_raw), -5.0, 5.0)

    recent_ctx_raw = df.iloc[-20:][selected].fillna(medians).to_numpy(dtype=np.float32)
    recent_ctx_sc = np.clip(scaler.transform(recent_ctx_raw), -5.0, 5.0)

    y_tr = tr_df[label_col].to_numpy(dtype=np.int64) + 1
    w_tr = tr_df[weight_col].fillna(1.0).to_numpy(dtype=np.float32)
    val_cut = int(len(X_tr_raw) * 0.88)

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
    p_lgb = lgbm.predict_proba(X_live_raw)[0]

    cat = CatBoostClassifier(
        loss_function="MultiClass", iterations=600, learning_rate=0.03,
        depth=5, l2_leaf_reg=8.0, random_seed=SEED, verbose=False,
    )
    cat.fit(
        X_tr_raw[:val_cut], y_tr[:val_cut], sample_weight=w_tr[:val_cut],
        eval_set=(X_tr_raw[val_cut:], y_tr[val_cut:]),
        early_stopping_rounds=40, verbose=False,
    )
    p_cat = cat.predict_proba(X_live_raw)[0]

    p_dl = train_dl_fold(X_tr_sc, y_tr, w_tr, recent_ctx_sc, seq_len=20, epochs=18)[-1]

    rl_pos = None
    if include_rl:
        rl_seq = train_rl_fold(
            X_tr_sc, tr_df["next_day_ret"].to_numpy(),
            recent_ctx_sc, df.iloc[-20:]["next_day_ret"].to_numpy(),
            cost_bps=10.0, total_timesteps=25_000,
        )
        rl_pos = float(rl_seq[-1])

    edge_lgb = float(p_lgb[2] - p_lgb[0])
    edge_cat = float(p_cat[2] - p_cat[0])
    edge_dl = float(p_dl[2] - p_dl[0])

    if rl_pos is not None:
        ens_edge = (edge_lgb + edge_cat + edge_dl + 0.5 * rl_pos) / 3.5
    else:
        ens_edge = (edge_lgb + edge_cat + edge_dl) / 3.0

    realized_vol = float(live_row["vol_yang_zhang_21"].iloc[0])
    if not np.isfinite(realized_vol) or realized_vol <= 0:
        realized_vol = float(live_row["vol_cc_21"].iloc[0])
    vol_ratio = float(live_row["vol_term_ratio_21_252"].iloc[0])

    signal_label, target_weight = compute_vol_targeted_weight(
        edge=ens_edge,
        realized_vol=realized_vol,
        vol_ratio=vol_ratio,
        target_vol=target_vol,
        allow_shorts=allow_shorts,
    )

    prev_weight = 0.0
    if HISTORY_PATH.exists():
        hist_df = pd.read_parquet(HISTORY_PATH)
        prior = hist_df[pd.to_datetime(hist_df["as_of_date"]) < live_date]
        if not prior.empty:
            prev_weight = float(prior.iloc[-1]["target_weight"])

    delta_w = target_weight - prev_weight
    action_required = abs(delta_w) >= rebalance_buffer
    final_weight = target_weight if action_required else prev_weight

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "as_of_date": live_date.strftime("%Y-%m-%d"),
        "nifty50_close": round(float(live_row["close"].iloc[0]), 2),
        "horizon_days": horizon,
        "signal": signal_label,
        "action": "REBALANCE" if action_required else "KEEP_CURRENT",
        "target_weight": final_weight,
        "raw_model_weight": target_weight,
        "prev_weight": prev_weight,
        "ensemble_edge": round(ens_edge, 4),
        "model_edges": {
            "lightgbm": round(edge_lgb, 4),
            "catboost": round(edge_cat, 4),
            "tcn_attention": round(edge_dl, 4),
            "ppo_rl": rl_pos,
        },
        "risk_metrics": {
            "realized_vol_21d_pct": round(realized_vol * 100, 2),
            "target_vol_pct": round(target_vol * 100, 2),
            "vol_regime_ratio_21_252": round(vol_ratio, 3),
            "stress_breaker_active": bool(np.isfinite(vol_ratio) and vol_ratio > 1.8),
        },
        "train_rows": int(len(tr_df)),
        "selected_features_count": len(selected),
    }

    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LATEST_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    row_record = pd.DataFrame([{
        "as_of_date": payload["as_of_date"],
        "nifty50_close": payload["nifty50_close"],
        "signal": payload["signal"],
        "action": payload["action"],
        "target_weight": payload["target_weight"],
        "ensemble_edge": payload["ensemble_edge"],
        "realized_vol_21d_pct": payload["risk_metrics"]["realized_vol_21d_pct"],
    }])
    if HISTORY_PATH.exists():
        hist_df = pd.read_parquet(HISTORY_PATH)
        hist_df = pd.concat([hist_df, row_record], ignore_index=True)
        hist_df = hist_df.drop_duplicates(subset=["as_of_date"], keep="last").sort_values("as_of_date")
    else:
        hist_df = row_record
    hist_df.to_parquet(HISTORY_PATH, engine="pyarrow", index=False)

    md = (
        f"## Nifty 50 Algo Live Signal — {payload['as_of_date']}\n\n"
        f"| Metric | Value |\n| :--- | :--- |\n"
        f"| **Nifty 50 Close** | `{payload['nifty50_close']:,.2f}` |\n"
        f"| **Signal** | **{payload['signal']}** |\n"
        f"| **Action** | `{payload['action']}` (Prev: `{prev_weight:+.0%}` -> New: `{final_weight:+.0%}`) |\n"
        f"| **Ensemble Edge** | `{payload['ensemble_edge']:+.4f}` |\n"
        f"| **21d Realized Vol** | `{payload['risk_metrics']['realized_vol_21d_pct']}%` (Target: `{payload['risk_metrics']['target_vol_pct']}%`) |\n"
        f"| **Stress Breaker** | `{payload['risk_metrics']['stress_breaker_active']}` |\n\n"
        f"**Model Breakdown:** LightGBM `{edge_lgb:+.3f}` | CatBoost `{edge_cat:+.3f}` | TCN-Attn `{edge_dl:+.3f}`"
        + (f" | PPO `{rl_pos:+.1f}`" if rl_pos is not None else "")
        + "\n"
    )
    LATEST_MD.write_text(md, encoding="utf-8")
    print(md)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--target-vol", type=float, default=0.15)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--include-rl", action="store_true")
    args = parser.parse_args()

    generate_live_signal(
        horizon=args.horizon,
        target_vol=args.target_vol,
        allow_shorts=not args.long_only,
        include_rl=args.include_rl,
    )
