import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

DATASET_PATH = Path("data/processed/nifty_dataset.parquet")
SPLITS_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
EPS = 1e-12

RAW_META_COLS = {"date", "open", "high", "low", "close", "volume"}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in RAW_META_COLS
        and not c.startswith("tb_")
        and not c.startswith("fwd_")
    ]


def vectorized_spearman_ic(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    y_rank = y.rank(method="average").to_numpy(dtype=np.float64)
    y_centered = y_rank - np.nanmean(y_rank)
    y_norm = np.sqrt(np.nansum(y_centered ** 2)) + EPS

    X_rank = X.rank(method="average").to_numpy(dtype=np.float64)
    X_mean = np.nanmean(X_rank, axis=0, keepdims=True)
    X_centered = np.nan_to_num(X_rank - X_mean, nan=0.0)
    X_norm = np.sqrt(np.sum(X_centered ** 2, axis=0)) + EPS

    ic = (X_centered.T @ np.nan_to_num(y_centered, nan=0.0)) / (X_norm * y_norm)
    return pd.Series(ic, index=X.columns, dtype=np.float64)


class PurgedWalkForwardCV:
    def __init__(self, min_train_years: int = 6, test_years: int = 1, step_years: int = 1):
        self.min_train_years = min_train_years
        self.test_years = test_years
        self.step_years = step_years

    def split(self, df: pd.DataFrame, t1_col: str, label_col: str):
        dates = pd.to_datetime(df["date"])
        t1 = pd.to_datetime(df[t1_col])
        valid_label = df[label_col].notna() & t1.notna()

        min_date = dates[valid_label].min()
        max_date = dates[valid_label].max()

        test_start = min_date + pd.DateOffset(years=self.min_train_years)
        fold_id = 0

        while test_start < max_date:
            test_end = test_start + pd.DateOffset(years=self.test_years)

            # Strict Purge: training row must start AND exit (t1) before test_start
            train_mask = valid_label & (dates < test_start) & (t1 < test_start)
            test_mask = valid_label & (dates >= test_start) & (dates < test_end)

            train_idx = np.flatnonzero(train_mask.to_numpy())
            test_idx = np.flatnonzero(test_mask.to_numpy())

            if len(train_idx) >= 500 and len(test_idx) >= 60:
                yield {
                    "fold_id": fold_id,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                    "train_start": str(dates.iloc[train_idx[0]].date()),
                    "train_end": str(dates.iloc[train_idx[-1]].date()),
                    "test_start": str(dates.iloc[test_idx[0]].date()),
                    "test_end": str(dates.iloc[test_idx[-1]].date()),
                }
                fold_id += 1

            test_start = test_start + pd.DateOffset(years=self.step_years)


class LeakageFreeFeaturePruner:
    def __init__(self, max_nan_frac: float = 0.15, max_corr: float = 0.85, top_k: int = 60):
        self.max_nan_frac = max_nan_frac
        self.max_corr = max_corr
        self.top_k = top_k
        self.selected_features_: list[str] = []
        self.medians_: pd.Series | None = None
        self.train_stats_: pd.DataFrame | None = None

    def fit(self, X_train: pd.DataFrame, y_reg: pd.Series, dates_train: pd.Series):
        nan_frac = X_train.isna().mean()
        stds = X_train.std(skipna=True)
        keep_cols = nan_frac[(nan_frac <= self.max_nan_frac) & (stds > 1e-8)].index.tolist()

        X_clean = X_train[keep_cols].copy()
        self.medians_ = X_clean.median()
        X_clean = X_clean.fillna(self.medians_)

        years = pd.to_datetime(dates_train).dt.year
        yearly_ics = []
        for _, grp_idx in X_clean.groupby(years).groups.items():
            if len(grp_idx) < 40:
                continue
            yearly_ics.append(vectorized_spearman_ic(X_clean.loc[grp_idx], y_reg.loc[grp_idx]))

        ic_matrix = pd.DataFrame(yearly_ics)
        mean_ic = ic_matrix.mean(axis=0)
        std_ic = ic_matrix.std(axis=0) + EPS
        icir = mean_ic / std_ic
        full_ic = vectorized_spearman_ic(X_clean, y_reg)

        stats = pd.DataFrame(
            {
                "mean_yearly_ic": mean_ic,
                "icir": icir,
                "abs_icir": icir.abs(),
                "full_train_ic": full_ic,
                "abs_train_ic": full_ic.abs(),
            }
        ).fillna(0.0)

        corr = X_clean.rank(method="average").corr().fillna(0.0).to_numpy(dtype=np.float64)
        dist = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        dist = 0.5 * (dist + dist.T)

        Z = linkage(squareform(dist, checks=False), method="average")
        stats["cluster_id"] = fcluster(Z, t=1.0 - self.max_corr, criterion="distance")

        cluster_winners = (
            stats.sort_values(["abs_icir", "abs_train_ic"], ascending=False)
            .groupby("cluster_id", as_index=False)
            .head(1)
        )

        top_df = cluster_winners.sort_values(
            ["abs_icir", "abs_train_ic"], ascending=False
        ).head(self.top_k)

        self.selected_features_ = top_df.index.tolist()
        self.train_stats_ = stats
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_features_].fillna(self.medians_[self.selected_features_])


def run_cv_pruning(
    horizon: int = 20,
    min_train_years: int = 6,
    test_years: int = 1,
    max_corr: float = 0.85,
    top_k: int = 60,
):
    df = pd.read_parquet(DATASET_PATH).sort_values("date").reset_index(drop=True)
    df = df.iloc[504:].reset_index(drop=True)

    feat_cols = get_feature_columns(df)
    label_col = f"tb_{horizon}d_label"
    t1_col = f"tb_{horizon}d_t1"
    reg_col = f"fwd_vol_adj_ret_{horizon}d"

    cv = PurgedWalkForwardCV(
        min_train_years=min_train_years,
        test_years=test_years,
        step_years=test_years,
    )

    fold_manifests = []
    audit_records = []

    print(f"Running Purged Walk-Forward Pruning on {len(feat_cols)} Nifty features (horizon={horizon}d)...")

    for fold in cv.split(df, t1_col=t1_col, label_col=label_col):
        tr_idx = fold["train_idx"]
        te_idx = fold["test_idx"]

        pruner = LeakageFreeFeaturePruner(max_corr=max_corr, top_k=top_k)
        pruner.fit(df.loc[tr_idx, feat_cols], df.loc[tr_idx, reg_col], df.loc[tr_idx, "date"])
        selected = pruner.selected_features_

        X_te_pruned = pruner.transform(df.loc[te_idx, feat_cols])
        oos_ic = vectorized_spearman_ic(X_te_pruned, df.loc[te_idx, reg_col])

        fold_manifests.append(
            {
                "fold_id": fold["fold_id"],
                "train_start": fold["train_start"],
                "train_end": fold["train_end"],
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "n_clusters": int(pruner.train_stats_["cluster_id"].nunique()),
                "selected_features": selected,
            }
        )

        for feat in selected:
            row_stat = pruner.train_stats_.loc[feat]
            audit_records.append(
                {
                    "fold_id": fold["fold_id"],
                    "feature": feat,
                    "train_icir": float(row_stat["icir"]),
                    "train_ic": float(row_stat["full_train_ic"]),
                    "oos_ic": float(oos_ic[feat]),
                    "sign_consistent": float(np.sign(row_stat["full_train_ic"]) == np.sign(oos_ic[feat])),
                }
            )

        print(
            f"Fold {fold['fold_id']:02d} | Train: {fold['train_start']}->{fold['train_end']} ({len(tr_idx):,}) "
            f"| Test: {fold['test_start']}->{fold['test_end']} ({len(te_idx):,}) "
            f"| Clusters: {pruner.train_stats_['cluster_id'].nunique()} -> Kept: {len(selected)}"
        )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    splits_path = SPLITS_DIR / f"wf_splits_{horizon}d.json"
    with open(splits_path, "w") as f:
        json.dump(fold_manifests, f, indent=2)

    audit_df = pd.DataFrame(audit_records)
    n_folds = len(fold_manifests)
    leaderboard = (
        audit_df.groupby("feature")
        .agg(
            folds_selected=("fold_id", "count"),
            selection_rate=("fold_id", lambda s: len(s) / max(n_folds, 1)),
            mean_train_icir=("train_icir", "mean"),
            mean_train_ic=("train_ic", "mean"),
            mean_oos_ic=("oos_ic", "mean"),
            sign_consistency=("sign_consistent", "mean"),
        )
        .sort_values(["selection_rate", "mean_oos_ic"], ascending=[False, False])
        .reset_index()
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"feature_stability_{horizon}d.csv"
    leaderboard.to_csv(report_path, index=False)

    print(f"\nSaved purged fold manifest -> {splits_path} ({n_folds} folds)")
    print(f"Saved feature audit report -> {report_path}")
    print("\nTop 15 Most Consistent Nifty Features:")
    print(leaderboard.head(15).to_string(index=False))


if __name__ == "__main__":
    run_cv_pruning(horizon=20, min_train_years=6, test_years=1, max_corr=0.85, top_k=60)
