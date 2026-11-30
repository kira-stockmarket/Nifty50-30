from pathlib import Path
import numpy as np
import pandas as pd

FEAT_PATH = Path("data/features/nifty_features.parquet")
OUT_PATH = Path("data/processed/nifty_dataset.parquet")
EPS = 1e-12


def compute_triple_barrier(
    dates: pd.Series,
    close: pd.Series,
    max_hold: int = 20,
    pt_mult: float = 1.0,
    sl_mult: float = 1.0,
    vol_span: int = 63,
    min_ret: float = 0.005,
) -> pd.DataFrame:
    c = close.to_numpy(dtype=np.float64)
    dt = pd.to_datetime(dates).to_numpy()
    n = len(c)

    daily_vol = close.pct_change().ewm(span=vol_span, adjust=False).std().to_numpy(dtype=np.float64)
    horizon_vol = daily_vol * np.sqrt(max_hold)

    labels = np.full(n, np.nan, dtype=np.float32)
    realized_ret = np.full(n, np.nan, dtype=np.float32)
    hold_days = np.full(n, np.nan, dtype=np.float32)
    t1_idx = np.full(n, -1, dtype=np.int64)
    t1_dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")

    for i in range(n - max_hold):
        sigma = horizon_vol[i]
        if not np.isfinite(sigma) or sigma <= EPS:
            continue

        entry = c[i]
        up_thresh = max(pt_mult * sigma, min_ret)
        dn_thresh = -max(sl_mult * sigma, min_ret)

        path_ret = (c[i + 1 : i + max_hold + 1] / entry) - 1.0
        up_hits = np.flatnonzero(path_ret >= up_thresh)
        dn_hits = np.flatnonzero(path_ret <= dn_thresh)

        first_up = up_hits[0] if len(up_hits) > 0 else max_hold + 1
        first_dn = dn_hits[0] if len(dn_hits) > 0 else max_hold + 1

        if first_up < first_dn and first_up < max_hold:
            offset = first_up + 1
            labels[i] = 1.0
        elif first_dn < first_up and first_dn < max_hold:
            offset = first_dn + 1
            labels[i] = -1.0
        else:
            offset = max_hold
            labels[i] = 0.0

        exit_i = i + offset
        realized_ret[i] = path_ret[offset - 1]
        hold_days[i] = float(offset)
        t1_idx[i] = exit_i
        t1_dates[i] = dt[exit_i]

    concurrency = np.zeros(n + 1, dtype=np.float64)
    valid = t1_idx >= 0
    valid_starts = np.flatnonzero(valid)
    valid_ends = t1_idx[valid]

    np.add.at(concurrency, valid_starts, 1.0)
    np.add.at(concurrency, valid_ends + 1, -1.0)
    concurrency = np.cumsum(concurrency[:-1])

    inv_conc = np.where(concurrency > 0, 1.0 / concurrency, 0.0)
    prefix_inv = np.concatenate([[0.0], np.cumsum(inv_conc)])

    weights = np.full(n, np.nan, dtype=np.float32)
    span_len = (valid_ends - valid_starts + 1).astype(np.float64)
    weights[valid_starts] = (prefix_inv[valid_ends + 1] - prefix_inv[valid_starts]) / span_len

    if np.any(valid):
        weights[valid] /= np.nanmean(weights[valid])

    prefix = f"tb_{max_hold}d"
    return pd.DataFrame(
        {
            f"{prefix}_label": labels,
            f"{prefix}_ret": realized_ret,
            f"{prefix}_hold_days": hold_days,
            f"{prefix}_t1": t1_dates,
            f"{prefix}_weight": weights,
        },
        index=close.index,
    )


def build_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True).copy()
    c = df["close"].astype(np.float64)
    log_c = np.log(c.clip(lower=EPS))
    daily_vol = c.pct_change().ewm(span=63, adjust=False).std()

    tb_20 = compute_triple_barrier(df["date"], c, max_hold=20, pt_mult=1.0, sl_mult=1.0)
    tb_63 = compute_triple_barrier(df["date"], c, max_hold=63, pt_mult=1.0, sl_mult=1.0)

    fwd_df = pd.DataFrame(index=df.index)
    for h in [20, 63]:
        fwd_log_ret = log_c.shift(-h) - log_c
        fwd_df[f"fwd_log_ret_{h}d"] = fwd_log_ret.astype(np.float32)
        fwd_df[f"fwd_vol_adj_ret_{h}d"] = (
            fwd_log_ret / (daily_vol * np.sqrt(h) + EPS)
        ).astype(np.float32)

    return pd.concat([df, tb_20, tb_63, fwd_df], axis=1)


def print_diagnostics(df: pd.DataFrame) -> None:
    for h in [20, 63]:
        col = f"tb_{h}d_label"
        s = df[col].dropna()
        dist = s.value_counts(normalize=True).sort_index() * 100
        avg_hold = df[f"tb_{h}d_hold_days"].dropna().mean()
        print(f"\n--- Nifty {h}-Day Triple Barrier ({len(s):,} labeled rows) ---")
        print(f"Sell (-1): {dist.get(-1.0, 0):.1f}% | Hold (0): {dist.get(0.0, 0):.1f}% | Buy (+1): {dist.get(1.0, 0):.1f}%")
        print(f"Avg holding period: {avg_hold:.1f} trading days")


def main():
    df = pd.read_parquet(FEAT_PATH)
    labeled = build_labels(df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_parquet(OUT_PATH, engine="pyarrow", index=False)
    print(f"Saved labeled Nifty dataset -> {OUT_PATH} | Shape: {labeled.shape}")
    print_diagnostics(labeled)


if __name__ == "__main__":
    main()
