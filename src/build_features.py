from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

RAW_PATH = Path("data/raw/nifty_daily.parquet")
OUT_PATH = Path("data/features/nifty_features.parquet")
EPS = 1e-12


def _pad_front(arr: np.ndarray, total_len: int) -> np.ndarray:
    out = np.full(total_len, np.nan, dtype=np.float64)
    out[total_len - len(arr) :] = arr
    return out


def wma(series: pd.Series, w: int) -> pd.Series:
    weights = np.arange(1, w + 1, dtype=np.float64)
    vals = series.to_numpy(dtype=np.float64)
    win = sliding_window_view(vals, w)
    res = np.dot(win, weights) / weights.sum()
    return pd.Series(_pad_front(res, len(vals)), index=series.index)


def hma(series: pd.Series, w: int) -> pd.Series:
    half = max(int(w / 2), 2)
    sqrt_w = max(int(np.sqrt(w)), 2)
    return wma(2 * wma(series, half) - wma(series, w), sqrt_w)


def kama(series: pd.Series, w: int, fast: int = 2, slow: int = 30) -> pd.Series:
    vals = series.to_numpy(dtype=np.float64)
    n = len(vals)
    out = np.full(n, np.nan, dtype=np.float64)
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    if n <= w:
        return pd.Series(out, index=series.index)
    out[w - 1] = vals[w - 1]
    abs_diff = np.abs(np.diff(vals, prepend=vals[0]))
    for i in range(w, n):
        change = abs(vals[i] - vals[i - w])
        vol = abs_diff[i - w + 1 : i + 1].sum()
        er = change / (vol + EPS)
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[i] = out[i - 1] + sc * (vals[i] - out[i - 1])
    return pd.Series(out, index=series.index)


def frac_diff_ffd(series: pd.Series, d: float, thresh: float = 1e-4) -> pd.Series:
    """Fixed-width window fractional differentiation (Lopez de Prado)."""
    weights = [1.0]
    k = 1
    while True:
        w_k = -weights[-1] * (d - k + 1) / k
        if abs(w_k) < thresh or k >= 500:
            break
        weights.append(w_k)
        k += 1
    w = np.array(weights, dtype=np.float64)
    vals = series.to_numpy(dtype=np.float64)
    if len(vals) < len(w):
        return pd.Series(np.nan, index=series.index)
    conv = np.convolve(vals, w, mode="valid")
    return pd.Series(_pad_front(conv, len(vals)), index=series.index)


def rolling_linreg(vals: np.ndarray, w: int):
    n = len(vals)
    x = np.arange(w, dtype=np.float64)
    xc = x - x.mean()
    ss_x = np.sum(xc ** 2)

    win = sliding_window_view(vals, w)
    ym = win.mean(axis=1, keepdims=True)
    yc = win - ym
    cov_xy = np.sum(yc * xc, axis=1)
    ss_y = np.sum(yc ** 2, axis=1)

    slope = cov_xy / ss_x
    r2 = np.where(ss_y > EPS, (cov_xy ** 2) / (ss_x * ss_y + EPS), 0.0)
    y_hat_last = ym[:, 0] + slope * xc[-1]
    sse = np.maximum(ss_y - (cov_xy ** 2) / ss_x, 0.0)
    resid_std = np.sqrt(sse / max(w - 2, 1))
    resid_z = (win[:, -1] - y_hat_last) / (resid_std + EPS)

    return _pad_front(slope, n), _pad_front(r2, n), _pad_front(resid_z, n)


def rolling_pct_rank(vals: np.ndarray, w: int) -> np.ndarray:
    win = sliding_window_view(vals, w)
    ranks = np.mean(win <= win[:, -1:], axis=1)
    return _pad_front(ranks, len(vals))


def rolling_cvar(vals: np.ndarray, w: int, q: float = 5.0) -> np.ndarray:
    win = sliding_window_view(vals, w)
    cutoff = np.nanpercentile(win, q, axis=1, keepdims=True)
    tail = np.where(win <= cutoff, win, np.nan)
    res = np.nanmean(tail, axis=1)
    return _pad_front(res, len(vals))


def rolling_hurst_proxy(vals: np.ndarray, w: int) -> np.ndarray:
    win = sliding_window_view(vals, w)
    mean_w = np.nanmean(win, axis=1, keepdims=True)
    cum_dev = np.cumsum(np.nan_to_num(win - mean_w, nan=0.0), axis=1)
    r = np.max(cum_dev, axis=1) - np.min(cum_dev, axis=1)
    s = np.nanstd(win, axis=1) + EPS
    hurst = np.log(np.maximum(r / s, EPS)) / np.log(w)
    return _pad_front(hurst, len(vals))


def rolling_days_since_extreme(vals: np.ndarray, w: int, mode: str = "high") -> np.ndarray:
    win = sliding_window_view(vals, w)
    idx = np.argmax(win, axis=1) if mode == "high" else np.argmin(win, axis=1)
    days = (w - 1 - idx) / float(w)
    return _pad_front(days, len(vals))


def compute_rsi(close: pd.Series, w: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / w, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / w, adjust=False).mean()
    rs = gain / (loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, tr: pd.Series, w: int):
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    atr_w = tr.ewm(alpha=1.0 / w, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=close.index).ewm(alpha=1.0 / w, adjust=False).mean() / (atr_w + EPS)
    minus_di = 100.0 * pd.Series(minus_dm, index=close.index).ewm(alpha=1.0 / w, adjust=False).mean() / (atr_w + EPS)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPS)
    adx = dx.ewm(alpha=1.0 / w, adjust=False).mean()
    return adx, plus_di, minus_di


def build_features(df: pd.DataFrame):
    df = df.sort_values("date").reset_index(drop=True).copy()
    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    c = df["close"].astype(np.float64)
    prev_c = c.shift(1)

    log_c = np.log(c.clip(lower=EPS))
    ret1 = log_c.diff()
    ret1_np = ret1.to_numpy(dtype=np.float64)
    c_np = c.to_numpy(dtype=np.float64)
    h_np = h.to_numpy(dtype=np.float64)
    l_np = l.to_numpy(dtype=np.float64)
    log_c_np = log_c.to_numpy(dtype=np.float64)

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    feats: dict[str, pd.Series | np.ndarray] = {}

    # 1. MULTI-HORIZON RETURNS, LAGS & MOMENTUM (70 features)
    for w in [1, 2, 3, 5, 7, 10, 14, 21, 42, 63, 126, 252, 504]:
        feats[f"ret_simple_{w}"] = c.pct_change(w)
        feats[f"ret_log_{w}"] = log_c.diff(w)

    for lag in range(1, 21):
        feats[f"ret_lag_{lag}"] = ret1.shift(lag)

    for w in [5, 10, 21, 63, 126, 252]:
        r_w = log_c.diff(w)
        feats[f"mom_accel_{w}"] = r_w - r_w.shift(w)

    for w in [10, 21, 42, 63, 126, 252]:
        feats[f"sharpe_proxy_{w}"] = ret1.rolling(w).mean() / (ret1.rolling(w).std() + EPS)

    neg_ret = ret1.clip(upper=0.0)
    for w in [21, 63, 126, 252]:
        down_std = np.sqrt((neg_ret ** 2).rolling(w).mean())
        feats[f"sortino_proxy_{w}"] = ret1.rolling(w).mean() / (down_std + EPS)

    ret_intraday = np.log((c / (o + EPS)).clip(lower=EPS))
    ret_overnight = np.log((o / (prev_c + EPS)).clip(lower=EPS))
    feats["ret_intraday"] = ret_intraday
    feats["ret_overnight"] = ret_overnight
    for w in [5, 21, 63]:
        feats[f"ret_intraday_sum_{w}"] = ret_intraday.rolling(w).sum()
        feats[f"ret_overnight_sum_{w}"] = ret_overnight.rolling(w).sum()

    # 2. MOVING AVERAGES, ADAPTIVE FILTERS & CROSSES (78 features)
    ma_windows = [5, 10, 20, 50, 100, 200, 300]
    smas, emas = {}, {}
    for w in ma_windows:
        smas[w] = c.rolling(w).mean()
        emas[w] = c.ewm(span=w, adjust=False).mean()
        feats[f"close_to_sma_{w}"] = c / (smas[w] + EPS) - 1.0
        feats[f"close_to_ema_{w}"] = c / (emas[w] + EPS) - 1.0
        feats[f"sma_slope_{w}"] = smas[w].pct_change(5)
        feats[f"ema_slope_{w}"] = emas[w].pct_change(5)

    for w in [10, 20, 50, 100]:
        feats[f"close_to_wma_{w}"] = c / (wma(c, w) + EPS) - 1.0
        feats[f"close_to_hma_{w}"] = c / (hma(c, w) + EPS) - 1.0

    for w in [10, 20, 50]:
        e1 = c.ewm(span=w, adjust=False).mean()
        e2 = e1.ewm(span=w, adjust=False).mean()
        e3 = e2.ewm(span=w, adjust=False).mean()
        dema = 2 * e1 - e2
        tema = 3 * e1 - 3 * e2 + e3
        feats[f"close_to_dema_{w}"] = c / (dema + EPS) - 1.0
        feats[f"close_to_tema_{w}"] = c / (tema + EPS) - 1.0
        feats[f"close_to_kama_{w}"] = c / (kama(c, w) + EPS) - 1.0

    ma_pairs = [
        (5, 20), (5, 50), (10, 20), (10, 50), (10, 100),
        (20, 50), (20, 100), (20, 200), (50, 100), (50, 200),
        (100, 200), (50, 300), (200, 300),
    ]
    for fast_w, slow_w in ma_pairs:
        feats[f"sma_cross_{fast_w}_{slow_w}"] = smas[fast_w] / (smas[slow_w] + EPS) - 1.0
        feats[f"ema_cross_{fast_w}_{slow_w}"] = emas[fast_w] / (emas[slow_w] + EPS) - 1.0

    ma_stack = pd.concat([smas[w] for w in ma_windows], axis=1)
    feats["ma_ribbon_std"] = ma_stack.std(axis=1) / (c + EPS)
    feats["ma_ribbon_range"] = (ma_stack.max(axis=1) - ma_stack.min(axis=1)) / (c + EPS)
    bull_pairs = sum((smas[ma_windows[i]] > smas[ma_windows[i + 1]]).astype(float) for i in range(len(ma_windows) - 1))
    feats["ma_bull_alignment"] = bull_pairs / (len(ma_windows) - 1)
    feats["above_sma200_frac_63"] = (c > smas[200]).astype(float).rolling(63).mean()
    feats["above_sma200_frac_252"] = (c > smas[200]).astype(float).rolling(252).mean()
    feats["sma20_above_50_frac_63"] = (smas[20] > smas[50]).astype(float).rolling(63).mean()
    feats["sma50_above_200_frac_126"] = (smas[50] > smas[200]).astype(float).rolling(126).mean()

    # 3. VOLATILITY ESTIMATORS & REGIMES (76 features)
    log_hl = np.log((h / (l + EPS)).clip(lower=1.0))
    log_co = np.log((c / (o + EPS)).clip(lower=EPS))
    log_ho = np.log((h / (o + EPS)).clip(lower=EPS))
    log_lo = np.log((l / (o + EPS)).clip(lower=EPS))
    log_hc = np.log((h / (c + EPS)).clip(lower=EPS))
    log_lc = np.log((l / (c + EPS)).clip(lower=EPS))

    rs_daily = log_ho * log_hc + log_lo * log_lc
    gk_daily = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)

    vol_windows = [5, 10, 21, 42, 63, 126, 252]
    vol_cc = {}
    for w in vol_windows:
        vol_cc[w] = ret1.rolling(w).std() * np.sqrt(252)
        vol_pk = np.sqrt((log_hl ** 2).rolling(w).mean() / (4.0 * np.log(2.0))) * np.sqrt(252)
        vol_gk = np.sqrt(gk_daily.rolling(w).mean().clip(lower=0.0)) * np.sqrt(252)
        vol_rs = np.sqrt(rs_daily.rolling(w).mean().clip(lower=0.0)) * np.sqrt(252)

        k_yz = 0.34 / (1.34 + (w + 1.0) / max(w - 1.0, 1.0))
        yz_var = (
            ret_overnight.rolling(w).var()
            + k_yz * ret_intraday.rolling(w).var()
            + (1.0 - k_yz) * rs_daily.rolling(w).mean().clip(lower=0.0)
        )
        vol_yz = np.sqrt(yz_var.clip(lower=0.0)) * np.sqrt(252)

        feats[f"vol_cc_{w}"] = vol_cc[w]
        feats[f"vol_parkinson_{w}"] = vol_pk
        feats[f"vol_garman_klass_{w}"] = vol_gk
        feats[f"vol_rogers_satchell_{w}"] = vol_rs
        feats[f"vol_yang_zhang_{w}"] = vol_yz

    for a, b in [(5, 21), (5, 63), (10, 21), (10, 63), (21, 63), (21, 126), (21, 252), (63, 252)]:
        feats[f"vol_term_ratio_{a}_{b}"] = vol_cc[a] / (vol_cc[b] + EPS)

    for w in [21, 63, 126, 252]:
        feats[f"vol_of_vol_{w}"] = vol_cc[21].rolling(w).std()
    for w in [63, 126, 252]:
        feats[f"vol_zscore_{w}"] = (vol_cc[21] - vol_cc[21].rolling(w).mean()) / (vol_cc[21].rolling(w).std() + EPS)

    atrs = {}
    for w in [7, 14, 21, 50, 100]:
        atrs[w] = tr.ewm(alpha=1.0 / w, adjust=False).mean()
        feats[f"atr_pct_{w}"] = atrs[w] / (c + EPS)
    feats["atr_ratio_7_50"] = atrs[7] / (atrs[50] + EPS)
    feats["atr_ratio_14_100"] = atrs[14] / (atrs[100] + EPS)

    pos_ret = ret1.clip(lower=0.0)
    for w in [21, 63, 126, 252]:
        d_vol = np.sqrt((neg_ret ** 2).rolling(w).mean()) * np.sqrt(252)
        u_vol = np.sqrt((pos_ret ** 2).rolling(w).mean()) * np.sqrt(252)
        feats[f"downside_vol_{w}"] = d_vol
        feats[f"upside_vol_{w}"] = u_vol
        feats[f"vol_asym_{w}"] = (u_vol - d_vol) / (u_vol + d_vol + EPS)

    for w in [21, 63, 126]:
        feats[f"pk_to_cc_{w}"] = feats[f"vol_parkinson_{w}"] / (vol_cc[w] + EPS)
        feats[f"gk_to_cc_{w}"] = feats[f"vol_garman_klass_{w}"] / (vol_cc[w] + EPS)
    feats["vol_21_pct_rank_252"] = rolling_pct_rank(vol_cc[21].to_numpy(dtype=np.float64), 252)

    # 4. STATISTICAL MOMENTS & TAIL RISK (66 features)
    for w in [21, 63, 126, 252]:
        feats[f"ret_skew_{w}"] = ret1.rolling(w).skew()
        feats[f"ret_kurt_{w}"] = ret1.rolling(w).kurt()
        feats[f"ret_zscore_{w}"] = (ret1 - ret1.rolling(w).mean()) / (ret1.rolling(w).std() + EPS)
        feats[f"ret_pct_rank_{w}"] = rolling_pct_rank(ret1_np, w)

        q05 = ret1.rolling(w).quantile(0.05)
        q01 = ret1.rolling(w).quantile(0.01)
        q95 = ret1.rolling(w).quantile(0.95)
        feats[f"var_5_{w}"] = q05
        feats[f"var_1_{w}"] = q01
        feats[f"cvar_5_{w}"] = rolling_cvar(ret1_np, w, 5.0)
        feats[f"tail_ratio_{w}"] = q95 / (q05.abs() + EPS)
        feats[f"gain_to_pain_{w}"] = ret1.rolling(w).sum() / (neg_ret.abs().rolling(w).sum() + EPS)
        feats[f"avg_up_to_down_{w}"] = pos_ret.rolling(w).mean() / (neg_ret.abs().rolling(w).mean() + EPS)
        feats[f"mad_ret_{w}"] = (ret1 - ret1.rolling(w).mean()).abs().rolling(w).mean()

    for w in [21, 63, 252]:
        feats[f"iqr_ret_{w}"] = ret1.rolling(w).quantile(0.75) - ret1.rolling(w).quantile(0.25)

    for w in [10, 21, 42, 63, 126, 252, 504]:
        feats[f"close_zscore_{w}"] = (c - c.rolling(w).mean()) / (c.rolling(w).std() + EPS)
    for w in [21, 63, 126, 252, 504]:
        feats[f"close_pct_rank_{w}"] = rolling_pct_rank(c_np, w)
    for w in [5, 10, 21, 42, 63, 126, 252]:
        feats[f"win_rate_{w}"] = (ret1 > 0).astype(float).rolling(w).mean()

    # 5. TECHNICAL OSCILLATORS, CHANNELS & TREND STRENGTH (118 features)
    rsis = {}
    for w in [5, 7, 14, 21, 28, 50, 100]:
        rsis[w] = compute_rsi(c, w)
        feats[f"rsi_{w}"] = rsis[w]
    feats["rsi_14_slope_5"] = rsis[14].diff(5)
    feats["rsi_14_zscore_63"] = (rsis[14] - rsis[14].rolling(63).mean()) / (rsis[14].rolling(63).std() + EPS)
    feats["rsi_diff_7_28"] = rsis[7] - rsis[28]

    for w in [5, 14, 21, 63, 126]:
        ll = l.rolling(w).min()
        hh = h.rolling(w).max()
        sk = 100.0 * (c - ll) / (hh - ll + EPS)
        feats[f"stoch_k_{w}"] = sk
        feats[f"stoch_d_{w}"] = sk.rolling(3).mean()

    for w in [7, 14, 28, 63]:
        ll = l.rolling(w).min()
        hh = h.rolling(w).max()
        feats[f"willr_{w}"] = -100.0 * (hh - c) / (hh - ll + EPS)

    tp = (h + l + c) / 3.0
    for w in [10, 20, 50, 100]:
        tp_sma = tp.rolling(w).mean()
        tp_mad = (tp - tp_sma).abs().rolling(w).mean()
        feats[f"cci_{w}"] = (tp - tp_sma) / (0.015 * tp_mad + EPS)

    delta_c = c.diff()
    for w in [10, 20, 50]:
        s_up = delta_c.clip(lower=0.0).rolling(w).sum()
        s_dn = (-delta_c.clip(upper=0.0)).rolling(w).sum()
        feats[f"cmo_{w}"] = 100.0 * (s_up - s_dn) / (s_up + s_dn + EPS)

    for f_w, s_w, sig_w in [(12, 26, 9), (5, 35, 5), (20, 50, 15)]:
        macd_l = (c.ewm(span=f_w, adjust=False).mean() - c.ewm(span=s_w, adjust=False).mean()) / (c + EPS)
        macd_s = macd_l.ewm(span=sig_w, adjust=False).mean()
        feats[f"macd_line_{f_w}_{s_w}"] = macd_l
        feats[f"macd_sig_{f_w}_{s_w}"] = macd_s
        feats[f"macd_hist_{f_w}_{s_w}"] = macd_l - macd_s

    for w in [7, 14, 28, 50]:
        adx, pdi, mdi = compute_adx(h, l, c, tr, w)
        feats[f"adx_{w}"] = adx
        feats[f"plus_di_{w}"] = pdi
        feats[f"minus_di_{w}"] = mdi
        feats[f"di_diff_{w}"] = pdi - mdi

    bb_widths = {}
    for w in [10, 20, 50, 100, 200]:
        m = c.rolling(w).mean()
        s = c.rolling(w).std()
        upper, lower = m + 2.0 * s, m - 2.0 * s
        feats[f"bb_pctb_{w}"] = (c - lower) / (upper - lower + EPS)
        bb_widths[w] = (upper - lower) / (m + EPS)
        feats[f"bb_width_{w}"] = bb_widths[w]

    for w in [10, 20, 50]:
        mid = c.ewm(span=w, adjust=False).mean()
        atr_w = tr.ewm(alpha=1.0 / w, adjust=False).mean()
        kc_u, kc_l = mid + 2.0 * atr_w, mid - 2.0 * atr_w
        kc_w = (kc_u - kc_l) / (mid + EPS)
        feats[f"kc_pos_{w}"] = (c - kc_l) / (kc_u - kc_l + EPS)
        feats[f"kc_width_{w}"] = kc_w
        feats[f"bb_kc_squeeze_{w}"] = bb_widths[w] / (kc_w + EPS)

    for w in [10, 20, 50, 100, 252]:
        dh = h.rolling(w).max()
        dl = l.rolling(w).min()
        feats[f"donch_high_dist_{w}"] = c / (dh + EPS) - 1.0
        feats[f"donch_low_dist_{w}"] = c / (dl + EPS) - 1.0
        feats[f"donch_pos_{w}"] = (c - dl) / (dh - dl + EPS)
        feats[f"donch_width_{w}"] = (dh - dl) / (c + EPS)

    for w in [14, 25, 50]:
        aroon_up = 100.0 * (1.0 - rolling_days_since_extreme(h_np, w, "high"))
        aroon_dn = 100.0 * (1.0 - rolling_days_since_extreme(l_np, w, "low"))
        feats[f"aroon_up_{w}"] = aroon_up
        feats[f"aroon_down_{w}"] = aroon_dn
        feats[f"aroon_osc_{w}"] = aroon_up - aroon_dn

    vm_plus = (h - l.shift(1)).abs()
    vm_minus = (l - h.shift(1)).abs()
    for w in [14, 28]:
        tr_sum = tr.rolling(w).sum() + EPS
        vp = vm_plus.rolling(w).sum() / tr_sum
        vm = vm_minus.rolling(w).sum() / tr_sum
        feats[f"vortex_pos_{w}"] = vp
        feats[f"vortex_neg_{w}"] = vm
        feats[f"vortex_diff_{w}"] = vp - vm

    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2.0).shift(26)
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
    feats["ichimoku_tenkan_dist"] = c / (tenkan + EPS) - 1.0
    feats["ichimoku_kijun_dist"] = c / (kijun + EPS) - 1.0
    feats["ichimoku_tk_cross"] = tenkan / (kijun + EPS) - 1.0
    feats["ichimoku_cloud_width"] = (span_a - span_b) / (c + EPS)
    feats["ichimoku_price_vs_cloud"] = np.where(
        c > cloud_top, (c - cloud_top) / (c + EPS),
        np.where(c < cloud_bot, (c - cloud_bot) / (c + EPS), 0.0)
    )

    for w in [10, 20, 50]:
        shift_w = int(w / 2) + 1
        feats[f"dpo_{w}"] = (c - c.rolling(w).mean().shift(shift_w)) / (c + EPS)

    # 6. MARKET STRUCTURE, DRAWDOWNS & PRICE ACTION (45 features)
    for w in [21, 63, 126, 252, 504]:
        feats[f"dd_{w}"] = c / (c.rolling(w).max() + EPS) - 1.0
        feats[f"runup_{w}"] = c / (c.rolling(w).min() + EPS) - 1.0
    feats["dd_ath"] = c / (c.expanding().max() + EPS) - 1.0

    for w in [21, 63, 126, 252]:
        feats[f"days_since_high_{w}"] = rolling_days_since_extreme(h_np, w, "high")
        feats[f"days_since_low_{w}"] = rolling_days_since_extreme(l_np, w, "low")

    hl_rng = (h - l) + EPS
    pa_base = {
        "body_ratio": (c - o) / hl_rng,
        "upper_wick_ratio": (h - pd.concat([o, c], axis=1).max(axis=1)) / hl_rng,
        "lower_wick_ratio": (pd.concat([o, c], axis=1).min(axis=1) - l) / hl_rng,
        "hl_range_pct": (h - l) / (c + EPS),
        "clv": ((c - l) - (h - c)) / hl_rng,
        "gap_pct": (o - prev_c) / (prev_c + EPS),
    }
    for name, s in pa_base.items():
        feats[name] = s
        feats[f"{name}_ma5"] = s.rolling(5).mean()
        feats[f"{name}_ma21"] = s.rolling(21).mean()

    up_flag = (c > prev_c).astype(int)
    dn_flag = (c < prev_c).astype(int)
    feats["up_streak"] = up_flag.groupby((up_flag == 0).cumsum()).cumsum()
    feats["down_streak"] = dn_flag.groupby((dn_flag == 0).cumsum()).cumsum()
    feats["inside_bar"] = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)
    feats["outside_bar"] = ((h >= h.shift(1)) & (l <= l.shift(1))).astype(float)
    rng = h - l
    feats["nr4"] = (rng == rng.rolling(4).min()).astype(float)
    feats["nr7"] = (rng == rng.rolling(7).min()).astype(float)
    feats["bull_engulf"] = ((c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))).astype(float)
    feats["bear_engulf"] = ((c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1)) & (o >= c.shift(1))).astype(float)

    # 7. ECONOMETRICS, FRACTALS & MEMORY (55 features)
    for w in [10, 21, 42, 63, 126, 252]:
        slope, r2, resid_z = rolling_linreg(log_c_np, w)
        feats[f"linreg_slope_{w}"] = slope * 252.0
        feats[f"linreg_r2_{w}"] = r2
        feats[f"linreg_resid_z_{w}"] = resid_z

    abs_chg = c.diff().abs()
    for w in [5, 10, 21, 63, 126]:
        feats[f"kaufman_er_{w}"] = (c - c.shift(w)).abs() / (abs_chg.rolling(w).sum() + EPS)

    for w in [14, 28, 63]:
        tr_sum = tr.rolling(w).sum()
        hl_span = h.rolling(w).max() - l.rolling(w).min()
        feats[f"choppiness_{w}"] = 100.0 * np.log10((tr_sum / (hl_span + EPS)).clip(lower=EPS)) / np.log10(w)

    for w in [126, 252]:
        var1 = ret1.rolling(w).var()
        for k in [2, 5, 10, 21]:
            vark = log_c.diff(k).rolling(w).var()
            feats[f"var_ratio_k{k}_{w}"] = vark / (k * var1 + EPS)

    for w in [63, 252]:
        for lag in [1, 2, 3, 5, 10]:
            feats[f"autocorr_lag{lag}_{w}"] = ret1.rolling(w).corr(ret1.shift(lag))

    for w in [14, 28, 63, 126]:
        dd_pct = 100.0 * (c / (c.rolling(w).max() + EPS) - 1.0)
        feats[f"ulcer_index_{w}"] = np.sqrt((dd_pct ** 2).rolling(w).mean())

    for d in [0.20, 0.35, 0.50, 0.65]:
        feats[f"fracdiff_d{int(d * 100)}"] = frac_diff_ffd(log_c, d)

    for w in [63, 126, 252]:
        feats[f"hurst_proxy_{w}"] = rolling_hurst_proxy(ret1_np, w)

    # 8. CALENDAR & CYCLICAL HARMONICS (18 features)
    dt = pd.to_datetime(df["date"])
    dow = dt.dt.dayofweek
    dom = dt.dt.day
    month = dt.dt.month
    doy = dt.dt.dayofyear
    qtr = dt.dt.quarter

    feats["dow_sin"] = np.sin(2 * np.pi * dow / 5.0)
    feats["dow_cos"] = np.cos(2 * np.pi * dow / 5.0)
    feats["dom_sin"] = np.sin(2 * np.pi * dom / 31.0)
    feats["dom_cos"] = np.cos(2 * np.pi * dom / 31.0)
    feats["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    feats["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    feats["qtr_sin"] = np.sin(2 * np.pi * qtr / 4.0)
    feats["qtr_cos"] = np.cos(2 * np.pi * qtr / 4.0)
    for k in [1, 2, 3]:
        feats[f"doy_sin_h{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        feats[f"doy_cos_h{k}"] = np.cos(2 * np.pi * k * doy / 365.25)

    feats["is_month_start"] = dt.dt.is_month_start.astype(float)
    feats["is_month_end"] = dt.dt.is_month_end.astype(float)
    feats["is_quarter_end"] = dt.dt.is_quarter_end.astype(float)
    feats["is_turn_of_month"] = ((dom <= 3) | (dom >= 28)).astype(float)

    feat_df = pd.DataFrame(feats, index=df.index)
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).astype(np.float32)

    out_df = pd.concat([df, feat_df], axis=1)
    return out_df, feat_df.shape[1]


def main():
    raw = pd.read_parquet(RAW_PATH)
    featured, n_feats = build_features(raw)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    featured.to_parquet(OUT_PATH, engine="pyarrow", index=False)
    print(f"Generated {n_feats} Nifty 50 features -> {OUT_PATH} | Shape: {featured.shape}")


if __name__ == "__main__":
    main()
