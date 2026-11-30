from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

TICKER = "^NSEI"
OUTPUT_PATH = Path("data/raw/nifty_daily.parquet")


def download_nifty_daily(ticker: str = TICKER, output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        period="max",
        interval="1d",
        auto_adjust=True,
        multi_level_index=False,
        repair=True,
        progress=False,
    )

    if df.empty or "Close" not in df.columns:
        raise ValueError(f"No valid data returned for ticker: {ticker}")

    df = df.reset_index()
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

    df = (
        df.dropna(subset=["close"])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Repair occasional zero/NaN OHLC glitches in historical Yahoo ^NSEI rows
    for col in ["open", "high", "low"]:
        bad_mask = df[col].isna() | (df[col] <= 0)
        df.loc[bad_mask, col] = df.loc[bad_mask, "close"]

    # Enforce OHLC envelope consistency (prevents negative variances in range vol)
    df["high"] = np.maximum.reduce([df["high"], df["open"], df["close"]])
    df["low"] = np.minimum.reduce([df["low"], df["open"], df["close"]])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, engine="pyarrow", index=False)

    print(
        f"[{ticker}] Saved {len(df):,} rows "
        f"({df['date'].min().date()} -> {df['date'].max().date()}) -> {output_path}"
    )
    return df


if __name__ == "__main__":
    download_nifty_daily()
