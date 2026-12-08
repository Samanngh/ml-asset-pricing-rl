"""Build portfolio return files from Yahoo Finance or a local CSV."""

import argparse
import time
from pathlib import Path

import pandas as pd

from scripts.data import read_returns, write_splits

TICKERS = {
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "SP500": "^GSPC",
    "NIKKEI225": "^N225",
    "CAC40": "^FCHI",
    "US30Y_FUT": "ZB=F",
    "US10Y_FUT": "ZN=F",
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "COPPER": "HG=F",
    "BRENT": "BZ=F",
    "WTI": "CL=F",
    "NATGAS": "NG=F",
    "WHEAT": "ZW=F",
    "SOY_OIL": "ZL=F",
    "COFFEE_C": "KC=F",
}
def download_returns(start, end):
    import yfinance as yf

    series = {}
    for name, ticker in TICKERS.items():
        frame = yf.download(ticker, start=start, end=end, auto_adjust=True,
                            progress=False, threads=False, timeout=15)
        if frame.empty:
            raise RuntimeError(f"No data returned for {ticker}. Retry or supply --input-csv to use a local snapshot.")
        close = frame["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        series[name] = close.sort_index().asfreq("B").ffill().pct_change(fill_method=None).dropna()
        if series[name].empty:
            raise RuntimeError(f"Insufficient price history for {ticker}.")
        time.sleep(0.25)

    # Exclude pre-inception and trailing dates; align exchange holidays within the common span.
    first = max(returns.index[0] for returns in series.values())
    last = min(returns.index[-1] for returns in series.values())
    return pd.DataFrame(series).loc[first:last].dropna()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, help="Existing wide CSV with dates and daily simple returns")
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", help="Exclusive end date for the market data download")
    parser.add_argument("--data-path", type=Path, default=Path("data/datasets"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/processed/daily_returns_wide.csv"))
    args = parser.parse_args()

    returns = read_returns(args.input_csv) if args.input_csv else download_returns(args.start, args.end)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    returns.to_csv(args.output_csv, index_label="Date")
    returns.rename_axis(index="Date", columns="asset").stack().rename("ret").reset_index().to_parquet(
        args.output_csv.with_name("daily_returns_long.parquet"), index=False,
    )
    write_splits(returns, args.data_path)

if __name__ == "__main__":
    main()
