"""Prepare the value-weighted daily five-industry series from a French Data Library ZIP."""

import argparse
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from scripts.data import write_splits


TABLE_TITLE = "Average Value Weighted Returns -- Daily"
FILE_NAME = "5_Industry_Portfolios_Daily.csv"


def load_industry_returns(archive_path, start, end):
    with ZipFile(archive_path) as archive:
        lines = archive.read(FILE_NAME).decode("utf-8-sig").splitlines()
    first = [line.strip() for line in lines].index(TABLE_TITLE) + 1
    stop = next((i for i in range(first + 1, len(lines)) if not lines[i].strip()), len(lines))
    returns = pd.read_csv(StringIO("\n".join(lines[first:stop])), index_col=0,
                          na_values=[-99.99, -999])
    returns.index = pd.to_datetime(returns.index.astype(str), format="%Y%m%d")
    return returns.loc[start:end].dropna() / 100.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2024-12-31", help="Inclusive final date")
    parser.add_argument("--data-path", type=Path, default=Path("data/industry"))
    args = parser.parse_args()
    write_splits(load_industry_returns(args.archive, args.start, args.end), args.data_path)


if __name__ == "__main__":
    main()
