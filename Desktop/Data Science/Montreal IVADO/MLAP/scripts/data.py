"""Prepare chronological data splits for portfolio experiments."""

from pathlib import Path

import pandas as pd


def read_returns(path):
    returns = pd.read_csv(path, index_col=0, parse_dates=True)
    returns.index = pd.to_datetime(returns.index, errors="raise")
    returns = returns.sort_index()
    if returns.empty or not returns.index.is_unique or returns.index.hasnans:
        raise ValueError(f"Expected nonempty, uniquely dated returns in {path}.")
    return returns


def write_splits(returns, directory):
    """Write non-overlapping 60/20/20 train, validation and test periods."""
    directory = Path(directory)
    returns = returns.sort_index()
    if len(returns) < 5 or not returns.index.is_unique or returns.index.hasnans:
        raise ValueError("At least five uniquely dated observations are required.")
    train_end, validation_end = int(0.6 * len(returns)), int(0.8 * len(returns))
    splits = {
        "train": returns.iloc[:train_end],
        "validation": returns.iloc[train_end:validation_end],
        "test": returns.iloc[validation_end:],
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_csv(directory / f"{name}.csv", index_label="Date")
        print(f"{name}: {len(split)} rows, {split.index[0].date()} to {split.index[-1].date()}")


def load_training_splits(directory):
    """Keep legacy two-file datasets usable by taking their validation tail from train.csv."""
    directory = Path(directory)
    train = read_returns(directory / "train.csv")
    validation_path = directory / "validation.csv"
    if validation_path.exists():
        validation = read_returns(validation_path)
    else:
        boundary = int(0.8 * len(train))
        train, validation = train.iloc[:boundary], train.iloc[boundary:]
    if train.empty or validation.empty or train.index[-1] >= validation.index[0]:
        raise ValueError("Training and validation must be nonempty, chronological, and disjoint.")
    if not train.columns.equals(validation.columns):
        raise ValueError("Training and validation asset columns must match in order.")
    return train, validation
