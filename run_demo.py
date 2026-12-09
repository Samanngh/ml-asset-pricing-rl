"""Run the portfolio experiment on reproducible synthetic returns."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent / "Desktop/Data Science/Montreal IVADO/MLAP"


def make_returns(seed):
    rng = np.random.default_rng(seed)
    sessions = 540
    phase = np.arange(sessions)[:, None] // 40
    preferred = phase % 3 == np.arange(3)
    drift = np.where(preferred, 0.0018, -0.0003)
    market = rng.normal(0, 0.006, (sessions, 1))
    noise = rng.normal(0, 0.007, (sessions, 3))
    return pd.DataFrame(
        drift + market + noise,
        index=pd.bdate_range("2020-01-02", periods=sessions, name="Date"),
        columns=["Synthetic A", "Synthetic B", "Synthetic C"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("demo-output"),
                        help="Parent directory for a new run folder")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=args.output_dir.resolve()))
    returns_path = run / "synthetic_returns.csv"
    data_path = run / "datasets"
    model_path = run / "policy.pt"
    metrics_path = run / "episode_metrics.csv"
    make_returns(args.seed).to_csv(returns_path)
    print(f"Synthetic pipeline demo. Outputs: {run}", flush=True)

    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    environment.setdefault("OMP_NUM_THREADS", "1")
    common = ["--layers", "16,16,8", "--T", "30", "--lookback", "12",
              "--seed", str(args.seed), "--data_path", str(data_path)]
    commands = [
        ["fetch_daily_returns_yf", "--input-csv", str(returns_path),
         "--data-path", str(data_path), "--output-csv", str(run / "daily_returns_wide.csv")],
        ["train_policy", *common, "--iters", "15", "--n_traj", "3",
         "--validation-episodes", "3", "--model_path", str(model_path),
         "--ckpt_path", str(run / "checkpoint.pt"), "--logs_out", str(run / "training_log.csv")],
        ["make_report", *common, "--model", str(model_path), "--episodes", "3",
         "--window-mode", "non-overlapping", "--out_pdf", str(run / "agent_report.pdf"),
         "--metrics_csv", str(metrics_path)],
    ]
    for module, *arguments in commands:
        subprocess.run([sys.executable, "-u", "-m", f"scripts.{module}", *arguments],
                       cwd=PROJECT, env=environment, check=True)

    metrics = pd.read_csv(metrics_path)
    print(f"Mean terminal wealth across {len(metrics)} synthetic test windows")
    print(f"  Learned policy: {metrics['final_PV_agent'].mean():.4f}")
    print(f"  Equal weight:   {metrics['final_PV_bal'].mean():.4f}")


if __name__ == "__main__":
    main()
