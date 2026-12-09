# Neural Portfolio Allocation from Daily Returns

Can a learned long-only allocation improve on daily equal-weight rebalancing? This research prototype trains a small PyTorch network on daily returns and evaluates both policies on the same held-out market windows.

## Held-out market results

The learned policy finished ahead in **3 of 8** non-overlapping 90-session test windows on five US industry portfolios. Each window starts from wealth of 1.

| Mean terminal wealth | Learned policy | Equal weight |
| --- | ---: | ---: |
| Eight held-out windows | 1.03948 | 1.03997 |

The learned policy averaged **4.9 basis points less** terminal wealth per window. This is a descriptive comparison from one data snapshot and one training seed. The eight evaluated windows span February 2022 through December 2024. [Window-level results](results/industry_test_windows.csv)

## Run the offline demo

Run these commands from the repository root with Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_demo.py
```

The demo generates synthetic returns and runs the same data preparation, training, and reporting scripts used for the market experiment. It writes a PDF report, a window-level CSV, and the training log under `demo-output/`. The synthetic run is a check of the pipeline.

## Model and evaluation

- **Policy.** A feed-forward network takes the last 30 daily return vectors and the previous target weights. A softmax layer maps its outputs to long-only weights that sum to one.
- **Objective.** The training loop differentiates the discounted mean of realized log returns, $\log(1+w_t^\top r_t)$, through each allocation. The previous target weights are detached before they enter the next state, so gradients act through each day's allocation.
- **Data split.** The 2010–2024 series is split chronologically into 60% training, 20% validation, and 20% testing. The training loop selects a checkpoint by mean terminal wealth on fixed validation windows. The final evaluation uses only the test split.
- **Benchmark.** Both strategies see the same returns and rebalance daily. The backtest excludes transaction costs and slippage, and it uses industry portfolios as asset proxies.

## Reproduce the market comparison

The market run uses the five daily US industry series from the Kenneth R. French Data Library. It uses the value-weighted table in the October 2026 CRSP snapshot, PyTorch 2.6.0 on CPU, and seed 42. The downloadable file can be revised over time. [Data source](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_5_ind_port.html)

After installing the dependencies above, run these commands from the repository root.

```bash
cd 'Desktop/Data Science/Montreal IVADO/MLAP'
mkdir -p data
curl -fL https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/5_Industry_Portfolios_Daily_CSV.zip \
  -o data/5_Industry_Portfolios_Daily_CSV.zip
python -m scripts.prepare_industry_returns data/5_Industry_Portfolios_Daily_CSV.zip
python -m scripts.train_policy --data_path data/industry --seed 42 \
  --layers 64,64,32 --iters 25 --n_traj 4
python -m scripts.make_report --data_path data/industry --seed 42 \
  --layers 64,64,32 --episodes 8 --window-mode non-overlapping
```

The report writes `reports/agent_report.pdf` and `reports/episode_metrics.csv`. With `--window-mode non-overlapping`, the report starts at the first test session after the lookback period, advances by one full episode, and uses complete windows. The existing seeded sampling mode is available with `--window-mode random`.

For other assets, run `python -m scripts.fetch_daily_returns_yf --start 2010-01-01 --end 2025-01-01`, or pass `--input-csv path/to/returns.csv` to use your own data. Provide dates in the first column and daily simple returns in the remaining columns. Keep the same asset order, lookback, and network sizes in training and evaluation. A legacy two-file dataset uses the final 20% of its training file for validation.

From the project subdirectory, run the regression checks with `python -m unittest discover -s tests -v`.

[Experiment code](Desktop/Data%20Science/Montreal%20IVADO/MLAP/scripts) · [Earlier project report](Desktop/Data%20Science/Montreal%20IVADO/MLAP/Asset%20Allocation%20using%20reinforcement%20learning.pdf)
