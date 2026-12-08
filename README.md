# Learning portfolio allocations from daily asset returns

This research prototype asks whether a dynamic, long-only policy can improve on daily equal-weight rebalancing on the same future return windows. The policy maps past returns and previous weights to a portfolio using a neural network with softmax outputs. Training differentiates the realised log return for each allocation. See the [experiment code](Desktop/Data%20Science/Montreal%20IVADO/MLAP/scripts).

## Experimental design

- The downloader supports 16 equity index, currency and futures series and uses their common available history. The same pipeline takes user-supplied returns. Record the date range and keep the wide CSV to reproduce a particular data snapshot.
- New datasets are divided chronologically into 60% train, 20% validation, and 20% test. Checkpoint selection uses final portfolio value on fixed validation windows. The report loads the selected weights and evaluates them on separate test windows.
- Both policies start with equal capital and see the same realised returns. The benchmark rebalances to equal weights every day. The model's objective is a discounted average of realised log returns.
- Test windows are seeded and can overlap. The prototype omits trading costs and slippage and treats market series as return proxies. These assumptions matter when interpreting any advantage over the benchmark.

## Run the experiment

Use Python 3.10 or newer. Run from the project subdirectory inside the repository.

```bash
git clone https://github.com/Samanngh/ml-asset-pricing-rl.git
cd 'ml-asset-pricing-rl/Desktop/Data Science/Montreal IVADO/MLAP'
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m scripts.fetch_daily_returns_yf --start 2010-01-01 --end 2025-01-01
python -m scripts.train_policy --seed 42 --layers 64,64,32 --iters 25 --n_traj 4
python -m scripts.make_report --seed 42 --layers 64,64,32 --episodes 10
```

For an offline run, pass `--input-csv path/to/returns.csv` to the first command. Supply a first column of dates, followed by one column of daily simple returns per asset. Training can also read an existing `train.csv` and `validation.csv` in `data/datasets/`. With an older `train.csv` and `test.csv` pair, training takes the final 20% of `train.csv` as validation. Each split needs enough usable rows for the selected lookback and episode length. Use matching layer sizes, lookback, and asset column order at training and evaluation.

The report writes `reports/agent_report.pdf` and `reports/episode_metrics.csv`. The CSV includes the dates, final wealth for each policy and the difference for each test window. The training log reports the objective and validation metrics. The PDF already in the repository records an earlier run. Generate a fresh report to evaluate the current implementation.

## Example using an offline market dataset

The example uses the [five value-weighted US industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_5_ind_port.html) from the Kenneth R. French Data Library. In the daily CSV, use the first table, `Average Value Weighted Returns -- Daily`, and keep dates from January 2010 through December 2024. Convert dates to `YYYY-MM-DD`, exclude observations with missing-value codes, and divide each reported percentage return by 100. Use this input with `--input-csv` and run the training and reporting commands above.

With seed 42, the test split ran from 30 December 2021 to 31 December 2024. Across ten sampled 90-session windows, mean terminal wealth was 1.0675 for the learned policy and 1.0681 for equal weights, from a starting value of 1. The policy finished ahead in four windows. The windows can overlap, so this run is a descriptive comparison.

From the project subdirectory, run the regression checks with `python -m unittest discover -s tests -v`.
