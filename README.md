# SMA Crossover Backtest (NSE data)

Systematic long/flat strategy: long when the fast SMA is above the slow SMA.
Built to practise the basics of honest backtesting.

## Method
- Data: adjusted close from Yahoo Finance via `yfinance` (default: NIFTY 50, `^NSEI`)
- Signal lagged by one day, so no look-ahead bias
- Transaction costs: 5 bps per position change (configurable)
- Parameters (fast/slow window) chosen on the first 70% of data (train) by Sharpe ratio,
  then evaluated once on the last 30% (test) to check for overfitting
- Metrics: CAGR, annualised volatility, Sharpe (risk-free = 0), max drawdown, vs buy & hold

## Run
    pip install -r requirements.txt
    python backtest.py --ticker ^NSEI --start 2010-01-01

Outputs `results.csv` and `equity_curve.png`.

## Results
_(paste your table here and write 3-4 lines: did it beat buy & hold out-of-sample? did Sharpe drop from train to test?)_

## Limitations
- Single asset, long/flat only, no position sizing
- Parameter grid search on one split; walk-forward testing would be more robust
- Survivorship and data-quality issues in free data
