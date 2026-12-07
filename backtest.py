"""SMA-crossover backtest with train/test split, transaction costs and no look-ahead.

Usage (needs internet for real data):
    python backtest.py --ticker ^NSEI --start 2010-01-01
    python backtest.py --ticker RELIANCE.NS

--synthetic generates fake prices ONLY to smoke-test the code. Never report its results.
"""
import argparse
import itertools
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load_prices(ticker, start, synthetic=False):
    if synthetic:
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2010-01-01", periods=3500)
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(idx)))), index=idx)
    import yfinance as yf
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit(f"No data for {ticker}")
    close = df["Close"]
    return (close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close).dropna()


def run_strategy(prices, fast, slow, cost_bps=5):
    """Long when fast SMA > slow SMA, else flat. Signal is lagged 1 day (no look-ahead)."""
    ret = prices.pct_change().fillna(0)
    signal = (prices.rolling(fast).mean() > prices.rolling(slow).mean()).astype(int)
    position = signal.shift(1).fillna(0)                 # trade on next day's return
    trades = position.diff().abs().fillna(0)
    strat = position * ret - trades * cost_bps / 10_000  # cost per position change
    return strat


def metrics(r):
    equity = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = (r.mean() * TRADING_DAYS) / vol if vol > 0 else np.nan   # risk-free assumed 0
    mdd = (equity / equity.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": mdd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="^NSEI")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--split", type=float, default=0.7, help="train fraction")
    ap.add_argument("--cost-bps", type=float, default=5)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    prices = load_prices(a.ticker, a.start, a.synthetic)
    cut = int(len(prices) * a.split)
    train, test = prices.iloc[:cut], prices.iloc[cut:]

    # choose parameters on TRAIN only (best Sharpe), then evaluate once on TEST
    grid = [(f, s) for f, s in itertools.product([5, 10, 20, 30, 50], [50, 100, 150, 200]) if f < s]
    scored = [(metrics(run_strategy(train, f, s, a.cost_bps))["Sharpe"], f, s) for f, s in grid]
    _, fast, slow = max(scored, key=lambda x: (np.nan_to_num(x[0], nan=-9)))
    print(f"Best on train: fast={fast}, slow={slow}")

    rows = {}
    for name, p in [("train", train), ("test", test)]:
        rows[f"strategy_{name}"] = metrics(run_strategy(p, fast, slow, a.cost_bps))
        rows[f"buy&hold_{name}"] = metrics(p.pct_change().fillna(0))
    out = pd.DataFrame(rows).T
    print(out.round(3).to_string())
    out.to_csv("results.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = (1 + run_strategy(test, fast, slow, a.cost_bps)).cumprod()
        b = (1 + test.pct_change().fillna(0)).cumprod()
        plt.figure(figsize=(9, 4)); s.plot(label=f"SMA {fast}/{slow}"); b.plot(label="Buy & hold")
        plt.title(f"{a.ticker} out-of-sample equity curve"); plt.legend(); plt.tight_layout()
        plt.savefig("equity_curve.png", dpi=120)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
