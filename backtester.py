"""Simple vectorised backtester: momentum and mean-reversion strategies.

Run:  python backtester.py --ticker RELIANCE.NS --start 2018-01-01
      python backtester.py --csv mydata.csv          (needs Date, Close columns)
      python backtester.py --synthetic               (fake data, works offline)
"""
import argparse
import numpy as np
import pandas as pd

TRADING_DAYS = 252  # trading days in a year, used to annualise


# ---------- data ----------
def load_yfinance(ticker, start, end=None):
    import yfinance as yf  # optional dependency
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data for {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # newer yfinance returns 1-col frame
        close = close.iloc[:, 0]
    return close.dropna()


def load_csv(path):
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date").sort_index()
    return df["Close"].dropna()


def synthetic_prices(n=2000, seed=0):
    """Random-walk prices with slight upward drift. For testing only."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.01, n)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rets)), index=idx, name="Close")


# ---------- strategies: each returns a position series (1 = long, 0 = cash) ----------
def momentum_signal(prices, lookback=126):
    """Be long if the price rose over the last `lookback` days, else cash."""
    return (prices.pct_change(lookback) > 0).astype(float)


def mean_reversion_signal(prices, window=20, entry_z=-1.0, exit_z=0.0):
    """Buy when price is unusually low vs its recent average (z-score below
    entry_z). Hold until it comes back to the average (z above exit_z)."""
    z = (prices - prices.rolling(window).mean()) / prices.rolling(window).std()
    pos = pd.Series(np.nan, index=prices.index)
    pos[z < entry_z] = 1.0
    pos[z > exit_z] = 0.0
    return pos.ffill().fillna(0.0)


# ---------- engine ----------
def backtest(prices, signal, cost_bps=10):
    """Return a DataFrame of daily strategy returns and equity curve.

    - The signal is shifted by 1 day: we decide at today's close and only
      earn tomorrow's return. This avoids look-ahead bias (using the future).
    - cost_bps is charged on every change in position (10 bps = 0.10%).
    """
    daily = prices.pct_change().fillna(0.0)
    pos = signal.shift(1).fillna(0.0)
    trades = pos.diff().abs().fillna(pos.abs())
    strat = pos * daily - trades * cost_bps / 10_000
    out = pd.DataFrame({
        "position": pos,
        "strategy_ret": strat,
        "buyhold_ret": daily,
    })
    out["strategy_equity"] = (1 + out["strategy_ret"]).cumprod()
    out["buyhold_equity"] = (1 + out["buyhold_ret"]).cumprod()
    return out


# ---------- metrics ----------
def sharpe_ratio(returns, rf=0.0):
    """Annualised Sharpe = mean excess daily return / std * sqrt(252)."""
    ex = returns - rf / TRADING_DAYS
    sd = ex.std()
    return 0.0 if sd == 0 or np.isnan(sd) else float(ex.mean() / sd * np.sqrt(TRADING_DAYS))


def max_drawdown(equity):
    """Largest fall from a previous peak, as a negative fraction."""
    return float((equity / equity.cummax() - 1).min())


def cagr(equity):
    years = len(equity) / TRADING_DAYS
    return float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0


def summarize(res, col="strategy"):
    r, e = res[f"{col}_ret"], res[f"{col}_equity"]
    return {"CAGR": cagr(e), "Sharpe": sharpe_ratio(r), "MaxDrawdown": max_drawdown(e),
            "TotalReturn": float(e.iloc[-1] - 1)}


def report(prices, cost_bps=10):
    strategies = {
        "Momentum (126d)": momentum_signal(prices),
        "Mean reversion (20d z<-1)": mean_reversion_signal(prices),
    }
    rows, results = {}, {}
    for name, sig in strategies.items():
        res = backtest(prices, sig, cost_bps)
        results[name] = res
        rows[name] = summarize(res)
    first = next(iter(results.values()))
    rows["Buy and hold"] = summarize(first, "buyhold")
    return pd.DataFrame(rows).T, results


def plot(results, path="equity_curves.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, res in results.items():
        ax.plot(res.index, res["strategy_equity"], label=name)
    first = next(iter(results.values()))
    ax.plot(first.index, first["buyhold_equity"], label="Buy and hold", color="k", ls="--")
    ax.set_title("Equity curves (growth of 1 unit)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="RELIANCE.NS")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--csv")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--cost-bps", type=float, default=10)
    p.add_argument("--plot", default="equity_curves.png")
    a = p.parse_args()
    if a.synthetic:
        prices = synthetic_prices()
    elif a.csv:
        prices = load_csv(a.csv)
    else:
        prices = load_yfinance(a.ticker, a.start)
    table, results = report(prices, a.cost_bps)
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    plot(results, a.plot)
    print(f"Saved {a.plot}")


if __name__ == "__main__":
    main()
