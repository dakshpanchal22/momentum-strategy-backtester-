# quant-backtester

A small Python backtester that tests two classic trading ideas on historical prices and reports Sharpe ratio, max drawdown and CAGR, after transaction costs.

## The two strategies
- **Momentum:** if the price is higher than it was 126 trading days (~6 months) ago, be long. Otherwise stay in cash. Idea: winners keep winning for a while.
- **Mean reversion:** if the price falls more than 1 standard deviation below its 20-day average (z-score < -1), buy. Sell when it returns to the average. Idea: sharp dips tend to snap back.

## How the backtest works
1. Load daily closing prices (Yahoo Finance, a CSV, or fake data for testing).
2. The strategy gives a position each day: 1 (long) or 0 (cash).
3. **Position is shifted by one day.** We decide at today's close and only earn tomorrow's return. Without this, the test cheats by using the future (look-ahead bias).
4. **Costs:** every position change costs `cost_bps` (default 10 bps = 0.10%).
5. Compare against buy and hold.

## Metrics
- **CAGR:** average yearly growth rate.
- **Sharpe ratio:** return per unit of risk. `mean daily return / std of daily returns * sqrt(252)`. Above 1 is decent; real strategies are often lower.
- **Max drawdown:** the worst peak-to-trough fall of the equity curve.

## Usage
```
pip install -r requirements.txt
python backtester.py --ticker RELIANCE.NS --start 2018-01-01
python backtester.py --csv prices.csv        # columns: Date, Close
python backtester.py --synthetic             # offline demo on random data
python -m pytest tests
```
Outputs a results table and `equity_curves.png`.

## Limitations (be honest about these in interviews)
- One asset, long-or-cash only, no shorting, no position sizing.
- Parameters (126, 20, -1) are not optimised. Optimising them on the same data would overfit.
- Ignores slippage, taxes and liquidity. Past performance does not predict the future.
- Synthetic data is a random walk, so no strategy should truly beat buy and hold there.

## Ideas to extend
Walk-forward parameter testing, a portfolio of several stocks, volatility-based sizing, Nifty 50 benchmark.
