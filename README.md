# Systematic Trading Research

A Python backtesting engine and an evidence-based test of retail trading strategies, built to answer one question honestly: **do popular strategies still work on data they have never seen, after real broker costs?**

> **Status:** active project, being built and extended through 2027 (see Next steps).  
> Educational research only - not financial advice. No real money is traded by this code.

## What this project does

- **Backtesting engine** (`backtests/engine.py`) - loads historical OHLC data, simulates entries, stops and targets bar by bar, applies spreads and overnight financing, and reports win rate, profit factor, R multiples, CAGR, max drawdown and t-statistics.
- **Strategy rules** (`backtests/strategies.py`, `backtests/strategies_creator_c.py`) - strategies taught by three online trading creators, translated into exact, testable rules (anonymised here as Creator A, B and C).
- **Out-of-sample testing** (`backtests/run_unseen.py`) - rules are fixed first, then tested on a later "unseen" period (2022-26), so results can't be tuned to the past.
- **Trend-following tests** (`backtests/trend.py`) - 12-month time-series momentum, a Donchian 55/20 breakout and a 50/200-day moving average across 8 markets as one portfolio, with volatility targeting and no lookahead.
- **Data tools** (`tools/`) - read-only downloaders for OANDA price history and financing rates. The API token is read from an environment variable or a git-ignored file, never from the code.

## Key findings

- **13 creator-strategy variants** were backtested on 2012-2026 data across forex, gold and indices. **None held up on unseen data** once realistic costs were included - several looked profitable in-sample and failed out-of-sample.
- Of the trend-following rules, **12-month momentum was the only one with positive returns** in both periods; the breakout and moving-average rules lost money after costs.
- A simple **equal-weight buy-and-hold** of the same 8 markets did better than every active rule tested - a useful reminder that a strategy has to beat the simple alternative, not just make money.

Full tables are in `results/` (`summary.csv`, `round2_summary.csv`, `trend_summary.csv`).

## Research rules

- Rules are written down **before** looking at results, and never changed after seeing them.
- Every test includes spreads and overnight financing.
- Risk plan for any future paper trading: 1% risk per trade, 2% cap, 20% drawdown kill switch.

## Tech

Python · pandas · NumPy · REST API data ingestion (OANDA v20, standard library only) · backtesting and performance statistics

## Run it

```bash
pip install pandas numpy
# 1. Download price history with your own OANDA demo token
#    (set OANDA_TOKEN as an environment variable or put it in a git-ignored oanda_token.txt)
python tools/fetch_oanda.py
# 2. Run the tests from the backtests folder
cd backtests
python run_all.py      # in-sample tests
python run_unseen.py   # out-of-sample tests
python trend.py        # trend-following portfolio
```

## Next steps (2027 roadmap)

- Paper-trade 12-month momentum on an OANDA demo account with monthly rebalancing, and compare live results with the backtest.
- Add automated tests for the engine and a GitHub Actions workflow to run them on every push.
- Add volatility-targeting and cost-sensitivity reports to the results.
- Only consider real money after paper trading matches the backtest.
