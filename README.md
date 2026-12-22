# Single-Asset Vector Backtest Engine

Python backtesting helper focused on **vectorized** single-asset strategies (pandas/numpy). It builds equity/fee series once, then exposes metrics and plots for quick strategy evaluation.

## What it does

- Vectorized P&L with fees: pre-compute `gain`, `fee_cost`, cumulative `total_gain`/`total_gain_after_fee`.
- Two DataFrames for inspection:
  - `bt.df`: full timeline (Datetime index) with positions, P&L, fees.
  - `bt.df2`: trade-only rows (where position changes).
- Metrics: total return (gross/net), profit per trade, trades/day, MDD, Calmar, Sharpe (buy & hold), hit rates (overall/long/short), Ulcer Index, CDaR, Kelly, etc.
- Visualization:
  - `plot_dashboard()`: equity (net), drawdown %, positions (daily resample), optional buy & hold overlay.
  - `plot_monthly_returns_heatmap()`: monthly heatmap.
  - `analyze()`: prints metrics then shows dashboard + heatmap.
- Utilities: `normalize_df` (clean date/time columns), `resample` OHLCV.

## Install

```bash
poetry install
```

Requires Python 3.12+.

## Quick start

```python
import pandas as pd
from backtest import BacktestInformation, normalize_df

# Load your OHLCV with a Date column and build positions
df = pd.read_csv("your_data.csv")
df = normalize_df(df)  # adds Datetime column sorted ascending

position = ...  # pd.Series of target position per bar (long>0, short<0, flat=0)

bt = BacktestInformation(
    Datetime=df["Datetime"],
    Position=position,
    Close=df["Close"],
    Open=df["Open"],
    round_trip_fee=0.001,  # e.g., 0.1% per round trip (split internally)
)

bt.analyze()  # prints metrics, shows dashboard + monthly heatmap

# Access data
timeline = bt.df   # full timeline
trades = bt.df2    # trades only
```

## Main methods (backtest.BacktestInformation)

- `analyze(figsize=(15, 8), show_buy_hold=True)`
- `metrics(plot=True)`
- `plot_dashboard(figsize=(15, 8), show_buy_hold=True)`
- `plot_monthly_returns_heatmap()`
- Metric helpers: `Margin()`, `MDD()`, `Total_Return_Percent[_After_Fee]()`, `Hitrate[_long/_short]()`, `Profit_per_trade()`, `Ulcer_Index()`, `CDaR()`, `Kelly_Criterion()`, etc.

## Calculation conventions

- Positions and prices are expected as aligned Series; `Open` is required.
- Execution is causal **next-open**: a target `Position[t]` decided at bar `t` close executes at `Open[t+1]`. The old position earns the overnight gap `Close[t] -> Open[t+1]`; the new position earns `Open[t+1] -> Close[t+1]`. Bar `0` has no active position, and the final bar's target does not execute within the sample because it has no next open.
- `round_trip_fee` is split into two one-way legs (`fee = round_trip_fee / 2`), and each execution pays `fee × Open × |ΔPosition|` at the execution open. `df['active_position']` is the executed position held over the bar; `df['input_pos']` is the executed position delta at that bar's open.
- `Return()` (CAGR) and `Profit_per_year()` annualize using calendar days (`365.25` days/year). `periods_per_year` annualizes Sharpe ratios only.
- `MDD()`, `Ulcer_Index()` and `CDaR()` use daily equity after fee and keep the initial capital as the starting high-water mark. `MDD()` is therefore aligned with the dashboard drawdown panel.
- `CDaR(alpha)` averages the worst `ceil(n × (1 - alpha))` daily drawdowns.
- `resample()` sorts by time and uses the `Datetime` column when present (for example after `normalize_df()`), otherwise `Date`; the output carries the resampled timestamps in `Date`.
- Trade ledger reconciles exactly with the vectorized timeline: summed `gross_pnl`, `fee` and `net_pnl` equal `total_gain`, `fee_cost` and `total_gain_after_fee`.

## Tests

```bash
python -m pytest -q tests
```

## Notes

- Data loading (files, databases, SSH) is not included; add your own before constructing `BacktestInformation`.
