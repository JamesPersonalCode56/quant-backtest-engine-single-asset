import numpy as np
import pandas as pd
import pytest

from backtest import BacktestInformation, normalize_df, resample


def make_bt(prices, positions, fee=0.0, dates=None, periods_per_year=365):
    if dates is None:
        dates = pd.date_range("2024-01-01", periods=len(prices), freq="D")
    return BacktestInformation(
        Datetime=pd.Series(dates),
        Position=pd.Series(positions, dtype=float),
        Close=pd.Series(prices, dtype=float),
        round_trip_fee=fee,
        periods_per_year=periods_per_year,
    )


def test_vectorized_gain_fee_and_equity():
    bt = make_bt([100, 102, 104, 103, 105, 104], [1, 2, 1, 0, -1, 0], fee=0.001)
    expected_gain = bt.df["Position"].shift(1).fillna(0.0) * bt.df["Close"].diff().fillna(0.0)
    expected_fee = bt.fee * bt.df["Close"] * bt.df["input_pos"].abs()
    assert np.allclose(bt.df["gain"], expected_gain)
    assert np.allclose(bt.df["fee_cost"], expected_fee)
    assert np.isclose(
        bt.df["equity"].iloc[-1],
        bt.initial_capital + bt.df["total_gain_after_fee"].iloc[-1],
    )
    assert np.isclose(bt.trades["net_pnl"].sum(), bt.df["total_gain_after_fee"].iloc[-1])
    assert np.isclose(bt.trades["fee"].sum(), bt.df["fee_cost"].sum())


def test_resample_uses_datetime_after_normalize_df():
    idx = pd.date_range("2024-03-01", periods=48, freq="h")
    raw = pd.DataFrame({
        "Date": idx,
        "Open": np.arange(48) + 100.0,
        "High": np.arange(48) + 101.0,
        "Low": np.arange(48) + 99.0,
        "Close": np.arange(48) + 100.5,
        "Volume": 1.0,
    })
    normalized = normalize_df(raw)
    raw_resampled = resample(raw, 4, "h")
    norm_resampled = resample(normalized, 4, "h")
    assert len(raw_resampled) == 12
    assert len(norm_resampled) == 12
    assert raw_resampled["Date"].equals(norm_resampled["Date"])
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        assert np.allclose(raw_resampled[column], norm_resampled[column])


def test_resample_sorts_unsorted_input_without_mutating():
    idx = pd.date_range("2024-03-01", periods=8, freq="h")
    raw = pd.DataFrame({
        "Date": idx,
        "Open": np.arange(8) + 100.0,
        "High": np.arange(8) + 101.0,
        "Low": np.arange(8) + 99.0,
        "Close": np.arange(8) + 100.5,
        "Volume": 1.0,
    })
    shuffled = raw.iloc[::-1].reset_index(drop=True)
    before = shuffled.copy()
    result = resample(shuffled, 4, "h")
    pd.testing.assert_frame_equal(shuffled, before)
    assert result["Open"].iloc[0] == 100.0
    assert result["Close"].iloc[-1] == 107.5


def test_trade_ledger_handles_tiny_fractional_position_changes():
    prices = [100.0, 101.0, 102.0, 103.0]
    positions = [1.0, 1.0 + 1e-6, 1.0, 0.0]
    bt = make_bt(prices, positions, fee=0.0)
    assert np.isclose(bt.trades["qty"].sum(), 1.000001)
    assert np.isclose(bt.trades["gross_pnl"].sum(), bt.df["total_gain"].iloc[-1])
    assert np.isclose(bt.trades["net_pnl"].sum(), bt.df["total_gain_after_fee"].iloc[-1])


def test_cagr_and_profit_per_year_use_calendar_days():
    dates = pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01"])
    bt = make_bt([100.0, 150.0, 200.0], [1.0, 1.0, 1.0], dates=dates, periods_per_year=252)
    total_days = (dates[-1] - dates[0]).total_seconds() / 86400.0
    expected_cagr = (200.0 / 100.0) ** (365.25 / total_days) - 1.0
    expected_profit_per_year = bt.Profit_after_fee() * (365.25 / total_days)
    assert np.isclose(bt.Return(), expected_cagr)
    assert np.isclose(bt.Profit_per_year(), expected_profit_per_year)
    assert bt.Return() > 0.20


def test_mdd_uses_daily_equity_and_includes_initial_capital():
    dates = pd.to_datetime([
        "2024-01-01 00:00",
        "2024-01-01 06:00",
        "2024-01-01 12:00",
        "2024-01-02 00:00",
    ])
    bt = make_bt([100.0, 130.0, 110.0, 110.0], [1.0, 1.0, 1.0, 1.0], dates=dates)
    assert bt.MDD() == (0.0, 0.0)

    fee_bt = make_bt([100.0, 100.0], [1.0, 1.0], fee=0.02)
    assert np.isclose(fee_bt.MDD()[0], 1.0)
    assert np.isclose(fee_bt.MDD()[1], 1.0)


def test_cdar_averages_exact_worst_tail_not_all_tied_values():
    n = 100
    prices = [100.0, 100.0, 100.0, 95.0] + [101.0] * (n - 4)
    bt = make_bt(prices, [1.0] * n)
    assert np.isclose(bt.CDaR(0.95), 1.0)


def test_kelly_capped_when_every_trade_wins():
    bt = make_bt([100.0, 101.0, 102.0, 103.0], [1.0, 1.0, 0.0, 0.0])
    assert bt.Hitrate() == 1.0
    assert bt.Kelly_Criterion() == 1.0
    assert bt.Kelly_Criterion(fractional=0.5) == 0.5


def test_zero_trade_metrics_are_zero_not_infinite():
    bt = make_bt([100.0, 101.0, 102.0], [0.0, 0.0, 0.0], fee=0.001)
    assert bt.MDD() == (0.0, 0.0)
    assert bt.Return() == 0.0
    assert bt.CAGR_MDD_Ratio() == 0.0
    assert bt.CDaR() == 0.0
    assert bt.Ulcer_Index() == 0.0
    assert bt.Kelly_Criterion() == 0.0
