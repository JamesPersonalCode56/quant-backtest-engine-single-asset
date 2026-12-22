import numpy as np
import pandas as pd
import pytest

from backtest import BacktestInformation, normalize_df, resample


def make_bt(prices, positions, opens=None, fee=0.0, dates=None, periods_per_year=365):
    if dates is None:
        dates = pd.date_range("2024-01-01", periods=len(prices), freq="D")
    if opens is None:
        opens = prices
    return BacktestInformation(
        Datetime=pd.Series(dates),
        Position=pd.Series(positions, dtype=float),
        Close=pd.Series(prices, dtype=float),
        Open=pd.Series(opens, dtype=float),
        round_trip_fee=fee,
        periods_per_year=periods_per_year,
    )


def test_vectorized_gain_fee_and_equity():
    prices = [100, 102, 104, 103, 105, 104]
    opens = [100, 100, 102, 104, 103, 105]
    bt = make_bt(prices, [1, 2, 1, 0, -1, 0], opens=opens, fee=0.001)
    active = bt.df["Position"].shift(1).fillna(0.0)
    prev_active = active.shift(1).fillna(0.0)
    gap = (bt.df["Open"] - bt.df["Close"].shift(1)).fillna(0.0)
    expected_gain = active * (bt.df["Close"] - bt.df["Open"]) + prev_active * gap
    expected_fee = bt.fee * bt.df["Open"] * bt.df["input_pos"].abs()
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
    bt = make_bt(prices, positions, opens=prices, fee=0.0)
    assert np.isclose(bt.trades["qty"].sum(), 1.000001)
    assert np.isclose(bt.trades["gross_pnl"].sum(), bt.df["total_gain"].iloc[-1])
    assert np.isclose(bt.trades["net_pnl"].sum(), bt.df["total_gain_after_fee"].iloc[-1])


def test_cagr_and_profit_per_year_use_calendar_days():
    dates = pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01"])
    bt = make_bt(
        [100.0, 150.0, 200.0],
        [1.0, 1.0, 1.0],
        opens=[100.0, 100.0, 150.0],
        dates=dates,
        periods_per_year=252,
    )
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
    bt = make_bt(
        [100.0, 130.0, 110.0, 110.0],
        [1.0, 1.0, 1.0, 1.0],
        opens=[100.0, 100.0, 120.0, 110.0],
        dates=dates,
    )
    assert bt.MDD() == (0.0, 0.0)

    fee_bt = make_bt([100.0, 100.0], [1.0, 1.0], opens=[100.0, 100.0], fee=0.02)
    assert np.isclose(fee_bt.MDD()[0], 1.0)
    assert np.isclose(fee_bt.MDD()[1], 1.0)


def test_cdar_averages_exact_worst_tail_not_all_tied_values():
    n = 100
    prices = [100.0, 100.0, 100.0, 95.0] + [101.0] * (n - 4)
    opens = [prices[0]] + prices[:-1]
    bt = make_bt(prices, [1.0] * n, opens=opens)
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


def test_next_open_execution_uses_open_to_close_not_close_to_close():
    # Signal on bar 0 (Close=100) fills at Open[1]=110; bar 1 earns 121-110=11
    # (10% on execution price), not Close[1]-Close[0]=21 (21%).
    bt = make_bt(
        [100.0, 121.0],
        [1.0, 1.0],
        opens=[100.0, 110.0],
        fee=0.0,
    )
    assert bt.df["active_position"].iloc[0] == 0.0
    assert bt.df["active_position"].iloc[1] == 1.0
    assert np.isclose(bt.df["gain"].iloc[0], 0.0)
    assert np.isclose(bt.df["gain"].iloc[1], 11.0)
    assert not np.isclose(bt.df["gain"].iloc[1], 21.0)
    assert np.isclose(bt.df["gain"].iloc[1] / (1.0 * 110.0), 0.10)


def test_old_position_earns_overnight_gap_and_new_position_earns_open_to_close():
    # Bar 1: long entered at Open[1]=110, earns 121-110=11.
    # Bar 2: old long earns gap 121->115 (-6); new short earns 115->105 (+10).
    bt = make_bt(
        [100.0, 121.0, 105.0],
        [1.0, -1.0, -1.0],
        opens=[100.0, 110.0, 115.0],
        fee=0.0,
    )
    assert np.isclose(bt.df["gain"].iloc[1], 11.0)
    assert np.isclose(bt.df["gain"].iloc[2], 1.0 * (115.0 - 121.0) + (-1.0) * (105.0 - 115.0))
    assert np.isclose(bt.df["gain"].iloc[2], 4.0)


def test_fee_is_charged_at_execution_open_price():
    bt = make_bt(
        [100.0, 121.0],
        [1.0, 1.0],
        opens=[100.0, 110.0],
        fee=0.002,  # one-way rate = 0.001
    )
    assert np.isclose(bt.fee, 0.001)
    assert np.isclose(bt.df["fee_cost"].iloc[0], 0.0)
    assert np.isclose(bt.df["fee_cost"].iloc[1], 0.001 * 110.0 * 1.0)
    assert np.isclose(bt.df["gain_after_fee"].iloc[1], 11.0 - 0.11)
    assert np.isclose(bt.trades["fee"].sum(), bt.df["fee_cost"].sum())
    assert np.isclose(bt.trades["net_pnl"].sum(), bt.df["total_gain_after_fee"].iloc[-1])


def test_trade_ledger_reconciles_with_next_open_vectorized_equity():
    prices = [100.0, 105.0, 112.0, 108.0, 120.0, 115.0, 118.0]
    opens = [100.0, 102.0, 107.0, 110.0, 115.0, 121.0, 112.0]
    positions = [1.0, 2.0, 1.0, 0.0, -1.0, -2.0, -1.0]
    bt = make_bt(prices, positions, opens=opens, fee=0.004)

    assert np.isclose(bt.trades["gross_pnl"].sum(), bt.df["total_gain"].iloc[-1])
    assert np.isclose(bt.trades["net_pnl"].sum(), bt.df["total_gain_after_fee"].iloc[-1])
    assert np.isclose(bt.trades["fee"].sum(), bt.df["fee_cost"].sum())
    assert np.isclose(bt.trades["gross_pnl"].sum() - bt.trades["fee"].sum(),
                      bt.trades["net_pnl"].sum())
    # Entry/exit execution prices come from Open, and the final open mark from Close.
    assert np.isclose(bt.trades["entry_price"].iloc[0], (1.0 * opens[1] + 1.0 * opens[2]) / 2.0)
    assert np.isclose(bt.trades["exit_price"].iloc[0], opens[3])
    assert set(np.round(bt.trades["exit_price"].iloc[:-1], 10)).issubset(set(np.round(opens, 10)))
    assert bt.trades["exit_price"].iloc[-1] == prices[-1]
    assert bt.trades["is_open"].iloc[-1] == True
    # Final signal Position[-1] never executes (needs a next bar's open).
    assert bt.df["active_position"].iloc[-1] == positions[-2]
    assert np.isclose(bt.df["input_pos"].iloc[-1], positions[-2] - positions[-3])


def test_missing_open_fails_loud_instead_of_silently_using_close_to_close():
    dates = pd.Series(pd.date_range("2024-01-01", periods=2, freq="D"))
    with pytest.raises(ValueError, match="Open prices are required"):
        BacktestInformation(
            Datetime=dates,
            Position=pd.Series([1.0, 1.0]),
            Close=pd.Series([100.0, 121.0]),
            round_trip_fee=0.001,
        )
