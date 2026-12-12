import pandas as pd
import pytest

import astra.strategy as strategy_module
from astra.strategy import analyze_latest


def candles(rows=20):
    timestamps = pd.date_range("2026-05-04 09:15", periods=rows, freq="min", tz="Asia/Kolkata")
    close = [25000.0 + index for index in range(rows)]
    return pd.DataFrame({
        "timestamp": timestamps.astype(str),
        "open": [value - 0.2 for value in close],
        "high": [value + 1.0 for value in close],
        "low": [value - 1.0 for value in close],
        "close": close,
        "volume": [0] * rows,
        "oi": [None] * rows,
    })


def option_frame(rsi_values, *, green_last=True, timestamps=None):
    count = len(rsi_values)
    if timestamps is None:
        timestamps = pd.date_range(
            "2026-05-04 09:15", periods=count, freq="min", tz="Asia/Kolkata"
        ).astype(str)
    close = [100.0] * count
    open_ = [100.0] * count
    if green_last:
        close[-1] = 101.0
    else:
        open_[-1] = 102.0
        close[-1] = 101.0
    return pd.DataFrame({
        "timestamp": list(timestamps),
        "open": open_,
        "high": [value + 1 for value in close],
        "low": [value - 1 for value in close],
        "close": close,
        "volume": [0] * count,
        "oi": [None] * count,
        "forced_rsi": list(rsi_values),
    })


def install_rsi_fixture(monkeypatch):
    def add_option(frame):
        out = frame.copy()
        out["rsi_option"] = pd.to_numeric(out["forced_rsi"], errors="coerce")
        return out
    monkeypatch.setattr(strategy_module, "add_option_indicators", add_option)


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_exact_rsi_only_entry_allows_opposite_rsi_equal_to_60(monkeypatch, side):
    install_rsi_fixture(monkeypatch)
    spot = candles(20)
    selected = option_frame([45.0] * 19 + [31.0])
    selected.loc[18, "forced_rsi"] = 30.0
    opposite = option_frame([60.0] * 20)

    result = analyze_latest(spot, selected, side, opposite_option=opposite)

    assert result.action == f"BUY_{side}"
    assert result.regime == "RSI_ONLY"
    assert result.previous_option_rsi == 30.0
    assert result.option_rsi == 31.0
    assert result.opposite_option_rsi == 60.0
    assert result.option_rsi_30_reclaim is True
    assert result.green_candle is True
    assert result.opposite_rsi_veto is False


def test_opposite_option_rsi_strictly_above_60_blocks_entry(monkeypatch):
    install_rsi_fixture(monkeypatch)
    spot = candles(20)
    selected = option_frame([45.0] * 19 + [31.0])
    selected.loc[18, "forced_rsi"] = 30.0
    opposite = option_frame([60.01] * 20)

    result = analyze_latest(spot, selected, "PE", opposite_option=opposite)

    assert result.action == "NO_TRADE"
    assert result.opposite_rsi_veto is True
    assert any("greater than 60" in reason for reason in result.reasons)


def test_rsi_reclaim_on_red_candle_is_not_an_entry(monkeypatch):
    install_rsi_fixture(monkeypatch)
    selected = option_frame([45.0] * 19 + [31.0], green_last=False)
    selected.loc[18, "forced_rsi"] = 30.0
    opposite = option_frame([50.0] * 20)

    result = analyze_latest(candles(20), selected, "CE", opposite_option=opposite)

    assert result.action == "NO_TRADE"
    assert result.option_rsi_30_reclaim is True
    assert result.green_candle is False


def test_missing_or_stale_opposite_rsi_blocks_entry(monkeypatch):
    install_rsi_fixture(monkeypatch)
    spot = candles(20)
    selected = option_frame([45.0] * 19 + [31.0])
    selected.loc[18, "forced_rsi"] = 30.0

    result = analyze_latest(spot, selected, "CE", opposite_option=None)

    assert result.action == "NO_TRADE"
    assert result.opposite_rsi_available is False


def test_nifty_direction_and_ema_vwap_are_not_strategy_filters(monkeypatch):
    install_rsi_fixture(monkeypatch)
    spot = candles(20)
    # No VWAP, EMA, trend or volume confirmation columns are provided.
    selected = option_frame([45.0] * 19 + [31.0])
    selected.loc[18, "forced_rsi"] = 30.0
    opposite = option_frame([45.0] * 20)

    result = analyze_latest(spot, selected, "CE", opposite_option=opposite)

    assert result.action == "BUY_CE"


def test_stale_or_future_option_data_is_blocked(monkeypatch):
    install_rsi_fixture(monkeypatch)
    spot = candles(20)
    timestamps = pd.to_datetime(spot["timestamp"], utc=True) - pd.Timedelta(minutes=2)
    selected = option_frame([45.0] * 19 + [31.0], timestamps=timestamps.astype(str))
    selected.loc[18, "forced_rsi"] = 30.0
    result = analyze_latest(spot, selected, "CE", opposite_option=selected)

    assert result.action == "NO_TRADE"
    assert result.regime == "STALE_OPTION_DATA"


def test_insufficient_rsi_history_is_no_trade():
    result = analyze_latest(candles(10), candles(10), "CE")
    assert result.action == "NO_TRADE"
    assert result.regime == "INSUFFICIENT_DATA"


def test_invalid_option_side_is_rejected():
    with pytest.raises(ValueError, match="CE or PE"):
        analyze_latest(candles(20), candles(20), "FUT")
