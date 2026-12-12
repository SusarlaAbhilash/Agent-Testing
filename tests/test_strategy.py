import pandas as pd
import pytest

from astra.strategy import analyze_latest


def candles(rows=80):
    times = pd.date_range("2026-05-04 09:15", periods=rows, freq="min", tz="Asia/Kolkata")
    return pd.DataFrame({
        "timestamp": times,
        "open": [100.0] * rows,
        "high": [102.0] * rows,
        "low": [98.0] * rows,
        "close": [101.0] * rows,
    })


def with_rsi(frame, values):
    result = frame.copy()
    result["rsi"] = values
    return result


def test_insufficient_rsi_warmup_is_no_trade():
    selected = with_rsi(candles(10), [None] * 10)
    result = analyze_latest(pd.DataFrame(), selected, "CE")
    assert result.action == "NO_TRADE"
    assert result.regime == "RSI_WARMUP"


def test_exact_rsi_only_entry_and_opposite_rsi_60_is_allowed():
    times = candles(18)
    selected = with_rsi(times, [25.0] * 16 + [30.0, 31.0])
    opposite = with_rsi(times, [55.0] * 17 + [60.0])
    result = analyze_latest(pd.DataFrame(), selected, "CE", opposite)
    assert result.action == "BUY_CE"
    assert result.regime == "RSI_ONLY"
    assert result.option_rsi == 31.0
    assert result.opposite_option_rsi == 60.0
    assert result.confidence == 100


def test_opposite_rsi_above_60_blocks_entry_but_60_does_not():
    times = candles(18)
    selected = with_rsi(times, [25.0] * 16 + [30.0, 31.0])
    opposite = with_rsi(times, [55.0] * 17 + [60.01])
    result = analyze_latest(pd.DataFrame(), selected, "PE", opposite)
    assert result.action == "NO_TRADE"
    assert result.opposite_rsi_veto is True


def test_red_rsi_30_reclaim_and_missing_opposite_rsi_block_entry():
    times = candles(18)
    red = times.copy()
    red["open"] = 102.0
    red["close"] = 100.0
    selected = with_rsi(red, [25.0] * 16 + [30.0, 31.0])
    opposite = with_rsi(times, [55.0] * 18)
    result = analyze_latest(pd.DataFrame(), selected, "CE", opposite)
    assert result.action == "NO_TRADE"
    assert any("not green" in reason for reason in result.reasons)

    missing = analyze_latest(pd.DataFrame(), with_rsi(times, [25.0] * 16 + [30.0, 31.0]), "CE")
    assert missing.action == "NO_TRADE"
    assert missing.opposite_rsi_available is False


def test_wrong_side_is_rejected():
    with pytest.raises(ValueError, match="CE or PE"):
        analyze_latest(pd.DataFrame(), candles(), "FUT")
