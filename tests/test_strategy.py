import pandas as pd
from astra.strategy import analyze_latest


def candles(rows=80, flat=False):
    ts = pd.date_range("2026-05-04 09:15", periods=rows, freq="min", tz="Asia/Kolkata")
    close = [25000] * rows if flat else [25000 + i * 2 for i in range(rows)]
    return pd.DataFrame({"timestamp": ts.astype(str), "open": close, "high": [x + 2 for x in close],
                         "low": [x - 2 for x in close], "close": close, "volume": [1000] * rows,
                         "oi": [10000 + i * 10 for i in range(rows)]})


def test_insufficient_data_is_no_trade():
    result = analyze_latest(candles(10), candles(10), "CE")
    assert result.action == "NO_TRADE"
    assert result.regime == "INSUFFICIENT_DATA"


def test_output_does_not_fabricate_missing_microstructure():
    result = analyze_latest(candles(100), candles(100), "CE")
    assert result.action in {"NO_TRADE", "BUY_CE"}
    assert any("bid/ask" in warning.lower() for warning in result.warnings)
    assert result.rsi_1m is not None
    assert result.rsi_5m is not None


def test_flat_market_is_classified_as_sideways_and_blocked():
    result = analyze_latest(candles(120, flat=True), candles(120, flat=True), "CE")
    assert result.action == "NO_TRADE"
    assert result.regime == "SIDEWAYS"


def test_invalid_side_is_rejected():
    try:
        analyze_latest(candles(), candles(), "FUT")
    except ValueError as exc:
        assert "CE or PE" in str(exc)
    else:
        raise AssertionError("Invalid side should fail")

def test_positive_oi_without_rising_premium_does_not_count_as_long_buildup():
    spot = candles(100)
    option = candles(100)
    option.loc[len(option) - 1, "close"] = option.loc[len(option) - 2, "close"] - 1
    result = analyze_latest(spot, option, "CE")
    assert result.action == "NO_TRADE"
    assert any("premium increase and positive OI" in reason for reason in result.reasons)

def test_stale_option_data_is_always_no_trade():
    spot = candles(100)
    option = candles(100)
    option["timestamp"] = (pd.to_datetime(option["timestamp"], utc=True) - pd.Timedelta(minutes=2)).astype(str)
    result = analyze_latest(spot, option, "CE")
    assert result.action == "NO_TRADE"
    assert result.regime == "STALE_OPTION_DATA"
    assert any("max allowed age is 60 seconds" in reason for reason in result.reasons)


def test_future_dated_option_data_is_blocked():
    spot = candles(100)
    option = candles(100)
    option["timestamp"] = (pd.to_datetime(option["timestamp"], utc=True) + pd.Timedelta(minutes=1)).astype(str)
    result = analyze_latest(spot, option, "PE")
    assert result.action == "NO_TRADE"
    assert result.regime == "STALE_OPTION_DATA"



def test_analysis_requires_selected_option_rsi_reclaim_above_30():
    spot = candles(100)
    option = candles(100)
    option["close"] = [200 - i * 1.5 for i in range(100)]
    option.loc[98, "close"] = option.loc[97, "close"] - 1
    option.loc[99, "close"] = option.loc[98, "close"] + 100
    result = analyze_latest(spot, option, "PE")
    assert result.action == "NO_TRADE" or result.option_rsi_30_reclaim is True
    assert "option_rsi_30_reclaim" in result.to_dict()


def test_analysis_rejects_option_rsi_30_reclaim_when_opposite_side_rsi_is_60_plus():
    spot = candles(120, flat=False)
    selected = candles(120)
    opposite = candles(120)
    # Manufacture a selected option RSI recovery from below 30 into/above 30.
    selected["close"] = [300 - i * 1.0 for i in range(120)]
    selected.loc[118, "close"] = 170
    selected.loc[119, "close"] = 220
    # Opposite option rises persistently, keeping its RSI above 60.
    opposite["close"] = [100 + i * 2.0 for i in range(120)]
    selected["timestamp"] = spot["timestamp"]
    opposite["timestamp"] = spot["timestamp"]
    result = analyze_latest(spot, selected, "PE", opposite_option=opposite)
    assert result.action == "NO_TRADE"
    assert result.opposite_rsi_veto is True
    assert any("opposite-side option RSI" in reason for reason in result.reasons)



def test_analysis_blocks_entry_when_paired_option_rsi_is_unavailable():
    spot = candles(120)
    option = candles(120)
    result = analyze_latest(spot, option, "CE")
    assert result.action == "NO_TRADE"
    assert result.opposite_rsi_available is False
    assert any("opposite CE/PE RSI data is unavailable" in reason for reason in result.reasons)
