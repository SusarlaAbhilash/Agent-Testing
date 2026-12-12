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
