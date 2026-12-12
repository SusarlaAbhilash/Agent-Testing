import pandas as pd

from astra.strategy import analyze_latest


def _option_frame(times, *, open_value, close_value, rsi_values):
    return pd.DataFrame({
        "timestamp": times,
        "open": [open_value] * len(times),
        "high": [max(open_value, close_value) + 1] * len(times),
        "low": [min(open_value, close_value) - 1] * len(times),
        "close": [close_value] * len(times),
        "rsi": rsi_values,
    })


def test_analyze_latest_is_option_rsi_only_and_allows_opposite_rsi_exactly_60():
    times = pd.date_range("2026-05-04 09:15", periods=18, freq="min", tz="Asia/Kolkata")
    selected = _option_frame(times, open_value=100, close_value=101, rsi_values=[25] * 16 + [30, 31])
    opposite = _option_frame(times, open_value=100, close_value=100, rsi_values=[55] * 17 + [60])
    signal = analyze_latest(pd.DataFrame(), selected, "CE", opposite)
    assert signal.action == "BUY_CE"
    assert signal.regime == "RSI_ONLY"
    assert signal.option_rsi == 31
    assert signal.opposite_option_rsi == 60
    assert signal.confidence == 100


def test_analyze_latest_blocks_opposite_rsi_above_60():
    times = pd.date_range("2026-05-04 09:15", periods=18, freq="min", tz="Asia/Kolkata")
    selected = _option_frame(times, open_value=100, close_value=101, rsi_values=[25] * 16 + [30, 31])
    opposite = _option_frame(times, open_value=100, close_value=100, rsi_values=[55] * 17 + [60.01])
    signal = analyze_latest(pd.DataFrame(), selected, "PE", opposite)
    assert signal.action == "NO_TRADE"
    assert signal.opposite_rsi_veto is True


def test_analyze_latest_blocks_red_candle_and_missing_opposite_data():
    times = pd.date_range("2026-05-04 09:15", periods=18, freq="min", tz="Asia/Kolkata")
    red_selected = _option_frame(times, open_value=101, close_value=100, rsi_values=[25] * 16 + [30, 31])
    opposite = _option_frame(times, open_value=100, close_value=100, rsi_values=[55] * 18)
    red_signal = analyze_latest(pd.DataFrame(), red_selected, "CE", opposite)
    assert red_signal.action == "NO_TRADE"
    assert any("not green" in reason for reason in red_signal.reasons)

    missing_signal = analyze_latest(pd.DataFrame(), red_selected, "CE", None)
    assert missing_signal.action == "NO_TRADE"
    assert missing_signal.opposite_rsi_available is False


def test_strategy_module_does_not_import_or_call_non_rsi_indicators():
    import inspect
    import astra.strategy as strategy

    source = inspect.getsource(strategy)
    for forbidden in ("ema(", "vwap", "adx(", "breakout", "relative_volume", "oi_change"):
        assert forbidden not in source.lower()
