import pandas as pd
import pytest

from astra.indicators import rsi
from astra.manual_testing import _simulate_option, build_manual_testing_session


def _candles(times, prices):
    return pd.DataFrame([
        {
            "timestamp": timestamp.isoformat(),
            "open": close - 0.2,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 0,
            "oi": None,
        }
        for timestamp, close in zip(times, prices)
    ])


def test_wilder_rsi_has_sma_seed_and_defined_flat_market_value():
    rising = pd.Series([100.0 + index for index in range(15)])
    result = rsi(rising, 14)
    assert result.iloc[:14].isna().all()
    assert result.iloc[14] == 100.0

    falling = rsi(pd.Series([200.0 - index for index in range(15)]), 14)
    assert falling.iloc[14] == 0.0

    flat = rsi(pd.Series([100.0] * 15), 14)
    assert flat.iloc[14] == 50.0


def test_manual_testing_returns_three_one_minute_series_with_rsi_only_fields():
    times = pd.date_range("2026-11-25 09:15", periods=130, freq="min", tz="Asia/Kolkata")
    spot = _candles(times, [25000.0 + index * 0.8 for index in range(len(times))])
    ce = _candles(times, [150.0 + index * 0.25 for index in range(len(times))])
    pe = _candles(times, [175.0 - index * 0.12 for index in range(len(times))])

    ce_contract = {
        "instrument_key": "CE-25000", "trading_symbol": "NIFTY 25000 CE",
        "strike": 25000.0, "option_type": "CE", "expiry": "2026-11-26",
        "lot_size": 65, "candle_count": len(ce),
    }
    pe_contract = {
        "instrument_key": "PE-25000", "trading_symbol": "NIFTY 25000 PE",
        "strike": 25000.0, "option_type": "PE", "expiry": "2026-11-26",
        "lot_size": 65, "candle_count": len(pe),
    }
    result = build_manual_testing_session(
        spot, ce, pe, trade_date="2026-11-25",
        ce_contract=ce_contract, pe_contract=pe_contract,
    )

    assert len(result["spot"]["candles"]) == 130
    assert len(result["ce"]["candles"]) == 130
    assert len(result["pe"]["candles"]) == 130
    assert result["spot"]["candles"][-1]["rsi"] is not None
    assert result["spot"]["candles"][-1]["rsi5m"] is not None
    assert result["ce"]["candles"][-1]["rsi"] is not None
    assert "previous_rsi" in result["ce"]["candles"][-1]
    assert "opposite_rsi" in result["pe"]["candles"][-1]
    assert "ema9" not in result["ce"]["candles"][-1]
    assert "relative_volume" not in result["ce"]["candles"][-1]
    assert result["rules"]["full_exit_at_option_rsi"] == 60.0
    assert result["rules"]["breakeven_at_option_rsi"] == 50.0
    assert result["rules"]["strategy_indicators"] == "RSI(14) only"


def test_manual_testing_requires_same_strike_and_expiry():
    times = pd.date_range("2026-11-25 09:15", periods=5, freq="min", tz="Asia/Kolkata")
    frame = _candles(times, [100.0 + index for index in range(5)])
    ce_contract = {"strike": 25000.0, "expiry": "2026-11-26"}
    pe_contract = {"strike": 25100.0, "expiry": "2026-11-26"}
    with pytest.raises(ValueError, match="same strike"):
        build_manual_testing_session(
            frame, frame, frame, trade_date="2026-11-25",
            ce_contract=ce_contract, pe_contract=pe_contract,
        )


def test_manual_chart_moves_full_stop_to_cost_at_rsi_50_then_exits_at_breakeven():
    frame = pd.DataFrame([
        {"timestamp": pd.Timestamp("2026-11-25T09:15:00+05:30"), "open": 100.0, "high": 102.0,
         "low": 99.0, "close": 101.0, "rsi": 35.0, "rsi_previous": 29.0, "entry_signal": True},
        {"timestamp": pd.Timestamp("2026-11-25T09:16:00+05:30"), "open": 101.0, "high": 103.0,
         "low": 100.0, "close": 102.0, "rsi": 50.0, "rsi_previous": 35.0, "entry_signal": False},
        {"timestamp": pd.Timestamp("2026-11-25T09:17:00+05:30"), "open": 101.0, "high": 103.0,
         "low": 100.0, "close": 101.0, "rsi": 48.0, "rsi_previous": 50.0, "entry_signal": False},
    ])
    markers, trades, stop_line = _simulate_option(frame, "CE")
    assert [marker["kind"] for marker in markers] == ["SIGNAL", "ENTRY", "EXIT"]
    assert trades[0]["exit_reason"] == "BREAKEVEN_STOP"
    assert stop_line[1] == 80.8
    assert stop_line[2] == 101.0
