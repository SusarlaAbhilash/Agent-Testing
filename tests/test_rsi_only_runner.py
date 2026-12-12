import pandas as pd

from astra.indicators import rsi
from scripts.run_rsi_only_one_year import execute_contract, rsi_entry_mask, wilder_rsi


def test_one_year_rsi_matches_shared_wilder_rsi_for_continuous_series():
    close = pd.Series([100 + i * 0.2 + (i % 4) * 0.1 for i in range(120)], dtype=float)
    expected = rsi(close, 14)
    actual = wilder_rsi(close, 14)
    pd.testing.assert_series_equal(actual, expected, check_names=False)


def test_first_candle_of_new_session_uses_previous_session_rsi():
    frame = pd.DataFrame({
        "timestamp": [
            "2026-05-04T15:29:00+05:30",
            "2026-05-05T09:15:00+05:30",
            "2026-05-05T09:16:00+05:30",
        ],
        "open": [100.0, 100.0, 101.0],
        "high": [101.0, 103.0, 104.0],
        "low": [99.0, 100.0, 100.5],
        "close": [100.0, 102.0, 103.0],
        "rsi": [28.0, 31.0, 61.0],
        "previous_rsi": [27.0, 28.0, 31.0],
        "opposite_rsi": [55.0, 60.0, 55.0],
    })
    mask = rsi_entry_mask(frame.iloc[[1]].reset_index(drop=True), frame["opposite_rsi"].iloc[[1]].reset_index(drop=True))
    assert bool(mask.iloc[0]) is True


def test_one_year_runner_enters_signal_close_and_exits_rsi60():
    frame = pd.DataFrame({
        "timestamp": [
            "2026-05-05T09:15:00+05:30",
            "2026-05-05T09:16:00+05:30",
        ],
        "open": [100.0, 102.0],
        "high": [103.0, 108.0],
        "low": [99.0, 101.0],
        "close": [102.0, 107.0],
        "rsi": [31.0, 60.0],
        "previous_rsi": [29.0, 31.0],
        "opposite_rsi": [60.0, 55.0],
    })
    frame["buy_signal"] = rsi_entry_mask(frame, frame["opposite_rsi"])
    contract = {
        "option_type": "CE", "strike": 25000.0, "expiry": "2026-05-28",
        "trading_symbol": "NIFTY 25000 CE", "instrument_key": "CE-25000", "lot_size": 65,
    }
    trades = execute_contract(
        frame, contract, "2026-05-05", lots=2, stop_loss_pct=20.0,
        breakeven_rsi=50.0, exit_rsi=60.0, slippage=0.0, charges=0.0,
    )
    assert len(trades) == 1
    assert trades[0]["entry_price"] == 102.0
    assert trades[0]["exit_price"] == 107.0
    assert trades[0]["exit_reason"] == "RSI_60_CROSS_EXIT"
    assert trades[0]["net_pnl"] == 650.0
