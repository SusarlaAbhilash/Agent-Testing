import pandas as pd

from astra.backtest import simulate_trade


def frame(rows):
    data = pd.DataFrame(rows)
    data["timestamp"] = pd.date_range("2026-05-04 09:15", periods=len(data), freq="min", tz="Asia/Kolkata").astype(str)
    data["side"] = "CE"
    return data


def test_two_lot_scale_out_books_one_at_ten_and_one_at_twenty():
    data = frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": True, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": False, "option_close": 110, "option_high": 111, "option_low": 109, "option_rsi": 60},
        {"buy_signal": False, "option_close": 120, "option_high": 121, "option_low": 110, "option_rsi": 62},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65, trail_after_second_target=False)
    assert [fill["reason"] for fill in trade["exit_fills"]] == ["TARGET_1", "TARGET_2"]
    assert [fill["lots"] for fill in trade["exit_fills"]] == [1, 1]
    assert trade["gross_pnl"] == 1950
    assert trade["mfe_points"] == 21
    assert trade["mae_points"] == 1


def test_trailing_runner_uses_five_point_ratchets():
    data = frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": True, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": False, "option_close": 110, "option_high": 111, "option_low": 109, "option_rsi": 60},
        {"buy_signal": False, "option_close": 125, "option_high": 126, "option_low": 115, "option_rsi": 62},
        {"buy_signal": False, "option_close": 120, "option_high": 123, "option_low": 120, "option_rsi": 60},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65, trail_after_second_target=True)
    assert trade["trailing_activated"] is True
    assert trade["exit_reason"] == "TRAILING_STOP"
    assert trade["exit_fills"][-1]["price"] == 120
    assert trade["gross_pnl"] == 1950


def test_stop_precedes_target_on_ambiguous_minute_bar():
    data = frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": True, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": False, "option_close": 100, "option_high": 115, "option_low": 70, "option_rsi": 55},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65)
    assert trade["exit_reason"] == "STOP_LOSS"
    assert trade["gross_pnl"] < 0


def test_no_signal_returns_none():
    data = frame([{"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55}])
    assert simulate_trade(data, lots=2, lot_size=65) is None
