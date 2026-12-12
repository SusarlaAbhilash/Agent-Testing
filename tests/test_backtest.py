import pandas as pd

from astra.backtest import build_signal_frame, simulate_trade


def test_rsi_only_entry_accepts_exactly_60_on_opposite_option_and_green_candle():
    times = pd.date_range("2026-05-04 09:15", periods=18, freq="min", tz="Asia/Kolkata")
    selected = pd.DataFrame({
        "timestamp": times,
        "open": [100.0] * 18,
        "high": [102.0] * 18,
        "low": [99.0] * 18,
        "close": [100.0] * 17 + [101.0],
        "rsi": [25.0] * 16 + [30.0, 31.0],
    })
    opposite = pd.DataFrame({
        "timestamp": times,
        "open": [100.0] * 18,
        "high": [102.0] * 18,
        "low": [99.0] * 18,
        "close": [100.0] * 18,
        "rsi": [55.0] * 17 + [60.0],
    })
    scan = build_signal_frame(pd.DataFrame(), selected, "PE", opposite_option=opposite)
    assert scan.iloc[-1]["candidate_signal"] is True or bool(scan.iloc[-1]["candidate_signal"])
    assert bool(scan.iloc[-1]["buy_signal"]) is True
    assert scan.iloc[-1]["opposite_option_rsi"] == 60.0


def test_rsi_only_entry_blocks_opposite_rsi_above_60_and_missing_opposite():
    times = pd.date_range("2026-05-04 09:15", periods=18, freq="min", tz="Asia/Kolkata")
    selected = pd.DataFrame({
        "timestamp": times, "open": [100.0] * 17 + [99.0],
        "high": [102.0] * 18, "low": [98.0] * 18,
        "close": [100.0] * 17 + [101.0], "rsi": [25.0] * 16 + [30.0, 31.0],
    })
    opposite = pd.DataFrame({
        "timestamp": times, "open": [100.0] * 18, "high": [102.0] * 18,
        "low": [98.0] * 18, "close": [100.0] * 18, "rsi": [55.0] * 17 + [60.01],
    })
    vetoed = build_signal_frame(pd.DataFrame(), selected, "PE", opposite_option=opposite)
    assert bool(vetoed.iloc[-1]["candidate_signal"])
    assert bool(vetoed.iloc[-1]["opposite_rsi_veto"])
    assert not bool(vetoed.iloc[-1]["buy_signal"])

    missing = build_signal_frame(pd.DataFrame(), selected, "PE", opposite_option=None)
    assert bool(missing.iloc[-1]["opposite_rsi_missing_signal"])
    assert not bool(missing.iloc[-1]["buy_signal"])


def test_rsi_only_entry_requires_green_signal_candle():
    times = pd.date_range("2026-05-04 09:15", periods=18, freq="min", tz="Asia/Kolkata")
    selected = pd.DataFrame({
        "timestamp": times, "open": [100.0] * 18,
        "high": [102.0] * 18, "low": [98.0] * 18,
        "close": [100.0] * 18, "rsi": [25.0] * 16 + [30.0, 31.0],
    })
    opposite = pd.DataFrame({
        "timestamp": times, "open": [100.0] * 18,
        "high": [102.0] * 18, "low": [98.0] * 18,
        "close": [100.0] * 18, "rsi": [55.0] * 18,
    })
    scan = build_signal_frame(pd.DataFrame(), selected, "CE", opposite_option=opposite)
    assert bool(scan.iloc[-1]["option_rsi_30_reclaim"])
    assert not bool(scan.iloc[-1]["green_candle"])
    assert not bool(scan.iloc[-1]["buy_signal"])


def make_trade_frame(rows):
    data = pd.DataFrame(rows)
    data["timestamp"] = pd.date_range(
        "2026-05-04 09:15", periods=len(data), freq="min", tz="Asia/Kolkata"
    ).astype(str)
    data["side"] = "CE"
    return data


def test_backtest_enters_at_confirmed_signal_candle_close():
    data = make_trade_frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 25},
        {"buy_signal": True, "option_close": 103, "option_high": 105, "option_low": 101, "option_rsi": 31,
         "option_open": 101, "opposite_option_rsi": 55},
        {"buy_signal": False, "option_close": 108, "option_high": 111, "option_low": 102, "option_rsi": 45},
        {"buy_signal": False, "option_close": 115, "option_high": 116, "option_low": 110, "option_rsi": 60},
    ])
    trade = simulate_trade(data, lots=1, lot_size=65)
    assert trade is not None
    assert trade["signal_bar_time"] == data.loc[1, "timestamp"]
    assert trade["entry_time"] == data.loc[1, "timestamp"]
    assert trade["entry_price"] == 103.0
    assert trade["exit_time"] == data.loc[3, "timestamp"]
    assert trade["exit_reason"] == "RSI_60_EXIT"
    assert trade["exit_price"] == 115.0


def test_rsi_50_moves_full_position_stop_to_cost_and_exits_on_retrace():
    data = make_trade_frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 25},
        {"buy_signal": True, "option_open": 99, "option_close": 100, "option_high": 102, "option_low": 99, "option_rsi": 35,
         "opposite_option_rsi": 55},
        {"buy_signal": False, "option_open": 100, "option_close": 101, "option_high": 102, "option_low": 99, "option_rsi": 50},
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 48},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65)
    assert trade is not None
    assert trade["breakeven_triggered"] is True
    assert trade["breakeven_time"] == data.loc[2, "timestamp"]
    assert trade["exit_reason"] == "BREAKEVEN_STOP"
    assert trade["exit_price"] == 100
    assert trade["exit_fills"][0]["lots"] == 2
    assert trade["gross_pnl"] == 0


def test_initial_protective_stop_remains_until_rsi_50():
    data = make_trade_frame([
        {"buy_signal": True, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 35,
         "opposite_option_rsi": 55},
        {"buy_signal": False, "option_open": 100, "option_close": 80, "option_high": 101, "option_low": 79, "option_rsi": 45},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65)
    assert trade is not None
    assert trade["exit_reason"] == "STOP_LOSS"
    assert trade["gross_pnl"] < 0


def test_rsi_already_above_60_on_entry_does_not_exit_again_without_a_new_cross():
    data = make_trade_frame([
        {"buy_signal": True, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 61,
         "opposite_option_rsi": 55},
        {"buy_signal": False, "option_open": 100, "option_close": 105, "option_high": 107, "option_low": 102, "option_rsi": 65},
        {"buy_signal": False, "option_open": 105, "option_close": 106, "option_high": 108, "option_low": 103, "option_rsi": 67},
    ])
    trade = simulate_trade(data, lots=1, lot_size=65)
    assert trade is not None
    assert trade["exit_reason"] == "SESSION_END"


def test_no_signal_returns_none():
    data = make_trade_frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
    ])
    assert simulate_trade(data, lots=2, lot_size=65) is None
