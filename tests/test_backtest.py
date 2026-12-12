from datetime import date

import pandas as pd
import pytest

import astra.backtest as backtest
from astra.backtest import build_signal_frame, run_automatic_date_range_backtest, run_date_range_backtest, simulate_trade


def _times(count=5):
    return pd.date_range("2026-05-04 09:15", periods=count, freq="min", tz="Asia/Kolkata")


def _trade_frame(rows):
    frame = pd.DataFrame(rows)
    frame["timestamp"] = _times(len(frame)).astype(str)
    frame["side"] = "CE"
    return frame


def test_entry_is_signal_candle_close_not_next_candle_open():
    data = _trade_frame([
        {"buy_signal": False, "option_open": 99, "option_close": 100, "option_high": 101, "option_low": 98, "option_rsi": 25},
        {"buy_signal": True, "option_open": 100, "option_close": 104, "option_high": 106, "option_low": 99, "option_rsi": 35},
        {"buy_signal": False, "option_open": 130, "option_close": 132, "option_high": 135, "option_low": 125, "option_rsi": 45},
        {"buy_signal": False, "option_open": 132, "option_close": 140, "option_high": 142, "option_low": 131, "option_rsi": 60},
    ])
    trade = simulate_trade(data, lots=1, lot_size=65)
    assert trade is not None
    assert trade["entry_price"] == 104
    assert trade["entry_time"] == (
        pd.to_datetime(data.loc[1, "timestamp"], utc=True) + pd.Timedelta(minutes=1)
    ).isoformat()


def test_initial_protective_stop_applies_until_rsi_50():
    data = _trade_frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 30},
        {"buy_signal": True, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 35},
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 70, "option_rsi": 45},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65)
    assert trade["exit_reason"] == "STOP_LOSS"
    assert trade["gross_pnl"] < 0


def test_rsi_50_moves_full_position_stop_to_cost_and_no_price_target_exists():
    data = _trade_frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 25},
        {"buy_signal": True, "option_open": 100, "option_close": 102, "option_high": 103, "option_low": 99, "option_rsi": 35},
        {"buy_signal": False, "option_open": 102, "option_close": 120, "option_high": 130, "option_low": 101, "option_rsi": 45},
        {"buy_signal": False, "option_open": 120, "option_close": 125, "option_high": 130, "option_low": 119, "option_rsi": 50},
        {"buy_signal": False, "option_open": 125, "option_close": 123, "option_high": 126, "option_low": 102, "option_rsi": 48},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65)
    assert trade["entry_price"] == 102
    assert bool(trade["breakeven_triggered"]) is True
    assert trade["exit_reason"] == "BREAKEVEN_STOP"
    assert trade["exit_fills"][0]["price"] == 102
    assert trade["exit_fills"][0]["lots"] == 2
    assert trade["gross_pnl"] == 0


def test_rsi_60_cross_exits_full_position_at_confirmed_candle_close():
    data = _trade_frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 25},
        {"buy_signal": True, "option_open": 100, "option_close": 105, "option_high": 106, "option_low": 99, "option_rsi": 35},
        {"buy_signal": False, "option_open": 105, "option_close": 112, "option_high": 114, "option_low": 104, "option_rsi": 55},
        {"buy_signal": False, "option_open": 112, "option_close": 125, "option_high": 127, "option_low": 111, "option_rsi": 60},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65)
    assert trade["exit_reason"] == "RSI_60_EXIT"
    assert trade["exit_price"] == 125 if "exit_price" in trade else trade["exit_fills"][0]["price"] == 125
    assert trade["exit_fills"][0]["price"] == 125
    assert trade["exit_fills"][0]["lots"] == 2


def test_no_signal_returns_no_trade():
    data = _trade_frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
    ])
    assert simulate_trade(data, lots=2, lot_size=65) is None


def test_signal_frame_uses_only_rsi_green_candle_and_opposite_rsi(monkeypatch):
    times = _times(4)
    selected = pd.DataFrame({
        "timestamp": times.astype(str),
        "open": [100, 100, 100, 100],
        "high": [102, 103, 102, 104],
        "low": [99, 99, 99, 99],
        "close": [100, 102, 99, 103],
        "test_rsi": [29, 31, 34, 31],
        "volume": [0, 0, 0, 0],
        "oi": [None, None, None, None],
    })
    opposite = pd.DataFrame({
        "timestamp": times.astype(str),
        "open": [100] * 4, "high": [101] * 4, "low": [99] * 4,
        "close": [100] * 4, "test_rsi": [80, 60, 61, 60],
        "volume": [0] * 4, "oi": [None] * 4,
    })

    def fake_add(frame):
        out = frame.copy()
        out["rsi_option"] = out["test_rsi"]
        return out

    monkeypatch.setattr(backtest, "add_option_indicators", fake_add)
    result = build_signal_frame(pd.DataFrame(), selected, "CE", opposite_option=opposite)
    # Candle 1: RSI 29 -> 31, green, opposite exactly 60: allowed.
    # Candle 2: no new reclaim.
    # Candle 3: RSI 34 -> 31 is not a reclaim.
    assert result["candidate_signal"].tolist() == [False, True, False, False]
    assert result["buy_signal"].tolist() == [False, True, False, False]
    assert result.loc[1, "opposite_option_rsi"] == 60
    assert result["regime"].eq("RSI_ONLY").all()
    forbidden = {"ema_9", "vwap", "adx_5m", "relative_volume", "oi_change", "breakout_level"}
    assert forbidden.isdisjoint(set(result.columns))


def test_opposite_option_rsi_strictly_above_60_blocks_exact_rsi_reclaim(monkeypatch):
    times = _times(2)
    selected = pd.DataFrame({
        "timestamp": times.astype(str), "open": [100, 100], "high": [101, 103],
        "low": [99, 99], "close": [100, 102], "test_rsi": [30, 31],
        "volume": [0, 0], "oi": [None, None],
    })
    opposite = selected.copy()
    opposite["test_rsi"] = [61, 61]

    monkeypatch.setattr(backtest, "add_option_indicators", lambda f: f.assign(rsi_option=f["test_rsi"]))
    result = build_signal_frame(pd.DataFrame(), selected, "PE", opposite_option=opposite)
    assert result["candidate_signal"].tolist() == [False, True]
    assert result["buy_signal"].tolist() == [False, False]
    assert bool(result.loc[1, "opposite_rsi_veto"]) is True


def test_red_candle_does_not_create_entry_even_when_rsi_reclaims_30(monkeypatch):
    times = _times(2)
    selected = pd.DataFrame({
        "timestamp": times.astype(str), "open": [100, 103], "high": [101, 104],
        "low": [99, 99], "close": [100, 102], "test_rsi": [29, 31],
        "volume": [0, 0], "oi": [None, None],
    })
    opposite = selected.assign(test_rsi=[45, 45])
    monkeypatch.setattr(backtest, "add_option_indicators", lambda f: f.assign(rsi_option=f["test_rsi"]))
    result = build_signal_frame(pd.DataFrame(), selected, "CE", opposite_option=opposite)
    assert bool(result.loc[1, "option_rsi_30_reclaim"]) is True
    assert bool(result.loc[1, "green_candle"]) is False
    assert bool(result.loc[1, "buy_signal"]) is False


class FakeRangeCatalog:
    def __init__(self):
        self.requested_key = None
        self.mapping = pd.DataFrame([{
            "trade_date": "2026-05-04", "atm_strike": 25000, "strike_step": 50, "expiry": "2026-05-28"
        }])

    def available_contracts(self, trade_date, option_type):
        return [
            {"instrument_key": "wrong-expiry", "trading_symbol": "wrong", "strike": 25000,
             "expiry": "2026-05-21", "lot_size": 65},
            {"instrument_key": "right-expiry", "trading_symbol": "NIFTY 25000 CE 28 MAY",
             "strike": 25000, "option_type": option_type, "expiry": "2026-05-28", "lot_size": 65},
        ]

    def spot_candles(self, trade_date):
        return _history_candles()

    def option_candles(self, trade_date, instrument_key):
        self.requested_key = instrument_key
        return _history_candles(option=True)

    @staticmethod
    def candles(start, step, volume, option=False):
        return _history_candles(option=option)


def _history_candles(option=False):
    ts = _times(120)
    close = [100 + i * 0.1 for i in range(len(ts))] if option else [25000 + i for i in range(len(ts))]
    return [{
        "timestamp": str(t), "open": p - 0.1, "high": p + 1, "low": p - 1,
        "close": p, "volume": 1000, "oi": 10000 + i,
    } for i, (t, p) in enumerate(zip(ts, close))]


def test_range_backtest_selects_exact_mapped_expiry_and_real_contract_key():
    catalog = FakeRangeCatalog()
    result = run_date_range_backtest(
        catalog, start_date=date(2026, 5, 4), end_date=date(2026, 5, 4),
        option_type="CE", strike_offset=0, lots=2,
    )
    assert catalog.requested_key == "right-expiry"
    assert result["mapping_days"] == 1


def test_range_backtest_refuses_to_guess_when_daily_expiry_is_missing():
    catalog = FakeRangeCatalog()
    catalog.mapping.loc[0, "expiry"] = None
    result = run_date_range_backtest(
        catalog, start_date=date(2026, 5, 4), end_date=date(2026, 5, 4),
        option_type="CE", strike_offset=0,
    )
    assert catalog.requested_key is None
    assert result["trades_count"] == 0
    assert "Exact expiry is missing" in result["skipped"][0]["reason"]


def test_automatic_scan_logs_only_confirmed_opposite_rsi_trap(monkeypatch):
    day = "2026-05-04"
    ts = _times(3)
    class AutoCatalog:
        mapping = pd.DataFrame([{
            "trade_date": day, "atm_strike": 25000, "strike_step": 50,
            "expiry": "2026-05-28", "strikes": "25000",
        }])
        def available_contracts(self, trade_date, option_type):
            rows = [
                {"instrument_key":"PE-25000", "trading_symbol":"NIFTY 25000 PE",
                 "strike":25000, "option_type":"PE", "expiry":"2026-05-28", "lot_size":65},
                {"instrument_key":"CE-25000", "trading_symbol":"NIFTY 25000 CE",
                 "strike":25000, "option_type":"CE", "expiry":"2026-05-28", "lot_size":65},
            ]
            return [r for r in rows if r["option_type"] == option_type]
        def spot_candles(self, trade_date):
            return []
        def option_candles(self, trade_date, instrument_key):
            return []

    def fake_build(spot, option, side, **kwargs):
        return pd.DataFrame([{
            "timestamp": ts[1], "candidate_signal": True, "option_rsi_30_reclaim": True,
            "green_candle": True, "option_rsi": 31.0, "opposite_option_rsi": 61.0,
            "opposite_rsi_missing_signal": False, "opposite_rsi_rejected_signal": True,
            "rsi_30_reclaim_blocked": True, "buy_signal": False,
        }])
    monkeypatch.setattr(backtest, "build_signal_frame", fake_build)
    result = run_automatic_date_range_backtest(
        AutoCatalog(), start_date=date(2026, 5, 4), end_date=date(2026, 5, 4),
        option_type="BOTH",
    )
    assert result["trades_count"] == 0
    assert result["rejection_counts"]["rsi_30_reclaim_opposite_side_trap"] == 2
    assert all(x["reason_code"] == "RSI_30_RECLAIM_BLOCKED_OPPOSITE_RSI_ABOVE_60"
               for x in result["rejected_scenarios"])
