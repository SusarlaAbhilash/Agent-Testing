import pandas as pd

from astra.backtest import simulate_trade


def frame(rows):
    data = pd.DataFrame(rows)
    data["timestamp"] = pd.date_range("2026-05-04 09:15", periods=len(data), freq="min", tz="Asia/Kolkata").astype(str)
    if "option_open" not in data:
        data["option_open"] = data["option_close"]
    data["side"] = "CE"
    return data


def test_two_lot_scale_out_books_one_at_ten_and_one_at_twenty():
    data = frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": True, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": False, "option_open": 100, "option_close": 110, "option_high": 111, "option_low": 99, "option_rsi": 60},
        {"buy_signal": False, "option_open": 110, "option_close": 120, "option_high": 121, "option_low": 110, "option_rsi": 62},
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
        {"buy_signal": False, "option_open": 100, "option_close": 110, "option_high": 111, "option_low": 109, "option_rsi": 60},
        {"buy_signal": False, "option_open": 110, "option_close": 125, "option_high": 126, "option_low": 115, "option_rsi": 62},
        {"buy_signal": False, "option_open": 125, "option_close": 120, "option_high": 123, "option_low": 120, "option_rsi": 60},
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
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 115, "option_low": 70, "option_rsi": 55},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65)
    assert trade["exit_reason"] == "STOP_LOSS"
    assert trade["gross_pnl"] < 0


def test_no_signal_returns_none():
    data = frame([{"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55}])
    assert simulate_trade(data, lots=2, lot_size=65) is None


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
             "strike": 25000, "expiry": "2026-05-28", "lot_size": 65},
        ]

    def spot_candles(self, trade_date):
        return self.candles(25000, 2, 1000)

    def option_candles(self, trade_date, instrument_key):
        self.requested_key = instrument_key
        return self.candles(100, 1, 1000, option=True)

    @staticmethod
    def candles(start, step, volume, option=False):
        ts = pd.date_range("2026-05-04 09:15", periods=120, freq="min", tz="Asia/Kolkata")
        close = [start + i * step for i in range(len(ts))]
        return [{"timestamp": str(t), "open": p, "high": p + 2, "low": p - 2,
                 "close": p, "volume": volume, "oi": 10000 + i * 10}
                for i, (t, p) in enumerate(zip(ts, close))]


def test_range_backtest_selects_exact_mapped_expiry_and_real_contract_key():
    from datetime import date
    from astra.backtest import run_date_range_backtest

    catalog = FakeRangeCatalog()
    result = run_date_range_backtest(
        catalog, start_date=date(2026, 5, 4), end_date=date(2026, 5, 4),
        option_type="CE", strike_offset=0, lots=2,
    )
    assert catalog.requested_key == "right-expiry"
    assert result["mapping_days"] == 1
    assert result["trades_count"] == 0
    assert result["skipped_days"] == 1



def test_range_backtest_refuses_to_guess_when_daily_expiry_is_missing():
    from datetime import date
    from astra.backtest import run_date_range_backtest

    catalog = FakeRangeCatalog()
    catalog.mapping.loc[0, "expiry"] = None
    result = run_date_range_backtest(
        catalog, start_date=date(2026, 5, 4), end_date=date(2026, 5, 4),
        option_type="CE", strike_offset=0,
    )
    assert catalog.requested_key is None
    assert result["trades_count"] == 0
    assert "Exact expiry is missing" in result["skipped"][0]["reason"]

def test_backtest_enters_on_next_bar_open_not_signal_bar_close():
    data = frame([
        {"buy_signal": False, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": True, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 55},
        {"buy_signal": False, "option_open": 103, "option_close": 105, "option_high": 110, "option_low": 102, "option_rsi": 60},
        {"buy_signal": False, "option_open": 110, "option_close": 120, "option_high": 121, "option_low": 110, "option_rsi": 60},
    ])
    trade = simulate_trade(data, lots=1, lot_size=65, trail_after_second_target=False)
    assert trade["signal_bar_time"] == data.loc[1, "timestamp"]
    assert trade["signal_time"] == (pd.to_datetime(data.loc[1, "timestamp"], utc=True) + pd.Timedelta(minutes=1)).isoformat()
    assert trade["entry_time"] == data.loc[2, "timestamp"]
    assert trade["entry_price"] == 103
