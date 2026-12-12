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
        {"buy_signal": False, "option_open": 100, "option_close": 110, "option_high": 111, "option_low": 99, "option_rsi": 40},
        {"buy_signal": False, "option_open": 110, "option_close": 120, "option_high": 121, "option_low": 110, "option_rsi": 45},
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
        {"buy_signal": False, "option_open": 100, "option_close": 110, "option_high": 111, "option_low": 109, "option_rsi": 45},
        {"buy_signal": False, "option_open": 110, "option_close": 125, "option_high": 126, "option_low": 115, "option_rsi": 55},
        {"buy_signal": False, "option_open": 125, "option_close": 120, "option_high": 123, "option_low": 120, "option_rsi": 55},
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



def test_rsi_50_cross_moves_stop_to_cost_for_remaining_lot():
    data = frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 30},
        {"buy_signal": True, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 35},
        {"buy_signal": False, "option_open": 100, "option_close": 101, "option_high": 102, "option_low": 99, "option_rsi": 45},
        {"buy_signal": False, "option_open": 100, "option_close": 101, "option_high": 102, "option_low": 99, "option_rsi": 50},
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 48},
    ])
    trade = simulate_trade(data, lots=1, lot_size=65, first_target_points=100, second_target_points=200)
    assert trade is not None
    assert trade["breakeven_triggered"] is True
    assert trade["breakeven_time"] == data.loc[3, "timestamp"]
    assert trade["exit_reason"] == "BREAKEVEN_STOP"
    assert trade["exit_fills"][-1]["price"] == 100
    assert trade["gross_pnl"] == 0


def test_rsi_60_exits_remaining_quantity_at_close():
    data = frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 30},
        {"buy_signal": True, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 35},
        {"buy_signal": False, "option_open": 100, "option_close": 105, "option_high": 110, "option_low": 99, "option_rsi": 45},
        {"buy_signal": False, "option_open": 105, "option_close": 112, "option_high": 113, "option_low": 104, "option_rsi": 60},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65, first_target_points=10, second_target_points=100)
    assert trade is not None
    assert trade["exit_reason"] == "RSI_60_EXIT"
    assert [fill["reason"] for fill in trade["exit_fills"]] == ["TARGET_1", "RSI_60_EXIT"]
    assert trade["exit_fills"][-1]["price"] == 112


def test_first_target_alone_does_not_move_remaining_stop_to_cost():
    data = frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 30},
        {"buy_signal": True, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 35},
        {"buy_signal": False, "option_open": 100, "option_close": 110, "option_high": 111, "option_low": 99, "option_rsi": 40},
        {"buy_signal": False, "option_open": 100, "option_close": 90, "option_high": 101, "option_low": 79, "option_rsi": 45},
    ])
    trade = simulate_trade(data, lots=2, lot_size=65, first_target_points=10, second_target_points=100)
    assert trade is not None
    assert trade["exit_reason"] == "STOP_LOSS"
    assert trade["exit_fills"][0]["reason"] == "TARGET_1"
    assert trade["exit_fills"][-1]["price"] == 80


def test_automatic_scan_logs_pe_rsi_30_reclaim_blocked_by_ce_rsi_above_60():
    from datetime import date
    from astra.backtest import run_automatic_date_range_backtest

    day = "2026-05-04"
    timestamps = pd.date_range(day + " 09:15", periods=120, freq="min", tz="Asia/Kolkata")
    spot_close = [25000 + i * 5 for i in range(120)]
    spot = pd.DataFrame({
        "timestamp": timestamps.astype(str), "open": spot_close, "high": [x + 2 for x in spot_close],
        "low": [x - 2 for x in spot_close], "close": spot_close, "volume": [1000] * 120,
        "vwap_proxy": [x - 10 for x in spot_close],
    })
    pe_close = [300 - i * 1.4 for i in range(118)] + [158, 160]
    ce_close = [100 + i * 2 for i in range(120)]
    def option_rows(key, close_values):
        return pd.DataFrame({
            "timestamp": timestamps.astype(str), "instrument_key": key,
            "open": close_values, "high": [x + 1 for x in close_values],
            "low": [x - 1 for x in close_values], "close": close_values,
            "volume": [100] * 118 + [1000, 1000], "oi": [10000 + i * 10 for i in range(120)],
        })
    option_data = pd.concat([
        option_rows("PE-25000", pe_close), option_rows("CE-25000", ce_close),
        option_rows("PE-26000", [200] * 120), option_rows("CE-26000", [200] * 120),
    ], ignore_index=True)

    class AutoCatalog:
        mapping = pd.DataFrame([{
            "trade_date": day, "atm_strike": 25000, "strike_step": 50,
            "expiry": "2026-05-28", "strikes": "25000;25050",
        }])
        def available_contracts(self, trade_date, option_type):
            rows = [
                {"instrument_key": "PE-25000", "trading_symbol": "NIFTY 25000 PE",
                 "strike": 25000, "option_type": "PE", "expiry": "2026-05-28", "lot_size": 65},
                {"instrument_key": "CE-25000", "trading_symbol": "NIFTY 25000 CE",
                 "strike": 25000, "option_type": "CE", "expiry": "2026-05-28", "lot_size": 65},
                {"instrument_key": "PE-26000", "trading_symbol": "NIFTY 26000 PE",
                 "strike": 26000, "option_type": "PE", "expiry": "2026-05-28", "lot_size": 65},
                {"instrument_key": "CE-26000", "trading_symbol": "NIFTY 26000 CE",
                 "strike": 26000, "option_type": "CE", "expiry": "2026-05-28", "lot_size": 65},
            ]
            return [item for item in rows if item["option_type"] == option_type]
        def option_day_candles(self, trade_date):
            return option_data.copy()
        def spot_candles(self, trade_date):
            return spot.to_dict("records")
        def option_candles(self, trade_date, instrument_key):
            return option_data[option_data["instrument_key"] == instrument_key].drop(columns=["instrument_key"]).to_dict("records")

    result = run_automatic_date_range_backtest(
        AutoCatalog(), start_date=date(2026, 5, 4), end_date=date(2026, 5, 4),
        option_type="BOTH", min_option_premium=130,
    )
    assert result["scanned_contracts"] == 2
    assert result["rejection_counts"]["rsi_30_reclaim_opposite_side_trap"] >= 1
    trap = next(item for item in result["rejected_scenarios"]
                if item["reason_code"] == "RSI_30_RECLAIM_BLOCKED_OPPOSITE_RSI_60")
    assert trap["side"] == "PE"
    assert trap["opposite_side"] == "CE"
    assert trap["opposite_option_rsi"] >= 60


def test_rsi_50_cross_on_first_held_candle_moves_stop_to_cost():
    data = frame([
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 25},
        {"buy_signal": True, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 30},
        {"buy_signal": False, "option_open": 100, "option_close": 101, "option_high": 102, "option_low": 99, "option_rsi": 52},
        {"buy_signal": False, "option_open": 100, "option_close": 100, "option_high": 101, "option_low": 99, "option_rsi": 48},
    ])
    trade = simulate_trade(data, lots=1, lot_size=65, first_target_points=100, second_target_points=200)
    assert trade is not None
    assert trade["breakeven_triggered"] is True
    assert trade["breakeven_time"] == data.loc[2, "timestamp"]
    assert trade["exit_reason"] == "BREAKEVEN_STOP"
    assert trade["exit_fills"][-1]["price"] == 100


def test_single_contract_rejection_journal_records_next_open_below_130():
    from astra.backtest import collect_rejected_scenarios

    data = frame([
        {"buy_signal": False, "option_open": 150, "option_close": 150, "option_high": 151, "option_low": 149, "option_rsi": 25},
        {"buy_signal": True, "option_open": 150, "option_close": 151, "option_high": 152, "option_low": 149, "option_rsi": 30},
        {"buy_signal": False, "option_open": 125, "option_close": 126, "option_high": 128, "option_low": 124, "option_rsi": 35},
    ])
    scenarios = collect_rejected_scenarios(
        data, side="PE", strike=25000, expiry="2026-05-28", min_option_premium=130,
    )
    assert any(item["reason_code"] == "ENTRY_OPEN_BELOW_PREMIUM_FLOOR" for item in scenarios)
    rejected = next(item for item in scenarios if item["reason_code"] == "ENTRY_OPEN_BELOW_PREMIUM_FLOOR")
    assert rejected["option_premium"] == 125
