from pathlib import Path

PINE = Path(__file__).resolve().parents[1] / "pine" / "ASTRA_NIFTY_Option_Tester_v6.pine"
PINE_5M = PINE.with_name("ASTRA_NIFTY_Option_Tester_5m_v6.pine")


def test_pine_versions_are_v6_long_option_only_and_use_signal_close():
    for path in (PINE, PINE_5M):
        source = path.read_text(encoding="utf-8")
        assert source.startswith("//@version=6")
        assert 'strategy.entry("RSI_OPTION_BUY", strategy.long' in source
        assert "strategy.short" not in source
        assert "process_orders_on_close = true" in source
        assert "barstate.isconfirmed" in source


def test_pine_entry_uses_only_rsi30_green_candle_and_paired_opposite_rsi():
    for path in (PINE, PINE_5M):
        source = path.read_text(encoding="utf-8")
        assert "ta.rsi(close, rsiLength)" in source
        assert "optionRsi[1] <= entryLevel and optionRsi > entryLevel" in source
        assert "close > open" in source
        assert "oppositeRsi <= oppositeMax" in source
        assert "oppositeDataAvailable" in source
        assert "bool longSignal = barstate.isconfirmed and rsi30Reclaim and greenSignalCandle and oppositeRsiAllowed" in source


def test_pine_uses_rsi50_cost_stop_and_rsi60_full_position_exit_only():
    for path in (PINE, PINE_5M):
        source = path.read_text(encoding="utf-8")
        assert 'input.float(50.0, "Move stop to entry when RSI reaches"' in source
        assert 'input.float(60.0, "Exit full position when RSI reaches"' in source
        assert "if barstate.isconfirmed and optionRsi >= breakevenLevel" in source
        assert 'strategy.exit(' in source
        assert '"RSI_PROTECTIVE_STOP"' in source
        assert 'strategy.close("RSI_OPTION_BUY"' in source
        assert 'comment = "RSI 60 exit"' in source
        for forbidden in (
            "ta.ema(", "ta.vwap(", "ta.dmi(", "ta.atr(",
            "breakout", "relativeVolume", "target1", "target2",
            "strategy.short", "strategy.order",
        ):
            assert forbidden not in source.lower()


def test_pine_five_minute_variant_is_separate_and_uses_chart_timeframe_rsi():
    one = PINE.read_text(encoding="utf-8")
    five = PINE_5M.read_text(encoding="utf-8")
    assert one != five
    assert "· 5m" in five
    assert "timeframe.period" in five
    assert "ta.rsi(close, rsiLength)" in five
