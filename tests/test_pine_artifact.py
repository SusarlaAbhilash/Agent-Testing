from pathlib import Path

PINE_1M = Path(__file__).resolve().parents[1] / "pine" / "ASTRA_NIFTY_Option_Tester_v6.pine"
PINE_5M = Path(__file__).resolve().parents[1] / "pine" / "ASTRA_NIFTY_Option_Tester_5m_v6.pine"


def test_both_pine_scripts_are_v6_long_option_buyers():
    for path in (PINE_1M, PINE_5M):
        source = path.read_text(encoding="utf-8")
        assert source.startswith("//@version=6")
        assert 'options = ["CE", "PE"]' in source
        assert "strategy.long" in source
        assert "strategy.short" not in source
        assert 'strategy.entry("NIFTY_OPTION_BUY"' in source


def test_built_in_pine_strategy_uses_only_option_rsi_and_green_candle():
    forbidden_calls = (
        "ta.ema(", "ta.vwap(", "ta.macd(", "ta.dmi(", "ta.atr(",
        "ta.sma(", "ta.highest(", "ta.lowest(",
    )
    for path in (PINE_1M, PINE_5M):
        source = path.read_text(encoding="utf-8")
        for call in forbidden_calls:
            assert call not in source, f"{path.name} contains forbidden indicator/filter {call}"
        assert "ta.rsi(close, 14)" in source
        assert "previousOptionRsi <= 30.0 and optionRsi > 30.0" in source
        assert "close > open" in source
        assert "oppositeOptionRsi <= 60.0" in source
        assert "strategy.position_size" in source


def test_pine_exact_opposite_rsi_boundary_and_missing_data_are_handled():
    for path in (PINE_1M, PINE_5M):
        source = path.read_text(encoding="utf-8")
        assert "oppositeRsiAvailable" in source
        assert "oppositeOptionTime == time" in source
        assert "oppositeOptionRsi <= 60.0" in source
        assert "oppositeOptionRsi >" not in source or "oppositeOptionRsi > 60" not in source
        assert "oppositeOptionRsi >= 60" not in source


def test_full_position_rsi_50_breakeven_and_rsi_60_exit_no_targets():
    forbidden = (
        "target1Points", "target2Points", "trailStepPoints", "trailRunner",
        "TARGET_1", "TARGET_2", "RUNNER_TRAIL", "firstExitQuantity",
        "runnerQuantity", "firstTargetComplete",
    )
    for path in (PINE_1M, PINE_5M):
        source = path.read_text(encoding="utf-8")
        assert 'input.float(50.0, "Move stop to entry at option RSI"' in source
        assert 'input.float(60.0, "Exit at option RSI"' in source
        assert 'strategy.exit(' in source
        assert 'strategy.close("NIFTY_OPTION_BUY"' in source
        assert "previousOptionRsi < exitRsi and optionRsi >= exitRsi" in source
        for token in forbidden:
            assert token not in source
