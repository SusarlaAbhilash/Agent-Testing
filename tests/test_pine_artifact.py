from pathlib import Path

PINE = Path(__file__).resolve().parents[1] / "pine" / "ASTRA_NIFTY_Option_Tester_v6.pine"


def test_pine_tester_is_v6_and_long_option_only():
    source = PINE.read_text(encoding="utf-8")
    assert source.startswith("//@version=6")
    assert 'options = ["CE", "PE"]' in source
    assert "strategy.long" in source
    assert "strategy.short" not in source
    assert 'strategy.entry("NIFTY_OPTION_BUY"' in source


def test_pine_tester_uses_confirmed_5m_context_and_no_chain_fabrication():
    source = PINE.read_text(encoding="utf-8")
    assert "f_completed_five_minute_context" in source
    assert "lookahead = barmerge.lookahead_on" in source
    assert "close[1]" in source
    assert "OI / IV / GREEKS" in source
    assert "select paired chart" in source


def test_pine_tester_uses_only_rsi_50_breakeven_and_rsi_60_exit():
    for path in (PINE, PINE.with_name("ASTRA_NIFTY_Option_Tester_5m_v6.pine")):
        source = path.read_text(encoding="utf-8")
        assert 'input.float(50.0, "Move stop to cost when option RSI reaches"' in source
        assert 'input.float(60.0, "Exit when option RSI reaches"' in source
        assert 'strategy.exit("OPTION_STOP"' in source
        assert 'strategy.close("NIFTY_OPTION_BUY"' in source
        assert "immediately = true" in source
        for forbidden in ("target1Points", "target2Points", "trailStepPoints", "trailRunner",
                          "TARGET_1", "TARGET_2", "RUNNER_TRAIL", "firstExitQuantity",
                          "runnerQuantity", "firstTargetComplete"):
            assert forbidden not in source
        assert "strategy.short" not in source


def test_five_minute_pine_variant_requires_five_minute_option_chart():
    five_minute = PINE.with_name("ASTRA_NIFTY_Option_Tester_5m_v6.pine").read_text(encoding="utf-8")
    assert five_minute.startswith("//@version=6")
    assert 'request.security(niftySymbol, "5", f_five_minute_context()' in five_minute
    assert "timeframe.multiplier == 5" in five_minute
    assert "strategy.short" not in five_minute



def test_both_pine_versions_use_rsi_30_entry_rsi_50_cost_and_rsi_60_exit():
    for path in (PINE, PINE.with_name("ASTRA_NIFTY_Option_Tester_5m_v6.pine")):
        source = path.read_text(encoding="utf-8")
        assert "ta.crossover(optionRsi, 30)" in source
        assert 'input.float(50.0, "Move stop to cost when option RSI reaches"' in source
        assert 'input.float(60.0, "Exit when option RSI reaches"' in source
        assert "if optionRsi >= optionRsiBreakeven" in source
        assert "if optionRsi >= optionRsiExit" in source
        assert "oppositeRsiVeto" in source
        assert "strategy.short" not in source
