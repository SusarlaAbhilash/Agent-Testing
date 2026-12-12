from pathlib import Path

HTML = Path(__file__).resolve().parents[1] / "astra" / "static" / "index.html"


def test_backtest_outputs_are_rendered_as_dashboard_not_raw_json():
    source = HTML.read_text(encoding="utf-8")
    assert "<pre" not in source.lower()
    assert "JSON.stringify" not in source
    for element_id in (
        "backtestResult",
        "rangeResult",
        "autoResult",
        "walkForwardResult",
        "topCeOi",
        "topPeOi",
    ):
        assert f'id="{element_id}"' in source
    for renderer in (
        "renderSingleReplay",
        "renderRangeDashboard",
        "renderAutoDashboard",
        "renderWalkForwardDashboard",
        "renderTradeTable",
        "renderRejectionCounts",
    ):
        assert f"function {renderer}" in source


def test_dashboard_has_trade_journal_and_performance_visuals():
    source = HTML.read_text(encoding="utf-8")
    assert "Trade journal" in source
    assert "Trade P&amp;L distribution" in source
    assert "Fold-by-fold results" in source
    assert "Training candidate comparison" in source
