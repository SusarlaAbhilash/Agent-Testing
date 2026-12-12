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


def test_manual_testing_workspace_has_three_candle_and_rsi_charts():
    page = HTML.parent / "testing.html"
    source = page.read_text(encoding="utf-8")
    for element_id in (
        "tradeDate",
        "strikePair",
        "spotPriceChart",
        "spotRsiChart",
        "cePriceChart",
        "ceRsiChart",
        "pePriceChart",
        "peRsiChart",
        "ceChecks",
        "peChecks",
    ):
        assert f'id="{element_id}"' in source
    assert "/api/testing/session?" in source
    assert "BUY SIGNAL" in source
    assert "full_exit_at_option_rsi" in source
    assert "Inspect CE one-minute candle table" in source
    assert "Inspect PE one-minute candle table" in source



def test_dashboards_prepare_historical_index_before_loading_contracts():
    manual = (HTML.parent / "testing.html").read_text(encoding="utf-8")
    dashboard = HTML.read_text(encoding="utf-8")
    for source in (manual, dashboard):
        assert "/api/index/status" in source
        assert "/api/index/build" in source
        assert "waitForOptionIndex" in source
    assert "await waitForOptionIndex();" in manual
    assert "await waitForOptionIndex();" in dashboard
