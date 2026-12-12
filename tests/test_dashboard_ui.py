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



def test_every_dashboard_button_has_a_click_handler_and_api_endpoint():
    dashboard = HTML.read_text(encoding="utf-8")
    manual = (HTML.parent / "testing.html").read_text(encoding="utf-8")
    for page in (dashboard, manual):
        import re
        button_ids = re.findall(r'<button[^>]*id=["']([^"']+)["']', page)
        for button_id in button_ids:
            assert re.search(
                rf'getElementById\(["']{re.escape(button_id)}["']\)|\$\(["']{re.escape(button_id)}["']\)',
                page,
            )
            assert re.search(
                rf'["']{re.escape(button_id)}["']\.addEventListener\(["']click["']',
                page,
            ), f"Button {button_id} has no click handler."
    assert "min_option_premium:el('minOptionPremium').value" in dashboard
    assert "stop_loss_pct:el('stopPct').value" in dashboard
    assert "breakeven_rsi:el('rsiBreakeven').value" in dashboard
    assert "exit_rsi:el('rsiExit').value" in dashboard
    assert "selectionRequestSequence" in dashboard
    assert "resetWorkspace()" in manual
    assert "pairRequestSequence" in manual


def test_frontend_api_paths_exist_in_fastapi_router():
    from astra.api import app

    registered = {route.path for route in app.routes}
    required = {
        "/api/health", "/api/index/status", "/api/index/build", "/api/dates",
        "/api/strikes", "/api/candles/spot", "/api/candles/option",
        "/api/testing/session", "/api/chain/snapshot", "/api/analyze",
        "/api/backtest/contract", "/api/backtest/range",
        "/api/backtest/auto-range", "/api/research/walk-forward",
        "/api/capabilities",
    }
    assert required <= registered
