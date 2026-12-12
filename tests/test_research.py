from datetime import date

import pandas as pd

from astra.research import run_walk_forward


class FakeCatalog:
    mapping = pd.DataFrame()

def test_walk_forward_does_not_trade_when_training_evidence_is_too_small(monkeypatch):
    calls = []

    def fake_backtest(catalog, **kwargs):
        calls.append((kwargs["start_date"], kwargs["end_date"], kwargs["stop_loss_pct"]))
        if kwargs["start_date"] == date(2026, 1, 1):
            return {"trades_count": 2, "net_pnl": 1000, "max_drawdown": -100,
                    "win_rate_pct": 100, "profit_factor": "Infinity", "trades": []}
        raise AssertionError("A test window must not run when no training candidate qualifies.")

    monkeypatch.setattr("astra.research.run_date_range_backtest", fake_backtest)
    result = run_walk_forward(
        FakeCatalog(), start_date=date(2026, 1, 1), end_date=date(2026, 4, 30),
        option_type="CE", train_months=3, test_months=1, step_months=1,
        minimum_training_trades=5,
    )
    assert result["no_trade_folds"] == 1
    assert result["out_of_sample_trades"] == 0
    assert len(calls) == 6


def test_walk_forward_selects_only_from_training_and_tests_later_window(monkeypatch):
    windows = []

    def fake_backtest(catalog, **kwargs):
        windows.append((kwargs["start_date"], kwargs["end_date"], kwargs["stop_loss_pct"]))
        training = kwargs["start_date"] == date(2026, 1, 1)
        if training:
            trades = 10
            net = {15.0: 1200, 20.0: 2500, 25.0: 1800}.get(kwargs["stop_loss_pct"], 1000)
            drawdown = {15.0: -500, 20.0: -400, 25.0: -600}.get(kwargs["stop_loss_pct"], -700)
            return {"trades_count": trades, "net_pnl": net, "max_drawdown": drawdown,
                    "win_rate_pct": 60, "profit_factor": 1.5, "trades": []}
        assert kwargs["start_date"] == date(2026, 4, 1)
        assert kwargs["end_date"] == date(2026, 4, 30)
        assert kwargs["stop_loss_pct"] == 20.0
        trade = {"net_pnl": 200, "gross_pnl": 200, "mfe_points": 15, "mae_points": 5}
        return {"trades_count": 1, "skipped_days": 0, "win_rate_pct": 100,
                "gross_pnl": 200, "net_pnl": 200, "profit_factor": "Infinity",
                "max_drawdown": 0, "average_mfe_points": 15, "average_mae_points": 5,
                "trades": [trade]}

    monkeypatch.setattr("astra.research.run_date_range_backtest", fake_backtest)
    result = run_walk_forward(
        FakeCatalog(), start_date=date(2026, 1, 1), end_date=date(2026, 4, 30),
        option_type="CE", train_months=3, test_months=1, step_months=1,
        minimum_training_trades=5,
        candidates=[
            {"stop_loss_pct": 15, "first_target_points": 10, "second_target_points": 20, "trail_step_points": 5},
            {"stop_loss_pct": 20, "first_target_points": 10, "second_target_points": 20, "trail_step_points": 5},
            {"stop_loss_pct": 25, "first_target_points": 10, "second_target_points": 20, "trail_step_points": 5},
        ],
    )
    assert result["tested_folds"] == 1
    assert result["fold_results"][0]["selected_candidate"]["parameters"]["stop_loss_pct"] == 20
    assert result["out_of_sample_net_pnl"] == 200
    assert windows[-1][0] == date(2026, 4, 1)
