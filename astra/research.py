from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .backtest import run_date_range_backtest


DEFAULT_CANDIDATES = [
    {"stop_loss_pct": 15.0, "first_target_points": 10.0, "second_target_points": 20.0, "trail_step_points": 5.0},
    {"stop_loss_pct": 20.0, "first_target_points": 10.0, "second_target_points": 20.0, "trail_step_points": 5.0},
    {"stop_loss_pct": 25.0, "first_target_points": 10.0, "second_target_points": 20.0, "trail_step_points": 5.0},
    {"stop_loss_pct": 20.0, "first_target_points": 8.0, "second_target_points": 18.0, "trail_step_points": 5.0},
    {"stop_loss_pct": 20.0, "first_target_points": 12.0, "second_target_points": 25.0, "trail_step_points": 5.0},
    {"stop_loss_pct": 20.0, "first_target_points": 10.0, "second_target_points": 20.0, "trail_step_points": 7.5},
]


def _plus_months(value: date, months: int) -> date:
    return (pd.Timestamp(value) + pd.DateOffset(months=months)).date()


def _training_score(result: dict, minimum_trades: int) -> float | None:
    """Risk-adjusted, positive-only selector; no candidate is chosen on weak evidence."""
    trades = int(result.get("trades_count", 0))
    net = float(result.get("net_pnl", 0))
    pf = result.get("profit_factor")
    if trades < minimum_trades or net <= 0:
        return None
    if pf != "Infinity" and (pf is None or float(pf) < 1.0):
        return None
    drawdown = abs(float(result.get("max_drawdown", 0)))
    win_rate = float(result.get("win_rate_pct", 0)) / 100
    return (net / max(drawdown, 1.0)) * win_rate


def run_walk_forward(
    catalog,
    *,
    start_date: date,
    end_date: date,
    option_type: str,
    train_months: int = 3,
    test_months: int = 1,
    step_months: int = 1,
    strike_offset: int = 0,
    lots: int = 2,
    minimum_training_trades: int = 5,
    slippage_points_per_side: float = 0.0,
    charges_per_lot_round_trip: float = 0.0,
    candidates: list[dict] | None = None,
) -> dict:
    """Rolling out-of-sample parameter selection with no future-window data leakage."""
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    if train_months < 1 or test_months < 1 or step_months < test_months:
        raise ValueError("train/test months must be positive and step_months must be >= test_months")
    if minimum_training_trades < 1:
        raise ValueError("minimum_training_trades must be positive")
    if option_type not in ("CE", "PE"):
        raise ValueError("option_type must be CE or PE")

    parameter_grid = candidates or DEFAULT_CANDIDATES
    if not parameter_grid:
        raise ValueError("At least one parameter candidate is required")

    folds: list[dict] = []
    all_oos_trades: list[dict] = []
    cursor = start_date
    while True:
        train_start = cursor
        train_end = min(end_date, _plus_months(train_start, train_months) - timedelta(days=1))
        test_start = train_end + timedelta(days=1)
        if test_start > end_date:
            break
        test_end = min(end_date, _plus_months(test_start, test_months) - timedelta(days=1))

        scored_candidates = []
        for candidate_id, candidate in enumerate(parameter_grid, start=1):
            training = run_date_range_backtest(
                catalog,
                start_date=train_start,
                end_date=train_end,
                option_type=option_type,
                strike_offset=strike_offset,
                lots=lots,
                stop_loss_pct=float(candidate["stop_loss_pct"]),
                first_target_points=float(candidate["first_target_points"]),
                second_target_points=float(candidate["second_target_points"]),
                trail_step_points=float(candidate["trail_step_points"]),
                trail_after_second_target=True,
                slippage_points_per_side=slippage_points_per_side,
                charges_per_lot_round_trip=charges_per_lot_round_trip,
            )
            score = _training_score(training, minimum_training_trades)
            scored_candidates.append({
                "candidate_id": candidate_id,
                "parameters": candidate,
                "training_trades": int(training["trades_count"]),
                "training_net_pnl": float(training["net_pnl"]),
                "training_max_drawdown": float(training["max_drawdown"]),
                "training_win_rate_pct": float(training["win_rate_pct"]),
                "training_score": score,
            })

        eligible = [item for item in scored_candidates if item["training_score"] is not None]
        eligible.sort(key=lambda item: (item["training_score"], item["training_net_pnl"]), reverse=True)
        selected = eligible[0] if eligible else None

        if selected is None:
            testing = None
            test_trades = []
            fold_status = "NO_TRADE"
            reason = f"No candidate achieved positive training net P&L and at least {minimum_training_trades} training trades."
        else:
            testing = run_date_range_backtest(
                catalog,
                start_date=test_start,
                end_date=test_end,
                option_type=option_type,
                strike_offset=strike_offset,
                lots=lots,
                stop_loss_pct=float(selected["parameters"]["stop_loss_pct"]),
                first_target_points=float(selected["parameters"]["first_target_points"]),
                second_target_points=float(selected["parameters"]["second_target_points"]),
                trail_step_points=float(selected["parameters"]["trail_step_points"]),
                trail_after_second_target=True,
                slippage_points_per_side=slippage_points_per_side,
                charges_per_lot_round_trip=charges_per_lot_round_trip,
            )
            test_trades = testing["trades"]
            all_oos_trades.extend(test_trades)
            fold_status = "TESTED"
            reason = None

        folds.append({
            "train_start": train_start.isoformat(),
            "train_end": train_end.isoformat(),
            "test_start": test_start.isoformat(),
            "test_end": test_end.isoformat(),
            "status": fold_status,
            "reason": reason,
            "selected_candidate": selected,
            "candidate_scores": scored_candidates,
            "out_of_sample": None if testing is None else {
                key: testing[key] for key in (
                    "trades_count", "skipped_days", "win_rate_pct", "gross_pnl",
                    "net_pnl", "profit_factor", "max_drawdown", "average_mfe_points", "average_mae_points"
                )
            },
            "out_of_sample_trades": test_trades,
        })
        next_cursor = _plus_months(cursor, step_months)
        if next_cursor <= cursor:
            raise ValueError("step_months did not advance the walk-forward window")
        cursor = next_cursor
        if cursor >= end_date:
            break
        # Stop once the next training window would leave no unseen test interval.
        if _plus_months(cursor, train_months) > end_date:
            break

    net = sum(float(trade["net_pnl"]) for trade in all_oos_trades)
    gross = sum(float(trade["gross_pnl"]) for trade in all_oos_trades)
    wins = [trade for trade in all_oos_trades if float(trade["net_pnl"]) > 0]
    losses = [trade for trade in all_oos_trades if float(trade["net_pnl"]) < 0]
    positive = sum(float(trade["net_pnl"]) for trade in wins)
    negative = abs(sum(float(trade["net_pnl"]) for trade in losses))
    equity = pd.Series([float(trade["net_pnl"]) for trade in all_oos_trades], dtype=float).cumsum()
    drawdown = equity - equity.cummax() if not equity.empty else pd.Series(dtype=float)

    return {
        "status": "COMPLETED",
        "mode": "ROLLING_WALK_FORWARD_OUT_OF_SAMPLE",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "option_type": option_type,
        "train_months": train_months,
        "test_months": test_months,
        "step_months": step_months,
        "minimum_training_trades": minimum_training_trades,
        "strike_offset_from_daily_atm": strike_offset,
        "folds": len(folds),
        "tested_folds": sum(1 for fold in folds if fold["status"] == "TESTED"),
        "no_trade_folds": sum(1 for fold in folds if fold["status"] == "NO_TRADE"),
        "out_of_sample_trades": len(all_oos_trades),
        "out_of_sample_win_rate_pct": round(len(wins) / len(all_oos_trades) * 100, 2) if all_oos_trades else 0.0,
        "out_of_sample_gross_pnl": round(gross, 2),
        "out_of_sample_net_pnl": round(net, 2),
        "out_of_sample_profit_factor": round(positive / negative, 3) if negative else (None if not positive else "Infinity"),
        "out_of_sample_max_drawdown": round(float(drawdown.min()), 2) if not drawdown.empty else 0.0,
        "out_of_sample_trades_journal": all_oos_trades,
        "fold_results": folds,
        "limitations": [
            "Only completed training windows are used to select parameters; each test window is strictly later than its training window.",
            "The selector uses a fixed, small parameter grid and a minimum trade-count requirement; it is not a self-learning AI model.",
            "No-trade is returned when training evidence is insufficient or all candidate training results are non-positive.",
            "Only the first complete option-buy signal per day is taken by the underlying daily backtest.",
            "Brokerage, statutory charges and slippage are approximate unless configured; historical bid/ask, IV and Greeks are unavailable.",
            "Historical out-of-sample performance is not a forecast and does not prove future profitability.",
        ],
    }
