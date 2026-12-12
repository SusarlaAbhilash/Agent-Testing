from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from astra import config
from astra.backtest import build_signal_frame, simulate_trade
from astra.data import DataCatalog
from scripts.build_option_index import build_partitioned_index


def iso_date(value):
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date().isoformat()


def local_time(value):
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    return "" if pd.isna(parsed) else parsed.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")


def exit_average_price(trade):
    fills = trade.get("exit_fills") or []
    quantity = sum(int(fill.get("lots", 0)) for fill in fills)
    if not quantity:
        return None
    return round(sum(float(fill["price"]) * int(fill["lots"]) for fill in fills) / quantity, 4)


def trade_record(trade, contract, day, mode):
    result = dict(trade)
    result.update({
        "trade_date": day,
        "side": contract["option_type"],
        "strike": float(contract["strike"]),
        "expiry": iso_date(contract["expiry"]),
        "trading_symbol": contract["trading_symbol"],
        "instrument_key": contract["instrument_key"],
        "mode": mode,
        "signal_time_ist": local_time(trade.get("signal_bar_time")),
        "entry_time_ist": local_time(trade.get("entry_time")),
        "exit_time_ist": local_time(trade.get("exit_time")),
        "exit_price": exit_average_price(trade),
        "entry_notional": round(float(trade["entry_price"]) * int(trade["quantity"]), 2),
    })
    return result


def metrics(trades):
    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "breakeven": 0,
            "win_rate_pct": None, "gross_pnl": 0.0, "net_pnl": 0.0,
            "profit_factor": None, "expectancy_per_trade": None,
            "average_win": None, "average_loss": None,
            "max_drawdown": 0.0,
        }
    frame = pd.DataFrame(trades).copy()
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    frame["gross_pnl"] = pd.to_numeric(frame["gross_pnl"], errors="coerce").fillna(0.0)
    frame = frame.sort_values(["exit_time", "entry_time"]).reset_index(drop=True)
    wins = frame[frame["net_pnl"] > 0]
    losses = frame[frame["net_pnl"] < 0]
    breakeven = frame[frame["net_pnl"] == 0]
    positive = float(wins["net_pnl"].sum())
    negative = abs(float(losses["net_pnl"].sum()))
    equity = frame["net_pnl"].cumsum()
    drawdown = equity - equity.cummax()
    return {
        "trades": int(len(frame)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "breakeven": int(len(breakeven)),
        "win_rate_pct": round(len(wins) / len(frame) * 100, 2),
        "gross_pnl": round(float(frame["gross_pnl"].sum()), 2),
        "net_pnl": round(float(frame["net_pnl"].sum()), 2),
        "profit_factor": round(positive / negative, 3) if negative else (None if not positive else "Infinity"),
        "expectancy_per_trade": round(float(frame["net_pnl"].mean()), 2),
        "average_win": round(float(wins["net_pnl"].mean()), 2) if len(wins) else None,
        "average_loss": round(float(losses["net_pnl"].mean()), 2) if len(losses) else None,
        "max_drawdown": round(float(drawdown.min()), 2),
    }


def max_concurrent_and_capital(trades):
    events = []
    for trade in trades:
        entry = pd.to_datetime(trade["entry_time"], utc=True, errors="coerce")
        exit_ = pd.to_datetime(trade["exit_time"], utc=True, errors="coerce")
        if pd.isna(entry) or pd.isna(exit_):
            continue
        notional = float(trade["entry_notional"])
        # Close before opening when timestamps are identical.
        events.append((entry, 1, notional))
        events.append((exit_, -1, -notional))
    events.sort(key=lambda item: (item[0], item[1]))
    count = 0
    capital = 0.0
    peak_count = 0
    peak_capital = 0.0
    for _, change, amount in events:
        count += change
        capital += amount
        peak_count = max(peak_count, count)
        peak_capital = max(peak_capital, capital)
    return {"max_concurrent_positions": int(peak_count), "peak_option_premium_deployed": round(max(0.0, peak_capital), 2)}


def grouped_summary(frame, group_columns):
    if frame.empty:
        return pd.DataFrame(columns=group_columns + [
            "trades", "wins", "losses", "breakeven", "win_rate_pct", "gross_pnl", "net_pnl", "profit_factor"
        ])
    rows = []
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row.update(metrics(group.to_dict("records")))
        rows.append(row)
    return pd.DataFrame(rows)


def run_exhaustive(catalog, start, end, *, lots, stop_loss_pct, min_premium,
                   opposite_rsi_block, breakeven_rsi, exit_rsi,
                   slippage, charges, output_dir):
    mapping = catalog.mapping.copy()
    mapping["trade_date"] = mapping["trade_date"].map(iso_date)
    mapping = mapping[
        mapping["trade_date"].notna()
        & (mapping["trade_date"] >= start.isoformat())
        & (mapping["trade_date"] <= end.isoformat())
    ].sort_values("trade_date")

    all_trades = []
    daily_baseline = []
    signal_audit = []
    rejection_counter = Counter()
    daily_rows = []
    skipped_days = []
    totals = {
        "mapped_days": int(len(mapping)),
        "spot_days_loaded": 0,
        "actual_contract_sessions_scanned": 0,
        "mapped_contracts_scanned": 0,
        "option_candles_scanned": 0,
        "spot_candles_scanned": 0,
        "candidate_signals": 0,
        "valid_paired_signals": 0,
        "filled_entries": 0,
        "below_entry_premium_floor": 0,
        "missing_pair_signal_bars": 0,
        "opposite_rsi_veto_bars": 0,
        "rsi30_opposite_trap_bars": 0,
        "invalid_contract_sessions": 0,
    }

    for day_row in mapping.to_dict("records"):
        day = day_row["trade_date"]
        atm = pd.to_numeric(pd.Series([day_row.get("atm_strike")]), errors="coerce").iloc[0]
        expiry = iso_date(day_row.get("expiry"))
        mapped_strikes = set()
        raw_strikes = day_row.get("strikes")
        if isinstance(raw_strikes, str):
            for part in raw_strikes.split(";"):
                try:
                    mapped_strikes.add(round(float(part.strip()), 2))
                except ValueError:
                    pass
        spot = pd.DataFrame(catalog.spot_candles(day))
        if spot.empty or pd.isna(atm) or not expiry or not mapped_strikes:
            skipped_days.append({"trade_date": day, "reason": "Missing spot candles, ATM, exact expiry or mapped strikes."})
            daily_rows.append({
                "trade_date": day, "atm_strike": atm, "expiry": expiry,
                "mapped_contracts_scanned": 0, "candles_scanned": 0, "candidate_signals": 0,
                "valid_paired_signals": 0, "trades": 0, "wins": 0, "losses": 0,
                "breakeven": 0, "win_rate_pct": None, "gross_pnl": 0.0, "net_pnl": 0.0,
            })
            continue
        totals["spot_days_loaded"] += 1
        totals["spot_candles_scanned"] += len(spot)

        contracts_all = [
            c for c in catalog.available_contracts(day)
            if iso_date(c.get("expiry")) == expiry
            and round(float(c["strike"]), 2) in mapped_strikes
            and str(c.get("option_type", "")).upper() in ("CE", "PE")
        ]
        by_pair = {
            (round(float(c["strike"]), 2), str(c["option_type"]).upper()): c
            for c in contracts_all
        }
        day_candles = catalog.option_day_candles(day)
        if day_candles.empty:
            grouped = {}
        else:
            day_candles["instrument_key"] = day_candles["instrument_key"].astype(str)
            grouped = {
                key: group.sort_values("timestamp").reset_index(drop=True)
                for key, group in day_candles.groupby("instrument_key", sort=False)
            }

        day_trade_start = len(all_trades)
        day_scan_count = 0
        day_candle_count = 0
        day_candidate_count = 0
        day_valid_count = 0
        first_candidates_for_baseline = []

        for contract in contracts_all:
            side = str(contract["option_type"]).upper()
            strike = float(contract["strike"])
            opposite_side = "PE" if side == "CE" else "CE"
            opposite_contract = by_pair.get((round(strike, 2), opposite_side))
            option = grouped.get(str(contract["instrument_key"]))
            if option is None or option.empty:
                continue
            opposite = grouped.get(str(opposite_contract["instrument_key"])) if opposite_contract else None
            day_scan_count += 1
            day_candle_count += len(option)
            totals["actual_contract_sessions_scanned"] += 1
            totals["mapped_contracts_scanned"] += 1
            totals["option_candles_scanned"] += len(option)

            try:
                scan = build_signal_frame(
                    spot, option, side, opposite_option=opposite,
                    min_option_premium=min_premium, opposite_rsi_block=opposite_rsi_block,
                )
            except ValueError as exc:
                totals["invalid_contract_sessions"] += 1
                rejection_counter["invalid_contract_session"] += 1
                continue
            if scan.empty:
                continue

            signal_count = int(scan["candidate_signal"].sum())
            paired_valid_count = int(scan["buy_signal"].sum())
            blocked_missing = int(scan["opposite_rsi_missing_signal"].sum())
            blocked_opposite = int(scan["opposite_rsi_rejected_signal"].sum())
            blocked_trap = int(scan["rsi_30_reclaim_blocked"].sum())
            below_close_floor = int(scan["premium_rejected_signal"].sum())
            day_candidate_count += signal_count
            day_valid_count += paired_valid_count
            totals["candidate_signals"] += signal_count
            totals["valid_paired_signals"] += paired_valid_count
            totals["missing_pair_signal_bars"] += blocked_missing
            totals["opposite_rsi_veto_bars"] += blocked_opposite
            totals["rsi30_opposite_trap_bars"] += blocked_trap
            rejection_counter["opposite_side_data_unavailable"] += blocked_missing
            rejection_counter["opposite_side_rsi_veto"] += blocked_opposite
            rejection_counter["rsi30_opposite_side_trap"] += blocked_trap
            rejection_counter["premium_below_floor_on_signal_close"] += below_close_floor

            signal_audit.append({
                "trade_date": day, "side": side, "strike": strike, "expiry": expiry,
                "candles_checked": int(len(scan)),
                "trend_breakout_option_candidates": signal_count,
                "paired_rsi_valid_candidates": paired_valid_count,
                "missing_opposite_rsi": blocked_missing,
                "opposite_rsi_veto": blocked_opposite,
                "rsi30_opposite_trap": blocked_trap,
                "premium_below_floor_at_signal_close": below_close_floor,
                "accepted_entries": 0,
                "entries_below_130_at_next_open": 0,
            })

            signal_indices = np.flatnonzero(scan["buy_signal"].fillna(False).to_numpy())
            if not len(signal_indices):
                continue
            lot_size = int(contract.get("lot_size") or 0)
            if lot_size <= 0:
                rejection_counter["missing_lot_size"] += 1
                continue

            # Match the app's one-trade-per-day ranking mode using each contract's
            # first signal only, then select nearest ATM / RVOL / OI across contracts.
            first_signal = int(signal_indices[0])
            first_entry = first_signal + 1
            if first_entry < len(scan):
                first_open = float(scan.iloc[first_entry]["option_open"])
                if np.isfinite(first_open) and first_open >= min_premium:
                    first_sim = simulate_trade(
                        scan.iloc[first_signal:].reset_index(drop=True),
                        lots=lots, lot_size=lot_size, stop_loss_pct=stop_loss_pct,
                        slippage_points_per_side=slippage,
                        charges_per_lot_round_trip=charges,
                        breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
                        min_entry_premium=min_premium,
                    )
                    if first_sim:
                        signal_row = scan.iloc[first_signal]
                        base = trade_record(first_sim, contract, day, "ONE_TRADE_PER_DAY")
                        base["distance_from_atm"] = abs(strike - float(atm))
                        base["entry_relative_volume"] = float(signal_row["relative_volume"]) if pd.notna(signal_row["relative_volume"]) else 0.0
                        base["entry_oi"] = float(signal_row["option_oi"]) if pd.notna(signal_row["option_oi"]) else 0.0
                        first_candidates_for_baseline.append(base)

            # Exhaustive mode: evaluate each one-minute entry signal, but never
            # open a second position in the same strike/expiry contract before
            # its previous position has closed.
            cursor = 0
            accepted_for_contract = 0
            while cursor < len(signal_indices):
                signal_idx = int(signal_indices[cursor])
                entry_idx = signal_idx + 1
                cursor += 1
                if entry_idx >= len(scan):
                    rejection_counter["signal_on_last_candle"] += 1
                    continue
                expected_entry = float(scan.iloc[entry_idx]["option_open"])
                if not np.isfinite(expected_entry) or expected_entry < min_premium:
                    rejection_counter["entry_open_below_premium_floor"] += 1
                    audit_row = next((x for x in reversed(signal_audit)
                                      if x["trade_date"] == day and x["side"] == side
                                      and x["strike"] == strike and x["expiry"] == expiry), None)
                    if audit_row is not None:
                        audit_row["entries_below_130_at_next_open"] += 1
                    continue
                trade = simulate_trade(
                    scan.iloc[signal_idx:].reset_index(drop=True),
                    lots=lots, lot_size=lot_size, stop_loss_pct=stop_loss_pct,
                    slippage_points_per_side=slippage,
                    charges_per_lot_round_trip=charges,
                    breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
                    min_entry_premium=min_premium,
                )
                if trade is None:
                    rejection_counter["entry_not_executed"] += 1
                    continue
                record = trade_record(trade, contract, day, "ALL_SIGNALS_PER_CONTRACT")
                record["entry_relative_volume"] = float(scan.iloc[signal_idx]["relative_volume"]) if pd.notna(scan.iloc[signal_idx]["relative_volume"]) else 0.0
                record["signal_option_rsi"] = float(scan.iloc[signal_idx]["option_rsi"]) if pd.notna(scan.iloc[signal_idx]["option_rsi"]) else None
                record["opposite_option_rsi"] = float(scan.iloc[signal_idx]["opposite_option_rsi"]) if pd.notna(scan.iloc[signal_idx]["opposite_option_rsi"]) else None
                all_trades.append(record)
                accepted_for_contract += 1
                totals["filled_entries"] += 1
                audit_row = next((x for x in reversed(signal_audit)
                                  if x["trade_date"] == day and x["side"] == side
                                  and x["strike"] == strike and x["expiry"] == expiry), None)
                if audit_row is not None:
                    audit_row["accepted_entries"] += 1

                exit_ts = pd.to_datetime(trade["exit_time"], utc=True, errors="coerce")
                if pd.isna(exit_ts):
                    break
                scan_ts = pd.to_datetime(scan["timestamp"], utc=True, errors="coerce")
                exit_positions = np.flatnonzero(scan_ts.eq(exit_ts).to_numpy())
                if not len(exit_positions):
                    break
                # Any signal at or before the exit candle arose while the position
                # was open and is deliberately ignored.
                exit_idx = int(exit_positions[0])
                next_cursor = np.searchsorted(signal_indices, exit_idx + 1, side="left")
                cursor = max(cursor, int(next_cursor))
                if trade["exit_reason"] == "SESSION_END":
                    break

        # Reproduce the project's existing at-most-one-trade-per-day selection
        # rule as a second reference portfolio result.
        first_candidates_for_baseline.sort(key=lambda item: (
            item["distance_from_atm"], -item["entry_relative_volume"], -item["entry_oi"]
        ))
        if first_candidates_for_baseline:
            chosen = first_candidates_for_baseline[0].copy()
            for key in ("distance_from_atm", "entry_relative_volume", "entry_oi"):
                chosen.pop(key, None)
            daily_baseline.append(chosen)
            for rejected in first_candidates_for_baseline[1:]:
                rejection_counter["eligible_strike_ranked_below_daily_selection"] += 1

        day_trades = all_trades[day_trade_start:]
        day_metrics = metrics(day_trades)
        daily_rows.append({
            "trade_date": day, "atm_strike": float(atm), "expiry": expiry,
            "mapped_contracts_scanned": day_scan_count,
            "candles_scanned": day_candle_count,
            "candidate_signals": day_candidate_count,
            "valid_paired_signals": day_valid_count,
            "trades": day_metrics["trades"], "wins": day_metrics["wins"],
            "losses": day_metrics["losses"], "breakeven": day_metrics["breakeven"],
            "win_rate_pct": day_metrics["win_rate_pct"],
            "gross_pnl": day_metrics["gross_pnl"], "net_pnl": day_metrics["net_pnl"],
        })

    all_frame = pd.DataFrame(all_trades)
    baseline_frame = pd.DataFrame(daily_baseline)
    if not all_frame.empty:
        all_frame = all_frame.sort_values(["entry_time", "trade_date", "side", "strike"]).reset_index(drop=True)
    if not baseline_frame.empty:
        baseline_frame = baseline_frame.sort_values(["entry_time", "trade_date"]).reset_index(drop=True)

    summary = {
        "dataset": {
            "start_date": mapping["trade_date"].min() if len(mapping) else None,
            "end_date": mapping["trade_date"].max() if len(mapping) else None,
            "mapping_days": int(len(mapping)),
            "source_options_file_bytes": int(config.OPTIONS_FILE.stat().st_size),
            "option_index": json.loads(config.OPTIONS_INDEX_MANIFEST.read_text(encoding="utf-8")),
            "manifest_contracts": int(len(catalog.manifest)),
            "actual_contract_sessions_scanned": totals["actual_contract_sessions_scanned"],
            "option_candles_scanned_for_mapped_contracts": totals["option_candles_scanned"],
            "spot_candles_scanned": totals["spot_candles_scanned"],
            "spot_days_loaded": totals["spot_days_loaded"],
            "invalid_contract_sessions": totals["invalid_contract_sessions"],
        },
        "rules": {
            "direction": "NIFTY options buying only; scan actual mapped CE and PE contracts at the exact daily mapped expiry.",
            "mapped_strikes": "Every strike listed in daily_atm_mapping 1 min.csv with actual candle rows and a matching contract manifest entry.",
            "entry": "Signal candle close is confirmed; buy at the next one-minute option candle OPEN. All existing NIFTY 1m/5m trend, breakout, RSI, option RSI-30 reclaim, EMA9, relative-volume, OI/premium momentum, ₹130 premium and opposite-side RSI veto conditions are retained.",
            "initial_stop": f"{stop_loss_pct}% below entry.",
            "breakeven": f"When selected option RSI reaches {breakeven_rsi}, move the full-position stop to entry; it becomes active from the next candle.",
            "exit": f"Exit all lots at the stop if touched, otherwise exit at candle close when option RSI reaches {exit_rsi}; if neither occurs, close on the final session candle.",
            "lots": lots,
            "lot_size": "Actual historical lot_size from the contract manifest for each contract.",
            "slippage_points_per_side": slippage,
            "charges_per_lot_round_trip": charges,
            "minimum_option_premium": min_premium,
            "opposite_side_rsi_veto": opposite_rsi_block,
            "position_overlap": "All-signals results allow overlapping positions across different strikes, but only one open position per individual strike/expiry contract. The existing one-trade-per-day reference portfolio is also reported separately.",
        },
        "all_signals_per_contract": {
            **metrics(all_trades),
            **max_concurrent_and_capital(all_trades),
            "candidate_signals": totals["candidate_signals"],
            "paired_rsi_valid_signals": totals["valid_paired_signals"],
            "executed_trades": totals["filled_entries"],
        },
        "existing_one_trade_per_day_rule": {
            **metrics(daily_baseline),
            "trading_days_with_trade": int(len(daily_baseline)),
            "maximum_trades_per_day": 1,
            "selection_rule": "Nearest to daily ATM, then highest relative volume, then highest OI, matching run_automatic_date_range_backtest.",
        },
        "scan_totals": totals,
        "rejection_counts": dict(rejection_counter),
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_frame.to_csv(out / "trade_journal_all_signals.csv", index=False, encoding="utf-8-sig")
    baseline_frame.to_csv(out / "trade_journal_one_trade_per_day.csv", index=False, encoding="utf-8-sig")
    daily_frame = pd.DataFrame(daily_rows)
    daily_frame.to_csv(out / "daily_summary_all_signals.csv", index=False, encoding="utf-8-sig")
    grouped_summary(all_frame, ["side", "strike", "expiry"]).to_csv(out / "strike_summary.csv", index=False, encoding="utf-8-sig")
    grouped_summary(all_frame, ["side"]).to_csv(out / "side_summary.csv", index=False, encoding="utf-8-sig")
    grouped_summary(all_frame, ["trade_date"]).to_csv(out / "daily_trade_summary.csv", index=False, encoding="utf-8-sig")
    if not all_frame.empty:
        monthly = all_frame.assign(month=all_frame["trade_date"].str[:7])
        grouped_summary(monthly, ["month"]).to_csv(out / "monthly_summary.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["month", "trades", "wins", "losses", "win_rate_pct", "net_pnl"]).to_csv(out / "monthly_summary.csv", index=False)
    pd.DataFrame(signal_audit).to_csv(out / "signal_audit_by_contract_day.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(skipped_days).to_csv(out / "skipped_days.csv", index=False, encoding="utf-8-sig")
    (out / "strategy_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "rejection_counts.json").write_text(json.dumps(dict(rejection_counter), indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# ASTRA NIFTY one-year exhaustive backtest",
        "",
        f"**Data period:** {summary['dataset']['start_date']} to {summary['dataset']['end_date']} ({summary['dataset']['mapping_days']} mapped sessions)",
        f"**Option candles:** {summary['dataset']['option_index']['rows']:,} indexed rows; **contracts:** {summary['dataset']['manifest_contracts']:,}",
        "",
        "## Results — all qualifying signals across mapped contracts",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]
    for key, label in [
        ("trades", "Completed trades"), ("wins", "Winning trades"), ("losses", "Losing trades"),
        ("breakeven", "Breakeven trades"), ("win_rate_pct", "Win rate (%)"),
        ("gross_pnl", "Gross P&L (₹)"), ("net_pnl", "Net P&L (₹)"),
        ("profit_factor", "Profit factor"), ("expectancy_per_trade", "Average P&L / trade (₹)"),
        ("max_drawdown", "Maximum drawdown (₹)"), ("max_concurrent_positions", "Maximum concurrent positions"),
        ("peak_option_premium_deployed", "Peak option premium deployed (₹)"),
    ]:
        md.append(f"| {label} | {summary['all_signals_per_contract'].get(key)} |")
    md += [
        "",
        "## Existing ASTRA one-trade-per-day selection rule",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]
    for key, label in [
        ("trades", "Selected trades"), ("wins", "Winning trades"), ("losses", "Losing trades"),
        ("breakeven", "Breakeven trades"), ("win_rate_pct", "Win rate (%)"),
        ("gross_pnl", "Gross P&L (₹)"), ("net_pnl", "Net P&L (₹)"),
        ("profit_factor", "Profit factor"), ("max_drawdown", "Maximum drawdown (₹)"),
    ]:
        md.append(f"| {label} | {summary['existing_one_trade_per_day_rule'].get(key)} |")
    md += [
        "",
        "## Important methodology notes",
        "",
        "- The exhaustive table evaluates every qualifying one-minute entry signal on every mapped strike with actual data. It keeps at most one open position per individual contract but permits trades on different strikes to overlap.",
        "- The one-trade-per-day result is a separate constrained reference and uses the same daily ATM / relative-volume / OI ranking as ASTRA's existing automatic backtest.",
        "- P&L uses actual historical lot sizes and the selected lot count. Unless otherwise stated, this run uses zero slippage and zero charges; therefore P&L is before brokerage, exchange charges, STT, GST and other statutory costs.",
        "- A position is entered at the next option candle open. When an active stop and RSI exit are both possible in one candle, the stop is evaluated first because one-minute OHLC cannot establish intrabar event ordering.",
        "- Win rate = winning trades divided by all completed trades; breakeven trades remain in the denominator.",
        "- These are historical paper-replay results, not a forecast or a guarantee of future returns.",
        "",
        "## Output files",
        "",
        "- `trade_journal_all_signals.csv`: every executed trade with date, side, strike, expiry, signal, entry, exit, price and P&L.",
        "- `trade_journal_one_trade_per_day.csv`: selected trade for the existing one-per-day rule.",
        "- `daily_summary_all_signals.csv`: all 247 mapped sessions, including zero-trade days.",
        "- `daily_trade_summary.csv`: trade results by date.",
        "- `strike_summary.csv`: results by side, strike and expiry.",
        "- `side_summary.csv` and `monthly_summary.csv`: CE/PE and month breakdown.",
        "- `signal_audit_by_contract_day.csv`: every mapped contract/day scan counts and rejected signal categories.",
        "- `skipped_days.csv`: sessions excluded due to missing source rows or mapping.",
    ]
    (out / "strategy_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Exhaustive one-minute NIFTY options historical backtest.")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument("--stop-loss-pct", type=float, default=20.0)
    parser.add_argument("--min-premium", type=float, default=130.0)
    parser.add_argument("--opposite-rsi-block", type=float, default=60.0)
    parser.add_argument("--breakeven-rsi", type=float, default=50.0)
    parser.add_argument("--exit-rsi", type=float, default=60.0)
    parser.add_argument("--slippage-points", type=float, default=0.0)
    parser.add_argument("--charges-per-lot", type=float, default=0.0)
    parser.add_argument("--output-dir", default="reports/one_year")
    args = parser.parse_args()

    if not config.OPTIONS_FILE.exists() or config.is_git_lfs_pointer(config.OPTIONS_FILE):
        raise SystemExit("Historical options CSV is unavailable or still an LFS pointer. Check out the repository with LFS enabled.")
    if not config.OPTIONS_PARQUET_DIR.exists() or not DataCatalog._valid_options_index():
        if config.OPTIONS_PARQUET_DIR.exists():
            import shutil
            shutil.rmtree(config.OPTIONS_PARQUET_DIR)
        rows, partitions = build_partitioned_index(config.OPTIONS_FILE, config.OPTIONS_PARQUET_DIR)
        print(f"Built Parquet index: {rows:,} candles / {partitions:,} sessions", flush=True)

    catalog = DataCatalog()
    days = catalog.mapping["trade_date"].map(iso_date).dropna().sort_values()
    start = date.fromisoformat(args.start_date) if args.start_date else date.fromisoformat(days.iloc[0])
    end = date.fromisoformat(args.end_date) if args.end_date else date.fromisoformat(days.iloc[-1])
    summary = run_exhaustive(
        catalog, start, end, lots=args.lots, stop_loss_pct=args.stop_loss_pct,
        min_premium=args.min_premium, opposite_rsi_block=args.opposite_rsi_block,
        breakeven_rsi=args.breakeven_rsi, exit_rsi=args.exit_rsi,
        slippage=args.slippage_points, charges=args.charges_per_lot,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "dataset": summary["dataset"],
        "all_signals_per_contract": summary["all_signals_per_contract"],
        "existing_one_trade_per_day_rule": summary["existing_one_trade_per_day_rule"],
        "scan_totals": summary["scan_totals"],
    }, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
