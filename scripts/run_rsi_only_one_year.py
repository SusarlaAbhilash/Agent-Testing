from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from astra import config
from astra.data import DataCatalog


def iso_date(value):
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date().isoformat()


def local_time(value):
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    return "" if pd.isna(parsed) else parsed.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")


def wilder_rsi(values: pd.Series, period: int = 14) -> pd.Series:
    """TradingView-style RSI: Wilder RMA seeded with the first period SMA."""
    values = pd.to_numeric(values, errors="coerce").astype(float)
    delta = values.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = pd.Series(np.nan, index=values.index, dtype=float)
    avg_loss = pd.Series(np.nan, index=values.index, dtype=float)
    if len(values) <= period:
        return pd.Series(np.nan, index=values.index, dtype=float)
    first_gain, first_loss = gains.iloc[1:period + 1], losses.iloc[1:period + 1]
    if first_gain.notna().sum() < period or first_loss.notna().sum() < period:
        return pd.Series(np.nan, index=values.index, dtype=float)
    avg_gain.iloc[period] = float(first_gain.mean())
    avg_loss.iloc[period] = float(first_loss.mean())
    for idx in range(period + 1, len(values)):
        gain, loss = gains.iloc[idx], losses.iloc[idx]
        if pd.notna(gain) and pd.notna(loss):
            avg_gain.iloc[idx] = (avg_gain.iloc[idx - 1] * (period - 1) + gain) / period
            avg_loss.iloc[idx] = (avg_loss.iloc[idx - 1] * (period - 1) + loss) / period
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    result = result.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    return result.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


def rsi_entry_mask(option: pd.DataFrame, opposite_rsi: pd.Series) -> pd.Series:
    """Only entry conditions: RSI crosses above 30, green option candle, opposite RSI <= 60."""
    current = pd.to_numeric(option["rsi"], errors="coerce")
    previous = (
        pd.to_numeric(option["previous_rsi"], errors="coerce")
        if "previous_rsi" in option else current.shift(1)
    )
    opposite = pd.to_numeric(opposite_rsi, errors="coerce")
    green = pd.to_numeric(option["close"], errors="coerce") > pd.to_numeric(option["open"], errors="coerce")
    return ((previous <= 30.0) & (current > 30.0) & green & opposite.notna() & (opposite <= 60.0)).fillna(False)


def metrics(trades):
    if not trades:
        return {"trades": 0, "wins": 0, "losses": 0, "breakeven": 0, "win_rate_pct": None,
                "win_rate_excluding_breakeven_pct": None,
                "gross_pnl": 0.0, "net_pnl": 0.0, "profit_factor": None, "expectancy": None, "max_drawdown": 0.0}
    frame = pd.DataFrame(trades).sort_values(["exit_time", "entry_time"]).reset_index(drop=True)
    pnl = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    equity = pnl.cumsum()
    drawdown = equity - equity.cummax()
    return {
        "trades": int(len(pnl)), "wins": int((pnl > 0).sum()), "losses": int((pnl < 0).sum()),
        "breakeven": int((pnl == 0).sum()), "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
        "win_rate_excluding_breakeven_pct": round(float((pnl > 0).sum() / max(1, (pnl > 0).sum() + (pnl < 0).sum()) * 100), 2)
            if ((pnl > 0).sum() + (pnl < 0).sum()) else None,
        "gross_pnl": round(float(pd.to_numeric(frame["gross_pnl"]).sum()), 2),
        "net_pnl": round(float(pnl.sum()), 2),
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 3) if losses.sum() else (None if not wins.sum() else "Infinity"),
        "expectancy": round(float(pnl.mean()), 2), "max_drawdown": round(float(drawdown.min()), 2),
    }


def exposure_summary(trades):
    events = []
    for trade in trades:
        entry = pd.to_datetime(trade["entry_time"], utc=True, errors="coerce")
        exit_time = pd.to_datetime(trade["exit_time"], utc=True, errors="coerce")
        if pd.notna(entry) and pd.notna(exit_time):
            amount = float(trade["entry_notional"])
            events.extend([(entry, 1, amount), (exit_time, -1, -amount)])
    events.sort(key=lambda x: (x[0], x[1]))
    active = 0
    capital = 0.0
    max_active = 0
    max_capital = 0.0
    for _, change, amount in events:
        active += change
        capital += amount
        max_active = max(max_active, active)
        max_capital = max(max_capital, capital)
    return {"max_concurrent_positions": max_active, "peak_option_premium_deployed": round(max(0.0, max_capital), 2)}


def grouped_summary(frame, group_columns):
    if frame.empty:
        return pd.DataFrame(columns=group_columns + ["trades", "wins", "losses", "breakeven", "win_rate_pct", "gross_pnl", "net_pnl", "profit_factor"])
    rows = []
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_columns, keys))
        row.update(metrics(group.to_dict("records")))
        rows.append(row)
    return pd.DataFrame(rows)


def read_all_option_candles(catalog):
    """Read every option candle once; calculate RSI per contract without daily resets."""
    cols = catalog._columns()
    ident = catalog._ident
    selected = [
        f"CAST({ident(cols['instrument_key'])} AS VARCHAR) AS instrument_key",
        f"CAST({ident(cols['timestamp'])} AS VARCHAR) AS timestamp",
    ]
    for name in ("open", "high", "low", "close"):
        selected.append(f"TRY_CAST({ident(cols[name])} AS DOUBLE) AS {name}")
    sql = f"SELECT {', '.join(selected)} FROM option_source ORDER BY instrument_key, timestamp"
    frame = catalog._db().execute(sql).fetchdf()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["instrument_key", "timestamp", "open", "high", "low", "close"]).copy()
    frame["trade_date"] = frame["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
    frame = frame.sort_values(["instrument_key", "timestamp"]).reset_index(drop=True)
    frame["rsi"] = frame.groupby("instrument_key", sort=False)["close"].transform(lambda prices: wilder_rsi(prices, 14))
    frame["previous_rsi"] = frame.groupby("instrument_key", sort=False)["rsi"].shift(1)
    return frame


def execute_contract(frame, contract, day, *, lots, stop_loss_pct, breakeven_rsi, exit_rsi, slippage, charges):
    """Use signal candle close entry; manage one position at a time per contract."""
    if frame.empty or len(frame) < 2 or not contract.get("lot_size"):
        return []
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    signals = np.flatnonzero(frame["buy_signal"].fillna(False).to_numpy())
    results = []
    last_exit = -1
    lot_size = int(contract["lot_size"])

    for entry_idx in signals:
        if entry_idx <= last_exit or entry_idx >= len(frame) - 1:
            continue
        entry_row = frame.iloc[entry_idx]
        entry = float(entry_row["close"]) + slippage
        if not np.isfinite(entry) or entry <= 0:
            continue
        stop = entry * (1.0 - stop_loss_pct / 100.0)
        entry_rsi = float(entry_row["rsi"])
        be_triggered = entry_rsi >= breakeven_rsi
        be_time = str(entry_row["timestamp"]) if be_triggered else None
        if be_triggered:
            stop = entry

        exit_idx = len(frame) - 1
        exit_price = float(frame.iloc[-1]["close"]) - slippage
        exit_reason = "SESSION_END"

        for idx in range(entry_idx + 1, len(frame)):
            row = frame.iloc[idx]
            current_rsi = pd.to_numeric(pd.Series([row["rsi"]]), errors="coerce").iloc[0]
            previous_rsi = pd.to_numeric(pd.Series([row.get("previous_rsi")]), errors="coerce").iloc[0]
            # A stop already active before this candle is checked before close-based RSI exit.
            if float(row["low"]) <= stop:
                exit_idx = idx
                exit_price = stop - slippage
                exit_reason = "BREAKEVEN_STOP" if be_triggered else "STOP_LOSS"
                break
            if pd.notna(previous_rsi) and pd.notna(current_rsi) and previous_rsi < exit_rsi <= current_rsi:
                exit_idx = idx
                exit_price = float(row["close"]) - slippage
                exit_reason = f"RSI_{int(exit_rsi)}_CROSS_EXIT"
                break
            # RSI breakeven stop applies from the next candle.
            if not be_triggered and pd.notna(current_rsi) and current_rsi >= breakeven_rsi:
                stop = entry
                be_triggered = True
                be_time = str(row["timestamp"])

        quantity = lots * lot_size
        gross = (exit_price - entry) * quantity
        fee = lots * charges
        results.append({
            "trade_date": day, "side": contract["option_type"], "strike": contract["strike"],
            "expiry": contract["expiry"], "trading_symbol": contract["trading_symbol"],
            "instrument_key": contract["instrument_key"], "lots": lots, "lot_size": lot_size,
            "quantity": quantity, "signal_time": str(entry_row["timestamp"]),
            "signal_time_ist": local_time(entry_row["timestamp"]),
            "entry_time": str(entry_row["timestamp"]), "entry_time_ist": local_time(entry_row["timestamp"]),
            "entry_price": round(entry, 4), "exit_time": str(frame.iloc[exit_idx]["timestamp"]),
            "exit_time_ist": local_time(frame.iloc[exit_idx]["timestamp"]),
            "exit_price": round(exit_price, 4), "exit_reason": exit_reason,
            "entry_option_rsi": round(entry_rsi, 4), "entry_opposite_rsi": round(float(entry_row["opposite_rsi"]), 4),
            "breakeven_triggered": bool(be_triggered), "breakeven_time": be_time,
            "gross_pnl": round(gross, 2), "charges": round(fee, 2), "net_pnl": round(gross - fee, 2),
            "entry_notional": round(entry * quantity, 2),
        })
        last_exit = exit_idx
        if exit_reason == "SESSION_END":
            break
    return results


def run_rsi_only_backtest(catalog, *, start_date, end_date, lots, stop_loss_pct, breakeven_rsi, exit_rsi, slippage, charges, output_dir):
    if not 0 < breakeven_rsi < exit_rsi <= 100:
        raise ValueError("RSI management levels must satisfy 0 < breakeven RSI < exit RSI <= 100.")
    mapping = catalog.mapping.copy()
    mapping["trade_date"] = mapping["trade_date"].map(iso_date)
    mapping = mapping[mapping["trade_date"].notna()
                      & (mapping["trade_date"] >= start_date.isoformat())
                      & (mapping["trade_date"] <= end_date.isoformat())].sort_values("trade_date")

    option_data = read_all_option_candles(catalog)
    manifest = catalog.manifest.copy()
    manifest["instrument_key"] = manifest["instrument_key"].astype(str)
    manifest = manifest.drop_duplicates("instrument_key").copy()
    manifest["strike_price"] = pd.to_numeric(manifest["strike_price"], errors="coerce")
    manifest["option_type"] = manifest["option_type"].astype(str).str.upper()
    manifest["expiry_key"] = manifest["expiry"].map(iso_date)
    meta_by_key = manifest.set_index("instrument_key", drop=False).to_dict("index")

    trades = []
    daily_rows = []
    audit_rows = []
    rejection_counts = Counter()
    scanned_sessions = 0
    scanned_candles = 0
    rsi_crosses = green_crosses = eligible_entries = missing_pair = opposite_veto = 0

    day_data_by_date = {day: group for day, group in option_data.groupby("trade_date", sort=False)}

    for mapping_row in mapping.to_dict("records"):
        day = mapping_row["trade_date"]
        expiry = iso_date(mapping_row.get("expiry"))
        atm = pd.to_numeric(pd.Series([mapping_row.get("atm_strike")]), errors="coerce").iloc[0]
        strikes = set()
        if isinstance(mapping_row.get("strikes"), str):
            for value in mapping_row["strikes"].split(";"):
                try:
                    strikes.add(round(float(value.strip()), 2))
                except ValueError:
                    pass

        day_data = day_data_by_date.get(day)
        if day_data is None:
            day_data = option_data.iloc[0:0]
        groups = {key: value.sort_values("timestamp").reset_index(drop=True)
                  for key, value in day_data.groupby("instrument_key", sort=False)}
        contracts = []
        for key, candles in groups.items():
            meta = meta_by_key.get(str(key))
            if not meta or meta.get("expiry_key") != expiry or meta.get("option_type") not in ("CE", "PE"):
                continue
            strike = meta.get("strike_price")
            if pd.isna(strike) or round(float(strike), 2) not in strikes:
                continue
            contracts.append({
                "instrument_key": str(key), "trading_symbol": str(meta["trading_symbol"]),
                "strike": float(strike), "option_type": str(meta["option_type"]), "expiry": expiry,
                "lot_size": int(meta["lot_size"]) if pd.notna(meta.get("lot_size")) else None,
            })

        pair_lookup = {(round(c["strike"], 2), c["option_type"]): c for c in contracts}
        day_trade_start = len(trades)
        day_crosses = day_green = day_valid = day_missing = day_veto = day_candles = 0

        for contract in contracts:
            selected = groups[contract["instrument_key"]]
            if selected.empty:
                continue
            scanned_sessions += 1
            scanned_candles += len(selected)
            day_candles += len(selected)
            opposite_side = "PE" if contract["option_type"] == "CE" else "CE"
            opposite_contract = pair_lookup.get((round(contract["strike"], 2), opposite_side))
            if opposite_contract is None:
                rejection_counts["missing_opposite_contract"] += 1
                audit_rows.append({"trade_date": day, "side": contract["option_type"], "strike": contract["strike"],
                                   "expiry": expiry, "candles": len(selected), "rsi30_crosses": 0,
                                   "green_crosses": 0, "missing_opposite_rsi": 0, "opposite_rsi_above_60": 0,
                                   "eligible_entries": 0, "trades": 0, "note": "Missing same-strike/same-expiry opposite contract."})
                continue

            opposite = groups.get(opposite_contract["instrument_key"])
            if opposite is None or opposite.empty:
                rejection_counts["missing_opposite_contract"] += 1
                continue
            frame = selected[["timestamp", "open", "high", "low", "close", "rsi", "previous_rsi"]].merge(
                opposite[["timestamp", "rsi"]].rename(columns={"rsi": "opposite_rsi"}),
                on="timestamp", how="left", validate="one_to_one"
            ).sort_values("timestamp").reset_index(drop=True)

            current = pd.to_numeric(frame["rsi"], errors="coerce")
            previous = pd.to_numeric(frame["previous_rsi"], errors="coerce")
            reclaim = (previous <= 30.0) & (current > 30.0)
            green = pd.to_numeric(frame["close"], errors="coerce") > pd.to_numeric(frame["open"], errors="coerce")
            opposite_value = pd.to_numeric(frame["opposite_rsi"], errors="coerce")
            missing = reclaim & green & opposite_value.isna()
            veto = reclaim & green & opposite_value.notna() & (opposite_value > 60.0)
            eligible = rsi_entry_mask(frame, frame["opposite_rsi"])
            frame["buy_signal"] = eligible

            cross_n = int(reclaim.sum())
            green_n = int((reclaim & green).sum())
            missing_n = int(missing.sum())
            veto_n = int(veto.sum())
            eligible_n = int(eligible.sum())
            rsi_crosses += cross_n
            green_crosses += green_n
            eligible_entries += eligible_n
            missing_pair += missing_n
            opposite_veto += veto_n
            day_crosses += cross_n
            day_green += green_n
            day_valid += eligible_n
            day_missing += missing_n
            day_veto += veto_n
            rejection_counts["red_or_doji_rsi30_cross"] += int((reclaim & ~green).sum())
            rejection_counts["missing_opposite_rsi_at_rsi30_cross"] += missing_n
            rejection_counts["opposite_rsi_above_60_on_green_cross"] += veto_n

            contract_trades = execute_contract(
                frame, contract, day, lots=lots, stop_loss_pct=stop_loss_pct,
                breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
                slippage=slippage, charges=charges,
            )
            trades.extend(contract_trades)
            audit_rows.append({
                "trade_date": day, "side": contract["option_type"], "strike": contract["strike"],
                "expiry": expiry, "candles": len(selected), "rsi30_crosses": cross_n,
                "green_crosses": green_n, "missing_opposite_rsi": missing_n,
                "opposite_rsi_above_60": veto_n, "eligible_entries": eligible_n,
                "trades": len(contract_trades), "note": "",
            })

        day_trades = trades[day_trade_start:]
        day_metrics = metrics(day_trades)
        daily_rows.append({
            "trade_date": day, "atm_strike": None if pd.isna(atm) else float(atm), "expiry": expiry,
            "mapped_contracts_scanned": len(contracts), "option_candles_scanned": day_candles,
            "rsi30_crosses": day_crosses, "green_rsi30_crosses": day_green,
            "eligible_entries": day_valid, "missing_opposite_rsi": day_missing,
            "opposite_rsi_above_60": day_veto,
            "trades": day_metrics["trades"], "wins": day_metrics["wins"],
            "losses": day_metrics["losses"], "breakeven": day_metrics["breakeven"],
            "win_rate_pct": day_metrics["win_rate_pct"], "gross_pnl": day_metrics["gross_pnl"],
            "net_pnl": day_metrics["net_pnl"],
        })

    frame = pd.DataFrame(trades)
    if not frame.empty:
        frame = frame.sort_values(["entry_time", "trade_date", "side", "strike"]).reset_index(drop=True)
    daily = pd.DataFrame(daily_rows)
    strike_summary = grouped_summary(frame, ["side", "strike", "expiry"])
    side_summary = grouped_summary(frame, ["side"])
    date_summary = grouped_summary(frame, ["trade_date"])
    month_data = frame.assign(month=frame["trade_date"].str[:7]) if not frame.empty else pd.DataFrame()
    month_summary = grouped_summary(month_data, ["month"]) if not month_data.empty else pd.DataFrame()

    headline = {**metrics(trades), **exposure_summary(trades)}
    summary = {
        "dataset": {"start_date": mapping["trade_date"].min() if len(mapping) else None,
                    "end_date": mapping["trade_date"].max() if len(mapping) else None,
                    "mapped_trading_days": int(len(mapping)), "source_option_candles": int(len(option_data)),
                    "source_options_file_bytes": int(config.OPTIONS_FILE.stat().st_size),
                    "manifest_contracts": int(len(manifest)), "mapped_contract_sessions_scanned": scanned_sessions,
                    "mapped_option_candles_scanned": scanned_candles},
        "strategy": {
            "name": "RSI-only NIFTY option buying", "rsi_period": 14,
            "rsi_calculation": "Wilder RMA seeded with the first 14-period simple average; RSI history continues across trading days for each instrument.",
            "entry": "Selected CE/PE RSI previous candle <=30 and current confirmed candle >30; selected option candle green (close > open); same-strike/same-expiry opposite option RSI available and <=60. Exactly 60 is allowed.",
            "entry_price": "Signal candle close.",
            "excluded_filters": ["EMA", "VWAP", "NIFTY direction", "breakout", "ADX", "relative volume", "OI", "premium floor"],
            "initial_stop": f"{stop_loss_pct}% below entry premium.",
            "breakeven": f"At option RSI >= {breakeven_rsi}, move the full-position stop to entry from the next candle.",
            "exit": f"Exit full position when selected option RSI crosses from below {exit_rsi} to >= {exit_rsi}, at that candle close; check active protective stop first; session-end exit if neither occurs.",
            "lots": lots, "historical_lot_size": "Contract manifest lot size per instrument.",
            "slippage_points_per_side": slippage, "charges_per_lot_round_trip": charges,
            "overlap": "At most one position at a time per contract; different strikes can overlap.",
        },
        "all_rsi_only_trades": headline,
        "scan_totals": {"mapped_contract_sessions_scanned": scanned_sessions, "mapped_option_candles_scanned": scanned_candles,
                        "rsi30_crosses": rsi_crosses, "green_rsi30_crosses": green_crosses,
                        "eligible_entries_after_opposite_rsi": eligible_entries,
                        "missing_opposite_rsi_at_rsi30_cross": missing_pair,
                        "opposite_rsi_above_60_on_green_cross": opposite_veto, "executed_trades": len(trades)},
        "rejection_counts": dict(rejection_counts),
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "trade_journal_rsi_only.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(out / "daily_summary_rsi_only.csv", index=False, encoding="utf-8-sig")
    strike_summary.to_csv(out / "strike_summary_rsi_only.csv", index=False, encoding="utf-8-sig")
    side_summary.to_csv(out / "side_summary_rsi_only.csv", index=False, encoding="utf-8-sig")
    date_summary.to_csv(out / "daily_trade_summary_rsi_only.csv", index=False, encoding="utf-8-sig")
    month_summary.to_csv(out / "monthly_summary_rsi_only.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit_rows).to_csv(out / "signal_audit_rsi_only.csv", index=False, encoding="utf-8-sig")
    (out / "strategy_summary_rsi_only.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    report = [
        "# ASTRA — one-year RSI-only NIFTY option backtest", "",
        f"**Data period:** {summary['dataset']['start_date']} to {summary['dataset']['end_date']} ({summary['dataset']['mapped_trading_days']} mapped sessions)",
        f"**Source option candles:** {len(option_data):,}; **mapped contract sessions scanned:** {scanned_sessions:,}", "",
        "## RSI-only result", "", "| Metric | Result |", "|---|---:|",
        f"| Trades | {headline['trades']} |", f"| Wins | {headline['wins']} |",
        f"| Losses | {headline['losses']} |", f"| Breakeven | {headline['breakeven']} |",
        f"| Win rate (wins / all trades, includes breakeven) | {headline['win_rate_pct']}% |" if headline["win_rate_pct"] is not None else "| Win rate | Undefined — no completed trades |",
        f"| Win rate (excluding breakeven) | {headline['win_rate_excluding_breakeven_pct']}% |" if headline["win_rate_excluding_breakeven_pct"] is not None else "| Win rate excluding breakeven | Undefined |",
        f"| Gross P&L | ₹{headline['gross_pnl']:,.2f} |", f"| Net P&L | ₹{headline['net_pnl']:,.2f} |",
        f"| Profit factor | {headline['profit_factor']} |", f"| Expectancy / trade | {headline['expectancy']} |",
        f"| Max drawdown | ₹{headline['max_drawdown']:,.2f} |",
        f"| Max concurrent positions | {headline['max_concurrent_positions']} |",
        f"| Peak option premium deployed | ₹{headline['peak_option_premium_deployed']:,.2f} |", "",
        "## Signal audit", "",
        f"- RSI-30 upward crosses: {rsi_crosses:,}", f"- Green candle crosses: {green_crosses:,}",
        f"- Entries passing opposite RSI <=60: {eligible_entries:,}", f"- Executed trades: {len(trades):,}",
        f"- Missing paired RSI: {missing_pair:,}", f"- Opposite RSI >60 on green RSI-30 crosses: {opposite_veto:,}", "",
        "## Rules", "",
        "- Entry: option RSI(14) crosses from <=30 to >30; same option candle is green; same strike and expiry opposite CE/PE RSI is available and <=60.",
        "- No EMA, VWAP, NIFTY trend, breakout, ADX, volume, OI or premium threshold is used.",
        f"- Entry at signal candle close; initial stop {stop_loss_pct}% below entry; RSI {breakeven_rsi} moves stop to entry from next candle; RSI cross {exit_rsi} exits at candle close.",
        "- Wilder RSI state is carried across days for each instrument. Uses historical contract lot sizes.",
        "- Slippage and charges are zero unless supplied; brokerage and statutory costs are not included.",
        "- A touched active stop is prioritized over a close-based RSI exit in the same minute.",
        "- The reported all-trade win rate includes breakeven trades in its denominator. The additional ex-breakeven rate is wins divided by wins plus losses.",
        "- The exhaustive scan permits different strikes to overlap. It is a contract-signal research result, not a single-position/capital-constrained portfolio return." "",
        "## Output files", "",
        "- trade_journal_rsi_only.csv: entry/exit time, strike, side, expiry, price and P&L.",
        "- daily_summary_rsi_only.csv: every mapped session, including no-trade days.",
        "- strike_summary_rsi_only.csv: side/strike/expiry performance.",
        "- side_summary_rsi_only.csv and monthly_summary_rsi_only.csv: side/month results.",
        "- signal_audit_rsi_only.csv: RSI cross, green candle, opposite RSI, eligibility and execution counts.",
    ]
    (out / "strategy_summary_rsi_only.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="RSI-only one-year NIFTY options backtest.")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument("--stop-loss-pct", type=float, default=20.0)
    parser.add_argument("--breakeven-rsi", type=float, default=50.0)
    parser.add_argument("--exit-rsi", type=float, default=60.0)
    parser.add_argument("--slippage-points", type=float, default=0.0)
    parser.add_argument("--charges-per-lot", type=float, default=0.0)
    parser.add_argument("--output-dir", default="reports/rsi_only_one_year")
    args = parser.parse_args()

    if not config.OPTIONS_FILE.exists() or config.is_git_lfs_pointer(config.OPTIONS_FILE):
        raise SystemExit("Historical options CSV is unavailable or still an LFS pointer.")
    catalog = DataCatalog()
    dates = catalog.mapping["trade_date"].map(iso_date).dropna().sort_values()
    start = date.fromisoformat(args.start_date) if args.start_date else date.fromisoformat(dates.iloc[0])
    end = date.fromisoformat(args.end_date) if args.end_date else date.fromisoformat(dates.iloc[-1])
    result = run_rsi_only_backtest(
        catalog, start_date=start, end_date=end, lots=args.lots,
        stop_loss_pct=args.stop_loss_pct, breakeven_rsi=args.breakeven_rsi, exit_rsi=args.exit_rsi,
        slippage=args.slippage_points, charges=args.charges_per_lot, output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
