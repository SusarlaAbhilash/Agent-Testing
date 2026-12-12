from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .indicators import add_option_indicators, add_spot_indicators, resample_spot_5m


def build_signal_frame(
    spot: pd.DataFrame,
    option: pd.DataFrame,
    side: str,
    *,
    opposite_option: pd.DataFrame | None = None,
    min_option_premium: float = 130.0,
    opposite_rsi_block: float = 60.0,
    session_date: str | None = None,
) -> pd.DataFrame:
    """Build the built-in RSI-only entry/exit signals.

    Entry: own RSI previous <= 30, current > 30, current option candle green,
    and a fresh same-strike/same-expiry opposite RSI <= 60. No EMA, VWAP,
    MACD, ADX, breakout, volume or OI filter is applied.
    """
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    if min_option_premium < 0 or opposite_rsi_block <= 0:
        raise ValueError("Invalid contract-selection premium or opposite RSI threshold")
    if option.empty:
        return pd.DataFrame()
    if option["timestamp"].duplicated().any():
        raise ValueError("Duplicate option timestamps found; audit source duplicates before backtesting.")

    selected = add_option_indicators(option)
    selected["timestamp"] = pd.to_datetime(selected["timestamp"], utc=True, errors="coerce")
    selected = selected.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    selected = selected.rename(columns={
        "open": "option_open",
        "high": "option_high",
        "low": "option_low",
        "close": "option_close",
        "volume": "option_volume",
        "oi": "option_oi",
        "rsi_option": "option_rsi",
    })
    frame = selected.copy()

    if opposite_option is not None and not opposite_option.empty:
        if opposite_option["timestamp"].duplicated().any():
            raise ValueError("Duplicate opposite-option timestamps found; audit source duplicates before backtesting.")
        opposite = add_option_indicators(opposite_option)
        opposite["timestamp"] = pd.to_datetime(opposite["timestamp"], utc=True, errors="coerce")
        opposite = opposite.dropna(subset=["timestamp"]).sort_values("timestamp")
        opposite = opposite[["timestamp", "rsi_option"]].rename(
            columns={"rsi_option": "opposite_option_rsi"}
        )
        frame = pd.merge_asof(
            frame.sort_values("timestamp"),
            opposite,
            on="timestamp",
            direction="backward",
            tolerance=pd.Timedelta(seconds=60),
        )
    else:
        frame["opposite_option_rsi"] = np.nan

    selected_rsi = pd.to_numeric(frame["option_rsi"], errors="coerce")
    previous_rsi = selected_rsi.shift(1)
    opposite_rsi = pd.to_numeric(frame["opposite_option_rsi"], errors="coerce")
    frame["option_rsi_previous"] = previous_rsi
    frame["opposite_rsi_available"] = opposite_rsi.notna()
    frame["option_rsi_30_reclaim"] = (
        previous_rsi.le(30.0) & selected_rsi.gt(30.0)
    ).fillna(False)
    frame["green_candle"] = (
        pd.to_numeric(frame["option_close"], errors="coerce")
        > pd.to_numeric(frame["option_open"], errors="coerce")
    ).fillna(False)
    frame["candidate_signal"] = (
        frame["option_rsi_30_reclaim"] & frame["green_candle"]
    ).fillna(False)

    # The exact boundary is intentional: opposite RSI == 60 is allowed.
    frame["opposite_rsi_veto"] = opposite_rsi.gt(opposite_rsi_block).fillna(False)
    frame["rsi_30_reclaim_blocked"] = (
        frame["candidate_signal"] & frame["opposite_rsi_veto"]
    )
    frame["opposite_rsi_missing_signal"] = (
        frame["candidate_signal"] & ~frame["opposite_rsi_available"]
    )
    frame["opposite_rsi_rejected_signal"] = (
        frame["candidate_signal"] & frame["opposite_rsi_veto"]
    )
    frame["premium_rejected_signal"] = False
    frame["minimum_premium_ok"] = True
    frame["option_rsi_30_touch"] = selected_rsi.le(30.0).fillna(False)
    frame["rsi_60_exit_signal"] = (
        previous_rsi.lt(60.0) & selected_rsi.ge(60.0)
    ).fillna(False)
    frame["buy_signal"] = (
        frame["candidate_signal"]
        & frame["opposite_rsi_available"]
        & ~frame["opposite_rsi_veto"]
    ).fillna(False)
    frame["side"] = side
    frame["regime"] = "RSI_ONLY"
    frame["entry_reason"] = np.where(
        frame["buy_signal"],
        f"{side} RSI crossed above 30 on a green candle; opposite RSI is <= {opposite_rsi_block}.",
        "",
    )
    if session_date is not None:
        local_dates = frame["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
        frame = frame.loc[local_dates.eq(session_date)].copy()
    return frame.reset_index(drop=True)

def collect_rejected_scenarios(
    scan: pd.DataFrame,
    *,
    side: str,
    strike: float,
    expiry: str,
    min_option_premium: float = 130.0,
    opposite_rsi_block: float = 60.0,
    max_samples: int = 50,
) -> list[dict]:
    """Explain only the actual RSI-rule rejection cases for a selected contract."""
    if scan.empty:
        return []
    rejected: list[dict] = []

    def add(row: pd.Series, code: str, reason: str, **fields):
        if len(rejected) >= max_samples:
            return
        rejected.append({
            "timestamp": str(row.get("timestamp")),
            "side": side,
            "strike": float(strike),
            "expiry": str(expiry),
            "reason_code": code,
            "reason": reason,
            **fields,
        })

    def rows(column: str) -> pd.DataFrame:
        if column not in scan.columns:
            return scan.iloc[0:0]
        return scan.loc[scan[column].fillna(False).astype(bool)]

    blocked = rows("rsi_30_reclaim_blocked")
    for _, row in blocked.iterrows():
        add(
            row,
            "RSI_30_RECLAIM_BLOCKED_OPPOSITE_RSI_ABOVE_60",
            f"{side} RSI reclaimed above 30 on a green candle, but the opposite option RSI was greater than {opposite_rsi_block}.",
            selected_option_rsi=float(row["option_rsi"]),
            opposite_option_rsi=float(row["opposite_option_rsi"]),
        )

    missing = rows("opposite_rsi_missing_signal")
    for _, row in missing.iterrows():
        add(
            row,
            "OPPOSITE_SIDE_RSI_MISSING_OR_STALE",
            "The same-strike, same-expiry opposite option RSI was missing or more than 60 seconds stale; entry blocked.",
            selected_option_rsi=float(row["option_rsi"]),
        )

    red_reclaim = scan[
        scan["option_rsi_30_reclaim"].fillna(False)
        & ~scan["green_candle"].fillna(False)
    ]
    for _, row in red_reclaim.iterrows():
        add(
            row,
            "RSI_30_RECLAIM_CANDLE_NOT_GREEN",
            f"{side} RSI reclaimed above 30, but the signal candle was not green (close must be greater than open).",
            selected_option_rsi=float(row["option_rsi"]),
            option_open=float(row["option_open"]),
            option_close=float(row["option_close"]),
        )

    return rejected


def simulate_trade(
    frame: pd.DataFrame,
    *,
    lots: int,
    lot_size: int,
    stop_loss_pct: float = 20.0,
    slippage_points_per_side: float = 0.0,
    charges_per_lot_round_trip: float = 0.0,
    breakeven_rsi: float = 50.0,
    exit_rsi: float = 60.0,
    min_entry_premium: float = 0.0,
) -> dict | None:
    """RSI-only trade lifecycle: signal-close entry, RSI-50 breakeven, RSI-60 exit.

    The initial protective premium stop is a risk control; it is not an entry
    indicator. No price targets, partial exits, EMA/VWAP or volume/OI filters.
    """
    if frame.empty or "buy_signal" not in frame or not frame["buy_signal"].fillna(False).any():
        return None
    if lots < 1 or lot_size < 1 or stop_loss_pct <= 0:
        raise ValueError("lots, lot_size and stop_loss_pct must be positive")
    if slippage_points_per_side < 0 or charges_per_lot_round_trip < 0:
        raise ValueError("Slippage and charges cannot be negative")
    if not 0 < breakeven_rsi < exit_rsi <= 100:
        raise ValueError("RSI levels must satisfy 0 < breakeven_rsi < exit_rsi <= 100")

    data = frame.reset_index(drop=True)
    signal_idx = int(np.flatnonzero(data["buy_signal"].fillna(False).to_numpy())[0])
    entry_row = data.loc[signal_idx]
    entry = float(entry_row.get("option_close", entry_row.get("close"))) + slippage_points_per_side
    if not np.isfinite(entry) or entry <= 0:
        return None

    signal_timestamp = pd.to_datetime(entry_row["timestamp"], utc=True, errors="coerce")
    entry_close_time = (signal_timestamp + pd.Timedelta(minutes=1)).isoformat()
    stop = entry * (1 - stop_loss_pct / 100)
    remaining = lots
    fills = []
    breakeven_triggered = False
    breakeven_time = None
    exit_idx = len(data) - 1
    final_reason = "SESSION_END"

    # The signal candle is the fill candle. Risk management begins on the
    # following complete one-minute candle, avoiding look-ahead into its low.
    for idx in range(signal_idx + 1, len(data)):
        row = data.loc[idx]
        low = float(row.get("option_low", row.get("low")))
        close = float(row.get("option_close", row.get("close")))
        open_price = float(row.get("option_open", row.get("open")))
        timestamp = pd.to_datetime(row["timestamp"], utc=True, errors="coerce")
        bar_close_time = (timestamp + pd.Timedelta(minutes=1)).isoformat()

        if remaining and np.isfinite(low) and low <= stop:
            # Account for a gap below a resting stop on a long option.
            raw_fill = min(stop, open_price) if np.isfinite(open_price) else stop
            fill = raw_fill - slippage_points_per_side
            reason = "BREAKEVEN_STOP" if breakeven_triggered and stop >= entry else "STOP_LOSS"
            fills.append({"timestamp": bar_close_time, "price": fill, "lots": remaining, "reason": reason})
            remaining = 0
            exit_idx = idx
            final_reason = reason
            break

        option_rsi = pd.to_numeric(pd.Series([row.get("option_rsi")]), errors="coerce").iloc[0]
        previous_rsi = pd.to_numeric(pd.Series([row.get("option_rsi_previous")]), errors="coerce").iloc[0]
        if pd.isna(previous_rsi) and idx > 0:
            previous_rsi = pd.to_numeric(pd.Series([data.loc[idx - 1].get("option_rsi")]), errors="coerce").iloc[0]
        rsi_exit = pd.notna(previous_rsi) and pd.notna(option_rsi) and float(previous_rsi) < exit_rsi <= float(option_rsi)

        if remaining and rsi_exit:
            fill = close - slippage_points_per_side
            fills.append({
                "timestamp": bar_close_time,
                "price": fill,
                "lots": remaining,
                "reason": f"RSI_{int(exit_rsi)}_EXIT",
            })
            remaining = 0
            exit_idx = idx
            final_reason = f"RSI_{int(exit_rsi)}_EXIT"
            break

        # RSI 50 moves the whole position's protective stop to cost. The new
        # stop becomes active from the next one-minute candle.
        if remaining and not breakeven_triggered and pd.notna(option_rsi) and float(option_rsi) >= breakeven_rsi:
            stop = max(stop, entry)
            breakeven_triggered = True
            breakeven_time = bar_close_time

    if remaining:
        row = data.loc[exit_idx]
        close = float(row.get("option_close", row.get("close")))
        timestamp = pd.to_datetime(row["timestamp"], utc=True, errors="coerce")
        fills.append({
            "timestamp": (timestamp + pd.Timedelta(minutes=1)).isoformat(),
            "price": close - slippage_points_per_side,
            "lots": remaining,
            "reason": "SESSION_END",
        })

    held = data.loc[signal_idx + 1:exit_idx]
    if held.empty:
        held = data.loc[[signal_idx]]
    highs = pd.to_numeric(held.get("option_high", held.get("high")), errors="coerce")
    lows = pd.to_numeric(held.get("option_low", held.get("low")), errors="coerce")
    mfe = max(0.0, float(highs.max() - entry))
    mae = max(0.0, float(entry - lows.min()))
    points_lots = sum((float(fill["price"]) - entry) * int(fill["lots"]) for fill in fills)
    gross = points_lots * lot_size
    charges = lots * charges_per_lot_round_trip
    last_row = data.loc[exit_idx]
    exit_timestamp = pd.to_datetime(last_row["timestamp"], utc=True, errors="coerce")
    return {
        "side": str(entry_row.get("side", "UNKNOWN")),
        "signal_bar_time": str(entry_row["timestamp"]),
        "signal_time": entry_close_time,
        "entry_time": entry_close_time,
        "entry_price": round(entry, 4),
        "entry_rsi": float(entry_row["option_rsi"]) if pd.notna(entry_row.get("option_rsi")) else None,
        "exit_time": (exit_timestamp + pd.Timedelta(minutes=1)).isoformat(),
        "exit_rsi": float(last_row["option_rsi"]) if pd.notna(last_row.get("option_rsi")) else None,
        "exit_reason": final_reason,
        "exit_fills": fills,
        "lots": lots,
        "lot_size": lot_size,
        "quantity": lots * lot_size,
        "stop_loss_pct": stop_loss_pct,
        "breakeven_rsi": breakeven_rsi,
        "exit_rsi_level": exit_rsi,
        "breakeven_triggered": breakeven_triggered,
        "breakeven_time": breakeven_time,
        "mfe_points": round(mfe, 4),
        "mae_points": round(mae, 4),
        "mfe_pct": round(mfe / entry * 100, 4),
        "mae_pct": round(mae / entry * 100, 4),
        "gross_pnl": round(gross, 2),
        "charges": round(charges, 2),
        "net_pnl": round(gross - charges, 2),
        "closed_lots": lots,
    }

def _iso_date(value) -> str | None:
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date().isoformat()


def run_date_range_backtest(catalog, *, start_date: date, end_date: date, option_type: str,
                            strike_offset: int = 0, lots: int = 2, stop_loss_pct: float = 20.0,
                            slippage_points_per_side: float = 0.0,
                            charges_per_lot_round_trip: float = 0.0,
                            min_option_premium: float = 130.0,
                            opposite_rsi_block: float = 60.0,
                            breakeven_rsi: float = 50.0,
                            exit_rsi: float = 60.0) -> dict:
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    mapping = catalog.mapping.copy()
    mapping["trade_date"] = mapping["trade_date"].map(_iso_date)
    mapping = mapping[mapping["trade_date"].notna()
                      & (mapping["trade_date"] >= start_date.isoformat())
                      & (mapping["trade_date"] <= end_date.isoformat())].sort_values("trade_date")
    trades, skipped, rejected_scenarios = [], [], []
    rejection_counts = {
        "rsi_30_opposite_side_trap": 0,
        "opposite_side_rsi_veto": 0,
        "opposite_side_data_unavailable": 0,
        "entry_premium_below_floor": 0,
        "no_complete_entry_confirmation": 0,
    }

    for row in mapping.to_dict("records"):
        day = row["trade_date"]
        if pd.isna(row.get("atm_strike")) or pd.isna(row.get("strike_step")):
            skipped.append({"trade_date": day, "reason": "ATM strike or strike step missing from mapping."})
            continue
        strike = float(row["atm_strike"]) + int(strike_offset) * float(row["strike_step"])
        expiry = _iso_date(row.get("expiry"))
        if expiry is None:
            skipped.append({"trade_date": day, "reason": "Exact expiry is missing from daily mapping; contract selection is blocked."})
            continue
        choices = catalog.available_contracts(day, option_type)
        matches = [c for c in choices if abs(float(c["strike"]) - strike) < 0.01
                   and _iso_date(c["expiry"]) == expiry]
        if not matches:
            skipped.append({"trade_date": day, "reason": "Requested strike/expiry has no actual candles.",
                            "strike": strike, "expiry": expiry})
            continue
        contract = matches[0]
        spot_reader = getattr(catalog, "spot_history_candles", catalog.spot_candles)
        option_reader = getattr(catalog, "option_history_candles", catalog.option_candles)
        spot = pd.DataFrame(spot_reader(day))
        option = pd.DataFrame(option_reader(day, contract["instrument_key"]))
        opposite_type = "PE" if option_type == "CE" else "CE"
        opposite_contracts = catalog.available_contracts(day, opposite_type)
        opposite_contract = next((
            item for item in opposite_contracts
            if abs(float(item["strike"]) - strike) < 0.01
            and _iso_date(item["expiry"]) == expiry
            and str(item.get("option_type", opposite_type)).upper() == opposite_type
        ), None)
        opposite_option = (
            pd.DataFrame(option_reader(day, opposite_contract["instrument_key"]))
            if opposite_contract is not None else None
        )
        try:
            scan = build_signal_frame(
                spot, option, option_type, opposite_option=opposite_option,
                min_option_premium=min_option_premium, opposite_rsi_block=opposite_rsi_block,
                session_date=day,
            )
        except ValueError as exc:
            skipped.append({"trade_date": day, "reason": str(exc), "instrument_key": contract["instrument_key"]})
            continue
        if not scan.empty:
            missing_pair_rows = scan[scan["opposite_rsi_missing_signal"]]
            if not missing_pair_rows.empty:
                rejection_counts["no_complete_entry_confirmation"] += int(len(missing_pair_rows))
                rejection_counts["opposite_side_data_unavailable"] += int(len(missing_pair_rows))
                event = missing_pair_rows.iloc[0]
                rejected_scenarios.append({
                    "trade_date": day, "timestamp": str(event["timestamp"]), "side": option_type,
                    "strike": strike, "expiry": expiry, "reason_code": "OPPOSITE_SIDE_DATA_UNAVAILABLE",
                    "reason": "Same-strike, same-expiry opposite CE/PE RSI is unavailable; entry blocked.",
                })
            trap_rows = scan[scan["rsi_30_reclaim_blocked"]]
            if not trap_rows.empty:
                rejection_counts["rsi_30_opposite_side_trap"] += int(len(trap_rows))
                event = trap_rows.iloc[0]
                rejected_scenarios.append({
                    "trade_date": day, "timestamp": str(event["timestamp"]), "side": option_type,
                    "strike": strike, "expiry": expiry,
                    "selected_option_rsi": float(event["option_rsi"]),
                    "opposite_option_rsi": float(event["opposite_option_rsi"]),
                    "reason_code": "RSI_30_RECLAIM_BLOCKED_OPPOSITE_RSI_60",
                    "reason": f"{option_type} RSI touched/reclaimed 30 while opposite-side RSI was at/above {opposite_rsi_block}; entry rejected.",
                })
            veto_rows = scan[scan["opposite_rsi_rejected_signal"]]
            if not veto_rows.empty:
                rejection_counts["opposite_side_rsi_veto"] += int(len(veto_rows))
        lot_size = int(contract["lot_size"] or 0)
        if lot_size <= 0:
            skipped.append({"trade_date": day, "reason": "Manifest has no valid lot size.", "instrument_key": contract["instrument_key"]})
            continue
        trade = simulate_trade(scan, lots=lots, lot_size=lot_size, stop_loss_pct=stop_loss_pct,
                               slippage_points_per_side=slippage_points_per_side,
                               charges_per_lot_round_trip=charges_per_lot_round_trip,
                               breakeven_rsi=breakeven_rsi, exit_rsi=exit_rsi,
                               min_entry_premium=min_option_premium)
        if trade is None:
            if not scan.empty and scan["buy_signal"].any():
                signal_idx = int(scan.index[scan["buy_signal"]][0])
                entry_idx = signal_idx + 1
                if entry_idx < len(scan) and float(scan.loc[entry_idx, "option_open"]) < min_option_premium:
                    rejection_counts["entry_premium_below_floor"] += 1
                    rejected_scenarios.append({
                        "trade_date": day, "timestamp": str(scan.loc[entry_idx, "timestamp"]),
                        "side": option_type, "strike": strike, "expiry": expiry,
                        "option_premium": float(scan.loc[entry_idx, "option_open"]),
                        "minimum_option_premium": min_option_premium,
                        "reason_code": "ENTRY_OPEN_BELOW_PREMIUM_FLOOR",
                        "reason": f"Next-candle entry open is below ₹{min_option_premium:.2f}; entry rejected.",
                    })
            if not scan.empty and not scan["buy_signal"].any():
                rejection_counts["no_complete_entry_confirmation"] += 1
            skipped.append({"trade_date": day, "reason": "No complete ASTRA entry signal or entry eligibility in selected contract session.",
                            "strike": strike, "expiry": expiry})
            continue
        trade.update({"trade_date": day, "instrument_key": contract["instrument_key"],
                      "trading_symbol": contract["trading_symbol"], "strike": contract["strike"], "expiry": contract["expiry"]})
        trades.append(trade)

    net = sum(t["net_pnl"] for t in trades)
    gross = sum(t["gross_pnl"] for t in trades)
    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] < 0]
    gains = sum(t["net_pnl"] for t in wins)
    loss_total = abs(sum(t["net_pnl"] for t in losses))
    equity = pd.Series([t["net_pnl"] for t in trades], dtype=float).cumsum()
    dd = equity - equity.cummax() if not equity.empty else pd.Series(dtype=float)
    return {
        "status": "COMPLETED", "start_date": start_date.isoformat(), "end_date": end_date.isoformat(),
        "option_type": option_type, "strike_offset_from_daily_atm": strike_offset,
        "mapping_days": int(len(mapping)), "trades_count": len(trades), "skipped_days": len(skipped),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 2) if trades else 0.0,
        "gross_pnl": round(gross, 2), "net_pnl": round(net, 2),
        "profit_factor": round(gains / loss_total, 3) if loss_total else (None if not gains else "Infinity"),
        "max_drawdown": round(float(dd.min()), 2) if not dd.empty else 0.0,
        "average_mfe_points": round(float(np.mean([t["mfe_points"] for t in trades])), 3) if trades else 0.0,
        "average_mae_points": round(float(np.mean([t["mae_points"] for t in trades])), 3) if trades else 0.0,
        "parameters": {"lots": lots, "stop_loss_pct": stop_loss_pct,
                       "slippage_points_per_side": slippage_points_per_side,
                       "charges_per_lot_round_trip": charges_per_lot_round_trip,
                       "min_option_premium": min_option_premium,
                       "opposite_rsi_block": opposite_rsi_block,
                       "breakeven_rsi": breakeven_rsi, "exit_rsi": exit_rsi},
        "trades": trades, "skipped": skipped,
        "rejection_counts": rejection_counts, "rejected_scenarios": rejected_scenarios,
        "limitations": [
            "One trade maximum per trading day; the first complete signal is taken.",
            "Minute OHLC cannot establish intrabar event ordering; an existing protective stop is checked before the RSI-60 close exit.",
            "Charges and slippage are zero unless entered. Statutory levies are not automatically inferred.",
            "Historical option bid/ask, IV and Greeks are absent from the supplied candle files.",
            "This is a research replay, not evidence of future profitability.",
        ],
    }


def run_automatic_date_range_backtest(
    catalog,
    *,
    start_date: date,
    end_date: date,
    option_type: str = "BOTH",
    lots: int = 2,
    stop_loss_pct: float = 20.0,
    min_option_premium: float = 130.0,
    opposite_rsi_block: float = 60.0,
    breakeven_rsi: float = 50.0,
    exit_rsi: float = 60.0,
    slippage_points_per_side: float = 0.0,
    charges_per_lot_round_trip: float = 0.0,
    max_rejection_samples: int = 500,
) -> dict:
    """Scan mapped strikes with RSI-only signals; select the first valid signal per day."""
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    if option_type not in ("CE", "PE", "BOTH"):
        raise ValueError("option_type must be CE, PE or BOTH")
    if opposite_rsi_block <= 0:
        raise ValueError("opposite_rsi_block must be positive")

    mapping = catalog.mapping.copy()
    mapping["trade_date"] = mapping["trade_date"].map(_iso_date)
    mapping = mapping[
        mapping["trade_date"].notna()
        & (mapping["trade_date"] >= start_date.isoformat())
        & (mapping["trade_date"] <= end_date.isoformat())
    ].sort_values("trade_date")

    sides = ["CE", "PE"] if option_type == "BOTH" else [option_type]
    trades, skipped = [], []
    rejection_counts = {
        "opposite_side_rsi_above_60": 0,
        "opposite_side_data_unavailable": 0,
        "rsi_30_reclaim_opposite_side_trap": 0,
        "red_signal_candle": 0,
        "no_rsi_30_reclaim": 0,
        "missing_actual_contract_or_expiry": 0,
    }
    rejection_samples: list[dict] = []
    scanned_contracts = 0
    eligible_contracts = 0

    def add_rejection(item: dict) -> None:
        if len(rejection_samples) < max_rejection_samples:
            rejection_samples.append(item)

    for day_row in mapping.to_dict("records"):
        day = day_row["trade_date"]
        atm = pd.to_numeric(pd.Series([day_row.get("atm_strike")]), errors="coerce").iloc[0]
        step = pd.to_numeric(pd.Series([day_row.get("strike_step")]), errors="coerce").iloc[0]
        expiry = _iso_date(day_row.get("expiry"))
        if pd.isna(atm) or pd.isna(step) or expiry is None:
            skipped.append({"trade_date": day, "reason": "Daily ATM, strike step or exact expiry is missing."})
            rejection_counts["missing_actual_contract_or_expiry"] += 1
            continue

        raw_strikes = day_row.get("strikes")
        mapped_strikes: set[float] = set()
        if isinstance(raw_strikes, str) and raw_strikes.strip():
            for value in raw_strikes.split(";"):
                try:
                    mapped_strikes.add(round(float(value.strip()), 2))
                except ValueError:
                    continue
        if not mapped_strikes:
            mapped_strikes = {
                round(float(atm) + offset * float(step), 2) for offset in range(-10, 11)
            }

        all_contracts = []
        for side in ("CE", "PE"):
            for item in catalog.available_contracts(day, side):
                if _iso_date(item.get("expiry")) != expiry:
                    continue
                strike = round(float(item["strike"]), 2)
                if strike not in mapped_strikes:
                    continue
                all_contracts.append(item)

        contracts_for_day = [
            item for item in all_contracts
            if str(item.get("option_type", "")).upper() in sides
        ]
        if not contracts_for_day:
            skipped.append({
                "trade_date": day,
                "reason": "No actual option candles for mapped strikes and exact daily expiry.",
            })
            rejection_counts["missing_actual_contract_or_expiry"] += 1
            continue

        by_pair = {
            (round(float(item["strike"]), 2), str(item.get("option_type", "")).upper()): item
            for item in all_contracts
        }
        grouped = {}
        if hasattr(catalog, "option_day_candles"):
            day_candles = catalog.option_day_candles(day)
            if day_candles is not None and not day_candles.empty:
                day_candles = day_candles.copy()
                day_candles["instrument_key"] = day_candles["instrument_key"].astype(str)
                grouped = {
                    key: value.sort_values("timestamp").copy()
                    for key, value in day_candles.groupby("instrument_key", sort=False)
                }
        spot = pd.DataFrame(catalog.spot_candles(day))
        candidates = []

        for contract in contracts_for_day:
            scanned_contracts += 1
            side = str(contract.get("option_type", "")).upper()
            strike = round(float(contract["strike"]), 2)
            opposite_side = "PE" if side == "CE" else "CE"
            opposite_contract = by_pair.get((strike, opposite_side))
            option = grouped.get(str(contract["instrument_key"]))
            if option is None:
                option = pd.DataFrame(catalog.option_candles(day, contract["instrument_key"]))
            opposite_option = None
            if opposite_contract is not None:
                opposite_option = grouped.get(str(opposite_contract["instrument_key"]))
                if opposite_option is None:
                    opposite_option = pd.DataFrame(
                        catalog.option_candles(day, opposite_contract["instrument_key"])
                    )

            try:
                scan = build_signal_frame(
                    spot, option, side,
                    opposite_option=opposite_option,
                    opposite_rsi_block=opposite_rsi_block,
                )
            except ValueError as exc:
                add_rejection({
                    "trade_date": day, "side": side, "strike": strike, "expiry": expiry,
                    "reason_code": "INVALID_CANDLES", "reason": str(exc),
                })
                continue
            if scan.empty:
                continue

            candidates_only = scan[scan["candidate_signal"]]
            if candidates_only.empty:
                # Count reclaim attempts separately from red candles; never
                # label every RSI <=30 touch as a rejected trade setup.
                reclaim = scan[scan["option_rsi_30_reclaim"]]
                red = reclaim[~reclaim["green_candle"]]
                rejection_counts["red_signal_candle"] += int(len(red))
                rejection_counts["no_rsi_30_reclaim"] += int(
                    max(0, len(scan) - len(reclaim))
                )
                if not red.empty:
                    event = red.iloc[0]
                    add_rejection({
                        "trade_date": day, "timestamp": str(event["timestamp"]),
                        "side": side, "strike": strike, "expiry": expiry,
                        "selected_option_rsi": float(event["option_rsi"]),
                        "reason_code": "RSI_RECLAIM_CANDLE_NOT_GREEN",
                        "reason": "RSI crossed above 30 but the selected option candle was not green.",
                    })
                continue

            missing = candidates_only[candidates_only["opposite_rsi_missing_signal"]]
            if not missing.empty:
                rejection_counts["opposite_side_data_unavailable"] += int(len(missing))
                event = missing.iloc[0]
                add_rejection({
                    "trade_date": day, "timestamp": str(event["timestamp"]), "side": side,
                    "strike": strike, "expiry": expiry,
                    "reason_code": "OPPOSITE_SIDE_RSI_MISSING_OR_STALE",
                    "reason": "The same-strike, same-expiry opposite option RSI is missing or stale; entry blocked.",
                })

            veto = candidates_only[candidates_only["opposite_rsi_rejected_signal"]]
            if not veto.empty:
                rejection_counts["opposite_side_rsi_above_60"] += int(len(veto))
                rejection_counts["rsi_30_reclaim_opposite_side_trap"] += int(len(veto))
                event = veto.iloc[0]
                add_rejection({
                    "trade_date": day, "timestamp": str(event["timestamp"]), "side": side,
                    "strike": strike, "expiry": expiry,
                    "selected_option_rsi": float(event["option_rsi"]),
                    "opposite_side": opposite_side,
                    "opposite_option_rsi": float(event["opposite_option_rsi"]),
                    "reason_code": "RSI_30_RECLAIM_BLOCKED_OPPOSITE_RSI_ABOVE_60",
                    "reason": f"{side} RSI reclaimed above 30 on a green candle while {opposite_side} RSI was greater than 60.",
                })

            accepted = scan[scan["buy_signal"]]
            if accepted.empty:
                continue
            eligible_contracts += 1
            trade = simulate_trade(
                scan,
                lots=lots,
                lot_size=int(contract.get("lot_size") or 0),
                stop_loss_pct=stop_loss_pct,
                slippage_points_per_side=slippage_points_per_side,
                charges_per_lot_round_trip=charges_per_lot_round_trip,
                breakeven_rsi=breakeven_rsi,
                exit_rsi=exit_rsi,
            )
            if trade is None:
                continue
            trade.update({
                "trade_date": day,
                "instrument_key": contract["instrument_key"],
                "trading_symbol": contract["trading_symbol"],
                "strike": strike,
                "expiry": expiry,
                "distance_from_atm": abs(strike - float(atm)),
            })
            candidates.append(trade)

        # The portfolio mode still takes at most one trade per day. Its primary
        # selector is earliest confirmed RSI signal; proximity to ATM is only a
        # deterministic tie-breaker, never an indicator confirmation.
        candidates.sort(key=lambda item: (
            item["signal_time"],
            item["distance_from_atm"],
            0 if item["side"] == "CE" else 1,
        ))
        if candidates:
            chosen = candidates[0]
            chosen.pop("distance_from_atm", None)
            trades.append(chosen)
            for rejected in candidates[1:]:
                add_rejection({
                    "trade_date": day,
                    "side": rejected["side"],
                    "strike": rejected["strike"],
                    "expiry": rejected["expiry"],
                    "reason_code": "ANOTHER_EARLIER_DAILY_SIGNAL_SELECTED",
                    "reason": "Another valid RSI-only signal occurred earlier; the one-trade-per-day portfolio limit selected it.",
                })

    net = sum(item["net_pnl"] for item in trades)
    gross = sum(item["gross_pnl"] for item in trades)
    wins = [item for item in trades if item["net_pnl"] > 0]
    losses = [item for item in trades if item["net_pnl"] < 0]
    positive = sum(item["net_pnl"] for item in wins)
    negative = abs(sum(item["net_pnl"] for item in losses))
    equity = pd.Series([item["net_pnl"] for item in trades], dtype=float).cumsum()
    drawdown = equity - equity.cummax() if not equity.empty else pd.Series(dtype=float)
    return {
        "status": "COMPLETED",
        "mode": "AUTOMATIC_MAPPED_STRIKE_SCAN_RSI_ONLY",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "option_type": option_type,
        "opposite_rsi_block": opposite_rsi_block,
        "breakeven_rsi": breakeven_rsi,
        "exit_rsi": exit_rsi,
        "mapping_days": int(len(mapping)),
        "scanned_contracts": scanned_contracts,
        "eligible_contracts": eligible_contracts,
        "trades_count": len(trades),
        "skipped_days": len(skipped),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 2) if trades else None,
        "gross_pnl": round(gross, 2),
        "net_pnl": round(net, 2),
        "profit_factor": round(positive / negative, 3) if negative else (None if not positive else "Infinity"),
        "max_drawdown": round(float(drawdown.min()), 2) if not drawdown.empty else 0.0,
        "average_mfe_points": round(float(np.mean([item["mfe_points"] for item in trades])), 3) if trades else 0.0,
        "average_mae_points": round(float(np.mean([item["mae_points"] for item in trades])), 3) if trades else 0.0,
        "trades": trades,
        "skipped": skipped,
        "rejection_counts": rejection_counts,
        "rejected_scenarios": rejection_samples,
        "rejected_scenarios_truncated": sum(rejection_counts.values()) > len(rejection_samples),
        "parameters": {
            "lots": lots,
            "stop_loss_pct": stop_loss_pct,
            "slippage_points_per_side": slippage_points_per_side,
            "charges_per_lot_round_trip": charges_per_lot_round_trip,
            "opposite_rsi_block": opposite_rsi_block,
            "breakeven_rsi": breakeven_rsi,
            "exit_rsi": exit_rsi,
            "entry_model": "Confirmed signal candle close",
        },
        "selection_rule": "Scan actual mapped CE/PE contracts and take the earliest valid RSI-only signal per trading day; closest-to-ATM is used only to break equal-time ties.",
        "limitations": [
            "Entry is the signal candle close and exit is the confirmed RSI-60 candle close, subject to the initial/RSI-50 breakeven protective stop.",
            "Exactly 60 on the opposite option RSI is allowed; only values strictly above 60 block an entry.",
            "The minimum ₹130 premium selector is not used as an additional built-in RSI signal filter.",
            "No EMA, VWAP, MACD, Bollinger Bands, ADX, NIFTY breakout, volume or OI entry conditions are used.",
            "Historical bid/ask, IV and Greeks are unavailable in the supplied candle files.",
            "One-minute OHLC cannot identify intrabar event ordering; an existing protective stop is checked before the RSI-60 close exit.",
            "One selected trade per trading day is included in this automatic portfolio mode.",
            "Charges and slippage are zero unless configured.",
        ],
    }
