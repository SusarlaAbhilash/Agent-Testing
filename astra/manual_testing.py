from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import add_option_indicators, rsi, resample_spot_5m


DEFAULT_RULES = {
    "rsi_period": 14,
    "option_rsi_previous_max": 30.0,
    "option_rsi_current_min_exclusive": 30.0,
    "require_green_candle": True,
    "opposite_option_rsi_max_inclusive": 60.0,
    "opposite_rsi_max_age_seconds": 60,
    "initial_stop_loss_pct": 20.0,
    "breakeven_at_option_rsi": 50.0,
    "full_exit_at_option_rsi": 60.0,
    "entry_price": "Confirmed RSI signal candle close",
    "exit_price": "Confirmed RSI-60 candle close or protective stop fill",
    "strategy_indicators": "RSI(14) only",
}


def _json_number(value):
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _time_label(value: pd.Timestamp) -> str:
    return value.tz_convert("Asia/Kolkata").strftime("%H:%M")


def _as_datetime(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
    result = result.dropna(subset=["timestamp"]).sort_values("timestamp")
    result = result.drop_duplicates("timestamp").reset_index(drop=True)
    for column in ("open", "high", "low", "close", "volume", "oi"):
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def _spot_context(spot: pd.DataFrame) -> pd.DataFrame:
    """NIFTY is displayed for visual context only; it is not an entry filter."""
    frame = _as_datetime(spot)
    frame["rsi1m"] = rsi(frame["close"], 14)
    five = resample_spot_5m(frame)
    five = five[five["is_complete"]].copy()
    five["timestamp"] = pd.to_datetime(five["timestamp"], errors="coerce").dt.tz_convert("UTC")
    five["bar_complete_at"] = five["timestamp"] + pd.Timedelta(minutes=5)
    frame["bar_close_time"] = frame["timestamp"] + pd.Timedelta(minutes=1)
    merged = pd.merge_asof(
        frame.sort_values("bar_close_time"),
        five[["bar_complete_at", "rsi_5m"]].sort_values("bar_complete_at"),
        left_on="bar_close_time",
        right_on="bar_complete_at",
        direction="backward",
    )
    return merged.sort_values("timestamp").reset_index(drop=True)


def _option_frame(option: pd.DataFrame) -> pd.DataFrame:
    frame = add_option_indicators(_as_datetime(option))
    frame["rsi_previous"] = frame["rsi_option"].shift(1)
    return frame


def _latest_checklist(frame: pd.DataFrame, side: str) -> list[dict]:
    if frame.empty:
        return []
    row = frame.iloc[-1]
    checks = [
        (
            "Own option RSI 30 reclaim",
            bool(row.get("option_rsi_30_reclaim", False)),
            "Previous RSI <= 30 and current confirmed RSI > 30",
        ),
        (
            "Green signal candle",
            bool(row.get("green_candle", False)),
            "Current option candle close > open",
        ),
        (
            "Opposite option RSI is available",
            bool(row.get("opposite_rsi_available", False)),
            "Same strike and expiry; latest opposite candle no more than 60 seconds stale",
        ),
        (
            "Opposite option RSI <= 60",
            bool(row.get("opposite_rsi_allowed", False)),
            "Exactly 60 is allowed; only a value > 60 blocks entry",
        ),
    ]
    return [{"name": name, "passed": passed, "detail": detail} for name, passed, detail in checks]


def _simulate_option(
    frame: pd.DataFrame,
    side: str,
) -> tuple[list[dict], list[dict], list[float | None]]:
    markers: list[dict] = []
    trades: list[dict] = []
    stop_line: list[float | None] = [None] * len(frame)
    index = 0
    while index < len(frame):
        if not bool(frame.iloc[index].get("entry_signal", False)):
            index += 1
            continue

        signal_row = frame.iloc[index]
        entry_price = float(signal_row["close"])
        if not np.isfinite(entry_price) or entry_price <= 0:
            index += 1
            continue
        signal_time = signal_row["timestamp"] + pd.Timedelta(minutes=1)
        markers.append({
            "kind": "SIGNAL", "label": "RSI BUY SIGNAL",
            "timestamp": signal_time.isoformat(), "index": index, "price": entry_price,
        })
        markers.append({
            "kind": "ENTRY", "label": "BUY",
            "timestamp": signal_time.isoformat(), "index": index, "price": entry_price,
        })

        stop = entry_price * (1.0 - DEFAULT_RULES["initial_stop_loss_pct"] / 100.0)
        exit_index = len(frame) - 1
        exit_price = float(frame.iloc[-1]["close"])
        exit_reason = "SESSION_END"
        breakeven_time = None
        exited = False

        # Entry is the confirmed signal candle close; the signal candle's low
        # is not checked because it occurred before the theoretical close fill.
        for held_index in range(index + 1, len(frame)):
            row = frame.iloc[held_index]
            stop_line[held_index] = stop
            low = float(row["low"])
            open_price = float(row["open"])
            close = float(row["close"])

            if np.isfinite(low) and low <= stop:
                exit_price = min(stop, open_price) if np.isfinite(open_price) else stop
                exit_index = held_index
                exit_reason = "BREAKEVEN_STOP" if stop >= entry_price else "INITIAL_STOP"
                exited = True
                break

            previous_rsi = row.get("rsi_previous")
            current_rsi = row.get("rsi")
            if (
                pd.notna(previous_rsi) and pd.notna(current_rsi)
                and float(previous_rsi) < DEFAULT_RULES["full_exit_at_option_rsi"]
                and float(current_rsi) >= DEFAULT_RULES["full_exit_at_option_rsi"]
            ):
                exit_price = close
                exit_index = held_index
                exit_reason = "RSI_60_EXIT"
                exited = True
                break

            if pd.notna(current_rsi) and float(current_rsi) >= DEFAULT_RULES["breakeven_at_option_rsi"]:
                stop = max(stop, entry_price)
                breakeven_time = (row["timestamp"] + pd.Timedelta(minutes=1)).isoformat()

        stop_line[exit_index] = exit_price if exit_reason in ("BREAKEVEN_STOP", "INITIAL_STOP") else stop_line[exit_index]
        exit_row = frame.iloc[exit_index]
        exit_time = exit_row["timestamp"] + pd.Timedelta(minutes=1)
        markers.append({
            "kind": "EXIT" if exited else "OPEN",
            "label": exit_reason if exited else "OPEN AT LAST CANDLE",
            "timestamp": exit_time.isoformat(),
            "index": exit_index,
            "price": float(exit_price),
        })
        trades.append({
            "side": side,
            "signal_time": signal_time.isoformat(),
            "entry_time": signal_time.isoformat(),
            "entry_price": entry_price,
            "entry_rsi": _json_number(signal_row.get("rsi")),
            "exit_time": exit_time.isoformat(),
            "exit_price": float(exit_price) if exited or exit_reason == "SESSION_END" else None,
            "exit_rsi": _json_number(exit_row.get("rsi")),
            "exit_reason": exit_reason,
            "breakeven_time": breakeven_time,
            "status": "CLOSED" if exited or exit_reason == "SESSION_END" else "OPEN",
        })
        index = exit_index + 1
    return markers, trades, stop_line


def _build_option_chart(
    option: pd.DataFrame,
    opposite: pd.DataFrame,
    side: str,
    trade_date: str,
) -> dict:
    frame = _option_frame(option)
    opposite_frame = _option_frame(opposite)[["timestamp", "rsi_option"]].rename(
        columns={"rsi_option": "opposite_rsi"}
    ) if opposite is not None and not opposite.empty else pd.DataFrame(
        columns=["timestamp", "opposite_rsi"]
    )
    if not opposite_frame.empty:
        opposite_frame["timestamp"] = pd.to_datetime(opposite_frame["timestamp"], utc=True, errors="coerce")
        opposite_frame = opposite_frame.dropna(subset=["timestamp"]).sort_values("timestamp")
        frame = pd.merge_asof(
            frame.sort_values("timestamp"),
            opposite_frame,
            on="timestamp",
            direction="backward",
            tolerance=pd.Timedelta(seconds=DEFAULT_RULES["opposite_rsi_max_age_seconds"]),
        )
    else:
        frame["opposite_rsi"] = np.nan

    frame["option_rsi_30_reclaim"] = (
        frame["rsi_previous"].le(DEFAULT_RULES["option_rsi_previous_max"])
        & frame["rsi"].gt(DEFAULT_RULES["option_rsi_current_min_exclusive"])
    ).fillna(False)
    frame["green_candle"] = frame["close"] > frame["open"]
    frame["opposite_rsi_available"] = frame["opposite_rsi"].notna()
    frame["opposite_rsi_allowed"] = frame["opposite_rsi"].le(
        DEFAULT_RULES["opposite_option_rsi_max_inclusive"]
    ).fillna(False)
    frame["opposite_rsi_veto"] = frame["opposite_rsi"].gt(
        DEFAULT_RULES["opposite_option_rsi_max_inclusive"]
    ).fillna(False)
    frame["entry_signal"] = (
        frame["option_rsi_30_reclaim"]
        & frame["green_candle"]
        & frame["opposite_rsi_available"]
        & frame["opposite_rsi_allowed"]
    ).fillna(False)

    # RSI is calculated over every prior candle for this exact contract.
    # Only after calculation do we reduce the payload to the selected session.
    local_dates = frame["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
    frame = frame.loc[local_dates.eq(trade_date)].copy().reset_index(drop=True)
    markers, trades, stop_line = _simulate_option(frame, side)
    frame["stop_price"] = stop_line
    candles = []
    for row in frame.to_dict("records"):
        timestamp = row["timestamp"]
        candles.append({
            "timestamp": timestamp.isoformat(),
            "time": _time_label(timestamp),
            "open": _json_number(row["open"]),
            "high": _json_number(row["high"]),
            "low": _json_number(row["low"]),
            "close": _json_number(row["close"]),
            "volume": _json_number(row["volume"]),
            "oi": _json_number(row.get("oi")),
            "rsi": _json_number(row["rsi"]),
            "previous_rsi": _json_number(row["rsi_previous"]),
            "opposite_rsi": _json_number(row["opposite_rsi"]),
            "stop_price": _json_number(row["stop_price"]),
            "green_candle": bool(row["green_candle"]),
            "entry_signal": bool(row["entry_signal"]),
        })
    latest = frame.iloc[-1] if not frame.empty else None
    return {
        "side": side,
        "candles": candles,
        "markers": markers,
        "trades": trades,
        "latest_checks": _latest_checklist(frame, side),
        "latest_signal": bool(latest["entry_signal"]) if latest is not None else False,
        "latest_rsi": _json_number(latest["rsi"]) if latest is not None else None,
        "latest_opposite_rsi": _json_number(latest["opposite_rsi"]) if latest is not None else None,
        "latest_regime": "RSI_ONLY",
    }


def build_manual_testing_session(
    spot: pd.DataFrame,
    ce: pd.DataFrame,
    pe: pd.DataFrame,
    *,
    trade_date: str,
    ce_contract: dict,
    pe_contract: dict,
) -> dict:
    if spot.empty or ce.empty or pe.empty:
        raise ValueError("NIFTY spot, CE and PE one-minute candles are all required.")
    if abs(float(ce_contract["strike"]) - float(pe_contract["strike"])) >= 0.01:
        raise ValueError("The selected CE and PE must have the same strike for paired RSI checking.")
    if str(ce_contract["expiry"])[:10] != str(pe_contract["expiry"])[:10]:
        raise ValueError("The selected CE and PE must have the same expiry for paired RSI checking.")

    spot_context = _spot_context(spot)
    spot_dates = spot_context["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
    spot_context = spot_context.loc[spot_dates.eq(trade_date)].copy().reset_index(drop=True)
    ce_chart = _build_option_chart(ce, pe, "CE", trade_date)
    pe_chart = _build_option_chart(pe, ce, "PE", trade_date)

    nifty_candles = []
    for row in spot_context.to_dict("records"):
        nifty_candles.append({
            "timestamp": row["timestamp"].isoformat(),
            "time": _time_label(row["timestamp"]),
            "open": _json_number(row["open"]),
            "high": _json_number(row["high"]),
            "low": _json_number(row["low"]),
            "close": _json_number(row["close"]),
            "volume": _json_number(row["volume"]),
            "rsi": _json_number(row["rsi1m"]),
            "rsi5m": _json_number(row["rsi_5m"]),
        })
    return {
        "trade_date": trade_date,
        "expiry": str(ce_contract["expiry"])[:10],
        "strike": float(ce_contract["strike"]),
        "ce_contract": ce_contract,
        "pe_contract": pe_contract,
        "spot": {"candles": nifty_candles},
        "ce": ce_chart,
        "pe": pe_chart,
        "rules": DEFAULT_RULES,
        "summary": {
            "nifty_candles": len(nifty_candles),
            "ce_candles": len(ce_chart["candles"]),
            "pe_candles": len(pe_chart["candles"]),
            "ce_signals": sum(1 for marker in ce_chart["markers"] if marker["kind"] == "SIGNAL"),
            "pe_signals": sum(1 for marker in pe_chart["markers"] if marker["kind"] == "SIGNAL"),
            "ce_trades": len(ce_chart["trades"]),
            "pe_trades": len(pe_chart["trades"]),
        },
    }
