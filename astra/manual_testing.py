from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import rsi

DEFAULT_RULES = {
    "rsi_period": 14,
    "entry_rsi": 30.0,
    "opposite_rsi_max": 60.0,
    "breakeven_rsi": 50.0,
    "exit_rsi": 60.0,
    "initial_stop_loss_pct": 20.0,
    "entry_fill": "Confirmed signal candle close",
    "position_management": "Full position only; no partial targets and no trailing target.",
}


def _as_datetime(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
    result = result.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp")
    for column in ("open", "high", "low", "close", "volume", "oi"):
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.reset_index(drop=True)


def _tv_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Use the shared Wilder-RMA RSI implementation with SMA seeding."""
    return rsi(close, period)


def _spot_context(spot: pd.DataFrame, trade_date: str | None = None) -> pd.DataFrame:
    """NIFTY RSI context for display only; it never gates CE/PE option entries."""
    frame = _as_datetime(spot)
    frame["rsi1m"] = _tv_rsi(frame["close"], 14)
    local = frame["timestamp"].dt.tz_convert("Asia/Kolkata")
    frame["local_time"] = local.dt.strftime("%H:%M")
    frame["bar_close_time"] = frame["timestamp"] + pd.Timedelta(minutes=1)

    five = frame.copy()
    five["local_timestamp"] = five["timestamp"].dt.tz_convert("Asia/Kolkata")
    five = five.set_index("local_timestamp").resample(
        "5min", origin="start_day", offset="15min", label="left", closed="left"
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    ).dropna(subset=["close"]).reset_index()
    five["rsi5m"] = _tv_rsi(five["close"], 14)
    five["bar_complete_at"] = five["local_timestamp"].dt.tz_convert("UTC") + pd.Timedelta(minutes=5)
    frame = pd.merge_asof(
        frame.sort_values("bar_close_time"),
        five[["bar_complete_at", "rsi5m"]].sort_values("bar_complete_at"),
        left_on="bar_close_time",
        right_on="bar_complete_at",
        direction="backward",
    ).sort_values("timestamp").reset_index(drop=True)
    return frame


def _option_frame(option: pd.DataFrame) -> pd.DataFrame:
    frame = _as_datetime(option)
    rsi_column = next((name for name in ("option_rsi", "rsi_option", "rsi") if name in frame), None)
    frame["rsi"] = pd.to_numeric(frame[rsi_column], errors="coerce") if rsi_column else _tv_rsi(frame["close"], 14)
    frame["previous_rsi"] = frame["rsi"].shift(1)
    return frame


def _latest_checklist(frame: pd.DataFrame, side: str) -> list[dict]:
    if frame.empty:
        return []
    row = frame.iloc[-1]
    values = [
        ("Option RSI crossed upward through 30",
         bool(row.get("rsi_reclaim", False)),
         "Previous RSI <=30 and current RSI >30"),
        ("Signal candle is green",
         bool(row.get("green_candle", False)),
         "Option candle close > option candle open"),
        ("Opposite-side RSI is available",
         bool(row.get("opposite_rsi_available", False)),
         "Same strike and exact expiry; maximum age 60 seconds"),
        ("Opposite-side RSI is not above 60",
         bool(row.get("opposite_rsi_allowed", False)),
         "RSI exactly 60 is allowed"),
    ]
    return [{"name": name, "passed": passed, "detail": detail} for name, passed, detail in values]


def _json_number(value):
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _time_label(value: pd.Timestamp) -> str:
    return value.tz_convert("Asia/Kolkata").strftime("%H:%M")


def _simulate_option(frame: pd.DataFrame, side: str) -> tuple[list[dict], list[dict], list[float | None]]:
    markers: list[dict] = []
    trades: list[dict] = []
    stop_line: list[float | None] = [None] * len(frame)
    index = 0
    while index < len(frame):
        if not bool(frame.iloc[index].get("entry_signal", False)):
            index += 1
            continue
        signal_row = frame.iloc[index]
        if index >= len(frame) - 1:
            markers.append({
                "kind": "SIGNAL_NO_FILL",
                "label": "SIGNAL · NO LATER CANDLE",
                "timestamp": signal_row["timestamp"].isoformat(),
                "index": index,
                "price": float(signal_row["close"]),
            })
            index += 1
            continue

        entry_index = index
        entry_row = frame.iloc[entry_index]
        entry_price = float(entry_row["close"])
        if not np.isfinite(entry_price) or entry_price <= 0:
            index += 1
            continue
        stop = entry_price * (1.0 - DEFAULT_RULES["initial_stop_loss_pct"] / 100.0)
        option_rsi = entry_row.get("rsi")
        breakeven_time = None
        breakeven_triggered = pd.notna(option_rsi) and float(option_rsi) >= DEFAULT_RULES["breakeven_rsi"]
        if breakeven_triggered:
            stop = entry_price
            breakeven_time = entry_row["timestamp"].isoformat()
        markers.append({
            "kind": "SIGNAL",
            "label": "RSI 30 BUY SIGNAL",
            "timestamp": signal_row["timestamp"].isoformat(),
            "index": index,
            "price": entry_price,
        })
        markers.append({
            "kind": "ENTRY",
            "label": "BUY · SIGNAL CLOSE",
            "timestamp": entry_row["timestamp"].isoformat(),
            "index": entry_index,
            "price": entry_price,
        })
        exit_index = len(frame) - 1
        exit_price = None
        exit_reason = "OPEN"
        for held_index in range(entry_index + 1, len(frame)):
            row = frame.iloc[held_index]
            stop_line[held_index] = stop
            low = float(row["low"])
            current_rsi = row.get("rsi")
            previous_rsi = frame.iloc[held_index - 1].get("rsi")

            if np.isfinite(low) and low <= stop:
                exit_index = held_index
                exit_price = stop
                exit_reason = "BREAKEVEN STOP" if breakeven_triggered else "INITIAL STOP"
                break
            if (pd.notna(previous_rsi) and pd.notna(current_rsi)
                    and float(previous_rsi) < DEFAULT_RULES["exit_rsi"] <= float(current_rsi)):
                exit_index = held_index
                exit_price = float(row["close"])
                exit_reason = "RSI 60 EXIT"
                break
            if not breakeven_triggered and pd.notna(current_rsi) and float(current_rsi) >= DEFAULT_RULES["breakeven_rsi"]:
                stop = entry_price
                breakeven_triggered = True
                breakeven_time = row["timestamp"].isoformat()

        if exit_price is not None:
            stop_line[exit_index] = exit_price if exit_reason in ("BREAKEVEN STOP", "INITIAL STOP") else stop
            exit_row = frame.iloc[exit_index]
            markers.append({
                "kind": "EXIT",
                "label": exit_reason,
                "timestamp": exit_row["timestamp"].isoformat(),
                "index": exit_index,
                "price": float(exit_price),
            })
            trades.append({
                "side": side,
                "entry_time": entry_row["timestamp"].isoformat(),
                "entry_price": entry_price,
                "entry_rsi": _json_number(entry_row.get("rsi")),
                "opposite_rsi": _json_number(entry_row.get("opposite_rsi")),
                "exit_time": exit_row["timestamp"].isoformat(),
                "exit_price": float(exit_price),
                "exit_rsi": _json_number(exit_row.get("rsi")),
                "exit_reason": exit_reason,
                "breakeven_time": breakeven_time,
            })
            index = exit_index + 1
        else:
            last_row = frame.iloc[-1]
            markers.append({
                "kind": "OPEN",
                "label": "OPEN AT LAST CANDLE",
                "timestamp": last_row["timestamp"].isoformat(),
                "index": len(frame) - 1,
                "price": float(last_row["close"]),
            })
            trades.append({
                "side": side,
                "entry_time": entry_row["timestamp"].isoformat(),
                "entry_price": entry_price,
                "entry_rsi": _json_number(entry_row.get("rsi")),
                "opposite_rsi": _json_number(entry_row.get("opposite_rsi")),
                "exit_time": None,
                "exit_price": None,
                "exit_rsi": None,
                "exit_reason": "POSITION STILL OPEN",
                "breakeven_time": breakeven_time,
            })
            break
    return markers, trades, stop_line


def _build_option_chart(option: pd.DataFrame, opposite: pd.DataFrame, side: str, trade_date: str) -> dict:
    frame = _option_frame(option)
    opposite_frame = _option_frame(opposite)[["timestamp", "rsi"]].rename(columns={"rsi": "opposite_rsi"}) if opposite is not None and not opposite.empty else pd.DataFrame(columns=["timestamp", "opposite_rsi"])
    if not opposite_frame.empty:
        frame = pd.merge_asof(
            frame.sort_values("timestamp"),
            opposite_frame.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
            tolerance=pd.Timedelta(seconds=60),
        )
    else:
        frame["opposite_rsi"] = np.nan

    frame["rsi_reclaim"] = (
        (frame["previous_rsi"] <= 30.0) & (frame["rsi"] > 30.0)
    ).fillna(False)
    frame["green_candle"] = (frame["close"] > frame["open"]).fillna(False)
    frame["opposite_rsi_available"] = frame["opposite_rsi"].notna()
    frame["opposite_rsi_allowed"] = frame["opposite_rsi_available"] & (frame["opposite_rsi"] <= 60.0)
    frame["entry_signal"] = (
        frame["rsi_reclaim"] & frame["green_candle"] & frame["opposite_rsi_allowed"]
    ).fillna(False)

    # RSI is calculated on full instrument history first; only then is the
    # selected session sliced for display and one-day replay.
    local_date = frame["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
    frame = frame.loc[local_date == trade_date].reset_index(drop=True)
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
            "previous_rsi": _json_number(row["previous_rsi"]),
            "opposite_rsi": _json_number(row["opposite_rsi"]),
            "stop_price": _json_number(row["stop_price"]),
            "rsi_reclaim": bool(row["rsi_reclaim"]),
            "green_candle": bool(row["green_candle"]),
            "opposite_rsi_available": bool(row["opposite_rsi_available"]),
            "opposite_rsi_allowed": bool(row["opposite_rsi_allowed"]),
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

    spot_context = _spot_context(spot, trade_date)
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
            "rsi5m": _json_number(row["rsi5m"]),
        })

    return {
        "trade_date": trade_date,
        "expiry": str(ce_contract["expiry"])[:10],
        "strike": float(ce_contract["strike"]),
        "ce_contract": ce_contract,
        "pe_contract": pe_contract,
        "spot": {"candles": nifty_candles, "entry_filter": False},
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
