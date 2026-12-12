from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import adx, average_true_range, ema

# Values match pine/ASTRA_NIFTY_Option_Tester_v6.pine defaults.
DEFAULT_RULES = {
    "timeframe": "1 minute",
    "rsi_period": 14,
    "option_rsi_entry_cross": 30,
    "option_ema_period": 9,
    "minimum_option_premium": 130.0,
    "relative_volume_period": 20,
    "minimum_relative_volume": 1.10,
    "breakout_lookback": 20,
    "nifty_ema_fast": 5,
    "nifty_ema_slow": 20,
    "minimum_5m_adx": 18.0,
    "minimum_ema_spread_pct": 0.025,
    "atr_expansion_ratio": 1.50,
    "ce_nifty_rsi_1m_min": 55.0,
    "ce_nifty_rsi_5m_min": 52.0,
    "pe_nifty_rsi_1m_max": 45.0,
    "pe_nifty_rsi_5m_max": 48.0,
    "opposite_option_rsi_veto": 60.0,
    "initial_stop_loss_pct": 20.0,
    "breakeven_at_option_rsi": 50.0,
    "full_exit_at_option_rsi": 60.0,
    "session_start": "09:15",
    "last_entry_time": "15:15",
}


def _tv_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """TradingView-style RSI using Wilder RMA seeded with the first SMA."""
    values = pd.to_numeric(close, errors="coerce").astype(float)
    delta = values.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)

    def rma(series: pd.Series) -> pd.Series:
        array = series.to_numpy(dtype=float)
        output = np.full(len(array), np.nan, dtype=float)
        valid = np.flatnonzero(np.isfinite(array))
        if len(valid) < period:
            return pd.Series(output, index=series.index)
        seed_index = int(valid[period - 1])
        seed_values = array[valid[:period]]
        output[seed_index] = float(np.mean(seed_values))
        previous = output[seed_index]
        for index in range(seed_index + 1, len(array)):
            current = array[index]
            if not np.isfinite(current):
                previous = np.nan
                continue
            if not np.isfinite(previous):
                prior_valid = np.flatnonzero(np.isfinite(array[:index]))
                if len(prior_valid) < period:
                    continue
                seed_values = array[prior_valid[-period:]]
                previous = float(np.mean(seed_values))
            else:
                previous = ((previous * (period - 1)) + current) / period
            output[index] = previous
        return pd.Series(output, index=series.index)

    avg_gain, avg_loss = rma(gains), rma(losses)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    result = result.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    result = result.mask((avg_gain == 0) & (avg_loss == 0), 50.0)
    return result


def _vwap(frame: pd.DataFrame) -> pd.Series:
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    volume = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    cumulative_volume = volume.cumsum()
    result = (typical * volume).cumsum() / cumulative_volume.replace(0, np.nan)
    if result.notna().any():
        return result
    # Some index spot feeds contain zero volume. Use the repository's
    # documented futures-basis VWAP proxy rather than fabricating a VWAP.
    proxy = pd.to_numeric(frame.get("vwap_proxy"), errors="coerce")
    if proxy is not None and proxy.notna().any():
        return proxy
    return pd.Series(np.nan, index=frame.index)


def _as_datetime(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
    result = result.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp")
    for column in ("open", "high", "low", "close", "volume", "oi"):
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.reset_index(drop=True)


def _spot_context(spot: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    frame = _as_datetime(spot)
    frame["ema5"] = ema(frame["close"], 5)
    frame["ema20"] = ema(frame["close"], 20)
    frame["rsi1m"] = _tv_rsi(frame["close"], 14)
    frame["vwap"] = _vwap(frame)
    volume_present = pd.to_numeric(frame["volume"], errors="coerce").fillna(0).sum() > 0
    vwap_source = "NIFTY spot session VWAP" if volume_present else "Futures-basis VWAP proxy (spot volume unavailable)"
    frame["atr1m"] = average_true_range(frame, 14)
    frame["atr_average"] = frame["atr1m"].rolling(30, min_periods=30).mean()
    frame["atr_expansion"] = frame["atr1m"] / frame["atr_average"].replace(0, np.nan)
    frame["breakout_high"] = frame["high"].rolling(20, min_periods=20).max().shift(1)
    frame["breakout_low"] = frame["low"].rolling(20, min_periods=20).min().shift(1)
    frame["adx1m"] = adx(frame, 14)

    local = frame["timestamp"].dt.tz_convert("Asia/Kolkata")
    frame["local_time"] = local.dt.strftime("%H:%M")
    frame["session_ok"] = (local.dt.hour * 60 + local.dt.minute >= 9 * 60 + 15) & (
        local.dt.hour * 60 + local.dt.minute < 15 * 60 + 15
    )
    frame["bar_close_time"] = frame["timestamp"] + pd.Timedelta(minutes=1)

    five_source = frame.copy()
    five_source["local_timestamp"] = five_source["timestamp"].dt.tz_convert("Asia/Kolkata")
    indexed = five_source.set_index("local_timestamp")
    five_aggregation = {
        "open": ("open", "first"),
        "high": ("high", "max"),
        "low": ("low", "min"),
        "close": ("close", "last"),
        "volume": ("volume", "sum"),
    }
    if "vwap_proxy" in indexed.columns:
        five_aggregation["vwap_proxy"] = ("vwap_proxy", "last")
    five = indexed.resample(
        "5min", origin="start_day", offset="15min", label="left", closed="left"
    ).agg(**five_aggregation).dropna(subset=["close"]).reset_index()
    five["ema5"] = ema(five["close"], 5)
    five["ema20"] = ema(five["close"], 20)
    five["rsi5m"] = _tv_rsi(five["close"], 14)
    five["vwap"] = _vwap(five)
    five["adx5m"] = adx(five, 14)
    five["bar_complete_at"] = five["local_timestamp"].dt.tz_convert("UTC") + pd.Timedelta(minutes=5)
    five = five[["bar_complete_at", "close", "ema5", "ema20", "rsi5m", "vwap", "adx5m"]].rename(
        columns={
            "close": "nifty_close_5m",
            "ema5": "nifty_ema5_5m",
            "ema20": "nifty_ema20_5m",
            "vwap": "nifty_vwap_5m",
        }
    )
    merged = pd.merge_asof(
        frame.sort_values("bar_close_time"),
        five.sort_values("bar_complete_at"),
        left_on="bar_close_time",
        right_on="bar_complete_at",
        direction="backward",
    ).sort_values("timestamp").reset_index(drop=True)
    return merged, vwap_source


def _option_frame(option: pd.DataFrame) -> pd.DataFrame:
    frame = _as_datetime(option)
    frame["ema9"] = ema(frame["close"], 9)
    frame["rsi"] = _tv_rsi(frame["close"], 14)
    volume_average = frame["volume"].rolling(20, min_periods=20).mean()
    frame["relative_volume"] = frame["volume"] / volume_average.replace(0, np.nan)
    return frame


def _latest_checklist(frame: pd.DataFrame, side: str) -> list[dict]:
    if frame.empty:
        return []
    row = frame.iloc[-1]
    checks = [
        ("NSE session", bool(row.get("session_ok", False)), "09:15–15:15"),
        ("NIFTY 1m + completed 5m direction", bool(row.get("side_trend", False)), "EMA 5/20 and VWAP agree"),
        ("Sideways filter", not bool(row.get("sideways", True)), "5m ADX ≥ 18 and EMA spread ≥ 0.025%"),
        ("20-candle NIFTY breakout", bool(row.get("breakout_ok", False)), "Prior 20 completed one-minute candles"),
        ("NIFTY RSI confirmation", bool(row.get("spot_rsi_ok", False)), "CE ≥55/52; PE ≤45/48 on 1m/5m"),
        ("Option RSI 30 reclaim", bool(row.get("option_rsi_reclaim", False)), "Confirmed upward cross of 30"),
        ("Option above EMA 9", bool(row.get("option_ema_ok", False)), "Option close > EMA 9"),
        ("Minimum option premium", bool(row.get("premium_ok", False)), "Option close ≥ ₹130"),
        ("Relative volume", bool(row.get("relative_volume_ok", False)), "Option volume ≥ 1.10 × 20-bar average"),
        ("Paired opposite-side RSI", bool(row.get("opposite_data_ok", False)) and not bool(row.get("opposite_rsi_veto", False)), "Same strike/expiry data required; block at RSI ≥60"),
    ]
    return [{"name": name, "passed": passed, "detail": detail} for name, passed, detail in checks]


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
        markers.append({
            "kind": "SIGNAL",
            "label": "BUY SIGNAL",
            "timestamp": signal_row["timestamp"].isoformat(),
            "index": index,
            "price": float(signal_row["close"]),
        })
        entry_index = index + 1
        if entry_index >= len(frame):
            break
        entry_row = frame.iloc[entry_index]
        entry_price = float(entry_row["open"])
        if not np.isfinite(entry_price) or entry_price <= 0:
            index += 1
            continue
        stop = entry_price * (1.0 - DEFAULT_RULES["initial_stop_loss_pct"] / 100.0)
        markers.append({
            "kind": "ENTRY",
            "label": "BUY",
            "timestamp": entry_row["timestamp"].isoformat(),
            "index": entry_index,
            "price": entry_price,
        })
        exit_index = None
        exit_reason = "OPEN"
        exit_price = None
        breakeven_time = None
        for held_index in range(entry_index, len(frame)):
            row = frame.iloc[held_index]
            stop_line[held_index] = stop
            low = float(row["low"])
            option_rsi = row.get("rsi")
            if np.isfinite(low) and low <= stop:
                exit_index = held_index
                exit_price = stop
                exit_reason = "BREAKEVEN STOP" if stop >= entry_price else "INITIAL STOP"
                break
            if pd.notna(option_rsi) and float(option_rsi) >= DEFAULT_RULES["full_exit_at_option_rsi"]:
                exit_index = held_index
                exit_price = float(row["close"])
                exit_reason = "RSI 60 EXIT"
                break
            if pd.notna(option_rsi) and float(option_rsi) >= DEFAULT_RULES["breakeven_at_option_rsi"]:
                stop = max(stop, entry_price)
                breakeven_time = row["timestamp"].isoformat()
        if exit_index is not None:
            stop_line[exit_index] = exit_price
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
                "exit_time": exit_row["timestamp"].isoformat(),
                "exit_price": float(exit_price),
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
                "exit_time": None,
                "exit_price": None,
                "exit_reason": "POSITION STILL OPEN",
                "breakeven_time": breakeven_time,
            })
            break
    return markers, trades, stop_line


def _json_number(value):
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _time_label(value: pd.Timestamp) -> str:
    return value.tz_convert("Asia/Kolkata").strftime("%H:%M")


def _build_option_chart(
    option: pd.DataFrame,
    spot_context: pd.DataFrame,
    opposite: pd.DataFrame,
    side: str,
) -> dict:
    frame = _option_frame(option)
    context_columns = [
        "timestamp", "close", "ema5", "ema20", "rsi1m", "vwap", "bar_close_time",
        "nifty_close_5m", "nifty_ema5_5m", "nifty_ema20_5m", "rsi5m", "nifty_vwap_5m",
        "adx5m", "atr_expansion", "breakout_high", "breakout_low", "session_ok", "high", "low",
    ]
    context = spot_context[context_columns].copy().rename(columns={
        "close": "nifty_close_1m",
        "ema5": "nifty_ema5_1m",
        "ema20": "nifty_ema20_1m",
        "rsi1m": "nifty_rsi_1m",
        "vwap": "nifty_vwap_1m",
        "high": "nifty_high_1m",
        "low": "nifty_low_1m",
    })
    frame = pd.merge_asof(
        frame.sort_values("timestamp"),
        context.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta(seconds=60),
    )
    opposite_frame = _option_frame(opposite)[["timestamp", "rsi"]].rename(columns={"rsi": "opposite_rsi"})
    frame = pd.merge_asof(
        frame.sort_values("timestamp"),
        opposite_frame.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta(seconds=60),
    )
    bull1 = (frame["nifty_ema5_1m"] > frame["nifty_ema20_1m"]) & (
        frame["nifty_close_1m"] > frame["nifty_vwap_1m"]
    )
    bear1 = (frame["nifty_ema5_1m"] < frame["nifty_ema20_1m"]) & (
        frame["nifty_close_1m"] < frame["nifty_vwap_1m"]
    )
    bull5 = (frame["nifty_ema5_5m"] > frame["nifty_ema20_5m"]) & (
        frame["nifty_close_5m"] > frame["nifty_vwap_5m"]
    )
    bear5 = (frame["nifty_ema5_5m"] < frame["nifty_ema20_5m"]) & (
        frame["nifty_close_5m"] < frame["nifty_vwap_5m"]
    )
    bullish_trend, bearish_trend = bull1 & bull5, bear1 & bear5
    side_trend = bullish_trend if side == "CE" else bearish_trend
    ema_spread = (frame["nifty_ema5_1m"] - frame["nifty_ema20_1m"]).abs() / (
        frame["nifty_close_1m"].abs().clip(lower=1)
    ) * 100
    sideways = (frame["adx5m"] < DEFAULT_RULES["minimum_5m_adx"]) | (
        ema_spread < DEFAULT_RULES["minimum_ema_spread_pct"]
    )
    expanding = frame["atr_expansion"] >= DEFAULT_RULES["atr_expansion_ratio"]
    regime = np.select(
        [expanding, sideways, bullish_trend, bearish_trend],
        ["VOLATILITY EXPANSION", "SIDEWAYS", "BULLISH", "BEARISH"],
        default="TRANSITION",
    )
    prior_high = frame["breakout_high"]
    prior_low = frame["breakout_low"]
    breakout_ok = frame["nifty_close_1m"] > prior_high if side == "CE" else frame["nifty_close_1m"] < prior_low
    if side == "CE":
        spot_rsi_ok = (
            (frame["nifty_rsi_1m"] >= DEFAULT_RULES["ce_nifty_rsi_1m_min"])
            & (frame["rsi5m"] >= DEFAULT_RULES["ce_nifty_rsi_5m_min"])
        )
    else:
        spot_rsi_ok = (
            (frame["nifty_rsi_1m"] <= DEFAULT_RULES["pe_nifty_rsi_1m_max"])
            & (frame["rsi5m"] <= DEFAULT_RULES["pe_nifty_rsi_5m_max"])
        )
    rsi_cross = (frame["rsi"].shift(1) <= DEFAULT_RULES["option_rsi_entry_cross"]) & (
        frame["rsi"] > DEFAULT_RULES["option_rsi_entry_cross"]
    )
    option_ema_ok = frame["close"] > frame["ema9"]
    premium_ok = frame["close"] >= DEFAULT_RULES["minimum_option_premium"]
    relative_volume_ok = frame["relative_volume"] >= DEFAULT_RULES["minimum_relative_volume"]
    opposite_data_ok = frame["opposite_rsi"].notna()
    opposite_rsi_veto = frame["opposite_rsi"] >= DEFAULT_RULES["opposite_option_rsi_veto"]
    regime_ok = (~sideways) & (bullish_trend | bearish_trend | expanding) & side_trend
    frame["side_trend"] = side_trend.fillna(False)
    frame["sideways"] = sideways.fillna(True)
    frame["breakout_ok"] = breakout_ok.fillna(False)
    frame["spot_rsi_ok"] = spot_rsi_ok.fillna(False)
    frame["option_rsi_reclaim"] = rsi_cross.fillna(False)
    frame["option_ema_ok"] = option_ema_ok.fillna(False)
    frame["premium_ok"] = premium_ok.fillna(False)
    frame["relative_volume_ok"] = relative_volume_ok.fillna(False)
    frame["opposite_data_ok"] = opposite_data_ok.fillna(False)
    frame["opposite_rsi_veto"] = opposite_rsi_veto.fillna(False)
    frame["regime"] = regime
    frame["entry_signal"] = (
        frame["session_ok"].fillna(False)
        & regime_ok.fillna(False)
        & side_trend.fillna(False)
        & breakout_ok.fillna(False)
        & spot_rsi_ok.fillna(False)
        & rsi_cross.fillna(False)
        & option_ema_ok.fillna(False)
        & premium_ok.fillna(False)
        & relative_volume_ok.fillna(False)
        & opposite_data_ok.fillna(False)
        & (~opposite_rsi_veto).fillna(False)
    )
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
            "ema9": _json_number(row["ema9"]),
            "rsi": _json_number(row["rsi"]),
            "relative_volume": _json_number(row["relative_volume"]),
            "opposite_rsi": _json_number(row["opposite_rsi"]),
            "stop_price": _json_number(row["stop_price"]),
            "regime": str(row["regime"]),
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
        "latest_regime": str(latest["regime"]) if latest is not None else "NO DATA",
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

    spot_context, vwap_source = _spot_context(spot)
    ce_chart = _build_option_chart(ce, spot_context, pe, "CE")
    pe_chart = _build_option_chart(pe, spot_context, ce, "PE")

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
            "ema5": _json_number(row["ema5"]),
            "ema20": _json_number(row["ema20"]),
            "vwap": _json_number(row["vwap"]),
            "rsi": _json_number(row["rsi1m"]),
            "rsi5m": _json_number(row["rsi5m"]),
            "adx5m": _json_number(row["adx5m"]),
            "session_ok": bool(row["session_ok"]),
        })
    return {
        "trade_date": trade_date,
        "expiry": str(ce_contract["expiry"])[:10],
        "strike": float(ce_contract["strike"]),
        "ce_contract": ce_contract,
        "pe_contract": pe_contract,
        "vwap_source": vwap_source,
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
