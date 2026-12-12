from __future__ import annotations

import numpy as np
import pandas as pd


def _wilder_rma(values: pd.Series, period: int) -> pd.Series:
    """Wilder RMA seeded with the SMA of the first *period* non-null values."""
    if period < 1:
        raise ValueError("period must be at least 1")
    source = pd.to_numeric(values, errors="coerce").astype(float)
    array = source.to_numpy(dtype=float)
    result = np.full(len(array), np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(array))
    if len(valid) < period:
        return pd.Series(result, index=source.index, dtype=float)

    seed_index = int(valid[period - 1])
    average = float(np.mean(array[valid[:period]]))
    result[seed_index] = average
    for index in range(seed_index + 1, len(array)):
        value = array[index]
        if not np.isfinite(value):
            continue
        average = ((average * (period - 1)) + value) / period
        result[index] = average
    return pd.Series(result, index=source.index, dtype=float)


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """TradingView-compatible RSI using Wilder RMA and SMA initialization."""
    close = pd.to_numeric(series, errors="coerce").astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    average_gain = _wilder_rma(gain, period)
    average_loss = _wilder_rma(loss, period)
    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + relative_strength))
    result = result.mask((average_loss == 0.0) & (average_gain > 0.0), 100.0)
    result = result.mask((average_gain == 0.0) & (average_loss > 0.0), 0.0)
    result = result.mask((average_gain == 0.0) & (average_loss == 0.0), 50.0)
    return result.astype(float)


def add_spot_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Add only RSI to NIFTY spot candles; no EMA, VWAP, ADX or volatility filters."""
    out = frame.copy().sort_values("timestamp").reset_index(drop=True)
    for name in ("open", "high", "low", "close", "volume"):
        if name not in out:
            out[name] = np.nan
        out[name] = pd.to_numeric(out[name], errors="coerce")
    out["rsi_1m"] = rsi(out["close"], 14)
    return out


def add_option_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Add only RSI to an option contract's candles."""
    out = frame.copy().sort_values("timestamp").reset_index(drop=True)
    for name in ("open", "high", "low", "close", "volume", "oi"):
        if name not in out:
            out[name] = np.nan
        out[name] = pd.to_numeric(out[name], errors="coerce")
    out["rsi_option"] = rsi(out["close"], 14)
    return out


def resample_spot_5m(frame: pd.DataFrame) -> pd.DataFrame:
    """Create session-aligned five-minute NIFTY candles and calculate RSI from 5m closes."""
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata")
    data = data.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    out = data.resample(
        "5min", origin="start_day", offset="15min", label="left", closed="left"
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        oi=("oi", "last") if "oi" in data.columns else ("close", "last"),
    ).dropna(subset=["close"]).reset_index()
    # A full five-minute bar requires all five one-minute candles.
    counts = data["close"].resample(
        "5min", origin="start_day", offset="15min", label="left", closed="left"
    ).count().reindex(out["timestamp"]).fillna(0).astype(int)
    out["is_complete"] = counts.eq(5).to_numpy()
    out["rsi_5m"] = rsi(out["close"], 14)
    return out
