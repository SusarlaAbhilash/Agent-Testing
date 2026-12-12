from __future__ import annotations
import numpy as np
import pandas as pd

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.astype(float).ewm(span=period, adjust=False, min_periods=period).mean()

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """TradingView-style RSI: Wilder RMA seeded by the first period SMA.

    The caller must supply continuous instrument history. Do not reset this
    state at session/date boundaries.
    """
    values = pd.to_numeric(series, errors="coerce").astype(float)
    delta = values.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)

    def wilder_rma(changes: pd.Series) -> pd.Series:
        raw = changes.to_numpy(dtype=float)
        out = np.full(len(raw), np.nan, dtype=float)
        valid_positions = np.flatnonzero(np.isfinite(raw))
        if len(valid_positions) < period:
            return pd.Series(out, index=changes.index)
        seed_positions = valid_positions[:period]
        last = int(seed_positions[-1])
        previous = float(np.mean(raw[seed_positions]))
        out[last] = previous
        valid_set = set(int(x) for x in valid_positions[period:])
        for index in range(last + 1, len(raw)):
            if index not in valid_set:
                out[index] = previous
                continue
            previous = ((previous * (period - 1)) + raw[index]) / period
            out[index] = previous
        return pd.Series(out, index=changes.index)

    avg_gain = wilder_rma(gains)
    avg_loss = wilder_rma(losses)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    result = result.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    return result.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


def session_vwap(frame: pd.DataFrame) -> pd.Series:
    typical = (frame["high"].astype(float) + frame["low"].astype(float) + frame["close"].astype(float)) / 3
    volume = frame["volume"].fillna(0).astype(float)
    cumulative = volume.cumsum()
    return (typical * volume).cumsum() / cumulative.replace(0, np.nan)

def average_true_range(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous = frame["close"].shift(1)
    tr = pd.concat([frame["high"] - frame["low"], (frame["high"] - previous).abs(),
                    (frame["low"] - previous).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

def adx(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low = frame["high"].astype(float), frame["low"].astype(float)
    up, down = high.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    atr = average_true_range(frame, period).replace(0, np.nan)
    plus_di = 100 * plus.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    minus_di = 100 * minus.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

def add_spot_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy().sort_values("timestamp").reset_index(drop=True)
    for name in ("open", "high", "low", "close", "volume"):
        out[name] = pd.to_numeric(out[name], errors="coerce")
    out["ema_5"], out["ema_20"] = ema(out["close"], 5), ema(out["close"], 20)
    out["rsi_1m"] = rsi(out["close"], 14)
    if "vwap_proxy" in out and pd.to_numeric(out["vwap_proxy"], errors="coerce").notna().any():
        out["vwap"] = pd.to_numeric(out["vwap_proxy"], errors="coerce")
    else:
        out["vwap"] = session_vwap(out)
    out["adx_1m"], out["atr_1m"] = adx(out, 14), average_true_range(out, 14)
    return out

def add_option_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy().sort_values("timestamp").reset_index(drop=True)
    for name in ("open", "high", "low", "close", "volume", "oi"):
        if name not in out:
            out[name] = np.nan
        out[name] = pd.to_numeric(out[name], errors="coerce")
    out["ema_9"] = ema(out["close"], 9)
    out["rsi_option"] = rsi(out["close"], 14)
    out["volume_sma_20"] = out["volume"].rolling(20, min_periods=10).mean()
    out["relative_volume"] = out["volume"] / out["volume_sma_20"].replace(0, np.nan)
    out["oi_change"] = out["oi"].diff()
    out["premium_change"] = out["close"].diff()
    return out

def resample_spot_5m(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    data = data.set_index("timestamp")
    specs = {"open": ("open", "first"), "high": ("high", "max"), "low": ("low", "min"),
             "close": ("close", "last"), "volume": ("volume", "sum")}
    if "vwap_proxy" in data.columns:
        specs["vwap_proxy"] = ("vwap_proxy", "last")
    out = data.resample("5min", origin="start_day", offset="15min", label="left", closed="left").agg(**specs).dropna(subset=["close"]).reset_index()
    out["ema_5"], out["ema_20"] = ema(out["close"], 5), ema(out["close"], 20)
    out["rsi_5m"] = rsi(out["close"], 14)
    if "vwap_proxy" in out and pd.to_numeric(out["vwap_proxy"], errors="coerce").notna().any():
        out["vwap"] = pd.to_numeric(out["vwap_proxy"], errors="coerce")
    else:
        out["vwap"] = session_vwap(out)
    out["adx_5m"] = adx(out, 14)
    return out
