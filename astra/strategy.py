from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .indicators import rsi

OptionSide = Literal["CE", "PE"]


@dataclass(frozen=True)
class Signal:
    action: str
    side: str
    regime: str
    confidence: int
    timestamp: str | None
    spot_price: float | None
    option_price: float | None
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    rsi_1m: float | None = None
    rsi_5m: float | None = None
    adx_5m: float | None = None
    ema_spread_pct: float | None = None
    atr_expansion_ratio: float | None = None
    breakout_level: float | None = None
    option_rsi: float | None = None
    relative_volume: float | None = None
    oi_change: float | None = None
    premium_change: float | None = None
    opposite_option_rsi: float | None = None
    option_rsi_30_reclaim: bool = False
    option_rsi_30_touch: bool = False
    opposite_rsi_veto: bool = False
    opposite_rsi_available: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _latest_rsi(frame: pd.DataFrame) -> tuple[pd.Timestamp | None, float | None, float | None]:
    if frame is None or frame.empty or "timestamp" not in frame or "close" not in frame:
        return None, None, None
    data = frame.copy().sort_values("timestamp").reset_index(drop=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["timestamp", "close"]).reset_index(drop=True)
    if len(data) < 2:
        return (data["timestamp"].iloc[-1] if len(data) else None), None, None
    rsi_column = next((name for name in ("option_rsi", "rsi_option", "rsi") if name in data), None)
    values = pd.to_numeric(data[rsi_column], errors="coerce") if rsi_column else rsi(data["close"], 14)
    current = float(values.iloc[-1]) if pd.notna(values.iloc[-1]) else None
    previous = float(values.iloc[-2]) if pd.notna(values.iloc[-2]) else None
    return data["timestamp"].iloc[-1], previous, current


def analyze_latest(
    spot: pd.DataFrame,
    option: pd.DataFrame,
    side: OptionSide,
    opposite_option: pd.DataFrame | None = None,
    opposite_rsi_block: float = 60.0,
) -> Signal:
    """RSI-only NIFTY option buying decision. NIFTY spot is visual context, never an entry filter."""
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    if opposite_rsi_block < 0:
        raise ValueError("opposite_rsi_block cannot be negative")
    if option is None or option.empty:
        return Signal("NO_TRADE", side, "INSUFFICIENT_DATA", 0, None, None, None,
                      ("Selected option candle data is unavailable.",), ())
    if option["timestamp"].duplicated().any():
        raise ValueError("Duplicate selected-option timestamps found.")

    option_data = option.copy().sort_values("timestamp").reset_index(drop=True)
    option_data["timestamp"] = pd.to_datetime(option_data["timestamp"], utc=True, errors="coerce")
    option_data["open"] = pd.to_numeric(option_data["open"], errors="coerce")
    option_data["close"] = pd.to_numeric(option_data["close"], errors="coerce")
    option_data = option_data.dropna(subset=["timestamp", "open", "close"]).reset_index(drop=True)
    if len(option_data) < 16:
        return Signal("NO_TRADE", side, "RSI_WARMUP", 0, None, None, None,
                      ("At least 15 close-to-close changes are needed to warm up RSI(14).",), ())

    selected_rsi_column = next((name for name in ("option_rsi", "rsi_option", "rsi") if name in option_data), None)
    selected_rsi = (pd.to_numeric(option_data[selected_rsi_column], errors="coerce")
                    if selected_rsi_column else rsi(option_data["close"], 14))
    previous_rsi = selected_rsi.iloc[-2]
    current_rsi = selected_rsi.iloc[-1]
    latest_time = option_data.iloc[-1]["timestamp"]
    selected_close = float(option_data.iloc[-1]["close"])
    selected_open = float(option_data.iloc[-1]["open"])
    green_candle = selected_close > selected_open

    opposite_value = None
    opposite_age = None
    if opposite_option is not None and not opposite_option.empty:
        if opposite_option["timestamp"].duplicated().any():
            raise ValueError("Duplicate opposite-option timestamps found.")
        opposite = opposite_option.copy().sort_values("timestamp").reset_index(drop=True)
        opposite["timestamp"] = pd.to_datetime(opposite["timestamp"], utc=True, errors="coerce")
        opposite["close"] = pd.to_numeric(opposite["close"], errors="coerce")
        opposite = opposite.dropna(subset=["timestamp", "close"]).copy()
        opposite_rsi_column = next((name for name in ("option_rsi", "rsi_option", "rsi") if name in opposite), None)
        opposite_values = (pd.to_numeric(opposite[opposite_rsi_column], errors="coerce")
                           if opposite_rsi_column else rsi(opposite["close"], 14))
        opposite["computed_rsi"] = opposite_values
        aligned = opposite[opposite["timestamp"] <= latest_time]
        if not aligned.empty:
            last_opposite = aligned.iloc[-1]
            opposite_age = (latest_time - last_opposite["timestamp"]).total_seconds()
            if 0 <= opposite_age <= 60 and pd.notna(last_opposite["computed_rsi"]):
                opposite_value = float(last_opposite["computed_rsi"])

    reclaim = pd.notna(previous_rsi) and pd.notna(current_rsi) and float(previous_rsi) <= 30.0 < float(current_rsi)
    opposite_available = opposite_value is not None
    opposite_veto = opposite_available and opposite_value > opposite_rsi_block
    reasons: list[str] = []
    if not pd.notna(previous_rsi) or not pd.notna(current_rsi):
        reasons.append("RSI(14) is not warmed up for the current and previous candles.")
    elif not reclaim:
        reasons.append("Selected option RSI did not cross upward from <=30 to >30.")
    if reclaim and not green_candle:
        reasons.append("RSI-30 reclaim candle is not green (close must be greater than open).")
    if not opposite_available:
        reasons.append("Same-strike, same-expiry opposite CE/PE RSI is missing or stale; entry is blocked.")
    elif opposite_veto:
        reasons.append(f"Opposite-side RSI is above {opposite_rsi_block}; entry is blocked.")
    action = f"BUY_{side}" if reclaim and green_candle and opposite_available and not opposite_veto else "NO_TRADE"
    if action != "NO_TRADE":
        reasons = ["RSI-30 upward cross, green signal candle and paired opposite-side RSI <=60 confirmed."]
    spot_price = None
    if spot is not None and not spot.empty:
        spot_close = pd.to_numeric(spot["close"], errors="coerce").dropna()
        if not spot_close.empty:
            spot_price = float(spot_close.iloc[-1])
    return Signal(
        action=action,
        side=side,
        regime="RSI_ONLY",
        confidence=100 if action != "NO_TRADE" else 0,
        timestamp=latest_time.isoformat(),
        spot_price=spot_price,
        option_price=selected_close,
        reasons=tuple(reasons),
        warnings=("EMA, VWAP, NIFTY trend, breakout, ADX, volume and OI are not used as entry conditions.",),
        option_rsi=float(current_rsi) if pd.notna(current_rsi) else None,
        opposite_option_rsi=opposite_value,
        option_rsi_30_reclaim=bool(reclaim),
        option_rsi_30_touch=bool(pd.notna(current_rsi) and float(current_rsi) <= 30.0),
        opposite_rsi_veto=bool(opposite_veto),
        opposite_rsi_available=bool(opposite_available),
    )
