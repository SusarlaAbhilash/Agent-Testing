from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .indicators import add_option_indicators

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
    previous_option_rsi: float | None = None
    green_candle: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _finite(value) -> bool:
    return value is not None and not pd.isna(value) and np.isfinite(float(value))


def analyze_latest(
    spot: pd.DataFrame,
    option: pd.DataFrame,
    side: OptionSide,
    opposite_option: pd.DataFrame | None = None,
    opposite_rsi_block: float = 60.0,
) -> Signal:
    """Evaluate only the exact option-RSI entry rules; spot is display/time context only."""
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    if opposite_rsi_block <= 0:
        raise ValueError("opposite_rsi_block must be positive")
    if option.empty or len(option) < 15:
        return Signal(
            "NO_TRADE", side, "INSUFFICIENT_DATA", 0, None, None, None,
            ("At least 15 option candles are required to initialize RSI(14).",), (),
        )

    selected = add_option_indicators(option)
    selected["timestamp"] = pd.to_datetime(selected["timestamp"], utc=True, errors="coerce")
    selected = selected.dropna(subset=["timestamp"]).sort_values("timestamp")
    if len(selected) < 2:
        return Signal("NO_TRADE", side, "INSUFFICIENT_DATA", 0, None, None, None,
                      ("Two valid option RSI values are required.",), ())

    latest = selected.iloc[-1]
    previous = selected.iloc[-2]
    timestamp = latest["timestamp"]
    timestamp_text = timestamp.isoformat()
    spot_price = None
    if not spot.empty and "close" in spot:
        spot_price = float(pd.to_numeric(spot["close"], errors="coerce").iloc[-1])

    # A selected contract must be aligned with the latest available NIFTY context.
    # NIFTY price/direction/RSI is not an entry filter.
    if not spot.empty and "timestamp" in spot:
        spot_time = pd.to_datetime(spot["timestamp"].iloc[-1], utc=True, errors="coerce")
        age = (spot_time - timestamp).total_seconds() if pd.notna(spot_time) else np.inf
        if age < 0 or age > 60:
            return Signal(
                "NO_TRADE", side, "STALE_OPTION_DATA", 0, timestamp_text,
                spot_price, float(latest["close"]),
                (f"Selected option candle is {age:.0f} seconds away from NIFTY data; max allowed age is 60 seconds.",),
                ("No entry is evaluated from mismatched candle timestamps.",),
            )

    opposite_rsi = np.nan
    opposite_age = None
    if opposite_option is not None and not opposite_option.empty:
        opposite = add_option_indicators(opposite_option)
        opposite["timestamp"] = pd.to_datetime(opposite["timestamp"], utc=True, errors="coerce")
        opposite = opposite.dropna(subset=["timestamp"]).sort_values("timestamp")
        available = opposite[opposite["timestamp"] <= timestamp]
        if not available.empty:
            other = available.iloc[-1]
            opposite_age = (timestamp - other["timestamp"]).total_seconds()
            if 0 <= opposite_age <= 60 and _finite(other["rsi_option"]):
                opposite_rsi = float(other["rsi_option"])

    previous_rsi = float(previous["rsi_option"]) if _finite(previous["rsi_option"]) else np.nan
    current_rsi = float(latest["rsi_option"]) if _finite(latest["rsi_option"]) else np.nan
    green = _finite(latest["open"]) and _finite(latest["close"]) and float(latest["close"]) > float(latest["open"])
    rsi_reclaim = _finite(previous_rsi) and _finite(current_rsi) and previous_rsi <= 30.0 and current_rsi > 30.0
    opposite_available = _finite(opposite_rsi)
    opposite_veto = opposite_available and opposite_rsi > opposite_rsi_block
    passed = rsi_reclaim and green and opposite_available and not opposite_veto

    reasons: list[str] = []
    if not _finite(previous_rsi) or not _finite(current_rsi):
        reasons.append("RSI(14) is still warming up.")
    elif not rsi_reclaim:
        reasons.append("Selected option RSI has not crossed from <=30 to >30 on the confirmed candle.")
    if rsi_reclaim and not green:
        reasons.append("RSI reclaimed 30, but the selected option candle is not green (close must be greater than open).")
    if not opposite_available:
        reasons.append("Same-strike, same-expiry opposite CE/PE RSI is missing or stale; entry blocked.")
    elif opposite_veto:
        reasons.append(f"Opposite option RSI {opposite_rsi:.2f} is greater than {opposite_rsi_block:.2f}; entry blocked.")
    elif opposite_rsi == opposite_rsi_block:
        # Exact 60 is intentionally allowed by the user's rules.
        pass

    if passed:
        reasons = [
            f"{side} RSI crossed from <=30 to >30 on a green confirmed candle.",
            f"Opposite option RSI is {opposite_rsi:.2f}, which is not greater than {opposite_rsi_block:.2f}.",
        ]
    return Signal(
        action=f"BUY_{side}" if passed else "NO_TRADE",
        side=side,
        regime="RSI_ONLY",
        confidence=100 if passed else 0,
        timestamp=timestamp_text,
        spot_price=spot_price,
        option_price=float(latest["close"]) if _finite(latest["close"]) else None,
        reasons=tuple(reasons),
        warnings=("Only option RSI(14), candle colour and paired opposite-option RSI are used for the built-in signal.",),
        rsi_1m=current_rsi if _finite(current_rsi) else None,
        option_rsi=current_rsi if _finite(current_rsi) else None,
        opposite_option_rsi=opposite_rsi if _finite(opposite_rsi) else None,
        option_rsi_30_reclaim=bool(rsi_reclaim),
        option_rsi_30_touch=bool(_finite(current_rsi) and current_rsi <= 30.0),
        opposite_rsi_veto=bool(opposite_veto),
        opposite_rsi_available=bool(opposite_available),
        previous_option_rsi=previous_rsi if _finite(previous_rsi) else None,
        green_candle=bool(green),
    )
