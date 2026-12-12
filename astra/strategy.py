from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .indicators import add_option_indicators, add_spot_indicators, resample_spot_5m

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


def _finite(value) -> bool:
    return value is not None and not pd.isna(value) and np.isfinite(float(value))


def analyze_latest(
    spot: pd.DataFrame,
    option: pd.DataFrame,
    side: OptionSide,
    opposite_option: pd.DataFrame | None = None,
    opposite_rsi_block: float = 60.0,
) -> Signal:
    """Conservative NIFTY option-buy filter; research only, never routes orders."""
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    if len(spot) < 60 or len(option) < 25:
        return Signal("NO_TRADE", side, "INSUFFICIENT_DATA", 0, None, None, None,
                      ("At least 60 spot and 25 option candles are required.",), ())

    # Never combine a current spot signal with a stale or future-dated option premium.
    spot_last_time = pd.to_datetime(spot["timestamp"].iloc[-1], utc=True, errors="coerce")
    option_last_time = pd.to_datetime(option["timestamp"].iloc[-1], utc=True, errors="coerce")
    if pd.isna(spot_last_time) or pd.isna(option_last_time):
        return Signal("NO_TRADE", side, "INVALID_TIMESTAMPS", 0, None, None, None,
                      ("Spot or option timestamp is invalid; signal generation is blocked.",), ())
    option_age_seconds = (spot_last_time - option_last_time).total_seconds()
    if option_age_seconds < 0 or option_age_seconds > 60:
        return Signal("NO_TRADE", side, "STALE_OPTION_DATA", 0, spot_last_time.isoformat(),
                      float(pd.to_numeric(spot["close"], errors="coerce").iloc[-1]),
                      float(pd.to_numeric(option["close"], errors="coerce").iloc[-1]),
                      (f"Latest option candle is {option_age_seconds:.0f} seconds away from the latest NIFTY candle; max allowed age is 60 seconds.",),
                      ("No CE/PE decision is made from stale or future-dated option data.",))

    if opposite_rsi_block <= 0:
        raise ValueError("opposite_rsi_block must be positive")
    s = add_spot_indicators(spot)
    o = add_option_indicators(option)
    opposite_option_rsi = np.nan
    if opposite_option is not None and not opposite_option.empty:
        opposite = add_option_indicators(opposite_option)
        opposite["timestamp"] = pd.to_datetime(opposite["timestamp"], utc=True, errors="coerce")
        opposite = opposite.dropna(subset=["timestamp"]).sort_values("timestamp")
        aligned_opposite = opposite[opposite["timestamp"] <= spot_last_time]
        if not aligned_opposite.empty:
            opposite_timestamp = aligned_opposite.iloc[-1]["timestamp"]
            age_seconds = (spot_last_time - opposite_timestamp).total_seconds()
            if 0 <= age_seconds <= 60 and _finite(aligned_opposite.iloc[-1]["rsi_option"]):
                opposite_option_rsi = float(aligned_opposite.iloc[-1]["rsi_option"])
    s5 = resample_spot_5m(spot)
    last_s, last_o = s.iloc[-1], o.iloc[-1]
    timestamp = pd.to_datetime(last_s["timestamp"], utc=True)
    ts = timestamp.isoformat()
    completed = s5[
        pd.to_datetime(s5["timestamp"], utc=True) + pd.Timedelta(minutes=5)
        <= timestamp + pd.Timedelta(minutes=1)
    ]
    last_5 = completed.iloc[-1] if not completed.empty else None
    ready = (
        all(_finite(last_s.get(k)) for k in ("ema_5", "ema_20", "rsi_1m", "vwap", "atr_1m"))
        and last_5 is not None
        and all(_finite(last_5.get(k)) for k in ("rsi_5m", "ema_5", "ema_20", "vwap"))
    )
    if not ready:
        return Signal("NO_TRADE", side, "WARMING_UP", 0, ts, float(last_s.close), float(last_o.close),
                      ("Indicator warm-up or VWAP reference is incomplete; entry is blocked.",), ())

    adx5 = float(last_5.get("adx_5m", np.nan))
    if not np.isfinite(adx5):
        adx5 = float(last_s.adx_1m) if _finite(last_s.get("adx_1m")) else 0.0
    ema_spread = abs(float(last_s.ema_5) - float(last_s.ema_20)) / max(float(last_s.close), 1.0) * 100
    atr_reference = pd.to_numeric(s["atr_1m"].iloc[-31:-1], errors="coerce").median()
    atr_ratio = float(last_s.atr_1m) / float(atr_reference) if _finite(atr_reference) and float(atr_reference) > 0 else np.nan

    bullish_1m = float(last_s.ema_5) > float(last_s.ema_20) and float(last_s.close) > float(last_s.vwap)
    bearish_1m = float(last_s.ema_5) < float(last_s.ema_20) and float(last_s.close) < float(last_s.vwap)
    bullish_5m = float(last_5.ema_5) > float(last_5.ema_20) and float(last_5.close) > float(last_5.vwap)
    bearish_5m = float(last_5.ema_5) < float(last_5.ema_20) and float(last_5.close) < float(last_5.vwap)
    bullish = bullish_1m and bullish_5m
    bearish = bearish_1m and bearish_5m
    volatility_expansion = _finite(atr_ratio) and atr_ratio >= 1.50

    if volatility_expansion:
        regime = "VOLATILITY_EXPANSION"
    elif adx5 < 18 or ema_spread < 0.025:
        regime = "SIDEWAYS"
    elif bullish:
        regime = "BULLISH"
    elif bearish:
        regime = "BEARISH"
    else:
        regime = "TRANSITION"

    rsi1, rsi5 = float(last_s.rsi_1m), float(last_5.rsi_5m)
    option_rsi = float(last_o.rsi_option) if _finite(last_o.rsi_option) else np.nan
    relvol = float(last_o.relative_volume) if _finite(last_o.relative_volume) else np.nan
    oi_change = float(last_o.oi_change) if _finite(last_o.oi_change) else np.nan
    premium_change = float(last_o.premium_change) if _finite(last_o.premium_change) else np.nan
    option_momentum = _finite(last_o.ema_9) and float(last_o.close) > float(last_o.ema_9)
    # Buying either CE or PE requires the selected option premium itself to show strength.
    previous_option_rsi = float(o["rsi_option"].iloc[-2]) if len(o) >= 2 and _finite(o["rsi_option"].iloc[-2]) else np.nan
    option_rsi_30_reclaim = _finite(previous_option_rsi) and _finite(option_rsi) and previous_option_rsi < 30 <= option_rsi
    option_rsi_30_touch = _finite(option_rsi) and option_rsi <= 30
    option_rsi_ok = option_rsi_30_reclaim
    opposite_rsi_available = _finite(opposite_option_rsi)
    opposite_rsi_veto = opposite_rsi_available and opposite_option_rsi >= opposite_rsi_block
    volume_ok = _finite(relvol) and relvol >= 1.10
    # Treat rising OI as long buildup only when the selected option premium rises too.
    oi_ok = (_finite(oi_change) and _finite(premium_change) and _finite(last_o.oi)
             and float(last_o.oi) > 0 and oi_change > 0 and premium_change > 0)
    side_trend = bullish if side == "CE" else bearish
    opposite_trend = bearish if side == "CE" else bullish

    prior_high = float(s["high"].iloc[-21:-1].max())
    prior_low = float(s["low"].iloc[-21:-1].min())
    breakout_level = prior_high if side == "CE" else prior_low
    breakout_ok = float(last_s.close) > prior_high if side == "CE" else float(last_s.close) < prior_low
    rsi_ok = rsi1 >= 55 and rsi5 >= 52 if side == "CE" else rsi1 <= 45 and rsi5 <= 48

    warnings: list[str] = []
    if not _finite(relvol):
        warnings.append("Option relative volume is unavailable for the latest candle.")
    if not oi_ok:
        warnings.append("A positive OI change with a rising option premium is required to count as long buildup.")
    warnings.append("Historical bid/ask, IV and Greeks are absent from the supplied candle files; they are not fabricated.")

    reasons: list[str] = []
    if regime == "SIDEWAYS":
        reasons.append("Sideways regime: range-middle option buying is blocked.")
    elif regime == "TRANSITION":
        reasons.append("Timeframes or directional context disagree; transition regime blocks entries.")
    if regime == "VOLATILITY_EXPANSION" and not side_trend:
        reasons.append("Volatility is expanding, but the selected CE/PE direction is not confirmed across timeframes.")
    if not side_trend:
        reasons.append("NIFTY EMA/VWAP trend does not confirm the selected option direction on both timeframes.")
    if not breakout_ok:
        reasons.append("NIFTY has not closed beyond the previous 20-candle range in the selected direction.")
    if not rsi_ok:
        reasons.append("1-minute and completed 5-minute RSI confirmation is missing.")
    if not option_momentum:
        reasons.append("Selected option premium is not above its 9-period EMA.")
    if not option_rsi_ok:
        reasons.append("Selected option RSI has not crossed upward through 30 after being below 30.")
    if not opposite_rsi_available:
        reasons.append("Trade rejected: same-strike, same-expiry opposite CE/PE RSI data is unavailable.")
    if opposite_rsi_veto:
        reasons.append(f"Trade rejected: opposite-side option RSI is at/above {opposite_rsi_block}.")
    if not volume_ok:
        reasons.append("Option relative-volume confirmation (1.10x) is missing.")
    if not oi_ok:
        reasons.append("Selected option does not show simultaneous premium increase and positive OI change (long-buildup filter).")

    regime_permits_entry = regime in ("BULLISH", "BEARISH", "VOLATILITY_EXPANSION")
    passed = regime_permits_entry and side_trend and breakout_ok and rsi_ok and option_momentum and option_rsi_ok and volume_ok and oi_ok and opposite_rsi_available and not opposite_rsi_veto
    diagnostics = {
        "rsi_1m": rsi1,
        "rsi_5m": rsi5,
        "adx_5m": adx5,
        "ema_spread_pct": ema_spread,
        "atr_expansion_ratio": atr_ratio if _finite(atr_ratio) else None,
        "breakout_level": breakout_level,
        "option_rsi": option_rsi if _finite(option_rsi) else None,
        "relative_volume": relvol if _finite(relvol) else None,
        "oi_change": oi_change if _finite(oi_change) else None,
        "premium_change": premium_change if _finite(premium_change) else None,
        "opposite_option_rsi": opposite_option_rsi if _finite(opposite_option_rsi) else None,
        "option_rsi_30_reclaim": bool(option_rsi_30_reclaim),
        "option_rsi_30_touch": bool(option_rsi_30_touch),
        "opposite_rsi_veto": bool(opposite_rsi_veto),
        "opposite_rsi_available": bool(opposite_rsi_available),
    }
    if passed:
        return Signal(f"BUY_{side}", side, regime, 100, ts, float(last_s.close), float(last_o.close),
                      ("All configured trend, breakout, dual-timeframe RSI, option momentum, relative-volume and OI filters passed.",),
                      tuple(warnings), **diagnostics)
    if opposite_trend:
        reasons.append("Broader NIFTY context currently supports the opposite direction; no reversal trade is assumed.")
    return Signal("NO_TRADE", side, regime, 0, ts, float(last_s.close), float(last_o.close),
                  tuple(reasons), tuple(warnings), **diagnostics)
