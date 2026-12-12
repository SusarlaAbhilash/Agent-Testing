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
    def to_dict(self) -> dict:
        return asdict(self)

def _finite(value) -> bool:
    return value is not None and not pd.isna(value) and np.isfinite(float(value))

def analyze_latest(spot: pd.DataFrame, option: pd.DataFrame, side: OptionSide) -> Signal:
    """Conservative NIFTY directional filter. It never routes orders."""
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    if len(spot) < 60 or len(option) < 25:
        return Signal("NO_TRADE", side, "INSUFFICIENT_DATA", 0, None, None, None,
                      ("At least 60 spot and 25 option candles are required.",), ())
    s, o = add_spot_indicators(spot), add_option_indicators(option)
    s5 = resample_spot_5m(spot)
    last_s, last_o = s.iloc[-1], o.iloc[-1]
    ts = pd.Timestamp(last_s["timestamp"]).isoformat()
    timestamp = pd.to_datetime(last_s["timestamp"], utc=True)
    completed = s5[pd.to_datetime(s5["timestamp"], utc=True) + pd.Timedelta(minutes=5)
                   <= timestamp + pd.Timedelta(minutes=1)]
    last_5 = completed.iloc[-1] if not completed.empty else None
    needed = ("ema_5", "ema_20", "rsi_1m", "vwap", "adx_1m")
    ready = all(_finite(last_s.get(k)) for k in needed) and last_5 is not None and _finite(last_5.get("rsi_5m"))
    if not ready:
        return Signal("NO_TRADE", side, "WARMING_UP", 0, ts, float(last_s.close), float(last_o.close),
                      ("Indicator warm-up or VWAP reference is incomplete; entry is blocked.",), ())
    adx_value = float(last_5.get("adx_5m", np.nan))
    if not np.isfinite(adx_value):
        adx_value = float(last_s.adx_1m)
    spread = abs(float(last_s.ema_5) - float(last_s.ema_20)) / max(float(last_s.close), 1.0) * 100
    regime = "SIDEWAYS" if adx_value < 18 or spread < 0.025 else "TRENDING"
    bullish = float(last_s.ema_5) > float(last_s.ema_20) and float(last_s.close) > float(last_s.vwap)
    bearish = float(last_s.ema_5) < float(last_s.ema_20) and float(last_s.close) < float(last_s.vwap)
    trend_ok = bullish if side == "CE" else bearish
    opposite = bearish if side == "CE" else bullish
    prior_high = float(s["high"].iloc[-21:-1].max())
    prior_low = float(s["low"].iloc[-21:-1].min())
    breakout = float(last_s.close) > prior_high if side == "CE" else float(last_s.close) < prior_low
    rsi1, rsi5 = float(last_s.rsi_1m), float(last_5.rsi_5m)
    rsi_ok = rsi1 >= 55 and rsi5 >= 52 if side == "CE" else rsi1 <= 45 and rsi5 <= 48
    option_rsi = float(last_o.rsi_option) if _finite(last_o.rsi_option) else np.nan
    relvol = float(last_o.relative_volume) if _finite(last_o.relative_volume) else np.nan
    oi_change = float(last_o.oi_change) if _finite(last_o.oi_change) else np.nan
    option_momentum = _finite(last_o.ema_9) and float(last_o.close) > float(last_o.ema_9)
    option_rsi_ok = _finite(option_rsi) and option_rsi >= 50
    volume_ok = _finite(relvol) and relvol >= 1.10
    oi_ok = _finite(oi_change) and _finite(last_o.oi) and float(last_o.oi) > 0 and oi_change > 0
    warnings = []
    if not _finite(relvol):
        warnings.append("Option relative volume is unavailable for the latest candle.")
    if not oi_ok:
        warnings.append("Option OI increase is unavailable; OI confirmation is not assumed.")
    warnings.append("Historical bid/ask, IV and Greeks are absent from the supplied candle files; they are not fabricated.")
    reasons = []
    if regime == "SIDEWAYS": reasons.append("Sideways regime filter blocked a directional option-buy entry.")
    if not trend_ok: reasons.append("NIFTY EMA/VWAP trend does not confirm the selected option direction.")
    if not breakout: reasons.append("NIFTY has not closed beyond the previous 20-candle range in the selected direction.")
    if not rsi_ok: reasons.append("1-minute and completed 5-minute RSI confirmation is missing.")
    if not option_momentum: reasons.append("Selected option is not above its 9-period EMA.")
    if not option_rsi_ok: reasons.append("Selected option RSI does not confirm option-price momentum.")
    if not volume_ok: reasons.append("Option relative-volume confirmation (1.10x) is missing.")
    if not oi_ok: reasons.append("Positive option OI change confirmation is missing.")
    passed = regime == "TRENDING" and trend_ok and breakout and rsi_ok and option_momentum and option_rsi_ok and volume_ok and oi_ok
    if passed:
        score = sum((trend_ok, breakout, rsi_ok, option_momentum, option_rsi_ok, volume_ok, oi_ok))
        return Signal("BUY_" + side, side, regime, int(score / 7 * 100), ts, float(last_s.close),
                      float(last_o.close), ("All configured trend, breakout, dual-timeframe RSI, option momentum, relative-volume and OI filters passed.",), tuple(warnings))
    if opposite:
        reasons.append("Broader NIFTY context currently supports the opposite direction; no reversal is assumed.")
    return Signal("NO_TRADE", side, regime, 0, ts, float(last_s.close), float(last_o.close), tuple(reasons), tuple(warnings))
