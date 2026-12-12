from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """TradingView-style RSI(14): Wilder RMA initialized by the first period SMA.

    The supplied series should be continuous per instrument and timeframe. Calculate
    over full available history before selecting an individual trading session.
    """
    if period < 1:
        raise ValueError("RSI period must be positive")
    values = pd.to_numeric(series, errors="coerce").astype(float)
    delta = values.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)

    def wilder_rma(changes: pd.Series) -> pd.Series:
        raw = changes.to_numpy(dtype=float)
        result = np.full(len(raw), np.nan, dtype=float)
        valid_positions = np.flatnonzero(np.isfinite(raw))
        if len(valid_positions) < period:
            return pd.Series(result, index=changes.index)
        seed_positions = valid_positions[:period]
        last_position = int(seed_positions[-1])
        previous = float(np.mean(raw[seed_positions]))
        result[last_position] = previous
        for index in range(last_position + 1, len(raw)):
            current = raw[index]
            if not np.isfinite(current):
                continue
            previous = ((previous * (period - 1)) + current) / period
            result[index] = previous
        return pd.Series(result, index=changes.index)

    average_gain = wilder_rma(gains)
    average_loss = wilder_rma(losses)
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    result = 100.0 - (100.0 / (1.0 + relative_strength))
    result = result.mask((average_loss == 0) & (average_gain > 0), 100.0)
    result = result.mask((average_gain == 0) & (average_loss > 0), 0.0)
    return result.mask((average_gain == 0) & (average_loss == 0), 50.0)
