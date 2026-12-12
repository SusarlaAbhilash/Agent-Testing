import pandas as pd

from astra.indicators import rsi, resample_spot_5m


def test_rsi14_matches_wilder_sma_seed_and_recursive_rma():
    values = pd.Series([
        100, 101, 100, 102, 101, 103, 102, 104, 103, 105,
        104, 106, 105, 107, 106, 108,
    ], dtype=float)
    result = rsi(values, 14)

    delta = values.diff()
    gains = delta.clip(lower=0).iloc[1:15]
    losses = (-delta.clip(upper=0)).iloc[1:15]
    average_gain = gains.mean()
    average_loss = losses.mean()
    expected_seed = 100 - 100 / (1 + average_gain / average_loss)
    assert pd.isna(result.iloc[13])
    assert result.iloc[14] == expected_seed

    next_gain = max(0.0, values.iloc[15] - values.iloc[14])
    next_loss = max(0.0, values.iloc[14] - values.iloc[15])
    next_average_gain = (average_gain * 13 + next_gain) / 14
    next_average_loss = (average_loss * 13 + next_loss) / 14
    expected_next = 100 - 100 / (1 + next_average_gain / next_average_loss)
    assert result.iloc[15] == expected_next


def test_rsi_handles_zero_gain_and_zero_loss_cases():
    assert rsi(pd.Series([100.0] * 15), 14).iloc[-1] == 50.0
    assert rsi(pd.Series([100.0 + i for i in range(15)]), 14).iloc[-1] == 100.0
    assert rsi(pd.Series([200.0 - i for i in range(15)]), 14).iloc[-1] == 0.0


def test_rsi_state_does_not_reset_at_trading_day_boundary():
    close = pd.Series([100, 101, 100, 102, 101, 103, 102, 104, 103, 105,
                       104, 106, 105, 107, 106, 108, 107, 109, 108, 110], dtype=float)
    continuous = rsi(close, 14)
    reset_second_day = rsi(close.iloc[10:].reset_index(drop=True), 14)
    assert pd.notna(continuous.iloc[10])
    assert pd.isna(reset_second_day.iloc[0])


def test_five_minute_rsi_uses_completed_aggregated_candles_and_last_oi():
    timestamps = pd.date_range("2026-11-25 09:15", periods=15, freq="min", tz="Asia/Kolkata")
    close = [100.0 + i for i in range(15)]
    frame = pd.DataFrame({
        "timestamp": timestamps.astype(str),
        "open": close,
        "high": [x + 1 for x in close],
        "low": [x - 1 for x in close],
        "close": close,
        "volume": [10] * 15,
        "oi": [1000 + i for i in range(15)],
    })
    five = resample_spot_5m(frame)
    assert len(five) == 3
    assert five["is_complete"].tolist() == [True, True, True]
    assert five.iloc[0]["volume"] == 50
    assert five.iloc[0]["oi"] == 1004
    assert five["rsi_5m"].isna().all()
