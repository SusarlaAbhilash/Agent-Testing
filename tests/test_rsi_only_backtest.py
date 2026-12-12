import pandas as pd

from scripts.run_one_year_backtest import rsi_entry_mask, wilder_rsi


def test_rsi_entry_uses_only_rsi_green_candle_and_opposite_rsi():
    option = pd.DataFrame({
        "open": [100, 100, 100, 100, 100, 100],
        "close": [99, 101, 101, 99, 101, 101],
        "rsi": [25, 30, 31, 32, 32, 32],
    })
    opposite = pd.Series([55, 55, 60, 60.01, 55, float("nan")])
    result = rsi_entry_mask(option, opposite).tolist()

    # At index 2, previous RSI is exactly 30 and current is above 30;
    # green candle and opposite RSI exactly 60 are allowed.
    assert result == [False, False, True, False, False, False]


def test_wilder_rsi_handles_flat_and_one_way_series():
    flat = wilder_rsi(pd.Series([100.0] * 25), 14)
    rising = wilder_rsi(pd.Series(range(100, 125)), 14)
    falling = wilder_rsi(pd.Series(range(125, 100, -1)), 14)

    assert flat.iloc[14] == 50.0
    assert rising.iloc[14] == 100.0
    assert falling.iloc[14] == 0.0


def test_wilder_rsi_carries_state_instead_of_reseeding_at_session_boundary():
    full = pd.Series([100, 99, 98, 97, 96, 95, 94, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105], dtype=float)
    continuous = wilder_rsi(full, 14)
    first_session = wilder_rsi(full.iloc[:15].reset_index(drop=True), 14)
    second_session_reset = wilder_rsi(full.iloc[15:].reset_index(drop=True), 14)

    assert pd.notna(continuous.iloc[15])
    assert pd.isna(second_session_reset.iloc[0])
    assert continuous.iloc[15] != first_session.iloc[-1]
