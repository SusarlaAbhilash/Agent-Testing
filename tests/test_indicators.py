import pandas as pd

from astra.indicators import rsi


def test_rsi_is_bounded_and_one_way_gain_reaches_100():
    values = pd.Series(range(1, 40), dtype=float)
    result = rsi(values, 14)
    assert result.dropna().between(0, 100).all()
    assert result.iloc[:14].isna().all()
    assert result.iloc[-1] == 100.0


def test_rsi_one_way_loss_reaches_zero_and_flat_series_is_50():
    falling = rsi(pd.Series(range(40, 1, -1), dtype=float), 14)
    flat = rsi(pd.Series([100.0] * 40), 14)
    assert falling.iloc[-1] == 0.0
    assert flat.iloc[-1] == 50.0


def test_rsi_state_is_continuous_when_data_crosses_trading_day_boundary():
    first_day = pd.Series([100 + i * 0.4 for i in range(30)], dtype=float)
    second_day = pd.Series([first_day.iloc[-1] - 0.4, first_day.iloc[-1] + 0.1,
                            first_day.iloc[-1] + 0.5, first_day.iloc[-1] + 0.9], dtype=float)
    continuous = rsi(pd.concat([first_day, second_day], ignore_index=True), 14)
    second_day_only = rsi(second_day, 14)
    assert pd.notna(continuous.iloc[len(first_day)])
    assert pd.isna(second_day_only.iloc[0])
    assert continuous.iloc[len(first_day)] != second_day_only.iloc[-1]
