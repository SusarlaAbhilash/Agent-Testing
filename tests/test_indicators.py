import pandas as pd
from astra.indicators import ema, rsi, session_vwap

def test_ema_warmup_and_trend():
    result = ema(pd.Series([1, 2, 3, 4, 5, 6], dtype=float), 3)
    assert pd.isna(result.iloc[1])
    assert result.iloc[-1] > result.iloc[-2]

def test_rsi_is_bounded_and_detects_one_way_gain():
    result = rsi(pd.Series(range(1, 40), dtype=float), 14)
    assert result.dropna().between(0, 100).all()
    assert result.iloc[-1] == 100

def test_vwap_handles_zero_volume_as_unavailable():
    frame = pd.DataFrame({"high":[11,21], "low":[9,19], "close":[10,20], "volume":[0,0]})
    assert session_vwap(frame).isna().all()
