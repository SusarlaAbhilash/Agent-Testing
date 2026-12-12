import pandas as pd

from astra.data import DataCatalog
from astra import config


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_date_selector_uses_actual_option_rows_and_manifest(tmp_path, monkeypatch):
    d1, d2 = "2026-05-04", "2026-05-05"
    ts1, ts2 = d1 + "T09:15:00+05:30", d2 + "T09:15:00+05:30"
    spot = tmp_path / "NIFTY_spot_1m.csv"
    futures = tmp_path / "NIFTY_fut_1m.csv"
    options = tmp_path / "NIFTY_options_ATM10_1m.csv"
    manifest = tmp_path / "contract_manifest 1 min.csv"
    mapping = tmp_path / "daily_atm_mapping 1 min.csv"

    write_csv(spot, [
        {"timestamp": ts1, "open": 25000, "high": 25010, "low": 24990, "close": 25005, "volume": 0},
        {"timestamp": ts2, "open": 25005, "high": 25015, "low": 24995, "close": 25010, "volume": 0},
    ])
    write_csv(futures, [
        {"timestamp": ts1, "close": 25020, "volume": 1000, "vwap_session": 25010, "expiry": "2026-05-28"},
        {"timestamp": ts2, "close": 25025, "volume": 1000, "vwap_session": 25015, "expiry": "2026-05-28"},
    ])
    write_csv(options, [
        {"timestamp": ts1, "instrument_key": "NSE_FO|111|28-05-2026", "open": 100, "high": 105, "low": 99, "close": 103, "volume": 1000, "oi": 12000},
        {"timestamp": ts1, "instrument_key": "NSE_FO|112|28-05-2026", "open": 90, "high": 92, "low": 88, "close": 91, "volume": 900, "oi": 11000},
        {"timestamp": ts2, "instrument_key": "NSE_FO|111|28-05-2026", "open": 103, "high": 108, "low": 101, "close": 106, "volume": 1200, "oi": 12500},
    ])
    write_csv(manifest, [
        {"instrument_key": "NSE_FO|111|28-05-2026", "trading_symbol": "NIFTY 25000 CE 28 MAY 26", "strike_price": 25000, "option_type": "CE", "expiry": "2026-05-28", "lot_size": 65},
        {"instrument_key": "NSE_FO|112|28-05-2026", "trading_symbol": "NIFTY 25000 PE 28 MAY 26", "strike_price": 25000, "option_type": "PE", "expiry": "2026-05-28", "lot_size": 65},
        {"instrument_key": "NSE_FO|113|28-05-2026", "trading_symbol": "NIFTY 25100 CE 28 MAY 26", "strike_price": 25100, "option_type": "CE", "expiry": "2026-05-28", "lot_size": 65},
    ])
    write_csv(mapping, [{"trade_date": d1, "contracts_expected": 4}, {"trade_date": d2, "contracts_expected": 4}])

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "SPOT_FILE", spot)
    monkeypatch.setattr(config, "FUTURES_FILE", futures)
    monkeypatch.setattr(config, "OPTIONS_FILE", options)
    monkeypatch.setattr(config, "MANIFEST_FILE", manifest)
    monkeypatch.setattr(config, "DAILY_MAPPING_FILE", mapping)
    monkeypatch.setattr(config, "OPTIONS_PARQUET_DIR", tmp_path / "cache" / "options_parquet")
    catalog = DataCatalog()

    ce_d1 = catalog.available_contracts(d1, "CE")
    pe_d1 = catalog.available_contracts(d1, "PE")
    ce_d2 = catalog.available_contracts(d2, "CE")
    assert [c["instrument_key"] for c in ce_d1] == ["NSE_FO|111|28-05-2026"]
    assert [c["instrument_key"] for c in pe_d1] == ["NSE_FO|112|28-05-2026"]
    assert [c["instrument_key"] for c in ce_d2] == ["NSE_FO|111|28-05-2026"]
    assert all(c["strike"] != 25100 for c in ce_d1 + ce_d2)
    option_rows = catalog.option_candles(d1, "NSE_FO|111|28-05-2026")
    assert len(option_rows) == 1
    assert option_rows[0]["close"] == 103
    from scripts.build_option_index import build_partitioned_index
    cache = tmp_path / "cache" / "options_parquet"
    rows_written, partitions = build_partitioned_index(options, cache)
    assert rows_written == 3
    assert partitions == 2
    cached_catalog = DataCatalog()
    cached_contracts = cached_catalog.available_contracts(d1, "CE")
    assert [c["instrument_key"] for c in cached_contracts] == ["NSE_FO|111|28-05-2026"]
    cached_rows = cached_catalog.option_candles(d1, "NSE_FO|111|28-05-2026")
    assert len(cached_rows) == 1 and cached_rows[0]["close"] == 103


def test_spot_candles_aligns_nearest_future_vwap_by_timestamp(tmp_path, monkeypatch):
    timestamp = "2026-05-04T09:15:00+05:30"
    spot = tmp_path / "spot.csv"
    futures = tmp_path / "futures.csv"
    write_csv(spot, [{"timestamp": timestamp, "open": 25000, "high": 25010, "low": 24990, "close": 25005, "volume": 0}])
    write_csv(futures, [{"timestamp": timestamp, "close": 25020, "volume": 1000, "vwap_session": 25010, "expiry": "2026-05-28"}])
    monkeypatch.setattr(config, "SPOT_FILE", spot)
    monkeypatch.setattr(config, "FUTURES_FILE", futures)
    row = DataCatalog().spot_candles("2026-05-04")[0]
    assert row["vwap_proxy"] == 24995
