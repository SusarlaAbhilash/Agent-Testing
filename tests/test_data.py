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
        {"instrument_key": "NSE_FO|111|28-05-2026", "trading_symbol": "NIFTY 25000 CE 28 MAY 26", "strike_price": 25000, "option_type": "CE", "expiry": "2026-05-28", "lot_size": 65, "candles": 373, "first_timestamp": "2025-11-26T09:17:00+05:30", "last_timestamp": "2026-11-25T15:29:00+05:30"},
        {"instrument_key": "NSE_FO|112|28-05-2026", "trading_symbol": "NIFTY 25000 PE 28 MAY 26", "strike_price": 25000, "option_type": "PE", "expiry": "2026-05-28", "lot_size": 65, "candles": 375, "first_timestamp": "2025-11-26T09:15:00+05:30", "last_timestamp": "2026-11-25T15:29:00+05:30"},
        {"instrument_key": "NSE_FO|113|28-05-2026", "trading_symbol": "NIFTY 25100 CE 28 MAY 26", "strike_price": 25100, "option_type": "CE", "expiry": "2026-05-28", "lot_size": 65, "candles": 0, "first_timestamp": "", "last_timestamp": ""},
    ])
    write_csv(mapping, [{"trade_date": d1, "contracts_expected": 4}, {"trade_date": d2, "contracts_expected": 4}])

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "SPOT_FILE", spot)
    monkeypatch.setattr(config, "FUTURES_FILE", futures)
    monkeypatch.setattr(config, "OPTIONS_FILE", options)
    monkeypatch.setattr(config, "MANIFEST_FILE", manifest)
    monkeypatch.setattr(config, "DAILY_MAPPING_FILE", mapping)
    monkeypatch.setattr(config, "OPTIONS_PARQUET_DIR", tmp_path / "cache" / "options_parquet")
    monkeypatch.setattr(config, "OPTIONS_INDEX_MANIFEST", config.OPTIONS_PARQUET_DIR / "_index_manifest.json")
    catalog = DataCatalog()

    ce_d1 = catalog.available_contracts(d1, "CE")
    pe_d1 = catalog.available_contracts(d1, "PE")
    ce_d2 = catalog.available_contracts(d2, "CE")
    assert [c["instrument_key"] for c in ce_d1] == ["NSE_FO|111|28-05-2026"]
    assert [c["instrument_key"] for c in pe_d1] == ["NSE_FO|112|28-05-2026"]
    assert [c["instrument_key"] for c in ce_d2] == ["NSE_FO|111|28-05-2026"]
    assert all(c["strike"] != 25100 for c in ce_d1 + ce_d2)
    # Manifest timestamps span the full download period; selector timestamps
    # must come from actual option candles for the selected trading date.
    assert pd.Timestamp(ce_d1[0]["first_timestamp"]) == pd.Timestamp(ts1)
    assert pd.Timestamp(ce_d1[0]["last_timestamp"]) == pd.Timestamp(ts1)
    assert pd.Timestamp(ce_d2[0]["first_timestamp"]) == pd.Timestamp(ts2)
    assert pd.Timestamp(ce_d2[0]["last_timestamp"]) == pd.Timestamp(ts2)
    assert ce_d1[0]["candle_count"] == 1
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

    chain = cached_catalog.option_chain_snapshot(d1, ts1, "2026-05-28")
    assert chain["count"] == 2
    assert chain["summary"]["ce_total_oi"] == 12000
    assert chain["summary"]["pe_total_oi"] == 11000
    assert round(chain["summary"]["pcr_oi"], 4) == round(11000 / 12000, 4)
    assert chain["summary"]["ce_long_buildup_contracts"] == 0
    assert chain["summary"]["pe_long_buildup_contracts"] == 0
    assert chain["stale_contracts_over_60s"] == 0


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

def test_chain_snapshot_filters_exact_expiry_and_uses_asof_rows(tmp_path, monkeypatch):
    d1 = "2026-05-04"
    t1 = d1 + "T09:15:00+05:30"
    t2 = d1 + "T09:16:00+05:30"
    options = tmp_path / "options.csv"
    manifest = tmp_path / "manifest.csv"
    mapping = tmp_path / "mapping.csv"
    write_csv(options, [
        {"timestamp": t1, "instrument_key": "CE1", "open": 100, "high": 102, "low": 99, "close": 101, "volume": 100, "oi": 1000},
        {"timestamp": t2, "instrument_key": "CE1", "open": 101, "high": 103, "low": 100, "close": 102, "volume": 150, "oi": 1200},
        {"timestamp": t1, "instrument_key": "PE1", "open": 90, "high": 92, "low": 89, "close": 91, "volume": 200, "oi": 2000},
        {"timestamp": t1, "instrument_key": "CE2", "open": 80, "high": 82, "low": 79, "close": 81, "volume": 300, "oi": 900},
    ])
    write_csv(manifest, [
        {"instrument_key": "CE1", "trading_symbol": "CE1", "strike_price": 25000, "option_type": "CE", "expiry": "2026-05-28", "lot_size": 65},
        {"instrument_key": "PE1", "trading_symbol": "PE1", "strike_price": 25000, "option_type": "PE", "expiry": "2026-05-28", "lot_size": 65},
        {"instrument_key": "CE2", "trading_symbol": "CE2", "strike_price": 25000, "option_type": "CE", "expiry": "2026-06-04", "lot_size": 65},
    ])
    write_csv(mapping, [{"trade_date": d1, "contracts_expected": 3}])
    monkeypatch.setattr(config, "OPTIONS_FILE", options)
    monkeypatch.setattr(config, "MANIFEST_FILE", manifest)
    monkeypatch.setattr(config, "DAILY_MAPPING_FILE", mapping)
    monkeypatch.setattr(config, "OPTIONS_PARQUET_DIR", tmp_path / "no-parquet")
    catalog = DataCatalog()
    before_t2 = catalog.option_chain_snapshot(d1, t1, "2026-05-28")
    assert before_t2["count"] == 2
    assert before_t2["summary"]["ce_total_oi"] == 1000
    after_t2 = catalog.option_chain_snapshot(d1, t2, "2026-05-28")
    assert after_t2["summary"]["ce_total_oi"] == 1200
    assert after_t2["summary"]["ce_oi_change"] == 200
    assert after_t2["count"] == 2

def test_chain_snapshot_returns_empty_when_selected_expiry_has_no_rows(tmp_path, monkeypatch):
    d1 = "2026-05-04"
    ts = d1 + "T09:15:00+05:30"
    options = tmp_path / "options.csv"
    manifest = tmp_path / "manifest.csv"
    write_csv(options, [{"timestamp": ts, "instrument_key": "CE1", "open": 100, "high": 102,
                         "low": 99, "close": 101, "volume": 100, "oi": 1000}])
    write_csv(manifest, [{"instrument_key": "CE1", "trading_symbol": "CE1", "strike_price": 25000,
                          "option_type": "CE", "expiry": "2026-05-28"}])
    monkeypatch.setattr(config, "OPTIONS_FILE", options)
    monkeypatch.setattr(config, "MANIFEST_FILE", manifest)
    monkeypatch.setattr(config, "OPTIONS_PARQUET_DIR", tmp_path / "no-parquet")
    result = DataCatalog().option_chain_snapshot(d1, ts, "2026-06-04")
    assert result["count"] == 0
    assert result["contracts"] == []

def test_parquet_index_is_not_trusted_without_matching_completion_marker(tmp_path, monkeypatch):
    options = tmp_path / "options.csv"
    options.write_text("timestamp,instrument_key,open,high,low,close,volume,oi\\n2026-05-04,CE1,1,1,1,1,1,1\\n", encoding="utf-8")
    parquet_dir = tmp_path / "options_parquet"
    partition = parquet_dir / "trade_date=2026-05-04"
    partition.mkdir(parents=True)
    (partition / "partial.parquet").write_bytes(b"partial")
    monkeypatch.setattr(config, "OPTIONS_FILE", options)
    monkeypatch.setattr(config, "OPTIONS_PARQUET_DIR", parquet_dir)
    monkeypatch.setattr(config, "OPTIONS_INDEX_MANIFEST", parquet_dir / "_index_manifest.json")
    assert DataCatalog._valid_options_index() is False

def test_parquet_index_source_fingerprint_mismatch_is_rejected(tmp_path, monkeypatch):
    import json
    options = tmp_path / "options.csv"
    options.write_text("timestamp,instrument_key,open,high,low,close,volume,oi\\n2026-05-04,CE1,1,1,1,1,1,1\\n", encoding="utf-8")
    stat = options.stat()
    parquet_dir = tmp_path / "options_parquet"
    partition = parquet_dir / "trade_date=2026-05-04"
    partition.mkdir(parents=True)
    (partition / "data.parquet").write_bytes(b"parquet")
    marker = parquet_dir / "_index_manifest.json"
    marker.write_text(json.dumps({"source_size": stat.st_size + 1, "source_mtime_ns": stat.st_mtime_ns, "rows": 1, "partitions": 1}))
    monkeypatch.setattr(config, "OPTIONS_FILE", options)
    monkeypatch.setattr(config, "OPTIONS_PARQUET_DIR", parquet_dir)
    monkeypatch.setattr(config, "OPTIONS_INDEX_MANIFEST", marker)
    assert DataCatalog._valid_options_index() is False
