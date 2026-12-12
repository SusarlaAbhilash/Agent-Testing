from __future__ import annotations

from datetime import date
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from astra import api


DAY = "2026-11-25"
EXPIRY = "2026-11-26"


class FakeCatalog:
    def __init__(self):
        times = pd.date_range(f"{DAY} 09:15", periods=150, freq="min", tz="Asia/Kolkata")
        self._spot = []
        self._options = {"CE-25000": [], "PE-25000": []}
        for i, ts in enumerate(times):
            close = 25000.0 + i * 0.5
            self._spot.append({
                "timestamp": ts.isoformat(), "open": close - 0.2,
                "high": close + 1.0, "low": close - 1.0, "close": close,
                "volume": 1000 + i, "vwap_proxy": close - 0.1,
            })
            for key, base, drift in (("CE-25000", 150.0, 0.2), ("PE-25000", 160.0, -0.1)):
                option_close = base + i * drift
                self._options[key].append({
                    "timestamp": ts.isoformat(), "open": option_close - 0.1,
                    "high": option_close + 0.8, "low": option_close - 0.8,
                    "close": option_close, "volume": 1200 + i, "oi": 10000 + i * 10,
                })
        self.contracts = [
            {"instrument_key": "CE-25000", "trading_symbol": "NIFTY 25000 CE",
             "strike": 25000.0, "option_type": "CE", "expiry": EXPIRY, "lot_size": 65,
             "candle_count": 150, "first_timestamp": self._options["CE-25000"][0]["timestamp"],
             "last_timestamp": self._options["CE-25000"][-1]["timestamp"]},
            {"instrument_key": "PE-25000", "trading_symbol": "NIFTY 25000 PE",
             "strike": 25000.0, "option_type": "PE", "expiry": EXPIRY, "lot_size": 65,
             "candle_count": 150, "first_timestamp": self._options["PE-25000"][0]["timestamp"],
             "last_timestamp": self._options["PE-25000"][-1]["timestamp"]},
        ]

    def health(self):
        return {
            "spot_file": True, "futures_reference_file": True, "options_file": True,
            "options_lfs_pointer": False, "manifest_file": True, "daily_mapping_file": True,
            "options_parquet_indexed": True, "live_order_routing_enabled": False,
        }

    def dates(self):
        return [DAY]

    def available_contracts(self, trade_date, option_type=None):
        if trade_date != DAY:
            return []
        return [c for c in self.contracts if option_type is None or c["option_type"] == option_type]

    def spot_candles(self, trade_date):
        return list(self._spot) if trade_date == DAY else []

    def option_candles(self, trade_date, instrument_key):
        return list(self._options.get(instrument_key, [])) if trade_date == DAY else []

    def option_chain_snapshot(self, trade_date, timestamp, expiry):
        if trade_date != DAY or expiry != EXPIRY:
            return {"trade_date": trade_date, "expiry": expiry, "count": 0, "contracts": [], "summary": {}}
        return {
            "trade_date": trade_date, "expiry": expiry, "count": 2,
            "latest_contract_timestamp": timestamp, "stale_contracts_over_60s": 0,
            "summary": {"ce_total_oi": 25000, "pe_total_oi": 26000, "pcr_oi": 1.04,
                        "ce_total_volume": 20000, "pe_total_volume": 21000, "pcr_volume": 1.05,
                        "top_ce_oi_strikes": [], "top_pe_oi_strikes": []},
            "contracts": [
                {"instrument_key": c["instrument_key"], "trading_symbol": c["trading_symbol"],
                 "strike": c["strike"], "option_type": c["option_type"], "expiry": EXPIRY,
                 "timestamp": timestamp, "age_seconds": 0, "close": 150.0,
                 "volume": 1200, "oi": 10000, "oi_change": 100, "premium_change": 2.0,
                 "lot_size": 65}
                for c in self.contracts
            ],
        }

    @property
    def mapping(self):
        return pd.DataFrame([{"trade_date": DAY, "expiry": EXPIRY}])


@pytest.fixture
def client(monkeypatch, tmp_path):
    fake = FakeCatalog()
    monkeypatch.setattr(api, "catalog", fake)
    monkeypatch.setattr(api, "_require_option_index", lambda: None)
    monkeypatch.setattr(api, "get_index_status", lambda: {"state": "ready", "ready": True})
    monkeypatch.setattr(api, "start_index_build", lambda: {"state": "building", "ready": False})
    monkeypatch.setattr(api.config, "OPTIONS_FILE", tmp_path / "absent-options.csv")
    with TestClient(api.app) as test_client:
        yield test_client, fake


def test_pages_and_readiness_endpoints_are_live(client):
    http, _ = client
    assert http.get("/").status_code == 200
    assert "BACKTEST" in http.get("/").text
    assert http.get("/testing").status_code == 200
    assert "Manual Testing" in http.get("/testing").text
    assert http.get("/api/health").json()["status"] == "ok"
    assert http.get("/api/index/status").json()["ready"] is True
    assert http.post("/api/index/build").json()["state"] == "building"
    assert http.get("/api/capabilities").json()["implemented"]


def test_date_contract_and_candle_api_routes_return_real_rows(client):
    http, _ = client
    assert http.get("/api/dates").json()["dates"] == [DAY]
    strikes = http.get(f"/api/strikes?trade_date={DAY}&option_type=CE").json()
    assert strikes["count"] == 1
    assert strikes["contracts"][0]["instrument_key"] == "CE-25000"

    spot = http.get(f"/api/candles/spot?trade_date={DAY}").json()
    option = http.get(f"/api/candles/option?trade_date={DAY}&instrument_key=PE-25000").json()
    assert spot["count"] == 150 and spot["candles"][0]["close"] is not None
    assert option["count"] == 150 and option["candles"][0]["oi"] is not None


def test_manual_testing_api_returns_three_populated_series_and_pair_metadata(client):
    http, _ = client
    response = http.get(
        f"/api/testing/session?trade_date={DAY}&ce_instrument_key=CE-25000&pe_instrument_key=PE-25000"
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["summary"]["nifty_candles"] == 150
    assert payload["summary"]["ce_candles"] == 150
    assert payload["summary"]["pe_candles"] == 150
    assert payload["ce"]["candles"][0]["time"] == "09:15"
    assert payload["pe"]["candles"][-1]["rsi"] is not None
    assert payload["ce_contract"]["instrument_key"] == "CE-25000"


def test_manual_testing_rejects_mismatched_paired_contracts(client):
    http, fake = client
    fake.contracts[1]["strike"] = 25100.0
    response = http.get(
        f"/api/testing/session?trade_date={DAY}&ce_instrument_key=CE-25000&pe_instrument_key=PE-25000"
    )
    assert response.status_code == 422
    assert "same strike" in response.json()["detail"]


def test_chain_snapshot_endpoint_respects_requested_expiry(client):
    http, _ = client
    response = http.get(
        f"/api/chain/snapshot?trade_date={DAY}&timestamp=2026-11-25T15:29:00%2B05:30&expiry={EXPIRY}"
    )
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert response.json()["summary"]["pcr_oi"] == 1.04


def test_analyze_endpoint_returns_signal_and_same_strike_chain(client, monkeypatch):
    class Signal:
        def to_dict(self):
            return {"action": "NO_TRADE", "regime": "SIDEWAYS", "reasons": ["Fixture response"], "warnings": []}

    monkeypatch.setattr(api, "analyze_latest", lambda *args, **kwargs: Signal())
    http, _ = client
    response = http.get(f"/api/analyze?trade_date={DAY}&instrument_key=CE-25000&side=CE")
    assert response.status_code == 200
    payload = response.json()
    assert payload["signal"]["action"] == "NO_TRADE"
    assert payload["selected_strike_pair"]["selected_contract"]["instrument_key"] == "CE-25000"
    assert payload["selected_strike_pair"]["opposite_side_same_strike"]["instrument_key"] == "PE-25000"


def test_analyze_rejects_instrument_that_does_not_match_selected_side(client):
    http, _ = client
    response = http.get(f"/api/analyze?trade_date={DAY}&instrument_key=CE-25000&side=PE")
    assert response.status_code == 404


def test_single_contract_backtest_api_returns_rejection_journal_and_passes_risk_settings(client, monkeypatch):
    scan = pd.DataFrame({"buy_signal": [False, False]})
    captured = {}
    monkeypatch.setattr(api, "build_signal_frame", lambda *args, **kwargs: scan)
    def fake_simulate(scan, **kwargs):
        captured.update(kwargs)
        return None
    monkeypatch.setattr(api, "simulate_trade", fake_simulate)
    monkeypatch.setattr(api, "collect_rejected_scenarios", lambda *args, **kwargs: [{"reason": "No signal"}])
    http, _ = client
    response = http.get(
        f"/api/backtest/contract?trade_date={DAY}&instrument_key=CE-25000&side=CE"
        "&lots=3&stop_loss_pct=18&min_option_premium=140&breakeven_rsi=52&exit_rsi=62"
    )
    assert response.status_code == 200
    assert response.json()["status"] == "NO_TRADE"
    assert response.json()["rejected_scenarios"][0]["reason"] == "No signal"
    assert captured == {
        "lots": 3, "lot_size": 65, "stop_loss_pct": 18.0,
        "min_entry_premium": 140.0, "breakeven_rsi": 52.0, "exit_rsi": 62.0,
    }


@pytest.mark.parametrize(
    ("path", "service_name", "expected"),
    [
        (f"/api/backtest/range?start_date={DAY}&end_date={DAY}&option_type=CE", "run_date_range_backtest", "range"),
        (f"/api/backtest/auto-range?start_date={DAY}&end_date={DAY}&option_type=BOTH", "run_automatic_date_range_backtest", "auto"),
        (f"/api/research/walk-forward?start_date={DAY}&end_date={DAY}&option_type=PE", "run_walk_forward", "walk"),
    ],
)
def test_range_automatic_and_walk_forward_routes_call_their_engines(client, monkeypatch, path, service_name, expected):
    calls = []
    def fake_engine(*args, **kwargs):
        calls.append(kwargs)
        return {"engine": expected, "trades_count": 0, "trades": [], "rejections": []}
    monkeypatch.setattr(api, service_name, fake_engine)
    http, _ = client
    response = http.get(path)
    assert response.status_code == 200, response.text
    assert response.json()["engine"] == expected
    assert len(calls) == 1



def test_api_rejects_invalid_query_values_and_unknown_contracts(client):
    http, _ = client
    assert http.get("/api/dates?unused=value").status_code == 200
    assert http.get(f"/api/strikes?trade_date={DAY}&option_type=FUT").status_code == 422
    assert http.get(f"/api/candles/option?trade_date={DAY}&instrument_key=UNKNOWN").status_code == 404
    assert http.get(
        f"/api/backtest/contract?trade_date={DAY}&instrument_key=CE-25000&side=CE&lots=0"
    ).status_code == 422
    assert http.get(
        f"/api/research/walk-forward?start_date={DAY}&end_date={DAY}&option_type=CE&train_months=99"
    ).status_code == 422


def test_chain_snapshot_uses_daily_mapped_expiry_when_not_supplied(client):
    http, _ = client
    response = http.get(
        f"/api/chain/snapshot?trade_date={DAY}&timestamp=2026-11-25T15:29:00%2B05:30"
    )
    assert response.status_code == 200
    assert response.json()["expiry"] == EXPIRY
