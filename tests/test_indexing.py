import threading

from astra import indexing


def test_index_status_recognizes_a_valid_on_disk_index(monkeypatch):
    monkeypatch.setattr(
        indexing.DataCatalog,
        "_valid_options_index",
        staticmethod(lambda: True),
    )
    status = indexing.get_index_status()
    assert status["ready"] is True
    assert status["state"] == "ready"


def test_start_index_build_schedules_a_background_worker(monkeypatch):
    started = threading.Event()

    def fake_build():
        started.set()
        indexing._set_status(
            state="ready",
            ready=True,
            message="Test index ready.",
            rows=123,
            partitions=2,
            error=None,
        )

    monkeypatch.setattr(
        indexing.DataCatalog,
        "_valid_options_index",
        staticmethod(lambda: False),
    )
    monkeypatch.setattr(indexing, "_build_index", fake_build)
    monkeypatch.setattr(indexing, "_THREAD", None)
    monkeypatch.setitem(indexing._STATUS, "state", "not_started")

    result = indexing.start_index_build()
    assert result["state"] in {"queued", "building", "ready"}
    assert started.wait(timeout=2)
    worker = indexing._THREAD
    assert worker is not None
    worker.join(timeout=2)
    assert indexing._STATUS["state"] == "ready"



def test_background_builder_creates_a_valid_parquet_index(tmp_path, monkeypatch):
    source = tmp_path / "options.csv"
    source.write_text(
        "instrument_key,timestamp,open,high,low,close,volume,oi\n"
        "NIFTY_TEST,2026-01-05T03:45:00Z,100,102,99,101,1200,5000\n"
        "NIFTY_TEST,2026-01-05T03:46:00Z,101,103,100,102,1400,5100\n",
        encoding="utf-8",
    )
    output = tmp_path / "options_parquet"
    monkeypatch.setattr(indexing.config, "OPTIONS_FILE", source)
    monkeypatch.setattr(indexing.config, "OPTIONS_PARQUET_DIR", output)
    monkeypatch.setattr(indexing.config, "OPTIONS_INDEX_MANIFEST", output / "_index_manifest.json")
    monkeypatch.setattr(indexing, "_THREAD", None)
    for key, value in {
        "state": "not_started",
        "ready": False,
        "message": "Not started",
        "rows": None,
        "partitions": None,
        "error": None,
        "started_at": None,
        "finished_at": None,
        "elapsed_seconds": 0.0,
    }.items():
        monkeypatch.setitem(indexing._STATUS, key, value)

    indexing.start_index_build()
    worker = indexing._THREAD
    assert worker is not None
    worker.join(timeout=15)
    assert not worker.is_alive()

    status = indexing.get_index_status()
    assert status["ready"] is True
    assert status["state"] == "ready"
    assert status["rows"] == 2
    assert status["partitions"] == 1
