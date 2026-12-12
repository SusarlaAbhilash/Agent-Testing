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
