from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from . import config
from .data import DataCatalog


_LOCK = threading.RLock()
_STATUS: dict[str, Any] = {
    "state": "not_started",
    "ready": False,
    "message": "Historical option index has not been checked yet.",
    "rows": None,
    "partitions": None,
    "error": None,
    "started_at": None,
    "finished_at": None,
    "elapsed_seconds": 0.0,
}
_THREAD: threading.Thread | None = None


def _status_snapshot() -> dict[str, Any]:
    with _LOCK:
        result = deepcopy(_STATUS)
    started = result.get("started_at")
    if result["state"] == "building" and started:
        try:
            start = datetime.fromisoformat(started)
            result["elapsed_seconds"] = max(0.0, (datetime.now(timezone.utc) - start).total_seconds())
        except ValueError:
            pass
    return result


def get_index_status() -> dict[str, Any]:
    """Return current index readiness, reconciling with the on-disk completion marker."""
    valid = DataCatalog._valid_options_index()
    if valid:
        with _LOCK:
            _STATUS.update({
                "state": "ready",
                "ready": True,
                "message": "Historical option index is ready.",
                "error": None,
            })
    else:
        with _LOCK:
            if _STATUS["state"] == "ready":
                _STATUS.update({
                    "state": "not_started",
                    "ready": False,
                    "message": "The previous option index is stale or incomplete and must be rebuilt.",
                })
    result = _status_snapshot()
    result["ready"] = valid
    return result


def _set_status(**values: Any) -> None:
    with _LOCK:
        _STATUS.update(values)


def _build_index() -> None:
    started_clock = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    _set_status(
        state="building",
        ready=False,
        message="Building the local date-partitioned option index from the historical CSV. The page will unlock automatically when complete.",
        rows=None,
        partitions=None,
        error=None,
        started_at=started_at,
        finished_at=None,
        elapsed_seconds=0.0,
    )
    try:
        source = config.OPTIONS_FILE
        if not source.exists():
            raise FileNotFoundError(f"Historical options CSV not found: {source}")
        if config.is_git_lfs_pointer(source) or source.stat().st_size == 0:
            raise RuntimeError(f"Historical options CSV is missing its Git LFS content: {source}. Run git lfs pull.")

        output_dir = config.OPTIONS_PARQUET_DIR
        # A crash during a previous build can leave Parquet files without a valid
        # completion manifest. Never let those partial files masquerade as a cache.
        if output_dir.exists() and not DataCatalog._valid_options_index():
            shutil.rmtree(output_dir)

        from scripts.build_option_index import build_partitioned_index

        rows, partitions = build_partitioned_index(source, output_dir)
        elapsed = max(0.0, time.monotonic() - started_clock)
        _set_status(
            state="ready",
            ready=True,
            message=f"Historical option index ready: {rows:,} candles across {partitions:,} date partitions.",
            rows=rows,
            partitions=partitions,
            error=None,
            finished_at=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=elapsed,
        )
    except (Exception, SystemExit) as exc:
        elapsed = max(0.0, time.monotonic() - started_clock)
        _set_status(
            state="failed",
            ready=False,
            message="Historical option index could not be built.",
            error=str(exc),
            finished_at=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=elapsed,
        )


def start_index_build() -> dict[str, Any]:
    """Start one background index build; concurrent callers share the same job."""
    global _THREAD
    if DataCatalog._valid_options_index():
        return get_index_status()

    with _LOCK:
        if _STATUS["state"] in {"queued", "building"} and _THREAD is not None and _THREAD.is_alive():
            return _status_snapshot()
        _STATUS.update({
            "state": "queued",
            "ready": False,
            "message": "Preparing the historical option index…",
            "error": None,
            "rows": None,
            "partitions": None,
        })
        _THREAD = threading.Thread(target=_build_index, name="astra-option-index-builder", daemon=True)
        _THREAD.start()
    return _status_snapshot()
