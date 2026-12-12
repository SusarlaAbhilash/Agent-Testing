from pathlib import Path
from astra.config import is_git_lfs_pointer

def test_lfs_pointer_detected_even_when_file_is_over_100_bytes(tmp_path: Path):
    pointer = tmp_path / "large.csv"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "a" * 64 + "\n"
        "size 586218742\n",
        encoding="utf-8",
    )
    assert pointer.stat().st_size > 100
    assert is_git_lfs_pointer(pointer)

def test_regular_csv_is_not_lfs_pointer(tmp_path: Path):
    csv = tmp_path / "data.csv"
    csv.write_text("timestamp,close\n2026-01-01,100\n", encoding="utf-8")
    assert not is_git_lfs_pointer(csv)
