from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from gpu import check_trainer_lock

if TYPE_CHECKING:
    from pathlib import Path


def test_partial_osv_report_cannot_clear_the_trainer_lock(tmp_path: Path) -> None:
    report = tmp_path / "osv.json"
    row = {
        "package": {"ecosystem": "PyPI", "name": "torch", "version": "2.14.0"},
        "licenses": ["MIT"],
    }
    report.write_text(json.dumps({"results": [{"packages": [row]}]}))
    with pytest.raises(ValueError, match=r"missing=\['PyPI numpy==2\.3\.5'\]"):
        check_trainer_lock._scan_findings({"torch": "2.14.0", "numpy": "2.3.5"}, report)


def test_changed_library_bytes_invalidate_the_installed_payload(tmp_path: Path) -> None:
    library = tmp_path / "lib.so"
    library.write_bytes(b"original")
    original = check_trainer_lock.site_packages_sha256(tmp_path)
    library.write_bytes(b"modified")
    assert check_trainer_lock.site_packages_sha256(tmp_path) != original
