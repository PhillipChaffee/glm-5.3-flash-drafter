"""Check mounted target aliases without weakening the immutable capture contract."""

from pathlib import Path

import pytest

from gpu.modal_workers import calibration_engine as engine
from gpu.modal_workers.calibration_contract import capture_recipe, file_sha, put_json, sha

_TEMPLATE = "chat_template.jinja"
_INDEX = "model.safetensors.index.json"
_WEIGHT = "model-00001.safetensors"
_SIDECAR = f".cache/huggingface/download/{_WEIGHT}.metadata"


@pytest.fixture
def mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root, assets = tmp_path / "weights", tmp_path / "assets"
    (root / _SIDECAR).parent.mkdir(parents=True)
    assets.mkdir()
    pins = {_TEMPLATE: b"template", _INDEX: b"index", _WEIGHT: b"weight", _SIDECAR: b"rev\netag\n"}
    for name, data in pins.items():
        backing = root / (Path(name).name + ".backing")
        backing.write_bytes(data)
        if name in (_TEMPLATE, _SIDECAR):
            (root / name).hardlink_to(backing)
        else:
            (root / name).symlink_to(backing.name)
    monkeypatch.setattr(engine, "ASSETS", {})
    monkeypatch.setattr(engine, "_MOUNT_TEMPLATE", sha(pins[_TEMPLATE]))
    monkeypatch.setattr(engine, "_INDEX", sha(pins[_INDEX]))
    monkeypatch.setattr(engine, "_WEIGHT_SHARDS", 1)
    receipt = assets / "target-weight-metadata.json"
    put_json(
        receipt,
        {
            "model_pin": capture_recipe()["target_revision"],
            "matches": 1,
            "shards": [
                {
                    "weight_key": "weights/target/" + _WEIGHT,
                    "declared_weight_bytes": len(pins[_WEIGHT]),
                    "download_sidecar_sha256": sha(pins[_SIDECAR]),
                    "pin_lfs_sha256": "etag",
                }
            ],
        },
    )
    monkeypatch.setattr(engine, "WEIGHT_EVIDENCE", file_sha(receipt))
    return root, assets


def test_readonly_weight_aliases_pass_but_capture_aliases_still_fail(
    mount: tuple[Path, Path],
) -> None:
    root, assets = mount
    engine._verify_weights(root, assets)
    for alias in (_TEMPLATE, _INDEX):
        with pytest.raises(ValueError, match="Aliased file"):
            file_sha(root / alias)


@pytest.mark.parametrize("name", [_TEMPLATE, _INDEX, _WEIGHT, _SIDECAR])
def test_equivalent_bytes_outside_target_are_rejected(mount: tuple[Path, Path], name: str) -> None:
    root, assets = mount
    path = root / name
    outside = root.parent / "outside"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="mounted target file"):
        engine._verify_weights(root, assets)


@pytest.mark.parametrize("name", [_TEMPLATE, _INDEX, _WEIGHT, _SIDECAR])
def test_changed_mounted_asset_or_weight_evidence_is_rejected(
    mount: tuple[Path, Path], name: str
) -> None:
    root, assets = mount
    path = root / name
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(
        ValueError, match=r"Wrong (mounted target asset|pinned target weight shard)"
    ):
        engine._verify_weights(root, assets)
