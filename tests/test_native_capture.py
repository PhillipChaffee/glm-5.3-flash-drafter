"""Local connector-format fixtures, not archived native engine captures."""

from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING, Any, cast

import pytest

from glm_flash_drafter.features import CANONICAL_ARMS, FeatureSet, FeatureSlot
from gpu.modal_workers.native_capture import (
    NATIVE_CAPTURE_MANIFEST,
    NativeCaptureReader,
    NativeCaptureRecord,
    build_native_capture_record,
    seal_native_capture,
)

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

_PROMPT = (101, 154820, 202)
_OUTPUT = (301, 302, 303, 154829)
_FULL = _PROMPT + _OUTPUT
_RECIPE = hashlib.sha256(b"local connector-format fixture recipe").hexdigest()
_ARM = CANONICAL_ARMS["A"]


def _record(**changes: object) -> NativeCaptureRecord:
    fields: dict[str, Any] = {
        "record_id": "opb_107:t0",
        "family": "opb_107",
        "domain": "code",
        "split": "train",
        "file": "turn.safetensors",
        "file_sha256": "7" * 64,
        "prompt_token_ids": _PROMPT,
        "output_token_ids": _OUTPUT,
        "finish_reason": "stop",
        "stop_reason": 154829,
    }
    fields.update(changes)
    return build_native_capture_record(**fields)


def _states() -> Tensor:
    torch = pytest.importorskip("torch")
    rows = torch.arange(len(_FULL) - 1)[:, None, None] * 16
    columns = torch.tensor([0, 4, 8])[None, :, None]
    return (rows + columns + torch.arange(4096) % 4).to(torch.bfloat16)


def _payload() -> dict[str, Tensor]:
    torch = pytest.importorskip("torch")
    return {"hidden_states": _states(), "token_ids": torch.tensor(_FULL[:-1], dtype=torch.int64)}


def _retained(
    root: Path, payload: dict[str, Tensor], *, file: str = "turn.safetensors", **fields: object
) -> NativeCaptureRecord:
    writer = pytest.importorskip("safetensors.torch")
    path = root / file
    path.parent.mkdir(exist_ok=True, parents=True)
    writer.save_file(payload, path)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return _record(file=file, file_sha256=digest, **fields)


def _seal(root: Path, *records: NativeCaptureRecord) -> str:
    return seal_native_capture(root, records, capture_recipe_sha256=_RECIPE)


def _rewrite_seal(path: Path, manifest: dict[str, Any]) -> None:
    del manifest["manifest_sha256"]
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    ("terminal", "stop_reason"), [(154820, None), (154827, 154827), (154829, 154829)]
)
def test_full_engine_labels_and_raw_input_rows_survive_close(
    tmp_path: Path, terminal: int, stop_reason: int | None
) -> None:
    torch = pytest.importorskip("torch")
    full = (*_FULL[:-1], terminal)
    record = _retained(
        tmp_path, _payload(), output_token_ids=(*_OUTPUT[:-1], terminal), stop_reason=stop_reason
    )
    digest = _seal(tmp_path, record)
    assert NATIVE_CAPTURE_MANIFEST == "native-capture.json"
    manifest = json.loads((tmp_path / NATIVE_CAPTURE_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["format"] == "native-arm-a-v1"
    assert manifest["manifest_sha256"] == digest
    assert manifest["capture_recipe_sha256"] == _RECIPE
    assert [slot["slot_id"] for slot in manifest["contract"]["slots"]] == ["M43", "M44", "M45"]
    assert (
        manifest["records"][0]["token_ids_sha256"]
        == hashlib.sha256(b"".join(token.to_bytes(4, "little") for token in full)).hexdigest()
    )
    reader = NativeCaptureReader(tmp_path, _ARM)
    assert reader.manifest_sha256 == digest
    sample = reader.read_sample(0)
    reader.close()
    reader.close()
    assert (sample.sample_index, sample.record_id, sample.family, sample.split, sample.domain) == (
        0,
        "opb_107:t0",
        "opb_107",
        "train",
        "code",
    )
    assert sample.token_ids == full
    assert sample.loss_mask == (0, 0, 0, 1, 1, 1, 1)
    states = sample.hidden_states
    assert states.dtype == torch.bfloat16
    assert states.device.type == "cpu"
    assert tuple(states.shape) == (len(full) - 1, 3, 4096)
    assert torch.equal(states, _states())
    assert states[-1, 2, 17].item() == 89
    with pytest.raises(FrozenInstanceError):
        cast("Any", sample).domain = "chat"


def test_single_generated_stop_is_supervised_by_last_prompt_row(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    payload = {"token_ids": torch.tensor([101]), "hidden_states": _states()[:1]}
    record = _retained(tmp_path, payload, prompt_token_ids=[101], output_token_ids=[154829])
    _seal(tmp_path, record)
    sample = NativeCaptureReader(tmp_path, _ARM).read_sample(0)
    assert sample.token_ids == (101, 154829)
    assert sample.loss_mask == (0, 1)
    assert sample.hidden_states.shape == (1, 3, 4096)


def test_split_scan_skips_held_out_bytes_and_keeps_global_cursor(tmp_path: Path) -> None:
    payload = _payload()
    records = [
        _retained(tmp_path, payload, record_id="c", file="1.safetensors"),
        _retained(
            tmp_path, payload, record_id="b", family="opb_8", split="val", file="3.safetensors"
        ),
        _retained(tmp_path, payload, record_id="a", file="2.safetensors"),
    ]
    digest = _seal(tmp_path, *records)
    (tmp_path / "3.safetensors").unlink()
    reader = NativeCaptureReader(tmp_path, _ARM)
    assert reader.manifest_sha256 == digest
    assert [(i, s.record_id) for i, s in reader.iter_split("train")] == [(0, "a"), (2, "c")]
    assert [(i, s.record_id) for i, s in reader.iter_split("train", start_index=1)] == [(2, "c")]
    assert list(reader.iter_split("test")) == []
    assert list(reader.iter_split("train", start_index=3)) == []
    with pytest.raises(ValueError, match="path"):
        next(reader.iter_split("val"))
    for index in (-1, 3, True):
        with pytest.raises(IndexError, match="sample index"):
            reader.read_sample(index)
    reader.close()


def test_manifest_identity_binds_recipe_and_records_but_not_ingestion_order(tmp_path: Path) -> None:
    a = _retained(tmp_path, _payload(), file="z.safetensors", record_id="a")
    z = _retained(tmp_path, _payload(), file="a.safetensors", record_id="z")
    seal_path = tmp_path / NATIVE_CAPTURE_MANIFEST
    first = _seal(tmp_path, z, a)
    seal_path.unlink()
    assert _seal(tmp_path, a, z) == first
    seal_path.unlink()
    assert seal_native_capture(tmp_path, [a, z], capture_recipe_sha256="8" * 64) != first
    seal_path.unlink()
    assert _seal(tmp_path, a, replace(z, domain="math")) != first


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"prompt_token_ids": []}, "prompt and output"),
        ({"output_token_ids": []}, "prompt and output"),
        ({"prompt_token_ids": [-1]}, "integers"),
        ({"prompt_token_ids": [154880]}, "integers"),
        ({"output_token_ids": [True, 154829]}, "integers"),
        ({"output_token_ids": [2.0, 154829]}, "integers"),
        ({"output_token_ids": [154820, 154829]}, "before its terminal"),
        ({"output_token_ids": [123], "stop_reason": None}, "terminal_label"),
        ({"finish_reason": "length"}, "finish_reason"),
        ({"finish_reason": "abort"}, "finish_reason"),
        ({"finish_reason": None}, "finish_reason"),
        ({"stop_reason": "end"}, "stop_reason"),
        ({"stop_reason": 154820}, "stop_reason"),
        ({"stop_reason": 154829.0}, "stop_reason"),
        ({"stop_reason": None}, "stop_reason"),
        ({"split": "validation"}, "split"),
        ({"domain": ""}, "domain"),
        ({"family": 9}, "family"),
        ({"record_id": " "}, "record_id"),
        ({"file_sha256": "bad"}, "file_sha256"),
        ({"file": "../escape.safetensors"}, "path"),
        ({"file": "/abs.safetensors"}, "path"),
        ({"file": "a/../turn.safetensors"}, "path"),
        ({"file": "turn.pt"}, "path"),
    ],
)
def test_producer_rejects_invalid_engine_evidence(
    overrides: dict[str, object], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        _record(**overrides)


@pytest.mark.parametrize("failure", ["record_id", "file", "family split"])
def test_seal_rejects_duplicates_and_split_leakage(tmp_path: Path, failure: str) -> None:
    first = _retained(tmp_path, _payload())
    second = _retained(tmp_path, _payload(), file="other.safetensors", record_id="other")
    if failure == "record_id":
        second = replace(second, record_id=first.record_id)
    if failure == "file":
        second = replace(second, file=first.file)
    if failure == "family split":
        second = replace(second, split="val")
    with pytest.raises(ValueError, match=failure):
        _seal(tmp_path, first, second)
    assert not (tmp_path / NATIVE_CAPTURE_MANIFEST).exists()


def test_seal_requires_valid_recipe_and_checks_retained_file_sha(tmp_path: Path) -> None:
    record = _retained(tmp_path, _payload())
    with pytest.raises(ValueError, match="capture_recipe_sha256"):
        seal_native_capture(tmp_path, [record], capture_recipe_sha256="main")
    with pytest.raises(ValueError, match="file_sha256"):
        _seal(tmp_path, replace(record, file_sha256="0" * 64))
    assert not (tmp_path / NATIVE_CAPTURE_MANIFEST).exists()


def test_seal_is_create_only_and_empty_capture_is_not_qualifying_data(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        _seal(tmp_path)
    record = _retained(tmp_path, _payload())
    digest = _seal(tmp_path, record)
    with pytest.raises(FileExistsError):
        _seal(tmp_path, replace(record, domain="chat"))
    assert NativeCaptureReader(tmp_path, _ARM).manifest_sha256 == digest


def test_files_must_have_distinct_underlying_storage(tmp_path: Path) -> None:
    record = _retained(tmp_path, _payload())
    alias = tmp_path / "alias.safetensors"
    alias.hardlink_to(tmp_path / record.file)
    with pytest.raises(ValueError, match="alias"):
        _seal(tmp_path, record, replace(record, file=alias.name, record_id="other"))


@pytest.mark.parametrize(
    "feature_set",
    [
        CANONICAL_ARMS["G"],
        FeatureSet("A", _ARM.slots[::-1]),
        FeatureSet("A", (*_ARM.slots[:2], FeatureSlot(44, "raw_mean", "rms"))),
        FeatureSet("A", (*_ARM.slots[:2], FeatureSlot(44, "usage_weighted_mean"))),
    ],
)
def test_reader_demands_exact_arm_a(feature_set: FeatureSet, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Arm A"):
        NativeCaptureReader(tmp_path, feature_set)


@pytest.mark.parametrize(
    "failure",
    ["target_revision", "decoder_index", "normalization", "row_alignment", "order", "row count"],
)
def test_even_a_resealed_incompatible_manifest_is_rejected(tmp_path: Path, failure: str) -> None:
    a = _retained(tmp_path, _payload(), record_id="a")
    b = _retained(tmp_path, _payload(), record_id="b", file="other.safetensors")
    _seal(tmp_path, b, a)
    path = tmp_path / NATIVE_CAPTURE_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if failure in {"target_revision", "row_alignment"}:
        manifest["contract"][failure] = "unknown"
    elif failure in {"decoder_index", "normalization"}:
        manifest["contract"]["slots"][2][failure] = "wrong"
    elif failure == "order":
        manifest["records"].reverse()
    else:
        manifest["records"][0]["prompt_len"] = True
    _rewrite_seal(path, manifest)
    reason = {"order": "record_id", "row count": "prompt_len"}.get(failure, "Arm A contract")
    with pytest.raises(ValueError, match=reason):
        NativeCaptureReader(tmp_path, _ARM)


def test_manifest_tamper_and_file_drift_are_detected_separately(tmp_path: Path) -> None:
    record = _retained(tmp_path, _payload())
    _seal(tmp_path, record)
    path = tmp_path / NATIVE_CAPTURE_MANIFEST
    reader = NativeCaptureReader(tmp_path, _ARM)
    assert reader.read_sample(0).record_id == record.record_id
    _retained(tmp_path, _payload() | {"hidden_states": _states() + 1})
    with pytest.raises(ValueError, match="file_sha256"):
        reader.read_sample(0)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["records"][0]["output_len"] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256"):
        NativeCaptureReader(tmp_path, _ARM)


def test_manifest_and_selected_tensor_cannot_escape_via_symlink(tmp_path: Path) -> None:
    root = tmp_path / "capture"
    record = _retained(root, _payload(), file="shard/turn.safetensors")
    _seal(root, record)
    reader = NativeCaptureReader(root, _ARM)
    (root / "shard").rename(tmp_path / "outside")
    (root / "shard").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="path"):
        reader.read_sample(0)
    path = root / NATIVE_CAPTURE_MANIFEST
    path.rename(tmp_path / "outside.json")
    path.symlink_to(tmp_path / "outside.json")
    with pytest.raises(ValueError, match="path"):
        NativeCaptureReader(root, _ARM)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("dtype", "BF16"),
        ("nonfinite", "Non-finite"),
        ("padded_terminal", "BF16"),
        ("missing_layer", "BF16"),
        ("wrong_width", "BF16"),
        ("wrong_key", "Expected just"),
        ("ids_dtype", "I64"),
        ("ids_shape", "I64"),
        ("ids_negative", "integers"),
        ("ids_shift", "token_ids_sha256"),
        ("terminal_hash", "token_ids_sha256"),
    ],
)
def test_reader_validates_selected_safetensor_against_engine_ids_and_contract(
    tmp_path: Path, failure: str, reason: str
) -> None:
    torch = pytest.importorskip("torch")
    payload = _payload()
    states, ids = payload["hidden_states"], payload["token_ids"]
    if failure == "dtype":
        payload["hidden_states"] = states.float()
    elif failure == "nonfinite":
        states[-1, 2, -1] = torch.inf
    elif failure == "padded_terminal":
        payload["hidden_states"] = torch.cat([states, states[-1:]])
    elif failure == "missing_layer":
        payload["hidden_states"] = states[:, :2].contiguous()
    elif failure == "wrong_width":
        payload["hidden_states"] = states[:, :, :-1].contiguous()
    elif failure == "wrong_key":
        payload["M45"] = payload.pop("hidden_states")
    elif failure == "ids_dtype":
        payload["token_ids"] = ids.float()
    elif failure == "ids_shape":
        payload["token_ids"] = ids.unsqueeze(0)
    elif failure == "ids_negative":
        ids[0] = -1
    elif failure == "ids_shift":
        payload["token_ids"] = torch.tensor(_FULL[1:])
    record = _retained(tmp_path, payload)
    _seal(tmp_path, record)
    if failure == "terminal_hash":
        path = tmp_path / NATIVE_CAPTURE_MANIFEST
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["records"][0].update(terminal_label=154827, stop_reason=154827)
        _rewrite_seal(path, manifest)
    with pytest.raises(ValueError, match=reason):
        NativeCaptureReader(tmp_path, _ARM).read_sample(0)
