"""Seal and read native Arm A connector files without adding a terminal hidden state.

``native-arm-a-v1`` stores one header and one record per naturally stopped request.
Record order is ascending Unicode ``record_id``; its zero-based position is the
global sample index across splits. ``manifest_sha256`` hashes the UTF-8 JSON of
all other fields with sorted keys, ASCII escapes, and separators ``(",", ":")``.
``token_ids_sha256`` hashes consecutive little-endian uint32 engine token IDs,
prompt first and terminal included. ``file_sha256`` hashes the whole safetensor.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from glm_flash_drafter.features import CANONICAL_ARMS, HIDDEN_SIZE, VOCAB_SIZE
from glm_flash_drafter.regeneration import GLM_STOP_TOKEN_IDS, build_current_turn_loss_mask

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from io import BufferedReader

    from torch import Tensor

    from glm_flash_drafter.features import FeatureSet

NATIVE_CAPTURE_MANIFEST = "native-capture.json"
_FORMAT = "native-arm-a-v1"
_ARM = CANONICAL_ARMS["A"]
_SPLITS = ("train", "val", "test")
_PRIMARY_EOS_TOKEN_ID = 154820  # <|endoftext|> in the pinned tokenizer
_CONTRACT = {
    "target_model": "zai-org/GLM-5.3-Flash",
    "target_revision": "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
    "slots": [
        {
            "slot_id": slot.slot_id,
            "decoder_index": slot.decoder_index,
            "boundary_index": slot.boundary_index,
            "stream_mode": slot.stream_mode,
            "normalization": slot.normalization,
        }
        for slot in _ARM.slots
    ],
    "reduction": "unweighted mean of four completed decoder output streams before final RMSNorm",
    "hidden_size": HIDDEN_SIZE,
    "hidden_dtype": "BF16",
    "token_ids_dtype": "I64",
    "row_alignment": "row j describes token j and predicts token j+1; no terminal input row",
    "teacher_slot_id": "M45",
}
_FINITE_CHECK_ROWS = 512


def _check_sha256(value: object, field: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        message = f"{field} must be a lowercase SHA-256 hex digest."
        raise ValueError(message)


def _check_file_name(file: str) -> None:
    path = Path(file)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != file
        or "\\" in file
        or "\x00" in file
        or path.suffix != ".safetensors"
    ):
        message = f"Expected a canonical root-relative safetensor path, got {file!r}."
        raise ValueError(message)


def _root_file(root: Path, name: str) -> Path:
    # Reject symlinks, even within the root: two records must not alias one connector file.
    path = root / name
    if not path.is_file() or path.resolve() != path:
        message = f"Expected a regular file at capture path {path!s} without symlinks."
        raise ValueError(message)
    return path


def _check_stop(finish_reason: str, stop_reason: int | str | None, terminal_label: int) -> None:
    if finish_reason != "stop":
        message = "A naturally stopped native capture requires finish_reason='stop'."
        raise ValueError(message)
    if type(terminal_label) is not int or terminal_label not in GLM_STOP_TOKEN_IDS:
        message = f"Expected a target stop token as terminal_label, got {terminal_label!r}."
        raise ValueError(message)
    # vLLM v0.34 leaves stop_reason unset for tokenizer EOS; explicit stop IDs report the ID.
    if stop_reason is None and terminal_label == _PRIMARY_EOS_TOKEN_ID:
        return
    if type(stop_reason) is not int or stop_reason != terminal_label:
        message = f"Invalid terminal_label {terminal_label!r} or stop_reason {stop_reason!r}."
        raise ValueError(message)


def _token_ids_sha256(token_ids: Sequence[int]) -> str:
    if any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in token_ids):
        message = f"Engine token IDs must be integers in [0, {VOCAB_SIZE})."
        raise ValueError(message)
    return hashlib.sha256(struct.pack(f"<{len(token_ids)}I", *token_ids)).hexdigest()


def _check_no_early_stop(output_ids: Sequence[int]) -> None:
    if not GLM_STOP_TOKEN_IDS.isdisjoint(output_ids):
        message = "The completion contains a stop ID before its terminal label."
        raise ValueError(message)


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeCaptureRecord:
    """Manifest evidence for one engine completion and its retained connector file."""

    record_id: str
    family: str
    split: str
    domain: str
    file: str
    file_sha256: str
    prompt_len: int
    output_len: int
    terminal_label: int
    finish_reason: str
    stop_reason: int | str | None
    token_ids_sha256: str

    def __post_init__(self) -> None:
        """Reject incomplete or incompatible records at both producer and reader boundaries."""
        for value in (self.record_id, self.family, self.domain, self.file):
            if not isinstance(value, str) or not value.strip():
                message = "record_id, family, domain and file must be nonempty strings."
                raise ValueError(message)
        if self.split not in _SPLITS:
            message = f"Unknown native capture split {self.split!r}."
            raise ValueError(message)
        for length in (self.prompt_len, self.output_len):
            if type(length) is not int or length < 1:
                message = "prompt_len and output_len must both be positive integers."
                raise ValueError(message)
        _check_file_name(self.file)
        _check_sha256(self.file_sha256, "file_sha256")
        _check_sha256(self.token_ids_sha256, "token_ids_sha256")
        _check_stop(self.finish_reason, self.stop_reason, self.terminal_label)


def build_native_capture_record(  # noqa: PLR0913 - one original engine response + retained file
    *,
    record_id: str,
    family: str,
    split: str,
    domain: str,
    file: str,
    file_sha256: str,
    prompt_token_ids: Sequence[int],
    output_token_ids: Sequence[int],
    finish_reason: str,
    stop_reason: int | str | None,
) -> NativeCaptureRecord:
    """Bind a retained file to the original unpadded engine IDs and unmodified stop evidence."""
    if not prompt_token_ids or not output_token_ids:
        message = "Both original engine prompt and output token IDs are required."
        raise ValueError(message)
    digest = _token_ids_sha256((*prompt_token_ids, *output_token_ids))
    _check_no_early_stop(output_token_ids[:-1])
    return NativeCaptureRecord(
        record_id=record_id,
        family=family,
        split=split,
        domain=domain,
        file=file,
        file_sha256=file_sha256,
        prompt_len=len(prompt_token_ids),
        output_len=len(output_token_ids),
        terminal_label=output_token_ids[-1],
        finish_reason=finish_reason,
        stop_reason=stop_reason,
        token_ids_sha256=digest,
    )


def _validate_records(records: tuple[NativeCaptureRecord, ...]) -> None:
    if not records:
        message = "Cannot seal or read an empty native capture."
        raise ValueError(message)
    ids = [record.record_id for record in records]
    if ids != sorted(set(ids)):
        message = "Native capture record_id entries must be unique and in sorted order."
        raise ValueError(message)
    files: set[str] = set()
    family_splits: dict[str, str] = {}
    for record in records:
        if record.file in files:
            message = f"Duplicate native capture file {record.file!r}."
            raise ValueError(message)
        files.add(record.file)
        if family_splits.setdefault(record.family, record.split) != record.split:
            message = f"Inconsistent family split for {record.family!r}."
            raise ValueError(message)


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _manifest_digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(body)).hexdigest()


def _check_file_sha256(source: BufferedReader, record: NativeCaptureRecord) -> None:
    if os.fstat(source.fileno()).st_nlink != 1:
        message = f"Native capture file {record.file!r} must not alias another file path."
        raise ValueError(message)
    if hashlib.file_digest(source, "sha256").hexdigest() != record.file_sha256:
        message = f"file_sha256 mismatch for {record.record_id!r}: {record.file!r}."
        raise ValueError(message)


def seal_native_capture(
    root_dir: Path, records: Iterable[NativeCaptureRecord], *, capture_recipe_sha256: str
) -> str:
    """Check retained file digests and publish native-capture.json once, returning its identity.

    Pass only records from the same capture recipe. The caller obtains its SHA-256
    from the exact recipe used. A sealed root cannot be overwritten.
    """
    root = root_dir.resolve(strict=True)
    retained = tuple(records)
    body = _native_manifest_body(retained, capture_recipe_sha256)
    for record in retained:
        with _root_file(root, record.file).open("rb") as source:
            _check_file_sha256(source, record)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root) as staged:
        digest = _manifest_digest(body)
        json.dump({**body, "manifest_sha256": digest}, staged, indent=2, sort_keys=True)
        staged.write("\n")
        staged.flush()
        os.link(staged.name, root / NATIVE_CAPTURE_MANIFEST)
    return digest


def _native_manifest_body(
    records: Iterable[NativeCaptureRecord], capture_recipe_sha256: str
) -> dict[str, Any]:
    _check_sha256(capture_recipe_sha256, "capture_recipe_sha256")
    ordered = tuple(sorted(records, key=lambda r: r.record_id))
    _validate_records(ordered)
    return {
        "format": _FORMAT,
        "contract": _CONTRACT,
        "capture_recipe_sha256": capture_recipe_sha256,
        "records": [asdict(r) for r in ordered],
    }


def native_manifest_sha256(
    records: Iterable[NativeCaptureRecord], capture_recipe_sha256: str
) -> str:
    """Return the canonical seal digest without publishing a partial manifest."""
    return _manifest_digest(_native_manifest_body(records, capture_recipe_sha256))


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        message = "Duplicate JSON field in native capture manifest."
        raise ValueError(message)
    return result


def _read_manifest(root: Path) -> tuple[str, tuple[NativeCaptureRecord, ...]]:
    path = _root_file(root, NATIVE_CAPTURE_MANIFEST)
    with path.open(encoding="utf-8") as source:
        body = json.load(source, object_pairs_hook=_unique_keys)
    keys = {"format", "contract", "records", "capture_recipe_sha256", "manifest_sha256"}
    if not isinstance(body, dict) or body.keys() != keys or body["format"] != _FORMAT:
        message = f"Expected a sealed {_FORMAT} manifest in {path}."
        raise ValueError(message)
    digest = body.pop("manifest_sha256")
    _check_sha256(digest, "manifest_sha256")
    if _manifest_digest(body) != digest:
        message = f"manifest_sha256 mismatch for {path}."
        raise ValueError(message)
    _check_sha256(body["capture_recipe_sha256"], "capture_recipe_sha256")
    if _canonical_json(body["contract"]) != _canonical_json(_CONTRACT):
        message = "Native Arm A contract differs from the pinned target, slots or row alignment."
        raise ValueError(message)
    rows = body["records"]
    record_keys = {field.name for field in fields(NativeCaptureRecord)}
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or row.keys() != record_keys for row in rows
    ):
        message = "Invalid native capture records or record fields."
        raise ValueError(message)
    records = tuple(NativeCaptureRecord(**row) for row in rows)
    _validate_records(records)
    return digest, records


@dataclass(frozen=True, slots=True, eq=False)
class NativeCaptureSample:
    """One stopped turn. Hidden row j describes token j; column 2 is the raw M45 teacher."""

    sample_index: int
    record_id: str
    family: str
    split: str
    domain: str
    token_ids: tuple[int, ...]
    loss_mask: tuple[int, ...]
    hidden_states: Tensor


def _read_token_ids(ids: Tensor, record: NativeCaptureRecord) -> tuple[int, ...]:
    import torch  # noqa: PLC0415 - bootstrap does not install PyTorch

    rows = record.prompt_len + record.output_len - 1
    if ids.dtype != torch.int64 or tuple(ids.shape) != (rows,):
        message = f"Expected token_ids I64 [{rows}] for {record.record_id!r}."
        raise ValueError(message)
    token_ids = (*ids.tolist(), record.terminal_label)
    if _token_ids_sha256(token_ids) != record.token_ids_sha256:
        message = f"token_ids_sha256 mismatch with full engine IDs for {record.record_id!r}."
        raise ValueError(message)
    _check_no_early_stop(token_ids[record.prompt_len : -1])
    return token_ids


def _validate_hidden_states(states: Tensor, record: NativeCaptureRecord) -> None:
    import torch  # noqa: PLC0415 - bootstrap does not install PyTorch

    shape = (record.prompt_len + record.output_len - 1, len(_ARM.slots), HIDDEN_SIZE)
    if states.dtype != torch.bfloat16 or tuple(states.shape) != shape:
        message = f"Expected hidden_states BF16 {shape} for {record.record_id!r}."
        raise ValueError(message)
    if not all(torch.isfinite(chunk).all().item() for chunk in states.split(_FINITE_CHECK_ROWS)):
        message = f"Non-finite native hidden_states for {record.record_id!r}."
        raise ValueError(message)


def _read_tensors(root: Path, record: NativeCaptureRecord) -> tuple[tuple[int, ...], Tensor]:
    from safetensors import safe_open  # noqa: PLC0415 - needed only for a selected sample

    with _root_file(root, record.file).open("rb") as source:
        _check_file_sha256(source, record)
        # Map the same open file we hashed, even if the named file is replaced between calls.
        with safe_open(f"/dev/fd/{source.fileno()}", framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"token_ids", "hidden_states"}:
                message = f"Expected just token_ids and hidden_states in {record.file!r}."
                raise ValueError(message)
            token_ids = _read_token_ids(handle.get_tensor("token_ids"), record)
            states = handle.get_tensor("hidden_states")
            _validate_hidden_states(states, record)
    return token_ids, states


class NativeCaptureReader:
    """Read selected native Arm A samples in stable global order from a sealed capture."""

    def __init__(self, root_dir: Path, feature_set: FeatureSet) -> None:
        """Validate the manifest without opening or statting any record file."""
        if feature_set != _ARM:
            message = "Native capture supports only canonical raw Arm A (M43, M44, M45)."
            raise ValueError(message)
        self._root = root_dir.resolve(strict=True)
        self._digest, self._records = _read_manifest(self._root)
        self._closed = False

    @property
    def manifest_sha256(self) -> str:
        """Return the verified digest of the capture contract, recipe and ordered records."""
        return self._digest

    def read_sample(self, index: int) -> NativeCaptureSample:
        """Verify one retained file and expose its CPU BF16 hidden states directly."""
        if self._closed:
            message = "Native capture reader is closed."
            raise ValueError(message)
        if type(index) is not int or not 0 <= index < len(self._records):
            message = f"Invalid global native capture sample index {index!r}."
            raise IndexError(message)
        record = self._records[index]
        return read_native_sample(self._root, record, index)

    def iter_split(
        self, split: str, start_index: int = 0
    ) -> Iterator[tuple[int, NativeCaptureSample]]:
        """Yield matching samples at or after an inclusive global cursor; skip other files."""
        if split not in _SPLITS:
            message = f"Unknown native capture split {split!r}."
            raise ValueError(message)
        if type(start_index) is not int or not 0 <= start_index <= len(self._records):
            message = f"Invalid global native capture start_index {start_index!r}."
            raise IndexError(message)
        for index in range(start_index, len(self._records)):
            if self._records[index].split == split:
                yield index, self.read_sample(index)

    def close(self) -> None:
        """Close the reader; tensors already returned retain their own backing storage."""
        self._closed = True


def read_native_sample(root: Path, record: NativeCaptureRecord, index: int) -> NativeCaptureSample:
    """Reopen one record with the trainer's original row alignment and current-reply mask."""
    token_ids, hidden_states = _read_tensors(root, record)
    return NativeCaptureSample(
        sample_index=index,
        record_id=record.record_id,
        family=record.family,
        split=record.split,
        domain=record.domain,
        token_ids=token_ids,
        loss_mask=build_current_turn_loss_mask(record.prompt_len, record.output_len),
        hidden_states=hidden_states,
    )
