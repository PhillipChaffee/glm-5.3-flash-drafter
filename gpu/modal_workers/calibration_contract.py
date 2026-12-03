"""Frozen identities shared by the two batch-001 calibration shards and their reader."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import UUID

from glm_flash_drafter.features import VOCAB_SIZE
from gpu.modal_workers.calibration_continuity import CONTINUITY_POLICY
from gpu.modal_workers.calibration_storage import json_write

type Json = dict[str, Any]
RELEASE = "349584e4184a6ce7c1cb4e05dcdfb7263678466550ff9feb7bf0a6060f210c7d"
GENERATION_RECIPE = "8dc00b1713341ba0ef190802cd6952614a5249c675ec59614a873326f40f16d0"
SOURCE_REVISION = "af60f3c18201652a83a93f46fcfee1b646ba3df7"
WEIGHT_EVIDENCE = "6974f46d7d3640dcf29ea755986e15e6b67cf3abd47fc6ec7a71c7bbc9fbbc17"
ASSETS = {
    "chat_template.jinja": "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4",
    # Public file digests from reference/SHA256SUMS.
    "tokenizer.json": (
        "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"  # gitleaks:allow
    ),
    "tokenizer_config.json": (
        "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc"  # gitleaks:allow
    ),
    "generation_config.json": "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
    "config.json": "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f",
    "processor_config.json": "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed",
}
CONTEXT = 40960
MAX_OUTPUT = 32768
MAX_PROMPT = CONTEXT - MAX_OUTPUT
STOPS = (154820, 154827, 154829)
MAX_CONCURRENT_FAMILIES = 16
SHARD_NAMES = ("shard-00", "shard-01")
FAMILIES_PER_SHARD = 100
PILOT_FAMILIES = 200
PILOT_TURNS = 246


ROOT_SEED = 42
TENSOR_PARALLEL = 4
BATCH_TOKENS = 16384
_UUID4_VERSION = 4


def require(valid: bool, message: str) -> None:  # noqa: FBT001 - assertion predicate
    """Reject evidence that does not meet the capture contract."""
    if not valid:
        raise ValueError(message)


def canonical(value: object) -> bytes:
    """Encode the release's compact UTF-8 JSON representation."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(data: bytes) -> str:
    """Return a lowercase SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    """Hash the entire regular file without following an alias."""
    require(
        path.resolve(strict=True) == path and path.stat().st_nlink == 1, f"Aliased file: {path}"
    )
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _unique_keys(pairs: list[tuple[str, Any]]) -> Json:
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key.")
    return result


def read_json(path: Path) -> Json:
    """Read one non-aliased JSON object, rejecting duplicate fields."""
    require(
        path.resolve(strict=True) == path and path.stat().st_nlink == 1, f"Aliased JSON: {path}"
    )
    body = json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
    require(isinstance(body, dict), f"Expected an object: {path}")
    return dict(body)


def put_json(path: Path, body: object, *, replace: bool = False) -> None:
    """Publish whole JSON at once. Immutable events may only be replayed byte-for-byte."""
    data = canonical(body) + b"\n"
    if not replace and path.exists():
        require(file_sha(path) == sha(data), f"Conflicting immutable evidence: {path}")
        return
    # One owner per shard. Rename, rather than hardlink, works on the output Volume.
    with json_write(path, len(data)):
        with NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as stage:
            stage.write(data)
            stage.flush()
            os.fsync(stage.fileno())
        Path(stage.name).replace(path)


def check_ids(ids: list[int], limit: int) -> None:
    """Verify the original, unpadded engine vocabulary IDs."""
    require(0 < len(ids) <= limit, "Token count is outside the frozen budget.")
    require(all(type(i) is int and 0 <= i < VOCAB_SIZE for i in ids), "Invalid token ID.")


def ids_sha(ids: list[int]) -> str:
    """Hash little-endian uint32 IDs using the native capture convention."""
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def capture_id(root: Path) -> str:
    """Read the single controller-owned UUID shared by both workers on this capture."""
    body = read_json(root / "calibration-run.json")
    value = UUID(body["capture_id"])
    require(
        body == {"capture_id": str(value)} and value.version == _UUID4_VERSION,
        "Invalid capture UUID4.",
    )
    return str(value)


def engine_settings() -> Json:
    """Return location-independent vLLM settings from the qualified native producer."""
    return {
        "tensor_parallel_size": TENSOR_PARALLEL,
        "dtype": "auto",
        "max_model_len": CONTEXT,
        "max_num_batched_tokens": BATCH_TOKENS,
        "max_num_seqs": MAX_CONCURRENT_FAMILIES,
        "enforce_eager": True,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.92,
        "logprobs_mode": "raw_logprobs",
        "max_logprobs": 2,
        "kernel_config": {"enable_jit_warmup": False, "enable_flashinfer_autotune": False},
        "speculative_config": {
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [43, 44, 45]}},
        },
    }


def connector_settings(spool: str) -> Json:
    """Select the native vLLM writer and its completion lock."""
    return {
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "shared_storage_path": spool,
            "use_synchronization_lock": True,
            "num_writer_threads": 4,
        },
    }


def sampling_settings() -> Json:
    """Return the frozen per-request parameters before supplying its original seed."""
    return {
        "n": 1,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 0,
        "max_tokens": MAX_OUTPUT,
        "ignore_eos": False,
        "stop_token_ids": list(STOPS),
        "logprobs": 2,
        "flat_logprobs": True,
        "detokenize": False,
        "extra_args": {"kv_transfer_params": {"include_output_tokens": True}},
    }


def capture_recipe() -> Json:
    """Identify both shards by the same native capture and generation contract."""
    return {
        "format": "batch001-calibration-native-v1",
        "release_sha256": RELEASE,
        "source_revision": SOURCE_REVISION,
        "generation_recipe_sha256": GENERATION_RECIPE,
        "image_id_sha256": "5fc431c41722d97304bf2c68b8cc4ffcfef857258e49aeab0ee14978eb3277a8",
        "vllm": "0.34.0",
        "assets": ASSETS,
        "target_revision": "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        "weight_evidence_sha256": WEIGHT_EVIDENCE,
        "engine": engine_settings(),
        "connector": connector_settings("<private spool>"),
        "sampling": sampling_settings(),
        "output_kind": "FINAL_ONLY",
        "max_concurrent_families": MAX_CONCURRENT_FAMILIES,
        "admission_policy": "rolling-frozen-family-order-after-durable-turn-v1",
        "continuity_policy": CONTINUITY_POLICY,
        "receipt_contract": "publisher-bound-markers-and-reserved-terminal-evidence-v2",
        "native_logprob_probes": "raw-first-last-first-sampled-non-top1",
        "reasoning_effort": "max",
        "clear_thinking": False,
        "split": "train",
    }


@dataclass(frozen=True)
class Turn:
    """One immutable, user-only address in the reviewed source prefix."""

    family_id: str
    source: str
    source_row: int
    user_ordinal: int
    source_message_index: int
    domain: str
    split: str
    logical_shard: int
    queue_order: int
    train_order: int
    admission_order: int
    shard_admission_order: int
    user_content: str
    user_text_sha256: str
    generation_seed: int
    offline_opening_ids: list[int] | None

    @property
    def turn_id(self) -> str:
        """Return the original logical turn ID, independent of any retry or engine ID."""
        return f"{self.family_id}:t{self.user_ordinal}"

    def address(self) -> Json:
        """Return the source lineage that every generation intent must bind."""
        return {
            "turn_id": self.turn_id,
            "source_revision": SOURCE_REVISION,
            "source_row": self.source_row,
            "source_message_index": self.source_message_index,
            "user_ordinal": self.user_ordinal,
            "user_text_sha256": self.user_text_sha256,
            "admission_order": self.admission_order,
            "queue_order": self.queue_order,
            "domain": self.domain,
            "split": self.split,
            "generation_seed": self.generation_seed,
        }
