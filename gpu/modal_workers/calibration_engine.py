"""Local vLLM 0.34 adapter for one warm TP4 native Arm A producer."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Any

from gpu.modal_workers.calibration_contract import (
    ASSETS,
    BATCH_TOKENS,
    CONTEXT,
    MAX_CONCURRENT_FAMILIES,
    STOPS,
    TENSOR_PARALLEL,
    WEIGHT_EVIDENCE,
    Json,
    capture_recipe,
    connector_settings,
    engine_settings,
    file_sha,
    read_json,
    require,
    sampling_settings,
    sha,
)
from gpu.modal_workers.calibration_journal import CaptureDeadlineError, check_time
from gpu.modal_workers.calibration_logprobs import compact_logprobs
from gpu.modal_workers.fixed_clock_core import CorePause, FixedClockCore

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from gpu.modal_workers.calibration_contract import Turn
    from gpu.modal_workers.calibration_history import Prompt

_MOUNT_TEMPLATE = "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5"
_INDEX = "3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05"
_WEIGHT_SHARDS = 62


@dataclass(frozen=True)
class Request:
    """One verified source turn, its rendered prompt and its separate attempt directory."""

    turn: Turn
    prompt: Prompt
    path: Path


@dataclass(frozen=True)
class Completion:
    """The original finished engine result and the completed connector spool path."""

    request_id: str
    prompt_ids: list[int]
    output_ids: list[int]
    finish: str
    stop: int | str | None
    connector: Path | None
    native_logprobs: list[Json] = field(default_factory=list)


def _mounted_weight_file(root: Path, name: str) -> Path:
    """Allow inode aliases on the read-only target, confined to its resolved directory."""
    path = (root / name).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), f"Invalid mounted target file: {name}")
    return path


def _verify_weights(weights: Path, assets: Path) -> None:
    path = assets / "target-weight-metadata.json"
    require(file_sha(path) == WEIGHT_EVIDENCE, "Wrong weight metadata receipt.")
    evidence = read_json(path)
    require(
        evidence["model_pin"] == capture_recipe()["target_revision"]
        and evidence["matches"] == len(evidence["shards"]) == _WEIGHT_SHARDS,
        "Wrong weight revision.",
    )
    root = weights.resolve(strict=True)
    for name, digest in {
        **ASSETS,
        "chat_template.jinja": _MOUNT_TEMPLATE,
        "model.safetensors.index.json": _INDEX,
    }.items():
        with _mounted_weight_file(root, name).open("rb") as source:
            require(
                hashlib.file_digest(source, "sha256").hexdigest() == digest,
                f"Wrong mounted target asset: {name}",
            )
    for row in evidence["shards"]:
        name = Path(row["weight_key"]).name
        meta = _mounted_weight_file(
            root, f".cache/huggingface/download/{name}.metadata"
        ).read_bytes()
        require(
            _mounted_weight_file(root, name).stat().st_size == row["declared_weight_bytes"]
            and sha(meta) == row["download_sidecar_sha256"]
            and meta.decode("utf-8").splitlines()[1] == row["pin_lfs_sha256"],
            f"Wrong pinned target weight shard: {name}",
        )


def _runtime(llm: Any) -> None:  # noqa: ANN401 - vLLM is absent from the bootstrap environment
    cfg = llm.llm_engine.vllm_config
    model, spec = cfg.model_config, cfg.speculative_config
    require(
        list(spec.draft_model_config.hf_config.eagle_aux_hidden_state_layer_ids) == [43, 44, 45]
        and spec.method == "extract_hidden_states"
        and model.hf_config.model_type == "glm5_next",
        "Wrong target model or Arm A boundaries.",
    )
    require(
        cfg.parallel_config.tensor_parallel_size == TENSOR_PARALLEL
        and cfg.parallel_config.pipeline_parallel_size == 1
        and model.enforce_eager
        and model.max_model_len == CONTEXT
        and model.logprobs_mode == "raw_logprobs"
        and cfg.scheduler_config.max_num_batched_tokens == BATCH_TOKENS
        and cfg.scheduler_config.max_num_seqs == MAX_CONCURRENT_FAMILIES
        and not cfg.cache_config.enable_prefix_caching,
        "Resolved vLLM engine differs from native qualification.",
    )
    require(
        sha(llm.chat_template.encode()) == ASSETS["chat_template.jinja"]
        and llm.get_tokenizer().eos_token_id == STOPS[0],
        "Engine tokenizer or template differs.",
    )


def _ready_connector(raw_path: str, spool: Path, deadline: float) -> Path:
    path = Path(raw_path)
    require(
        path.parent == spool and path.suffix == ".safetensors" and not path.is_symlink(),
        "Untrusted connector path.",
    )
    lock = Path(str(path) + ".lock")
    require(not lock.is_symlink(), "Untrusted connector lock.")
    with lock.open("rb") as handle:
        while True:
            check_time(deadline)
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.05)
        require(path.is_file() and path.stat().st_nlink == 1, "Missing finished connector.")
    return path


class NativeEngine:
    """Adapter for local engine IDs, completed tensor writes and deterministic sampling."""

    def __init__(self, llm: Any, spool: Path) -> None:  # noqa: ANN401
        """Bind to a single engine instance and its private connector spool."""
        self.llm = llm
        self.spool = spool
        self.clock_core: FixedClockCore | None = None
        self.deferred_finals: list[Any] = []

    def enqueue(self, batch: list[Request]) -> list[tuple[str, str]]:
        """Return the live internal/external request-ID pair for each submitted prompt."""
        sampling = import_module("vllm").SamplingParams
        kind = import_module("vllm.sampling_params").RequestOutputKind.FINAL_ONLY
        internal = self.llm.enqueue(
            prompts=[{"prompt_token_ids": r.prompt.ids} for r in batch],
            sampling_params=[
                sampling(**sampling_settings(), seed=r.turn.generation_seed, output_kind=kind)
                for r in batch
            ],
            use_tqdm=False,
        )
        states = self.llm.llm_engine.output_processor.request_states
        return [(i, states[i].external_req_id) for i in internal]

    def next_completions(self, deadline: float, progress: Callable[[], None]) -> list[Completion]:
        """Return one engine step's finished requests without waiting for slower peers."""
        engine = self.llm.llm_engine
        while engine.has_unfinished_requests():
            check_time(deadline)
            outputs = self.clock_core.step(deadline) if self.clock_core else engine.step()
            if outputs:
                try:
                    return [self._completion(output, deadline) for output in outputs]
                except CaptureDeadlineError as exc:
                    if self.clock_core:
                        self.deferred_finals = outputs
                        raise
                    # vLLM already returned finals. These aren't live requests at a clock cutoff.
                    msg = "Finished engine result has unconfirmed connector bytes at the deadline."
                    raise RuntimeError(msg) from exc
            progress()
        msg = "Engine drained without all enqueued results."
        raise RuntimeError(msg)

    def _completion(self, output: Any, deadline: float) -> Completion:  # noqa: ANN401
        require(
            output.finished and len(output.outputs) == 1 and output.outputs[0].index == 0,
            "Expected exactly one final sample.",
        )
        result = output.outputs[0]
        path = None
        if output.kv_transfer_params and output.kv_transfer_params.get("hidden_states_path"):
            path = _ready_connector(
                output.kv_transfer_params["hidden_states_path"], self.spool, deadline
            )
        require(
            result.finish_reason != "stop" or path is not None, "Stopped result has no connector."
        )
        prompt = list(output.prompt_token_ids)
        ids = list(result.token_ids)
        probes = (
            compact_logprobs(result.logprobs, ids, len(prompt))
            if result.finish_reason == "stop"
            else []
        )
        return Completion(
            output.request_id,
            prompt,
            ids,
            result.finish_reason,
            result.stop_reason,
            path,
            probes,
        )

    def cleanup(self, path: Path) -> None:
        """Release a connector only after its retained or rejected outcome is durable."""
        connector = import_module(
            "vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector"
        )
        connector.cleanup_hidden_states(str(path))

    def abort(self, internal: list[str]) -> None:
        """Abort only outstanding requests that the engine still owns."""
        live = self.llm.llm_engine.output_processor.request_states
        ids = [i for i in internal if i in live]
        if ids:
            self.llm.llm_engine.abort_request(ids, internal=True)

    def begin_fixed_clock_window(self, deadline: float) -> None:
        """Bind a supported core before first enqueue, or resume its verified pause."""
        if self.clock_core is None:
            self.clock_core = FixedClockCore(self.llm.llm_engine)
        self.clock_core.resume(deadline)

    def freeze_fixed_clock_window(
        self, expected: dict[str, str], deadline: float
    ) -> list[Completion]:
        """Return completed replies with the producer frozen, including deferred spools."""
        if self.clock_core is None:
            msg = "Unbound fixed-clock engine."
            raise ValueError(msg)
        deferred = {out.request_id for out in self.deferred_finals}
        require(
            len(deferred) == len(self.deferred_finals) and deferred <= set(expected.values()),
            "Duplicate or foreign deferred final.",
        )
        outputs = self.clock_core.freeze(
            {i: e for i, e in expected.items() if e not in deferred}, deadline
        )
        results = [self._completion(out, deadline) for out in [*self.deferred_finals, *outputs]]
        self.deferred_finals.clear()
        return results

    def abort_frozen_window(self, expected: dict[str, str], deadline: float) -> CorePause:
        """Return exact core ABORT identities after all pre-freeze finals have been retained."""
        if self.clock_core is None:
            msg = "Unbound fixed-clock engine."
            raise ValueError(msg)
        return self.clock_core.abort_frozen(expected, deadline)

    def progress(self) -> Json:
        """Snapshot actual decoded token counts and spool bytes without waiting on a writer."""
        states = self.llm.llm_engine.output_processor.request_states.values()
        tokens = {s.external_req_id: s.detokenizer.num_output_tokens() for s in states}
        return {
            "decoded_tokens": tokens,
            "spool_bytes": sum(p.stat().st_size for p in self.spool.glob("*.safetensors")),
        }


@contextmanager
def open_engine(weights: Path, assets: Path) -> Iterator[NativeEngine]:
    """Validate the mounted weights and open one qualified warm engine for this invocation."""
    require(
        all(
            os.environ.get(k) == v
            for k, v in {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "VLLM_DEEP_GEMM_WARMUP": "skip",
            }.items()
        ),
        "Set the qualified offline and GPU warmup environment before worker startup.",
    )
    _verify_weights(weights, assets)
    torch, vllm = import_module("torch"), import_module("vllm")
    tool = shutil.which("nvidia-smi")
    if tool is None:
        msg = "Expected nvidia-smi on the qualified runtime."
        raise ValueError(msg)
    devices = subprocess.check_output(  # noqa: S603 - fixed local query, no shell or user arguments
        [tool, "--query-gpu=name,uuid", "--format=csv,noheader"], text=True, timeout=5
    ).splitlines()
    require(
        vllm.__version__ == "0.34.0"
        and len(set(devices)) == len(devices) == TENSOR_PARALLEL
        and all("H200" in name for name in devices),
        "Expected vLLM 0.34.0 and four H200s.",
    )
    torch.set_num_threads(2)
    spool = Path(mkdtemp(prefix="native-calibration-")).resolve()
    try:
        llm = vllm.LLM(
            model=str(weights),
            tokenizer=str(assets),
            chat_template=str(assets / "chat_template.jinja"),
            kv_transfer_config=connector_settings(str(spool)),
            **engine_settings(),
        )
        try:
            _runtime(llm)
            yield NativeEngine(llm, spool)
        finally:
            llm.llm_engine.engine_core.shutdown()
    except BaseException:
        logging.getLogger(__name__).exception("Unconfirmed original connector spool: %s", spool)
        raise
    else:
        shutil.rmtree(spool)
