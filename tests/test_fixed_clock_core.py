"""Replay CUT-01 with distinct scheduler, frontend, core output FIFO and connector spool."""

from __future__ import annotations

import ast
import enum
import functools
import inspect
import logging
import os
import queue
import sys
import time
from collections import defaultdict
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast, get_args
from uuid import uuid4

import pytest
from test_calibration_capture import Engine
from test_fixed_clock_wave import Trial

from gpu.modal_workers import fixed_clock_wave as wave
from gpu.modal_workers.calibration_contract import file_sha, put_json, read_json
from gpu.modal_workers.calibration_engine import Completion, NativeEngine
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS
from gpu.modal_workers.fixed_clock_core import FixedClockCore
from gpu.modal_workers.fixed_clock_inputs import load_fixed_clock_source

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from gpu.modal_workers.calibration_engine import Request

_SOURCE = {
    "v1/core/sched/scheduler.py": (
        "8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41"
    ),
    "v1/engine/__init__.py": "958530bb501c9482d6bde820075e22d3ef59985abb307b13b946a05bce83cc71",
    "v1/engine/core.py": "246bfaa944c6229aa5c75a66a0cfa94152014cfc1cb696a61e4bdbb1f5ac5bae",
    "v1/engine/core_client.py": "b6307a6302935d9ccd72c0faa5ec1fa88ab2112a2166de8a97238a6661bf73e6",
    "v1/engine/llm_engine.py": "a9bf10428284abc81feb8dea3cc2b6b62d0cc21a28ac14b9ee10c0961db9a12d",
    "v1/engine/output_processor.py": (
        "156b4a0c91a2f589c7d98b22e590f0795a481084fbfd8173375fa092304a6b89"
    ),
    "v1/request.py": "8f98093de8e61138a444ab3dfdb1a1cc77bced2d11363cf144a054fdae89c204",
}


class Raw(SimpleNamespace):
    def __init__(
        self,
        request_id: str,
        new_token_ids: list[int],
        *,
        finish_reason: object,
        error: object = None,
    ) -> None:
        super().__init__(
            request_id=request_id,
            new_token_ids=new_token_ids,
            finish_reason=finish_reason,
            finished=finish_reason is not None,
            error=error,
            pooling_output=None,
            stop_reason=None,
            kv_transfer_params=None,
            ec_transfer_params=None,
            routed_experts=None,
            spec_decode_metrics=None,
            new_sampling_mask=None,
        )


class Packet(SimpleNamespace):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(
            engine_index=0,
            wave_complete=None,
            scheduler_stats=None,
            weight_version=None,
            timestamp=time.monotonic(),
            **kwargs,
        )


def _pinned_trees() -> dict[str, list[ast.stmt]]:
    name = os.environ.get("GLM_VLLM_034_SOURCE")
    if not name:
        pytest.skip("Set GLM_VLLM_034_SOURCE to the local pinned vllm source package.")
    root = Path(name).resolve(strict=True)
    trees = {}
    for path, digest in _SOURCE.items():
        assert file_sha(root / path) == digest
        trees[path] = ast.parse((root / path).read_text(encoding="utf-8")).body
    return trees


@pytest.fixture(scope="module")
def pinned() -> SimpleNamespace:
    trees = _pinned_trees()
    env: dict[str, Any] = {
        "enum": enum,
        "dataclass": dataclass,
        "Future": Future,
        "Any": Any,
        "get_args": get_args,
        "defaultdict": defaultdict,
        "partial": functools.partial,
        "PauseMode": Literal["abort", "keep", "wait"],
        "PauseState": SimpleNamespace(PAUSED_ALL="keep", PAUSED_NEW="abort"),
        "FINISH_REASON_STRINGS": ("stop", "length", "abort", "error", "repetition"),
        "record_function_or_nullcontext": lambda _: nullcontext(),
        "EngineCoreOutput": Raw,
        "EngineCoreOutputs": Packet,
        "RequestOutputKind": SimpleNamespace(FINAL_ONLY="final", DELTA="delta"),
        "CompletionOutput": SimpleNamespace,
        "RequestOutput": SimpleNamespace,
        "PoolingOutput": bytes,
        "cast": cast,
        "remove_all": lambda rows, removing: [r for r in rows if r not in removing],
        "logger": logging.getLogger(__name__),
        "UtilityResult": lambda v: SimpleNamespace(result=v),
        "UtilityOutput": lambda uid: SimpleNamespace(call_id=uid, failure_message=None),
        "signature": inspect.signature,
        "isclass": inspect.isclass,
        "msgspec": SimpleNamespace(Struct=SimpleNamespace),
    }

    def load(path: str, cls: str, method: str | None = None) -> None:
        target = next(n for n in trees[path] if getattr(n, "name", None) == cls)
        if method:
            assert isinstance(target, ast.ClassDef)
            target = next(n for n in target.body if getattr(n, "name", None) == method)
        exec(compile(ast.Module(body=[target], type_ignores=[]), path, "exec"), env)  # noqa: S102 - locally hash-pinned test sources

    load("v1/request.py", "RequestStatus")
    load("v1/engine/__init__.py", "FinishReason")
    load("v1/engine/__init__.py", "EngineCoreRequestType")
    load("v1/engine/output_processor.py", "OutputProcessorOutput")
    for method in ("process_outputs", "_finish_request"):
        load("v1/engine/output_processor.py", "OutputProcessor", method)
    for method in ("make_request_output", "_new_completion_output", "_new_request_output"):
        load("v1/engine/output_processor.py", "RequestState", method)
    for method in (
        "pause_scheduler",
        "_send_abort_outputs",
        "_send_abort_outputs_to_client",
        "_send_finish_outputs_to_client",
        "_invoke_utility_method",
        "_notify_idle_state_callbacks",
        "_handle_client_request",
        "_convert_msgspec_args",
    ):
        load("v1/engine/core.py", "EngineCoreProc", method)
    env["EngineCoreProc"] = SimpleNamespace(_invoke_utility_method=env["_invoke_utility_method"])
    load("v1/engine/core_client.py", "SyncMPClient", "get_output")
    load("v1/engine/core_client.py", "SyncMPClient", "_send_input")
    load("v1/engine/core_client.py", "_process_utility_output")
    load("v1/engine/llm_engine.py", "LLMEngine", "step")
    load("v1/core/sched/scheduler.py", "Scheduler", "finish_requests")
    env.pop("__builtins__", None)
    return SimpleNamespace(**env)


@dataclass(eq=False)
class Scheduled:
    request_id: str
    status: Any
    client_index: int = 0

    def is_finished(self) -> bool:
        return bool(self.status.is_finished(self.status))


def _ignore(*_args: object, **_kwargs: object) -> None:
    pass


class Client(SimpleNamespace):
    pass


def _install_client(monkeypatch: pytest.MonkeyPatch, wire_type: object) -> None:
    vllm = ModuleType("vllm")
    vars(vllm).update(__version__="0.34.0")
    module = ModuleType("vllm.v1.engine.core_client")
    vars(module).update(SyncMPClient=Client, EngineCoreRequestType=wire_type)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, module.__name__, module)


class Rig:
    def __init__(
        self, p: SimpleNamespace, clock: list[float], spool: Path, renderer: Renderer
    ) -> None:
        self.p, self.clock = p, clock
        self.gpu = Engine(spool, renderer)
        self.fs = SimpleNamespace(
            request_states={},
            external_req_ids={},
            tracing_enabled=False,
            _update_stats_from_finished=_ignore,
            _update_stats_from_output=_ignore,
            _update_admission_stats=_ignore,
            update_scheduler_stats=_ignore,
        )
        self.fs.process_outputs = MethodType(p.process_outputs, self.fs)
        self.fs._finish_request = MethodType(p._finish_request, self.fs)
        self.sched = SimpleNamespace(
            requests={}, running=[], set_pause_state=self.set_pause, _free_request=_ignore
        )
        self.sched.finish_requests = self.finish_requests
        self.core = SimpleNamespace(
            scheduler=self.sched,
            output_queue=queue.Queue(),
            _idle_state_callbacks=[],
            _pause_complete=lambda: False,
            _finish_pause=self.device_synced,
            _reject_utility_in_shutdown=lambda *_: False,
            _convert_msgspec_args=p._convert_msgspec_args,
            _invoke_utility_method=p._invoke_utility_method,
            resume_scheduler=lambda: self.set_pause("unpaused"),
        )
        for method in (
            "pause_scheduler",
            "_send_abort_outputs",
            "_send_abort_outputs_to_client",
            "_send_finish_outputs_to_client",
            "_notify_idle_state_callbacks",
            "_handle_client_request",
        ):
            setattr(self.core, method, MethodType(getattr(p, method), self.core))
        self.client = Client(
            outputs_queue=queue.Queue(),
            input_socket=SimpleNamespace(sndtimeo=-1, send_multipart=self.transport),
            is_dp=False,
            engine_ranks_managed=[0],
            utility_results={},
            ensure_alive=_ignore,
            core_engine=b"\x00\x00",
            encoder=SimpleNamespace(encode=lambda r: [r]),
            abort_requests=self.no_front_abort,
        )
        self.client._send_input = MethodType(p._send_input, self.client)
        self.client.get_output = self.get_output
        self.front = SimpleNamespace(
            engine_core=self.client,
            output_processor=self.fs,
            has_unfinished_requests=lambda: bool(self.fs.request_states),
            dp_group=None,
            should_execute_dummy_batch=False,
            log_stats=False,
            renderer=SimpleNamespace(mm_processor_cache=None),
            logger_manager=None,
        )
        self.front.step = MethodType(p.step, self.front)
        self.adapter = NativeEngine(SimpleNamespace(llm_engine=self.front), spool)
        self.results: dict[str, Completion] = {}
        self.ready_sha: dict[str, str] = {}
        self.admissions: list[list[str]] = []
        self.methods: list[tuple[str, tuple[object, ...]]] = []
        self.core_aborted: set[str] = set()
        self.state = "unpaused"
        self.damage = ""
        self.generation_cutoff = 0.0
        self.queued_at: dict[str, float] = {}

    def finish_requests(self, ids: list[str] | None, status: object) -> list[Scheduled]:
        cancelled: list[Scheduled] = self.p.finish_requests(self.sched, ids, status)
        self.core_aborted.update(r.request_id for r in cancelled)
        return cancelled

    def get_output(self) -> Packet:
        packet: Packet = self.p.get_output(self.client)
        if not packet.outputs:
            self.clock[0] = self.generation_cutoff - 1
        elif self.damage == "deferred" and self.state == "unpaused" and packet.outputs[0].finished:
            self.clock[0] = self.generation_cutoff
        return packet

    def set_pause(self, state: str) -> None:
        self.state = state

    def device_synced(self, clear: bool, reset: bool) -> None:
        assert clear is False

    def no_front_abort(self, ids: list[str]) -> None:
        assert ids == []

    def transport(
        self, frames: tuple[bytes, bytes, tuple[int, int, str, tuple[object, ...]]], *, copy: bool
    ) -> None:
        identity, kind, request = frames
        client, call_id, name, args = request
        assert call_id in self.client.utility_results
        assert client == 0
        assert identity == self.client.core_engine
        assert copy is False
        assert kind == self.p.EngineCoreRequestType.UTILITY.value
        assert self.client.input_socket.sndtimeo == 0
        self.methods.append((name, args))
        self.core._handle_client_request(self.p.EngineCoreRequestType(kind), request)
        self.core._notify_idle_state_callbacks()
        while not self.core.output_queue.empty():
            _, msg = self.core.output_queue.get_nowait()
            if hasattr(msg, "utility_output"):
                self.p._process_utility_output(msg.utility_output, self.client.utility_results)
            else:
                if (
                    self.damage == "missing_abort"
                    and msg.outputs[0].finish_reason == self.p.FinishReason.ABORT
                ):
                    msg.outputs.pop()
                self.client.outputs_queue.put(msg)
        if self.damage == "late_ack" and args == ("abort", False):
            self.clock[0] += 5000

    def _frontend_state(self, req: Request, internal: str, external: str) -> SimpleNamespace:
        tokens: list[int] = []
        logs: list[dict[int, SimpleNamespace]] = []
        top, second = SimpleNamespace(rank=1, logprob=-1.0), SimpleNamespace(rank=2, logprob=-2.0)
        state = SimpleNamespace(
            request_id=internal,
            external_req_id=external,
            queue=None,
            parent_req=None,
            is_prefilling=False,
            streaming_input=False,
            prompt_token_ids=req.prompt.ids,
            prompt="",
            request_index=0,
            stream_interval=1,
            output_kind="final",
            sampling_mask_chunks=[],
            routed_experts_chunks=[],
            _weight_version_spans=_ignore,
            lora_request=None,
            num_cached_tokens=0,
            num_cache_creation_tokens=0,
            stats=None,
            spec_decode_metrics=None,
            detokenizer=SimpleNamespace(
                output_token_ids=tokens,
                get_next_output_text=lambda *_: "",
                update=lambda ids, _stop: tokens.extend(ids),
                num_output_tokens=lambda: len(tokens),
            ),
            logprobs_processor=SimpleNamespace(
                logprobs=logs,
                cumulative_logprob=0.0,
                prompt_logprobs=None,
                prompt_token_id_logprobs=None,
                update_from_output=lambda raw: logs.extend(
                    {i: top, 31: second} for i in raw.new_token_ids
                ),
            ),
        )
        for method in ("make_request_output", "_new_completion_output", "_new_request_output"):
            setattr(state, method, MethodType(getattr(self.p, method), state))
        return state

    def enqueue(self, batch: list[Request]) -> list[tuple[str, str]]:
        assert self.state == "unpaused"
        pairs = self.gpu.enqueue(batch)
        self.admissions.append([r.turn.turn_id for r in batch])
        for req, (internal, external) in zip(batch, pairs, strict=True):
            state = Scheduled(internal, self.p.RequestStatus.RUNNING)
            self.sched.requests[internal] = state
            self.sched.running.append(state)
            self.fs.request_states[internal] = self._frontend_state(req, internal, external)
            self.fs.external_req_ids[external] = [internal]
        self.client.outputs_queue.put(Packet(outputs=[], finished_requests=None))
        return pairs

    def queue_final(self, external: str, *, length: bool = False) -> None:
        assert self.state == "unpaused"
        req = self.gpu.live.pop(external)
        waiting = self.gpu.live
        self.gpu.live = {external: req}
        self.gpu.retain_rows = set() if length else None
        (result,) = self.gpu.next_completions(float("inf"), _ignore)
        self.results[external] = result
        self.queued_at[external] = time.monotonic()
        self.gpu.live = waiting
        key = "internal-" + external
        self.sched.requests[key].status = (
            self.p.RequestStatus.FINISHED_LENGTH_CAPPED
            if length
            else self.p.RequestStatus.FINISHED_STOPPED
        )
        raw = Raw(
            key,
            result.output_ids,
            finish_reason=self.p.FinishReason.LENGTH if length else self.p.FinishReason.STOP,
        )
        if result.connector:
            self.ready_sha[external] = file_sha(result.connector)
            Path(str(result.connector) + ".lock").touch()
            raw.kv_transfer_params = {"hidden_states_path": str(result.connector)}
        raw.stop_reason = result.stop
        bad = self.damage if external == "0" else ""
        if bad == "unknown":
            raw.request_id = "foreign"
        if bad == "early_abort":
            raw.finish_reason = self.p.FinishReason.ABORT
        if bad == "collision":
            self.fs.request_states["internal-1"].external_req_id = external
        if bad == "lost_connector" and result.connector:
            result.connector.unlink()
        if not length:
            prefix = Raw(key, raw.new_token_ids[:2], finish_reason=None)
            self.client.outputs_queue.put(Packet(outputs=[prefix], finished_requests=None))
            raw.new_token_ids = raw.new_token_ids[2:]
        if bad == "deferred":
            self.client.outputs_queue.put(Packet(outputs=[raw], finished_requests=None))
        elif bad != "missing_stop":
            self.core.output_queue.put((0, Packet(outputs=[raw], finished_requests=None)))
        if bad == "duplicate":
            self.client.outputs_queue.put(Packet(outputs=[raw], finished_requests=None))


@pytest.fixture
def specimen(
    pinned: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Trial, Rig, Callable[[], None]]:
    folder = os.environ.get("GLM_FIXED_CLOCK_INPUTS")
    if not folder:
        pytest.skip("Set GLM_FIXED_CLOCK_INPUTS for the actual CUT-01 opening.")
    queue_path = Path(folder).resolve() / "shard-00.json"
    source = load_fixed_clock_source(
        str(queue_path), "b73eead2bf20ca0f75cb00b3f1d6fbe479a519cfdb1b538966c5c108d448a15e"
    )
    pytest.importorskip("torch").set_num_threads(1)
    pytest.importorskip("safetensors.torch")
    pytest.importorskip("tokenizers")
    root = tmp_path / "capture"
    root.mkdir()
    uid = str(uuid4())
    put_json(root / "calibration-run.json", {"capture_id": uid})
    clock = [160.0]
    rig = Rig(pinned, clock, tmp_path, Renderer(REFERENCE_ASSETS))
    _install_client(monkeypatch, pinned.EngineCoreRequestType)
    monkeypatch.setattr(rig.adapter, "enqueue", rig.enqueue)
    begin = rig.adapter.begin_fixed_clock_window

    def start_window(deadline: float) -> None:
        rig.generation_cutoff = deadline
        begin(deadline)

    monkeypatch.setattr(rig.adapter, "begin_fixed_clock_window", start_window)
    monkeypatch.setattr(rig.adapter, "cleanup", lambda path: path.unlink())
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    @contextmanager
    def engine(*_args: object) -> Iterator[NativeEngine]:
        rig.gpu.starts += 1
        yield rig.adapter

    monkeypatch.setattr(wave, "open_engine", engine)
    trial = Trial(root, queue_path, source.queue.families, rig.gpu, clock, uid)
    return trial, rig, functools.partial(_finish_during_heartbeat, rig, root, set())


def _finish_during_heartbeat(rig: Rig, root: Path, issued: set[str]) -> None:
    for file in root.glob("shard-00/invocations/*/progress.json"):
        progress = read_json(file)
        if progress["event"] != "decoding" or file.parent.name in issued:
            continue
        issued.add(file.parent.name)
        if len(issued) == 1 and rig.damage != "all_live":
            rig.queue_final("0")
            if rig.damage != "stop_only":
                rig.queue_final("1", length=True)
        start = read_json(file.with_name("start.json"))
        rig.clock[0] = start[
            "deadline_monotonic" if rig.damage == "past_window" else "generation_deadline_monotonic"
        ]
        if rig.damage == "deferred" and len(issued) == 1:
            rig.clock[0] -= 1


@pytest.mark.parametrize("delivery", ["queued", "deferred"])
def test_queued_stop_and_length_survive_real_core_aborts_then_resume(
    specimen: tuple[Trial, Rig, Callable[[], None]],
    delivery: str,
) -> None:
    trial, rig, heartbeat = specimen
    rig.damage = delivery
    assert trial.run(seconds=5000, commit=heartbeat)["status"] == "deadline"
    result = trial.read()
    rows = {r["turn_id"]: r for r in result["source_order"]}
    first, second = rig.admissions[0][:2]
    assert rows[first]["state"] == "committed"
    assert rig.queued_at == {"0": 4899.0, "1": 4899.0}
    assert rows[second]["attempts"][0]["finish_reason"] == "length"
    assert rows[first.rsplit(":", 1)[0] + ":t1"]["state"] != "cutoff_ancestor"
    assert (result["status"], result["wave_positions"], result["total_positions"]) == (
        "verified",
        8,
        244266,
    )
    assert (trial.root / result["native_files"][0]["record"]["file"]).stat().st_size == 2728984
    assert result["native_files"][0]["record"]["file_sha256"] == rig.ready_sha["0"]
    assert len(rig.admissions) == 2
    assert rig.gpu.starts == 1
    assert set(rig.admissions[0]).isdisjoint(rig.admissions[1])
    assert rig.methods == [
        ("pause_scheduler", ("keep", False)),
        ("pause_scheduler", ("abort", False)),
        ("resume_scheduler", ()),
        ("pause_scheduler", ("keep", False)),
        ("pause_scheduler", ("abort", False)),
    ]
    observed = {read_json(c)["internal_id"] for c in trial.root.rglob("cutoff.json")}
    assert observed == rig.core_aborted == {"internal-" + str(n) for n in range(2, 32)}
    assert len(list(trial.root.rglob("final.json"))) == 2
    assert trial.run()["status"] == "already_claimed"


@pytest.mark.parametrize(
    "damage",
    [
        "unknown",
        "duplicate",
        "missing_stop",
        "missing_abort",
        "lost_connector",
        "late_ack",
        "early_abort",
        "collision",
        "past_window",
    ],
)
def test_ambiguous_pause_neither_cuts_off_nor_resumes(
    specimen: tuple[Trial, Rig, Callable[[], None]], damage: str
) -> None:
    trial, rig, heartbeat = specimen
    rig.damage = damage
    assert trial.run(seconds=5000, commit=heartbeat)["status"] == "reconcile"
    assert len(rig.admissions) == 1
    assert not list(trial.root.rglob("cutoff.json"))
    readback = trial.read()
    assert readback["status"] == "reconcile"
    if damage in ("missing_abort", "late_ack"):
        assert readback["observed_counts"]["retained_replies"] == 1
        assert len(list(trial.root.rglob("connector.safetensors"))) == 1
    assert ("resume_scheduler", ()) not in rig.methods


def test_missing_utility_ack_has_a_bounded_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_client(monkeypatch, SimpleNamespace(UTILITY=object()))
    client = Client(
        is_dp=False,
        engine_ranks_managed=[0],
        utility_results={},
        input_socket=SimpleNamespace(sndtimeo=-1),
        _send_input=_ignore,
        outputs_queue=queue.Queue(),
    )
    core = FixedClockCore(
        SimpleNamespace(
            engine_core=client,
            dp_group=None,
            should_execute_dummy_batch=False,
            output_processor=SimpleNamespace(request_states={}),
        )
    )
    with pytest.raises(TimeoutError):
        core.freeze({}, time.monotonic() + 0.02)
    assert not core.freeze_id
    assert client.input_socket.sndtimeo == -1
    with pytest.raises(TimeoutError, match="Calibration deadline reached"):
        core.step(time.monotonic() + 0.02)
    client.is_dp = True
    with pytest.raises(ValueError, match="one synchronous MP"):
        FixedClockCore(core.frontend)


@pytest.mark.parametrize(
    ("mode", "first_abort_count", "positions"), [("stop_only", 15, 8), ("all_live", 16, 0)]
)
def test_original_queued_stop_and_genuine_live_rollover(
    specimen: tuple[Trial, Rig, Callable[[], None]],
    mode: str,
    first_abort_count: int,
    positions: int,
) -> None:
    trial, rig, heartbeat = specimen
    rig.damage = mode
    control = trial.run(seconds=5000, commit=heartbeat)
    assert control["status"] == "deadline"
    verified = trial.read()
    assert (verified["status"], verified["wave_positions"]) == ("verified", positions)
    first = (
        trial.root / "shard-00/invocations" / control["windows"][0]["invocation_id"] / "end.json"
    )
    assert len(read_json(first)["core_pause"]["aborted"]) == first_abort_count
    assert len(rig.admissions) == 2
    assert set(rig.admissions[0]).isdisjoint(rig.admissions[1])
    assert rig.gpu.starts == 1
