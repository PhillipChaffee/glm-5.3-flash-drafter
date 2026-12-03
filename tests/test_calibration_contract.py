"""Boundary checks that do not require a GPU, Parquet or PyTorch."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpu.modal_workers import calibration_queue as q
from gpu.modal_workers.calibration_contract import (
    MAX_PROMPT,
    RELEASE,
    Json,
    Turn,
    engine_settings,
    put_json,
    sampling_settings,
)
from gpu.modal_workers.calibration_engine import NativeEngine, _ready_connector
from gpu.modal_workers.calibration_history import HistoryHoldError, Renderer
from gpu.modal_workers.calibration_logprobs import compact_logprobs, validate_probes
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS


def test_no_arbitrary_queue_even_if_it_claims_the_release(tmp_path: Path) -> None:
    fake = tmp_path / "shard-00.json"
    put_json(fake, {"release_sha256": RELEASE, "logical_shard": 0})
    with pytest.raises(ValueError, match="digest differs"):
        q.load_queue(fake)
    with pytest.raises(ValueError, match="Not a pilot shard"):
        q.load_queue(tmp_path / "shard-02.json")
    fake.rename(tmp_path / "release.json")
    with pytest.raises(ValueError, match="release SHA"):
        q.stage_queues(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_release_payload_byte_tamper_is_detected_before_staging(tmp_path: Path) -> None:
    batch = os.environ.get("GLM_CALIBRATION_BATCH")
    if not batch:
        pytest.skip("Set GLM_CALIBRATION_BATCH to test against the local authenticated batch.")
    destination = tmp_path / "copy"
    shutil.copytree(batch, destination)
    payload = destination / "data/calibration/first-200.parquet"
    with payload.open("r+b") as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    with pytest.raises(ValueError, match="Release payload differs: data/calibration"):
        q.stage_queues(destination, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_native_adapter_pairs_external_ids_before_accepting_out_of_order_completions(
    tmp_path: Path,
) -> None:
    engine = Mock()
    native = NativeEngine(SimpleNamespace(llm_engine=engine), tmp_path)
    ids = ["internal-shard-x", "internal-shard-y"]
    engine.output_processor.request_states = {
        ids[0]: SimpleNamespace(external_req_id="17"),
        ids[1]: SimpleNamespace(external_req_id="18"),
    }
    result = SimpleNamespace(index=0, token_ids=[44], finish_reason="abort", stop_reason=None)
    events = iter(
        [
            SimpleNamespace(
                request_id=e,
                finished=True,
                outputs=[result],
                prompt_token_ids=[p],
                kv_transfer_params={},
            )
            for e, p in (("18", 2), ("17", 1))
        ]
    )
    engine.has_unfinished_requests.return_value = True
    engine.step.side_effect = lambda: [next(events)]
    first = native.next_completions(time.monotonic() + 5, lambda: None)
    second = native.next_completions(time.monotonic() + 5, lambda: None)
    assert [(r.request_id, r.prompt_ids) for r in first] == [("18", [2])]
    assert [(r.request_id, r.prompt_ids) for r in second] == [("17", [1])]
    engine.abort_request.assert_not_called()


def test_original_connector_lock_and_sampling_settings(tmp_path: Path) -> None:
    path = tmp_path / "engine.safetensors"
    path.write_bytes(b"connector")
    Path(str(path) + ".lock").touch()
    assert _ready_connector(str(path), tmp_path, time.monotonic() + 5) == path
    with pytest.raises(ValueError, match="Untrusted connector path"):
        _ready_connector(str(path), tmp_path / "other", time.monotonic() + 5)
    with pytest.raises(TimeoutError, match="deadline"):
        _ready_connector(str(path), tmp_path, time.monotonic() - 1)
    args = engine_settings()
    assert args["speculative_config"]["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [43, 44, 45]
    assert (
        args["tensor_parallel_size"],
        args["max_model_len"],
        args["max_num_batched_tokens"],
    ) == (4, 40960, 16384)
    params = sampling_settings()
    assert (params["max_tokens"], params["top_p"], params["temperature"]) == (32768, 0.95, 1.0)
    assert params["extra_args"]["kv_transfer_params"]["include_output_tokens"]
    assert params["stop_token_ids"] == [154820, 154827, 154829]


def test_raw_probes_include_first_last_and_first_non_greedy_label() -> None:
    ids = [11, 12, 13, 14, 154827]

    def top(rank: int) -> SimpleNamespace:
        return SimpleNamespace(rank=rank, logprob=-float(rank))

    logs = [{i: top(1), 888: top(2)} for i in ids]
    logs[2] = {777: top(1), 888: top(2), 13: top(3)}
    logs[3] = {777: top(1), 14: top(2)}
    probes = compact_logprobs(logs, ids, 65)
    assert [(p["output_offset"], p["row"], p["chosen"]["id"]) for p in probes] == [
        (0, 64, 11),
        (2, 66, 13),
        (4, 68, 154827),
    ]
    assert probes[1]["chosen"] == {"id": 13, "rank": 3, "logprob": -3.0}
    assert [v["id"] for v in probes[1]["top"]] == [777, 888]
    probes[-1]["row"] -= 1
    with pytest.raises(ValueError, match="row does not predict"):
        validate_probes(probes, ids, 65)


@pytest.fixture(scope="module")
def renderer() -> Renderer:
    pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    return Renderer(REFERENCE_ASSETS)


def _source(user: str, ordinal: int, ids: list[int] | None) -> Turn:
    return Turn(
        "fixture",
        "fixture",
        42,
        ordinal,
        ordinal * 2,
        "code",
        "train",
        0,
        0,
        0,
        0,
        0,
        user,
        "fixture",
        ordinal + 15,
        ids,
    )


def _history(
    renderer: Renderer, output: list[int], successor: str
) -> tuple[list[Turn], list[tuple[str, Json]]]:
    user = "Use Unix shell to write a program that counts the number of lines in a given text file."
    _, ids = renderer._user_prompt([], user)
    return (
        [_source(user, 0, ids), _source(successor, 1, None)],
        [("marker", {"prompt_token_ids": ids, "output_token_ids": output})],
    )


@pytest.mark.parametrize(
    "mode", ["embedded_role", "spelled_role", "missing_think", "tool", "context", "invalid_utf8"]
)
def test_structural_holds_cannot_be_reviewed_around(renderer: Renderer, mode: str) -> None:
    ids = renderer.tokenizer.encode("reason</think>answer", add_special_tokens=False).ids
    terminal = 154820
    if mode == "embedded_role":
        ids.append(154828)
    elif mode == "spelled_role":
        ids.extend(
            i
            for word in ("<", "|", "assistant", "|", ">")
            for i in renderer.tokenizer.encode(word, add_special_tokens=False).ids
        )
    elif mode == "missing_think":
        ids.remove(154842)
    elif mode == "tool":
        terminal = 154829
    elif mode == "context":
        ids.extend(
            renderer.tokenizer.encode(" charge" * (MAX_PROMPT + 1), add_special_tokens=False).ids
        )
    elif mode == "invalid_utf8":
        ids.append(renderer.tokenizer.token_to_id("ÿ"))
    prefix, ancestors = _history(renderer, [*ids, terminal], "What is a proton made of?")
    with pytest.raises(HistoryHoldError) as caught:
        renderer.prepare(prefix, ancestors, owner={}, decision={"decision": "approve"})
    assert caught.value.packet is None


def test_conditional_witness_requires_the_actual_program_and_keeps_full_answer(
    renderer: Renderer,
) -> None:
    user = (
        "Can you also show me how to write the count into a new file, "
        "instead of just displaying it in the terminal?"
    )
    text = 'review</think>  ```sh\nwc -l < "$1"\n```  '
    ids = renderer.tokenizer.encode(text, add_special_tokens=False).ids
    prefix, ancestors = _history(renderer, [*ids, 154827], user)
    prompt = renderer.prepare(prefix, ancestors, owner={}, decision=None)
    assert prompt.continuity == "visible-program-counts-lines-to-stdout"
    assert renderer.tokenizer.decode(prompt.ids, skip_special_tokens=False).endswith(
        '<think>review</think>```sh\nwc -l < "$1"\n```<|user|>' + user + "<|assistant|><think>"
    )
    wrong = renderer.tokenizer.encode("review</think>No program.", add_special_tokens=False).ids
    ancestors[0][1]["output_token_ids"] = [*wrong, 154827]
    with pytest.raises(HistoryHoldError, match="offline review") as caught:
        renderer.prepare(prefix, ancestors, owner={}, decision=None)
    assert caught.value.packet is not None
