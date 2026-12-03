from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from glm_flash_drafter.features import CANONICAL_ARMS, HIDDEN_SIZE
from glm_flash_drafter.trainer import TrainingRunConfig
from gpu.modal_workers import stage3_train as train
from gpu.modal_workers.native_capture import (
    NativeCaptureReader,
    build_native_capture_record,
    seal_native_capture,
)

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


def _write_fixture(root: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    root.mkdir()
    prompt, output = [3, 4], [5, 6, 7, 8, 9, 10, 11, 12, 154820]
    ids = prompt + output[:-1]
    rows = torch.arange(len(ids) * 3, dtype=torch.float32).reshape(len(ids), 3, 1)
    states = rows.expand(-1, -1, HIDDEN_SIZE).contiguous().to(torch.bfloat16)
    path = root / "fixture.safetensors"
    safetensors.save_file({"token_ids": torch.tensor(ids), "hidden_states": states}, str(path))
    record = build_native_capture_record(
        record_id="native-fixture:t0",
        family="native-fixture",
        split="train",
        domain="math",
        file=path.name,
        file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        prompt_token_ids=prompt,
        output_token_ids=output,
        finish_reason="stop",
        stop_reason=None,
    )
    seal_native_capture(
        root, [record], capture_recipe_sha256=hashlib.sha256(b"fixture").hexdigest()
    )


@pytest.mark.parametrize(
    ("split", "ceiling", "error"),
    [("test", 3, "training split"), ("train", 20_000_000, "10000000")],
)
def test_native_worker_checks_split_and_milestone_before_optimizing(
    tmp_path: Path, split: str, ceiling: int, error: str
) -> None:
    torch = pytest.importorskip("torch")
    cache, rolling = tmp_path / "capture", tmp_path / "rolling"
    _write_fixture(cache)
    model = torch.nn.Module()
    model.teacher_norm = torch.nn.Linear(1, 1).requires_grad_(requires_grad=False)
    cfg = TrainingRunConfig("A", CANONICAL_ARMS["A"], total_tokens=ceiling)
    with pytest.raises(ValueError, match=error):
        train._train_worker_to_checkpoint(
            train._WorkerRuntime(torch, model, "cpu"),
            object(),
            cfg,
            cache,
            rolling,
            split=split,
            verify_resume=False,
        )
    assert not rolling.exists()


def test_worker_seals_and_retries_exact_endpoint_without_reapplying_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    cache, rolling = tmp_path / "capture", tmp_path / "rolling"
    _write_fixture(cache)
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(8))
    model.teacher_norm = torch.nn.Linear(1, 1).requires_grad_(requires_grad=False)
    model.config = SimpleNamespace(block_size=8)
    optimizer = torch.optim.AdamW([model.weight], lr=0.05)
    runtime = train._WorkerRuntime(torch, model, "cpu")
    cfg = TrainingRunConfig("A", CANONICAL_ARMS["A"], batch_size=2, total_tokens=3)
    trace: list[tuple[int, int, int]] = []

    def logits(
        _runtime: object, context: Tensor, teacher: Tensor, block: train._AnchorBlock
    ) -> tuple[Tensor, Tensor, None]:
        assert context.shape == (1, 10, 3 * HIDDEN_SIZE)
        assert torch.equal(context[:, :, -HIDDEN_SIZE:], teacher)
        for j, flag in enumerate(block.valid_mask):
            if flag:
                trace.append((block.anchor_pos + j + 1, j, block.target_token_ids[j]))
        draft = torch.stack((model.weight, -model.weight), -1).unsqueeze(0)
        return draft, torch.tensor([2.0, 0.0]).expand(1, 8, 2), None

    monkeypatch.setattr(train, "_forward_block_logits", logits)

    def run(ceiling: int) -> train._TrainLoopState:
        state, checked = train._train_worker_to_checkpoint(
            runtime,
            optimizer,
            replace(cfg, total_tokens=ceiling),
            cache,
            rolling,
            split="train",
            verify_resume=True,
        )
        assert checked
        return state

    first = run(3)
    assert (first.step, first.tokens_seen, first.block_offset) == (1, 3, 3)
    endpoint = rolling / "milestones" / "3"
    frozen = (endpoint / "checkpoint.pt").read_bytes()
    first_weights = model.weight.detach().clone()
    assert first_weights.count_nonzero().item() == 3
    assert run(9).tokens_seen == 9
    assert [pos for pos, _, _ in trace] == list(range(2, 11))
    assert [j for _, j, _ in trace] == [*range(8), 0]
    assert trace[-1][-1] == 154820
    assert not torch.equal(model.weight, first_weights)
    assert (endpoint / "checkpoint.pt").read_bytes() == frozen
    with pytest.raises(RuntimeError, match="9 of 10"):
        run(10)
    assert not (rolling / "milestones" / "10").exists()
    assert run(3) == first
    assert len(trace) == 9
    assert torch.equal(model.weight, first_weights)

    reader = NativeCaptureReader(cache, CANONICAL_ARMS["A"])
    try:
        metrics = train._evaluate_sample_blocks(runtime, reader.read_sample(0), 3)
    finally:
        reader.close()
    assert [(r.family_id, r.domain, r.full_eight_eligible) for r in metrics] == [
        ("native-fixture", "math", True),
        ("native-fixture", "math", False),
    ]
