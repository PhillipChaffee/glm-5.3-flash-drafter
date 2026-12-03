"""Stage 3 stops at a supervised position and resumes at its original draft offset."""

import errno
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from glm_flash_drafter.feature_cache import CachedSampleView
from glm_flash_drafter.features import CANONICAL_ARMS
from glm_flash_drafter.trainer import RESUME_METADATA_FILENAME, TrainingRunConfig
from gpu.modal_workers import stage3_train as train
from gpu.modal_workers.stage3_checkpoint import evaluation_checkpoint_weights


def _config(ceiling: int) -> TrainingRunConfig:
    return TrainingRunConfig("A", CANONICAL_ARMS["A"], batch_size=4, total_tokens=ceiling)


def _sample(index: int, mask: tuple[int, ...]) -> CachedSampleView:
    start = 100 * (index + 1)
    return CachedSampleView(
        index,
        str(index),
        "family",
        "train",
        tuple(range(start, start + len(mask))),
        (1,) * len(mask),
        mask,
        b"",
        b"",
    )


def test_pending_labels_count_toward_stop_and_replay_keeps_original_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = [
        _sample(0, (0, *(1,) * 8)),
        _sample(1, (0, *(1,) * 8, 1, 0, 0, 1, 0, 1)),
    ]
    runtime = train._WorkerRuntime(ModuleType("torch"), SimpleNamespace(train=lambda: None), "cpu")
    state = train._TrainLoopState(step=5, tokens_seen=9_999_989, cursor_idx=0)
    updates: list[list[tuple[int, int, tuple[int, ...]]]] = []

    def record_update(
        _runtime: object,
        _optimizer: object,
        pending: Sequence[tuple[CachedSampleView, train._AnchorBlock]],
        _width: int,
        _norm: float,
    ) -> float:
        rows = []
        for sample, block in pending:
            original = next(
                b for b in train._extract_anchor_blocks(sample) if b.anchor_pos == block.anchor_pos
            )
            assert replace(block, valid_mask=original.valid_mask) == original
            offsets = tuple(i for i, flag in enumerate(block.valid_mask) if flag)
            rows.append((sample.sample_index, block.anchor_pos, offsets))
        updates.append(rows)
        return 0.5

    monkeypatch.setattr(train, "_run_optimizer_step", record_update)

    def run_to(ceiling: int) -> int:
        stream = ((s.sample_index, s) for s in samples[state.cursor_idx :])
        return train._run_training_samples(
            runtime, object(), stream, _config(ceiling), tmp_path, state
        )

    assert run_to(10_000_000) == 2
    assert state.tokens_seen == 10_000_000
    assert (state.step, state.cursor_idx, state.block_idx, state.block_offset) == (6, 1, 0, 3)
    assert updates == [[(0, 0, tuple(range(8))), (1, 0, (0, 1, 2))]]

    assert run_to(10_000_007) == 1
    assert (state.step, state.cursor_idx, state.block_idx, state.block_offset) == (7, 1, 1, 5)
    assert updates[1] == [(1, 0, (3, 4, 5, 6, 7)), (1, 8, (0, 3))]

    assert run_to(10_000_009) == 1
    assert updates[2] == [(1, 8, (5,))]
    assert state.tokens_seen == 10_000_008  # Actual count on exhaustion, one short.
    assert (state.step, state.cursor_idx, state.block_idx, state.block_offset) == (8, 2, 0, 0)


def test_at_or_above_ceiling_does_not_read_a_record(tmp_path: Path) -> None:
    state = train._TrainLoopState(step=1, tokens_seen=11, cursor_idx=1)
    runtime = train._WorkerRuntime(ModuleType("torch"), SimpleNamespace(train=lambda: None), "cpu")
    reads: list[int] = []

    def stream() -> Iterator[tuple[int, CachedSampleView]]:
        reads.append(1)
        yield 1, _sample(1, (0, 1))

    assert (
        train._run_training_samples(runtime, object(), stream(), _config(11), tmp_path, state) == 0
    )
    with pytest.raises(ValueError, match="ceiling"):
        train._run_training_samples(runtime, object(), stream(), _config(10), tmp_path, state)
    assert reads == []


@pytest.fixture
def cpu_trainer() -> tuple[train._WorkerRuntime, Any]:
    torch = pytest.importorskip("torch")
    drafter = torch.nn.Module()
    drafter.teacher_norm = torch.nn.Linear(1, 1).requires_grad_(requires_grad=False)
    drafter.weight = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([drafter.weight])
    drafter.weight.square().sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    return train._WorkerRuntime(torch, drafter, "cpu"), optimizer


def test_restore_rejects_changed_recipe(
    cpu_trainer: tuple[train._WorkerRuntime, Any],
    tmp_path: Path,
) -> None:
    runtime, optimizer = cpu_trainer
    cfg = _config(11)
    state = train._TrainLoopState(step=1, tokens_seen=11, cursor_idx=1)
    train._save_training_checkpoint(runtime, optimizer, tmp_path, cfg, state)
    with pytest.raises(ValueError, match="recipe"):
        train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, replace(cfg, seed=121))


def test_restore_rejects_changed_loss_implementation(
    cpu_trainer: tuple[train._WorkerRuntime, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, optimizer = cpu_trainer
    cfg = _config(11)
    train._save_training_checkpoint(
        runtime, optimizer, tmp_path, cfg, train._TrainLoopState(1, 11, 1)
    )
    monkeypatch.setattr(train, "_compute_block_loss_tensor", lambda *_args: (0, 0.0, 0))
    with pytest.raises(ValueError, match="recipe"):
        train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, cfg)


def test_restore_rejects_metadata_count_edit(
    cpu_trainer: tuple[train._WorkerRuntime, Any],
    tmp_path: Path,
) -> None:
    runtime, optimizer = cpu_trainer
    cfg = _config(11)
    train._save_training_checkpoint(
        runtime, optimizer, tmp_path, cfg, train._TrainLoopState(1, 11, 1)
    )
    meta = tmp_path / RESUME_METADATA_FILENAME
    fields = json.loads(meta.read_bytes())
    fields["tokens_seen"] -= 1
    meta.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="checkpoint"):
        train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, cfg)


def test_restore_rejects_changed_training_stream(
    cpu_trainer: tuple[train._WorkerRuntime, Any],
    tmp_path: Path,
) -> None:
    runtime, optimizer = cpu_trainer
    runtime = replace(runtime, training_stream_sha256="a" * 64)
    cfg = _config(11)
    train._save_training_checkpoint(
        runtime, optimizer, tmp_path, cfg, train._TrainLoopState(1, 11, 1)
    )
    other_stream = replace(runtime, training_stream_sha256="b" * 64)
    with pytest.raises(ValueError, match="stream"):
        train._maybe_resume_checkpoint(other_stream, optimizer, tmp_path, cfg)


@pytest.mark.parametrize("missing", [train.CHECKPOINT_WEIGHTS_FILENAME, RESUME_METADATA_FILENAME])
def test_half_checkpoint_does_not_restart_at_zero(
    cpu_trainer: tuple[train._WorkerRuntime, Any],
    tmp_path: Path,
    missing: str,
) -> None:
    runtime, optimizer = cpu_trainer
    cfg = _config(11)
    train._save_training_checkpoint(
        runtime, optimizer, tmp_path, cfg, train._TrainLoopState(1, 11, 1)
    )
    (tmp_path / missing).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, cfg)


def test_missing_rolling_pair_with_a_milestone_cannot_start_again_from_zero(
    cpu_trainer: tuple[train._WorkerRuntime, Any], tmp_path: Path
) -> None:
    runtime, optimizer = cpu_trainer
    config, state = _config(3), train._TrainLoopState(1, 3, 0, block_offset=3)
    meta = train._save_training_checkpoint(runtime, optimizer, tmp_path, config, state)
    train._snapshot_training_endpoint(
        runtime, optimizer, tmp_path, config, endpoint_dir=tmp_path / "milestones/3", expected=meta
    )
    (tmp_path / train.CHECKPOINT_WEIGHTS_FILENAME).unlink()
    (tmp_path / RESUME_METADATA_FILENAME).unlink()
    with pytest.raises(ValueError, match="rolling checkpoint"):
        train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, _config(9))


def test_changed_markov_history_invalidates_the_resume_recipe(
    cpu_trainer: tuple[train._WorkerRuntime, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, optimizer = cpu_trainer
    cfg = _config(3)
    train._save_training_checkpoint(
        runtime, optimizer, tmp_path, cfg, train._TrainLoopState(1, 3, 0)
    )
    monkeypatch.setattr(train, "_extract_anchor_blocks", lambda *_args: [])
    with pytest.raises(ValueError, match="recipe"):
        train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, cfg)


def test_evaluation_reopens_the_requested_weights_and_rejects_a_mixed_pair(
    cpu_trainer: tuple[train._WorkerRuntime, Any], tmp_path: Path
) -> None:
    runtime, optimizer = cpu_trainer
    model = cast("Any", runtime.drafter)
    arm = CANONICAL_ARMS["A"]
    original = model.weight.detach().clone()
    for n in (3, 9):
        if n == 9:
            model.weight.detach().add_(1)
        cfg = _config(n)
        meta = train._save_training_checkpoint(
            runtime, optimizer, tmp_path, cfg, train._TrainLoopState(n, n, 0)
        )
        train._snapshot_training_endpoint(
            runtime,
            optimizer,
            tmp_path,
            cfg,
            endpoint_dir=tmp_path / "milestones" / str(n),
            expected=meta,
        )
    path, meta, weights = evaluation_checkpoint_weights(tmp_path, runtime.torch_mod, arm, "none", 3)
    assert path == tmp_path / "milestones/3"
    assert meta.tokens_seen == 3
    assert weights["weight"].equal(original)
    with pytest.raises(ValueError, match="milestone"):
        evaluation_checkpoint_weights(tmp_path, runtime.torch_mod, arm, "none", 7)
    first_meta = path / RESUME_METADATA_FILENAME
    first_meta.unlink()
    first_meta.write_bytes((tmp_path / RESUME_METADATA_FILENAME).read_bytes())
    with pytest.raises(ValueError, match="milestone"):
        evaluation_checkpoint_weights(tmp_path, runtime.torch_mod, arm, "none", 3)


def test_real_optimizer_flush_and_replay_keep_horizon_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    drafter = torch.nn.Module()
    drafter.teacher_norm = torch.nn.Linear(1, 1).requires_grad_(requires_grad=False)
    drafter.weight = torch.nn.Parameter(torch.zeros(8))
    drafter.config = SimpleNamespace(block_size=8)
    runtime = train._WorkerRuntime(torch, drafter, "cpu", training_stream_sha256="a" * 64)
    optimizer = torch.optim.AdamW([drafter.weight], lr=0.125, weight_decay=0)
    gradients: list[Any] = []
    drafter.weight.register_hook(lambda grad: gradients.append(grad.clone()))

    def logits(*_args: object) -> tuple[Any, Any, None]:
        draft = torch.stack((drafter.weight, -drafter.weight), dim=-1).unsqueeze(0)
        return draft, torch.tensor([0.0, 4.0]).expand(1, 8, 2), None

    monkeypatch.setattr(train, "_forward_block_logits", logits)
    monkeypatch.setattr(train, "_decode_sample_tensors", lambda *_args: (None, None))
    sample = replace(_sample(0, (0, *(1,) * 8)), token_ids=(0, *(1,) * 8))
    state = train._TrainLoopState(0, 0, 0)
    cfg = _config(3)
    train._run_training_samples(runtime, optimizer, iter([(0, sample)]), cfg, tmp_path, state)
    assert (state.tokens_seen, state.step) == (3, 1)
    assert torch.count_nonzero(drafter.weight[:3]) == 3
    assert torch.equal(drafter.weight[3:], torch.zeros(5))
    assert torch.count_nonzero(gradients[0][:3]) == 3
    assert torch.count_nonzero(gradients[0][3:]) == 0

    train._save_training_checkpoint(runtime, optimizer, tmp_path, cfg, state)
    expected_rng = torch.rand(3)
    expected_weight = drafter.weight.detach().clone()
    expected_moment = optimizer.state[drafter.weight]["exp_avg"].clone()
    optimizer.state.clear()
    drafter.weight.detach().zero_()
    next_cfg = replace(cfg, total_tokens=8)
    loaded = train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, next_cfg)
    assert loaded == state
    assert torch.equal(torch.rand(3), expected_rng)
    assert torch.equal(drafter.weight, expected_weight)
    assert torch.equal(optimizer.state[drafter.weight]["exp_avg"], expected_moment)
    train._run_training_samples(runtime, optimizer, iter([(0, sample)]), next_cfg, tmp_path, loaded)
    assert (loaded.step, loaded.tokens_seen, loaded.cursor_idx) == (2, 8, 1)
    assert torch.count_nonzero(gradients[1][:3]) == 0
    assert torch.count_nonzero(gradients[1][3:]) == 5
    assert (gradients[1][3] / gradients[0][0]).item() == pytest.approx(3 / 5 * math.exp(-3 / 4))


@pytest.mark.parametrize("edit", ["block_offset", "model", "optimizer", "legacy"])
def test_mismatched_payload_rejected_before_model_restore(
    cpu_trainer: tuple[train._WorkerRuntime, Any],
    tmp_path: Path,
    edit: str,
) -> None:
    runtime, optimizer = cpu_trainer
    torch = pytest.importorskip("torch")
    cfg = _config(11)
    train._save_training_checkpoint(
        runtime, optimizer, tmp_path, cfg, train._TrainLoopState(1, 11, 1)
    )
    weights = tmp_path / train.CHECKPOINT_WEIGHTS_FILENAME
    payload = torch.load(weights, weights_only=True)
    model = cast("Any", runtime.drafter)
    original_weight = model.weight.detach().clone()
    if edit == "model":
        payload["model_state_dict"]["weight"].add_(1)
    elif edit == "optimizer":
        payload["optimizer_state_dict"]["state"][0]["exp_avg"].add_(1)
    elif edit == "legacy":
        del payload["format_version"]
    else:
        payload["block_offset"] = 3
    torch.save(payload, weights)
    with pytest.raises(ValueError, match="checkpoint"):
        train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, cfg)
    assert torch.equal(model.weight, original_weight)


def test_interrupted_rolling_save_recovers_new_cursor_and_weights(
    cpu_trainer: tuple[train._WorkerRuntime, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, optimizer = cpu_trainer
    cfg = _config(11)
    train._save_training_checkpoint(
        runtime, optimizer, tmp_path, cfg, train._TrainLoopState(1, 8, 1)
    )
    weight = cast("Any", runtime.drafter).weight
    weight.square().sum().backward()
    optimizer.step()
    expected_weight = weight.detach().clone()
    updated = train._TrainLoopState(2, 11, 1, block_offset=3)
    published_metadata = tmp_path / RESUME_METADATA_FILENAME
    rename = Path.replace

    def interrupt_metadata(source: Path, target: Path) -> Path:
        if target == published_metadata:
            raise InterruptedError
        return rename(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_metadata)
        with pytest.raises(InterruptedError):
            train._save_training_checkpoint(runtime, optimizer, tmp_path, cfg, updated)
    assert json.loads(published_metadata.read_bytes())["tokens_seen"] == 8
    weight.detach().zero_()
    assert train._maybe_resume_checkpoint(runtime, optimizer, tmp_path, cfg) == updated
    assert weight.equal(expected_weight)
    assert json.loads(published_metadata.read_bytes())["tokens_seen"] == 11


@pytest.mark.parametrize("copy_files", [False, True])
def test_sealed_endpoint_survives_rolling_updates_and_cannot_be_overwritten(
    cpu_trainer: tuple[train._WorkerRuntime, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    copy_files: bool,
) -> None:
    runtime, optimizer = cpu_trainer
    rolling, sealed = tmp_path / "rolling", tmp_path / "11"
    cfg = _config(11)
    state = train._TrainLoopState(1, 11, 1, block_offset=3)
    meta = train._save_training_checkpoint(runtime, optimizer, rolling, cfg, state)

    def deny_hardlink(_target: Path, _source: Path) -> None:
        raise OSError(errno.EXDEV, "No hard links across volumes")

    if copy_files:
        monkeypatch.setattr(Path, "hardlink_to", deny_hardlink)
    for _ in range(2):
        assert (
            train._snapshot_training_endpoint(
                runtime,
                optimizer,
                rolling,
                cfg,
                endpoint_dir=sealed,
                expected=meta,
            )
            == sealed
        )

    next_cfg = replace(cfg, total_tokens=16)
    next_state = train._TrainLoopState(2, 16, 2)
    with pytest.raises(ValueError, match="ceiling"):
        train._snapshot_training_endpoint(
            runtime, optimizer, rolling, next_cfg, endpoint_dir=tmp_path / "16", expected=meta
        )
    with pytest.raises(FileExistsError, match="immutable"):
        train._save_training_checkpoint(runtime, optimizer, sealed, next_cfg, next_state)
    next_meta = train._save_training_checkpoint(runtime, optimizer, rolling, next_cfg, next_state)
    with pytest.raises(ValueError, match="immutable endpoint"):
        train._snapshot_training_endpoint(
            runtime, optimizer, rolling, next_cfg, endpoint_dir=sealed, expected=next_meta
        )
    assert train._maybe_resume_checkpoint(runtime, optimizer, sealed, cfg) == state
    assert train._maybe_resume_checkpoint(runtime, optimizer, rolling, next_cfg) == next_state
