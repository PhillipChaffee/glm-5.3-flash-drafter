from dataclasses import replace
from types import SimpleNamespace

import pytest

from glm_flash_drafter import objectives
from gpu.modal_workers import stage3_train


def test_sampled_token_does_not_replace_teacher_argmax_in_ce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    draft = torch.tensor([[[2.0, -1.5, 0.0]] * 8], requires_grad=True)
    teacher = torch.tensor([[[-2.0, 3.0, 1.0]] * 8])
    runtime = stage3_train._WorkerRuntime(
        torch, SimpleNamespace(config=SimpleNamespace(block_size=8)), "cpu"
    )
    block = stage3_train._AnchorBlock(
        3, (2,) * 8, (0,) * 8, (2,) + (0,) * 7, (0, 0, 0, 1, 0, 0, 0, 0), full_eight_eligible=False
    )
    monkeypatch.setattr(
        stage3_train, "_forward_block_logits", lambda *_args: (draft, teacher, None)
    )

    loss, _, count = stage3_train._compute_block_loss_tensor(runtime, None, None, block)
    # Changing only the token logged at that position cannot change its teacher CE target.
    _, other_loss, _ = stage3_train._compute_block_loss_tensor(
        runtime, None, None, replace(block, target_token_ids=(1,) * 8)
    )
    draft_pos, teacher_pos = draft[0, 3], teacher[0, 3]
    expected = objectives.position_decay_weights()[3] * (
        -objectives.CE_WEIGHT * draft_pos.log_softmax(0)[1]
        + objectives.TV_WEIGHT * 0.5 * (teacher_pos.softmax(0) - draft_pos.softmax(0)).abs().sum()
    )
    assert count == 1
    assert other_loss == pytest.approx(expected.item())
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, draft)[0], torch.autograd.grad(expected, draft)[0]
    )
