"""Match finished vLLM generations to the prompts submitted for feature capture."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from vllm.outputs import RequestOutput
    from vllm.v1.engine.llm_engine import LLMEngine


def completed_capture_requests(
    engine: LLMEngine,
    enqueued_ids: Sequence[str],
    *,
    deadline: float,
) -> Iterator[tuple[int, RequestOutput]]:
    """Yield each finished request's original prompt index and vLLM output as soon as it arrives.

    Args:
        engine: A vLLM 0.34 ``LLMEngine`` after ``LLM.enqueue`` with one sample per prompt.
        enqueued_ids: Internal request IDs returned by ``enqueue`` in input order.
        deadline: Monotonic time at which to abort outstanding requests.

    Yields:
        Original prompt index and its final output, in completion order.
    """
    # v0.34 assigns distinct internal IDs but exposes the original external ID on RequestOutput.
    # Read the engine's mapping while requests are live. Never infer identity from a suffix.
    states = engine.output_processor.request_states
    pending = {
        states[internal_id].external_req_id: (index, internal_id)
        for index, internal_id in enumerate(enqueued_ids)
    }
    if len(pending) != len(enqueued_ids):
        message = "Expected one unique external request ID per capture prompt."
        raise ValueError(message)
    while pending:
        if monotonic() >= deadline:
            engine.abort_request(
                [internal_id for _, internal_id in pending.values()], internal=True
            )
            return
        if not engine.has_unfinished_requests():
            message = f"Engine drained without final outputs for {len(pending)} capture prompts."
            raise RuntimeError(message)
        for output in engine.step():
            if output.finished:
                yield _take_prompt_index(pending, output.request_id), output


def _take_prompt_index(pending: dict[str, tuple[int, str]], external_id: str) -> int:
    try:
        index, _ = pending.pop(external_id)
    except KeyError as exc:
        message = f"Unmatched final output for external request ID {external_id!r}."
        raise ValueError(message) from exc
    return index
