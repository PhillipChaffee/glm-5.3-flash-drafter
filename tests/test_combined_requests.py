from collections import deque
from types import SimpleNamespace

import pytest

from gpu.modal_workers import combined_requests


def engine_with_events(events: list[list[tuple[str, bool]]]) -> SimpleNamespace:
    pending = deque(events)
    aborted: list[tuple[list[str], bool]] = []
    return SimpleNamespace(
        output_processor=SimpleNamespace(
            request_states={
                "17-0123abcd": SimpleNamespace(external_req_id="17"),
                "18-89abcdef": SimpleNamespace(external_req_id="18"),
            }
        ),
        has_unfinished_requests=lambda: bool(pending),
        step=lambda: [
            SimpleNamespace(request_id=external, finished=finished)
            for external, finished in pending.popleft()
        ],
        abort_request=lambda ids, *, internal: aborted.append((ids, internal)),
        aborted=aborted,
    )


def test_finished_outputs_use_external_ids_and_keep_their_original_prompt_index() -> None:
    engine = engine_with_events([[("17", False), ("18", True)], [("17", True)]])
    results = combined_requests.completed_capture_requests(
        engine, ["17-0123abcd", "18-89abcdef"], deadline=float("inf")
    )
    assert [(index, output.request_id) for index, output in results] == [(1, "18"), (0, "17")]
    assert not engine.aborted


def test_deadline_only_aborts_requests_that_did_not_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = engine_with_events([[("18", True)], [("17", True)]])
    times = iter((1, 3))
    monkeypatch.setattr(combined_requests, "monotonic", lambda: next(times))
    results = combined_requests.completed_capture_requests(
        engine, ["17-0123abcd", "18-89abcdef"], deadline=2
    )
    assert [index for index, _output in results] == [1]
    assert engine.aborted == [(["17-0123abcd"], True)]


def test_unknown_final_output_is_an_error_instead_of_apparent_zero_yield() -> None:
    engine = engine_with_events([[("unrelated", True)]])
    with pytest.raises(ValueError, match="Unmatched final output"):
        list(
            combined_requests.completed_capture_requests(
                engine, ["17-0123abcd"], deadline=float("inf")
            )
        )
