"""Exercise visible-artifact witnesses, including deceptive near misses and archived native IDs."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gpu.modal_workers.calibration_continuity import visible_witness
from gpu.modal_workers.calibration_contract import file_sha, read_json, sha
from gpu.modal_workers.calibration_history import Renderer
from gpu.modal_workers.calibration_queue import load_queue, stage_queues
from gpu.modal_workers.calibration_readback import REFERENCE_ASSETS

_FORTRAN = """program numbers
implicit none
integer, parameter :: n=50
real :: values(n)
real :: tmp
integer :: i
do i = 1, n
  call random_number(tmp)
  values(i) = tmp * 100
end do
do i = 1, n
  write(*,*) values(i)
end do
end program numbers"""
_JAVA = """class Vehicle {}
class Car extends Vehicle { public Car(int speed) { super(); } }
class Demo { public static void main(String[] args) { Car car = new Car(12); } }"""
_DART = """int factorial(int n) {
  if (n <= 1) { return 1; }
  return n * factorial(n - 1);
}
void main() { print(factorial(5)); }"""
_SHELL = (
    '#!/bin/sh\nset -eu\n# Count the input lines\nfile="$1"\n'
    'count=$(wc -l < "$file")\necho "Lines: $count"'
)
_SHELL_USER = (
    "Can you also show me how to write the count into a new file, "
    "instead of just displaying it in the terminal?"
)
_SHELL_OPEN = (
    "Use Unix shell to write a program that counts the number of lines in a given text file."
)
_SAMPLE = "\n## Sample output\n\n```\n1: 12.2\n2: 47.6\n...\n50: 91.0\n```"
_SORT = """do i = 1, n-1
do j = i+1, n
if (values(i) > values(j)) then
tmp = values(i)
values(i) = values(j)
values(j) = tmp
end if
end do
end do
"""
_SORTED_FORTRAN = _FORTRAN.replace("integer :: i", "integer :: i,j").replace(
    "do i = 1, n\n  write", _SORT + "print *, 'Sorted values:'\ndo i = 1, n\n  write"
)


def _witness(row: int, language: str, code: str, sample: str = "") -> str | None:
    return visible_witness(
        {"source_row": row, "user_ordinal": 1},
        [
            {"role": "user", "content": _SHELL_OPEN},
            {
                "role": "assistant",
                "content": f"Program:\n```{language}\n{code}\n```\n{sample}\nExplanation.",
            },
            {
                "role": "user",
                "content": _SHELL_USER if language == "sh" else "Original source address above.",
            },
        ],
    )


@pytest.mark.parametrize(
    ("row", "tag", "code", "witness"),
    [
        (1067826, "fortran", _FORTRAN, "fortran-50-random-values-printed"),
        (1067826, "f90", _SORTED_FORTRAN, "fortran-50-random-values-printed"),
        (1221746, "java", _JAVA, "visible-instantiable-java-car-subclass"),
        (1105950, "dart", _DART, "visible-dart-factorial-recurses-to-base-case"),
        (901343, "sh", _SHELL, "visible-program-counts-lines-to-stdout"),
    ],
)
def test_program_witness_uses_actual_visible_statements(
    row: int, tag: str, code: str, witness: str
) -> None:
    assert _witness(row, tag, code, _SAMPLE if tag in ("fortran", "f90") else "") == witness


@pytest.mark.parametrize(
    ("row", "tag", "code", "tail"),
    [
        (1067826, "fortran", _FORTRAN.replace("n=50", "n=49"), _SAMPLE),
        (1067826, "fortran", _FORTRAN.replace("values(i) = tmp", "values(i) = 0"), _SAMPLE),
        (
            1067826,
            "fortran",
            _FORTRAN.replace("write(*,*) values(i)", "! write(*,*) values(i)"),
            "",
        ),
        (1067826, "fortran", _FORTRAN.replace("write(*,*)", "write(10,*)"), ""),
        (1067826, "f90", _SORTED_FORTRAN.replace("values(j) = tmp", "values(j) = 0"), _SAMPLE),
        (1067826, "fortran", _FORTRAN, _SAMPLE.replace("2: 47.6", "call random_number(fake)")),
        (
            1067826,
            "fortran",
            _FORTRAN,
            _SAMPLE.replace("Sample output", "Alternative implementation"),
        ),
        (1067826, "fortran", _FORTRAN, "\n```fortran\nprogram other\nend program\n```"),
        (1221746, "java", _JAVA.replace("class Car", "abstract class Car"), ""),
        (
            1221746,
            "java",
            _JAVA.replace("class Car extends Vehicle", "class Truck extends Vehicle"),
            "",
        ),
        (1221746, "java", _JAVA.replace("public Car", "private Car"), ""),
        (1221746, "java", _JAVA.replace("new Car(12)", 'new Car("sedan")'), ""),
        (1221746, "java", _JAVA.replace("new Car(12)", "new Car(12, 13)"), ""),
        (1221746, "java", "/*\n" + _JAVA + "\n*/", ""),
        (1105950, "dart", _DART.replace("n - 1", "n + 1"), ""),
        (1105950, "dart", _DART.replace("return 1;", "return 0;"), ""),
        (1105950, "dart", _DART.replace("n * factorial(n - 1)", "n /* factorial(n - 1) */"), ""),
        (901343, "sh", "echo 'wc -l < \"$1\"'", ""),
        (
            901343,
            "sh",
            _SHELL.replace('echo "Lines: $count"', 'echo "Lines: $count" > out.txt'),
            "",
        ),
        (901343, "sh", _SHELL.replace('wc -l < "$file"', 'wc -l < "$unrelated"'), ""),
        (1067827, "fortran", _FORTRAN, _SAMPLE),
    ],
)
def test_wrong_artifact_is_held(row: int, tag: str, code: str, tail: str) -> None:
    assert _witness(row, tag, code, tail) is None


def test_facts_asserted_by_the_followup_need_more_than_a_topic_match() -> None:
    messages = [
        {"role": "user", "content": "Garden soil."},
        {"role": "assistant", "content": "Garden tools are useful."},
        {
            "role": "user",
            "content": (
                "Oh, I see. So how can I determine the pH of the soil in my garden? "
                "Is there a test kit or something I can use?"
            ),
        },
    ]
    address = {"source_row": 1284253, "user_ordinal": 1}
    assert visible_witness(address, messages) == "reviewed-self-contained-question"
    messages[-1]["content"] = (
        "Thanks for recommending a soil test kit. How should I apply those results?"
    )
    assert visible_witness(address, messages) is None


def test_archived_fortran_reply_reproduces_all_5245_successor_ids_without_a_review(
    tmp_path: Path,
) -> None:
    batch_name = os.environ.get("GLM_CALIBRATION_BATCH")
    if not batch_name:
        pytest.skip(
            "Set GLM_CALIBRATION_BATCH to the local release beside historical run evidence."
        )
    for lib in ("duckdb", "tokenizers", "jinja2"):
        pytest.importorskip(lib)
    batch = Path(batch_name).resolve()
    history = batch.parents[2] / "runs/glm53-arm-a-native-trainer-qualification/retry-02"
    review = read_json(history / "followup-review.json")
    saved = read_json(history / "held-followup-input.json")
    stage_queues(batch, tmp_path / "queues")
    queue = load_queue(tmp_path / "queues/shard-01.json")
    (family,) = (family for family in queue.families if family[0].source_row == 1067826)
    marker = history / "live-readback" / f"{family[0].family_id}-t0.committed.json"
    raw_path = marker.with_name(read_json(marker)["raw_file"])
    assert file_sha(raw_path) == review["raw_file_sha256"] == read_json(marker)["raw_sha256"]
    raw = read_json(raw_path)
    ancestors = [
        (
            file_sha(marker),
            {"prompt_token_ids": raw["prompt_token_ids"], "output_token_ids": raw["generated_ids"]},
        )
    ]
    renderer = Renderer(REFERENCE_ASSETS)
    prepared = renderer.prepare(family[:2], ancestors, owner={}, decision=None)
    visible = renderer._reply(ancestors[0][1])["content"]
    assert sha(visible.encode()) == review["visible_answer_sha256"]
    assert prepared.continuity == "reviewed-fortran-50-random-values-printed-with-sample-output"
    assert len(prepared.ids) == 5245
    assert prepared.ids == saved["prompt_token_ids"]
    assert visible.strip() in renderer.tokenizer.decode(prepared.ids, skip_special_tokens=False)
