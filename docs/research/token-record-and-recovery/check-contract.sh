#!/usr/bin/env bash
# CPU research probes; controls 27-28 remain unapproved. All responses are synthetic.
# Usage: bash check-contract.sh PYTHON DEEPSPEC_CHECKOUT OLD_GLM_CHECKOUT SCRATCH
# Create a separate Python 3.12 environment, then install these research pins there:
# uv pip install --python PATH/bin/python torch==2.9.0 tokenizers==0.22.1 Jinja2==3.1.6
# Pins were checked at https://pypi.org/pypi/{package}/{version}/json.
# The runner uses local assets and git objects; it never downloads model weights.
# Embedded Python keeps research-only ML dependencies outside the bootstrap package.
# Whole source hashes are checked before extracting audited functions/statements.
# No upstream imports, model construction, old conftest, or network client is run.
set -euo pipefail

if [[ $# -ne 4 ]]; then
	printf 'Usage: %s PYTHON DEEPSPEC_CHECKOUT OLD_GLM_CHECKOUT SCRATCH\n' "$0" >&2
	exit 2
fi
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
"$1" -I -B - "$repo" "$2" "$3" "$4" <<'PY'
"""Check pinned token assets and historical code on small synthetic CPU fixtures."""

import ast
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import textwrap
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

repo, deepspec, old_glm, scratch = map(Path, sys.argv[1:])
if sys.flags.optimize:
    raise SystemExit("Assertions must be enabled")
for package, expected in {"torch": "2.9.0", "tokenizers": "0.22.1", "Jinja2": "3.1.6"}.items():
    assert importlib.metadata.version(package) == expected, (package, expected)
print("ENV", platform.python_version(), platform.system(), platform.machine())
versions = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
print("DEPENDENCIES", json.dumps(versions, sort_keys=True))
torch.set_default_device("cpu")
torch.set_num_threads(1)
torch.manual_seed(0)


def verified_bytes(data, expected, label):
    """Reject source drift before parsing or executing any selected source."""
    digest = hashlib.sha256(data).hexdigest()
    assert digest == expected, (label, digest, expected)
    print("SOURCE", label, "sha256=" + digest)
    return data


def git_source(checkout, revision, path, expected):
    """Read an immutable git object, never the checkout's working files."""
    data = subprocess.check_output(["git", "-C", str(checkout), "show", f"{revision}:{path}"])
    return verified_bytes(data, expected, f"{revision}:{path}").decode()


def extract_functions(source, names, namespace):
    """Execute only the named, unchanged top-level function definitions."""
    nodes = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)
    for node in nodes:
        print("EXTRACT", node.name, f"lines={node.lineno}-{node.end_lineno}")
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "<verified-functions>", "exec"), namespace
    )
    return SimpleNamespace(**namespace)


assets = {}
for name, digest in {
    "chat_template.jinja": "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4",
    "tokenizer.json": "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
    "tokenizer_config.json": "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc",
    "generation_config.json": "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
}.items():
    assets[name] = verified_bytes(
        (repo / "reference/glm-5.3-flash" / name).read_bytes(),
        digest,
        "46a050bec13002ad29ee795c16e61cf4fa3c4a9c:" + name,
    )
deep_revision = "005e03b81cec38b7da6399833d609ee89a2587f2"
common_source = git_source(
    deepspec,
    deep_revision,
    "deepspec/modeling/dspark/common.py",
    "45273cf6c806cdb1ad249df3e3b4d4dd34be47e74ae342608f60ede39febd088",
)
model_source = git_source(
    deepspec,
    deep_revision,
    "deepspec/modeling/dspark/qwen3/modeling.py",
    "9ad90bcb926b32b5144e8a27816ef18b51e9e5ee083108c5fbd8f63bc92b3953",
)
recorder_path = "experiments/glm-drafter/scripts/data/generate_train_data_glm.py"
before_source = git_source(
    old_glm,
    "86e1d3a256ae3fb9346ab2dffb1949035681c588",
    recorder_path,
    "b865f9e1fa6e96c59833ca11d73bda80f18defc8ceafb297f6de0f320381a272",
)
after_source = git_source(
    old_glm,
    "1356aee0d9d72f3f768b721ee3b78cc7b8bb5306",
    recorder_path,
    "b18cd0b65edd3daf4403370c6c8370ed45a5425691e48ebc1c6c0512ddd2603e",
)

# This exercises the text-only branch, not Transformers' chat-template wrapper.
template = ImmutableSandboxedEnvironment(
    extensions=["jinja2.ext.loopcontrols"],
    trim_blocks=True,
    lstrip_blocks=True,
).from_string(assets["chat_template.jinja"].decode())
tokenizer = Tokenizer.from_str(assets["tokenizer.json"].decode())
generation = json.loads(assets["generation_config.json"])
stop_ids = generation["eos_token_id"]
assert stop_ids == [154820, 154827, 154829]
assert generation["pad_token_id"] == 154820
assert json.loads(assets["tokenizer_config.json"])["padding_side"] == "left"
assert [tokenizer.id_to_token(value) for value in stop_ids] == [
    "<|endoftext|>",
    "<|user|>",
    "<|observation|>",
]
added = {item["content"]: item for item in json.loads(assets["tokenizer.json"])["added_tokens"]}
assert [(added[tag]["id"], added[tag]["special"]) for tag in ("<think>", "</think>")] == [
    (154841, False),
    (154842, False),
]
messages = [
    {"role": "user", "content": "Synthetic question: quote <think>; café 你好."},
    {
        "role": "assistant",
        "reasoning_content": "Synthetic earlier reasoning: α.",
        "content": " \nSynthetic earlier answer.\t ",
    },
]
settings = {"reasoning_effort": "max", "clear_thinking": False, "tools": []}
history = template.render(messages=messages, add_generation_prompt=False, **settings)
expected_history = (
    "[gMASK]<sop><|system|>Reasoning Effort: Max"
    "<|user|>Synthetic question: quote <think>; café 你好."
    "<|assistant|><think>Synthetic earlier reasoning: α.</think>Synthetic earlier answer."
)
assert history == expected_history
history_ids = tokenizer.encode(history, add_special_tokens=False).ids
assert history_ids[-1] not in stop_ids
assert 154820 not in history_ids and 154829 not in history_ids
prompt = template.render(
    messages=messages + [{"role": "user", "content": "Synthetic next question."}],
    add_generation_prompt=True,
    **settings,
)
assert prompt == expected_history + "<|user|>Synthetic next question.<|assistant|><think>"
prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
assert prompt_ids[-1] == 154841
assert prompt_ids.count(154841) == 3
assert tokenizer.decode(prompt_ids, skip_special_tokens=False) == prompt
# The terminal ID below is deliberately supplied by the fixture, not by an engine.
completion_text = "Synthetic new reasoning.</think> \nSynthetic new answer: café 你好.\t "
completion_ids = tokenizer.encode(completion_text, add_special_tokens=False).ids + [154820]
assert 154841 not in completion_ids and 154842 in completion_ids
assert "</think>" in tokenizer.decode(completion_ids, skip_special_tokens=True)
ownership = [0] * len(prompt_ids) + [1] * len(completion_ids)
combined_ids = prompt_ids + completion_ids
assert combined_ids[len(prompt_ids) - 1] == 154841 and ownership[len(prompt_ids) - 1] == 0
assert combined_ids[-1] == 154820 and ownership[-1] == 1
padded_ids = [154820, 154820] + combined_ids
padding_mask = [0, 0] + [1] * len(combined_ids)
assert [value for value, keep in zip(padded_ids, padding_mask) if keep] == combined_ids
assert [value for value in padded_ids if value != 154820] != combined_ids
print("PASS tokenizer/template: retained reasoning; stripped answer; prompt-owned opening think;")
print("  no rendered terminal; synthetic completion ownership; EOS survives positional unpadding")
print(
    "TOKENS", json.dumps({"prompt": len(prompt_ids), "synthetic_completion": len(completion_ids)})
)

# Synthetic events illustrate assembly errors; this does not execute vLLM.
# These fixtures assume one output choice and an explicitly known stream mode.
cumulative_snapshots = [[17], [17, 17], [17, 17, 23]]
committed_ids = []
for event_ids in cumulative_snapshots:
    copied_ids = list(event_ids)
    assert copied_ids[: len(committed_ids)] == committed_ids
    committed_ids = copied_ids
assert committed_ids == [17, 17, 23] and committed_ids is not cumulative_snapshots[-1]
concatenated = [value for snapshot in cumulative_snapshots for value in snapshot]
assert concatenated == [17, 17, 17, 17, 17, 23] and concatenated != committed_ids
value_deduplicated = list(dict.fromkeys(committed_ids))
assert value_deduplicated == [17, 23] and value_deduplicated != committed_ids
delta_chunks = [[17], [17], [23]]
assert [value for chunk in delta_chunks for value in chunk] == committed_ids
assert delta_chunks[-1] == [23] and delta_chunks[-1] != committed_ids
print("PASS synthetic stream: copied cumulative replacement preserves [17,17,23]")
print("EXPECTED FAILURE synthetic assembly: concatenation=[17,17,17,17,17,23]; dedup=[17,23]")
print("EXPECTED LIMIT synthetic final delta=[23], not the full completion; no live engine")

common = extract_functions(
    common_source,
    [
        "build_anchor_candidate_mask",
        "sample_anchor_positions",
        "build_eval_mask",
    ],
    {"torch": torch},
)
loss_mask = torch.tensor([[0, 0, 1, 1, 1, 0]], dtype=torch.float32)
candidates = common.build_anchor_candidate_mask(seq_len=6, loss_mask=loss_mask)
assert candidates.tolist() == [[False, False, True, True, False]]
anchors, keep = common.sample_anchor_positions(
    seq_len=6,
    loss_mask=loss_mask,
    num_anchors=3,
    device=torch.device("cpu"),
)
assert anchors.tolist() == [[2, 3, 0]] and keep.tolist() == [[True, True, False]]
# Execute the actual teacher-indexing statements. The readout is an identity stub;
# marker values identify source positions and are not model states or logits.
alignment = textwrap.dedent("\n".join(model_source.splitlines()[431:472]))
assert alignment.startswith("label_offsets =") and alignment.rstrip().endswith(")")
print("EXTRACT qwen3.forward lines=432-472; identity readout; synthetic numbered teacher rows")
scope = {
    "torch": torch,
    "self": SimpleNamespace(block_size=4, compute_logits=lambda rows: rows),
    "device": torch.device("cpu"),
    "seq_len": 6,
    "anchor_positions": anchors,
    "block_keep_mask": keep,
    "input_ids": torch.tensor([[10, 11, 12, 13, 14, 15]]),
    "target_last_hidden_states": torch.tensor([0, 1, 2, 3, 4, 5]).reshape(1, 6, 1),
    "loss_mask": loss_mask,
    "build_eval_mask": common.build_eval_mask,
}
exec(compile(alignment, "<verified-qwen3-alignment>", "exec"), scope)
assert scope["eval_mask"].tolist() == [
    [[True, True, False, False], [True, False, False, False], [False, False, False, False]]
]
assert scope["target_ids"][scope["eval_mask"]].tolist() == [13, 14, 14]
assert scope["aligned_target_logits"].squeeze(-1)[scope["eval_mask"]].tolist() == [2, 3, 3]
single_anchors, single_keep = common.sample_anchor_positions(
    seq_len=4,
    loss_mask=torch.tensor([[0, 0, 1, 0]]),
    num_anchors=2,
    device=torch.device("cpu"),
)
assert single_anchors.tolist() == [[0, 0]] and not single_keep.any()
# Even if a later position becomes valid again, supervision cannot cross a gap.
gap_labels = torch.tensor([[[2, 3, 4, 5]]])
gap_mask = common.build_eval_mask(
    seq_len=6,
    loss_mask=torch.tensor([[0, 1, 1, 0, 1, 1]]),
    label_indices=gap_labels,
    safe_label_indices=gap_labels,
    block_keep_mask=torch.tensor([[True]]),
)
assert gap_mask.tolist() == [[[True, False, False, False]]]
print("PASS DSpark: anchors=[2,3]; supervised positions=[[3,4],[4]]; teacher rows=[[2,3],[3]]")
print("PASS one-token completion: no successor example; gap and dummy blocks stay masked")
print("NOTE first completion is the target-generated anchor in inspected inference; intentional")

before = extract_functions(
    before_source,
    [
        "count_lines",
        "find_resume_offset",
        "resolve_resume_state",
    ],
    {"os": os},
)
after_namespace = {"os": os, "json": json, "THINK_OPEN": "<think>", "THINK_CLOSE": "</think>"}
after = extract_functions(
    after_source,
    [
        "count_lines",
        "truncate_partial_line",
        "collect_done_indices",
        "resolve_resume_state",
        "build_query_kwargs",
        "build_inline_assistant",
        "call_sglang",
        "error_sample",
        "compute_context_length",
        "write_finished_result",
    ],
    after_namespace,
)
with tempfile.TemporaryDirectory(prefix="contract-", dir=scratch) as directory:
    output = Path(directory) / "output.jsonl"
    errors = Path(directory) / "errors.jsonl"
    complete = b'{"input_index":4}\n{"input_index":1}\n'
    output.write_bytes(complete)
    errors.write_bytes(b'{"input_index":3,"status":"error"}\n')
    args = SimpleNamespace(resume=True, output_file_path=str(output))
    offset, mode = before.resolve_resume_state(args, 6, str(errors))
    assert (offset, mode) == (3, "a")
    old_remaining = set(range(offset, 6))
    done = {1, 3, 4}
    assert old_remaining & done == {3, 4}
    assert set(range(6)) - done - old_remaining == {0, 2}
    print("EXPECTED FAILURE old line-count resume: duplicate=[3,4], skipped=[0,2]")
    output.write_bytes(complete + b'{"input_index":2')
    assert before.find_resume_offset(str(output), str(errors))[0] == 4
    repaired, mode = after.resolve_resume_state(args, str(errors))
    assert repaired == done and mode == "a" and output.read_bytes() == complete
    assert sorted(set(range(6)) - repaired) == [0, 2, 5]
    assert after.resolve_resume_state(args, str(errors)) == (done, "a")
    assert output.read_bytes() == complete
    print("PASS input_index repair: remaining=[0,2,5]; torn tail removed; second resume unchanged")
    output.write_bytes(complete + b'broken interior row\n{"input_index":5}\n')
    assert after.collect_done_indices(str(output), str(errors)) == {1, 3, 4, 5}
    print("EXPECTED LIMIT repair skips interior corruption; error rows count as done")

# Replace only the external client: one successful response, then a turn exception.
response = SimpleNamespace(
    usage=SimpleNamespace(completion_tokens=7, prompt_tokens=11),
    choices=[
        SimpleNamespace(
            message=SimpleNamespace(
                reasoning_content="Synthetic retained reasoning",
                content="Synthetic generated first answer",
            )
        )
    ],
)
create = Mock(side_effect=[response, RuntimeError("synthetic second-turn failure")])
after_namespace["OpenAI"] = Mock(
    return_value=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
)
args = SimpleNamespace(
    model="synthetic-no-model",
    max_tokens=32,
    temperature=1.0,
    top_p=0.95,
    repetition_penalty=None,
    top_k=None,
    min_p=None,
    reasoning_effort="max",
    clear_thinking=False,
)
original = [
    {"role": "user", "content": "Synthetic first question"},
    {"role": "assistant", "content": "Synthetic source answer, not generated"},
    {"role": "user", "content": "Synthetic second question"},
]
result = after.call_sglang(args, "unused.invalid", {"conversations": original})
assert create.call_count == 2
assert result["status"] == "error" and result["error"] == "synthetic second-turn failure"
assert (
    "Synthetic generated first answer" in create.call_args_list[1].kwargs["messages"][1]["content"]
)
assert result["conversations"] == original
future = Future()
future.set_result(result)
success_stream, error_stream = io.StringIO(), io.StringIO()
stats = dict(completion_tokens=0, prompt_tokens=0, reasoning_tokens=0, errors=0)
after.write_finished_result(future, success_stream, error_stream, stats)
persisted = json.loads(error_stream.getvalue())
assert success_stream.getvalue() == "" and persisted["conversations"] == original
assert "Synthetic generated first answer" not in error_stream.getvalue()
assert "_usage" not in persisted and stats["completion_tokens"] == 7
print(
    "EXPECTED FAILURE recorder: first generated answer reached next request but not saved error row"
)
print("EXPECTED LIMIT writer: usage counted in memory, then removed from saved row")
print("PASS all CPU probes matched expectations; no contract approval or runtime qualification")
print(
    "LIMITS: no Modal persistence, engine stop IDs, GLM logits, model weights, or GPU performance"
)
PY
