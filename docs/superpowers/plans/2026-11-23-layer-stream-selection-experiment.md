# GLM-5.3-Flash Layer- and Stream-Selection Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan wave-by-wave and task-by-task. Parallel tasks in each wave run in isolated per-task Git worktrees (one fresh implementer + one fresh task reviewer per task) and integrate cleanly between waves. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, qualify, and execute the full four-stage GLM-5.3-Flash (`glm5_next`) layer- and stream-selection experiment on Modal using parallelized subagent-driven development and parallel Modal GPU waves, producing real Stage 2 probe rankings, real Stage 3 8-arm acceptance tables, and real Stage 4 vLLM wall-clock speedup numbers under a hard `$1,000.00` experiment-only Modal budget stop.

**Architecture:** Lock all shared repository configuration once in Wave 0 so every subsequent coding wave touches 100% disjoint files across isolated per-task Git worktrees (`Wave 1`: 6 parallel core modules, `Wave 2`: 5 parallel Layer-3 modules plus shared Modal/Stage-1 worker, `Wave 3`: 3 parallel Stage 2/3/4 GPU workers built concurrently while Milestone 1 runs live on Modal). Pair CPU-verified core modules in `glm_flash_drafter/` (downward-only `.importlinter` DAG, `>= 95%` branch coverage locally) with thin runnable Modal GPU apps in `gpu/modal_workers/`, enforcing the `$1,000.00` experiment-only budget via a single-writer local `BudgetLedger` that pre-reserves entire parallel GPU waves (`reserve_wave`) and caps every container's Modal `timeout` from remaining budget.

**Tech Stack:** Python 3.12+ stdlib for CPU-verified core modules (`glm_flash_drafter/`); audited Modal GPU runtime (`gpu/requirements-gpu.in` with `torch`, `transformers` at `50e35cc`, `safetensors`, `fla`, `causal-conv1d`, `vllm >= 0.29.0` nightly, `flashinfer >= 0.6.18`, `modal` Volume v2) for runnable workers in `gpu/modal_workers/`; `ruff`, `mypy --strict`, `pytest` (`>= 95%` branch coverage), `complexipy`, `vulture`, `deptry`, `import-linter`, `markdownlint-cli2`, `typos`, and `lychee` for gates.

**Spec:** `docs/research/layer-stream-selection-plan-inputs.md` (alongside locked contracts in `docs/target-contract.md`, `docs/research/first-drafter-recommendation.md`, `CONTEXT.md`, and `UPSTREAMS.toml`).

## Global Constraints

- Target model is `zai-org/GLM-5.3-Flash` (`glm5_next`, revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`): `45` decoder layers (`0..44`), `H = 4096`, `V = 154880`, `hc_mult = 4`, dense FFNs at `0..2`, MoE FFNs at `3..44` (`288` routed, `8` active, `1` shared), `34` KDA layers and `11` DSA layers (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43`, `top_k = 2048`, `pool_size = 4`), final decoder `44` is MoE KDA.
- Pinned snapshots (`reference/**`, `upstream/**`) remain byte-identical (`python -m glm_flash_drafter` must pass); never edit frozen upstream files.
- Canonical terms (`CONTEXT.md`): `B_k` is the raw 4-stream output hidden state after decoder `k - 1`, `M_k` is its unweighted stream mean in captured dtype, and `R45` is `norm(M45)`. Always distinguish `feature cache` from `inference state`.
- User-confirmed zero-indexed custom arms keep `43` (omitting `44`): Arm E `2 41 42 43` (`[M3, M42, M43, M44]`), Arm F `2 3 41 42 43` (`[M3, M4, M42, M43, M44]`), Arm G `41 42 43` (`[M42, M43, M44]`). Combined with approved Issue #3 control H (`[M20, M28, M32, M36, M40, M44]`) and report arms A (`[M43, M44, M45]`), B (`[M9, M18, M27, M36, M45]`), C (Stage 2 probe-selected, `3-5` width units), and D (`[B45.S0..S3, B30.S0]`), Stage 3 runs up to `8` logical arms (deduplicating C on exact feature and preprocessing identity).
- Approved Issue #3 drafter contract: `5` dense layers, `H = 4096`, SiLU MLP `12288`, `64` Q/KV heads (`head_dim = 64`), full-head RoPE (`theta = 10000`), `8` proposals (`anchor + 7 masks`, internal mask `154856`), same-document window `a - 2048 <= t < a`, rank-`256` Markov head, confidence head, copied frozen `embed_tokens` + `lm_head` + separate `teacher_norm` applied once to raw `M45`, loss `0.1 * CE(teacher_argmax) + 0.9 * true_TV + 1.0 * conf_BCE` (`true_TV = 0.5 * L1`), `exp(-j/4)` weights, valid-position-count denominator, stop tokens `154820`, `154827`, `154829`.
- Approved Issue #4 generation policy: OpenPerfectBlend (`af60f3c...`), `40%` code / `30%` math / `20%` other STEM / `10%` chat-instructions, sequential regeneration at `temperature=1.0`, `top_p=0.95`, `reasoning_effort=max`, `clear_thinking=false`, `80/10/10` prompt-family split (seed `42`), exact unpadded engine token IDs (no parsed-text retokenization fallback), durable per-turn journal.
- Stage 1a and Stage 4 serving engine is vLLM (primary); custom separate-stream vLLM hooks are built only if Arm D places in Stage 3 top two. Modal floors: `4xH200` (`$18.1584/hr`) for Stages 1a and 4, `4xB200` (`$24.9984/hr`, or qualified `4xH200`) for Stage 1b, `1xH100` (`$3.9492/hr`) or `1xH200` (`$4.5396/hr`) with selective `2.54 GB` frozen loading for Stages 2 and 3, explicit Modal Volume v2 (`$0.09/GiB-month`), and seven spend gates.
- Hard `$1,000.00` experiment-only Modal budget stop: every Modal job uses `experiment_id = "glm53-layer-stream-exp1"`. The single local controller pre-reserves entire parallel waves (`reserve_wave`), sets each container's `timeout` from its per-run cap, records actual GPU + CPU/RAM + incremental experiment-volume storage on exit, and stops for explicit user approval before exceeding `$1,000.00`. Unrelated Modal apps and historical volumes (`1,174.38 GiB`) are never counted.
- Repository gates and delegation: Python `>= 3.12`, `ruff check .` (`select = ALL`, Google docstrings, line length `100`, no `TODO`/`FIXME`), `ruff format --check .`, `mypy .` (`strict = true`, `warn_unreachable = true`), `pytest` (`branch = true`, `>= 95%` coverage on `glm_flash_drafter`), `complexipy` (`<= 15`), `./effective-lines-gate.sh` (`<= 1000` effective lines), `lint-imports`, `vulture`, `deptry`, `markdownlint-cli2`, `typos`, `lychee`. Dispatch implementer subagents on `google/gemini-4-neon#medium`, per-task reviewers on `google/gemini-4-neon#high`, and final whole-branch review plus round 4-5 fix escalations on `google/gemini-4-neon#xhigh`. Never touch sibling worktree `4-dataset-training-contract`.

## Review Focus

1. **Final-layer post-norm replacement (`B45` vs `R45`)**: `output_hidden_states=True` overwrites entry `45` with collapsed, RMSNormed `last_hidden_state` `[B, T, 4096]`, silently destroying Arm D's four streams and double-normalizing raw `M45`. Pinned in Task 5 (`test_capture_session_rejects_collapsed_final_tensor`, `test_verify_final_boundary_parity_checks_captured_dtype_mean`).
2. **Parallel Modal wave budget overrun, runaway timeout, or unrelated billing leakage**: Fanning out 4-8 Modal containers at once can exceed `$1,000.00` or race on `budget.json` unless one local controller atomically pre-reserves the whole wave, caps per-container timeout, and rejects unrelated `experiment_id`s. Pinned in Task 2 (`test_budget_ledger_stops_at_1000_ignores_other_experiments_and_caps_timeout`, `test_reserve_wave_enforces_aggregate_cap_across_parallel_containers`).
3. **Oversized sequence (`65k-98k`) queue blowout and PAD == EOS truncation corruption**: One `98,304`-token record at `49` vectors uses `36.75 GiB` (upstream 128-record queue = `3,136 GiB`), and GLM shares `pad_token_id == eos_token_id` so value-based stripping truncates real completions. Pinned in Task 3 (`test_byte_budget_queue_blocks_oversized_backlog`, `test_writer_flushes_single_oversized_sample_cleanly`, `test_reader_view_copies_only_requested_slots`) and Task 4 (`test_strip_padding_by_length_preserves_real_eos_and_stop_tokens`, `test_journal_rejects_attempt_without_engine_token_ids`).
4. **Width-unit budget cheating (`concat4` as 1 feature), redundant means, and step-0 anchor leakage in Stage 2 probes**: Counting `concat4` (`16,384`) as 1 feature blows past the 3-5 unit cap (`49,152`), adding `mean` beside `S0..S3` adds zero information, and unconditioned `f_{a-1} -> p_a` leaks known anchor `x_a`. Pinned in Task 8 (`test_width_unit_budget_counts_concat4_as_four_and_blocks_redundant_mean`, `test_probe_alignment_predicts_a_plus_1_through_a_plus_8_with_anchor`).
5. **Cross-document attention leakage, microbatch mean-of-means loss skew, and online marginal-vs-conditional denominator conflation**: Missing `a - 2048 <= t < a` / document isolation leaks forbidden context, averaging unequal-count microbatch means skews Issue #3's objective, and `accepted_at_pos / proposals_at_pos` measures marginal survival rather than conditional acceptance (while stop cycles emit no bonus token). Pinned in Task 6 (`test_document_window_mask_blocks_cross_doc_and_beyond_2048`), Task 9 (`test_valid_count_accumulation_matches_unsplit_batch`), and Task 11 (`test_acceptance_breakdown_separates_survival_conditional_and_stop_bonus`).

---

## Subagent-Driven Parallel Execution Protocol

This plan executes via `subagent-driven-development` with conflict-free wave parallelism across both code subagents and Modal GPU containers.

### Isolated worktree loop (code waves)

1. **Setup once:** Initialize the SDD workspace via `bash <sdd-skill>/scripts/sdd-workspace <plan-path>`, create `<workspace>/progress.md`, and run the preflight scan in `layer-stream-selection-research`.
2. **Wave fan-out (zero shared files):** For each parallel task `N` in a wave, the controller creates one isolated worktree from the integration branch `HEAD` (`git worktree add ~/worktrees/glm-5.3-flash-drafter/sdd-task-N -b sdd-task-N HEAD`), extracts the task brief via `scripts/task-brief`, and dispatches ALL tasks in the wave in parallel (`google/gemini-4-neon#medium`, one fresh implementer per worktree, no sub-subagents).
3. **Parallel per-task reviews:** As each implementer returns `DONE`, generate its `review-package` diff from its own worktree `BASE..HEAD` and dispatch a fresh task reviewer (`google/gemini-4-neon#high`) in parallel. Run fix loops inside that task's own worktree without blocking siblings.
4. **Sequential wave integration & cleanup:** Once every task in the wave passes spec + quality review, cherry-pick/merge each `sdd-task-N` branch into `layer-stream-selection-research`, run the full local gate (`pytest -v && ruff check . && mypy . && ./effective-lines-gate.sh && python -m glm_flash_drafter`), remove the temporary `sdd-task-N` worktrees and branches, update `progress.md`, and launch the next wave.

### Wave parallelism schedule (18 tasks in 8 waves)

```mermaid
flowchart TD
    W0["Wave 0 (1 seq): T1 features.py + ALL shared repo config"]
    W1["Wave 1 (6 PARALLEL subagents): T2 budget+CLI | T3 feature_cache | T4 regen | T5 target_adapter | T6 drafter | T7 objectives"]
    W2["Wave 2 (5 PARALLEL subagents): T8 probe_screen | T9 trainer | T10 offline_eval | T11 serving_eval | T12 Modal common + stage1_capture"]
    W3C["Wave 3 Code (3 PARALLEL subagents): T13a stage2_probes | T13b stage3_train | T13c stage4_vllm"]
    W3M["Wave 3 LIVE MODAL (overlapped): T14 Gate 0 -> 500k regen -> 100k smoke -> 500k Tier A cache"]
    W4["Wave 4 LIVE MODAL (4-8 PARALLEL 1xH100): T15 Gate 2 -> parallel Stage 2 probes & 3-seed check -> Candidate C"]
    W5["Wave 5 LIVE MODAL (7 PARALLEL 1xH100/H200): T16 Tier B -> Gate 3a Arm H -> 7 parallel arms + parallel offline eval"]
    W6["Wave 6 LIVE MODAL (single 4xH200): T17 Optional Arm D hook -> Gate 4a rollback -> Stage 4 interleaved benchmark"]
    W7["Wave 7 Closeout: T18 CONTEXT.md + ADR-0001 + results report -> Neon xhigh final whole-branch review"]

    W0 --> W1 --> W2
    W2 --> W3C
    W2 --> W3M
    W3C --> W4
    W3M --> W4
    W4 --> W5 --> W6 --> W7
```

| Wave | Units | Max concurrency | Why parallel or why serialized |
| --- | --- | --- | --- |
| Wave 0 (T1) | Shared config + `features.py` | 1 (serial) | Locks `.importlinter`, `pyproject.toml`, `.gitignore`, `gpu/requirements-gpu.in` once so Waves 1-3 touch 100% disjoint files |
| Wave 1 (T2-T7) | `budget`, `feature_cache`, `regeneration`, `target_adapter`, `drafter`, `objectives` | **6 parallel subagents** | Consume only Wave 0 (`features`/`references`/stdlib); disjoint files in 6 isolated worktrees |
| Wave 2 (T8-T12) | `probe_screen`, `trainer`, `offline_eval`, `serving_eval`, `modal_workers/{common,stage1_capture}` | **5 parallel subagents** | Consume only Wave 0-1 interfaces; disjoint files in 5 isolated worktrees |
| Wave 3 (T13a-c + T14) | 3 GPU workers overlapped with live Milestone 1 Modal run | **3 parallel subagents + 1 live Modal run** | Stage 1 Modal needs only `stage1_capture.py` (Wave 2), eliminating idle wait while building Stages 2-4 workers |
| Wave 4 (T15, Modal) | Stage 2 singletons, greedy rounds, and 3 finalist seeds via `.map()` | **4-8 parallel `1xH100` containers** | Read-only Tier A shards; single local controller pre-reserves round via `reserve_wave` (`4x-8x` faster at same dollar cost) |
| Wave 5 (T16, Modal) | After Tier B and Gate 3a (Arm H), remaining 6-7 arms + 8 offline evals | **Up to 7 parallel `1xH100`/`1xH200` containers** | Read-only Tier B + `base_init.pt`, isolated `/vol/checkpoints/<arm>/`; pre-reserved via `reserve_wave` (`~7x` faster at same cost) |
| Wave 6 (T17, Modal) | Gate 4a rollback + Stage 4 interleaved speedup benchmark | 1 (`4xH200`, serial) | Interleaved target-only, finalists, and MTP must share one node to avoid hardware drift and `$72+/hr` concurrent spend |
| Wave 7 (T18) | Governance + results report + final review | 1 (serial) | Consolidates measured Wave 3-6 artifacts, then runs `google/gemini-4-neon#xhigh` whole-branch review |

---

## Wave 0: Shared Foundation (Sequential)

### Task 1: Canonical Feature Manifests, 8-Arm Registry & Shared Repo Config

**Files:**

- Create: `glm_flash_drafter/features.py`, `gpu/__init__.py`, `gpu/modal_workers/__init__.py`, `gpu/requirements-gpu.in`
- Modify: `.importlinter:13-25`, `pyproject.toml`, `.gitignore`
- Test: `tests/test_features.py`

**Interfaces:**

- Consumes: none (stdlib only)
- Produces: `NUM_DECODER_LAYERS = 45`, `HIDDEN_SIZE = 4096`, `VOCAB_SIZE = 154880`, `HC_MULT = 4`, `DSA_DECODER_INDICES`, `DENSE_FFN_DECODER_INDICES`, `StreamMode`, `FeatureSlot(decoder_index, stream_mode, normalization="none")` (`boundary_index`, `width_units`, `slot_id`), `FeatureSet(name, slots)` (`total_width_units`, `projected_input_dim`, `decoder_indices`), `CapturePoolPlan(full_stream_decoders, mean_only_decoders, teacher_decoder=44)` (`total_vectors_per_token`), `CANONICAL_ARMS`, `build_capture_pool_plan(full_stream_control=False)`, `deduplicate_arms(arms)`

- [ ] **Step 1: Write the failing test**

```python
from glm_flash_drafter.features import (
    CANONICAL_ARMS, FeatureSet, FeatureSlot, build_capture_pool_plan, deduplicate_arms,
)


def test_canonical_arms_match_zero_indexed_contract_and_widths():
    assert CANONICAL_ARMS["H"].decoder_indices == (19, 27, 31, 35, 39, 43) and CANONICAL_ARMS["H"].projected_input_dim == 24_576
    assert CANONICAL_ARMS["A"].decoder_indices == (42, 43, 44) and CANONICAL_ARMS["B"].decoder_indices == (8, 17, 26, 35, 44)
    assert [s.slot_id for s in CANONICAL_ARMS["D"].slots] == ["B45.S0", "B45.S1", "B45.S2", "B45.S3", "B30.S0"]
    assert CANONICAL_ARMS["E"].decoder_indices == (2, 41, 42, 43) and CANONICAL_ARMS["F"].decoder_indices == (2, 3, 41, 42, 43)
    assert CANONICAL_ARMS["G"].decoder_indices == (41, 42, 43) and FeatureSlot(44, "concat4").width_units == 4


def test_capture_pool_plan_and_deduplication():
    mixed = build_capture_pool_plan(full_stream_control=False)
    assert mixed.full_stream_decoders == (2, 3, 8, 17, 26, 29, 31, 35, 41, 42, 43, 44)
    assert mixed.mean_only_decoders == (19, 27, 39) and mixed.total_vectors_per_token == 52
    full = build_capture_pool_plan(full_stream_control=True)
    assert len(full.full_stream_decoders) == 15 and full.total_vectors_per_token == 61
    assert len(deduplicate_arms([CANONICAL_ARMS["G"], FeatureSet("C", CANONICAL_ARMS["G"].slots)])) == 1
    assert len(deduplicate_arms([CANONICAL_ARMS["G"], FeatureSet("C", tuple(reversed(CANONICAL_ARMS["G"].slots)))])) == 2
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_features.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `features.py` and lock all shared repo config files once** — Implement frozen dataclasses (`FeatureSlot`, `FeatureSet`, `CapturePoolPlan`, `CANONICAL_ARMS` with Arm D at `B30.S0`, `build_capture_pool_plan`, `deduplicate_arms`). Write `gpu/requirements-gpu.in` (`torch`, `transformers @ git+https://github.com/huggingface/transformers.git@50e35cc0ca18ec19b80653690de553e6decf74f5`, `safetensors`, `vllm>=0.29.0`, `flashinfer-python>=0.6.18`, `flash-linear-attention`, `causal-conv1d`, `modal`). Update `.importlinter:16-18` with the 5 downward parenthesized layers (`__main__` > `serving_eval:offline_eval:trainer:probe_screen` > `drafter:target_adapter:regeneration` > `feature_cache:objectives:budget` > `features:references`). Add `[project.optional-dependencies] gpu` and mypy overrides in `pyproject.toml`, and `artifacts/runs/` in `.gitignore`.
- [ ] **Step 4: Verify** — Run: `pytest -v && ruff check . && mypy . && python -m glm_flash_drafter` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/features.py gpu/__init__.py gpu/modal_workers/__init__.py gpu/requirements-gpu.in .importlinter pyproject.toml .gitignore tests/test_features.py && git commit -m "feat: add canonical feature manifests, 8-arm registry, and shared repo config"`

---

## Wave 1: Six Core Modules in Parallel (6 Isolated Subagents)

Dispatch Tasks 2-7 simultaneously in 6 isolated worktrees branched from Wave 0 `HEAD`; review in parallel, then merge sequentially and run full local gates.

### Task 2 [Wave 1 — Parallel]: Experiment-Only `$1,000.00` `BudgetLedger`, `reserve_wave`, Spend Gates & CLI

**Files:**

- Create: `glm_flash_drafter/budget.py`
- Modify: `glm_flash_drafter/__main__.py:1-10`
- Test: `tests/test_budget.py`

**Interfaces:**

- Consumes: `verify_references` from `glm_flash_drafter.references`
- Produces: `DEFAULT_EXPERIMENT_ID = "glm53-layer-stream-exp1"`, `DEFAULT_BUDGET_CAP_USD = 1000.0`, `SPEND_GATES` (7 ordered gates), `StageTopology`, `MODAL_TOPOLOGIES`, `compute_run_cost_usd(stage, elapsed_seconds, cpu_cores=0, ram_gib=0.0) -> float`, `estimate_storage_monthly_usd(volume_gib) -> float`, `BudgetCapExceededError`, `BudgetLedger(ledger_path, experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=1000.0)` (`reserve_run`, `reserve_wave`, `record_actual`, `approve_cap_increase`, `summary`), `GateLedger(ledger_path)` (`record_pass`, `assert_prerequisite_passed`), CLI subcommands (`verify-references` default preserving `"Pinned reference checksums verified."`, `budget-status`, `gate-status`)

- [ ] **Step 1: Write the failing tests (Review Focus #2)**

```python
import math
from pathlib import Path
import pytest
from glm_flash_drafter.budget import (
    DEFAULT_EXPERIMENT_ID, MODAL_TOPOLOGIES, SPEND_GATES, BudgetCapExceededError,
    BudgetLedger, GateLedger, compute_run_cost_usd, estimate_storage_monthly_usd,
)


def test_budget_ledger_stops_at_1000_ignores_other_experiments_and_caps_timeout(tmp_path: Path):
    ledger = BudgetLedger(tmp_path / "budget.json", experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=1000.0)
    with pytest.raises(ValueError, match="unrelated experiment_id"):
        ledger.reserve_run("other_1", "stage_1a", 500.0, experiment_id="other-modal-app")
    assert ledger.summary().spent_usd == 0.0
    timeout_s = ledger.reserve_run("run_1", "stage_1a", 600.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    assert 0 < timeout_s <= int(600.0 / MODAL_TOPOLOGIES["stage_1a"].hourly_rate_usd * 3600)
    ledger.record_actual("run_1", 3600.0, 18.1584, 2.80, 200.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    with pytest.raises(BudgetCapExceededError, match="1000.00"):
        ledger.reserve_run("run_2", "stage_1b", 990.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    ledger.approve_cap_increase(1500.0, reason="User approved continuation")
    assert ledger.reserve_run("run_2", "stage_1b", 990.0, experiment_id=DEFAULT_EXPERIMENT_ID) > 0


def test_reserve_wave_enforces_aggregate_cap_across_parallel_containers(tmp_path: Path):
    ledger = BudgetLedger(tmp_path / "budget.json", experiment_id=DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)
    with pytest.raises(BudgetCapExceededError, match="100.00"):
        ledger.reserve_wave(["a1", "a2", "a3", "a4"], "stage_3", 30.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    assert ledger.summary().reserved_usd == 0.0
    timeouts = ledger.reserve_wave(["a1", "a2", "a3"], "stage_3", 30.0, experiment_id=DEFAULT_EXPERIMENT_ID)
    assert set(timeouts) == {"a1", "a2", "a3"} and all(t > 0 for t in timeouts.values())
    assert math.isclose(ledger.summary().reserved_usd, 90.0, rel_tol=1e-9)
    assert len(SPEND_GATES) == 7 and all(t.volume_version == 2 for t in MODAL_TOPOLOGIES.values())
    assert 33.60 < estimate_storage_monthly_usd(373.8459) < 33.70
    assert math.isclose(compute_run_cost_usd("stage_1a", 3600.0, 16, 256.0), 18.1584 + 16 * 0.04716 + 256.0 * 0.007992, rel_tol=1e-6)
    with pytest.raises(RuntimeError, match="prerequisite gate"):
        GateLedger(tmp_path / "gates.json").assert_prerequisite_passed("gate_1_100k_smoke")
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_budget.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/budget.py` and wire `__main__.py`** — Implement `MODAL_TOPOLOGIES`, `SPEND_GATES`, `compute_run_cost_usd`, `estimate_storage_monthly_usd`, atomic single-writer `BudgetLedger` (`reserve_run`, atomic `reserve_wave`, `record_actual`, `approve_cap_increase`), `GateLedger`, and CLI subcommands preserving bare `python -m glm_flash_drafter` output.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_budget.py tests/test_references.py -v && ruff check glm_flash_drafter/budget.py glm_flash_drafter/__main__.py tests/test_budget.py && mypy glm_flash_drafter/budget.py glm_flash_drafter/__main__.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/budget.py glm_flash_drafter/__main__.py tests/test_budget.py && git commit -m "feat: add experiment-only $1,000 BudgetLedger, atomic reserve_wave, and CLI"`

---

### Task 3 [Wave 1 — Parallel]: v3 Named-Slot Sharded Feature Cache, View Selector & Byte-Budget Queue

**Files:**

- Create: `glm_flash_drafter/feature_cache.py`
- Test: `tests/test_feature_cache.py`

**Interfaces:**

- Consumes: `FeatureSlot`, `FeatureSet`, `HIDDEN_SIZE` from `glm_flash_drafter.features`
- Produces: `BF16_VECTOR_BYTES = 8192`, `TOKEN_META_BYTES_PER_POS = 6`, `INDEX_RECORD_BYTES = 56`, `compute_payload_bytes(num_positions, num_vectors, num_samples=0) -> int`, `CacheManifestV3`, `CachedSampleView`, `ByteBudgetQueue(max_bytes)` (`try_push`, `pop`, `queued_bytes`), `FeatureCacheWriter(root_dir, manifest, max_shard_bytes)` (`write_sample`, `close`), `FeatureCacheReader(root_dir, feature_view, max_open_mmaps=4)` (`read_sample`, `last_read_slot_count`)

- [ ] **Step 1: Write the failing tests (Review Focus #3a)**

```python
from pathlib import Path
import pytest
from glm_flash_drafter.feature_cache import (
    ByteBudgetQueue, CacheManifestV3, FeatureCacheReader, FeatureCacheWriter, compute_payload_bytes,
)
from glm_flash_drafter.features import FeatureSet, FeatureSlot


def test_compute_payload_bytes_and_byte_budget_queue_blocks_oversized_backlog():
    assert compute_payload_bytes(1, 49) == 401_414 and compute_payload_bytes(1, 7) == 57_350
    queue = ByteBudgetQueue(max_bytes=1024)
    assert queue.try_push(b"x" * 600) is True and queue.try_push(b"y" * 600) is False and queue.queued_bytes == 600
    assert len(queue.pop()) == 600 and queue.try_push(b"y" * 600) is True


def test_writer_flushes_single_oversized_sample_and_reader_copies_only_requested_slots(tmp_path: Path):
    slots = tuple(FeatureSlot(i, "raw_mean") for i in (2, 41, 42, 43))
    manifest = CacheManifestV3(3, "46a050bec13002ad29ee795c16e61cf4fa3c4a9c", slots, "M45", 2, "bfloat16", {"precision": "bf16"})
    writer = FeatureCacheWriter(tmp_path, manifest, max_shard_bytes=16)  # Forces single-sample rollover
    writer.write_sample("r1", "f1", "val", (10, 11), (1, 1), (1, 1), {"M3": b"AAAA1111", "M42": b"BBBB2222", "M43": b"CCCC3333", "M44": b"DDDD4444"}, b"TTTT9999")
    writer.close()
    reader = FeatureCacheReader(tmp_path, FeatureSet("sub", (FeatureSlot(43, "raw_mean"), FeatureSlot(2, "raw_mean"))))
    sample = reader.read_sample(0)
    assert sample.feature_bytes == b"DDDD4444AAAA1111" and sample.teacher_bytes == b"TTTT9999" and reader.last_read_slot_count == 2
    with pytest.raises(ValueError, match="missing required slot"):
        FeatureCacheReader(tmp_path, FeatureSet("bad", (FeatureSlot(35, "raw_mean"),)))
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_feature_cache.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/feature_cache.py`** — Implement slot-major binary shards (`shard_{id:05d}.bin`), `<QIIQQQQQ` binary index (`samples.idx`) plus JSON record metadata, `manifest.json` (`version=3`), bounded LRU mmap pool (`max_open_mmaps=4`), single-sample rollover flush, selective slot-range reads (deriving `raw_mean` when `S0..S3` exist), and `ByteBudgetQueue`.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_feature_cache.py -v && ruff check glm_flash_drafter/feature_cache.py tests/test_feature_cache.py && mypy glm_flash_drafter/feature_cache.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/feature_cache.py tests/test_feature_cache.py && git commit -m "feat: add v3 named-slot feature cache and byte-budget queue"`

---

### Task 4 [Wave 1 — Parallel]: Durable Per-Turn Regeneration Journal, Exact Engine IDs & Splits

**Files:**

- Create: `glm_flash_drafter/regeneration.py`
- Test: `tests/test_regeneration.py`

**Interfaces:**

- Consumes: none (stdlib only)
- Produces: `GLM_STOP_TOKEN_IDS = frozenset({154820, 154827, 154829})`, `GenerationRecipe`, `TurnAttemptRecord`, `strip_padding_by_length(token_ids, unpadded_length) -> tuple[int, ...]`, `build_current_turn_loss_mask(prompt_len, completion_len) -> tuple[int, ...]`, `RegenerationJournal(journal_path, recipe)` (`reserve_attempt`, `commit_attempt`, `accepted_turn_ids`, `remaining_output_budget`), `assign_prompt_family_splits(family_ids, seed=42)`

- [ ] **Step 1: Write the failing tests (Review Focus #3b)**

```python
from pathlib import Path
import pytest
from glm_flash_drafter.regeneration import (
    GLM_STOP_TOKEN_IDS, GenerationRecipe, RegenerationJournal, TurnAttemptRecord,
    assign_prompt_family_splits, build_current_turn_loss_mask, strip_padding_by_length,
)


def test_strip_padding_by_length_preserves_real_eos_and_stop_tokens():
    eos = 154820
    assert strip_padding_by_length((42, 99, eos, eos, eos), unpadded_length=3) == (42, 99, eos)
    assert GLM_STOP_TOKEN_IDS == frozenset({154820, 154827, 154829}) and build_current_turn_loss_mask(3, 2) == (0, 0, 0, 1, 1)


def test_journal_rejects_missing_engine_ids_enforces_single_accept_and_splits(tmp_path: Path):
    recipe = GenerationRecipe(dataset_revision="af60f3c", max_attempts=5, max_accounted_output_tokens=100)
    path = tmp_path / "journal.jsonl"
    j1 = RegenerationJournal(path, recipe)
    assert j1.reserve_attempt("c1:t0") == 0
    with pytest.raises(ValueError, match="exact engine prompt"):
        j1.commit_attempt(TurnAttemptRecord("c1:t0", 0, (), (5, 6), 0, 2, "stop", 154820, 2))
    j1.commit_attempt(TurnAttemptRecord("c1:t0", 0, (1, 2), (3, 4, 154820), 2, 3, "stop", 154820, 3))
    j2 = RegenerationJournal(path, recipe)
    assert "c1:t0" in j2.accepted_turn_ids() and j2.remaining_output_budget() == 97
    with pytest.raises(ValueError, match="already accepted"):
        j2.reserve_attempt("c1:t0")
    splits = assign_prompt_family_splits([f"fam_{i}" for i in range(100)], seed=42)
    assert {k: sum(1 for v in splits.values() if v == k) for k in ("train", "val", "test")} == {"train": 80, "val": 10, "test": 10}
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_regeneration.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/regeneration.py`** — Implement `GenerationRecipe` (Issue #4 defaults), `strip_padding_by_length`, `build_current_turn_loss_mask`, fsynced append-only JSONL `RegenerationJournal`, and deterministic `80/10/10` prompt-family splits.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_regeneration.py -v && ruff check glm_flash_drafter/regeneration.py tests/test_regeneration.py && mypy glm_flash_drafter/regeneration.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/regeneration.py tests/test_regeneration.py && git commit -m "feat: add durable exact-ID regeneration journal and splitters"`

---

### Task 5 [Wave 1 — Parallel]: Target Adapter (DSA Alias Fix, Raw `B45` Hooks, Parity & Selective `2.54 GB` Loader)

**Files:**

- Create: `glm_flash_drafter/target_adapter.py`
- Test: `tests/test_target_adapter.py`

**Interfaces:**

- Consumes: `CapturePoolPlan`, `HC_MULT`, `HIDDEN_SIZE`, `NUM_DECODER_LAYERS` from `glm_flash_drafter.features`
- Produces: `DSA_ALIAS_FROM = "deepseek_sparse_attention"`, `DSA_ALIAS_TO = "indexed_attention"`, `FROZEN_TARGET_TENSOR_KEYS = ("lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight")`, `normalize_glm5_layer_types(layer_types) -> list[str]`, `resolve_frozen_tensor_shards(shard_index_path) -> dict[str, str]`, `ParityReport`, `RawBlockCaptureSession(language_model, plan)`, `verify_final_boundary_parity(raw_b45, last_hidden_state, final_norm_fn, atol=0.0) -> ParityReport`, `load_frozen_target_tensors(model_dir, shard_index_path)`

- [ ] **Step 1: Write the failing tests (Review Focus #1)**

```python
from pathlib import Path
import pytest
from glm_flash_drafter.features import build_capture_pool_plan
from glm_flash_drafter.target_adapter import (
    FROZEN_TARGET_TENSOR_KEYS, RawBlockCaptureSession,
    normalize_glm5_layer_types, resolve_frozen_tensor_shards, verify_final_boundary_parity,
)


def test_normalize_dsa_alias_and_resolve_pinned_frozen_shards():
    orig = ["linear_attention", "deepseek_sparse_attention"]
    assert normalize_glm5_layer_types(orig) == ["linear_attention", "indexed_attention"] and orig[1] == "deepseek_sparse_attention"
    shards = resolve_frozen_tensor_shards(Path("reference/glm-5.3-flash/model.safetensors.index.json"))
    assert shards == {
        "lm_head.weight": "model-00001-of-00062.safetensors",
        "model.language_model.embed_tokens.weight": "model-00001-of-00062.safetensors",
        "model.language_model.norm.weight": "model-00062-of-00062.safetensors",
    } and tuple(sorted(shards)) == tuple(sorted(FROZEN_TARGET_TENSOR_KEYS))


def test_capture_session_rejects_collapsed_final_tensor_and_checks_parity(fake_language_model_45, make_tiny_tensor):
    with RawBlockCaptureSession(fake_language_model_45, build_capture_pool_plan(False)) as session:
        with pytest.raises(ValueError, match="4-stream tensor"):
            fake_language_model_45.emit(44, shape=(1, 2, 4096))
        fake_language_model_45.emit(44, shape=(1, 2, 4, 4096))
        assert session.captured_full_streams[44].shape == (1, 2, 4, 4096) and session.teacher_m45.shape == (1, 2, 4096)
    raw_b45 = make_tiny_tensor([2.0, 4.0] * 4, shape=(1, 1, 4, 2), dtype="bfloat16")
    last_hidden = make_tiny_tensor([4.0, 8.0], shape=(1, 1, 2), dtype="bfloat16")
    report = verify_final_boundary_parity(raw_b45, last_hidden, lambda t: t.scale(2.0), atol=0.0)
    assert report.matched is True and report.max_abs_diff == 0.0 and report.dtype_name == "bfloat16"
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_target_adapter.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/target_adapter.py`** — Implement `normalize_glm5_layer_types`, `resolve_frozen_tensor_shards`, `RawBlockCaptureSession` (hooking `layers[i]` directly, unpacking `output[0]`, asserting 4D `(B, T, 4, H)`, reducing mean-only slots and raw `M45` in captured dtype, cleaning up handles in `__exit__`), `verify_final_boundary_parity`, and lazy `load_frozen_target_tensors` via `safetensors.safe_open`.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_target_adapter.py -v && ruff check glm_flash_drafter/target_adapter.py tests/test_target_adapter.py && mypy glm_flash_drafter/target_adapter.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/target_adapter.py tests/test_target_adapter.py && git commit -m "feat: add target capture hooks, DSA alias fix, and selective frozen loader"`

---

### Task 6 [Wave 1 — Parallel]: 5-Layer GLM-5.3-Flash DSpark Drafter & Same-Document `a-2048 <= t < a` Mask

**Files:**

- Create: `glm_flash_drafter/drafter.py`
- Test: `tests/test_drafter.py`

**Interfaces:**

- Consumes: `FeatureSet`, `HIDDEN_SIZE`, `VOCAB_SIZE` from `glm_flash_drafter.features`
- Produces: `GlmDrafterConfig`, `ParameterCounts`, `count_drafter_parameters(config) -> ParameterCounts`, `build_document_window_mask(anchor_position, context_doc_ids, anchor_doc_id, block_size=8, context_window=2048)`, `build_glm_dspark_drafter(config, frozen_tensors)`

- [ ] **Step 1: Write the failing tests (Review Focus #5a)**

```python
from glm_flash_drafter.drafter import GlmDrafterConfig, build_document_window_mask, count_drafter_parameters
from glm_flash_drafter.features import CANONICAL_ARMS


def test_parameter_counts_and_document_window_mask_blocks_cross_doc_and_beyond_2048():
    c3 = count_drafter_parameters(GlmDrafterConfig(feature_set=CANONICAL_ARMS["G"]))
    c6 = count_drafter_parameters(GlmDrafterConfig(feature_set=CANONICAL_ARMS["H"]))
    assert c3.frozen == 1_268_781_056 and c3.markov_params == 79_298_560
    assert c3.trainable == 1_220_203_393 and c6.trainable == 1_270_535_041
    mask = build_document_window_mask(8, (0, 0, 0, 0, 1, 1, 1, 1, 1, 1), anchor_doc_id=1, block_size=8, context_window=3)
    assert len(mask) == 8 and all(row[:10] == (False, False, False, False, False, True, True, True, False, False) and row[10:] == (True,) * 8 for row in mask)
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_drafter.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/drafter.py`** — Implement `GlmDrafterConfig` (Issue #3 approved 5-layer width-4096 RoPE `theta=10000`, `pre_fc_slot_norm: Literal["none", "per_slot_rms"] = "none"`), `count_drafter_parameters`, `build_document_window_mask`, and lazy PyTorch `build_glm_dspark_drafter` adapting Qwen3 dense RoPE blocks and `upstream/deepspec/deepspec/modeling/dspark/markov_head.py` with separate frozen `teacher_norm` applied once to raw `M45`.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_drafter.py -v && ruff check glm_flash_drafter/drafter.py tests/test_drafter.py && mypy glm_flash_drafter/drafter.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/drafter.py tests/test_drafter.py && git commit -m "feat: add 5-layer GLM-5.3-Flash DSpark drafter and window mask"`

---

### Task 7 [Wave 1 — Parallel]: Approved Issue #3 Objectives, `S_tau` Proxy & Paired Family Bootstrap

**Files:**

- Create: `glm_flash_drafter/objectives.py`
- Test: `tests/test_objectives.py`

**Interfaces:**

- Consumes: none (stdlib only)
- Produces: `BLOCK_SIZE = 8`, `CE_WEIGHT = 0.1`, `TV_WEIGHT = 0.9`, `CONF_WEIGHT = 1.0`, `position_decay_weights(block_size=8)`, `compute_tv_distance(teacher_probs, draft_probs)`, `ProxyMetrics`, `compute_anchor_acceptance_proxy(overlaps_by_anchor)`, `LossSummary`, `compute_weighted_loss_components(ce_per_pos, tv_per_pos, conf_bce_per_pos, valid_mask)`, `BootstrapInterval`, `paired_family_bootstrap(deltas_by_family, num_resamples=2000, alpha=0.05, seed=42)`

- [ ] **Step 1: Write the failing tests**

```python
import math
from glm_flash_drafter.objectives import (
    compute_anchor_acceptance_proxy, compute_tv_distance,
    compute_weighted_loss_components, paired_family_bootstrap, position_decay_weights,
)


def test_true_tv_s_tau_valid_count_loss_and_family_bootstrap():
    assert math.isclose(compute_tv_distance([0.8, 0.2], [0.5, 0.5]), 0.3, rel_tol=1e-9)
    assert math.isclose(compute_anchor_acceptance_proxy([[0.90, 0.50]]).s_tau, 2.350, rel_tol=1e-9)
    assert math.isclose(compute_anchor_acceptance_proxy([[0.65, 0.80]]).s_tau, 2.170, rel_tol=1e-9)
    assert math.isclose(compute_anchor_acceptance_proxy([[1.0, 1.0], [0.0, 0.0]]).s_tau, 2.0, rel_tol=1e-9)
    weights = position_decay_weights(8)
    assert math.isclose(weights[0], 1.0) and math.isclose(weights[4], math.exp(-1.0))
    summary = compute_weighted_loss_components([1.0, 1.0], [0.5, 0.5], [0.2, 0.2], [1, 1])
    assert math.isclose(summary.token_loss, (0.55 * (weights[0] + weights[1])) / 2.0, rel_tol=1e-9)
    ci = paired_family_bootstrap({f"fam_{i}": 0.05 + 0.001 * i for i in range(40)}, num_resamples=1000, seed=42)
    assert ci.lower_bound > 0.04 and ci.mean > ci.lower_bound
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_objectives.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/objectives.py`** — Implement `position_decay_weights`, `compute_tv_distance` (`0.5 * sum(|p - q|)`), `compute_anchor_acceptance_proxy` (per-anchor products before averaging), `compute_weighted_loss_components` (valid-count denominator), and seeded `paired_family_bootstrap`.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_objectives.py -v && ruff check glm_flash_drafter/objectives.py tests/test_objectives.py && mypy glm_flash_drafter/objectives.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/objectives.py tests/test_objectives.py && git commit -m "feat: add Issue #3 true-TV objectives, S_tau proxy, and family bootstrap"`

---

## Wave 2: Four Layer-3 Modules + Modal Stage 1 Worker in Parallel (5 Isolated Subagents)

Integrate Wave 1's 6 branches and run full local gates, then dispatch Tasks 8-12 simultaneously in 5 isolated worktrees.

### Task 8 [Wave 2 — Parallel]: Stage 2 Anchor-Conditioned Probe & Batch-Parallel Greedy Selector

**Files:**

- Create: `glm_flash_drafter/probe_screen.py`
- Test: `tests/test_probe_screen.py`

**Interfaces:**

- Consumes: `FeatureSlot`, `FeatureSet`, `HIDDEN_SIZE`, `VOCAB_SIZE` from `glm_flash_drafter.features`; `paired_family_bootstrap` from `glm_flash_drafter.objectives`
- Produces: `ProbeConfig`, `GreedySelectionPolicy`, `CandidateEval`, `GreedySelectionResult`, `estimate_probe_params`, `align_anchor_probe_positions`, `is_redundant_slot_addition`, `run_greedy_feature_selection` (accepting batch-parallel `batch_scorer` for Wave 4 `.map()`), `compute_elsi_diagnostic`

- [ ] **Step 1: Write the failing tests (Review Focus #4)**

```python
from glm_flash_drafter.features import FeatureSlot
from glm_flash_drafter.probe_screen import (
    CandidateEval, GreedySelectionPolicy, align_anchor_probe_positions,
    estimate_probe_params, is_redundant_slot_addition, run_greedy_feature_selection,
)


def test_probe_alignment_width_unit_budget_and_batch_greedy_selection():
    assert align_anchor_probe_positions(10, 30, 8) == (9, 10, (10, 11, 12, 13, 14, 15, 16, 17))
    all_four = [FeatureSlot(44, f"stream_{i}") for i in range(4)]
    assert is_redundant_slot_addition(all_four, FeatureSlot(44, "raw_mean")) is True
    assert is_redundant_slot_addition(all_four[:3], FeatureSlot(44, "raw_mean")) is False
    assert estimate_probe_params(4096, 256, 8) == 10_485_760 and estimate_probe_params(16_384, 256, 8) == 13_631_488
    c_concat, c_s0, c_extra = FeatureSlot(44, "concat4"), FeatureSlot(29, "stream_0"), FeatureSlot(43, "raw_mean")
    def batch_scorer(subsets):
        out = []
        for slots in subsets:
            ids = {s.slot_id for s in slots}
            val = 2.0 + (0.40 if "B45.concat4" in ids else 0.0) + (0.12 if "B30.S0" in ids else 0.0)
            out.append(CandidateEval(s_tau=val, family_scores={f"f{i}": val for i in range(20)}))
        return out
    res = run_greedy_feature_selection([c_concat, c_s0, c_extra], batch_scorer, GreedySelectionPolicy(5, 3, 0.02, False))
    assert [s.slot_id for s in res.selected_slots] == ["B45.concat4", "B30.S0"] and res.total_width_units == 5
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_probe_screen.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/probe_screen.py`** — Implement `align_anchor_probe_positions`, `estimate_probe_params`, `is_redundant_slot_addition`, `run_greedy_feature_selection` (batching each round's feasible extensions into one `batch_scorer` call so Wave 4 fans out across `4-8` `1xH100` containers), and non-gating `compute_elsi_diagnostic`.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_probe_screen.py -v && ruff check glm_flash_drafter/probe_screen.py tests/test_probe_screen.py && mypy glm_flash_drafter/probe_screen.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/probe_screen.py tests/test_probe_screen.py && git commit -m "feat: add Stage 2 anchor-conditioned probe and batch-parallel greedy selector"`

---

### Task 9 [Wave 2 — Parallel]: Shared-Init Matched-Control Trainer & Exact-Resume Metadata

**Files:**

- Create: `glm_flash_drafter/trainer.py`
- Test: `tests/test_trainer.py`

**Interfaces:**

- Consumes: `FeatureSlot`, `FeatureSet`, `CANONICAL_ARMS` from `glm_flash_drafter.features`; `GlmDrafterConfig` from `glm_flash_drafter.drafter`; `LossSummary` from `glm_flash_drafter.objectives`
- Produces: `TrainingRunConfig`, `ExactResumeMetadata`, `derive_feature_block_seed`, `assert_matched_shared_init`, `accumulate_valid_count_loss`, `save_resume_metadata`, `load_and_verify_resume_metadata`

- [ ] **Step 1: Write the failing tests (Review Focus #5b)**

```python
import math
from pathlib import Path
import pytest
from glm_flash_drafter.features import CANONICAL_ARMS, FeatureSlot
from glm_flash_drafter.trainer import (
    ExactResumeMetadata, accumulate_valid_count_loss, assert_matched_shared_init,
    derive_feature_block_seed, load_and_verify_resume_metadata, save_resume_metadata,
)


def test_valid_count_accumulation_shared_init_seeds_and_resume_checks(tmp_path: Path):
    assert math.isclose(accumulate_valid_count_loss([(1.0, 1), (1.8, 9)]), 0.28, rel_tol=1e-9)
    assert derive_feature_block_seed(FeatureSlot(43, "raw_mean"), 42) == derive_feature_block_seed(CANONICAL_ARMS["H"].slots[-1], 42)
    assert_matched_shared_init({"l0": "a"}, {"l0": "a"}, {"M44": "f"}, {"M44": "f", "M20": "1"})
    with pytest.raises(ValueError, match="shared trunk hash mismatch"):
        assert_matched_shared_init({"l0": "a"}, {"l0": "b"}, {}, {})
    meta = ExactResumeMetadata("G", 100, 500_000, ("M42", "M43", "M44"), "none", "deadbeef", True, "00ff")
    save_resume_metadata(tmp_path, meta)
    assert load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["G"], "none").step == 100
    with pytest.raises(ValueError, match="feature slots mismatch"):
        load_and_verify_resume_metadata(tmp_path, CANONICAL_ARMS["A"], "none")
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_trainer.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/trainer.py`** — Implement `TrainingRunConfig`, `derive_feature_block_seed`, `assert_matched_shared_init`, `accumulate_valid_count_loss`, and `ExactResumeMetadata` save/load/validation refusing unfrozen `teacher_norm` or changed slots.
- [ ] **Step 4: Verify** — Run: `pytest tests/test_trainer.py -v && ruff check glm_flash_drafter/trainer.py tests/test_trainer.py && mypy glm_flash_drafter/trainer.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/trainer.py tests/test_trainer.py && git commit -m "feat: add shared-init matched-control trainer and exact-resume metadata"`

---

### Task 10 [Wave 2 — Parallel]: Standalone Stage 3 Offline Held-Out Feature-Cache Evaluator

**Files:**

- Create: `glm_flash_drafter/offline_eval.py`
- Test: `tests/test_offline_eval.py`

**Interfaces:**

- Consumes: `compute_anchor_acceptance_proxy`, `paired_family_bootstrap` from `glm_flash_drafter.objectives`
- Produces: `AnchorEvalRecord`, `OfflineArmReport`, `ArmRankingRow`, `summarize_offline_arm(arm_name, records, long_context_threshold=2048)`, `rank_stage3_arms(reports, control_name="H", seed=42)`

- [ ] **Step 1: Write the failing tests**

```python
import math
from glm_flash_drafter.offline_eval import AnchorEvalRecord, rank_stage3_arms, summarize_offline_arm


def test_offline_evaluator_stratifies_length_and_ranks_vs_control():
    recs = [AnchorEvalRecord("f1", "code", 512, True, (0.9,) * 8), AnchorEvalRecord("f2", "code", 4096, True, (0.8,) * 8), AnchorEvalRecord("f3", "chat", 300, False, (0.5, 0.5))]
    report = summarize_offline_arm("G", recs)
    assert report.censored_block_count == 1 and set(report.by_length_bin_s_tau) == {"<=2048", ">2048"} and math.isclose(report.survival_by_pos[0], 0.85, rel_tol=1e-9)
    h_rep = summarize_offline_arm("H", [AnchorEvalRecord(f"f{i}", "code", 1000, True, (0.7,) * 8) for i in range(12)])
    g_rep = summarize_offline_arm("G", [AnchorEvalRecord(f"f{i}", "code", 1000, True, (0.8,) * 8) for i in range(12)])
    ranked = rank_stage3_arms([h_rep, g_rep])
    assert ranked[0].arm_name == "G" and ranked[0].delta_vs_control_lcb > 0.0
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_offline_eval.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/offline_eval.py`** — Implement `summarize_offline_arm` (full-8 vs censored stratification, domain and `<=2048`/`>2048` bins) and `rank_stage3_arms` (paired family bootstrap delta vs control `H`).
- [ ] **Step 4: Verify** — Run: `pytest tests/test_offline_eval.py -v && ruff check glm_flash_drafter/offline_eval.py tests/test_offline_eval.py && mypy glm_flash_drafter/offline_eval.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/offline_eval.py tests/test_offline_eval.py && git commit -m "feat: add standalone Stage 3 offline feature-cache evaluator"`

---

### Task 11 [Wave 2 — Parallel]: Stage 4 vLLM Rollback Matrix, Exact Acceptance Metrics & Speedup Plan

**Files:**

- Create: `glm_flash_drafter/serving_eval.py`
- Test: `tests/test_serving_eval.py`

**Interfaces:**

- Consumes: `FeatureSet` from `glm_flash_drafter.features`; `GLM_STOP_TOKEN_IDS` from `glm_flash_drafter.regeneration`
- Produces: `RollbackQualificationCase`, `CycleAcceptanceRecord`, `AcceptanceBreakdown`, `BenchmarkPlan`, `build_gate4a_qualification_matrix()`, `summarize_decoding_acceptance(records, block_size=8)`, `build_stage4_benchmark_plan(finalists)`

- [ ] **Step 1: Write the failing tests (Review Focus #5c)**

```python
import math
from glm_flash_drafter.features import CANONICAL_ARMS
from glm_flash_drafter.serving_eval import (
    CycleAcceptanceRecord, build_gate4a_qualification_matrix,
    build_stage4_benchmark_plan, summarize_decoding_acceptance,
)


def test_acceptance_breakdown_gate4a_matrix_and_benchmark_plan():
    out = summarize_decoding_acceptance([CycleAcceptanceRecord(8, 2, False), CycleAcceptanceRecord(8, 0, False), CycleAcceptanceRecord(8, 2, True)], 8)
    assert math.isclose(out.mean_accepted_draft, 4.0 / 3.0, rel_tol=1e-9) and math.isclose(out.mean_committed_progress, 6.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(out.marginal_survival_by_pos[1], 2.0 / 3.0, rel_tol=1e-9) and math.isclose(out.conditional_accept_by_pos[1], 1.0, rel_tol=1e-9)
    cases = build_gate4a_qualification_matrix()
    assert {c.accepted_draft_tokens for c in cases} == set(range(9)) and {c.prefix_mod_4 for c in cases} == {0, 1, 2, 3}
    assert {c.stop_token_id for c in cases if c.stop_token_id is not None} == {154820, 154827, 154829}
    assert any(c.context_len >= 32_768 for c in cases) and any(c.temperature == 1.0 and c.top_p == 0.95 for c in cases)
    assert build_stage4_benchmark_plan((CANONICAL_ARMS["A"], CANONICAL_ARMS["G"])).requires_custom_separate_stream_hook is False
    assert build_stage4_benchmark_plan((CANONICAL_ARMS["D"], CANONICAL_ARMS["G"])).requires_custom_separate_stream_hook is True
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_serving_eval.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `glm_flash_drafter/serving_eval.py`** — Implement `summarize_decoding_acceptance`, `build_gate4a_qualification_matrix` (9 target verify rows, `A=0..8`, `prefix_mod_4`, `>2048..32K`, all 3 stop IDs across all 4 slots, `T=0` and `T=1.0/top_p=0.95`), and `build_stage4_benchmark_plan` (code/chat/long-context `4K-48K`, `>=100` prompts/bucket, `>=5` interleaved rounds, concurrencies `(1, 4, 16, 32)`, 4-step capture attribution, natural acceptance only).
- [ ] **Step 4: Verify** — Run: `pytest tests/test_serving_eval.py -v && ruff check glm_flash_drafter/serving_eval.py tests/test_serving_eval.py && mypy glm_flash_drafter/serving_eval.py` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add glm_flash_drafter/serving_eval.py tests/test_serving_eval.py && git commit -m "feat: add Stage 4 vLLM rollback matrix, acceptance metrics, and speedup plan"`

---

### Task 12 [Wave 2 — Parallel]: Shared Modal Wave Orchestrator & Stage 1 GPU Workers

**Files:**

- Create: `gpu/modal_workers/common.py`, `gpu/modal_workers/stage1_capture.py`
- Test: `tests/test_modal_common.py`

**Interfaces:**

- Consumes: `build_capture_pool_plan` (`features`), `BudgetLedger`, `GateLedger`, `MODAL_TOPOLOGIES`, `DEFAULT_EXPERIMENT_ID` (`budget`), `FeatureCacheWriter`, `ByteBudgetQueue` (`feature_cache`), `RegenerationJournal`, `GenerationRecipe` (`regeneration`), `RawBlockCaptureSession`, `normalize_glm5_layer_types`, `verify_final_boundary_parity` (`target_adapter`)
- Produces: `EXPERIMENT_VOLUME_NAME = "glm53-layer-stream-exp1-cache"`, `build_modal_image()`, `get_experiment_volume()`, `RunReceipt`, `execute_budgeted_wave(ledger, stage, run_specs, dispatch_fn)` (single-writer local orchestrator calling `reserve_wave`, passing per-container timeouts to `dispatch_fn`, committing returned `RunReceipt` actuals sequentially), plus runnable Modal apps `run_gate0_parity`, `run_stage1a_regen`, `run_stage1b_capture`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path
from glm_flash_drafter.budget import BudgetLedger, DEFAULT_EXPERIMENT_ID
from gpu.modal_workers.common import EXPERIMENT_VOLUME_NAME, RunReceipt, execute_budgeted_wave


def test_execute_budgeted_wave_reserves_atomically_and_commits_receipts(tmp_path: Path):
    assert EXPERIMENT_VOLUME_NAME == "glm53-layer-stream-exp1-cache"
    ledger = BudgetLedger(tmp_path / "budget.json", DEFAULT_EXPERIMENT_ID, initial_cap_usd=100.0)
    def fake_dispatch(run_id: str, timeout_s: int) -> RunReceipt:
        assert timeout_s > 0
        return RunReceipt(run_id, 600.0, 1.5, 0.2, 10.0)
    receipts = execute_budgeted_wave(ledger, "stage_2", [("p1", 10.0), ("p2", 10.0)], fake_dispatch)
    assert len(receipts) == 2 and ledger.summary().reserved_usd == 0.0 and ledger.summary().spent_usd > 3.0
```

- [ ] **Step 2: Run test to verify it fails** — Run: `pytest tests/test_modal_common.py -v` (Expected: FAIL `ModuleNotFoundError`)
- [ ] **Step 3: Implement `gpu/modal_workers/common.py` and `gpu/modal_workers/stage1_capture.py`** — Build Modal image from `gpu/requirements-gpu.in`, mount verified `328.37 GB` weights read-only, open explicit `version=2` experiment volume `glm53-layer-stream-exp1-cache`, implement `execute_budgeted_wave`, and expose `run_gate0_parity`, `run_stage1a_regen` (`4xH200`, vLLM), and `run_stage1b_capture` (`4xB200`).
- [ ] **Step 4: Verify Wave 2** — Run: `pytest -v && ruff check . && mypy . && ./effective-lines-gate.sh && python -m glm_flash_drafter` (Expected: PASS)
- [ ] **Step 5: Commit** — Run: `git add gpu/modal_workers/common.py gpu/modal_workers/stage1_capture.py tests/test_modal_common.py && git commit -m "feat: add shared Modal wave budget orchestrator and Stage 1 GPU workers"`

---

## Wave 3: Three Remaining GPU Workers in Parallel + Overlapped Live Milestone 1 Modal Run

Integrate Wave 2's 5 branches and verify local gates. Then dispatch **Tasks 13a, 13b, and 13c in parallel** (3 isolated worktrees) **at the same time Task 14 executes Milestone 1 live on Modal**.

### Task 13a [Wave 3 — Parallel Code]: Modal Stage 2 Parallel Probe Worker (`gpu/modal_workers/stage2_probes.py`)

**Files:**

- Create: `gpu/modal_workers/stage2_probes.py`

**Interfaces:**

- Consumes: `execute_budgeted_wave`, `build_modal_image`, `get_experiment_volume` (`common`); `run_greedy_feature_selection`, `ProbeConfig`, `compute_elsi_diagnostic` (`probe_screen`); `FeatureCacheReader` (`feature_cache`); `load_frozen_target_tensors` (`target_adapter`)
- Produces: `run_stage2_preflight` (`1xH100`) and `run_stage2_greedy_screen` fanning each round's candidate fits and 3 finalist seeds across `4-8` parallel `1xH100` containers via `modal.Function.map()` inside `execute_budgeted_wave`

- [ ] **Step 1: Implement `gpu/modal_workers/stage2_probes.py`, verify (`ruff check` + `mypy`), and commit** — `git add gpu/modal_workers/stage2_probes.py && git commit -m "feat: add parallel Modal Stage 2 probe worker"`

### Task 13b [Wave 3 — Parallel Code]: Modal Stage 3 Parallel Drafter Worker (`gpu/modal_workers/stage3_train.py`)

**Files:**

- Create: `gpu/modal_workers/stage3_train.py`

**Interfaces:**

- Consumes: `execute_budgeted_wave`, `build_modal_image`, `get_experiment_volume` (`common`); `build_glm_dspark_drafter`, `GlmDrafterConfig` (`drafter`); `trainer` helpers; `summarize_offline_arm`, `rank_stage3_arms` (`offline_eval`); `FeatureCacheReader` (`feature_cache`); `load_frozen_target_tensors` (`target_adapter`)
- Produces: `run_stage3_arm` (`1xH100`/`1xH200`, isolated `/vol/checkpoints/<arm>/`), `run_stage3_parallel_arms` (fanning up to 7 remaining arms in parallel via `execute_budgeted_wave`), and `run_stage3_parallel_offline_eval` (fanning all 8 arm evaluations in parallel and writing `stage3_arm_rankings.json` + `top2_finalists.json`)

- [ ] **Step 1: Implement `gpu/modal_workers/stage3_train.py`, verify (`ruff check` + `mypy`), and commit** — `git add gpu/modal_workers/stage3_train.py && git commit -m "feat: add parallel Modal Stage 3 drafter and offline-eval worker"`

### Task 13c [Wave 3 — Parallel Code]: Modal Stage 4 vLLM Worker (`gpu/modal_workers/stage4_vllm.py`)

**Files:**

- Create: `gpu/modal_workers/stage4_vllm.py`

**Interfaces:**

- Consumes: `execute_budgeted_wave`, `build_modal_image`, `get_experiment_volume` (`common`); `build_gate4a_qualification_matrix`, `summarize_decoding_acceptance`, `build_stage4_benchmark_plan` (`serving_eval`)
- Produces: `run_gate4a_rollback_qualification` (`4xH200`) and `run_stage4_speedup_benchmark` (`4xH200`, single-node interleaved benchmark + 4-step capture attribution)

- [ ] **Step 1: Implement `gpu/modal_workers/stage4_vllm.py`, verify (`ruff check` + `mypy`), and commit** — `git add gpu/modal_workers/stage4_vllm.py && git commit -m "feat: add Modal Stage 4 vLLM rollback and speedup worker"`

### Task 14 [Wave 3 — LIVE MODAL, Overlapped]: Gate 0 Parity, Stage 1a Pilot Regen & Tier A Cache

**Files:**

- Runtime outputs: `artifacts/runs/glm53-layer-stream-exp1/{budget.json,gates.json,gate0_parity.json,stage1a_metrics.json,tier_a_metrics.json}` + Modal Volume v2 `glm53-layer-stream-exp1-cache`

- [ ] **Step 1: Run Gate 0 (`4xH200`/`4xB200`)** — Run: `modal run gpu/modal_workers/stage1_capture.py::run_gate0_parity --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json --gates-file artifacts/runs/glm53-layer-stream-exp1/gates.json` (Expected: `328.37 GB` weights load, `fla`/`causal_conv1d` active, `B45` parity passes, `gate_0_stack_parity` recorded)
- [ ] **Step 2: Run Stage 1a `500k`-output pilot regen (`4xH200`, vLLM)** — Run: `modal run gpu/modal_workers/stage1_capture.py::run_stage1a_regen --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json --max-output-tokens 500000 --long-context-quota-pct 20` (Expected: exact engine IDs committed, real agg tok/s recorded)
- [ ] **Step 3: Run Gate 1 (`100k` smoke) and Tier A (`500k` positions, 12 full-stream + 3 control means) (`4xB200`)** — Run: `modal run gpu/modal_workers/stage1_capture.py::run_stage1b_capture --tier a --target-positions 100000 --smoke` then `--target-positions 500000`. Check `budget-status` (auto-stops before `$1,000.00`).

---

## Waves 4-7: Parallel Stage 2 Probes, Parallel Stage 3 Arms, Serial Stage 4 Speedup & Final Review

Merge Wave 3 branches (`Tasks 13a-13c`) into the integration branch before Wave 4.

### Task 15 [Wave 4 — LIVE MODAL, 4-8 Parallel `1xH100`]: Gate 2 Preflight & Parallel Stage 2 Screening

**Files:**

- Runtime outputs: `artifacts/runs/glm53-layer-stream-exp1/{gate2_preflight.json,stage2_probe_rankings.json,candidate_c.json}`

- [ ] **Step 1: Run Gate 2 single-fit preflight (`1xH100`)** — Run: `modal run gpu/modal_workers/stage2_probes.py::run_stage2_preflight --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json --gates-file artifacts/runs/glm53-layer-stream-exp1/gates.json` (Expected: VRAM and seconds/fit confirmed, `gate_2_probe_preflight` recorded)
- [ ] **Step 2: Run parallel greedy Stage 2 search & 3-seed finalist confirmation (`6` parallel `1xH100` containers)** — Run: `modal run gpu/modal_workers/stage2_probes.py::run_stage2_greedy_screen --parallel-workers 6 --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json --gates-file artifacts/runs/glm53-layer-stream-exp1/gates.json --out-dir artifacts/runs/glm53-layer-stream-exp1` (Expected: real `S_tau`/TVD rankings for all depths/streams incl. `2`, `3`, `B30.S0`, `41-44`, parallel ELSI diagnostic, frozen `candidate_c.json`)

### Task 16 [Wave 5 — LIVE MODAL, Up to 7 Parallel `1xH100`/`1xH200`]: Tier B Cache, Gate 3a & Parallel Stage 3 Arms

**Files:**

- Runtime outputs: `artifacts/runs/glm53-layer-stream-exp1/{tier_b_metrics.json,stage3_arm_rankings.json,top2_finalists.json}` + Volume v2 Tier B shards & arm checkpoints

- [ ] **Step 1: Capture Tier B shortlist union (`4xB200`) sized within remaining `$1,000.00` budget and delete Tier A** — Check `budget-status` (pause for user approval if larger Tier B exceeds `$1,000.00`). Run `modal run gpu/modal_workers/stage1_capture.py::run_stage1b_capture --tier b --candidate-c artifacts/runs/glm53-layer-stream-exp1/candidate_c.json --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json`. Delete Tier A shards after parity passes.
- [ ] **Step 2: Run Gate 3a single-arm train & exact-resume check on Arm H (`1xH100`/`1xH200`)** — Run: `modal run gpu/modal_workers/stage3_train.py::run_stage3_arm --arm H --verify-resume --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json --gates-file artifacts/runs/glm53-layer-stream-exp1/gates.json` (Expected: `base_init.pt` created, exact resume + frozen `teacher_norm` verified, `gate_3a_single_arm_resume` recorded)
- [ ] **Step 3: Fan out remaining 6-7 matched arms and all 8 offline evaluations in parallel (`1xH100`/`1xH200`)** — Run `run_stage3_parallel_arms` then `run_stage3_parallel_offline_eval` (pre-reserved atomically via `execute_budgeted_wave`). Expected: real per-position (`0..7`) acceptance tables across `H, A, B, C, D, E (2 41 42 43), F (2 3 41 42 43), G (41 42 43)`, frozen `top2_finalists.json`, `gate_3b_all_arms_ranked` recorded.

### Task 17 [Wave 6 — LIVE MODAL, Single `4xH200`]: Gate 4a vLLM Rollback & Stage 4 Speedup Benchmark

**Files:**

- Runtime outputs: `artifacts/runs/glm53-layer-stream-exp1/{gate4a_rollback.json,stage4_speedup_report.json}`

- [ ] **Step 1: Conditional separate-stream vLLM hook check** — Implement and test the separate-stream vLLM capture hook ONLY if `build_stage4_benchmark_plan(finalists).requires_custom_separate_stream_hook` is `True`; otherwise skip.
- [ ] **Step 2: Run Gate 4a rollback qualification (`4xH200`)** — Run: `modal run gpu/modal_workers/stage4_vllm.py::run_gate4a_rollback_qualification --finalists artifacts/runs/glm53-layer-stream-exp1/top2_finalists.json --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json --gates-file artifacts/runs/glm53-layer-stream-exp1/gates.json` (Expected: all `A=0..8`, `prefix_mod_4`, `>2048..32K`, stops, `T=0`, and `T=1.0/top_p=0.95` cases pass; `gate_4a_vllm_rollback` recorded)
- [ ] **Step 3: Run Stage 4 interleaved speedup benchmark & 4-step capture attribution (`4xH200`)** — Run: `modal run gpu/modal_workers/stage4_vllm.py::run_stage4_speedup_benchmark --finalists artifacts/runs/glm53-layer-stream-exp1/top2_finalists.json --budget-file artifacts/runs/glm53-layer-stream-exp1/budget.json --gates-file artifacts/runs/glm53-layer-stream-exp1/gates.json --out artifacts/runs/glm53-layer-stream-exp1/stage4_speedup_report.json` (Expected: real wall-clock speedup, survival vs conditional acceptance, 4-step capture-overhead attribution, and final Modal spend under `$1,000.00`)

### Task 18 [Wave 7 — Closeout & Whole-Branch Final Review]: `CONTEXT.md`, ADR-0001 & Measured Results Report

**Files:**

- Modify: `CONTEXT.md:196-225`
- Create: `docs/adr/0001-layer-stream-selection-protocol.md`, `docs/research/layer-stream-selection-results.md`

**Interfaces:**

- Consumes: recorded outputs in `artifacts/runs/glm53-layer-stream-exp1/*.json`
- Produces: canonical glossary entries (`Width unit`, `Anchor-conditioned probe`, `Two-tier feature cache`, `Experiment budget ledger`), ADR-0001 (Issue #9 amendment, locked 0-based custom sets, vLLM primary choice, `$1,000.00` experiment-only cap), and measured results report

- [ ] **Step 1: Update `CONTEXT.md` and write ADR-0001 + `docs/research/layer-stream-selection-results.md`** — Document governance decisions and publish only verified executed numbers (including exact experiment-only Modal dollars spent) in Plain-mode simple English.
- [ ] **Step 2: Run all repository gates and dispatch whole-branch final review (`google/gemini-4-neon#xhigh`)** — Run: `python -m glm_flash_drafter && markdownlint-cli2 "**/*.md" && typos && GITHUB_TOKEN="${GITHUB_TOKEN:-$(gh auth token)}" lychee --no-progress . && ./run-gates.sh` (Expected: PASS, followed by SDD final review on `google/gemini-4-neon#xhigh` and workspace cleanup)
- [ ] **Step 3: Commit** — Run: `git add CONTEXT.md docs/adr/0001-layer-stream-selection-protocol.md docs/research/layer-stream-selection-results.md && git commit -m "docs: record layer-stream protocol ADR, glossary terms, and measured Modal results"`
