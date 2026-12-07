# First 200 native captures

**Goal:** Produce measured calibration evidence for a decision on ten workers. Stop before the ten-worker launch.

**Architecture:** Separate the frozen queue, per-shard capture journal, and independent manifest reader. A host-side launcher owns cost limits. Only the approved two calibration shards can enter its input.

**Tech stack:** Pinned GLM-5.3-Flash, vLLM 0.34.0, Modal Volume v2, PyTorch BF16, Python, and the sealed OpenPerfectBlend Parquet inputs.

**Spec:** [First 10M launch criteria](../../research/first-10m-native-capture-launch.md).

## Global constraints

Use the immutable batch-001 release. Do not rewrite its dispatch flags, mix held-out inputs into training, or count the diagnostic. The full wave has no authorization. A runnable pilot must reject shards other than 0 and 1 and must not chain another wave or train. No truncation, invented records, reset seeds, or automatic spending beyond a reservation.

## Review focus

Verify mismatched external request IDs, a crash on either side of an acceptance marker, repeated delivery after resumption, mismatched history or recipe, and shortfalls before all 200 families are attempted.

### Task 1: Implement the production pilot collector

Work in your own new git worktree from `6448f3c`. Use the existing project patterns and read `AGENTS.md`, `README.md`, `docs/agents/coding.md`, `docs/target-contract.md`, `gpu/modal_workers/{native_capture,combined_requests}.py`. The research docs and frozen artifacts live in `/Users/phillipchaffee/worktrees/glm-5.3-flash-drafter/combined-regen-capture/`; the ignored `artifacts` directory does not appear automatically in a fresh worktree. See `artifacts/runs/glm53-arm-a-native-trainer-qualification/retry-02/driver-sources/` for actual vLLM and volume-commit code. Do not dispatch functions or touch remote services.

Produce a staged train-only shard JSON input, a reusable batched worker callable, an independent local manifest/metrics command, and substantive local tests. Keep imports of optional GPU/DuckDB libraries out of the bootstrap path. Only change project-owned calibration modules and their tests, e.g. `gpu/modal_workers/calibration_{queue,capture,journal,readback}.py` plus relevant test modules. No unrelated fixes. Reuse original native record builder, reader, and sealer. Commit implementation and tests, not data, release artifacts, or scratch.

Input CLI: `python -m gpu.modal_workers.calibration_queue <batch-root> <output-dir>` emits `shard-00.json` and `shard-01.json`. Authenticate source release SHA `349584e4184a6ce7c1cb4e05dcdfb7263678466550ff9feb7bf0a6060f210c7d` and its file hashes, validate identities and counts against the admission and calibration tables, split train, 100 families each, 246 possible turns total. Only reviewed user turns, opening IDs, original addresses, frozen recipe, and order/seed metadata. Never send source assistant responses or audit metadata as model prompts.

Worker interface: implement `gpu.modal_workers.calibration_capture.run_calibration_shard(*, queue_path: str, output_root: str, weights_path: str, assets_path: str, commit: Callable[[], None], deadline: float, interrupt_after: int | None = None) -> dict` (monotonic deadline). One caller per shard, one warm TP4 engine. No cloud API/secret work: the controller supplies paths and a commit callback. Use the validated vLLM image/runtime settings, Arm A boundaries [43,44,45], `.95` top-p, 1.0 temperature, max reasoning effort, `clear_thinking=false`, max output 32768 and context 40960, only natural stops [154820,154827,154829]. Preserve per-turn engine IDs and original seed; run multiple unrelated families together with bounded concurrency; correctly associate out-of-order completions, commit accepted tensors before advancing a family. General follow-ups: render every actual reasoning/visible reply with the pinned template and original user turns, preserve engine IDs separately, enforce strict text/role boundaries and context size, verify semantic continuity from reviewed source conditions. When meaning is uncertain use a real hold/review path, not an automatic acceptance or blanket rejection of every follow-up. Enable offline review/resume of such holds. Keep the full valid prefix and distinguish held ancestors, attempted cutoffs, committed records and incomplete families.

Each shard owns `output_root/shard-NN/`. On restart reconcile intents, orphaned partial writes, and visible acceptance markers. Never silently use an incomplete write, count a turn twice, erase a valid paid artifact, or treat a recorded intent as an attempted generation. Test an intentional interruption after a durable acceptance and after a partial write using injected engine/storage paths or a local filesystem. For the live check, `interrupt_after` must return a distinct interrupted status leaving a resumable ledger; a second invocation resumes rather than repeats accepted turns. Honor the deadline, support external watchdog termination, and keep progress visible. Make room for a cleanly blocked/rejected status as well as a successful stop.

Independent reader entry point: `python -m gpu.modal_workers.calibration_readback <queues-dir> <downloaded-output-root> <report-dir>`; reconcile against both frozen queues, verify ownership, recipe, lineage and IDs, hash and independently reopen actual connector tensors with the project's native reader; use unique source-turn IDs and keep a single immutable trainer-readable manifest. Report attempted/held families, held and rejected turns, per-shard totals, retained replies and positions grouped by domain, file bytes, any discrepancies; 199 attempts never qualifies as 200. Duplicate or mixed capture roots and corruption must fail. Track source order separately from the canonical native manifest sort. Local disk mounts for dry tests; retain enough metadata for externally joined timestamps and provider billing. Run targeted tests including a two-shard fake-engine interruption/resume with shuffled completions and a real-format native tensor; run relevant Ruff, mypy and gates. Return the actual paths, callable/CLI and tests, limitations, base/head SHA.

### Task 2: Qualify the saved successor

The controller adapts the previous one-shot launcher to submit only the saved 5,245 IDs. Authenticate its predecessor, pinned assets, seed and row origin. Respect the quoted $20 ceiling and 50-minute function limit. Independently reopen the durable successor, compare the terminal alignment and teacher, report charges, and keep it outside production. No opening regeneration, unrelated request or trainer run.

### Task 3: Run and reconcile two calibration shards

Use only the authenticated outputs from Task 1 after Task 2 passes. A separately bounded calibration reservation must cover both four-H200 workers, controlled restart, storage and readback. Verify limits and provider prices before spending. Bind paid input and code hashes into the receipts. Exercise a real interruption of the collector and read the resulting files independently. Report partial work as partial. Do not dispatch ten workers.

### Task 4: Prepare the approval request

From all 200 attempted families compute retained reply mix, unique usable positions, elapsed worker and wall time, billed USD per million, and bytes per retained position, including failed attempts in costs. Extrapolate remaining production cost and storage with explicit assumptions, uncertainty, and shortfall. Stop with the step-5 request.
