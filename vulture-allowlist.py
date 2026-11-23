"""vulture allowlist: references that mark dynamically-used names as used.

One reference per line, each with a reason comment. Empty by design: add an
entry only when vulture reports a name the code uses through dynamic access,
framework injection, or a name table. The file is scanned together with the
package (`vulture your_package vulture-allowlist.py`), so a reference here
counts as a use.
"""

# Public library symbols consumed by gpu/modal_workers/* (outside the vulture
# package scan path), PyTorch nn.Module.forward / tensor protocol hooks, and
# serialized dataclass schema fields.
# ruff: noqa: B018, F821
# mypy: ignore-errors

# glm_flash_drafter/budget.py — used by gpu/modal_workers/common.py & CLI/tests
gpu_spec  # StageTopology field consumed by gpu.modal_workers.common
gpu_count  # StageTopology field consumed by gpu.modal_workers.common
volume_version  # StageTopology schema field serialized via asdict
remaining_usd  # BudgetSummary schema field serialized to budget.json
estimated_storage_monthly_usd  # BudgetSummary schema field serialized to budget.json
active_reservations  # BudgetSummary schema field serialized to budget.json
completed_runs  # BudgetSummary schema field serialized to budget.json
compute_run_cost_usd  # Public cost calculator used by gpu.modal_workers.common
reserve_run  # Public BudgetLedger API used by Modal workers
reserve_wave  # Public BudgetLedger API used by gpu.modal_workers.common
record_actual  # Public BudgetLedger API used by gpu.modal_workers.common
approve_cap_increase  # Public BudgetLedger governance API for cap approvals
record_pass  # Public GateLedger API used by Modal workers

# glm_flash_drafter/drafter.py — PyTorch nn.Module hooks & Stage 3 worker API
requires_grad  # PyTorch Tensor attribute frozen on target copies
forward  # PyTorch nn.Module forward() invoked via module.__call__
compute_teacher_logits  # Public drafter method invoked by gpu.modal_workers.stage3_train

# glm_flash_drafter/feature_cache.py — used by Stage 1b/2/3 Modal workers
queued_bytes  # ByteBudgetQueue property used by gpu.modal_workers.stage1_capture
try_push  # ByteBudgetQueue method used by gpu.modal_workers.stage1_capture
feature_bytes  # CacheSample field read by Stage 2/3 workers
write_sample  # FeatureCacheWriter API used by gpu.modal_workers.stage1_capture
last_read_slot_count  # FeatureCacheReader diagnostic property
read_sample  # FeatureCacheReader API used by Stage 2/3 workers

# glm_flash_drafter/features.py — used by Stage 1b/3/4 Modal workers
projected_input_dim  # FeatureSet property serialized in Stage 4 reports
total_vectors_per_token  # CapturePoolPlan property recorded in Stage 1b manifests

# glm_flash_drafter/offline_eval.py — serialized Stage 3 report dataclass fields
eligible_anchor_count  # OfflineArmReport schema field serialized to JSON
by_domain_s_tau  # OfflineArmReport schema field serialized to JSON
by_length_bin_s_tau  # OfflineArmReport schema field serialized to JSON
delta_vs_control_mean  # ArmRankingEntry schema field serialized to JSON
delta_vs_control_lcb  # ArmRankingEntry schema field serialized to JSON
delta_vs_control_ucb  # ArmRankingEntry schema field serialized to JSON

# glm_flash_drafter/probe_screen.py — Stage 2 output dataclass & converter
lcb_gains_by_round  # GreedySelectionResult schema field serialized to JSON
to_feature_set  # GreedySelectionResult conversion API for Stage 3

# glm_flash_drafter/regeneration.py — used by gpu/modal_workers/stage1_capture.py
reasoning_effort  # GenerationRecipe schema field serialized to journal
clear_thinking  # GenerationRecipe schema field serialized to journal
reserve_attempt  # RegenerationJournal API used by Stage 1a worker
commit_attempt  # RegenerationJournal API used by Stage 1a worker
accepted_turn_ids  # RegenerationJournal API used by Stage 1a worker

# glm_flash_drafter/serving_eval.py — serialized Stage 4 report dataclass fields
marginal_survival_by_pos  # DecodingAcceptanceSummary schema field serialized to JSON
conditional_accept_by_pos  # DecodingAcceptanceSummary schema field serialized to JSON
requires_custom_separate_stream_hook  # BenchmarkPlan field consumed by Stage 4 worker
buckets  # BenchmarkPlan field consumed by Stage 4 worker
min_prompts_per_bucket  # BenchmarkPlan field consumed by Stage 4 worker
interleaved_rounds  # BenchmarkPlan field consumed by Stage 4 worker
concurrencies  # BenchmarkPlan field consumed by Stage 4 worker
capture_attribution_steps  # BenchmarkPlan field consumed by Stage 4 worker
use_forced_acceptance  # BenchmarkPlan field consumed by Stage 4 worker

# glm_flash_drafter/target_adapter.py — Protocol & context-manager signatures
__sub__  # TensorLike protocol operator signature
other  # TensorLike.__sub__ protocol parameter name
hook  # ForwardHookModule.register_forward_hook protocol parameter name
matched  # ParityReport schema field consumed by Gate 0 worker
dtype_name  # ParityReport schema field consumed by Gate 0 worker
teacher_m45  # RawBlockCaptureSession attribute consumed by Stage 1b worker
exc_type  # Context manager __exit__ protocol parameter
exc_value  # Context manager __exit__ protocol parameter
traceback  # Context manager __exit__ protocol parameter

# glm_flash_drafter/trainer.py — used by gpu/modal_workers/stage3_train.py
to_drafter_config  # Stage3ArmSpec conversion API used by Stage 3 worker
