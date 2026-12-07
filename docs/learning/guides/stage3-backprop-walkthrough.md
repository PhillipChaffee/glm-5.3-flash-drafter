# Stage 3 backpropagation walkthrough in `gpu/modal_workers/stage3_train.py`

Backpropagation computes gradients (the slope of the loss for each weight) so an optimizer can update the model. In [gpu/modal_workers/stage3_train.py](../../../gpu/modal_workers/stage3_train.py), one optimizer step runs forward and backward on one 8-position draft block at a time.

Each block divides its `float32` loss numerator by the step total `total_valid` before calling `.backward()`. After all blocks in the step finish, the worker clips trainable gradients and updates `bfloat16` weights with `AdamW`.

This guide walks through every backpropagation line in `gpu/modal_workers/stage3_train.py` and the model layers it calls in [glm_flash_drafter/drafter.py](../../../glm_flash_drafter/drafter.py). Shared project terms follow the [domain glossary](../../../CONTEXT.md).

## Where backpropagation lives in `gpu/modal_workers/stage3_train.py`

Only the middle of `gpu/modal_workers/stage3_train.py` runs training and backpropagation. The lower half runs offline evaluation, budget ledgers, and Modal entrypoints.

| Line range | Symbol | Role in backpropagation |
| --- | --- | --- |
| `72-79` | `_AnchorBlock` | Stores one 8-position draft block, Markov history, and valid mask. |
| `107-123` | `_load_drafter_frozen_tensors`, `_assert_teacher_norm_frozen` | Loads frozen target weights and guards `teacher_norm` from training. |
| `130-163` | `_extract_anchor_blocks` | Slices a training sample into 8-position anchor blocks. |
| `166-207` | `_forward_block_logits` | Runs the drafter forward pass and the frozen teacher forward pass. |
| `210-247` | `_compute_block_loss_tensor` | Computes `CE`, `TV`, and confidence `BCE` into one scalar block loss. |
| `311-337` | `_run_optimizer_step` | Scales each block loss by `1 / total_valid`, calls `.backward()`, clips, and steps `AdamW`. |
| `351-455` | `_mask_block_to_ceiling`, `_consume_sample_blocks`, `_run_training_samples` | Streams samples, caps partial blocks at `total_tokens`, and flushes steps. |
| `550-637` | `_execute_stage3_train_arm` | Builds the `bfloat16` drafter, runs shared init, and creates `AdamW`. |
| `640-1057` | Offline eval and Modal controllers | Runs under `torch.no_grad()` or dispatches remote jobs, with zero backprop. |

## One concrete example we follow throughout

To make every line concrete, we follow one optimizer step with two blocks (`step_block_limit = 2`) and a 3-token vocabulary `{0, 1, 2}`. These logits and 3-token tables are illustrative teaching numbers, not measured outputs from the `154,880`-token GLM-5.3-Flash model.

- Block 0: 3 valid positions (`j = 0, 1, 2`) and 5 masked rows (`valid_mask = (1, 1, 1, 0, 0, 0, 0, 0)`).
- Block 1: 2 valid positions (`j = 0, 1`) and 6 masked rows (`valid_mask = (1, 1, 0, 0, 0, 0, 0, 0)`).
- Step valid count (`stage3_train.py:318`): `total_valid = 3 + 2 = 5`.
- Every intermediate loss and gradient below comes from running these exact numbers in PyTorch.

## Step 1: Freezing target weights and creating `AdamW` (`:107-123`, `:570-599`)

Before training starts, `_execute_stage3_train_arm` separates frozen target weights from trainable drafter weights and casts the entire model to `bfloat16`. Bfloat16 is a 16-bit float with the exponent range of `float32` and lower precision.

```python
# gpu/modal_workers/stage3_train.py:588-598
frozen = _load_drafter_frozen_tensors(model_path, device=device)
drafter = build_glm_dspark_drafter(train_cfg.to_drafter_config(), frozen).to(
    device=device, dtype=t_mod.bfloat16
)
runtime = _WorkerRuntime(torch_mod=torch_mod, drafter=drafter, device=device)
_assert_teacher_norm_frozen(drafter)
trunk_hashes, fc_hashes = _apply_matched_shared_init(runtime, feature_set, train_cfg.seed)
trainable = [param for param in drafter.parameters() if param.requires_grad]
optimizer = t_mod.optim.AdamW(
    trainable, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
)
```

- Lines `107-116` and `588`: `_load_drafter_frozen_tensors` reads `embed_tokens`, `lm_head`, and `teacher_norm` from the target safetensors on the active device.
- Lines `589-591`: `build_glm_dspark_drafter` copies those three tensors into the drafter and sets `param.requires_grad = False` on all three (`glm_flash_drafter/drafter.py:315-317`). Calling `.to(device=device, dtype=bfloat16)` places both trainable and frozen weights in `bfloat16` with no `float32` master weights.
- Lines `119-123` and `593`: `_assert_teacher_norm_frozen` raises `RuntimeError` if any parameter in `drafter.teacher_norm` has `requires_grad = True`. The worker calls this guard again before every save (`:281`) and after every resume (`:292`).
- Line `594`: `_apply_matched_shared_init` (`gpu/modal_workers/stage3_runtime.py:63-94`) re-seeds trunk weights and per-slot `fc` columns inside `torch.no_grad()` so initialization never enters an autograd graph.
- Lines `595-598`: Filters `drafter.parameters()` to only `requires_grad = True` weights and constructs `AdamW`. No learning-rate scheduler exists in `stage3_train.py`, so `AdamW` runs at a constant rate.

## Step 2: Slicing anchor blocks and capping at the ceiling (`:130-163`, `:351-455`)

An anchor block is one 8-position draft window anchored at token `anchor_pos` immediately before a supervised span. `_run_training_samples` streams samples, builds anchor blocks, trims partial blocks at `total_tokens`, and collects them into `pending`.

```mermaid
flowchart LR
    S["Sample from stream<br/>tokens + loss_mask"] --> EX["_extract_anchor_blocks<br/>stage3_train.py:130"]
    EX --> MASK["_mask_block_to_ceiling<br/>stage3_train.py:351"]
    MASK --> B0["Block 0: 3 valid rows<br/>offsets j = 0, 1, 2"]
    MASK --> B1["Block 1: 2 valid rows<br/>offsets j = 0, 1"]
    B0 --> P["pending list (2 blocks)<br/>total_valid = 3 + 2 = 5"]
    B1 --> P
```

- Lines `137-149` (`_extract_anchor_blocks`): Walks `pos` from `1` to `seq_len - 1` and skips positions where `loss_mask[pos] == 0`. At each supervised start, it slices up to 8 tokens and pads trailing short blocks with `mask_token_id` (`154856`) and `valid = 0`.
- Lines `150-162`: Sets `anchor_pos = pos - 1` and `draft_token_ids = (anchor_tok, mask * 7)` so rows `1..7` never see future tokens directly. Sets `prev_token_ids = (anchor_tok, *targets[:-1])` for the Markov head. Field `target_token_ids` is stored on `_AnchorBlock` but never read by the loss.
- Lines `351-364` (`_mask_block_to_ceiling`): When fewer than `len(valid)` supervised positions remain before `total_tokens`, it zeroes later positions in `valid_mask` and returns `next_offset`. Because it keeps the original anchor and row offsets `j = 0..7`, resuming later applies the exact original `exp(-j / 4)` weights.
- Lines `409-420` (`_consume_sample_blocks`): Appends each masked block to `pending`, adds `sum(block.valid_mask)` to `state.tokens_seen`, and advances `(cursor_idx, block_idx, block_offset)`. When `len(pending) >= batch_size * grad_accum_steps` or `state.tokens_seen == total_tokens`, line `418` calls `_apply_pending_step`.
- Line `443`: `step_block_limit` equals `batch_size * grad_accum_steps`. Here `batch_size` counts 8-position blocks, not full documents.

## Step 3: Forward pass and frozen teacher path (`:166-207`, `:318-327`)

Inside `_run_optimizer_step`, the worker decodes each sample once and runs `_forward_block_logits` on each block in `step_items`. That produces `float32` draft logits attached to the autograd graph, `float32` teacher logits with no graph, and `bfloat16` confidence logits attached to the graph.

```mermaid
flowchart LR
    P["pending: Block 0 (3) + Block 1 (2)<br/>total_valid = 5"] --> DEC["_decode_sample_tensors<br/>ctx + teacher_m45 (no grad)"]
    DEC --> DR["drafter(...) in bfloat16<br/>stage3_train.py:191"]
    DEC --> TCH["compute_teacher_logits(t_slice)<br/>inside torch.no_grad()"]
    DR --> DL["draft_logits (cast to fp32)<br/>conf_logits (bfloat16)"]
    TCH --> TL["teacher_logits (cast to fp32)<br/>requires_grad = False"]
```

- Line `318`: Computes `total_valid = sum(sum(block.valid_mask) for _, block in step_items)` before any forward pass runs. In our example, `total_valid = 3 + 2 = 5`.
- Lines `324-326`: Calls `_decode_sample_tensors` (`gpu/modal_workers/stage3_runtime.py:97-131`) only when `sample.sample_index` changes. Both `ctx` and `teacher` are decoded data tensors with `requires_grad = False`.
- Lines `174-183` (`_forward_block_logits`): Calls `build_document_window_mask` so draft rows attend to context positions `a - W <= t < a` plus all 8 draft rows bidirectionally. Note `context_doc_ids` is fixed to `(0,) * seq_len`, which assumes one document per sample.
- Lines `184-190`: Builds integer tensors `pos_ids = [0..seq_len-1, a..a+7]`, `draft_ids`, and `prev_ids`. None of these integer inputs carry gradients.
- Lines `191-197`: Calls `drafter(...)` in `bfloat16`, entering `_GlmDSparkDrafter.forward` (`glm_flash_drafter/drafter.py:513-546`):
  - `context_states = self.project_context(context_features)` (`:521`) runs optional `pre_fc_norms`, `fc`, and `hidden_norm`.
  - `hidden_states = self.embed_tokens(draft_token_ids)` (`:522`) looks up frozen embeddings.
  - Five `_DraftLayer` blocks (`:524-527`) attend over `cat([k_proj(context_states), k_proj(hidden_states)])` and `cat([v_proj(context_states), v_proj(hidden_states)])` (`:411-412`).
  - `post_norm = self.norm(hidden_states)` and `logits = self.lm_head(post_norm)` (`:528-529`) project through frozen `lm_head`.
  - `prev_emb = self.markov_w1(prev_token_ids.long())` and `logits = logits + self.markov_w2(prev_emb)` (`:536-537`) add the Markov correction.
  - `confidence_logits = self.confidence_head(cat([post_norm, prev_emb], dim=-1)).squeeze(-1)` (`:538-539`) predicts acceptance overlap.
- Lines `198-202`: Slices `teacher_m45[:, a : min(a + 8, seq_len), :]`. If fewer than 8 rows exist at sequence end, line `202` repeats the last teacher row to length 8. Those padded rows have `valid_mask = 0`.
- Lines `203-207`: Casts `out["logits"]` to `float32`, runs `drafter.compute_teacher_logits(t_slice)` inside `torch.no_grad()` (`drafter.py:508-511`) and casts it to `float32`, and returns `out["confidence_logits"]` still in `bfloat16`.

## Step 4: Building the scalar block loss (`:210-247`)

`_compute_block_loss_tensor` turns draft logits, teacher logits, and confidence logits into one scalar sum over the valid rows of the block. It does not divide by `valid_count` here because division happens by `total_valid` at line 328.

```mermaid
flowchart LR
    DL["draft_logits (fp32)"] --> CE["CE vs argmax(teacher_logits)<br/>weight 0.1"]
    DL --> TV["TV = 0.5 * L1(p_teach, p_draft)<br/>weight 0.9"]
    TL["teacher_logits (fp32, no grad)"] --> CE
    TL --> TV
    CE --> TNUM["token_num<br/>sum(decay * (0.1*CE + 0.9*TV) * valid)"]
    TV --> TNUM
    TV -. "tv.detach() cuts grad" .-> CTGT["conf target = clamp(1 - tv, 0, 1)"]
    CL["conf_logits (cast to fp32)"] --> CBCE["conf_bce<br/>weight 1.0"]
    CTGT --> CBCE
    CBCE --> CNUM["conf_num<br/>sum(decay * conf_bce * valid)"]
    TNUM --> LSUM["loss_sum = token_num + 1.0 * conf_num"]
    CNUM --> LSUM
```

- Lines `223-225`: Applies `softmax` to both logits to get `teacher_probs` and `draft_probs`, and takes `target_ids = teacher_logits.argmax(dim=-1)`. Only `draft_probs` carries `requires_grad = True`.
- Lines `226-230`: Builds `valid_t` in `float32` and computes per-position cross-entropy `ce` against `target_ids` with `reduction="none"`. Then line `230` computes true total variation distance `tv = 0.5 * (teacher_probs - draft_probs).abs().sum(dim=-1)`. Cross-entropy penalizes low probability on the top teacher token, and total variation distance measures half the L1 gap between the two probability distributions.
- Lines `231-234`: Loads exponential position decay `decay = exp(-j / 4)` from `glm_flash_drafter/objectives.py:69-81` (`1.0, 0.7788, 0.6065, 0.4724, 0.3679, 0.2865, 0.2231, 0.1738`, summing to `3.909`). Computes `token_num = (decay * (0.1 * ce + 0.9 * tv) * valid_t).sum()`.
- Lines `235-237`: Initializes `conf_num = 0.0`, then builds `targets = (1.0 - tv.detach()).clamp(0.0, 1.0)`. Calling `.detach()` makes `targets` a stop-gradient constant so confidence loss cannot push `draft_probs` or `draft_logits`.
- Lines `238-241`: Casts `conf_logits` to `float32`, computes `binary_cross_entropy_with_logits` (`reduction="none"`), and sums `conf_num = (decay * conf_bce * valid_t).sum()`. Binary cross-entropy trains the confidence head to predict token-level overlap `1 - TV`.
- Lines `242-247`: Sums `loss_sum = token_num + 1.0 * conf_num` and returns `(loss_sum, float(loss_sum.detach().item()), int(sum(block.valid_mask)))`. Calling `.item()` forces a GPU-to-CPU synchronization on every block.

Running our concrete 2-block example through lines `223-247` in PyTorch gives these exact values:

| Block and offset `j` | `decay` | `target_id` | `p_teacher` | `p_draft` | `ce` | `tv` | `conf_target` | `conf_bce` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Block 0, `j = 0` | `1.0000` | `0` | `[0.8438, 0.1142, 0.0420]` | `[0.6652, 0.2447, 0.0900]` | `0.4076` | `0.1786` | `0.8214` | `0.5634` |
| Block 0, `j = 1` | `0.7788` | `0` | `[0.6897, 0.2537, 0.0566]` | `[0.2119, 0.5761, 0.2119]` | `1.5514` | `0.4777` | `0.5223` | `0.7352` |
| Block 0, `j = 2` | `0.6065` | `1` | `[0.1065, 0.7870, 0.1065]` | `[0.3837, 0.3837, 0.2327]` | `0.9580` | `0.4033` | `0.5967` | `0.6931` |
| Block 1, `j = 0` | `1.0000` | `1` | `[0.1142, 0.8438, 0.0420]` | `[0.0996, 0.7361, 0.1643]` | `0.3064` | `0.1222` | `0.8778` | `0.4355` |
| Block 1, `j = 1` | `0.7788` | `0` | `[0.8438, 0.1142, 0.0420]` | `[0.6652, 0.0900, 0.2447]` | `0.4076` | `0.2027` | `0.7973` | `0.6387` |

- Block 0 totals (`valid_count = 3`): `token_num = 0.9354`, `conf_num = 1.5564`, `loss_sum = 2.4918`.
- Block 1 totals (`valid_count = 2`): `token_num = 0.3145`, `conf_num = 0.9329`, `loss_sum = 1.2474`.

## Step 5: Per-block scaled `.backward()` at line 328 and gradient routing (`:318-329`)

Gradient accumulation adds parameter gradients across multiple blocks before one optimizer step. Line `328` is the single line in `gpu/modal_workers/stage3_train.py` that runs PyTorch autograd.

```python
# gpu/modal_workers/stage3_train.py:318, 323-329
total_valid = sum(sum(block.valid_mask) for _, block in step_items)
...
for sample, block in step_items:
    if sample.sample_index != decoded_sample_id:
        ctx, teacher = _decode_sample_tensors(runtime, sample, width_units)
        decoded_sample_id = sample.sample_index
    loss_t, loss_sum, valid_count = _compute_block_loss_tensor(runtime, ctx, teacher, block)
    (cast("Any", loss_t) / float(total_valid)).backward()
    step_pairs.append((loss_sum, valid_count))
```

```mermaid
flowchart RL
    SC["(loss_t / total_valid).backward()<br/>fp32 scalar -> fp32 loss grads"] --> DLG["dL / d(draft_logits)<br/>cast fp32 -> bfloat16"]
    SC --> CLG["dL / d(conf_logits)<br/>cast fp32 -> bfloat16"]
    DLG --> LMH["frozen lm_head<br/>no weight grad, passes dL/d(post_norm)"]
    DLG --> MW2["markov_w2.grad<br/>then into markov_w1.grad"]
    CLG --> CH["confidence_head.grad<br/>passes into post_norm + markov_w1.grad"]
    LMH --> TRUNK["norm -> 5 _DraftLayers<br/>all 5 k_proj/v_proj sum into context_states"]
    CH --> TRUNK
    TRUNK --> FC["hidden_norm -> fc -> pre_fc_norms<br/>stops at ctx and frozen embed_tokens"]
```

### Why dividing by `total_valid` before `.backward()` works

Differentiation is linear. Calling `(L_0 / 5).backward()` and then `(L_1 / 5).backward()` produces the exact same `.grad` values as `((L_0 + L_1) / 5).backward()`. In our PyTorch run, both paths produce identical gradients (`torch.allclose` passes on all four tensors).

- On Block 0, line `328` runs `(2.4918 / 5.0).backward()` (`0.4984`). It adds gradients into each trainable `.grad` buffer and frees the Block 0 graph right away.
- On Block 1, line `328` runs `(1.2474 / 5.0).backward()` (`0.2495`). It adds Block 1 gradients onto the existing `.grad` buffers and frees the Block 1 graph.
- Peak activation memory therefore stays `O(1)` in `batch_size * grad_accum_steps`. Only one block of 5-layer attention activations and logits lives in VRAM at a time.
- Dividing every block by `total_valid = 5` also avoids mean-of-means bias. A naive mean of block means divides the 3 tokens in Block 0 by `6` and the 2 tokens in Block 1 by `4`. That mistake gives Block 1 tokens `1.5x` the weight of Block 0 tokens.

### Exact gradients produced in our 2-block example

At Block 0, `j = 0`, the teacher puts `0.8438` probability on token `0`. The drafter puts only `0.6652` on token `0` and too much mass on tokens `1` and `2`:

- `0.1 * CE / 5` contributes `[-0.0067, +0.0049, +0.0018]` to `draft_logits`.
- `0.9 * TV / 5` contributes `[-0.0401, +0.0293, +0.0108]` to `draft_logits`.
- Total `dL / d(draft_logits)` at `j = 0` is `[-0.0468, +0.0342, +0.0126]`. Gradient descent subtracts this vector, so token `0` rises while tokens `1` and `2` drop, and the three terms sum to `0.0`.
- For confidence at `j = 0`, `sigmoid(0.5) = 0.6225` is below target `0.8214`. Therefore `dL / d(conf_logit) = (1 / 5) * (0.6225 - 0.8214) = -0.0398`, which pushes `conf_logit` upward.
- At masked row `j = 3` (`valid_mask[3] == 0`), both `dL / d(draft_logits)` and `dL / d(conf_logit)` equal `0.0`.
- Running `(conf_num / 5).backward()` alone leaves `draft_logits.grad` as `None`. That shows `tv.detach()` blocks confidence loss from changing `draft_logits`.

### Where gradients flow inside `_GlmDSparkDrafter`

As `.backward()` walks back from `float32` logits into the `bfloat16` model (`glm_flash_drafter/drafter.py:399-546`), each module plays one exact role:

| Module or tensor | Location | Populates `.grad`? | Backward behavior |
| --- | --- | --- | --- |
| `out["logits"].to(float32)` and `conf_logits.to(float32)` | `stage3_train.py:204, 239` | No (cast op) | Converts incoming `float32` loss gradients down to `bfloat16`. |
| `lm_head.weight` | `drafter.py:315-317, 529` | No (frozen) | Leaves `lm_head.weight.grad` as `None`, but passes `dL_tok / d(post_norm)` backward to `norm`. |
| `markov_w2.weight` | `drafter.py:488, 537` | Yes | Receives gradients only from `L_tok` (`CE + TV`) and passes them to `prev_emb`. |
| `confidence_head.{weight,bias}` | `drafter.py:493, 538-539` | Yes | Receives gradients from `L_conf` and passes them backward into both `post_norm` and `prev_emb`. |
| `markov_w1.weight` | `drafter.py:485, 536-539` | Yes | Sums gradients from `markov_w2` (`L_tok`) and `confidence_head` (`L_conf`). |
| `norm` and 5 `_DraftLayer`s | `drafter.py:441-484, 524-528` | Yes | Sums `L_tok` (via `lm_head`) and `L_conf` (via `confidence_head`) through all 5 attention and MLP layers. |
| `context_states` -> `hidden_norm` -> `fc` -> `pre_fc_norms` | `drafter.py:411-412, 498-506` | Yes | All 5 layers' `k_proj` and `v_proj` backward passes sum into `context_states`, then update `hidden_norm`, `fc`, and optional `pre_fc_norms`. |
| `embed_tokens.weight` | `drafter.py:315-317, 522` | No (frozen) | Stops gradients at layer 0 input without populating `embed_tokens.weight.grad`. |
| `teacher_norm.weight` | `drafter.py:315-317, 508-511` | No (frozen + `no_grad`) | Completely outside the autograd graph. |
| `ctx`, `teacher_m45`, `pos_ids`, `attn_mask` | `stage3_train.py:181-196` | No (input leaves) | Gradients terminate at the input boundary. |

Notice the two-sided split on confidence loss. Detaching `tv` stops `L_conf` from pushing `draft_logits` or `markov_w2`, yet `conf_input = cat([post_norm, prev_emb])` (`drafter.py:538`) is not detached. With `CONF_WEIGHT = 1.0`, `L_conf` still shapes `post_norm`, all 5 trunk layers, `fc`, and `markov_w1`.

## Step 6: Mean loss, gradient clipping, `AdamW.step()`, and `zero_grad()` (`:330-337`)

Gradient clipping rescales all parameter gradients together when their combined L2 norm exceeds `max_grad_norm` (`1.0` by default). Lines `330-337` finish the step and reset buffers for the next batch.

```python
# gpu/modal_workers/stage3_train.py:330-337
mean_loss = _trainer.accumulate_valid_count_loss(step_pairs)
trainable = [p for p in cast("Any", runtime.drafter).parameters() if p.requires_grad]
cast("Any", runtime.torch_mod).nn.utils.clip_grad_norm_(
    trainable, max_grad_norm, error_if_nonfinite=True
)
cast("Any", optimizer).step()
cast("Any", optimizer).zero_grad()
return mean_loss
```

- Line `330`: Calls `accumulate_valid_count_loss(step_pairs)` (`glm_flash_drafter/trainer.py:265-300`), which computes `sum(loss_sum) / sum(valid_count)`. In our example, `(2.4918 + 1.2474) / 5 = 0.7478`. It raises `ValueError` if any block loss is non-finite.
- Line `331`: Rebuilds the `trainable` list by filtering `p.requires_grad` so frozen parameters (`embed_tokens`, `lm_head`, `teacher_norm`) never enter norm clipping.
- Lines `332-334`: Calls `clip_grad_norm_(trainable, max_grad_norm, error_if_nonfinite=True)` in `bfloat16`. If any gradient is `NaN` or `Inf`, PyTorch raises `RuntimeError` immediately before `optimizer.step()` can corrupt weights.
- Line `335`: Calls `optimizer.step()`. That updates every `bfloat16` trainable parameter using `bfloat16` `AdamW` moment states (`exp_avg` and `exp_avg_sq`) and weight decay (`0.01`).
- Line `336`: Calls `optimizer.zero_grad()`. That clears `.grad` buffers so gradients from this step do not bleed into the next step.
- Lines `385-393` (`_apply_pending_step`): Stores `mean_loss` in `state.final_loss`, clears `pending`, increments `state.step`, and writes a rolling training checkpoint every `checkpoint_every_steps` (`500` by default).

## Why it is built this way and operational gotchas

Historical records in git, GitHub Issues, and docs separate documented contracts from inferred engineering rationale and open gaps. All Stage 3 code currently lives on branch `combined-regen-capture` and has no merged pull request on `main`.

| Design choice | Evidence tier | Source or reasoning |
| --- | --- | --- |
| `0.1` CE + `0.9` true TV + `1.0` conf BCE and `exp(-j/4)` decay | Direct | Approved in GitHub Issue #3 (2026-10-24), PR #10, and [first-drafter-recommendation.md](../../research/first-drafter-recommendation.md). Coefficients follow DSpark defaults from predecessor `GLM-5` Issue #41 rather than a local tuning sweep. |
| Keeping CE alongside TV and using teacher-argmax targets | Direct | [layer-stream-selection-plan-inputs.md](../../research/layer-stream-selection-plan-inputs.md) notes pure TV gradients (`0.5 * q_k * (s_k - sum_i q_i s_i)`) stall when `q_k` is near `0`. Commit `e84e0e1` switched CE from recorded tokens to `teacher_logits.argmax(dim=-1)`. |
| Valid-count denominator (`sum(loss_sum) / sum(valid_count)`) | Direct | Documented in Issue #3 and `glm_flash_drafter/trainer.py:268-271` to stop variable-length or partially masked microbatches from biasing gradients. |
| Frozen `teacher_norm` enforced at build, save, and resume | Direct | Required by Issue #3 and [target-contract.md](../../target-contract.md) so raw `M45` is normalized once. `glm_flash_drafter/trainer.py:155-156` blocks unfrozen `teacher_norm` to prevent target drift across resumes. |
| Mid-block ceiling masking (`_mask_block_to_ceiling`) | Direct | Commit `ba488ca26af9fc19164f9947df59c87e916b5fa3` and [arm-a-native-trainer-qualification.md](../../research/arm-a-native-trainer-qualification.md) explain mid-block stops that keep original block offsets and decay weights across 10M milestones. |
| Per-block `(loss_t / total_valid).backward()` | Direct (comment) / Inferred (memory) | Commit `4010587` collected all block loss tensors before one `.backward()`. Commit `77b62a6` switched to per-block `.backward()` with test comment `# O(1) VRAM: backward called once per block!`, which is consistent with freeing each block graph early, though no peak-VRAM numbers exist in the repo. |
| `tv.detach()` on confidence targets | Direct (clause) / Inferred (reason) | Issue #3 specifies detached `1 - TV` without stating why. Detaching `tv` appears to treat overlap as a fixed label so confidence BCE does not reshape token probabilities directly. |
| `error_if_nonfinite=True` on `clip_grad_norm_` | Inferred | Added in commit `e84e0e1` with no body. It is consistent with finite-value guards in `trainer.py:286-288` and `stage3_train.py:640-646`, likely to fail fast before `optimizer.step()` updates weights. |

Operational gotchas to keep in mind when changing `gpu/modal_workers/stage3_train.py`:

- Unused `warmup_ratio`: `TrainingRunConfig` (`glm_flash_drafter/trainer.py:125, 139`) bounds `warmup_ratio` and hashes it into the resume recipe, but `stage3_train.py` creates no LR scheduler.
- Full `bfloat16` optimization: Weights, `.grad` tensors, `clip_grad_norm_`, and `AdamW` moments all stay in `bfloat16` while loss math runs in `float32`.
- Incomplete `_objective_sha256` (`:250-258`): Hashes `_extract_anchor_blocks`, `_forward_block_logits`, `_compute_block_loss_tensor`, and `_mask_block_to_ceiling`, but omits `_run_optimizer_step` and `_GlmDSparkDrafter.forward`.
- Per-block host sync (`:245`): `float(loss_sum.detach().item())` synchronizes GPU to CPU on every block inside `_run_optimizer_step`.
- Multiplication masking (`:234, 241`): Multiplying by `valid_t` keeps `0 * NaN = NaN`, so a non-finite logit on a padded row still poisons `loss_sum`.
- `O(seq_len^2)` compute per sample: Freeing each block graph keeps VRAM `O(1)` in blocks. However, every 8-position block re-runs `k_proj`, `v_proj`, and attention over the full context sequence.
- Duplicated `frozen` dict (`:588`): Local variable `frozen` stays in scope for the full run after `build_glm_dspark_drafter` copies its weights.
- Test coverage gaps: `tests/test_stage3_train.py` mocks PyTorch so CI runs without `torch`. Local real-PyTorch tests (`tests/test_stage3_teacher_targets.py`, `tests/test_exact_training_ceiling.py`) pass on single blocks with `conf_logits = None`, while multi-block real gradient parity, `tv.detach()` with `conf_logits`, and `error_if_nonfinite=True` remain untested.

### Evidence boundaries

- Executed locally in this session: The 2-block PyTorch calculation above matched per-block and summed `.backward()` identically and produced `draft_logits.grad is None` under `conf_num` alone. In the same Python 3.13 environment, `pytest tests/test_stage3_teacher_targets.py tests/test_exact_training_ceiling.py -v --no-cov` passed all 20 tests.
- Source inspection only: No GPU or Modal training run executed here. Statements about CUDA kernels, peak H100 VRAM, and `bfloat16` `AdamW` stability come from source and docs, not execution.
- Sources not searched: Google Drive documents (narrowed to in-repo docs), real-time chat, infrastructure telemetry, error trackers, and product analytics warehouses (no matching MCP tools available).

## TL;DR

`gpu/modal_workers/stage3_train.py` sums `total_valid` upfront and runs `(loss_t / total_valid).backward()` per block to match one summed loss while freeing each block graph immediately. Loss math runs in `float32` with `tv.detach()` shielding `draft_logits` from confidence loss, and `AdamW` updates trainable `bfloat16` weights after global gradient clipping.

Threads worth chasing next:

- Run `how` on `glm_flash_drafter/drafter.py` to trace attention masking, RoPE, and the Markov head inside `_GlmDSparkDrafter.forward`.
- Run `why` on `bfloat16` `AdamW` states and the unused `warmup_ratio` field before launching longer Stage 3 GPU runs.
- Add a real-PyTorch test with `conf_logits` enabled and two blocks per step to test `tv.detach()`, `error_if_nonfinite=True`, and multi-block gradient parity.
