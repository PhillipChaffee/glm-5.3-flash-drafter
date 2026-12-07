# Drafter foundations resources

## Knowledge

- [GLM mHC implementation](https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L218-L336)
  Exact pre/post gates, residual mixing, and final unweighted stream average.
- [mHC paper, revised version](https://arxiv.org/html/2512.24880v2#S4)
  Why residual mixing is constrained and how iterative normalization works.
- [Native DeepSeek DSpark implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark/blob/62af8fffb2f7030cac4de2f0169f5b8d1101b646/inference/model.py#L795-L935)
  Target-stream averaging, the drafter's own four streams, and learned final reduction.
- [GLU Variants Improve Transformer](https://arxiv.org/html/2002.05202v1#S2)
  Gated feed-forward networks and the SwiGLU form of a gated SiLU MLP.
- [GQA paper](https://arxiv.org/html/2305.13245v3#S2.SS2)
  Multiple query heads sharing fewer key/value heads.
- [RoFormer paper](https://arxiv.org/html/2104.09864v5#S3.SS2.SSS2)
  Position-dependent coordinate rotations and their frequency-base parameter.
- [GLM token mappings](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/tokenizer.json#L5-L94)
  Exact strings for stop tokens; compare with the pinned generation configuration.
- [Speculators reference losses](https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/losses/eager.py#L92-L142)
  Teacher-top-token cross-entropy and total-variation distance.
- [Surfing the Activation Wave](https://arxiv.org/abs/2610.12939v1)
  ELSI/ELSI-C layer selection, separate from the MLP activation function.
  Our [evaluation review](../research/elsi-evaluation-review.md) records the actual
  trained comparisons, modest/model-dependent gains, and missing runtime controls.
- [Supplied-token feature extraction](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py#L83-L134)
  The forward pass used for offline replay; contrast it with response generation.
- [Top-p sampling implementation](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/sample/ops/topk_topp_sampler.py#L545-L565)
  Cumulative-probability filtering, not a percentage of vocabulary or correctness.
- [Speculative decoding correctness](https://arxiv.org/abs/2211.17192v2)
  Accepted prefixes, correction/bonus tokens, and preserving the target distribution.
- [Timing definitions and reasoning streams](https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/docs/benchmarking/cli.md#understanding-the-latency-metrics)
  Time to first token, decode rate, and why hidden reasoning affects client measurements.
- [PyTorch optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
  Epochs, training batches, loss gradients, and optimizer updates.
- [Learning-rate warmup](https://huggingface.co/docs/transformers/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup)
  The initial learning-rate increase, separate from response sampling.
- [Munito base rates](https://docs.munito.ai/rate-limits) and
  [GLM-5.3-Flash model page](https://docs.munito.ai/models/zai-org-glm-5-3-flash)
  Shared request/input/output limits. The guide derives steady-rate planning floors.
- [Munito reasoning](https://docs.munito.ai/reasoning),
  [streaming usage](https://docs.munito.ai/streaming), and
  [prompt caching](https://docs.munito.ai/prompt-caching)
  Reasoning counts within completion tokens, cache-hit conditions, and usage fields.
- [Munito Chat schema](https://docs.munito.ai/api/createChatCompletion) and
  [API compatibility](https://docs.munito.ai/api-compatibility)
  These reviewed docs do not establish multi-response `n > 1` support or accounting.
- [Transformers generation controls](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
  Response counts are separate from temperature and top-p.
- [Backpropagation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) and
  [SGD](https://docs.pytorch.org/docs/2.14/generated/torch.optim.SGD.html)
  Loss gradients and the programmed update used in the exact numerical example.
- [AdamW](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html) and
  [Muon](https://docs.pytorch.org/docs/2.14/generated/torch.optim.Muon.html)
  Different update transformations and the role of gradient history.
- [Gradient accumulation](https://docs.pytorch.org/docs/2.14/notes/amp_examples.html#gradient-accumulation)
  Effective batch size across local batches, accumulation, and data-parallel workers.
- [Transformer normalization placement](https://arxiv.org/html/2002.04745v2) and
  [RAdam's early-update analysis](https://arxiv.org/html/1908.03265v4)
  Different explanations for warmup. Neither validates our RMSNorm/Muon combination.
- [Measuring the effects of data parallelism on neural network training](https://jmlr.org/papers/v20/18-789.html)
  Why larger batches do not automatically improve training.
- [Public Red Hat drafter card](https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/raw/1972f1f0ebb5c1219e0a1f3344d642c857f5dfb4/README.md)
  Reported optimizer rates and schedule, without a complete warmup or effective-batch recipe.
- [DSpark method](https://arxiv.org/html/2607.05147v1#S3.SS1),
  [Markov head](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py#L55-L90), and
  [draft operations](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/draft_ops.py#L96-L153)
  Parallel backbone work, sequential correction, and sampling before verification truncation.
- [Activation Wave PDF](https://arxiv.org/pdf/2610.12939v1)
  Feature concatenation, trained drafter comparisons, the low-entropy control,
  and reported ShareGPT/UltraChat distillation data. The 200 selection examples
  are not a stated full training-corpus size.
- [EAGLE-3 motivation](https://arxiv.org/html/2503.01840v3#S1),
  [fusion method](https://arxiv.org/html/2503.01840v3#S3.SS1), and
  [ablation](https://arxiv.org/html/2503.01840v3#S4.T2)
  Combining feature depths for drafting beyond the immediate next token.
- [EAGLE-3 capture points](https://github.com/SafeAILab/EAGLE/blob/91ae5f2ffa44a6e2cf50b7a1d19d899c7bbd5817/eagle/model/modeling_llama_kv.py#L1132-L1183)
  Deterministic completed-block counts. The [research review](../research/elsi-evaluation-review.md)
  records the detailed tuple-index comparison.

## Gaps

- The user has not yet demonstrated that the four-stream and constraint explanation is clear.
- These sources do not establish the best architecture or feature set for our custom run.
- The user reports understanding replay, causal visibility, and top-p mechanics.
  This does not establish RoPE understanding or long-term retention.
- The guide now explains stage placement, epochs, optimizer updates, and the
  reported paper procedures. Learner understanding of these additions is not yet confirmed.
- Provider eligibility, real collection speed, and the best training configuration
  remain unmeasured. The papers do not establish an optimal feature count for our drafter.
