# GLM-5.3-Flash drafter research

Shared terms for understanding, training, and evaluating a speculative drafter
with a frozen target model.

## Language

### Numerical representations and operations

**Vector**:
An ordered list of numbers representing a model quantity. [Source][linear-algebra]

**Matrix**:
A rectangular arrangement of numbers in rows and columns. [Source][linear-algebra]

**Element**:
One number at a specified position in a vector or matrix. [Source][linear-algebra]

**Dot product**:
The sum of products of matching elements of two equal-length real vectors.
[Source][attention]

**Matrix multiplication**:
A matrix product formed from dot products of left-matrix rows and right-matrix
columns. The left matrix's column count must equal the right matrix's row count.
[Source][linear-algebra]

**Transpose**:
The matrix obtained by exchanging the rows and columns of another matrix.
[Source][linear-algebra]

**Identity matrix**:
A square matrix with ones on its diagonal and zeros elsewhere.
Multiplication by it leaves a compatible vector or matrix unchanged.
[Source][identity-matrix]

**Mean**:
The sum of values divided by their count.
For vectors, the mean is computed separately for each element position.
[Source][mean]

**RMSNorm**:
Root mean square layer normalization, which scales a representation using its
root mean square with numerical stabilization.
A learned elementwise scale can follow that normalization. [Source][rmsnorm]

**Epsilon**:
A small positive constant used to stabilize a normalization denominator.
[Source][rmsnorm]

**Softmax**:
A function that exponentiates each input and divides each result by the sum of
those exponentials. [Source][softmax]

**Sigmoid**:
The function `1 / (1 + exp(-x))`, which maps a real number to a value between zero
and one. [Source][sigmoid]

### Models and token representations

**Target model**:
The frozen model whose next-token distribution the drafter learns to approximate.
The target model also verifies proposed tokens during speculative decoding.

**Drafter**:
A trained model that proposes candidate tokens for the target model to verify.

**Model parameter**:
A numerical value that controls a model computation and can be learned during
training. [Source][optimization]

**Token**:
A vocabulary unit represented by an identifier, such as a word or part of a word.
[Source][tokens]
_Avoid_: Word when a token is not a whole word.

**Input sequence**:
The ordered tokens supplied to a model computation. [Source][transformer]

**Token embedding**:
The vector retrieved from an embedding table using a token's vocabulary
identifier. [Source][embedding]

**Forward pass**:
A model computation that maps supplied inputs to representations and outputs
using the current parameters. [Source][optimization]

**Output head**:
The model component that maps a hidden state to vocabulary-wide next-token
logits. [Source][glm-output-head]

**Logits**:
Unnormalized scores for the possible next tokens, before softmax converts them
to probabilities. [Source][transformer]

**Base logits**:
Drafter logits before the previous-token sequential correction.
[Source][dspark-markov]

**Sequential correction**:
A drafter logit adjustment conditioned on the previous token.
During generation, later corrections wait for earlier proposed tokens.
[Source][dspark-markov]

**Causal visibility**:
The restriction that a position can use its current and preceding tokens,
but not later tokens. [Source][glm-causality]

**Padding mask**:
A mask that distinguishes real input tokens from padding positions.
[Source][cache-extraction]

**Supervision mask**:
A mask that selects prediction positions that contribute to the training loss.
It does not remove tokens from the model's visible input. [Source][loss-mask]

**Draft anchor**:
A known prefix token supplied to start a block of proposed successors.
It is not one of the new tokens being proposed. [Source][draft-backbone]

**Synthetic input block**:
The group of draft-anchor and mask-embedding rows processed together by the
drafter. [Source][draft-backbone]

**Proposed block**:
An ordered group of candidate continuation tokens produced by the drafter.
[Source][speculative-decoding]

**Response generation**:
Producing a continuation by repeatedly selecting and appending new tokens.
[Source][sampling]

**Response regeneration**:
Producing new assistant replies to existing prompts with the target model.
[Project usage][pilot-plan]

**Prompt corpus**:
A collection of input requests and required context used to elicit target-model responses.
[Project usage][pilot-plan]

**Task category**:
A label for the type of work requested by an input, distinct from its source
dataset and number of conversation turns. [Project usage][dataset-policy]

**Data mixture**:
The relative shares of declared groups in a dataset, measured with an explicit
counting unit. [Project usage][dataset-policy]

**Response variant**:
One of several separately generated responses to the same complete input prefix.
Its text can match another variant. [Source][response-count]

**Logical turn**:
A source-conversation turn within a regenerated version, identified independently
of generation attempts. [Project usage][token-record-contract]

**Generation attempt**:
One admitted effort to generate a response for a logical turn, including failed
or unresolved efforts. [Project usage][token-record-contract]

**Generation recipe**:
The model, formatting, numerical, sampling, and limit settings that govern response
generation. [Project usage][token-record-contract]

**Collection journal**:
A persistent record of generation attempts, their outcomes, retained responses,
and resource accounting. [Project usage][token-record-contract]

**Prompt family**:
Related prompts derived from the same underlying question or conversation.
[Project usage][pilot-plan]

**Training exposure**:
The supervised prediction occurrences presented to the drafter across training,
including repeated visits to the same corpus positions. [Project usage][pilot-plan]

**Generation pilot**:
A bounded collection of target responses used to measure data behavior and cost.
[Project usage][pilot-plan]

**Training pilot**:
A bounded drafter training run used to compare learning under a candidate configuration.
[Project usage][pilot-plan]

**Runtime pilot**:
An evaluation of a trained checkpoint under a specified serving configuration.
[Project usage][pilot-plan]

**Reasoning effort**:
The requested degree of deliberation for a target-model response.
[Source][glm-template]

**Reasoning history**:
Reasoning from earlier assistant messages retained in a later model input.
[Source][glm-template]

**Temperature**:
A positive divisor of logits before softmax that changes probability concentration.
Generation APIs can use zero to request greedy decoding instead. [Source][sampling]

**Top-p sampling**:
Selecting a next token from a high-probability candidate set whose cumulative
model probability reaches a chosen threshold. [Source][top-p]

**Predictive entropy**:
A measure of uncertainty in a position's next-token probability distribution.
[Source][elsi-selection]

**Target replay**:
Processing a supplied token sequence through the target to compute states and
any requested predictions, without generating a new continuation. [Source][cache-extraction]

**Teacher forcing**:
Supplying recorded previous tokens as model input rather than feeding back tokens
the model samples. This describes the input history, not whether weights are updated.
[Source][teacher-forcing]

**Hidden state**:
The internal representation of a token at a particular point in a model's computation.
With mHC, that representation can contain several residual-stream vectors.
[Source][glm-hc]

**Input hidden state**:
The hidden state supplied to a specified layer or sublayer update.
[Source][mhc-update]

**Output hidden state**:
The hidden state produced by a specified layer or sublayer update.
In an mHC attention update, it combines the residual contribution and attention
contribution. [Source][glm-attention]
_Avoid_: Attention output.

**Residual stream**:
A token representation carried between model layers and updated along the way.
[Source][glm-hc]

**Manifold-Constrained Hyper-Connections (mHC)**:
A residual-connection design that carries multiple streams and constrains how
their existing contents are mixed between layers.
[Source][mhc-constraints]

**Mixture of experts (MoE)**:
A network design that routes tokens to selected expert networks for processing.

**MLP**:
A feed-forward network that transforms a token's representation through learned
linear transformations and activation functions. [Source][transformer]

**Activation function**:
A function that adds nonlinear behavior between learned linear transformations.
[Source][glu]

**SiLU**:
The sigmoid linear unit activation function, `SiLU(x) = x * sigmoid(x)`.
[Source][silu]

**Gated SiLU MLP**:
An MLP that multiplies a linear branch by a SiLU-transformed branch before its
final projection. The source paper calls this SwiGLU. [Source][glu]

### Attention and mHC mappings

**Query vector**:
A position's vector used with key vectors to compute attention scores.
[Source][attention]

**Key vector**:
A position's vector used with query vectors to compute attention scores.
[Source][attention]

**Value vector**:
The vector of information from an attended position that attention weights
combine. [Source][attention]

**Query head**:
One group of query vectors that computes attention weights over the available
key vectors. [Source][gqa]

**KV head**:
One group of key and value vectors used by one or more query heads.
[Source][gqa]

**Multi-head attention**:
An attention arrangement with a separate KV head for each query head.
[Source][gqa]

**Grouped-query attention**:
An attention arrangement in which groups of query heads share KV heads.
[Source][gqa]

**Multi-query attention**:
An attention arrangement in which every query head shares one KV head.
[Source][gqa]

**RoPE**:
Rotary position embedding, which rotates query and key element pairs according
to token position. [Source][rope]

**RoPE theta**:
The frequency-base parameter that controls the rotation rates of RoPE element
pairs. [Source][rope]

**Query projection**:
The linear transformation that produces query vectors from input
representations. [Source][attention]

**Key projection**:
The linear transformation that produces key vectors from input
representations. [Source][attention]

**Value projection**:
The linear transformation that produces value vectors from input
representations. [Source][attention]

**Key matrix**:
For one attention head, the key vectors arranged as rows in sequence order.
[Source][attention]

**Value matrix**:
For one attention head, the value vectors arranged as rows in sequence order.
[Source][attention]

**Attention scores**:
In scaled dot-product attention, the query-key dot products after scaling and
before softmax. Scaling divides by the square root of the query vector's element
count. [Source][attention]
_Avoid_: Attention weights.

**Attention weights**:
The softmax-normalized attention scores used to combine value vectors in scaled
dot-product attention. [Source][attention]
_Avoid_: Attention scores, next-token probabilities.

**Weighted-value result**:
A query head's weighted sum of value vectors, before the attention output
projection. [Source][attention]

**Attention output projection**:
The linear transformation applied to attention's weighted-value results,
combining heads when attention has multiple heads. [Source][attention]
_Avoid_: Output mapping.

**Attention output**:
The attention sublayer's result after the attention output projection.
[Source][attention]
_Avoid_: Output hidden state, attention contribution.

**Attention sublayer**:
The attention computation within a Transformer layer, distinct from its
surrounding residual update. [Source][transformer]

**Input mapping**:
The mHC mapping that combines residual streams into the input vector for a
sublayer. [Source][mhc-update]

**Residual mapping**:
The mHC mapping that mixes input residual streams along the residual path.
Its matrix targets the doubly stochastic constraint. [Source][mhc-constraints]

**Output mapping**:
The mHC mapping that distributes a sublayer's output across residual streams,
with a separate scale for each stream. [Source][mhc-update]
_Avoid_: Attention output projection.

**Doubly stochastic matrix**:
A square matrix of nonnegative elements whose rows and columns each sum to one.
[Source][mhc-constraints]

**Attention path**:
In an mHC attention update, the path through the input mapping, normalization,
attention sublayer, and output mapping. [Source][glm-attention]

**Residual path**:
In an mHC update, the path from the input hidden state through the residual
mapping to the residual contribution. [Source][glm-attention]

**Residual contribution**:
The contribution from the input hidden state after mHC's residual mapping mixes
its residual streams. [Source][mhc-update]

**Attention contribution**:
The contribution to the output hidden state from mHC's output mapping applied to
the attention output. [Source][glm-attention]
_Avoid_: Attention output.

### Drafter features and evaluation

**Context feature**:
A target-model representation supplied as an input to the drafter.

**Capture pool**:
The collection of target representations recorded as candidates for feature selection.

**Feature set**:
The ordered selection of context features supplied to a drafter.

**Context projection**:
A learned transformation from concatenated context features to the drafter's
hidden width. [Source][draft-backbone]

**Teacher state**:
The normalized target representation immediately before its output head, used to
compute teacher probabilities for training. [Source][glm-final]

**Raw teacher state**:
The target representation before its final normalization, used to reconstruct the
teacher state. [Source][glm-final]

**Teacher probabilities**:
The next-token probability distribution computed from the teacher state's logits
under the declared training temperature. [Source][losses]

**ELSI**:
Entropy-based Layer Set Iteration, a method for selecting a fixed number of
context features using representation statistics. [Source][elsi]

**ELSI-C**:
An ELSI variant that uses conditional centered kernel alignment to restrict
candidate feature sets. [Source][elsi]

**Feature cache**:
Stored training examples with tokens, supervision masks, and target representations.
_Avoid_: Unqualified cache when inference state is also discussed.

**Capture configuration**:
The target-model execution and feature-extraction settings used to produce stored
target representations. [Project usage][token-record-contract]

**Training view**:
The selected saved records, positions, supervision masks, feature ordering, and
weights supplied to a training run. [Project usage][token-record-contract]

**Inference state**:
The accumulated model state for an already-processed token prefix.
_Avoid_: Feature cache.

**Prompt caching**:
Reuse of a previously processed input prefix across requests with matching
initial tokens. [Source][prompt-caching]

**Verification**:
The target-model step that determines which proposed tokens can be accepted.

**Verification round**:
A check of a submitted candidate sequence and commitment of the permitted continuation.
[Source][speculative-decoding]

**Verification length**:
The number of submitted draft tokens in one verification round.
[Source][speculative-decoding]

**Submitted draft token**:
A drafter-generated candidate token passed to the target for checking.
[Source][speculative-decoding]

**Accepted draft token**:
A proposed token that passes the target's verification rule.
Output stopping rules can limit how many accepted tokens are retained.
[Source][speculative-decoding]

**Draft-token acceptance fraction**:
The accepted draft-token count divided by the submitted draft-token count.
[Project counting rule][pilot-plan]

**Target correction token**:
A replacement token selected by the verifier's sampling rule after a draft rejection.
[Source][speculative-decoding]

**Target bonus token**:
An additional target token emitted after a submitted draft sequence is fully accepted,
when stopping limits allow it. [Source][speculative-decoding]

**Verification progress**:
The number of output tokens added by a verification step, including any
target-generated token as well as accepted draft tokens. [Project counting rule][pilot-plan]

**Training checkpoint**:
Saved drafter parameters and configuration from a training run.
An exact-resume checkpoint also includes the state needed to continue that run.

### Training controls and losses

**Distillation**:
Training one model to imitate another model's outputs or representations.
[Source][elsi-training]

**Epoch**:
One pass through the declared training dataset. [Source][optimization]

**Training batch**:
A group of training examples processed together. [Source][optimization]

**Effective batch size**:
The number of examples combined for one optimizer update, including accumulated
batches and participating data-parallel workers. [Source][training-arguments]

**Gradient accumulation**:
Combining loss gradients from multiple training batches before one optimizer
update. [Source][gradient-accumulation]

**Data-parallel worker**:
A training participant that processes a different batch and combines its loss
gradients with other participants for a shared update. [Source][gradient-accumulation]

**Optimizer**:
The rule that updates trainable parameters using loss gradients and, when needed,
stored update history. [Source][optimization]

**Loss gradient**:
The derivatives that describe how the loss changes with each trainable parameter.
[Source][optimization]

**Backpropagation**:
Computing loss gradients by applying the chain rule backward through model
operations. [Source][autograd]

**Momentum**:
Accumulated gradient information carried between optimizer updates.
[Source][sgd]

**Stochastic gradient descent (SGD)**:
An optimizer that moves parameters against loss gradients estimated from training
examples or batches. [Source][sgd]

**Weight decay**:
A parameter-update term that shrinks weights toward zero. [Source][adamw]

**AdamW**:
An optimizer that rescales updates using running gradient statistics and applies
weight decay separately. [Source][adamw]

**Muon**:
An optimizer that forms matrix updates by approximately orthogonalizing
accumulated gradient information. [Source][muon]

**Learning rate**:
A scale that controls the size of optimizer updates. [Source][optimization]

**Warmup**:
An initial training interval during which the learning rate increases toward its
scheduled value. [Source][warmup]

**Loss**:
A numerical objective that training seeks to reduce. [Source][optimization]

**Teacher-argmax cross-entropy**:
The negative logarithm of the draft probability assigned to the teacher's most
likely next token. [Source][losses]

**Total variation (TV)**:
Half the sum of absolute differences between two probability distributions.
[Source][losses]

**Distribution overlap**:
The sum of the smaller probability at each matching token in two distributions,
equal to one minus their total variation. [Source][losses]

**Binary cross-entropy (BCE)**:
The loss `-y * log(c) - (1 - y) * log(1 - c)` for predicted probability `c` and
target `y`. [Source][bce]

**Confidence loss**:
Binary cross-entropy between predicted confidence and distribution overlap.
The overlap target stays fixed when computing loss gradients. [Source][confidence]

**Loss weight**:
A coefficient that scales a loss term in the combined training objective.
[Project usage][approved-loss]

**Position weighting**:
Multipliers that scale prediction losses by offset within a proposed block.
[Source][position-weighting]

### Serving measurements

**Stop ID**:
A token identifier configured to end the current response generation.
[Source][sampling]

**Serving concurrency**:
The number of requests being served at the same time. [Source][timing]

**End-to-end latency**:
Elapsed time from request submission to its declared completion event.
[Source][timing]

**Time to first token**:
Elapsed time from request submission to the first streamed output event.
An event can contain several tokens. [Source][timing]

**Decode tokens per second**:
Output tokens produced per second after output begins, using declared token counts
and timing boundaries. [Source][timing]

**Aggregate throughput**:
Total output tokens across requests divided by the measurement interval's elapsed
time. [Source][timing]

**Steady-rate planning floor**:
The largest of request, input-token, and output-token totals divided by their
respective sustained rates, under stated collection assumptions. [Rate definitions][munito-rates]

[linear-algebra]: https://dlmf.nist.gov/1.2#v
[identity-matrix]: https://docs.pytorch.org/docs/2.14/generated/torch.eye.html
[mean]: https://numpy.org/doc/stable/reference/generated/numpy.mean.html
[rmsnorm]: https://docs.pytorch.org/docs/2.14/generated/torch.nn.RMSNorm.html
[softmax]: https://docs.pytorch.org/docs/2.14/generated/torch.nn.Softmax.html
[tokens]: https://huggingface.co/docs/transformers/tokenizer_summary
[transformer]: https://arxiv.org/html/1706.03762v7#S3
[embedding]: https://docs.pytorch.org/docs/2.14/generated/torch.nn.Embedding.html
[attention]: https://arxiv.org/html/1706.03762v7#S3.SS2
[mhc-update]: https://arxiv.org/html/2512.24880v2#S1.E3
[mhc-constraints]: https://arxiv.org/html/2512.24880v2#S4.SS1
[glm-hc]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L218-L329
[glm-attention]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L1313-L1338
[glm-final]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L1494-L1511
[glm-output-head]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L2254-L2258
[glm-causality]: https://github.com/huggingface/transformers/blob/50e35cc0ca18ec19b80653690de553e6decf74f5/src/transformers/models/glm5_next/modeling_glm5_next.py#L923-L934
[glm-template]: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja
[cache-extraction]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py#L83-L134
[draft-backbone]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/models/dflash/core.py#L336-L445
[sampling]: https://docs.vllm.ai/en/latest/api/vllm/sampling_params/
[top-p]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/vllm/v1/sample/ops/topk_topp_sampler.py#L545-L565
[teacher-forcing]: https://arxiv.org/abs/1506.03099v3
[glu]: https://arxiv.org/html/2002.05202v1#S2
[silu]: https://docs.pytorch.org/docs/2.14/generated/torch.nn.SiLU.html
[sigmoid]: https://docs.pytorch.org/docs/2.14/generated/torch.nn.Sigmoid.html
[gqa]: https://arxiv.org/html/2305.13245v3#S2.SS2
[rope]: https://arxiv.org/html/2104.09864v5#S3.SS2.SSS2
[elsi]: https://arxiv.org/abs/2610.12939v1
[speculative-decoding]: https://arxiv.org/abs/2211.17192v2
[optimization]: https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
[training-arguments]: https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments
[warmup]: https://huggingface.co/docs/transformers/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup
[losses]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/losses/eager.py#L92-L142
[bce]: https://docs.pytorch.org/docs/2.14/generated/torch.nn.BCELoss.html
[confidence]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/models/dspark/metrics.py#L85-L105
[loss-mask]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/models/dspark/metrics.py#L32-L46
[position-weighting]: https://github.com/vllm-project/speculators/blob/b9c51bcfc134923eae2b6a6f8246ae3500d5c42f/src/speculators/losses/utils.py#L17-L48
[timing]: https://github.com/vllm-project/vllm/blob/4e591657157a021cab997f911d67f50c0d18a71e/docs/benchmarking/cli.md#understanding-the-latency-metrics
[pilot-plan]: docs/research/configuration-pilot-plan.md
[approved-loss]: docs/research/first-drafter-recommendation.md#approved-loss-contract
[elsi-selection]: https://arxiv.org/pdf/2610.12939v1#page=4
[elsi-training]: https://arxiv.org/pdf/2610.12939v1#page=6
[prompt-caching]: https://docs.munito.ai/prompt-caching
[gradient-accumulation]: https://docs.pytorch.org/docs/2.14/notes/amp_examples.html#gradient-accumulation
[autograd]: https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html
[sgd]: https://docs.pytorch.org/docs/2.14/generated/torch.optim.SGD.html
[adamw]: https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html
[muon]: https://docs.pytorch.org/docs/2.14/generated/torch.optim.Muon.html
[munito-rates]: https://docs.munito.ai/rate-limits
[dspark-markov]: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py#L55-L90
[dataset-policy]: docs/research/openperfectblend-conversation-policy.md
[response-count]: https://huggingface.co/docs/transformers/main/en/main_classes/text_generation
[token-record-contract]: docs/research/token-record-and-recovery-contract.md
