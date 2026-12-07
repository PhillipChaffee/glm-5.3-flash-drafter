# How GLM-5.3-Flash uses its four residual streams, and what that means for a DSpark drafter

23 November 2026

## Summary

GLM-5.3-Flash replaces the single residual stream of a standard transformer with four parallel streams per token, using Manifold-Constrained Hyper-Connections (mHC). I ran the real model on two short prompts and recorded all four streams at each of its 90 update points.

- **The streams are not copies.** They start identical, diverge at the first update, and end up holding different running totals of the layers' outputs.
- **Stream 0 acts as an early snapshot.** It is filled by the early layers, left almost untouched from layer 13 to layer 30, and then read heavily by attention in layers 30–39.
- **Sublayers in the same layer read different histories.** At layer 36, attention draws 55–69% of its input from material produced by layers 0–12, against 6–7% for the FFN.
- **About half the capacity is used at any one point.** A sublayer effectively reads about 2.1 of the 4 streams and writes to about 2.1. Stream-to-stream mixing happens mostly in layers 0–21.
- **The roles are learned, not enforced.** The initialisation still shows in the first half of the network; the second half follows roles that training produced.
- **For a DSpark drafter, the layer choice should be settled by experiment.** Two measurements already matter: averaging the four streams at late layers nearly erases stream 0, and layers 42 and 43 are near-duplicates.

The evidence is 11 word tokens from two prompts, so the findings describe this model on these inputs and need wider confirmation. Layers are numbered from 0 to 44 throughout.

## 1. Background

### 1.1 From one residual stream to several

A standard transformer block adds each sublayer's output to a single running vector:

$$x_{l+1} = x_l + F(x_l)$$

Every later sublayer reads the same sum of everything before it.

Hyper-Connections (Zhu et al., 2024) keep $n$ streams per token instead of one. Each sublayer uses three small sets of learned weights:

| Weights | Size | Job |
| --- | --- | --- |
| Read | $n$ | Blend the streams into the one vector the sublayer runs on |
| Write | $n$ | Add the sublayer's output to each stream with a different strength |
| Mix | $n \times n$ | Move content between streams |

$$x_{l+1} = H^{res}_l\, x_l + (H^{post}_l)^\top F(H^{pre}_l\, x_l)$$

Attention and the FFN still run at the normal width, so their cost barely changes. The model gains $n$ times more room in the residual state and can learn its own wiring between layers.

### 1.2 What mHC adds

With unconstrained mixing matrices, the product of those matrices across many layers can blow up. The mHC paper (Xie et al., 2025) measured gains of about 3000 through a 27B model, with a loss spike during training.

mHC forces each mixing matrix to be doubly stochastic: non-negative entries, with every row and column summing to 1. Each new stream is then a weighted average of the old ones, and the product of such matrices keeps that property at any depth. The constraint is applied with 20 iterations of the Sinkhorn-Knopp algorithm.

On DeepSeek's 27B model, mHC beat the plain baseline on all 8 benchmarks and unconstrained Hyper-Connections on 7 of 8. The worst-case gain fell to about 1.6, and training took 6.7% longer with four streams.

### 1.3 How GLM-5.3-Flash implements it

This comes from the Hugging Face Transformers implementation.

- **Four streams, 90 update points.** Each of the 45 layers has one update point around attention and one around the FFN.
- **Weights are computed per token.** A linear projection of the four streams (flattened and normalised) is scaled and added to a learned bias.
- **Ranges.** Read weights pass through a sigmoid (0 to 1), write weights through twice a sigmoid (0 to 2), and the mix matrix through a softmax and 20 Sinkhorn iterations.
- **Start and end.** The token embedding is copied into four identical streams. After layer 44 the four are averaged with equal weights.

## 2. Method

I ran a full forward pass of the released checkpoint on CPU and recorded every update point.

- **Model.** `zai-org/GLM-5.3-Flash`, revision `46a050b`, using the Transformers 5.24.0.dev0 code for all layer maths.
- **Precision.** Float32, with FP8 weights dequantised using their per-block scales.
- **Layer streaming.** Layers were loaded one at a time. For the mixture-of-experts layers, only the experts the tokens routed to were fetched (30–55 of 288 per layer). About 73 GB of the roughly 330 GB checkpoint was downloaded.
- **Prompts.** "The capital of France is" and "Water is made of hydrogen and", each after the `[gMASK]<sop>` prefix.
- **Validation.** The model predicted " Paris" at 78% and " oxygen" at 99%, and gave sensible predictions at the other positions.

Definitions used below:

- **Stream size** is the length (norm) of the stream's vector.
- **Share of input from a stream** is the fraction of a sublayer's input vector contributed by that stream. Shares sum to 1.
- **Share of input by producing layer** uses the fact that every stream is a weighted sum of the embedding and the sublayer outputs so far. I verified this reconstruction to a relative error of 1.5e-7.
- **Effective streams** is the inverse participation ratio of the normalised read or write weights, as in the DeepSeek-V4-Flash analysis (Zhao et al., 2026).
- **Word tokens** excludes the two prefix tokens, leaving 5 and 6 tokens in the two prompts.

## 3. Findings

### 3.1 The streams diverge immediately

Stream sizes for the token " is" in the first prompt:

| Entering layer | Stream 0 | Stream 1 | Stream 2 | Stream 3 |
| --- | --- | --- | --- | --- |
| 0 | 0.3 | 0.3 | 0.3 | 0.3 |
| 4 | 7.2 | 0.1 | 0.1 | 0.2 |
| 13 | 5.3 | 0.7 | 1.5 | 0.1 |
| 30 | 5.7 | 18.7 | 14.6 | 13.9 |
| 40 | 12.0 | 54.3 | 25.6 | 73.6 |
| End | 61.9 | 62.1 | 37.8 | 137.4 |

### 3.2 One token's path

For the same token:

1. **Start.** Four identical copies of the embedding.
2. **Layer 0 attention.** Its output is written with weights 1.84 / 0.61 / 0.22 / 0.22. The streams differ from here on.
3. **Layers 1–3.** Nearly everything goes into stream 0. The layer 2 FFN writes with weights 1.78 / 0 / 0 / 0.
4. **Layers 13–29.** Stream 0 is left almost untouched, while streams 1–3 grow 10 to 100 times. Layer 21's attention takes 96% of its input from stream 2 and writes only to stream 3 (weight 1.96).
5. **Layers 30–39.** Stream 0 is read again. Layer 36's attention takes 99% of its input from stream 0, while its FFN takes 95% from stream 2.
6. **Last layers.** Outputs go into all four streams at once (layer 42 attention: 1.60 / 1.52 / 1.71 / 2.00). The four are averaged to give " Paris".

### 3.3 Stream 0 holds an early snapshot that late attention re-reads

Across all 11 word tokens in both prompts:

- **Stream 0 barely changes in the middle of the network.** The cosine between its state entering layer 13 and entering layer 30 is 0.89–1.00. For streams 1–3 it is 0.15–0.45.
- **Its content is early.** Entering layer 30, 68–98% of it is FFN output from layers 2–11.
- **Middle layers mostly ignore it.** In layers 14–29, attention takes 9% of its input from stream 0.
- **Late attention returns to it.** In layers 30–39 that share rises to 47–48%, and at layer 36 it is about 100% for every token.
- **Late FFNs use a different stream.** In layers 30–39, FFNs take 83–88% of their input from stream 2.

Stream 0 does not stay frozen after layer 30. Late layers write to it, and its cosine with the layer-13 state falls to 0.63–0.67 by layer 40.

### 3.4 Two sublayers in the same layer read different histories

Share of each sublayer's input at layer 36, by which layers produced it (averaged over word tokens):

| Sublayer | Prompt | Layers 0–12 | Layers 13–29 | Layers 30–35 |
| --- | --- | --- | --- | --- |
| Attention | France | 55% | 13% | 32% |
| FFN | France | 7% | 49% | 44% |
| Attention | Water | 69% | 6% | 24% |
| FFN | Water | 6% | 42% | 52% |

In a single-stream transformer, the FFN reads exactly what attention read plus attention's output. Here the attention looks mostly at the token as the early layers left it, while the FFN looks at recent work.

### 3.5 Aggregate usage

| Measure | GLM-5.3-Flash (this work) | DeepSeek-V4-Flash (published) |
| --- | --- | --- |
| Effective streams read per sublayer | 2.1 | 2.0 |
| Effective streams written per sublayer | 2.1 | 1.8 |
| Mixing in layers 0–21 (mean deviation from identity) | 0.13 | 0.046 |
| Mixing in later layers (mean deviation from identity) | 0.02 | 0.009 |

In GLM, about 26% of each stream's content moves to other streams per update in layers 0–21, against 4% in layers 22–44. The two prompts agreed closely: 2.10 and 2.09 effective streams read, for example.

The two models agree on the shape: about two streams in use at a time, and mixing concentrated in the first half.

### 3.6 The stored biases alone are misleading

The learned bias terms suggest a much simpler picture than the model actually runs:

- **Read bias.** Each layer favours one stream, rotating 1, 2, 3, 0 through all 45 layers. The favoured stream's logit averages −0.4 and the others −7.7, which would mean a read weight near 0.4 for one stream and 0.0005 for the rest.
- **Mix bias.** Close to "no mixing" everywhere.

The token-dependent part overrides this. It shifts the logits by about 4 on average and by more than 10 at many update points, against a gap of about 7 between the favoured stream and the rest. In layers 22–44, only 41% of update points read mainly from the stream their bias favours.

Anyone analysing this checkpoint should record activations from a real forward pass. Reading the stored weights alone would suggest each layer reads one stream and nothing mixes.

## 4. Are the roles enforced or learned?

Learned. No rule or loss assigns a job to any stream.

- **Fixed by design.** The weight ranges, the doubly stochastic mix, the identical starting copies and the final average.
- **Starting point.** The original Hyper-Connections paper initialises each layer to read one stream in rotation, write equally to all, and do no mixing. All streams then stay identical, so the model starts out as an ordinary transformer. GLM's biases still follow this pattern; I am inferring its initialisation from that, since I have not seen it documented.
- **First half keeps the fingerprint.** In layers 1–21, where the bias points at streams 1–3, the layer still reads mainly from that stream at 78–84% of update points. Where it points at stream 0, the layer never does.
- **Second half follows learned roles.** FFNs read mainly from stream 2 in 17 consecutive layers (25–41), regardless of the rotation.
- **Other models differ.** DeepSeek-V4-Flash uses the same mechanism but has streams 0–1 dominating reads in its first half and 2–3 in its second. Work cited in that analysis found small models (120M–360M parameters) collapsing onto one stream, which a different initialisation reduces.

## 5. How many streams?

There is no hard limit, and one stream is the ordinary residual. Cost and diminishing returns set the practical ceiling.

- **Memory traffic grows in proportion** to the stream count, because every update point reads and writes all streams.
- **The weight predictor grows with the cube.** It maps $n \times C$ inputs to $n^2 + 2n$ outputs at each update point. For GLM's design ($C = 4096$, 90 update points):

| Streams | Predictor weights per update point | Total across the model |
| --- | --- | --- |
| 4 | 0.39M | 35M |
| 8 | 2.6M | 236M |
| 16 | 18.9M | 1.7B |
| 32 | 143M | 12.8B |

GLM-5.3-Flash uses about 18B weights per token, so at 32 streams the routing would cost nearly as much as the model.

- **Gains flatten at four.** The Hyper-Connections paper found one stream worse than the baseline, two and four clearly better, and eight giving "minimal additional benefits".
- **Four are not fully used.** See section 3.5. In DeepSeek-V4-Flash, dropping each token's weakest stream cost 2.4–2.7% perplexity.

## 6. Choosing feature layers for a DSpark drafter

### 6.1 What the choice is

DSpark is a speculative-decoding drafter. A small draft model proposes a block of 5–7 tokens, and the target model verifies them. The drafter is conditioned on the target's hidden states from a few chosen layers (`target_layer_ids`), which are concatenated, projected and injected into every draft layer.

The drafter's own 3–5 layers are trained from scratch, so "which layers" means which target layers to tap. For GLM there is a second choice: each layer's state is four streams, so you also pick how to combine them.

### 6.2 What others have shipped

| Target | Layers tapped | Pattern |
| --- | --- | --- |
| Qwen3-4B | 1, 9, 17, 25, 33 | Even spread |
| MiniMax M3.1 Flash | 3, 17, 31, 45, 59 | Even spread |
| DeepSeek-V4-Flash (mHC, 43 layers) | 40, 41, 42 | Last three |
| DeepSeek-V4.1-Flash (mHC) | 37, 38, 39 | Three consecutive late layers |

DeepSeek's released V4-Flash drafter takes a plain average of the four streams at each tapped layer, concatenates the three results and projects them from 12288 to 4096 dimensions.

### 6.3 Measurements that bear on the choice

For the averaged state after each layer, over the 11 word tokens:

| After layer | Stream 0's share of the average | Top token matches the final prediction |
| --- | --- | --- |
| 4 | 95% | 0 of 11 |
| 13 | 69–74% | 0 of 11 |
| 22 | 23–25% | 0 of 11 |
| 30 | 10–12% | 1 of 11 |
| 34 | 4% | 2 of 11 |
| 38 | 4–5% | 3 of 11 |
| 40 | 7–9% | 5 of 11 |
| 42 | 19–20% | 8 of 11 |
| 43 | 25–26% | 9 of 11 |

The match column applies GLM's own final normalisation and output head to the averaged state.

- **Averaging hides streams.** An averaged tap in layers 30–40 carries almost none of the early snapshot. An averaged tap in the first third of the network is mostly stream 0.
- **Layers 42 and 43 are near-duplicates.** Their averaged states have cosine 0.93. The last layer changes a lot (43 vs 44: 0.65).
- **An even spread is far less redundant.** Layers 8, 17, 26, 35 and 44 have an average pairwise cosine of 0.38.
- **The next-token prediction forms late.** It becomes readable only in the last five or so layers.

### 6.4 Proposed procedure

1. **Cache features.** Run GLM over the drafter's training data, with responses regenerated by GLM as the DSpark paper does. Store all four streams at 10–12 depths. The verification pass computes these anyway, so the choice is about information, not compute.
2. **Screen with probes.** For each candidate (a layer, with streams averaged, separate or concatenated), train a small probe into the frozen output head to predict GLM's distribution for each of the next 7 tokens. Score it with total-variation distance, which DSpark uses as its acceptance proxy. Then pick 3–5 features greedily so each adds information.
3. **Train small drafters** on a reduced budget for the candidates below. Compare accepted tokens per verification cycle, broken down by position in the block.
4. **Confirm the top two** on end-to-end speedup across code, chat and long-context prompts.

### 6.5 Candidates and expectations

| Candidate | Features |
| --- | --- |
| A | Layers 42, 43, 44, streams averaged (DeepSeek's pattern) |
| B | Layers 8, 17, 26, 35, 44, streams averaged (even spread) |
| C | The set chosen by the probes |
| D | Layer 44 with streams kept separate, plus stream 0 from around layer 30 |

Keeping streams separate multiplies the projection's input width by four per tapped layer.

My expectations are untested guesses: include the final layer, don't spend taps on both 42 and 43, and check whether separate streams beat the average. DeepSeek ships candidate A's pattern for its own mHC models, so that is the baseline to beat.

## 7. Limitations

- **Small sample.** Two short factual English prompts, 11 word tokens. No long contexts, code, reasoning mode or images.
- **Short sequences.** At 7–8 tokens the sparse-attention layers have nothing to select between, so their behaviour at length is untested.
- **Precision.** Float32 on CPU differs from production FP8 and BF16 serving. I validated by the predictions being sensible, not by matching a reference implementation's logits.
- **Interpretation.** The numbers show where information flows. "Early snapshot" is my reading of stream 0, not a claim about what it encodes.
- **Intermediate readout.** Applying the final output head to intermediate layers is a rough diagnostic.
- **Drafter advice is untested.** Section 6 proposes experiments; none have been run.
- **Reproducibility.** The scripts and recorded traces are not included in this repository.

## Sources

- Xie et al., [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880), 2025.
- Zhu et al., [Hyper-Connections](https://arxiv.org/abs/2409.19606), 2024.
- Zhao et al., [How Does mHC Use Its Residual Streams? Selective Routing and Near-Identity Mixing](https://arxiv.org/abs/2609.05309), 2026.
- [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147), 2026.
- [GLM-5.3-Flash checkpoint](https://huggingface.co/zai-org/GLM-5.3-Flash) and its [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py).
- [DeepSeek-V4-Flash-DSpark checkpoint and inference code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark).
- [NVIDIA NeMo AutoModel DSpark recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding), for the Qwen3, MiniMax and DeepSeek-V4.1 layer settings.
