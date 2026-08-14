# GPT-2-small OV probe: causal-site-correct design

Status: design contract plus completed exact-site, raw-logit, averaged/local
Jacobian, source-conditioned lexical, trained-router, causal-vocabulary, and
position-resolved experiments, followed by a fresh-corpus layer-10 signed-edge
readout, causal sparse replacement, and one-time held-out context-program
calibration pass. The pretrained GPU runs used the pinned GPT-2-small
checkpoint on the Kubernetes H200 path. No paid API was used. The requested
raw/Jacobian/trained comparison and this bounded context-program branch are
complete; full QK+OV program synthesis remains unresolved.

The probe's primary unit is an attention edge `(layer l, head h,
destination/query q, source/key-value s)`. Keeping both `q` and `s` is
load-bearing: a cached head result is written at `q` but is a sum of values read
from one or more `s` positions.

## Evidence and fixed versions

- Gurnee et al., [arXiv:2607.15495](https://arxiv.org/abs/2607.15495), especially
  Sections 2.1-2.3, 4.3, and A.24.3. The web version gives the same
  [Jacobian-lens method](https://transformer-circuits.pub/2026/workspace/#the-jacobian-lens),
  [attention-head broadcast metrics](https://transformer-circuits.pub/2026/workspace/#broadcast-across-tokens),
  and [component-weight analysis](https://transformer-circuits.pub/2026/workspace/#applying-the-j-lens-to-mechanistic-interpretability).
- `external/jacobian-lens` at
  `581d398613e5602a5af361e1c34d3a92ea82ba8e`.
- `external/InversionView` at
  `14d3d374e0c2f5978f1ca9f83dec025c3627f3bf`.

The InversionView tree does not pin a compatible TransformerLens version.
Implementation must therefore pin one whose legacy hook names and shapes pass
the identities below before collecting data.

## Notation and exact GPT-2-small sites

Let `B` be batch size, `T` token count, `Q=S=T`, `D=768`, `H=12`,
`d_head=64`, and `V=50,257`. Layers and heads are zero-indexed in `[0, 11]`.
All stored positions are tokenizer positions, including any BOS token; word or
whitespace indices are never accepted as causal-site identifiers.

The pinned InversionView code assumes these TransformerLens sites:

| Site | Shape | Role |
| --- | --- | --- |
| `blocks.l.hook_resid_pre` | `[B,T,D]` | residual entering block `l` |
| `blocks.l.ln1.hook_normalized` | `[B,T,D]` | normalized residual actually read by Q/K/V |
| `blocks.l.attn.hook_v` | `[B,S,H,d_head]` | value at each source site |
| `blocks.l.attn.hook_pattern` | `[B,H,Q,S]` | attention from destination `q` to source `s` |
| `blocks.l.attn.hook_z` | `[B,Q,H,d_head]` | attention-weighted, source-summed values |
| `blocks.l.attn.hook_result` | `[B,Q,H,D]` | each head's post-`W_O` write at `q` |
| `blocks.l.hook_attn_out` | `[B,Q,D]` | sum of head writes plus the shared output bias |
| `blocks.l.hook_resid_mid` | `[B,Q,D]` | `resid_pre + attn_out`; the head's additive causal site |
| `blocks.l.hook_resid_post` | `[B,Q,D]` | block output after the same-block MLP |

In column-vector notation, for one layer/head and source site,

```text
x_s       = LN1(resid_pre_s)                    in R^D
v_s       = W_V x_s + b_V                       in R^d_head
o_s       = W_O v_s                             in R^D
e_{q<-s}  = A[q,s] o_s                          in R^D
r_q       = sum_s e_{q<-s} = hook_result[q,h]   in R^D
```

TransformerLens stores `W_V` as `[H,D,d_head]` and `W_O` as
`[H,d_head,D]`, so code uses row-vector multiplication. The shared `b_O` is
not assigned to an individual head. A required first-run assertion is
`sum_s e_{q<-s} == hook_result[q,h]`; a second is
`sum_h hook_result[q,h] + b_O == hook_attn_out[q]`, within dtype-appropriate
tolerance. These tests resolve any library-version bias convention rather than
assuming one.

## Three objects that must not be conflated

### A. Static OV-map analyses from the paper

These are prompt-free weight analyses. With `M_OV = W_O W_V` in column
notation and a population `P={v_i}` of unit directions, the paper defines:

- **Gain:** mean `||M_OV v_i||` over `P`, normalized by the corresponding
  statistic for isotropic random directions.
- **Label preservation:** for each `v_i`, rank
  `cos(M_OV v_i, v_i)` among `cos(M_OV v_i, v_j)` over `j`, aggregate by mean
  reciprocal rank, and contrast against the random-direction statistic.

The paper also characterizes Q/K/V/O component subspaces. Orient the
residual-stream side as columns:

```text
C_Q=W_Q^T, C_K=W_K^T, C_V=W_V^T, C_O=W_O   in R^(D x d_head)
S_X = U J_site C_X                          in R^(V x d_head)
rank token t by ||S_X[t,:]||_2
```

Here `U` is the unembedding and `J_site` is the Jacobian-lens map for the
residual site being described. These rankings, gain, and label preservation
screen for heads whose weights can carry J-aligned directions. They contain no
prompt, attention pattern, `q`, or `s`, so they are not observations of what a
head wrote on an input and are not program-synthesis targets by themselves.

### B. Context-conditioned per-head and per-source writes

InversionView's `decoder/utils.py::retrieve_act` selects
`hook_result[:,:,h]`, yielding `[B,T,D]`; its intervention code patches the
same site. This is the exact per-head post-`W_O` vector at destination `q`, but
it has already summed over `s`.

The source-site-correct object is therefore `e_{q<-s}` reconstructed from
`hook_pattern`, `hook_v`, and the selected head's `W_O`. Cache only one head at
a time. Retain the aggregate `r_q` and its edge decomposition, and reject a run
unless the reconstruction identities above pass. A whole-head intervention
replaces or subtracts `hook_result[q,h]`; a source-edge intervention subtracts
the reconstructed `e_{q<-s}` at that same post-`W_O`/`resid_mid` insertion
site. Hooking `v_s` instead is a different intervention because it changes
every destination that attends to `s`.

### C. Whole-block residual Jacobians

The pinned Jacobian-Lens `LensModel.layers` are residual blocks.
`ActivationRecorder` stores each selected block's output, and
`JacobianLens.apply` reads `[B,T,D]` block-output residuals. For GPT-2 the HF
adapter maps `layers` to `transformer.h`; its `J_l` is a corpus- and
position-averaged `[D,D]` map from block output (TransformerLens-equivalent
`hook_resid_post`) to final-block residual output:

```text
J_post_l = E_prompt,q,t>=q [ d h_final,t / d resid_post_l,q ]
```

It is neither per-input nor per-head. Applying `J_post_l` directly to
`hook_result_l` is a causal-site error: the head write enters at `resid_mid`,
before block `l`'s MLP, whereas `J_post_l` starts after that MLP.

The source-site-correct extension is an external adapter, not a modification
to the submodule, that fits the same estimator at `hook_resid_mid`:

```text
J_mid_l = E_prompt,q,t>=q [ d h_final,t / d resid_mid_l,q ]  in R^(D x D)
```

`J_post_l` remains a useful whole-block baseline. Agreement between a
`J_mid_l` prediction and a small actual intervention is a validation target,
not an assumption.

## Candidate discrete program target

For each fixed `(l,h,q)`, select a preregistered maximum `m` source sites by
`||e_{q<-s}||_2`. For each selected edge compute the linear lexical score

```text
c_{q<-s} = U J_mid_l e_{q<-s}  in R^V,
c_q      = sum_s c_{q<-s}.
```

Do not apply standalone final layer normalization here. Canonicalize a small,
fully unsupervised target using token IDs, with ties broken by token ID. The
following values illustrate the schema only; they are not measured results:

```json
{
  "layer": 7,
  "head": 9,
  "destination": 13,
  "edges": [
    {
      "source": 4,
      "source_token_id": 1234,
      "strength_bin": 3,
      "promote_token_ids": [111, 222, 333],
      "suppress_token_ids": [444, 555, 666]
    }
  ],
  "aggregate_promote_token_ids": [111, 777, 888],
  "aggregate_suppress_token_ids": [444, 999, 1000]
}
```

`strength_bin` is a fixed quantization of edge norm relative to the sum of
selected edge norms. `m`, vocabulary-list length `k`, and bin boundaries are
fixed before held-out evaluation. The program receives only input token IDs
and text. Aggregate lists use the sum over every source even when only the top
`m` edges are serialized. Score two regimes separately: oracle-QK supplies the
observed source indices and tests OV labels only; end-to-end requires the
program to emit both source sites and OV labels.

This top/bottom-`k` schema is a candidate lexical surrogate, **not** the
paper's sparse J-space representation. Section 2.3 defines that representation
by a sparse nonnegative gradient-pursuit decomposition, typically with at most
25 J-lens vectors. The pinned public `jlens` package exposes full-vocabulary
logits, ranks, and top-k visualization but contains no pursuit/decomposition
implementation. A capped logit list does not establish small J-space
occupancy. Any later sparse target needs a separately sourced or independently
validated pursuit implementation and must remain distinguishable in filenames
and metrics.

## Faithfulness and stability gates

No mean score is reportable until the algebraic checks pass.

1. **Tensor faithfulness:** relative L2 and maximum absolute errors for
   `sum_s e == hook_result` and `sum_h hook_result + b_O == hook_attn_out`.
2. **Causal faithfulness:** subtract `alpha * e_{q<-s}` at `hook_result[q,h]`
   for a small preregistered `alpha` sweep. Compare predicted and actual mean
   downstream logit deltas over `t>=q` using cosine similarity, Spearman rank
   correlation, relative L2 error, sign agreement, and top/bottom-k overlap.
   Report full ablation (`alpha=1`) separately because linearization error is
   expected to be larger.
3. **Discrete target faithfulness:** source-index precision/recall/F1;
   signed token-set precision/recall/F1 and Jaccard; nDCG or rank-biased overlap
   for ordering; strength-bin accuracy. Macro-average over `(l,h,q)` so long
   sequences do not dominate.
4. **Static-to-dynamic diagnostic:** correlate paper gain/label preservation
   and component token rankings with causal faithfulness, but never use the
   static score as ground truth.
5. **Stability:** repeat J fits on disjoint corpus halves and bootstrap seeds;
   report `J_mid` matrix similarity plus signed top-k Jaccard/rank overlap.
   Repeat on aligned paraphrases and across numeric dtypes. Report deterministic
   rerun failures separately from semantic instability.
6. **Controls:** isotropic and fixed-rotation direction populations from the
   paper, `J=I` logit-lens readout, random heads in the same layer, and the
   deliberately site-mismatched `J_post_l hook_result` baseline.

## Completed source-site and raw-logit-lens experiments

The live Hugging Face GPT-2 implementation computes `resid_mid` inline rather
than exposing it as a module output. The exact hook is therefore the input to
`transformer.h[l].ln_2`. In evaluation mode with residual dropout disabled,
the output of `transformer.h[l].attn.c_proj` is the same additive attention
write and produced an identical fitted Jacobian in the tiny-model experiment.
The post-block output is not equivalent: its fitted Jacobian differed from the
`resid_mid` Jacobian by relative L2 `0.19566`, and its prediction of a
`1e-4` uniform valid-position intervention differed by relative L2 `0.19877`.
The exact-site prediction differed by only `1.28e-7`. Full measurements are in
`results/experiments/tiny_gpt2_ov_source_site.json`.

The first pretrained probe uses the deliberately linear `J=I` baseline:
centered `head_result @ W_U` scores for every one of GPT-2-small's 144 heads.
It sampled two interior next-token positions from each of 100 fixed generic
sentences, yielding 28,800 head observations. Symmetric sentence-half
cross-fitting built fixed promote/suppress dictionaries, evaluated signed
consistent-minus-flipped coverage, subtracted the mean score of the other 11
heads' dictionaries in the same layer, and compared against random
coefficients passed through the same head's `W_O` subspace. At dictionary size
10 per sign, mean held-out specificity was `0.21988` to `0.52937` across
layers, while the subspace control was near zero. Sentence-cluster sign-flip
tests were positive in every layer after Holm correction (`p=0.005997`, the
2000-draw resolution). This means the probe did **not** localize an onset: the
fixed signature was already detectable in layer 0.

That result is a context-free head-identity baseline. It does not show that a
head's signed target varies appropriately with its attended source. It also
does not show a small J-space representation: the vocabulary-coordinate
participation ratio remained roughly 12,134--15,921 of 50,257, and the top 20
coordinates contained only `0.67%`--`1.11%` of centered score energy. The next
experiment conditions the same cross-fitted target on the observed attention
argmax source token and must beat the fixed dictionary on held-out sentences.
Artifacts are in
`results/experiments/gpt2_logit_lens_dictionary_sweep/`.

The first pretrained exact-site Jacobian pilot fit prompt-matched maps at
layers 0, 5, and 10 and validated them with the estimator's exact positional
reduction. At epsilon `0.01`, the `resid_mid` maps predicted uniform
valid-position interventions with mean cosine `0.999996` and relative L2
`0.002773`; the post-block maps achieved `0.61879` and `0.87057`. Exact-site
maps had lower error in all 12 cases. Matrix differences were not small:
relative Frobenius distance was `0.95832`, `0.46607`, and `0.39710` by layer.
This clears the plumbing gate but is not an out-of-prompt or literal
single-edge validation. Artifacts are in
`results/experiments/gpt2_jacobian_gpu_pilot/`.

The held-out H200 follow-up fit exact-site maps on two 64-token blocks and
evaluated two disjoint 64-token blocks at source positions 31 and 47. Its
uniform-position gate remained essentially exact (mean cosine `0.9999997`,
mean relative L2 `0.000473`), but particular-position central derivatives
were predicted only moderately by the fit-block map (mean cosine `0.46442`).
Prompt-matched position-averaged maps improved this to `0.58506`; the result
rose from `0.14252` at layer 2 to `0.80880` at layer 10 for fit-block maps.
This separates estimator correctness from reusability: the next Jacobian
experiment must condition on source position before increasing the number of
corpus prompts. Artifacts are in
`results/experiments/gpt2_jacobian_generalization_gpu/`.

The position-local follow-up retained q31/q47 maps for all three layers in two
joint H200 fits and reused the 61 causal central differences. Same-prompt,
same-position maps were essentially exact (median cosine `0.999996`, relative
L2 `0.002805`), while same-prompt wrong-position and other-prompt same-position
maps fell to median cosine `0.28812` and `0.24088`. A prompt-average map was
better than either mismatched local map in 60/61 error comparisons. Thus local
transport is jointly position- and context-dependent, and averaging is a
regularized coarse predictor rather than an exact reusable basis. A useful
next basis must compress and route among local maps using held-out,
unsupervised context features. Artifacts are in
`results/experiments/gpt2_local_jacobian_gpu/`.

The source-conditioned raw-logit follow-up used five sentence-held-out folds
and keyed a ten-token-per-sign dictionary by each head's observed
attention-argmax source token. It beat the position-slot baseline at all layer
means under a coherent 999-draw sentence-permutation null; layers 0, 1, 2, 3,
4, 6, 8, and 9 also cleared effect, coverage, query-token, wrong-head-source,
bootstrap, and layer-Holm gates. Qualifying effects were small (`0.01000` to
`0.03063`) and began at layer 0, so this is a refinement of the context-free
lexical signature rather than a later-layer onset. Twenty-two heads passed
the same substantive gates with within-layer Holm, but none can clear
model-wide Holm because 999 draws make `0.144` the smallest attainable
adjusted p-value across 144 heads. Artifacts are in
`results/experiments/gpt2_source_key_crossfit/`.

The bounded trained-readout experiment fit exact local `resid_mid` to summed
final-LayerNorm Jacobians on 12 training prompt blocks, selected an unsupervised
cosine-softmax router on four validation blocks, and evaluated it on eight
untouched test blocks. It retained 36 natural whole-head/source-edge components
at layers 2, 6, and 10 and q31/q47. The selected query-suffix router had nearly
maximum entropy (11.99 effective experts out of 12) and did not materially beat
the uniform train-query average under block-paired inference. The exact local
oracle remained essentially perfect, while the router's held-out residual
prediction rose strongly with depth. This is a no-go for the current router,
not for context-conditioned transport in general. Artifacts are in
`results/experiments/gpt2_trained_local_j_mixture/`.

Projecting those empirical and predicted central differences through the tied
unembedding preserved an exact residual reconstruction gate. The router's
mean centered-logit cosine was `0.40330`, versus `0.40100` for the uniform
average and `0.26414` for raw `J=I`; the local oracle was `0.99997`. Although
the router beat the uniform control in all eight prompt blocks on several
metrics, the effects were tiny and none of the 15 predeclared overall metrics
survived Holm correction across the three context controls. The empirical
target itself was dense: median participation ratio was about 15,978, and its
top 20 signed coordinates contained about `0.63%` of centered-logit energy.

The position-resolved follow-up then retained every final-LayerNorm derivative
at `t>=q` for all 1,728 held-out components. It showed that suffix summation is
not the main source of this density. Under the tied unembedding, the
equal-block median positionwise top-20 energy fraction was `0.646%` (95% CI
`0.640%`--`0.652%`) and the sign-insensitive suffix energy envelope placed
`0.517%` (`0.477%`--`0.560%`) in its top 20 coordinates. Every layer and query
stratum met the preregistered `DIFFUSE_PER_POSITION` criterion, as did the
row-normalized-unembedding control. Later layers were much more coherent
across positions—L1 cancellation fell from `0.482` at layer 2 to `0.139` at
layer 10—but even direct layer-10 effects remained diffuse. Rare specialized
rows exist and are not covered by this typical-case conclusion. Artifacts are
in `results/experiments/gpt2_position_resolved_causal_logits/`.

The probability-weighted follow-up first exposed numerical limitations in the
float32 finite-difference and stored reverse-J audit paths. Exact FP32/FP64 JVPs
agreed over all 43,200 position rows, and a separate c_proj-site Richardson and
JVP/VJP adjudication classified the remaining stored-reference mismatch as
numerical. The final readout therefore used exact FP64 JVPs with frozen
canonical FP32 baseline probabilities and an exactly promoted tied
unembedding. Its overall result was `ORDER_TENS_ADAPTIVE_ONLY`: adaptive top 20
captured `56.29%` of Fisher energy (95% CI `53.55%`--`58.95%`) and 13.5 tokens
were needed for 50%, but roughly 491 were needed for 90%. Baseline top 20
captured only `46.17%`; matched probability context was enriched by `0.02447`
against the exact 8! assignment null (`p=2/40320`). Layers 2 and 6 retained the
order-tens label, while layer 10 was mixed. This supports a compact adaptive
core plus a distributed residual as the next synthesis target, not a fixed
token list or a claim of globally sparse causal logits. Artifacts are in
`results/experiments/gpt2_exact_jvp_probability_weighted_causal_logits/`.

The subsequent executable-program experiment tested whether that adaptive
core could be predicted without inspecting its held-out exact JVP target. A
train/validation-only H200 job enumerated 35 short readout formulas combining
baseline probability, direct OV-logit magnitude, and token/context relations,
plus four strict static dictionary groupings. Validation selected
`beta=gamma=0`, so the frozen Tier-A support rule reduced to probability rank;
the direct OV projection supplied only the sign. On eight retrospective
held-out blocks, this program captured `45.92%` of top-20 Fisher energy, exactly
matching probability-only, and reached `81.19%` of adaptive-oracle capture.
Its sign correctness was `67.97%`. It failed every preregistered acceptance
gate. Ranking by direct OV magnitude lowered top-20 capture to `39.09%`, and
the strict layer/head/component-kind dictionary captured `5.46%`.

This closes the pooled layer-2/6/10, whole-head-plus-edge use of the simple
token-effect grammar as a no-go for the original broad endpoint. At that
stage, the compact adaptive core remained an oracle description rather than a
synthesized full-OV program. It did not rule out a narrower late-layer edge
readout, which the fresh follow-up below evaluates. Full OV replacement,
QK+OV composition, and cross-model characterization remain unclaimed.
Complete artifacts for the original negative endpoint are in
`results/experiments/gpt2_ov_symbolic_readout/`.

The post-hoc support/sign decomposition sharpens that next step. Tier A left
`10.73` percentage points of direct-position oracle support unexplained.
Direct-DLA ranking lost `6.83` support points overall, but the real OV sign
readout beat its same-support scrambled control by `18.95` points. At layer 10,
Tier-A and direct-DLA sign correctness rose to `82.56%` and `92.82%`, while
direct-DLA support was only `0.47` points below probability and the paired CI
crossed zero. A non-preregistered net-signed-capture diagnostic consequently
favored direct-DLA by `2.02` points overall and `4.30` points at layer 10. This
does not revise the failed primary outcome; it localizes a late-layer
support/sign trade-off.

The bounded protocol `gpt2-l10-edge-support-sign-pareto-v1` is now complete.
It froze validation-only coefficients `beta=0.5` for maximum-attention edges,
`beta=1.0` for maximum-edge-norm edges, and `beta=0` for whole heads, with
`gamma=0` and direct-DLA sign, then evaluated layer 10 at q31/q47 on 32
genuinely fresh WikiText blocks. It passed all four preregistered gates:
support improved over probability by `1.529` percentage points, sign
correctness reached `85.363%`, net signed capture improved by `4.560` points,
and correct-head signs beat a same-support wrong-head control by `40.393`
points. All one-sided lower-bound requirements passed.

This accepts the formula as a useful probability-conditioned signed OV-edge
readout for GPT-2 layer 10. It does not accept it as a full OV replacement or
complete attention-head program. The sign point estimate cleared its threshold
by only `0.363` points, and the two edge definitions coincided in `61.20%` of
cases. The scalar-DLA beta branch therefore ends without retuning on the fresh
blocks. Complete artifacts and mentor-facing figures are in
`results/experiments/gpt2_l10_edge_support_sign_pareto/`; the exploratory
lineage remains in
`results/experiments/gpt2_ov_symbolic_readout/exploratory_failure_analysis/`.

## Context-to-sparse-OV program and terminal calibration result

The subsequent GPT-2-only branch turned the activation-conditional basis into
an executable context program. For one QK-argmax source edge per layer-10 head
at q31/q47, the program reads token/position metadata, the QK source and
attention weight, and query/source pre-OV logit-lens probabilities. It emits
20 token IDs with signed amplitudes in raw tied-unembedding rows; an FP64
thin-QR decoder lifts those coordinates to a residual write. V, natural OV
coordinates, edge norm, and final output probabilities are forbidden inputs.

Ridge/tree and query/source/mixed-support choices were fit on 512 blocks and
selected on 64 separate blocks. Their residual-L2 objective generalized
internally but did not establish causal recovery on 64 development blocks:
direct Fisher recovery was `1.810%` with a 95% interval crossing zero. This
localized an amplitude/objective mismatch rather than ordinary coordinate
overfit. Twelve nonnegative per-head scales were therefore fit on the 512 fit
blocks with an exact FP64 categorical-Fisher JVP objective, without changing
the program's supports, model families, or features. Exact finite intervention
on the 64 development-selection blocks confirmed all three calibration gates.

The frozen method was then evaluated once on all 64 untouched-final blocks,
after globally materializing and hashing calibrated and unscaled predictions
before any target capture. Calibrated direct Fisher, direct KL, and suffix
Fisher recovery were `3.581%`, `3.418%`, and `3.539%`. Their one-sided 95%
lower bounds were `1.580%`, `1.445%`, and `1.562%`. Relative to the same base
program with scalar one, paired gains were `+2.986`, `+2.902`, and `+3.361`
percentage points, with lower bounds `+1.618`, `+1.452`, and `+1.985` points.
All six predeclared terminal gates passed. Exact replay of every block,
per-head, aggregate, paired, and bootstrap result also passed, as did the exact
343-file inventory and every declared artifact hash.

This establishes that Fisher-aligned head-specific amplitude calibration is a
real, held-out improvement for this sparse edge program. It does not establish
high faithfulness: approximately `96.4%` of downstream Fisher/KL effect remains
unrecovered. Residual-L2 recovery was actually lower after calibration
(`1.795%` versus `2.155%`), reinforcing that the useful scale is metric
specific. The result covers one model, one layer, two positions, and one edge
per head—not a whole head, full OV grounding, QK+OV composition, generation,
or another model. Because the one-time final partition is now exposed, this
scalar-calibration branch is closed without retuning or rerunning it. Full
compact outputs and plots are in
`results/experiments/gpt2_l10_context_fisher_untouched_final/confirmatory_v1/`.

## Final LayerNorm is not additive attribution

The pinned Jacobian-Lens `HFLensModel.unembed` applies the model's final norm
before the LM head. That is appropriate for its semantic readout of a residual
activation. It does not make `unembed(isolated_head_vector)` an additive logit
contribution. For the full final residual `y` and a component `delta`,

```text
LN_f(y + delta) - LN_f(y) != LN_f(delta),
LN_f(sum_i delta_i) != sum_i LN_f(delta_i).
```

LayerNorm centers and divides by statistics of its input and applies learned
affine parameters; normalizing a head alone uses the head's statistics and
would also count the affine bias once per component. InversionView's
`ioi/DLA.py` correspondingly multiplies `hook_result` by `W_U` directly and
leaves standalone `layer_norm(head_output)` commented out.

For an additive first-order logit estimate, use the derivative of the final
readout at the **actual full-context residual**,
`D(U o LN_f)_y[J_mid_l e]`, or measure the actual intervention delta. Raw
`U J_mid_l e` may be retained as a linear lexical ranking, but must be labeled
as such rather than as exact logit attribution.

## CPU experiment boundary

CPU-only checks may validate serialization, token/BOS indexing, hook names and
shapes, reconstruction identities, deterministic tie-breaking, and the exact
Jacobian estimator on tiny models. A tiny randomly initialized GPT-2 validates
plumbing but cannot validate lexical rankings or model quality.

A bounded forward-only GPT-2-small sweep is empirically feasible on CPU (the
28,800-observation raw sweep took 64.28 seconds). The controlled source-key
cross-fit used the Kubernetes H200 because it also extracted eager attention
and evaluated a 999-draw refitting null. Pretrained Jacobian fits,
interventions, trained routing, and position-resolved causal projections use
the same verified H200 path. Sparse J-space pursuit and training an
InversionView-style decoder remain unattempted. The synthetic audit is recorded in
`results/audit/ov_source_site_cpu.json`; its claims remain algebraic only.
