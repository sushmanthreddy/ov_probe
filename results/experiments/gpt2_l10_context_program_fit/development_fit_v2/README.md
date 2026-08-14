# GPT-2 layer-10 context-program fit (development)

This is the first completed fit of a context-to-OV program in this branch. It
uses only input-token metadata, the layer-10 QK argmax source and attention
probability, and query/source logit-lens probabilities computed from
`resid_pre`. The predictors never receive V, the natural OV edge, an edge norm,
or final-model probabilities.

The output for each QK-selected source edge is exactly 20
`(token_id, signed_coordinate)` pairs. Each coordinate predicts
`W_U[token_id] @ (V_source_head @ W_O_head)` before multiplication by the known
QK attention probability. A fixed FP64 minimum-norm decoder maps those 20 raw
token-logit directions back into residual space.

## Data and endpoint

- Model: `openai-community/gpt2`, layer 10, queries 31 and 47.
- Fit: 512 disjoint 64-token WikiText blocks, 32,768 tokens, 12,288 edge cases,
  and 737,280 coordinate rows across three candidate supports.
- Selection: 64 separate blocks, 4,096 tokens and 1,536 edge cases.
- Unopened here: all 64 causal-development blocks, all 64 untouched-final
  blocks, and all eight technical reserves.
- Endpoint: `DEVELOPMENT_PROGRAM_SELECTED`; this is not yet a causal or final
  result.

The selected program recovered `2.7298%` of full unit-write residual-L2 energy.
Exact amplitudes on the same selected 20-token supports recovered `5.8036%`, so
the learned amplitudes achieved about `47.0%` of this basis-specific oracle
ceiling. The aggregate controls were negative or essentially zero:

| Arm | Mean residual-L2 energy recovered |
|---|---:|
| Exact amplitudes, selected support | `5.8036%` |
| Selected context program | `2.7298%` |
| Position-only Ridge | `-0.0480%` |
| Static head/query/rank mean | `-0.7579%` |
| Cyclic wrong-head program | `-5.5870%` |

The 12 heads selected six mixed, four source, and two query supports; six used
Ridge and six used depth-4 trees. Recovery was heterogeneous. Heads 4 and 8
were strongest (`9.5292%` and `9.4193%`), while head 3 was slightly negative
(`-0.0964%`). This is evidence for some context-predictable OV structure, not
a claim that every head is characterized well.

![Per-head selected programs and controls](figs/context_program_per_head.png)

![Global development arm comparison](figs/context_program_global_arms.png)

![Predictor feature usage and train-only clipping](figs/context_program_complexity_clipping.png)

## Why the basis changed

The preceding technical run used probability-centered token rows. Acquisition
completed, but selection stopped because 62 of 4,608 selection bases exceeded
condition `1e8`; the worst condition was `1.50e11`. When the query distribution
puts almost all probability on its top 20 tokens, subtracting its expected
unembedding row creates an almost redundant affine constraint. Independently
predicted coordinates can violate that constraint and an exact inverse then
amplifies a tiny error enormously.

Raw selected unembedding rows preserve the directly readable token-logit
projection, retained essentially the same oracle subspace recovery, and had
selection-set condition at most `23.385` with maximum pseudoinverse gain
`2.154`. The failed centered run has no valid selection endpoint and was not
used as evidence for program quality.

## Integrity

Kubernetes job `ov-gpt2-l10-context-fit-20260814-003` ran immutable source
commit `5433fcd06728b58c0439fde7785a226e7980b7d2` on one NVIDIA H200. It
completed in `52.11` seconds. All 13 top-level output hashes and all 1,152
allowed/target tensor hashes were independently verified. The exported
standard-library-only Python program replayed all 30,720 selection coordinates
per arm with maximum absolute error `3.56e-15` for the selected program.

The repository retains the scalar tables, generated program, manifests, and
figures. The 226 MiB tensor acquisition remains on the experiment volume and
is represented here by its complete hash inventories.
