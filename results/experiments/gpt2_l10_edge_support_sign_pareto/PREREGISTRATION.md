# GPT-2 layer-10 edge support/sign Pareto experiment

Status before target acquisition: **frozen and not run**.

## Question

Can a scalar program use the direct OV projection to improve the signed token
readout of GPT-2 layer-10 edge contributions without materially sacrificing
probability-selected support?

The prior retrospective experiment found a late-layer directional signal but
poor global support selection. Its validation-only table selected these fixed
weights:

- maximum-attention edge: `beta=0.5`
- maximum-edge-norm edge: `beta=1.0`
- whole-head negative control: `beta=0`
- relation feature: `gamma=0`

For token `v`, the executable program is:

```python
score = log(probability[v]) + beta_by_component * log(
    abs(centered_direct_ov_logit[v]) + 1e-12
)
selected = top_k(score, 20)
direction = sign(centered_direct_ov_logit[selected])
```

No coefficient may be changed after the fresh corpus is sealed.

## Fresh data and sample size

The previous generic corpus cannot provide a fresh replication: 96 of its 100
sentences were already used. This experiment instead uses the pinned WikiText
test file at revision `b08601e04326c79dfdd32d625aee71d232d685c3`.

The committed corpus manifest contains 32 primary blocks and eight technical
reserves. Every block is the first 64 GPT-2 tokens from a different article.
Selection is deterministic, duplicate windows are rejected, and no selected
window shares a contiguous 16-token sequence with another selected window,
any previous block, or any item in the complete 100-sentence generic corpus.
Only the 32 blocks are independent inferential units; heads, queries, and
component kinds are nested observations.

## Primary endpoint

For each component, exact FP64 direct-position JVPs define centered causal
logit derivatives `z[v]` and Fisher energy `e[v] = p[v] * z[v]**2`.

The candidate must pass all four gates:

1. Its paired top-20 support-capture difference from `beta=0` has a one-sided
   95% block-bootstrap lower bound above `-0.02`.
2. Candidate sign correctness is at least `0.85`, with lower bound above
   `0.80`.
3. Net signed capture improves by at least `0.03`, with lower bound above zero.
4. Candidate signs beat a same-support wrong-head sign control, with lower
   bound above zero.

The wrong-head control keeps the candidate-selected tokens fixed and replaces
only their directions with centered-DLA signs from head `(h+1) mod 12` in the
same block, query, and component kind.

Within each block, the analysis takes the median over 12 heads and both query
positions for each edge kind, averages the two kind medians, and then gives
all 32 blocks equal weight. Bootstrap inference uses 20,000 paired draws and
seed `20260814`; one shared resample-index matrix is reused for every interval.
Partial outcomes are never inspected for early stopping.

Positive- and negative-sign strata are descriptive. If a selected set has no
energy in one stratum, that case is recorded as null and excluded only from
that descriptive summary. A descriptive interval is omitted unless all 32
block summaries are defined; primary metrics always require 32 finite blocks.

Each GPU acquisition has at most three identical attempts. A block can be
replaced only after a narrowly classified CUDA-runtime failure on all three
attempts or a block-specific exact-JVP numerical failure. Artifact, storage,
schema, shape, and mathematical-invariant failures are non-replaceable and
abort the run. Reserves enter in committed order; scientific metrics remain
unopened until 32 technically valid blocks are fixed. If the eight reserves
cannot produce 32 valid blocks, the endpoint is `TECHNICALLY_INCOMPLETE`.

The run is fresh-only: a nonempty output directory is rejected. This prevents
an interrupted invocation from silently receiving another attempt budget or
changing the technical block selection.

## Scientific endpoints

- `L10_EDGE_PARETO_PASS`: all primary and numerical gates pass.
- `DIRECTIONAL_SIGNAL_NO_USEFUL_GAIN`: support/sign pass but net gain fails.
- `DIRECTIONAL_CONTROL_FAIL`: all scientific effect gates pass except the
  wrong-head directional control.
- `SIGN_ONLY_SUPPORT_COST`: sign passes but support non-inferiority fails.
- `SUPPORT_ONLY_SIGN_FAIL`: support passes but sign fails.
- `SCALAR_DLA_FAMILY_REJECTED`: neither useful support nor sign passes.
- `NONINTERPRETABLE_VALIDITY_FAILURE`: a numerical or artifact gate fails.

The endpoint ends this scalar-DLA research branch. The fresh blocks cannot be
used for coefficient tuning.

## Claim boundary

A positive result would establish only a useful probability-conditioned,
signed readout for GPT-2 layer-10 edge contributions. It would not establish a
strict symbolic OV replacement, whole-head faithfulness, propagated causal
effects, QK+OV composition, or cross-model generalization.

The complete machine-readable specification is
`data/gpt2_l10_edge_pareto_protocol.json`.
