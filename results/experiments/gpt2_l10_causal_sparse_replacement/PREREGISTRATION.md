# GPT-2 layer-10 causal sparse-token-basis experiment: run-001 protocol

> **Historical first-generation protocol.** This document records run 001,
> which ended in a numerical abort before scientific aggregation. It is not
> the exact specification for the later user-authorized second-generation
> run 002: that run used the machine protocol at
> `data/gpt2_l10_causal_sparse_replacement_protocol.json` (SHA-256
> `da39dda5c982e63b1f4da102a046679f65b9ab62baa0e4a3a31046f45eb14b05`),
> bootstrap seed `2026081401`, seven arms/gates, and the sealed WikiText train
> shard corpus. See `fresh_evaluation_run_002/README.md` for its complete
> human-readable record.

Historical status before run-001 validation-split intervention acquisition:
**frozen and not run**.

## Question and claim boundary

Can the 20-token basis selected by the previously validated layer-10 edge
program causally reproduce a useful fraction of a natural OV edge under a
full finite replacement?

This is an activation-conditional basis-sufficiency experiment. The encoder
still reads the natural edge vector and the natural next-token distribution.
A positive result would establish that a small, word-shaped coordinate set is
a viable program target for these GPT-2 layer-10 edges. It would not establish
an autonomous text-to-OV program, whole-head replacement, generation
faithfulness, QK+OV composition, or cross-model generalization.

## Frozen representation and intervention

For each maximum-attention and maximum-edge-norm edge at layer 10, q31/q47,
and every head, the frozen program selects 20 token IDs by

```python
score = log(probability) + beta_by_edge_kind * log(
    abs(centered_direct_ov_logit) + 1e-12
)
```

The coefficients remain `beta=0.5` for maximum-attention edges and `beta=1`
for maximum-edge-norm edges. If `S` is the selected support, `U` is GPT-2's
tied unembedding, `p` is the natural distribution, and `e` is the natural
edge, define

```python
B = (U - p @ U)[S]
Q, R = qr(B.T)
e_hat = Q @ solve(R.T, B @ e)
```

The FP64 lift exactly matches the selected probability-centered direct-DLA
coordinates when the 20-row basis is full rank. The float32 eager model is
then patched at the actual causal site:

```python
c_proj_output[:, q, :] += e_hat - e
```

The finite scale is exactly one. The matched arms are natural/no-op, zero
ablation, candidate, probability-top-20 support, candidate support with
adjacent-head signs, and support selected by the cyclic adjacent head.

## Development and fresh data

The completed 32-block Pareto corpus was reused only for development. It
showed candidate direct Fisher recovery `0.3494`, suffix recovery `0.3421`,
and paired direct gains of `0.0345` over probability support and `0.0480`
over adjacent-head support. These values set expectations; they are not part
of confirmation.

The confirmatory sample is 32 primary 64-token blocks plus eight unused
technical reserves from the pinned WikiText-103 raw validation split. Blocks
come from distinct articles. The selector rejects prior headings, duplicate
windows, and any contiguous 16-token overlap with all previous 24 experiment
blocks, all 40 previously sealed fresh blocks, all 100 generic prompts, or
another selected causal block. All 40 blocks were sealed before model
outcomes were acquired.

Only prompt blocks are independent inferential units. The 1,536 labeled edge
cases are nested observations.

## Primary finite estimands

Let `lN`, `l0`, and `lP` be natural, ablated, and program-replacement logits,
and center effects under the natural distribution `p`:

```python
dN = center_p(lN - l0)
dP = center_p(lP - l0)
fisher_recovery = 1 - sum(p * (dP - dN)**2) / sum(p * dN**2)
kl_recovery = 1 - KL(pN || pP) / KL(pN || p0)
```

For each block and edge kind, numerator and denominator terms are pooled over
both queries and 12 heads before taking ratios; the two edge-kind ratios are
averaged. Suffix Fisher recovery pools every position from q through token
63. All 32 blocks receive equal weight. One shared 20,000-draw paired block
bootstrap uses seed `20260815` for every interval.

All six gates must pass:

1. Candidate direct Fisher recovery: estimate at least `0.20`, one-sided 95%
   lower bound above `0.10`.
2. Candidate direct KL recovery: estimate at least `0.20`, lower above
   `0.10`.
3. Candidate suffix Fisher recovery: estimate at least `0.10`, lower above
   zero.
4. Candidate-minus-probability direct Fisher recovery: estimate at least
   `0.02`, lower above zero.
5. Candidate-minus-wrong-sign direct Fisher recovery: estimate at least
   `0.05`, lower above zero.
6. Candidate-minus-adjacent-support direct Fisher recovery: estimate at least
   `0.02`, lower above zero.

The last gate was added before the fresh run because development showed that
support chosen from the correct head must be distinguished from an equally
sized support chosen from a neighboring head.

## Validity and stopping

The 20 rows must be full rank with condition number below `1e8`; FP64 QR
orthogonality, selected-value reconstruction, and projection-idempotence
errors must remain at most `1e-10`. The realized float32 shift must agree to
`1e-5` maximum absolute error. Matched natural arms must agree with the
single-sequence baseline to maximum absolute `1e-3`, relative L2 `1e-5`, and
minimum cosine `0.999999`. The latter are tolerance identities because
float32 batch kernels are not bitwise identical.

An optional fixed-amplitude sign-only control was retired after the broader
identity-audit family stopped three development attempts. It is not part of
the confirmation and its tolerances will not be relaxed again.

The output directory must be absent before launch. Kubernetes has zero
automatic retries. Scientific and basis failures never cause block
replacement. The sealed reserves remain unused by this implementation; a
technical failure aborts rather than changing the locked primary set.

Exactly one endpoint is written after all 32 blocks: causal-compression pass,
sparse-basis rejection, local-only/no-propagation, no probability-support
advantage, directional-control failure, or adjacent-support-control failure.
This endpoint terminates the k=20 centered-token-basis branch. The 32 blocks
must never be used to retune it.

The exact machine-readable specification is
`data/gpt2_l10_causal_sparse_replacement_protocol.json`.
