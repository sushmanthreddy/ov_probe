# GPT-2 layer-10 causal sparse-token-basis experiment

## Outcome

The development result is promising, but the fresh confirmation is
**technically inconclusive**.

On 32 development blocks, a 20-token probability-centered unembedding basis
causally recovered about one third of a selected layer-10 OV edge's finite
effect while retaining only 12.9% of its residual-vector L2 energy. The
candidate also beat probability-only and adjacent-head support controls.

The frozen 32-block fresh run stopped after 11 fully evaluated blocks because
one no-op batch exceeded the absolute numerical identity threshold. It wrote
no scientific table or aggregate. Therefore there is no confirmatory pass or
fail, and the fresh abort is not evidence that the basis itself is bad.

![Development recovery](figs/causal_development_recovery.png)

## What the experiment does

For every GPT-2-small layer-10 head at query positions 31 and 47, two natural
attention edges are selected: the maximum-attention edge and the
maximum-edge-norm edge. For a natural edge vector `e`, the program selects 20
tokens by

```python
score = log(p_token) + beta * log(abs(centered_direct_ov_logit) + 1e-12)
```

where `beta=0.5` or `1.0` for the two edge definitions. If `B` contains the
selected probability-centered tied-unembedding rows, an FP64 thin QR lift
constructs the minimum-norm residual vector matching those 20 coordinates:

```python
Q, R = qr(B.T)
e_hat = Q @ solve(R.T, B @ e)
```

The model then receives the full finite replacement
`c_proj_output[:, q, :] += e_hat - e`. This directly tests whether a small,
word-shaped coordinate system is causally sufficient for these OV writes.
It is still activation-conditional: it reads `p` and `B @ e`, so it is a
basis-sufficiency ceiling rather than an autonomous Python program.

## How much data was used

| Phase | Independent blocks | Tokens | Edge cases | Program/control rows | Role |
|---|---:|---:|---:|---:|---|
| Development run 003 | 32 | 2,048 | 1,536 | 6,144 | Gate setting only |
| Fresh run 001 requested | 32 | 2,048 | 1,536 | 6,144 planned | Confirmation |
| Fresh run 001 completed | 11 | 704 | 528 | 2,112 computed before abort | No aggregate retained |
| Fresh technical reserves | 8 | 512 | — | — | Never used |

The 32 fresh primaries and eight reserves came from distinct WikiText
validation articles and had zero contiguous 16-token overlap with prior
experiment blocks, earlier fresh blocks, the complete generic corpus, or one
another. All 32 primaries were acquired in memory before evaluation began;
the failed run retained no activations or tensor checkpoints.

## Development results

All intervals below are 20,000-draw paired block-bootstrap intervals with
`N=32` blocks as the independent unit.

| Candidate metric | Estimate | Two-sided 95% CI |
|---|---:|---:|
| Direct Fisher recovery | 0.3494 | [0.2788, 0.4209] |
| Suffix Fisher recovery | 0.3421 | [0.2717, 0.4142] |
| Direct KL recovery | 0.3381 | [0.2655, 0.4123] |
| Suffix KL recovery | 0.3314 | [0.2587, 0.4058] |
| Direct support capture | 0.6175 | [0.5716, 0.6626] |
| Selected-sign correctness | 0.8654 | [0.8228, 0.8983] |
| Residual L2 energy retained | 0.1291 | [0.1078, 0.1542] |

The control comparisons isolate what matters:

| Paired direct-Fisher contrast | Estimate | Two-sided 95% CI | Positive blocks |
|---|---:|---:|---:|
| Candidate − probability support | +0.0345 | [0.0140, 0.0574] | 24/32 |
| Candidate − adjacent-head support | +0.0480 | [0.0230, 0.0731] | 27/32 |
| Candidate − adjacent-head signs | +2.6830 | [1.7413, 4.0964] | 32/32 |

The wrong-sign control itself had recovery `-2.3336`: replacing the edge with
the wrong directions was substantially worse than zero ablation. Thus the
word labels alone are not sufficient; their signed amplitudes matter.

![Control contrasts](figs/causal_control_contrasts.png)

An additional exploratory development run repaired the intervention-norm
confound in the magnitude controls. With every arm norm-matched to the
candidate, keeping the correct signs but flattening selected magnitudes gave
recovery `-0.2566`; keeping the candidate magnitude profile but substituting
adjacent-head signs gave `-0.6496`. Candidate gains were `+0.6060` and
`+0.9990`, respectively, with 31/32 blocks positive in each comparison. This
shows that both the direction and the non-uniform amplitude profile matter.
It remains development-only and does not change the failed fresh-run status.

![Norm-matched magnitude and direction controls](figs/causal_magnitude_direction_controls.png)

## Why confirmation stopped

Fresh Job `ov-gpt2-l10-causal-replacement-20260814-001` ran on one NVIDIA
H200 from immutable source `b5501957a51151db9cfbc9d0af0941181befc21d`,
with zero pod restarts and no reserve substitution. It stopped at the frozen
no-op identity audit:

| Numerical check | Observed | Gate | Result |
|---|---:|---:|---|
| Realized patch absolute error | 9.54e-7 | ≤ 1e-5 | Pass |
| No-op hidden relative L2 | 2.18e-6 | ≤ 1e-5 | Pass |
| No-op hidden cosine | 0.9999999999976 | ≥ 0.999999 | Pass |
| No-op hidden maximum absolute error | 0.00146484 | ≤ 0.001 | **Fail** |

The absolute discrepancy is consistent with scale-dependent float32
batch-versus-single kernel drift because the relative and cosine checks are
extremely tight. That interpretation cannot override a preregistered gate.
No final case CSV, bootstrap, gate decision, or scientific endpoint exists.

![Identity audit](figs/causal_identity_audit.png)

This identity-audit failure family had already stopped three development
attempts under different fixes. Following the standing stopping rule, this
branch terminates without another threshold relaxation or retry. The exposed
fresh blocks must not be reused for a later confirmation.

## Bottom line for the OV project

The experiment narrows the answer to the project's central question. A small
probability-centered lexical basis is a plausible target representation for
late GPT-2 OV edges: in development, 20 token coordinates preserve much more
causal effect than their Euclidean energy and carry head-specific support and
direction. What remains unestablished is fresh generalization and autonomous
prediction of those signed coordinates from text.

A future, separately preregistered branch should first freeze a
batch-invariant no-op audit entirely on development data (for example, a
same-batch duplicate-natural comparison plus relative error), then use a new
unexposed corpus. It should not retune or rerun on these 32 primaries.

## Artifacts

- `PREREGISTRATION.md`: human-readable frozen protocol.
- `development_run_003/`: complete development metrics and audits.
- `development_run_009/`: exploratory norm-matched magnitude/direction
  controls; tensor caches removed after metric archival.
- `fresh_evaluation_failed_run_001/`: compact technical-abort record and pod
  log; no raw activations.
- `figs/`: the three figures above.
- `../../../data/gpt2_l10_causal_sparse_replacement_protocol.json`:
  hash-frozen machine protocol.
