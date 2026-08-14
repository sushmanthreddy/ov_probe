# GPT-2 layer-10 OV edge support/sign program

Scientific endpoint: **`L10_EDGE_PARETO_PASS`**.

This fresh-corpus confirmatory experiment tested whether a small executable
readout can use the direct OV projection to improve signed token-effect
prediction at GPT-2 layer 10, restricted to q31/q47 and the preregistered
maximum-attention and maximum-edge-norm edge definitions. All four scientific
gates and all six numerical-validity gates passed.

![Preregistered gates](gpt2_l10_edge_pareto_primary_gates.png)

## What the program does

For vocabulary token `v`, the frozen program ranks tokens by

```python
score[v] = log(probability[v]) + beta * log(
    abs(centered_direct_ov_logit[v]) + 1e-12
)
direction[v] = sign(centered_direct_ov_logit[v])
selected = top_k(score, 20)
```

Validation-only coefficients were `beta=0.5` for the maximum-attention edge
and `beta=1.0` for the maximum-edge-norm edge. The probability reference used
`beta=0`. No coefficient, corpus item, metric, threshold, or aggregation rule
was changed after the 32 fresh blocks were sealed.

The target was not raw logits. Exact FP64 direct-position JVPs produced each
edge's centered downstream logit derivative `z[v]`; its local categorical
Fisher energy was `p[v] * z[v]**2`. Prompt blocks—not heads, queries, edges, or
tokens—were the independent units.

## Primary results

| Preregistered gate | Frozen estimate | One-sided 95% lower | Requirement | Result |
| --- | ---: | ---: | --- | --- |
| Top-20 support, candidate minus probability | `+1.529` pp | `+0.917` pp | lower `> -2` pp | pass |
| Fisher-weighted sign correctness | `85.363%` | `83.367%` | point `>=85%`; lower `>80%` | pass |
| Net signed capture, candidate minus probability | `+4.560` pp | `+3.771` pp | point `>=3` pp; lower `>0` | pass |
| Correct-head minus cyclic adjacent-head sign correctness | `+40.393` pp | `+36.715` pp | lower `>0` | pass |

The corresponding two-sided 95% block-bootstrap intervals were
`[+0.796,+2.268]` pp, `[82.945%,87.525%]`, `[+3.606,+5.500]` pp, and
`[+35.938,+44.641]` pp. Support improved in 24/32 blocks, net signed capture
improved in 30/32, and the correct-head sign rule beat the same-support
cyclic adjacent-head control in 32/32.

![Block consistency](gpt2_l10_edge_pareto_blocks.png)

The frozen candidate's selected 20 tokens captured `52.118%` of total Fisher
energy, versus `50.588%` for probability rank; net signed capture rose from
`26.179%` to `30.739%`. The more aggressive descriptive `beta=2` program
traded support down to `47.653%` while raising sign correctness to `90.647%`;
the moderate validation-selected weights achieved the useful Pareto regime.
The plot shows marginal two-sided intervals, while the primary conclusions
come from the preregistered paired block contrasts. `beta=2` and whole-head
comparisons are descriptive.

![Support and signed-effect trade-off](gpt2_l10_edge_pareto_tradeoff.png)

## Sample size and execution

- 32 independent fresh WikiText article blocks, 64 GPT-2 tokens each: 2,048
  tokens total.
- Two query positions, 12 heads, and two selected edge definitions: 1,536
  nested primary edge cases.
- Including whole-head controls: 2,304 exact component cases and 6,912
  program/case metric rows.
- 32 baselines, 32 component captures, and 64 exact FP64 JVP calls on one
  NVIDIA H200. All 128 acquisitions passed on their first attempt.
- No reserve blocks, replacements, retries, checkpoint reuse, or pod restarts.
  Core runtime was 33.26 seconds; peak allocated GPU memory was 2.31 GiB.

The 32-block selection was made before any scientific metric was opened. The
fresh corpus shares no contiguous 16-token window with the prior experiment,
the complete 100-sentence generic corpus, or another selected block.

## Integrity and artifacts

The immutable analysis source is commit
`7b24e40f25fdbf6af5c6f860c82b8e853ddfbf4b`. The completed artifact manifest
is SHA-256
`81ee86a7915ed9bb0d12e936f3ce930bdfe4c57dd480ef8f5e12e0602c511434`.
All eight input hashes, ten final-output hashes, and 128 checkpoint hashes were
independently recomputed with zero mismatches. All tensor identities and
probability-flow checks passed.

The complete committed artifact, including all 128 checkpoints, is in
[`fresh_evaluation`](fresh_evaluation/). `PREREGISTRATION.md` and
`data/gpt2_l10_edge_pareto_protocol.json` record the frozen design.

To regenerate the figures without model calls or new inference:

```bash
python code/plot_gpt2_l10_edge_pareto.py
```

## Interpretation and stopping decision

At q31/q47, centered direct-OV logits for the two selected edge definitions
contain strong directional information that is specific relative to the
frozen cyclic adjacent-head control. Modest magnitude weighting can use that
signal without paying the support cost seen under aggressive DLA ranking. This
turns the earlier exploratory layer-10 observation into a fresh-corpus
positive result for a narrow, probability-conditioned signed edge readout.

The sign point estimate clears its `85%` gate by only `0.363` percentage
points, the adjacent-head control is not an exhaustive test of head
specificity, and the two edge definitions selected the same source in 470/768
cases (`61.20%`). These are important limitations even though the aggregate
endpoint passes. In the block-consistency plot, gates apply to aggregate
block-bootstrap estimands, not individual blocks.

This is **not** a full OV replacement, a whole-head behavioral explanation, a
finite-intervention result, QK+OV composition, an early-layer result, or
cross-model characterization. The formula consumes model-derived probability
and OV projection signals, so it is an interpretable readout/basis program—not
a complete translation of an attention head into standalone Python.

As preregistered, this endpoint terminates the scalar-DLA beta branch. The 32
fresh blocks must not be used to retune it. Any richer basis, layer extension,
finite-intervention study, or QK+OV composition is a new research branch with
a new protocol and fresh data.
