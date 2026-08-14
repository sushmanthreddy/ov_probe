# Exploratory OV readout failure analysis

This directory is a deterministic post-hoc analysis of the immutable symbolic
readout artifacts. It makes no new model calls and selects no new program. The
independent unit remains the eight retrospective held-out prompt blocks; the
1,728 component cases are repeated measurements within those blocks.

## Main result

![Overview](ov_symbolic_readout_overview.png)

The analysis separates support selection from sign prediction:

- Adaptive-oracle minus Tier-A top-20 support: `+10.73` points (95% paired
  block-bootstrap CI `7.14`--`14.33`).
- Direct-DLA minus probability support: `-6.83` points
  (`-9.71`--`-4.21`).
- Tier-A minus scrambled sign correctness on identical support: `+18.95`
  points (`12.73`--`27.56`).
- All three contrasts have the same direction in all eight blocks; their
  exact two-sided sign-flip value is `0.0078125`.

![Failure anatomy](ov_symbolic_readout_failure_anatomy.png)

Layer 10 has a strong directional readout but unresolved support: Tier-A sign
correctness is `82.56%`, direct-DLA-selected sign correctness is `92.82%`, and
the scrambled control is `45.44%`, while Tier-A top-20 support remains
`41.63%` against a `53.61%` adaptive oracle. No one of the 36 layer-head point
estimates passes both the support and sign gates, and the eight-block sample
cannot support a multiplicity-corrected head claim.

## Secondary signed-effect diagnostic

![Signed-effect trade-off](ov_symbolic_readout_signed_tradeoff.png)

The non-preregistered diagnostic

```text
net_signed_capture = top20_capture * (2 * sign_correctness - 1)
```

improves from `14.61%` for Tier A to `16.63%` under direct-DLA ranking. The
paired gain is `2.02` points (`1.28`--`2.61`), positive in seven of eight
blocks with exact sign-flip `p=0.015625`. This is useful hypothesis-generation
evidence, not a passed OV program: DLA still reduces ordinary support capture.

## Follow-up experiment

`gpt2-l10-edge-support-sign-pareto-v1` freezes the validation-only layer-10
weights `beta=0.5` for maximum-attention edges, `beta=1.0` for
maximum-edge-norm edges, and `beta=0` for whole heads, with `gamma=0`. It was
designed for genuinely fresh prompt blocks. That evaluation is now complete:
all preregistered support, sign, net-gain, and wrong-head-control gates passed
on 32 fresh WikiText blocks. See
`results/experiments/gpt2_l10_edge_support_sign_pareto/`. The scalar-beta
branch now terminates without retuning on those blocks.

## Reproduction

```bash
python code/plot_ov_symbolic_readout.py
```

The script writes strict JSON, the complete exploratory strata table, PNG and
SVG versions of each figure, and a SHA-256 manifest. `summary.json` records all
block values, bootstrap intervals, leave-one-block-out ranges, exact sign-flip
values, input hashes, and the proposed follow-up. `strata.csv` records overall,
layer, query, component-kind, and layer-head estimates.

## Claim boundary

This is retrospective, post-hoc GPT-2-small evidence. It is not fresh-corpus
generalization, a confirmatory layer/head result, a finite intervention, full
OV replacement, QK+OV faithfulness, or cross-model characterization.
