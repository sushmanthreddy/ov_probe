# GPT-2 OV symbolic readout experiment

This directory contains the complete outputs of a two-phase NVIDIA H200
experiment. The synthesis phase used 12 training and four validation blocks,
acquired 96 exact direct-position FP64 JVPs, selected an executable program,
and froze it before the evaluation phase opened the eight test artifacts.
Those test blocks had already been summarized elsewhere in this project, so
the result is retrospective held-out evaluation rather than fresh blind
generalization.

## Final result

The simple token-effect grammar did not yield a faithful OV readout. Validation
selected `beta=0, gamma=0`, reducing support selection to GPT-2 probability
rank. On 1,728 evaluation component cases, the frozen Tier-A program captured
`45.92%` of top-20 categorical-Fisher energy (95% block-bootstrap CI
`34.35%`--`61.61%`), exactly the probability-only result. It achieved
`81.19%` of adaptive-oracle capture and `67.97%` sign correctness, and failed
all five preregistered acceptance gates. The strict static dictionary captured
only `5.46%` at top 20.

The direct OV projection still carried non-random sign information: scrambling
head/context reduced sign correctness from `67.97%` to `49.02%`. However,
ranking support by direct-DLA magnitude reduced top-20 capture to `39.09%`.
Thus the compact adaptive core found in the preceding oracle analysis remains
unpredicted by this program family.

## Visual summary

![Overview of validation selection, held-out capture, layer support, and sign correctness](exploratory_failure_analysis/ov_symbolic_readout_overview.png)

The figure keeps the two distinct questions separate. Token **support** asks
whether the program found the vocabulary coordinates carrying causal energy;
**sign** asks whether it correctly predicted promotion or suppression on the
coordinates it selected. The adaptive oracle captured `56.65%`, leaving Tier A
`10.73` percentage points of support headroom (95% paired block-bootstrap CI
`7.14`--`14.33`). Adding DLA magnitude reduced support by `6.83` points
(`-9.71`--`-4.21`), while Tier-A signs beat a same-support scrambled control by
`18.95` points (`12.73`--`27.56`). Each paired direction held in all eight
blocks; the exact two-sided eight-block sign-flip value is `2/256=0.0078125`.

## Exploratory failure anatomy

![Block sensitivity, layer-head gate map, and paired layer contrasts](exploratory_failure_analysis/ov_symbolic_readout_failure_anatomy.png)

Layer 10 is qualitatively different. Probability-selected Tier A still
captured only `41.63%` versus a `53.61%` adaptive oracle, but its sign
correctness reached `82.56%`; direct-DLA-selected signs reached `92.82%`, while
the scrambled control fell to `45.44%`. The Tier-A sign lift over scrambling
was `37.12` points (`28.92`--`46.54`) and positive in all eight blocks. In
contrast, DLA support was `9.66` and `10.87` points worse than probability in
layers 2 and 6, but only `0.47` points worse at layer 10, whose CI crossed zero.

Across 36 exploratory layer-head cells, none reached the `0.88` oracle-support
ratio gate. Five cells reached the `0.80` sign point threshold, all in layer
10, but no head claim is supportable: eight blocks give a minimum two-sided
sign-flip value of `0.0078125`, already above the first 36-cell Holm threshold.
Block `test_03` is also unusually easy (`94.24%` Tier-A capture); removing it
reduces the equal-block estimate from `45.92%` to `39.02%`.

### A small secondary improvement

![Exploratory net-signed-capture trade-off](exploratory_failure_analysis/ov_symbolic_readout_signed_tradeoff.png)

For failure localization, the follow-up defines a non-preregistered metric at
the component-case level:

```text
net_signed_capture = top20_capture * (2 * sign_correctness - 1)
```

It rewards correctly signed captured Fisher energy and subtracts wrong-sign
captured energy. Direct-DLA ranking improved this score from `14.61%` to
`16.63%`: `+2.02` points (95% block-bootstrap CI `1.28`--`2.61`), positive in
seven of eight blocks with exact sign-flip `p=0.015625`. The gain was
concentrated at layer 10 (`+4.30` points, `1.43`--`6.97`) and does not overturn
the failed preregistered support result. It is a hypothesis generator for the
next experiment, not a newly accepted OV program.

## Bounded follow-up experiment

The validation-only table suggests a narrow follow-up rather than another
global grammar sweep. At layer 10 with `gamma=0`, the best validation weights
were `beta=0.5` for the maximum-attention edge (`+5.58` support points over
`beta=0`), `beta=1.0` for the maximum-edge-norm edge (`+5.59` points), and
`beta=0` for whole heads. Freeze this executable program before collecting
genuinely fresh blocks:

```python
score = log_probability + beta_by_component * log(abs(centered_dla) + 1e-12)
selected_tokens = top_k(score, 20)
direction = sign(centered_dla[selected_tokens])
```

The `gpt2-l10-edge-support-sign-pareto-v1` run is now complete on 32 genuinely
fresh WikiText blocks. It passed support non-inferiority, `85%` sign
correctness, positive net-signed-capture improvement, and the same-support
wrong-head control, yielding `L10_EDGE_PARETO_PASS`. This does not revise the
negative global-grammar result above; it establishes a narrower useful
layer-10 signed edge readout. Full results are in
`results/experiments/gpt2_l10_edge_support_sign_pareto/`.

## Contents

- `synthesis/summary.json`: synthesis counts, selected formulas, validity, and
  immutable program hashes.
- `synthesis/programs.py`: generated executable Tier-A and Tier-B programs.
- `synthesis/programs.json`: full frozen program specification and learned
  dictionaries.
- `synthesis/checkpoints/`: all train/validation baselines and exact direct
  FP64 JVP acquisitions.
- `retrospective_evaluation/summary.json`: aggregate metrics, confidence
  intervals, acceptance checks, and claim boundary.
- `retrospective_evaluation/test_case_metrics.csv`: all 8,640 program-case
  metric rows.
- `exploratory_failure_analysis/`: reproducible figures, block-level strata,
  derived metrics, uncertainty, and the proposed follow-up specification.
- Both phase manifests bind their retained files by SHA-256.
