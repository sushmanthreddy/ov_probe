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
- Both phase manifests bind their retained files by SHA-256.
