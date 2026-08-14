# GPT-2 layer-10 Fisher calibration: untouched-final confirmation

Status: **one-time untouched-final evaluation completed; all six predeclared terminal gates passed.** The twelve Fisher scales and the underlying sparse-coordinate Python program were frozen before any untouched-final target was captured. This is the terminal result for this exact GPT-2 single-edge method; it is not permission to retune or repeat the evaluation.

## Main result

On 64 independent untouched-final blocks, the Fisher-calibrated program recovered **3.581%** of the direct Fisher effect, versus **0.595%** for the identical unscaled program. The paired improvement was **+2.986 percentage points** (two-sided 95% block-bootstrap CI **[+1.372, +4.547] pp**; one-sided 95% lower bound **+1.618 pp**), with positive paired gain on 45/64 blocks.

![Absolute calibrated and unscaled recovery](figures/01_absolute_recovery.png)

Recovery compares replacing one QK-selected layer-10 head edge with its program reconstruction against ablating that edge:

`recovery = 1 - distance(natural, replacement) / distance(natural, ablation)`

Thus 0% means no improvement over ablation, 100% means exact recovery under the metric, and negative values are possible. “Direct” scores the intervened query's next-token distribution; “suffix” pools its downstream suffix. Fisher uses the natural-distribution-weighted centered logit effect, while KL uses exact categorical KL after finite replacement.

| Metric | Calibrated absolute, 95% CI | Unscaled absolute, 95% CI | Paired gain, 95% CI | Paired one-sided lower | Positive blocks |
|---|---:|---:|---:|---:|---:|
| **Direct Fisher** | **3.581% [1.231, 6.166]** | 0.595% [-2.828, 4.281] | **+2.986 pp [+1.372, +4.547]** | **+1.618 pp** | 45/64 |
| **Direct KL** | **3.418% [1.118, 6.005]** | 0.516% [-2.946, 4.286] | **+2.902 pp [+1.166, +4.514]** | **+1.452 pp** | 45/64 |
| **Suffix Fisher** | **3.539% [1.193, 6.100]** | 0.178% [-3.233, 3.843] | **+3.361 pp [+1.723, +4.930]** | **+1.985 pp** | 48/64 |

The six-gate decision required strictly positive one-sided 95% lower bounds for the calibrated program's absolute direct Fisher, direct KL, and suffix Fisher recovery; strictly positive paired lower bounds for direct Fisher and direct KL; and a paired suffix Fisher lower bound strictly above -1 pp. The observed absolute lower bounds were **+1.580 pp**, **+1.445 pp**, and **+1.562 pp**. Together with the paired bounds above, all six passed.

![Six terminal gates](figures/02_terminal_gates.png)

## Finite-selection evidence versus final confirmation

The earlier finite-selection intervention used a separate 64-block partition. Absolute calibrated recovery was smaller on untouched-final blocks, while calibrated-minus-unscaled gains were larger:

| Metric | Finite absolute | Final absolute | Finite paired gain | Final paired gain |
|---|---:|---:|---:|---:|
| Direct Fisher | 7.134% | 3.581% | +1.978 pp | +2.986 pp |
| Direct KL | 7.277% | 3.418% | +2.018 pp | +2.902 pp |
| Suffix Fisher | 7.025% | 3.539% | +2.298 pp | +3.361 pp |

![Finite-selection versus untouched-final](figures/03_finite_vs_final.png)

This is descriptive across independent partitions, not a test of a split-to-split difference. The important confirmatory fact is that the frozen calibration advantage remained positive under all three primary metrics on data that had not been used for fitting, selection, calibration, or causal development.

## Block-level heterogeneity

The positive pooled gain is not uniform. Direct Fisher and direct KL improved on 45/64 blocks, and suffix Fisher improved on 48/64. Several blocks had substantial negative gains, while a smaller set had large positive gains. This heterogeneity is preserved rather than hidden by the pooled estimates.

![Blockwise paired-gain distributions](figures/04_blockwise_paired_gains.png)

The improvement is specific to the downstream Fisher/KL geometry. Residual-L2
recovery was **1.795%** for the calibrated program versus **2.155%** for the
unscaled program, a calibrated-minus-unscaled change of **-0.359 pp**. Direct
TV recovery was 0.474% and suffix TV recovery was -0.470%, with both calibrated
intervals crossing zero. Calibration therefore repairs an important causal
amplitude mismatch; it does not make every vector-space metric better.

## What was run

- Model: pinned `openai-community/gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, zero-indexed layer 10, all 12 heads.
- Sites: the QK-argmax source edge at query positions 31 and 47. Each edge received the frozen twenty-coordinate calibrated reconstruction or the identical reconstruction with scalar one at the layer-10 attention `c_proj` output.
- Data: all and only 64 `untouched_final` blocks, 64 tokens each (**4,096 tokens**). Two queries × 12 heads yielded **1,536 selected edge cases** and two replacement programs yielded **3,072 metric rows**.
- Arms: natural, ablation, Fisher-calibrated context program, and unscaled program.
- Inference: 20,000 block-bootstrap draws with seed `2026081417`. Both queries and all heads remained grouped within each resampled block; one index matrix was shared across pooled arms and metrics.
- Compute: 37.113 seconds on an NVIDIA H200; maximum allocated CUDA memory was 1,418,241,024 bytes. TF32 was disabled and float32 matmul precision was `highest`.
- Numerical checks: maximum realized-shift error `1.9073486328125e-06`, maximum selected-value relative error `6.189814727719886e-16`, same-batch natural error 0, and minimum natural-hidden cosine `0.9999999999964898`.

## Leakage boundary

All 64 standard phase-1 prediction checkpoints and all 64 compact unscaled-plus-calibrated checkpoints were hashed behind one global prediction freeze before the first V or OV target capture. Both executable program modules were then removed from the target-acquisition phase. The run records:

- untouched-final target captures before the freeze: **0**;
- forbidden-role target captures: **0**;
- base-program calls after target capture: **false**;
- scales fitted, selected, or changed after target capture: **false**;
- exact completed checkpoint inventory: 64 base predictions, 64 final predictions, 64 fresh targets, and 128 finite interventions (**320 total**).

## Integrity and archive contents

| Item | SHA-256 / fingerprint |
|---|---|
| Final analysis fingerprint | `83128fcffa1e318ee480f370dab66a801d13a21c4a9f3e085306ee37f47736d2` |
| Executed experiment source commit | `b75d6bc6ab24251a45b695686d9e947c99cf6daf` |
| Final source manifest | `aab4d0e29856b6b791d8e8e1514d80e7f72c6732479333fa20c0479143c13eff` |
| Final summary | `d8173cfe2f14a594be7132bc637c6273f658699425d04581eed8ccd3d1f04a3f` |
| Final aggregate | `c0db90b58d726202b4f1cae35c10cb8581ab96a77943b3634bdb856ebf8dfa9b` |
| Global prediction freeze | `66472699d842d8848caa7e1b8329f71a7882459bffb920b8d4bfffc48d7d0a3a` |
| Frozen base program | `437f2eec85f94f704e51896cc8dc074098dfbe31cbcfb0d0d1ce07c90f88d69d` |
| Frozen calibrated program | `7467ed58e18a7b26a8d20bb670faffd0823c26f4a8270510afdf5d5b68eca79e` |
| Finite-selection source manifest | `5d73d71205b3922085bfe2e99702c7514265297f811357ccc48cb1ecb4791bbe` |
| Plotting script | `4bc25e9274e104c0cf71607b8348cc196d7dd5c83809935e03edc5a85cd77242` |
| Plot manifest | `51a22866d088bd872741ef4bb56c32b0c84bc3166a76557705bb5a015751fb62` |

This compact archive preserves every one of the completed source artifact's 19 canonical root JSON/CSV files, including detailed case, block, per-head, numerical, identity, lift, and runtime audits. It additionally preserves only the finite-selection `manifest.json`, `summary.json`, and `aggregate.json` under `comparison/finite_selection/` for the comparison figure. The bulky `checkpoints/` tree and its 320 `.pt` tensors are deliberately omitted; their exact hash inventories remain in the archived final manifest.

One non-primary reporting defect is retained transparently in the immutable
source output: the 1,536 calibrated rows in `reconstruction_lift_audit.csv`
repeat the unscaled `reconstruction_l2_norm` field rather than reporting the
scaled norm. This descriptive column is not an input to case metrics,
aggregates, bootstrap intervals, or any terminal gate. The calibrated
coordinate vectors, realized intervention shifts, and arm-specific metric
energies were stored and audited separately, so the defect does not change any
number or the PASS endpoint reported here.

The generated [plot manifest](figures/plot_manifest.json) records the exact source hashes, script hash, bootstrap replay status, plotted metric values, image hashes, environment versions, and replay command. From this directory, reproduce the figures with:

```bash
python code/plot_results.py --result-dir .
```

## Claim boundary

This is confirmatory evidence that **frozen per-head Fisher amplitude calibration improves one frozen sparse-coordinate OV program under exact finite downstream intervention** on an untouched GPT-2 partition. It strengthens the program-synthesis pipeline and validates a narrow, interpretable OV output format: twenty token-basis coordinates for one QK-selected head edge.

Absolute faithfulness remains modest at roughly 3.5%, so this is not a full characterization of a head. It covers one model, one layer, two query positions, and one selected edge per head. It is not whole-head OV grounding, QK+OV composition, a raw-text-only program, generation evaluation, cross-model evidence, or a characterization of frontier-model safety mechanisms.
