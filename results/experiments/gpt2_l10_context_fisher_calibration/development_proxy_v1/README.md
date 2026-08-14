# GPT-2 layer-10 Fisher scalar calibration

Status: **development proxy completed; all four predeclared primary gates passed.** Twelve nonnegative head scalars were fitted once on 512 `fit` blocks, hash-frozen, and then evaluated on 64 `selection` blocks. No causal-development, untouched-final, or technical-reserve block was opened.

## Result

The calibrated program recovered **6.994%** of direct-query categorical-Fisher energy on selection blocks, compared with **5.127%** for the unscaled program. Its paired gain was **+1.867 percentage points** over 64 blocks (two-sided 95% block-bootstrap CI **[+0.970, +2.727] pp**; one-sided 95% lower bound **+1.128 pp**), and 49/64 blocks improved. Absolute calibrated recovery had a two-sided 95% CI of **[3.763%, 10.782%]** and a one-sided lower bound of **4.194%**.

![Selection-arm Fisher recovery](figs/selection_arm_fisher_recovery.png)

The global Fisher scalar recovered 5.918%, only +0.791 pp over the unscaled program, with a negative one-sided lower bound on that gain (-0.322 pp). Per-head calibration exceeded the global scalar by **+1.076 pp** (two-sided 95% CI **[+0.467, +1.751] pp**; one-sided lower bound **+0.557 pp**), clearing the predeclared +0.5 pp threshold for justifying twelve scalars rather than one.

| Arm | Fit Fisher | Selection Fisher | Selection residual L2 |
|---|---:|---:|---:|
| Zero / ablation | 0.000% | 0.000% | 0.000% |
| Cyclic wrong-head scale | -0.226% | 1.568% | 1.484% |
| Unscaled program | 2.073% | 5.127% | 2.067% |
| Residual-L2 head scale | 3.289% | 5.169% | 2.239% |
| Global Fisher scale | 4.228% | 5.918% | 1.934% |
| **Per-head Fisher scale** | **5.005%** | **6.994%** | **1.754%** |
| Per-case target oracle | 14.962% | 16.610% | -0.473% |

The per-case oracle is target-reading and descriptive; it cannot be exported as a program. Its 16.610% selection recovery shows that amplitude remains improvable, while the large gap to complete recovery also confirms that a scalar cannot solve the basis/decoder problem.

![Paired block gains](figs/paired_block_fisher_gain.png)

## Frozen scales

The Fisher and residual-L2 objectives select materially different amplitudes. For example, H3 receives 1.131 under Fisher geometry but 0.461 under residual L2, while H10 receives 0.457 versus 1.189. H2 is the only Fisher scalar clipped at the predeclared upper bound of 2.0 (unclipped value 2.032).

| Head | Fisher scalar | Residual-L2 scalar |
|---|---:|---:|
| H0 | 0.250 | 0.584 |
| H1 | 0.407 | 1.031 |
| H2 | 2.000 (clipped) | 1.822 |
| H3 | 1.131 | 0.461 |
| H4 | 0.336 | 0.900 |
| H5 | 0.504 | 0.799 |
| H6 | 1.087 | 1.093 |
| H7 | 0.757 | 0.674 |
| H8 | 0.384 | 0.860 |
| H9 | 0.899 | 0.872 |
| H10 | 0.457 | 1.189 |
| H11 | 0.589 | 0.911 |

![Per-head scales](figs/per_head_fisher_vs_residual_scales.png)

The residual-L2-fitted scalars improve selection residual recovery from 2.067% to 2.239% but barely change the Fisher proxy (5.127% to 5.169%). Conversely, Fisher-fitted scalars improve the Fisher proxy while reducing residual-L2 recovery to 1.754%. This is evidence that “best amplitude” depends on the downstream geometry, not a universal property of the OV write.

![Fit versus selection](figs/fit_vs_selection_fisher_recovery.png)

## Protocol and integrity

- Model: pinned `openai-community/gpt2`, zero-indexed layer 10, QK-argmax edges at query positions 31 and 47.
- Fit/evaluation: 512 fit blocks (12,288 head-edge cases) and 64 selection blocks (1,536 cases).
- Derivatives: 1,152 FP64 signed direct-query JVP calls, each with 48 signed vector rows. Natural probabilities came from fresh FP32 final hidden states promoted before the pinned FP64 tied unembedding.
- Inference: 20,000 shared block-bootstrap draws, seed `2026081415`; both queries and all heads remain grouped inside each resampled block.
- Runtime: 134.507 seconds on an NVIDIA H200; peak allocated CUDA memory 2.493 GB.
- Numerical gates: TF32 disabled; maximum JVP sign relative-L2 error 0; minimum sign cosine 0.9999999999999984; maximum probability-sum error 1.55e-15; maximum centered-mean error 1.84e-14; maximum decoder condition 25.109.
- Provenance: analysis fingerprint `11b51bb5898515a1d04705cdccb283d776a7c7a98cecfe5b6d39b580875bac22`; calibrated-program SHA-256 `7467ed58e18a7b26a8d20bb670faffd0823c26f4a8270510afdf5d5b68eca79e`.

Before archiving, every declared file was independently rehashed: 15/15 compact outputs and 2,304/2,304 checkpoint files matched the completed [manifest](manifest.json), and the checkpoint inventory had no missing or extra files. This directory deliberately omits the bulk `checkpoints/` tree; it retains compact tables, freeze/provenance records, the executable [calibrated program](calibrated_program.py), and plots. The plotting [manifest](figs/plot_manifest.json) records source and image hashes, and the authored plotting script is [here](../../../../code/plot_gpt2_l10_context_fisher_calibration.py).

## Claim boundary

This is a positive **linearized direct-query proxy** result, not a finite causal intervention result. It establishes that small, head-specific amplitude calibration improves the frozen program in the categorical-Fisher geometry used to fit it. It does not establish faithful finite replacement, generation behavior, a raw-text-only program, whole-head interpretation, full OV grounding, or joint QK+OV characterization.

The scalar parameters themselves used only fit targets and were frozen before selection targets were opened. However, the underlying base program had already used these same 64 selection blocks to choose its support/model family, so selection is not a pristine holdout for the entire end-to-end pipeline. The untouched-final partition remains sealed.
