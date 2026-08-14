# GPT-2 layer-10 Fisher calibration: finite-selection confirmation

Status: **development-only finite intervention completed; all three predeclared gates passed.** The already frozen, per-head Fisher-scaled program was compared with the identical unscaled program through actual downstream GPT-2 computation. No parameter was fitted, clipped, selected, or changed in this run, and no causal-development, untouched-final, or technical-reserve tensor was opened.

## Main result

The calibrated program recovered **7.134%** of the direct-query categorical-Fisher effect, compared with **5.155%** for the unscaled program. The paired improvement was **+1.978 percentage points** over 64 blocks (two-sided 95% block-bootstrap CI **[+1.096, +2.857] pp**; one-sided 95% lower bound **+1.245 pp**), with improvement on 49/64 blocks.

![Absolute finite-intervention recovery](figs/finite_absolute_recovery.png)

Recovery is measured against ablating the selected head edge:

`recovery = 1 - distance(natural, replacement) / distance(natural, ablation)`

Thus 0% means that replacement is no better than ablation, 100% means exact recovery under that metric, and negative values are possible. Fisher recovery uses the natural-distribution-weighted centered logit effect; KL recovery uses the exact categorical KL after finite replacement. “Direct” scores the intervened query's next-token distribution, while “suffix” pools the downstream suffix.

| Metric | Calibrated, 95% CI | Unscaled, 95% CI | Paired gain, 95% CI | One-sided lower | Positive blocks |
|---|---:|---:|---:|---:|---:|
| **Direct Fisher** | **7.134% [3.937, 10.836]** | 5.155% [1.456, 9.418] | **+1.978 pp [+1.096, +2.857]** | **+1.245 pp** | 49/64 |
| **Direct KL** | **7.277% [4.007, 11.028]** | 5.259% [1.500, 9.542] | **+2.018 pp [+1.161, +2.877]** | **+1.300 pp** | 51/64 |
| **Suffix Fisher** | **7.025% [3.831, 10.721]** | 4.727% [0.997, 8.987] | **+2.298 pp [+1.399, +3.199]** | **+1.545 pp** | 53/64 |
| Suffix KL (descriptive) | 7.164% [3.908, 10.909] | 4.831% [1.060, 9.106] | +2.333 pp [+1.454, +3.218] | +1.594 pp | 53/64 |

The single predeclared finite-method decision required the calibrated-minus-unscaled one-sided 95% lower bound to be strictly above 0 for direct Fisher, strictly above 0 for direct KL, and strictly above -1 pp for suffix Fisher. The observed lower bounds were +1.245 pp, +1.300 pp, and +1.545 pp, respectively, so all three gates passed. Suffix KL, per-head results, and the other archived metrics are descriptive and were not part of that decision.

![Three finite-selection gates](figs/finite_paired_three_gates.png)

## Proxy-to-finite agreement

The finite result closely tracks the linearized selection proxy that froze the scalars:

| Direct Fisher quantity | Linearized proxy | Finite intervention | Finite minus proxy |
|---|---:|---:|---:|
| Calibrated recovery | 6.994% | 7.134% | +0.140 pp |
| Unscaled recovery | 5.127% | 5.155% | +0.028 pp |
| Paired calibrated gain | +1.867 pp | +1.978 pp | +0.112 pp |

The proxy paired-gain CI was [+0.970, +2.727] pp and the finite paired-gain CI was [+1.096, +2.857] pp. This is useful evidence that local Fisher linearization did not manufacture the calibration advantage: exact finite downstream computation preserved it with only a +0.112 pp shift in the point estimate.

This comparison is not an independent replication. Both measurements use the same 64 selection blocks, frozen predictions, and program; the distinction is linearized Fisher scoring versus finite model execution.

![Linearized proxy versus finite intervention](figs/proxy_vs_finite_direct_fisher.png)

## Head-level heterogeneity

The pooled improvement is not uniform across heads. Paired 95% head-wise CIs were above zero for 9/12 heads, below zero for H6, and overlapped zero for H2 and H3. The largest descriptive changes were H4 at +31.840 pp and H8 at +27.752 pp; H6 changed by -0.266 pp. H2 used the predeclared clipped scale of 2.0, while H3 and H6 had scales close to one.

![Per-head direct Fisher gain](figs/finite_per_head_direct_fisher_gain.png)

These head-level intervals are exploratory: no multiplicity correction was applied. They are normalized within each head and are not additive; the pooled endpoint weights cases by their Fisher energy, so averaging the twelve head percentages does not reproduce the 1.978 pp pooled gain.

## What was run

- Model: pinned `openai-community/gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, zero-indexed layer 10, all 12 heads.
- Sites: QK-argmax source edges at query positions 31 and 47. Each selected edge received either the frozen twenty-coordinate calibrated reconstruction or the same reconstruction with scalar one at the layer-10 attention `c_proj` output.
- Data: all and only 64 manifest `selection` blocks, 64 tokens each (**4,096 tokens**). Two queries × 12 heads yielded **1,536 selected edge cases**; two replacement programs yielded **3,072 case rows**.
- Arms evaluated in the finite forward pass: natural, ablation, calibrated context program, and unscaled program.
- Inference: 20,000 block-bootstrap draws, seed `2026081416`. Both queries and all heads remain grouped within each resampled block, and one index matrix is shared across arms and metrics.
- Compute: 24.764 seconds on an NVIDIA H200; maximum allocated CUDA memory 1,418,299,904 bytes. TF32 was disabled and float32 matmul precision was `highest`.
- Intervention identity: maximum realized-shift absolute error `1.9073486328125e-06`, maximum relative-L2 error `4.628713083884697e-08`, maximum same-batch natural error 0, and minimum natural-hidden cosine `0.9999999999977398`.

Before any selection target tensor was read, the process rehashed all 64 prediction checkpoints and allowed-feature artifacts, executed the frozen calibrated program, bound its twelve frozen scales, and wrote the finite-input freeze. The recorded number of selection target reads before that freeze is zero; forbidden-role tensor reads are also zero.

## Integrity and provenance

| Item | SHA-256 / fingerprint |
|---|---|
| Finite analysis fingerprint | `148f15305b8d81371a873686e2bda1153af8ae1647d2849807d48c00e668d152` |
| Finite source manifest | `5d73d71205b3922085bfe2e99702c7514265297f811357ccc48cb1ecb4791bbe` |
| Finite summary | `ae86f3b9a09214d73de16e7dee2e8e140e2663396f4147303a5812870725f470` |
| Finite-input freeze | `4866f113acc71c11b549823a7c7cddd8535884eedf061babddb5bd3d7727b8d3` |
| Shared finite bootstrap index matrix | `09407f9ba2b54fc0ef3504f258d98aa7273cd2eb58a1e62711efee903134e9ca` |
| Frozen base program | `437f2eec85f94f704e51896cc8dc074098dfbe31cbcfb0d0d1ce07c90f88d69d` |
| Frozen calibrated program | `7467ed58e18a7b26a8d20bb670faffd0823c26f4a8270510afdf5d5b68eca79e` |
| Upstream proxy analysis fingerprint | `11b51bb5898515a1d04705cdccb283d776a7c7a98cecfe5b6d39b580875bac22` |
| Upstream proxy manifest | `1caa44a56a89ba6e8085531f920ad94bb089533861679a4f9ffa1bcb32ef8fa5` |
| Plot manifest | `927ddec82c0a9e8a95b53f6afdf5d26add01ee9b66f27310ce64456220786762` |
| Plotting script | `a9065a5694186dbb0c0c818367262fa4836150d7d6506afff87a65f4e104e0bb` |

The executed experiment source commit was `bdf34460df93897655f42c6a65bef5ee5e8610b5`. Before archiving, all 13 compact outputs declared by the completed source [manifest](manifest.json) and all 128 finite intervention checkpoints were independently rehashed successfully; the checkpoint inventory had no missing or extra files. This 5.6 MB archive copies all 14 top-level source files (13 outputs plus the manifest) and deliberately omits the bulky `checkpoints/` tree.

The generated [plot manifest](figs/plot_manifest.json) records exact source hashes, replayed aggregate/bootstrap values, head-level summaries, and image hashes. The authored plotting script is [here](../../../../code/plot_gpt2_l10_context_fisher_finite_selection.py). The exact executable calibrated program remains in the linked [proxy archive](../../gpt2_l10_context_fisher_calibration/development_proxy_v1/calibrated_program.py); its hash is pinned above and by the finite manifest.

## Claim boundary

This is positive evidence for **head-specific amplitude calibration of one frozen sparse OV program under finite intervention**. It confirms that the proxy gain survives exact downstream computation on the development selection partition. It does not show high absolute faithfulness: approximately 7% recovery remains far from complete reconstruction.

It also does not establish a pristine end-to-end holdout result. The twelve scalar values were fitted only on 512 `fit` blocks and frozen before selection targets were opened, but the underlying base program had already used these same 64 selection blocks to choose its support/model family. The untouched-final partition remains sealed, and this run does not authorize or claim a final evaluation.

Finally, this covers one model, one layer, two query positions, and one QK-selected edge per head. It is not a raw-text-only program, a whole-head interpretation, full OV grounding, QK+OV composition, generation evaluation, or cross-model evidence. It validates one important step—calibrating the amplitude of an existing interpretable basis—but does not by itself solve the original full-attention-head program-synthesis objective.
