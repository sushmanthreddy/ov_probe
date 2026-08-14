# GPT-2 layer-10 context program: causal-development result

## Bottom line

The frozen context-only program generalizes to new documents in its intended
sparse-coordinate task, but it does **not yet recover GPT-2's downstream
behavior reliably in absolute terms**.

- Its block-pooled residual-space recovery is `1.936%` (95% CI
  `[1.533%, 2.338%]`), above zero and above all three non-oracle controls.
- Direct Fisher-weighted logit recovery is `1.810%` (95% CI
  `[-1.439%, 5.571%]`) and direct KL recovery is `1.785%`
  (`[-1.452%, 5.527%]`). Those intervals include zero.
- The program beats static, position-only, and cyclic-wrong-head programs in
  paired Fisher and KL comparisons. This establishes context-dependent and
  head-indexed package-level signal, but those controls are themselves worse
  than ablation, so it is not evidence of strong causal fidelity.
- Heads 4 and 8 reconstruct the most residual energy (about `9.8%`) yet make
  the Fisher-weighted causal result substantially worse. Residual-vector error
  is therefore the wrong sole objective for the next program.

This is a useful negative-to-mixed development result: the symbolic target is
learnable and genuinely context-dependent, but neither the learned amplitudes
nor the current support/decoder are yet aligned reliably with the components
that matter to later computation.

![Absolute causal recovery](figs/context_program_causal_global_recovery.png)

## What was evaluated

For each layer-10 head and query position 31 or 47:

```text
tokens + positions + pre-OV logit-lens probabilities + QK argmax/weight
                              |
                    frozen Python program
                              |
          20 signed token coordinates on a frozen support
                              |
       FP64 lift through raw tied-unembedding rows, then QK scaling
                              |
        replace one natural head-edge write inside GPT-2 layer 10
                              |
       compare the resulting residuals and logits with natural/ablation
```

The predictor never receives V, the natural OV edge, post-attention
activations, or final-model probabilities. All program, static, position, and
wrong-head predictions were written and hash-frozen before any V/OV target was
captured. The exact-amplitude arm uses the natural target only after that
freeze and is a diagnostic, not a deployable program or a formal upper bound.

The seven intervention arms were natural, ablation, context program, static
mean, position-only, cyclic wrong head, and exact amplitude on the selected
support. Natural and ablation provide reference logits; the five replacement
arms contribute metric rows.

## Data and statistical unit

- Model: `openai-community/gpt2`, layer 10 only.
- Causal-development data: all 64 authorized 64-token WikiText blocks.
- Tokens: 4,096.
- QK-selected head-edge cases: 1,536 = 64 blocks × 2 queries × 12 heads.
- Replacement-arm rows: 7,680 = 1,536 cases × 5 replacement arms.
- Independent unit: document block, not edge or coordinate.
- Uncertainty: 20,000 block-bootstrap draws with seed `2026081414`.
- Fit/selection data used here: none beyond loading the already frozen program.
- Untouched-final and technical-reserve blocks opened: zero.

The 512 fit blocks, 64 selection blocks, and 64 causal-development blocks are
whole-document-disjoint. The untouched-final split remains sealed.

## Aggregate result

Recovery is `1 - replacement_error / ablation_error`: `100%` is perfect,
`0%` equals deleting the edge, and a negative value is worse than deletion.
Values below are means of block-pooled metrics with two-sided 95% block
bootstrap intervals.

| Frozen arm | Residual L2 recovery | Direct Fisher recovery | Suffix Fisher recovery | Direct KL recovery | Suffix KL recovery |
|---|---:|---:|---:|---:|---:|
| Context program | **1.936%** `[1.533, 2.338]` | **1.810%** `[-1.439, 5.571]` | **1.204%** `[-2.058, 4.941]` | **1.785%** `[-1.452, 5.527]` | **1.184%** `[-2.075, 4.935]` |
| Static mean | -0.268% `[-0.462, -0.090]` | -10.475% `[-14.875, -6.902]` | -10.568% `[-14.896, -7.033]` | -10.585% `[-14.935, -7.033]` | -10.677% `[-14.982, -7.154]` |
| Position-only | 0.254% `[0.143, 0.368]` | -4.176% `[-6.443, -2.377]` | -4.250% `[-6.502, -2.450]` | -4.278% `[-6.539, -2.462]` | -4.351% `[-6.602, -2.543]` |
| Cyclic wrong head | -2.520% `[-3.084, -2.001]` | -5.889% `[-8.850, -3.251]` | -6.082% `[-9.011, -3.462]` | -5.996% `[-9.045, -3.297]` | -6.178% `[-9.198, -3.516]` |
| Exact-amplitude diagnostic | 6.918% `[6.054, 7.871]` | 9.292% `[-6.371, 20.628]` | 8.350% `[-7.286, 19.671]` | 9.444% `[-4.423, 20.067]` | 8.508% `[-5.259, 19.126]` |

The context program's TV recovery is negative (`-1.466%` direct and `-5.457%`
over the suffix). Fisher, KL, and TV emphasize different errors; the TV result
is another reason not to claim absolute behavioral recovery.

The positive mean Fisher estimate is also skewed by a minority of strong
blocks: median direct Fisher recovery is `-1.73%`, and 39 of 64 block values
are negative. On a typical development block, the program is worse than
deleting the edge under this metric.

## Context and package-level head indexing

Every value below is the paired block-level difference, context program minus
the comparator. Positive values favor the context program.

| Comparator | Residual L2 difference | Direct Fisher difference | Suffix Fisher difference |
|---|---:|---:|---:|
| Static mean | **+2.203 pp** `[1.764, 2.649]` | **+12.285 pp** `[8.051, 17.381]` | **+11.772 pp** `[7.743, 16.493]` |
| Position-only | **+1.682 pp** `[1.307, 2.061]` | **+5.986 pp** `[2.737, 9.793]` | **+5.455 pp** `[2.344, 9.075]` |
| Cyclic wrong head | **+4.456 pp** `[3.745, 5.193]` | **+7.699 pp** `[3.631, 12.220]` | **+7.286 pp** `[3.228, 11.768]` |
| Exact-amplitude diagnostic | -4.982 pp `[-5.827, -4.230]` | -7.482 pp `[-17.570, 7.090]` | -7.146 pp `[-17.165, 7.318]` |

![Paired causal contrasts](figs/context_program_causal_paired_contrasts.png)

Coordinate comparisons against the cyclic wrong-head arm are intentionally
suppressed because that arm uses a different token support and therefore a
different coordinate system. Its residual/Fisher/KL comparisons are valid,
but the arm changes the support, features, and predictor together; it tests
the specificity of that whole head-indexed package rather than isolating head
identity alone.

## Internal generalization versus causal alignment

The selection metric was an equal-block, equal-head residual recovery, whereas
the aggregate causal table above pools edge energy within each block. For a
like-for-like descriptive check, the unweighted mean of the 12 causal
head-specific residual estimates is `2.7373%`; the corresponding selected-
support exact-amplitude diagnostic is `5.9156%`, so the program retains
`46.27%` of that diagnostic value. On selection data these values were
`2.7298%`, `5.8036%`, and `47.04%`. Thus the coordinate program's internal
generalization is nearly unchanged on new documents.

That stability does not transfer automatically to behavior:

| Head | Frozen support | Residual recovery | Direct Fisher recovery | Suffix Fisher recovery |
|---|---|---:|---:|---:|
| H2 | query | 0.042% `[0.005, 0.083]` | **2.373%** `[1.618, 3.134]` | **2.373%** `[1.618, 3.133]` |
| H4 | source | **9.802%** `[8.894, 10.609]` | -19.985% `[-31.011, -9.886]` | -27.938% `[-39.765, -17.100]` |
| H8 | mixed | **9.680%** `[9.202, 10.106]` | -26.972% `[-41.338, -13.856]` | -29.847% `[-44.023, -16.550]` |

H2 is the only individual head whose unadjusted direct and suffix Fisher
intervals are wholly positive. Per-head intervals are descriptive and are not
multiplicity-corrected.

![Residual versus Fisher recovery by head](figs/context_program_residual_vs_fisher.png)

![All arms by head](figs/context_program_causal_per_head.png)

The sparse support captures `27.445%` of direct Fisher energy on average, but
the context program's selected-coordinate RMSE is `0.8138`; its nonzero sign
accuracy is `85.09%`. Amplitude error is therefore one bottleneck, but not the
only one. Even exact amplitudes on the same support recover just `6.918%` of
residual L2, and their direct Fisher interval includes zero; one valid block is
strongly negative. The selected-token basis and its minimum-norm lift can
create harmful off-support effects and must be improved or causally
regularized alongside amplitude prediction.

## Validity and provenance

- Scientific endpoint: `CAUSAL_DEVELOPMENT_COMPLETE`; `validity_passed=true`.
- Immutable source commit: `335de3b82a7a84f574309141ffa78d46fb05a111`.
- Analysis fingerprint: `8b155e5acf2ae9a058327c19ce77095142a8105a2d77e62a9e7b4393233c1f56`.
- Program SHA-256: `437f2eec85f94f704e51896cc8dc074098dfbe31cbcfb0d0d1ce07c90f88d69d`.
- Manifest SHA-256: `033adcc909c3232500a46e644c0930d3cf29e64df2948aacfaab6318bac676ea`.
- All 276 manifest-pinned scalar/checkpoint files were independently rehashed;
  the on-volume inventory matched exactly.
- Predictions were reloaded from the global freeze; target captures before the
  freeze were zero; final probabilities never entered a predictor.
- TF32 was disabled. Maximum observed raw-basis condition was `22.636` and the
  maximum realized intervention-shift relative error was `5.46e-8`.
- Run time was 60.9 seconds on one NVIDIA H200.

This directory mirrors all top-level scalar/CSV outputs (about 13 MiB), the
complete source manifest, and the plots. The 905 MiB hash-pinned tensor
checkpoints remain in the full experiment artifact at
`artifacts/ov/gpt2_l10_context_program_causal_20260814_001` on the research
volume. `figs/plot_manifest.json` binds every figure to the completed result
and plotting source.

## Research decision

Do not open the untouched-final partition yet. The program has passed a useful
internal-generalization check but has not passed an absolute causal-fidelity
gate. The next development experiment should keep the same leakage-safe
context inputs, replace residual-L2-only model selection with a
Jacobian/Fisher-aligned target or loss on the existing fit/selection blocks,
and explicitly control the decoder's off-support effect. Only after that
method is frozen and passes development validation should the final 64 blocks
be opened once.
