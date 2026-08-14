# GPT-2 layer-10 centered-basis conditioning diagnostic

This post-failure diagnostic explains why the first context-program fit did
not produce a valid selection endpoint. The acquisition itself completed, but
the probability-centered 20-row decoder basis violated its predeclared
condition-number gate. This result is a development diagnostic: it is not a
learned-program, causal, or held-out-final result.

The centered basis for a support was
`W_U[support_token_ids] - E_query[W_U]`. When the query logit-lens distribution
places almost all of its mass on the selected query top 20, its expectation is
almost a weighted combination of those same rows. The centered rows then have
an almost-zero weighted sum. That creates a near affine dependency even though
the matrix can remain algebraically full rank.

## Data and endpoint

- Model: `openai-community/gpt2`, layer 10, queries 31 and 47.
- Fit acquisition: 512 disjoint 64-token WikiText blocks, 12,288 edge cases.
- Selection acquisition: 64 separate blocks, 1,536 edge cases.
- Diagnostic scale: 41,472 bases and 373,248 decoder-method rows.
- Inputs verified: all 1,152 allowed/target tensors, 229,562,368 bytes total.
- Forbidden data opened: zero causal-development, untouched-final, or reserve
  blocks.
- Endpoint: `POST_FAILURE_BASIS_CONDITIONING_DIAGNOSTIC_COMPLETE`.

## Result

All 41,472 centered bases had rank 20 at the production relative tolerance of
`1e-12`, but 290 (`0.699%`) exceeded the condition gate of `1e8`. The overall
median condition was `51.61`; its 95th percentile was `6.59e4`, its 99th
percentile was `4.35e7`, and its maximum was `1.50e11`. The tail—not the median
case—made exact decoding unsafe.

| Acquisition role and support | Bases | Gate failures | Median condition | 99th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| Fit · query | 12,288 | 228 (`1.86%`) | `430.35` | `6.76e8` | `1.14e11` |
| Fit · source | 12,288 | 0 | `12.02` | `847.94` | `1.44e7` |
| Fit · mixed | 12,288 | 0 | `134.66` | `4.83e5` | `7.49e7` |
| Selection · query | 1,536 | 48 (`3.12%`) | `787.56` | `6.56e9` | `1.50e11` |
| Selection · source | 1,536 | 1 (`0.07%`) | `11.76` | `1.22e4` | `3.61e8` |
| Selection · mixed | 1,536 | 13 (`0.85%`) | `187.51` | `3.01e6` | `3.61e8` |

![Centered-basis conditioning and decoder tradeoff](figs/centered_basis_conditioning_diagnostic.png)

The exact pseudoinverse had a 95th-percentile operator gain of `6,479.59` and
a worst observed gain of `1.27e10`. Spectral ridge at relative scale `1e-4`
reduced these to `307.26` and `789.55`, while retaining `5.0879%` mean oracle
unit-write energy recovery versus `5.1251%` for the exact decoder (`99.28%` of
the oracle value). This shows that regularization can control the numerical
tail, but it introduces a decoder bias and does not repair the centered
coordinates themselves. These oracle calculations use the true OV write and
must not be interpreted as learned-program performance.

The subsequent [development fit](../../gpt2_l10_context_program_fit/development_fit_v2/README.md)
therefore used raw selected unembedding rows. That representation keeps each
coordinate as a direct token-logit projection and reported a selection-set
maximum condition of `23.385` and maximum pseudoinverse gain of `2.154`, while
retaining essentially the same basis-specific oracle capture. This diagnostic
supports that engineering choice; it does not add evidence to the program's
causal claim.

## Integrity and archive policy

The diagnostic analysis fingerprint is
`326d72408a6ca9d35504e0c6b15f5d4e907f4630b77d8e34fb691174f30eef51`.
It consumed the failed acquisition from immutable source commit
`bb03d2be658c82f1fd0adb7f3a582c7044f1301b`. The analysis source hash was
`378f9d89866dd387ee5c0f5eb98a90a3382c782341927971c8dabeeccd0660a0`;
the completed manifest hash is
`ed85827f9cb95db2ace64dafe832704747f18c6ef9383e990e066f9cb2bca8da`;
and the summary hash is
`b49ea4a32e86b4e705fede574884e9c50290825c70901b4025171addc89bd03b`.

The repository archives the two aggregate CSVs, diagnostic configuration,
summary, complete manifest, and the 1,152-row input hash audit. It deliberately
omits `basis_condition_rows.csv` (12.7 MiB, SHA-256 `b8242b3f...`) and
`decoder_comparison_rows.csv` (130.0 MiB, SHA-256 `8df0f590...`). Their full
hashes remain in `manifest.json`, and the row-level files remain on the
experiment volume. `figs/plot_manifest.json` binds the rendered figure to all
six compact inputs and records the plotting-script hash.
