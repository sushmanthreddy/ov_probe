# GPT-2 layer-10 causal sparse-token-basis experiment

## Outcome

The terminal endpoint is
**`L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS`**.

On 32 sealed second-generation blocks, a 20-token
probability-centered tied-unembedding basis recovered about one third of the
finite causal effect of selected GPT-2-small layer-10 OV edges while retaining
only about one eighth of their residual-vector energy. All seven frozen
primary gates and all numerical-validity gates passed.

![Fresh primary gates](figs/causal_confirmatory_primary_gates.png)

## What the experiment does

For every layer-10 head at query positions 31 and 47, two natural attention
edges are selected: the maximum-attention edge and maximum-edge-norm edge. For
a natural edge `e`, the program selects 20 tokens by

```python
score = log(p_token) + beta * log(abs(centered_direct_ov_logit) + 1e-12)
```

where `beta=0.5` and `1.0` for the two edge definitions. If `B` contains the
selected probability-centered tied-unembedding rows, an FP64 thin-QR lift
constructs the minimum-norm residual vector matching those 20 coordinates:

```python
Q, R = qr(B.T)
e_hat = Q @ solve(R.T, B @ e)
```

The full finite replacement is applied at the actual causal site:

```python
c_proj_output[:, q, :] += e_hat - e
```

This tests whether a small word-shaped coordinate system is causally
sufficient for these edge writes. It remains activation-conditional because
it reads the natural `p` and `B @ e`. It is a target-format and compression
result, not an autonomous text-to-OV program.

## Experimental sequence and data

| Phase | Independent blocks | Tokens | Edge cases | Program/control rows | Status |
|---|---:|---:|---:|---:|---|
| Development run 003 | 32 | 2,048 | 1,536 | 6,144 | Initial gate setting |
| Development run 009 | 32 reused | 2,048 | 1,536 | 7,680 | Norm-matched control refinement |
| First-generation fresh run 001 | 32 requested; 11 intervened | 2,048 requested | 528 intervened | 2,112 computed | Numerical abort; no scientific aggregate |
| Second-generation fresh run 002 | 32 | 2,048 | 1,536 | 7,680 | **Final pass** |
| Second-generation reserves | 8 | 512 | — | — | Sealed and unused |

Run 001 exposed its original validation-split primaries before failing a
batch-versus-single absolute float32 identity check. Those blocks were never
reused. Run 002 instead used a new deterministic 32+8 sample from the pinned
first WikiText train shard. Its selector checked 104 prior blocks and all 100
generic prompts and found zero selected heading overlap, zero prior/generic
16-token overlap, and zero pairwise 16-token overlap among the new blocks.

## Final fresh results

All intervals use one shared 20,000-draw paired block bootstrap with the 32
prompt blocks as independent units.

| Primary gate | Estimate | One-sided 95% lower | Two-sided 95% CI | Positive blocks |
|---|---:|---:|---:|---:|
| Direct Fisher recovery | 0.3326 | 0.2204 | [0.1980, 0.4568] | — |
| Direct KL recovery | 0.3227 | 0.2088 | [0.1859, 0.4499] | — |
| Suffix Fisher recovery | 0.3111 | 0.1924 | [0.1669, 0.4425] | — |
| Candidate − probability support | +0.0312 | +0.0158 | [+0.0131, +0.0523] | 21/32 |
| Candidate − adjacent-head support | +0.0473 | +0.0256 | [+0.0217, +0.0755] | 21/32 |
| Candidate − equal magnitudes | +0.6490 | +0.5246 | [+0.5003, +0.8012] | 31/32 |
| Candidate − adjacent-head signs | +1.1256 | +0.9201 | [+0.8823, +1.3836] | 31/32 |

The candidate retained residual-L2 energy fraction `0.1236` (95% CI
`[0.1091,0.1395]`), captured `0.6344` of direct Fisher support
(`[0.5738,0.6977]`), and reached `0.8791` selected-sign correctness
(`[0.8226,0.9204]`). Its direct Fisher recovery was `0.3326`, versus `0.3014`
for probability support and `0.2853` for adjacent-head support.

Recovery was positive on 28/32 blocks. The retained lower-tail block
`causal2_05` scored `-0.9070` direct Fisher recovery but passed all numerical
checks; no exclusion was made. Every leave-one-block-out point estimate still
clears its corresponding frozen point gate. The probability-support contrast
is the most top-tail-sensitive secondary result: deleting its two largest
positive blocks post hoc would reduce its mean to `0.0196`, just below the
`0.02` point threshold. The frozen all-block bootstrap result remains the
primary analysis.

The norm-matched controls identify what the representation must preserve.
Candidate support and correct signs with equal magnitudes achieved `-0.3164`
recovery; the candidate magnitude profile with adjacent-head signs achieved
`-0.7930`. Since all three reconstructions have the same residual norm,
neither total energy, token labels plus signs, nor token labels plus unsigned
magnitudes explains the result. The non-uniform signed amplitude profile does
causal work.

![Fresh intervention arms](figs/causal_confirmatory_arm_comparison.png)

The fresh absolute estimates closely reproduce the development values, with
overlapping uncertainty intervals and no parameter update between samples.

![Development versus fresh confirmation](figs/causal_development_confirmation_stability.png)

## Numerical validity and provenance

Final Job `ov-gpt2-l10-causal-replacement-20260814-002` ran once on an NVIDIA
H200 from source commit `7398e535ddf44dd45a713b73765ac334caf03159`.
Core runtime was 46.69 seconds and peak allocated memory was 1.80 GiB. The
protocol SHA-256 was
`da39dda5c982e63b1f4da102a046679f65b9ab62baa0e4a3a31046f45eb14b05`;
the sealed corpus SHA-256 was
`27673ad805a231f7bb9b85c1525abd3a0fce1f81cd81799d4ff92f956d7ef0e4`.

Maximum basis condition number was `87,131.57`; maximum control norm error
`3.20e-16`; maximum selected-profile error `1.40e-12`; minimum intended-sign
agreement `1.0`; and maximum scale-aware realized-shift error `7.01e-8`.
The same-batch natural arm was exact. All nine output hashes and all 96 raw
checkpoint hashes were independently verified, with the exact inventory of
32 acquisition and 64 intervention files present.

The earlier run 001 remains a genuine technical abort, not a negative
scientific result. It failed only the old absolute no-op cap (`0.00146484`
observed versus `0.001`) while relative error and cosine passed. The repaired
protocol was developed before selecting the second-generation corpus: it uses
same-batch equality as the strict no-op identity, retains relative/cosine
batch-versus-single gates, and treats `0.01` only as a gross absolute cap.

## What this means for the OV project

The experiment supplies a concrete, causally validated OV output format:

```python
[(token_id_1, signed_amplitude_1), ..., (token_id_20, signed_amplitude_20)]
```

For the selected late GPT-2 edge estimand, that format captures substantial
downstream behavior and is more faithful than plausible-token, neighboring
support, equal-magnitude, or wrong-direction controls. This directly supports
grounding OV synthesis in a sparse probability-centered lexical basis.

The remaining open problem is prediction. The current encoder sees the
natural activation and therefore does not translate text alone into those 20
signed amplitudes. It also covers selected edges rather than every edge or a
whole head. Consequently this is not full attention-head characterization,
QK+OV composition, generation faithfulness, an early-layer solution, or a
cross-model result.

The frozen stopping rule terminates this k=20 basis-validation branch. Any
next branch should predict or discretize signed amplitudes from context without
reading the target edge and must use new data; these 32 primary blocks cannot
be used for tuning.

## Artifacts

- `fresh_evaluation_run_002/`: complete final scalar, row-level, audit, config,
  summary, and hash-manifest outputs.
- `development_run_009/`: canonical exploratory norm-matched development
  result.
- `fresh_evaluation_failed_run_001/`: compact first-generation numerical-abort
  record.
- `figs/`: development, abort-diagnostic, and final confirmation figures.
- `PREREGISTRATION.md`: historical first-generation human-readable protocol.
- `../../../data/gpt2_l10_causal_sparse_replacement_protocol.json`: terminal
  second-generation machine protocol.
