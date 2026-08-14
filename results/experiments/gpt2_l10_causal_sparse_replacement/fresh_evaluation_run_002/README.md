# Fresh evaluation run 002: confirmed causal compression

Status: **valid preregistered endpoint pass**.

Kubernetes Job `ov-gpt2-l10-causal-replacement-20260814-002` ran once on one
NVIDIA H200 from immutable source commit
`7398e535ddf44dd45a713b73765ac334caf03159`. The hash-frozen seven-arm
protocol had SHA-256
`da39dda5c982e63b1f4da102a046679f65b9ab62baa0e4a3a31046f45eb14b05`.
The sealed corpus manifest had SHA-256
`27673ad805a231f7bb9b85c1525abd3a0fce1f81cd81799d4ff92f956d7ef0e4`.

The terminal endpoint was
`L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS`: all seven primary gates and every
numerical-validity gate passed.

## Data and estimand

The analysis used 32 independently selected 64-token blocks: 2,048 tokens,
1,536 selected layer-10 edge cases, 7,680 program/control rows, and 192 finite
forward chunks. Eight sealed technical reserves were not used. The blocks
came from the pinned first WikiText-103 raw train shard and were selected
before any model outcome was opened. They had zero heading or contiguous
16-token overlap with 104 prior experiment blocks or 100 generic prompts,
zero pairwise 16-token overlap, and no duplicate selected article heading.

For each q31/q47 maximum-attention and maximum-edge-norm edge, the candidate
selects 20 token rows using the frozen probability-plus-direct-DLA rule. An
FP64 QR lift reconstructs the minimum-residual-norm vector that exactly
matches the natural edge's selected probability-centered tied-unembedding
coordinates. The full finite replacement is applied at the layer-10 attention
`c_proj` output. Prompt blocks, not the 1,536 nested edge cases, are the
independent units.

## Primary results

Intervals use one shared 20,000-draw paired block bootstrap. The one-sided
lower bound is the preregistered acceptance quantity; the two-sided interval
is included for reporting.

| Gate | Estimate | One-sided 95% lower | Two-sided 95% CI | Result |
|---|---:|---:|---:|---|
| Direct Fisher recovery | 0.3326 | 0.2204 | [0.1980, 0.4568] | Pass |
| Direct KL recovery | 0.3227 | 0.2088 | [0.1859, 0.4499] | Pass |
| Suffix Fisher recovery | 0.3111 | 0.1924 | [0.1669, 0.4425] | Pass |
| Candidate − probability support | +0.0312 | +0.0158 | [+0.0131, +0.0523] | Pass |
| Candidate − adjacent-head support | +0.0473 | +0.0256 | [+0.0217, +0.0755] | Pass |
| Candidate − equal magnitudes | +0.6490 | +0.5246 | [+0.5003, +0.8012] | Pass |
| Candidate − adjacent-head signs | +1.1256 | +0.9201 | [+0.8823, +1.3836] | Pass |

The first two support contrasts were positive in 21/32 blocks. The
equal-magnitude and wrong-sign contrasts were positive in 31/32 blocks each.

The absolute recovery effects were positive on 28/32 blocks. One block
(`causal2_05`) was a shared lower-tail observation (direct Fisher `-0.9070`,
direct KL `-0.7651`, suffix Fisher `-0.8831`) but passed every numerical gate
and was retained. Leave-one-block-out point estimates remained above every
frozen point threshold. The probability-support advantage is the least robust
descriptively: removing its two largest positive blocks post hoc lowers its
mean from `0.0312` to `0.0196`. This does not replace the preregistered paired
bootstrap pass, but it appropriately limits the strength of the support-rule
claim.

The candidate's direct Fisher recovery was `0.3326`, versus `0.3014` for
probability support and `0.2853` for adjacent-head support. The two
residual-L2-norm-matched controls failed strongly: correct signs with equal
magnitudes scored `-0.3164`, and the candidate magnitude profile with
adjacent-head signs scored `-0.7930`. Negative recovery means the finite
replacement was worse than zero ablation under this estimand.

The 20-token reconstruction retained only `0.1236` of residual-vector L2
energy while its coordinates captured `0.6344` of direct Fisher support and
had `0.8791` Fisher-weighted sign correctness. Thus the particular
non-uniform signed amplitude attached to each selected token matters; support,
signs, or total intervention norm alone do not explain the effect.

## Numerical and artifact validity

The largest basis condition number was `87,131.57`, below the `1e8` gate.
Maximum selected-value error was `1.51e-12`, projection-idempotence error
`7.44e-16`, control-norm error `3.20e-16`, control-profile error `1.40e-12`,
and minimum intended control-sign agreement `1.0`. Maximum scale-aware
realized-shift error was `7.01e-8`; same-batch natural disagreement was
exactly zero. The archived single-sequence natural comparison had maximum
relative-L2 error `3.28e-6`, cosine `0.9999999999952`, and absolute error
`0.0023041`, below the deliberately gross `0.01` cap.

Core runtime was 46.69 seconds and peak allocated GPU memory was 1.80 GiB.
All nine hashed top-level outputs and the exact 96-checkpoint inventory (32
acquisition plus 64 intervention checkpoints) were independently rehashed
without a mismatch. The large checkpoints remain in the hash-bound PVC
artifact; this repository contains the complete scalar, row-level, audit, and
manifest outputs.

## Claim boundary

This confirms a useful interpretable **basis and output format** for selected
late GPT-2 OV edges: a sparse list of 20 `(token_id, signed_amplitude)` pairs
can preserve about one third of the finite downstream effect using about one
eighth of the edge's residual energy. It does not yet synthesize those values
from text. The candidate reads the natural probability vector and the natural
edge coordinates, so it is an activation-conditional compression ceiling,
not an autonomous Python OV program, whole-head replacement, generation
result, QK+OV composition, early-layer result, or cross-model result.

The frozen stopping rule now terminates this k=20 centered-token-basis branch.
These 32 primary blocks must not be used for tuning or another confirmation.
