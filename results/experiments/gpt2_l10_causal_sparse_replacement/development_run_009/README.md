# Development run 009: norm-matched magnitude and direction controls

Status: **valid exploratory development result; not confirmation**.

Kubernetes Job `ov-gpt2-l10-causal-dev-20260814-009` ran on one NVIDIA H200
from source commit `4f315c15d2a5908ed8454a5d85a4a2cb8c868134`. It reused the
same 32 prior development blocks (2,048 tokens and 1,536 edge cases), produced
7,680 program/control rows, completed in 47.39 seconds, and had zero pod
restarts. Primary acceptance was deliberately not evaluated.

This run repaired the previously confounded controls by matching each
control reconstruction's residual L2 norm to the candidate. The sign-only arm
keeps candidate support and candidate signs but gives every selected
coordinate equal magnitude. The wrong-sign arm keeps candidate support and
the candidate absolute selected profile but substitutes cyclic
adjacent-head signs. Both preserve the candidate residual-energy fraction
`0.12910`.

| Arm | Direct Fisher recovery | Two-sided 95% CI |
|---|---:|---:|
| Candidate amplitudes and signs | 0.3494 | [0.2800, 0.4207] |
| Correct signs, equal magnitudes | -0.2566 | [-0.3875, -0.1294] |
| Adjacent-head signs | -0.6496 | [-0.8475, -0.4763] |

Candidate-minus-sign-only recovery was `+0.6060` (one-sided lower `+0.5142`,
31/32 blocks positive). Candidate-minus-wrong-sign recovery was `+0.9990`
(lower `+0.8507`, 31/32 positive). Negative recovery means the replacement
was worse than zero ablation under the Fisher-error estimand.

The repaired numerical audits passed: maximum control norm error was
`3.87e-16`, maximum selected-profile error `4.13e-13`, minimum intended-sign
agreement `1.0`, and maximum scale-aware realized-shift error `5.12e-8`.

This strengthens the development interpretation: neither token support plus
signs alone nor token support plus magnitudes with the wrong directions is
sufficient. The particular signed amplitudes are doing causal work. It does
not repair the already exposed fresh confirmation, and it cannot justify a
rerun on those blocks.

The runner wrote 64 regenerable tensor checkpoints totaling 860,329,472
bytes. In accordance with the retention policy, they were deleted from the
PVC artifact after completion and never retained in this repository result.
Scalar metrics and audits remain complete.
`source_manifest_before_retention_cleanup.json` preserves the deleted
filenames and hashes; `manifest.json` describes the compact retained artifact.
The deleted tensors can be recovered only by rerunning the immutable
development source.
