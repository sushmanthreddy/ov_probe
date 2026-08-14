# Workstream B findings

This file is append-only. Add dated entries at the end; do not rewrite earlier
observations or interpretations when later evidence changes the conclusion.

## [2026-08-10] The authoritative source has a broader deliverable than the local run brief

### OBSERVED

The authoritative SPAR project page was fetched on 2026-08-10 UTC. Its
Expected Outcomes section says: “This project is expected to deliver (i) a
program synthesis–based method that fully characterizes an attention head,
covering both its QK and OV circuits”. Source:
https://sparai.org/projects/f26/reczIQbtiiK3dRBZs/ (line 43 in the fetched
page).

The local standing brief lists the same method and the cross-model account as
eventual outcomes, then says: “Neither is achievable in this run. They set
direction, not scope.” It also instructs Workstream B: “Empirical
characterization, not solving. Do not propose a final answer.” These are lines
137-144 and 315-322 of the pasted brief supplied for this run. Lines 44-48 of
that same brief say: “Where this file and the source brief disagree, the source
brief wins”.

### INTERPRETATION

Inference, high confidence: the local run brief narrows the expected SPAR
deliverable. Empirical characterization is a useful milestone, but it cannot
by itself be reported as satisfying the authoritative outcome of a synthesized
method covering QK and OV. This inference would be falsified by an explicit
clarification from the project owner that SPAR's Expected Outcomes are
long-horizon context and intentionally out of scope for this run despite the
local source-precedence rule.

### OPEN QUESTIONS

Does the project owner want this run to stop after mapping candidate OV bases,
or should later work in this run proceed from characterization to an actual
program target and synthesis method?

### CROSS-REF

This scope discrepancy affects both workstreams. Workstream A should preserve
the distinction between a pipeline-characterization milestone and the full
QK+OV expected outcome in its own findings log.

## [2026-08-10] Environment preflight exposes no GPU and has safe disk headroom

### OBSERVED

The preflight ran on 2026-08-10 UTC without loading model weights or calling an
API. `nvidia-smi` was unavailable and no `/dev/nvidia*` device nodes were
present. The 50 GB workspace volume reported 3.6 GB used and 47 GB available
(8% used). The 150 GB data volume at
`/home/jovyan/susmered-datavol-1` reported 34 GB used and 117 GB available
(23% used).

The Workstream B data root,
`/home/jovyan/susmered-datavol-1/attention-head-program-synthesis`, was
writable and occupied 32 KB before cache-directory initialization. The private
credential file `/home/jovyan/.config/llm/env` was readable with mode `0600`;
its contents and values were not printed or inspected. `scripts/session_env.sh`
loads that file with output suppressed and overrides Hugging Face,
Transformers, Torch, pip, uv, XDG, Triton, Numba, and PyTorch kernel cache
locations to the data root. Bash syntax checking succeeded, and an isolated
subshell confirmed that every declared cache variable resolves beneath that
root.

### INTERPRETATION

Inference, high confidence: setup and source inspection can proceed, but the
planned GPT-2 lens sweeps are blocked in this pod until a GPU is exposed. Disk
usage is well below the brief's 80% cleanup threshold, and the cache routing is
appropriate for the current volume layout. The GPU conclusion would be
falsified by a later preflight showing NVIDIA device nodes and a successful GPU
query.

### OPEN QUESTIONS

Is the missing H200 a transient scheduling/configuration issue, and what event
should trigger a repeated preflight?

### CROSS-REF

The missing GPU and shared data-volume cache root also constrain Workstream A;
its owner should repeat the device preflight before launching a baseline run.

## [2026-08-10] Jacobian Lens exposes residual-block outputs, not per-head OV contributions

### OBSERVED

The `external/jacobian-lens` submodule is pinned to commit
`581d398613e5602a5af361e1c34d3a92ea82ba8e`. At that commit,
`jlens/protocol.py` defines `LensModel.layers` as a sequence of residual blocks.
`jlens/hooks.py` registers forward hooks on those blocks and stores each block's
tensor output (or tuple element zero). `JacobianLens.apply` in `jlens/lens.py`
records `model.layers`, selects `[sequence, d_model]` residuals, transports them
through the fitted Jacobian, and unembeds them. The GPT-2 adapter in
`jlens/hf.py` maps `transformer.h` as the layer sequence; it does not define an
attention-head output interface.

### INTERPRETATION

Inference, high confidence: the pinned public API is a whole-residual-block
lens and cannot directly measure a single head's OV contribution. Per-head OV
attribution therefore requires a deliberate adapter or extension and must be
validated against the upstream block-level computation rather than inserted as
an undocumented hook. This would be falsified by a documented public entry
point at the pinned commit that targets a head contribution while retaining the
Jacobian transport semantics.

### OPEN QUESTIONS

What is the smallest upstream-compatible extension that accepts a per-head
post-`W_O` contribution, and which numerical equivalence tests can establish
that its transport matches the block-level lens where the two should agree?

## [2026-08-10] InversionView has a per-head hook route but no reusable decoder release

### OBSERVED

The `external/InversionView` submodule is pinned to commit
`14d3d374e0c2f5978f1ca9f83dec025c3627f3bf`. At that commit,
`decoder/utils.py::retrieve_act` parses activation names of the form
`blocks.L.attn.hook_result.H` and returns
`cache[blocks.L.attn.hook_result][:, :, H]`. `add_necessary_hooks` enables
`use_attn_result` on the selected TransformerLens attention block and caches
the result and pattern. `decoder/train.py` enumerates every GPT-2-small head in
this form for the IOI task.

The pinned tree contains no `LICENSE` or `COPYING` file. Its only committed
checkpoint directories are
`training_outputs/addition_fixed/checkpoint-59350` and
`training_outputs/counting/checkpoint-914100`; the README identifies these as
checkpoints of the probed counting/addition models. No trained inversion
decoder checkpoint for IOI, factual recall, or a generic GPT-2 readout was
found. `decoder/run.sh` instead provides commands that train those decoders.

### INTERPRETATION

Inference, high confidence: TransformerLens `hook_result` is the most concrete
upstream route found so far for obtaining a per-head, post-output-projection
vector suitable for Workstream B experiments. InversionView is not directly
reusable as a pretrained readout: decoder training is required, and copying or
modifying its implementation should remain on hold until the absent license is
clarified. The checkpoint conclusion would be falsified by an official decoder
release outside the pinned tree; the licensing conclusion would be falsified
by an author-provided license covering this commit.

### OPEN QUESTIONS

Will the authors provide an explicit license and trained GPT-2 inversion
decoder checkpoints? How much training data and compute are required to
reproduce the IOI or factual decoder before applying it to OV-basis tests?

## [2026-08-10] Upstream committed a credential-shaped fallback

### OBSERVED

`code/plot_random_baseline_figures.py` at the shared upstream commit
`df92224956643dbdfc430d418a869033de50af6b` contained a hard-coded Hugging Face
token-shaped fallback for `HF_TOKEN`. The value is not reproduced here. The
line was replaced on branch `ov` with environment-only credential handling.

A current-tree scan covered tracked and non-ignored files for Hugging Face,
GitHub, OpenAI/Anthropic, and AWS access-key shapes. It reported zero matches
after the replacement. The value remains in public upstream history, which
this worktree does not control.

### INTERPRETATION

Inference, high confidence: the upstream token must be treated as compromised,
whether or not it remains active. The upstream owner should revoke it and purge
it from public history. This would be falsified only by proof that it was a
deliberately invalid fixture; removal is still required by this project's
credential policy.

### OPEN QUESTIONS

This agent cannot inspect or change server-side token status and has no
authority to rewrite the public upstream repository.

## [2026-08-10] The source does not prescribe a sequential lens order

### OBSERVED

The authoritative SPAR brief presents logit lens and Jacobian lens together as
a starting point, then presents trained activation readout as complementary.
It does not prescribe a logit-lens-then-Jacobian-lens-then-trained-readout
execution order. The supplied standing brief adds that sequential order and
attributes it to Bau.

### INTERPRETATION

Inference, high confidence: the three candidates remain required, but their
exact experimental order is an operational choice from the supplied standing
brief, not a Bau-authored scientific claim. This would be falsified by another
authoritative Bau source explicitly specifying the sequence.

### OPEN QUESTIONS

No scientific blocker follows from the attribution correction; ordering may be
revised if dependency or validation needs make a different sequence more
informative.

## [2026-08-10] Static OV maps, head writes, and block Jacobians occupy different sites

### OBSERVED

Gurnee et al. (`arXiv:2607.15495`, Sections 4.3 and A.24.3) use two static
weight analyses for attention heads. Gain and label preservation apply a
head's `W_OV` map to populations of unit directions. The component analysis
composes the J-lens with Q/K/V/O weight matrices and ranks vocabulary tokens by
row norm. Neither construction includes an input-specific attention pattern or
token positions.

At pinned InversionView commit
`14d3d374e0c2f5978f1ca9f83dec025c3627f3bf`,
`decoder/utils.py::retrieve_act` selects
`blocks.L.attn.hook_result[:,:,H]`. The repository's intervention code records
the unsliced site as `[batch, position, head, d_model]` and patches a selected
head at a selected destination position. This vector is post-`W_O` but has
already summed values over source positions.

At pinned Jacobian-Lens commit
`581d398613e5602a5af361e1c34d3a92ea82ba8e`, the protocol and recorder hook
residual-block outputs. The GPT-2 adapter maps those blocks to `transformer.h`.
The resulting `[d_model,d_model]` Jacobian starts at block output, after the
same block's attention and MLP. No model or API call was made; the proposed
sites, shapes, target schema, and validation gates are recorded in
`GPT2_OV_PROBE_DESIGN.md`.

### INTERPRETATION

Inference, high confidence: the empirical OV target must retain both the
destination site and its source-edge decomposition. Paper-style static metrics
are useful head screens, while the pinned whole-block Jacobian is a baseline;
neither is a substitute for the context-conditioned head write. A
causal-site-correct J-lens extension must differentiate final residuals with
respect to `resid_mid`, where the post-`W_O` head vector is added, rather than
apply a post-block Jacobian to that vector. This would be falsified if runtime
identity tests locate `hook_result` at another additive site or show that the
pinned block hook is pre-MLP.

### OPEN QUESTIONS

Which compatible TransformerLens version should be pinned, what corpus should
fit the `resid_mid` Jacobian, and which fixed source/token caps preserve enough
causal effect for a tractable program target?

### CROSS-REF

Workstream A's source-position predictions should be evaluated both as an
oracle input to this OV target and end to end with the emitted signed lexical
labels; the two scores must not be merged.

## [2026-08-10] Public jlens omits the paper's sparse J-space decomposition

### OBSERVED

Section 2.3 of `arXiv:2607.15495` defines local J-space coordinates by solving
for a sparse nonnegative combination of J-lens vectors with gradient pursuit;
the paper typically uses no more than 25 vectors. A search of every Python,
Markdown, and notebook file at pinned public `jlens` commit
`581d398613e5602a5af361e1c34d3a92ea82ba8e` found no gradient-pursuit or sparse
decomposition implementation. The package's `apply` and visualization paths
instead expose full-vocabulary logits, ranks, and top-k displays.

### INTERPRETATION

Inference, high confidence: a capped top-k logit list is an operational lexical
target, not evidence that an activation has the paper's small sparse J-space
representation. Reports must name these outputs separately. This conclusion
would be falsified by locating an official pursuit implementation that is part
of the pinned package or an explicitly linked companion release.

### OPEN QUESTIONS

Is the paper's gradient-pursuit code available in a separate release, and if
not, what tests and controls are required before an independent implementation
can support sparse-occupancy claims?

## [2026-08-10] Standalone final normalization is not additive head attribution

### OBSERVED

At the pinned Jacobian-Lens commit, `HFLensModel.unembed` sends its supplied
residual through the model's final normalization and then the LM head. At the
pinned InversionView commit, `ioi/DLA.py` computes
`head_output @ unembed.W_U`; the adjacent standalone
`layer_norm(head_output)` line is commented out.

LayerNorm uses the mean and variance of the tensor it receives plus learned
affine parameters. Consequently, applying it to a head vector uses different
statistics from applying it to the full residual in which that head
participates.

### INTERPRETATION

Inference, high confidence: final-normalizing an isolated `hook_result` may be
used as a separately labeled semantic visualization, but it is not that
head's additive logit contribution. Faithfulness should use an actual
intervention or the final-readout derivative evaluated at the full contextual
residual. This would be falsified only if the final normalization were replaced
by a fixed linear map or the isolated vector happened to share the full
residual's normalization statistics in every evaluated context.

### OPEN QUESTIONS

How closely does the full-context final-norm tangent predict small
source-edge interventions, and at what ablation scale does its linear
approximation cease to be useful?

## [2026-08-10] OV dependencies are isolated from the QK Transformers stack

### OBSERVED

An OV-only `.venv` was created with platform PyTorch 2.5.1+cu124 and pinned
Jacobian-Lens commit
`581d398613e5602a5af361e1c34d3a92ea82ba8e` installed editable from the local
submodule. The direct environment versions are `jlens==0.1.0`,
`transformers==5.9.0`, `huggingface-hub==1.16.1`, `numpy==2.2.6`, and
`pytest==9.0.3`. Import and bootstrap checks passed. The venv uses 255 MB on
the workspace, while the shared pip cache remains on the data volume.

The shared shell exports `PIP_USER=true`; `scripts/session_env.sh` now
overrides it with `PIP_USER=false` and sets `PYTHONNOUSERSITE=1`. Package paths
resolve inside `/home/jovyan/ov_probe/.venv` or the platform system site, not
the QK venv or shared user site. PyTorch still reports no CUDA device. No model
weight, activation, dataset, API, or decoder checkpoint was loaded.

### INTERPRETATION

Inference, high confidence: CPU algebraic tests can now exercise the pinned
Jacobian-Lens implementation without contaminating QK's Transformers 4.x
runtime. This environment is not evidence that a real GPT-2 Jacobian fit is
feasible on CPU. The isolation conclusion would be falsified by a package-path
check resolving into another worktree or the shared user site.

### OPEN QUESTIONS

TransformerLens remains intentionally uninstalled until a version is selected
by hook-name and reconstruction-identity tests. A GPU-visible runtime is still
required before fitting a real GPT-2 lens or sweeping heads.

## [2026-08-10] Hugging Face GPT-2 `resid_mid` is the `ln_2` input

### OBSERVED

On a two-layer, two-head, width-16 randomly initialized Hugging Face GPT-2 in
float64 evaluation mode, the input to block 0 `ln_2` equaled the block input
plus `attn.c_proj` output with zero measured error. Reconstructed source-edge
writes summed to each head result with maximum absolute errors
`1.30e-18` and `8.67e-19`; the head sum plus shared projection bias equaled
the live projection output with maximum absolute error `1.73e-18`.

The Jacobian fitted at the `ln_2` input was exactly equal to the one fitted at
the evaluation-mode `c_proj` output. It differed from the post-block Jacobian
by relative L2 `0.19566` and cosine `0.98075`. For a central-difference
intervention of scale `1e-4`, the exact-site prediction had relative L2 error
`1.28e-7`, while the post-block-site prediction had relative L2 error
`0.19877`. The complete measurements and fixed random seed are in
`results/experiments/tiny_gpt2_ov_source_site.json`.

### INTERPRETATION

Inference, high confidence for Hugging Face GPT-2 plumbing: the input to
`transformer.h[l].ln_2` is the exact pre-MLP residual source at which the
attention write has been added. The `c_proj` output is an equivalent recording
site only when subsequent residual dropout is inactive. A block-output
Jacobian is a quantitatively mismatched transport map for that write. This
would be falsified by a live GPT-2 configuration in which the `ln_2` input does
not equal residual input plus the attention branch, or by a post-block map
matching exact-site interventions across independent seeds and prompts.

### OPEN QUESTIONS

How large is the exact-site versus post-block mismatch in pretrained
GPT-2-small, and how does it vary by layer, context, intervention scale, and
target position once a GPU-visible runtime permits corpus Jacobian fitting?

## [2026-08-10] An ambient residual-space null is invalid for a head write

### OBSERVED

The first pretrained GPT-2-small pilot compared post-`W_O` head results against
isotropic random vectors in all 768 residual dimensions. A single head result
instead lies in the row space of that head's `64 x 768` output matrix, of rank
at most 64. Norm matching did not repair this geometry mismatch because the
reported cosine, standardized-score, rank, participation-ratio, and token-set
metrics are scale invariant. The pilot artifacts are retained under
`results/experiments/gpt2_logit_lens_100/` as a failed-control record.

### INTERPRETATION

Inference, high confidence: the ambient isotropic comparison cannot identify a
layer onset or learned lexical structure. A valid coefficient null must pass
random 64-dimensional coefficients through the same head's `W_O`; context
alignment needs a separate position- or sentence-shuffle control. This
conclusion would be falsified if the empirical head-output covariance had full
ambient support or if a subspace-matched null reproduced the claimed gap.

### OPEN QUESTIONS

Does a covariance-matched coefficient null materially change the
same-`W_O` control, and does a fixed Haar rotation reveal additional
unembedding-axis anisotropy beyond the head-subspace effect?

## [2026-08-10] Fixed signed lexical signatures are detectable in every GPT-2-small layer

### OBSERVED

A pinned pretrained `openai-community/gpt2` raw logit-lens experiment projected
every post-`W_O` head result through the tied unembedding, centered vocabulary
scores, and retained top-10 promote and bottom-10 suppress token IDs. The run
used two evenly spaced interior next-token positions in each of 100 fixed
generic sentences: 200 positions and 28,800 observations across all 144 heads.
It completed on CPU in `64.28` seconds and retained no raw activation tensors.

Symmetric 50/50 sentence cross-fitting formed fixed signed dictionaries per
head. With 10 entries per sign, held-out mean signed stability was `0.22121` to
`0.56479` by layer, and same-layer head specificity was `0.21988` to `0.52937`.
A same-head `W_O`-subspace coefficient control had layer stability between
`-0.00233` and `0.00233`. Real within-layer dictionary retrieval accuracy was
`0.75042` to `0.96958`, versus `0.09042` to `0.20208` for the control and
chance `0.08333`. Every layer's specificity difference was positive under a
sentence-cluster sign-flip analysis after Holm correction at every evaluated
dictionary size (10, 20, and 50 entries per sign); the adjusted value
`0.005997` is the resolution induced by 2,000 randomization draws.

The vocabulary-coordinate participation ratio remained `12,133.87` to
`15,921.14` of 50,257, and the largest 20 centered coordinates contained only
`0.6695%` to `1.1061%` of score energy. Cross-fitted head/full-logit polarity
flipped on `7.04%` to `18.88%` of observations by layer. Artifacts, dictionaries,
and discrete target IDs are in
`results/experiments/gpt2_logit_lens_dictionary_sweep/`.

### INTERPRETATION

Inference, moderate confidence on this fixed corpus: GPT-2-small heads have
stable, polarity-specific vocabulary signatures that are not explained by
their `W_O` subspace alone. Because every layer qualifies, this experiment
localizes no onset; “already detectable at layer 0” is the supported statement.
The result is compatible with a context-free head-identity shortcut and does
not establish source-conditioned computation, causal faithfulness, a compact
program target, or the paper's sparse J-space representation. Those claims
would be supported only if held-out source/context conditioning and actual
interventions improve over the fixed dictionary; they would be weakened by
replication failure on a less templated corpus.

### OPEN QUESTIONS

Does conditioning on the observed attention-argmax source token improve signed
target prediction beyond the fixed head dictionary on held-out sentences? How
much of the signature survives a row-normalized unembedding, a Haar-rotated
vocabulary alignment control, and a broader natural-text corpus?

## [2026-08-11] Pretrained GPT-2 exact-site Jacobians pass matched interventions

### OBSERVED

Kubernetes Job `ov-gpt2-jacobian-20260811-001` completed on one NVIDIA H200
from immutable OV source commit `035fc43dc6e32422f84a96ea8fe16bb5d560a003`.
The Job duration was 43 seconds and the experiment runtime was 20.62 seconds.
It loaded the pinned GPT-2-small revision in float32 with TF32 disabled and fit
prompt-matched Jacobians from layers 0, 5, and 10 to block 11 on two fixed
prompts (22 and 24 tokens; 13 and 15 valid positions).

All live reconstruction gates passed. The exact `ln_2`-input residual equaled
`resid_pre + c_proj_output` with zero measured error. The worst maximum
absolute error was `5.72e-6` for both head-sum-plus-shared-bias reconstruction
and source-edge summation; source-edge relative L2 error was at most
`2.10e-7`.

The mean exact-site versus post-block Jacobian matrix cosine was `0.33442` at
layer 0, `0.91416` at layer 5, and `0.93079` at layer 10. Relative Frobenius
differences, measured against the exact-site matrices, were `0.95832`,
`0.46607`, and `0.39710`, respectively.

For estimator-matched central differences, a unit head-derived or edge-derived
direction was added uniformly at every valid source position and the block-11
output was averaged over the same valid target positions. At epsilon `0.01`,
the exact-site predictions had mean cosine `0.999996` and mean relative L2
error `0.002773`. The post-block baseline had mean cosine `0.61879` and mean
relative L2 error `0.87057`. The exact-site map had lower relative error in all
12 matched direction/prompt/layer cases. Measurements are in
`results/experiments/gpt2_jacobian_gpu_pilot/` and the canonical copy is under
the data-volume OV artifact directory.

### INTERPRETATION

Inference, high confidence for this estimator-matched setting: the pretrained
GPT-2 `resid_mid` Jacobian implementation is numerically correct, and applying
a post-block Jacobian directly to an attention write is a large causal-site
error. The particularly large layer-0 separation shows that the same-block MLP
cannot be ignored even though later-layer matrix cosines appear superficially
high. This conclusion would be falsified by independent prompt-matched runs in
which exact-site calibration fails or a correctly aligned post-block
intervention matches the attention-write insertion site.

This run does not test out-of-prompt generalization or literal single-position
head/source-edge ablations: its directions came from heads and edges, but each
direction was deliberately applied at every valid position to match the
Jacobian estimator's reduction. It therefore validates the lens plumbing, not
yet a reusable OV program basis.

### OPEN QUESTIONS

How well does a Jacobian averaged over disjoint fit prompts predict held-out
single-position whole-head and source-edge interventions? Does its transported
raw-unembedding target improve over both the raw logit lens and the post-block
baseline without relying on final-LayerNorm misattribution?

## [2026-08-11] Position averaging, not lens plumbing, limits early-layer single-edge transport

### OBSERVED

Kubernetes Job `ov-gpt2-jacobian-generalization-20260811-001` completed on one
NVIDIA H200 from immutable OV source commit
`42cd0b9c2e61ab30b68141cede01d82d057f7400`. The experiment took 74.79 seconds
inside a 99-second Job. It made 15 checkpointed float32 Jacobian fits with TF32
disabled: two disjoint fit blocks, two disjoint validation blocks, exact
`resid_mid` maps at layers 2, 6, and 10, a joint post-block baseline, and one
direct `c_proj` calibration. Each joined block was truncated to 64 tokens with
47 valid positions; single-position interventions used fixed valid positions
31 and 47.

All reconstruction and calibration gates passed. The layer-6 `c_proj`-output
and `ln_2`-input matrices were numerically identical. Across 24 held-out
uniform-direction checks, prompt-matched exact-site predictions had mean
cosine `0.9999997`, minimum cosine `0.9999956`, mean relative L2 `0.000473`,
and maximum relative L2 `0.003057`. The `epsilon=0.01` versus `0.05`
derivatives had maximum relative difference `0.003021`. The worst head-sum
and source-edge reconstruction errors were `7.63e-6` and `1.07e-6` maximum
absolute error.

The matrices themselves varied most in early layers. Train-versus-validation
matrix cosine was `0.68493` and `0.69200` at layer 2, `0.87187` and `0.84901`
at layer 6, and `0.97835` and `0.97404` at layer 10. Corresponding relative
Frobenius differences were `0.84832`--`0.87474`, `0.51415`--`0.58742`, and
`0.20730`--`0.23052`.

For 61 held-out whole-head or deduplicated source-edge components patched at a
single query position, the empirical outcome was the summed block-11 residual
change over all valid target positions. On local central derivatives, the
two-fit-block exact-site matrix achieved mean cosine `0.46442` and relative L2
`0.82455`; the prompt-matched position-averaged matrix achieved `0.58506` and
`0.74240`; the fit-block post-site baseline achieved `0.43448` and `0.85638`;
and identity achieved `0.27420` and `0.93773`. Prompt matching improved cosine
over the fit-block exact-site map in 55/61 paired cases and reduced error in
54/61. The fit-block exact-site map beat the post-site map in 44/61 cosine and
45/61 error comparisons.

The absolute result was strongly layer dependent. Mean central-derivative
cosine for fit-block versus prompt-matched exact-site maps was respectively
`0.14252` versus `0.30392` at layer 2, `0.49136` versus `0.62698` at layer 6,
and `0.80880` versus `0.86645` at layer 10. Quarter-removal outcomes, rescaled
to derivatives, had mean cosine `0.99324` with local derivatives and mean
relative L2 `0.05361`; full removals had `0.97357` and `0.15251`. Compact
artifacts are in
`results/experiments/gpt2_jacobian_generalization_gpu/`; checkpointed matrices
and raw intervention vectors remain in the canonical data-volume artifact.

### INTERPRETATION

Inference, high confidence for the measured reduction: the exact-site fitter
and intervention plumbing are correct. The near-perfect held-out uniform
calibration rules out a numerical or orientation error as the explanation for
weak single-position predictions. A single matrix averaged over source
positions and two fit contexts is not a faithful universal translator for
particular early-layer head writes or edges. Prompt matching recovers part of
the gap, while the steep layer trend and matrix drift show that both context
and source-position heterogeneity shrink toward the final GPT-2 blocks.

Inference, moderate confidence on this bounded sample: exact causal-site
alignment still matters after leaving the estimator-matched setting, but its
advantage over a post-block map is smaller than the error introduced by
position/context averaging. Layer 10 is a plausible reusable linear OV basis
candidate; layers 2 and 6 require conditioning or a richer basis. Similar
metrics for local derivatives, quarter removals, and full removals indicate
that average nonlinearity is not the primary failure, although the worst full
removal cases are substantially nonlinear.

This experiment uses only two fit and two validation blocks, selected high/low
heads, and two query positions. It does not establish a corpus-level onset,
semantic program target, sparse J-space decomposition, or final-logit
faithfulness. Position-averaged prompt maps are an upper reference, not a
per-position oracle.

### OPEN QUESTIONS

Does an exact source-position-conditioned Jacobian close the early-layer gap,
or is most of the remaining error prompt-specific? Can a small unsupervised
mixture of local Jacobians preserve the layer-10 result while covering early
layers? Does source-token conditioning improve the fixed raw-logit dictionary
on held-out sentences, and do either representation's signed lexical targets
survive actual downstream-logit interventions?

## [2026-08-11] Exact local Jacobians expose joint position and context dependence

### OBSERVED

Kubernetes Job `ov-gpt2-local-jacobian-20260811-001` completed on one NVIDIA
H200 from immutable OV source commit
`a7037e273bc46b99cb3882fc4f2a7c5cf498e4a0`. The experiment took 20.96 seconds
inside a 47-second Job. Two joint multi-source backward graphs retained exact
`ln_2`-input Jacobians at layers 2, 6, and 10 for positions 31 and 47 on both
held-out prompts. The same graphs also reconstructed the all-valid-position
mean matrices; all six reconstructed means were exactly equal to the cached
prompt-average maps.

The local oracle reused all 61 `epsilon=0.05` central-difference component
interventions from the held-out generalization run. An exact matrix from the
same prompt and source position passed every case gate, with median cosine
`0.999996`, median relative L2 `0.002805`, and 61/61 cases above cosine `0.95`
and below error `0.10`. Median relative L2 was `0.006044`, `0.001859`, and
`0.002880` at layers 2, 6, and 10, respectively.

Changing either local-map coordinate destroyed that match. The same-prompt
wrong-position map had median cosine `0.28812` and relative L2 `1.05363`; the
other-prompt same-position map had `0.24088` and `1.11577`; changing both had
`0.35946` and `1.06059`. The prompt-position-average map retained `0.57544`
and `0.83158`, while the two-fit-block average retained `0.45692` and
`0.89566`. The prompt average had lower error than the same-prompt wrong-local
map in 60/61 cases and lower error than the other-prompt same-local map in
60/61; the train average likewise beat the other-prompt same-local map in
60/61.

Local matrix geometry showed the same depth trend. Within-prompt position-31
versus position-47 matrix cosine was `0.06253` and `0.01685` at layer 2,
`0.22349` and `0.18181` at layer 6, and `0.79417` and `0.80472` at layer 10.
Across-prompt same-position cosine ranged from `0.04307` to `0.09605` at layer
2, `0.18362` to `0.28255` at layer 6, and `0.76678` to `0.78648` at layer 10.
Even at layer 10, mean component-level cosine was higher for the prompt-average
map (`0.86645`) than for a same-prompt wrong-position (`0.73372`) or
other-prompt same-position (`0.67087`) local map. Compact artifacts are in
`results/experiments/gpt2_local_jacobian_gpu/`; matrices and raw prediction
vectors remain in the canonical data-volume artifact.

### INTERPRETATION

Inference, high confidence for these prompts and positions: the causal effect
of a residual write is locally linear, but its exact downstream transport map
is jointly source-position- and context-dependent. The exact local oracle
removes essentially all error, so the moderate accuracy of averaged maps is
not caused by finite-difference nonlinearity, source-site mismatch, Jacobian
orientation, or the chosen head/edge directions.

Inference, moderate confidence: neither an absolute-position lookup nor a
prompt-independent local map is a reusable early-layer OV basis. Averaging is
acting as useful regularization: a broad prompt-average map is substantially
better than applying a sharply local but mismatched map. Position and prompt
mismatch are both large and are not cleanly separable with only two prompts.
The depth trend remains real—layer-10 local maps are much more mutually aligned
than layer-2 maps—but even there the position-average map is the stronger
mismatched predictor.

This reuses the prior run's two prompts and causal deltas rather than adding a
new corpus sample, and it makes no semantic or sparsity claim. The local oracle
is a diagnostic upper bound, not a deployable program basis: computing it
requires the same prompt and exact query whose effect is being explained.

### OPEN QUESTIONS

Can local maps be compressed into a small unsupervised mixture keyed by
activation or attention state, with held-out routing that beats the global
average? Is the local-map variation low-rank in a shared residual basis despite
low full-matrix cosine? Does a source-token-conditioned raw lexical target add
information beyond query identity and correlated wrong-head sources? For a
practical program target, should causal transport be restricted to late layers
while earlier layers use an explicitly context-conditioned representation?

## [2026-08-11] Attended-source conditioning adds a small lexical signal without a later-layer onset

### OBSERVED

Kubernetes Job `ov-gpt2-source-key-crossfit-20260811-001` completed on one
NVIDIA H200 from immutable OV source commit
`413d268150f111e376aabb799ab917ee94b2bfcb`. The successful resume phase took
347.89 experiment seconds inside a 374-second Job and reused the complete
attention checkpoint written by an earlier failed post-extraction attempt.
The five-fold protocol held out 20 of 100 sentences per fold and scored 28,800
head observations at two fixed interior position slots. It retained only
token IDs, attention argmax metadata, dictionaries, and aggregate scores.

The source-conditioned dictionary `C`, keyed by the observed attention-argmax
source token, beat the position-slot dictionary `P` on all 12 layer means under
the coherent sentence-permutation null (`p=0.001`, Holm `p=0.012`). Eight
layers passed the full preregistered gate: 0, 1, 2, 3, 4, 6, 8, and 9. Their
mean signed-overlap improvement was `0.01000` to `0.03063`, with held-out
conditional coverage from `0.33625` to `0.65708`; each also beat both a
query-token conditioning and the source token selected by head `(h+1) mod 12`
with positive sentence-bootstrap lower bounds. Layer 0 had the largest layer
effect (`0.03063`), so the experiment did not localize a later-layer onset.

Layers 5 and 7 failed because their advantage over the wrong-head-source
control was indistinguishable from zero. Layers 10 and 11 were below the
`0.01` effect threshold and also failed that source-specific control. At head
resolution, 22/144 heads passed the substantive, bootstrap, and within-layer
Holm gates. The largest effects were L0H8 (`0.12400` over `P`, `0.10175` over
the wrong-head-source control) and L3H2 (`0.05375` and `0.05100`). No head
passed model-wide Holm correction, but 999 null draws impose a minimum raw
`p=0.001` and therefore a minimum attainable 144-head Holm value of `0.144`.
Compact artifacts are in
`results/experiments/gpt2_source_key_crossfit/`; the 49 MB row-level metadata
and attention checkpoints remain only in the canonical data-volume artifact.

### INTERPRETATION

Inference, moderate confidence on this fixed corpus: the token selected by a
head's attention carries held-out information about that head's signed lexical
target beyond head identity, position slot, query token, and a correlated
wrong-head source. The absolute layer-average gain is small, and wrong-head
conditioning captures nearly all of it in several late layers. Source
conditioning therefore refines the fixed raw-logit dictionary but does not
replace it with a clean, source-specific or late-emerging OV basis.

The empty model-wide head list is statistically unresolved rather than a
negative head-level result: the null budget cannot attain the required
family-wise p-value. L0H8 and the other 21 within-layer candidates are useful
exploratory targets, not model-wide discoveries. This experiment still uses
the raw `J=I` lexical projection and attention argmax on one generic corpus;
it establishes neither causal downstream-logit faithfulness nor compact
learned decoding.

### OPEN QUESTIONS

Does a trained unsupervised readout recover held-out target variation beyond
the raw projection and source-key lookup? Do the strongest exploratory heads,
especially L0H8 and L3H2, retain their signed token targets under actual
downstream-logit interventions? Would at least 2,880 coherent permutation
draws, or a predeclared smaller head family, resolve head-level family-wise
claims?

## [2026-08-11] Early local-Jacobian variation has a shared low-rank component

### OBSERVED

A descriptive compression experiment reused the four exact local Jacobians at
the Cartesian product of two validation prompts and q31/q47 from the completed
position-local run. For each layer, common input and output eigenspaces were
fit jointly to all four `768 x 768` matrices. The reported energy is the
Frobenius energy retained after projecting every full map, or every map after
subtracting their mean, into the same rank-r input/output spaces.

At layer 2, a shared two-sided rank-16 space retained `69.44%` of full-map
energy and `71.33%` of local variation; rank 64 retained `87.57%` and
`88.85%`. At layer 6, rank 16 retained `47.90%` and `54.75%`, while rank 64
retained `68.16%` and `74.40%`. Layer 10 differed: its mean map accounted for
`84.09%` of total map energy, but common rank-16 spaces retained only `36.07%`
of full-map energy and `36.04%` of the smaller centered variation; rank 64
retained `45.28%` and `49.16%`. The mean-map fractions at layers 2 and 6 were
only `26.66%` and `38.52%`. Exact values and the source artifact hash are in
`results/experiments/gpt2_local_jacobian_low_rank/analysis_summary.json`.

### INTERPRETATION

Inference, moderate confidence as an in-sample geometry description: low
matrix cosine in early layers does not mean the variation is unstructured. A
rank-16 correction can represent most of the measured layer-2 variation and
roughly half at layer 6, supporting a context-routed low-rank correction around
a fixed map as a plausible trained readout. At layer 10, the global mean is
already dominant and the residual is less compressible, so routing capacity
should be spent primarily on earlier layers.

These bases were fitted and scored on the same four maps, making the result
descriptive rather than a held-out prediction. Four maps also bound the
observed context/position sample, and these matrices target summed block-11
residuals rather than summed final-LayerNorm residuals. The causal trained
readout must therefore refit on a larger prompt split and pass actual
held-out-intervention gates.

### OPEN QUESTIONS

Does the early shared variation subspace replicate across 12 training and 8
untouched test prompts? Can a router based only on unperturbed source-layer
context select useful corrections, or does the fixed average remain better
once routing is held out?

## [2026-08-11] A trained cosine router collapses toward the average causal map

### OBSERVED

Kubernetes Job `ov-gpt2-trained-local-j-mixture-20260811-001` completed on one
NVIDIA H200 from immutable source commit
`a7b2fab9d94c89e468f2ee02c39a2350cb40a687`. The fixed protocol used 12 train,
four validation, and eight untouched test prompt blocks; layers 2, 6, and 10;
q31/q47; and 36 natural whole-head or source-edge components per site. It fit
12 exact local-Jacobian experts per layer/query, selected the router without
labels on validation data, and evaluated central interventions at epsilons
`0.05` and `0.02`. The 596.09-second experiment retained 27,648 held-out
metric rows. The exact local oracle gate passed with median residual cosine
`0.999992` and relative L2 error `0.00509`.

The selected query-suffix cosine-softmax router at temperature 1 was nearly
uniform: its mean held-out entropy was `2.48399` versus `log(12)=2.48491`, or
11.99 effective experts, with mean maximum weight `0.08984`. Its residual
median cosine was `0.54121`, compared with `0.53827` for the uniform
train-query average; layer medians were `0.08659`, `0.42230`, and `0.85067`.
The router did not materially improve on the uniform average under paired
prompt-block inference.

Kubernetes Job `ov-gpt2-causal-logits-20260811-002` projected the same held-out
central differences through the tied, vocabulary-centered unembedding. All
55,296 residual reconstruction comparisons were exact. The logit local-oracle
gate passed with median cosine `0.999998` and relative L2 error `0.00199`.
Across components, the router's mean/median centered-logit cosine was
`0.40330`/`0.35893`, compared with `0.40100`/`0.35450` for the uniform average
and `0.26414`/`0.18169` for raw `J=I`. Its mean signed-top-10 overlap was
`0.12017`, versus `0.11930` for uniform. Router-minus-uniform improvements were
positive in all eight blocks for cosine (`+0.00230`, two-sided sign-flip
`p=0.0078125`) and normalized squared-error reduction (`+0.00769`,
`p=0.0078125`), but these effects were scientifically small. Across the 15
predeclared overall metrics and three context controls, no comparison survived
Holm correction; the smallest adjusted two-sided p-value was `0.11719`.

The empirical causal vocabulary target was itself dense. Its median
participation ratio was about 15,978 of 50,257 tokens, and the signed top 20
held only `0.629%` of centered-logit energy. The router's predicted signed set
captured `0.246%` of empirical energy, while the local oracle captured
`0.663%`. Compact artifacts and block-auditable inference are in
`results/experiments/gpt2_trained_local_j_mixture/`; the 376 MB checkpoints
remain in the canonical data-volume artifact.

### INTERPRETATION

Inference, moderate confidence on this fixed corpus: the current cosine router
is a no-go. It learned almost no prompt-specific expert selection and its tiny
paired advantage over an average map does not survive the confirmatory family.
The depth trend and near-perfect local oracle show that the causal target and
plumbing are valid; they do not rescue this context representation as a
reusable readout. Average local transport is substantially more causal than
raw `J=I`, especially late, but neither supplies an order-tens lexical program.

These are local central derivatives of suffix-summed final-LayerNorm outputs,
not generation effects or probability mass. The failure is specific to 12
cosine-routed prompt experts, two query positions, three layers, eight held-out
blocks, and GPT-2 small. It does not rule out learned low-rank corrections,
nonlinear routing, a semantic rather than vocabulary basis, or larger models.

### OPEN QUESTIONS

Does a router trained to predict the rank-16 early-layer correction outperform
the nearly uniform expert mixture? Are the dense Euclidean vocabulary effects
concentrated after weighting tokens by the model's baseline probability? Does
a non-vocabulary semantic basis yield a compact causal program target?

## [2026-08-11] Causal vocabulary effects are typically diffuse at each position

### OBSERVED

Kubernetes Job `ov-gpt2-position-causal-logits-20260811-002` completed on one
NVIDIA H200 from immutable analysis commit
`81612ec305b19f3698cb3654bd0672788c4af401`. It reused all eight held-out
blocks and 1,728 natural components without refitting a Jacobian or router,
reran the interventions, and retained each final-LayerNorm central derivative
at every position `t>=q`. The 62.08-second analysis produced 43,200 tied and
43,200 row-normalized position rows, 3,456 suffix-case rows, 21,600 retained
epsilon-stability rows, and 96 derivative checkpoints. The GPU-summed
reconstruction error was exactly zero. Every overall, layer, and query
block-median epsilon gate passed; the worst cosine was `0.995855` against a
`0.99` threshold and the largest top-20 energy difference was below
`0.00007` against `0.002`.

The preregistered result was `DIFFUSE_PER_POSITION` for every layer and query
under the tied unembedding. The equal-block mean of block medians for
positionwise top-20 energy was `0.646%` (95% block-bootstrap CI
`0.640%`--`0.652%`), with participation ratio 15,943
(`15,871`--`16,010`). The sign-insensitive suffix energy envelope put only
`0.517%` (`0.477%`--`0.560%`) in its top 20 coordinates. These upper bounds
are far below the preregistered `2%` diffuse ceiling. Row normalization changed
the continuous values—position top-20 rose to `0.756%` and envelope top-20 to
`0.738%`—but every label remained diffuse.

Cross-position coherence increased sharply with depth without becoming
lexically compact. Tied L1 cancellation fell from `0.482` at layer 2 to
`0.365` at layer 6 and `0.139` at layer 10; L2 coherence rose from `0.518` to
`0.635` and `0.862`. Yet layer-10 position top-20 energy was still only
`0.683%` (`0.671%`--`0.697%`). Concentration was nearly flat over downstream
distance, and even direct layer-10 effects were only about `0.74%` top-20.
Nineteen of 43,200 tied rows exceeded `5%`, mostly at layer 10, q47, head 4,
test block 03, so the conclusion describes the typical case rather than every
component. Auditable v2 artifacts are in
`results/experiments/gpt2_position_resolved_causal_logits/`; approximately
256 MB of derivative checkpoints remain on the canonical data volume.

### INTERPRETATION

Inference, moderate-to-high confidence for the measured held-out blocks:
suffix summation is not the main reason the causal vocabulary target appears
dense. Individual position effects remain diffuse, and the sum-of-squares
envelope remains diffuse even when sign cancellation cannot hide compact
supports. Earlier layers propagate more and cancel more; later layers reuse
their vocabulary directions more coherently and act mostly at the query
position, but neither regime yields a typical order-tens token program.

This result weights all vocabulary coordinates equally. It does not rule out
concentration among tokens to which GPT-2 assigns meaningful baseline
probability, rare specialized components, distributed low-rank semantic
directions, larger interventions, generation effects, or generalization beyond
the eight prompt blocks.

### OPEN QUESTIONS

Does categorical-Fisher weighting reveal compact causal support among GPT-2's
plausible next tokens? Do the rare layer-10 q47 head-4 cases replicate on new
prompts? Can probability-weighted token effects or a low-rank semantic basis
serve as a practical program target even though Euclidean vocabulary energy
does not?

## [2026-08-11] Exact derivatives supersede the invalid finite-difference probability readouts

### OBSERVED

The first probability-weighted run was invalid because float32 accumulation
gave a maximum relative probability-flow zero-sum error of `0.3957`. The
float64-accumulation rerun reduced that error to `1.356e-8` and passed its
baseline, position-overlap, derivative-sum, unweighted-alignment, and
probability-identity gates, but it still failed the all-head epsilon gate in
exactly eight layer-10 strata: q31 heads 0, 5, 8, 9, and 11, and q47 heads 5,
9, and 10. Its finite-difference outcome and assignment result therefore
remain exploratory and invalid.

The layer-10 precision experiment replaced finite differences with exact
forward-mode JVPs in float32 and float64. All eight failed strata were
classified as `FLOAT32_DERIVATIVE_NUMERICAL_PRECISION`; exact FP32 versus FP64
JVP probability readouts passed, as did fresh float64 finite differences at
both original step sizes. The smaller float32 step was less stable because of
cancellation, not more accurate.

The all-layer acquisition then retained 96 exact JVP calls across eight held-out
blocks, layers 2/6/10, q31/q47, and both precisions. JVP primal/sign/prefix
integrity, FP32/FP64 probability-weighted agreement over all 43,200 rows and
all 84 aggregate/fine strata, sequence-sum reductions, baselines, and 96
probability identities all passed. The artifact itself remains invalid because
comparison to older stored float32 reverse Jacobians exceeded the `1e-5`
relative-error threshold: the worst block/query/head median was `2.350e-5` in
FP32 and `2.663e-5` after promoting that same stored reference for the FP64
comparison, despite minimum cosines above `0.99999999969`.

A separate, hash-bound causal-site adjudication preserved that failure rather
than weakening its gate. The first diagnostic run was invalid because an
`ln_2` pre-hook perturbed only the LayerNorm/MLP branch, not the already-bound
identity-residual alias of `resid_mid`. The corrected H200 run checked three
predeclared failure witnesses and one strong layer-10 negative control at the
actual attention `c_proj` causal site. Exact checkpoint replay had zero error;
batch-1 versus batch-72 FP64 JVP error was at most `1.985e-14`; JVP/VJP adjoint
duality error was at most `8.018e-16`; JVP versus Richardson error was at most
`2.408e-9`, with consecutive Richardson estimates within `2.567e-9`. It
reproduced all three failures and the passing control and returned
`JVP_INJECTION_VALID__STORED_REVERSE_J_NUMERICAL`. Matched float32 batch-64
execution explained most, but not all, of the discrepancy, so the stronger
batch-path label was not assigned.

### INTERPRETATION

Inference, high confidence for this fixed derivative corpus: the exact JVP
sequence is valid for the probability-weighted readout, while the stored
float32 reverse-J comparison is a numerically limited audit reference. The
invalid all-layer artifact is not retroactively relabeled; its exact failure
and every passing gate are instead bound to the separate valid adjudication.
The finite-difference probability outcomes must not be used as confirmatory
results.

The `ln_2` pre-hook failure is also a reusable implementation warning. Recording
the tensor passed to `ln_2` differentiates both its normalized branch and the
identity residual branch because they share the same tensor. Replacing only
the module argument later does not reproduce that causal intervention.

### OPEN QUESTIONS

Does the stored-reverse numerical gap grow for longer contexts, larger models,
or lower-precision inference? Would regenerating full reverse Jacobians in
float64 remove the remaining audit discrepancy over the complete corpus, and
is that extra cost useful now that exact forward JVPs pass independent
Richardson and adjoint checks?

## [2026-08-11] Probability weighting reveals an order-tens causal core with a long tail

### OBSERVED

Kubernetes Job `ov-gpt2-exact-jvp-probability-readout-20260811-001`
completed on one NVIDIA H200 from immutable analysis commit
`7e999bbfce75a4db8d79d4eac307ce5331451cbe`. It used 48 hash-bound exact FP64
JVP sequences as the primary derivatives, the passed FP32 corpus as an
operational cross-precision control, canonical probabilities from eight frozen
FP32 baseline checkpoints, and the tied FP32 unembedding exactly promoted to
float64. The 32.55-second analysis produced 43,200 position rows, 1,728
query-balanced component cases, 96 probability-identity audits, and all 64
derivative-block/probability-block assignment pairs. Every input, ordering,
overlap, identity, and effective exact-JVP validity gate passed.

The preregistered overall result was `ORDER_TENS_ADAPTIVE_ONLY`. Across the
eight held-out prompt blocks, an adaptively selected top 20 captured `56.29%`
of categorical-Fisher energy (95% block-bootstrap CI `53.55%`--`58.95%`),
while the adaptive top 100 captured `75.67%` (`73.44%`--`78.06%`). The median
number of tokens needed for 50% of Fisher energy was `13.5`
(`11.37`--`15.88`), but 90% required `490.88`
(`416.13`--`569.25`). Fisher participation ratio was `22.90`
(`20.33`--`25.82`). In contrast, the same exact centered logit derivatives
retained only `0.646%` (`0.640%`--`0.652%`) of unweighted Euclidean energy in
their top 20 coordinates, reproducing the earlier diffuse result.

The model's baseline top 20 tokens captured `46.17%` of Fisher energy
(`43.31%`--`49.23%`), and its baseline top 100 captured `67.46%`
(`64.55%`--`70.27%`), so the compact adaptive core is not simply the most
probable token list. Nevertheless, probability context mattered: the matched
baseline score was `0.67457`, versus an all-assignment null mean of `0.65010`,
a difference of `0.02447`. Exact enumeration of all `8!` assignments gave two
assignments at least as large, one-sided `p=2/40320=4.960e-5`, classified as
`MATCHED_BASELINE_ENRICHED`. The fixed cyclic mismatch difference was `0.02953`
and is descriptive only.

Layers 2 and 6 were also `ORDER_TENS_ADAPTIVE_ONLY`: adaptive top-20 Fisher
capture was `60.59%` (`57.42%`--`63.72%`) and `57.58%`
(`54.58%`--`60.70%`). Layer 10 was `MIXED_OR_INCONCLUSIVE`, with adaptive
top-20 capture `48.72%` (`46.39%`--`50.88%`), adaptive top-100 capture `69.36%`
(`67.63%`--`71.33%`), and `22.94` (`19.00`--`26.81`) tokens needed for 50%.
Both q31 and q47 retained the overall order-tens-adaptive label.

### INTERPRETATION

Inference, moderate-to-high confidence on these held-out blocks: probability
weighting changes the typical causal vocabulary picture substantially. Raw
logit effects are spread almost uniformly across the vocabulary, but the
locally relevant categorical-Fisher effect has a compact high-impact core.
That core is genuinely order tens for half of the energy, especially in early
and middle layers, while a long tail of hundreds of tokens is still required
for 90%. The result therefore supports a hybrid program target—a compact
context-conditioned core plus a distributed residual—rather than either a
fixed top-token list or a claim that the entire causal effect is sparse.

Matched-context enrichment shows that the baseline next-token distribution is
part of the causal readout, but baseline rank alone is insufficient: even its
top 20 does not reliably contain half the Fisher energy. A synthesis method
would need to predict which plausible tokens receive high derivative energy,
not merely copy GPT-2's highest-probability vocabulary entries.

These are exact local derivatives and local quadratic KL coefficients on eight
fixed 64-token prompt blocks, not measured finite-epsilon KL, generation
effects, a fresh corpus replication, or a completed QK+OV program-synthesis
method.

### OPEN QUESTIONS

Can an unsupervised or learned rule predict the adaptive Fisher top-20 support
from prompt/head features on completely new prompt blocks? Is the long tail
better represented by a low-rank semantic basis than by hundreds of token
rules? Does the layer-10 transition replicate across prompts and model scales,
and do finite interventions preserve the exact-JVP support ordering?

## [2026-08-13] A frozen token-effect grammar does not predict the adaptive OV core

### OBSERVED

Two GPU jobs separated synthesis from evaluation. Kubernetes Job
`ov-gpt2-ov-symbolic-synthesis-20260813-002` ran from immutable source commit
`81eb2371732ef3a34d2f6ccc1941b6b93bf2f079` on one NVIDIA H200. It used 12
training blocks and four validation blocks—48 and 16 source sentences,
respectively—and could not accept or open a test-artifact path. Across layers
2/6/10 and query positions 31/47, it acquired 96 exact direct-position FP64
JVP calls, covering 2,592 training and 864 validation component cases. All
JVP integrity gates passed. It evaluated 35 short Tier-A formulas and four
Tier-B dictionary groupings, then froze the generated programs under SHA-256
`843934b6721f493556f0622643c4a873436d7e78103e5fca9633caef8f6e6677`.

Validation selected `beta=0, gamma=0` in the Tier-A grammar
`log(p) + beta*log(abs(centered_DLA)+tau) + gamma*relation`. Its support
ranking was therefore exactly the probability-only ranking; the centered
direct OV projection was retained only to predict promote/suppress signs. The
validation top-20 Fisher capture was `42.10%`, or `80.66%` of the adaptive
oracle. The strict Tier-B program selected a layer/head/component-kind token
dictionary and captured only `5.20%` on validation.

Kubernetes Job `ov-gpt2-ov-symbolic-evaluation-20260813-001` then loaded the
hash-frozen program from immutable source commit
`640a709922e9aef26c197b41a603de90cec61b85`. It evaluated eight independent
blocks comprising 32 sentences, 1,728 causal component cases, and 8,640
program-case rows. All frozen-program, exact-JVP, probability-baseline,
component-order, input-ID, and reference-artifact joins passed. The result is
retrospective held-out evaluation: the synthesis job had no access to these
artifacts, but earlier project experiments had already summarized the same
blocks, so this is not a fresh-corpus blind replication.

On evaluation, the selected Tier-A program captured `45.92%` of top-20 Fisher
energy (95% block-bootstrap CI `34.35%`--`61.61%`) and `66.25%` at top 100
(`58.07%`--`77.11%`). Its top-20 capture was exactly equal to probability-only
in every block, giving a paired improvement of `0.00` percentage points and a
paired CI of `[0, 0]`. It reached `81.19%` of adaptive-oracle top-20 capture
(`74.16%`--`88.35%`), predicted the correct sign for `67.97%` of selected
Fisher energy (`64.40%`--`72.34%`), and obtained sparse Fisher cosine
`0.1579` (`0.1111`--`0.2110`). It failed all five preregistered gates:
`50%` absolute capture, `+3` percentage-point improvement, a positive paired
bootstrap lower bound, `88%` of oracle capture, and `80%` sign correctness.

The direct-DLA theory ranking did worse on support: top-20 capture was
`39.09%` (`27.71%`--`55.74%`) and top-100 capture was `57.83%`, although its
selected-sign correctness was `77.66%`. The strict Tier-B dictionary captured
only `5.46%` at top 20 (`2.26%`--`9.44%`) and `16.55%` at top 100. A scrambled
head/context control preserved the probability-selected support but reduced
sign correctness to `49.02%` and sparse Fisher cosine to `-0.0161`, showing
that the real direct OV projection carries some sign information even though
it does not predict the high-energy support.

### INTERPRETATION

Inference, high confidence for this fixed GPT-2-small corpus: the earlier
adaptive top-k result established that a compact probability-weighted causal
core exists, but this simple executable grammar cannot predict which tokens
form that core. Probability support explains all of the selected program's
non-oracle top-k capture. Adding raw direct OV-logit magnitude or the tested
surface context relations makes validation support worse, while a static
metadata-indexed token program fails by a large margin.

The non-random sign result is useful but insufficient. It says that direct OV
projection contains a modest promote/suppress signal; it does not constitute
a faithful OV program because support selection, magnitude fidelity, tail
calibration, and the predeclared aggregate criterion all fail. This is a valid
negative result for the current token-effect grammar, not evidence against all
interpretable OV bases.

The go/no-go decision is therefore to stop before combining this readout with
QK programs or scaling it across models. Such a composition would inherit a
failed OV support predictor and could not support the project's claimed full
attention-head characterization.

### OPEN QUESTIONS

Can a richer learned or semantic basis predict adaptive support on a genuinely
fresh corpus while retaining an executable-program interface? Does separating
support selection from signed magnitude prediction outperform the current
single formula? If a new OV readout clears the same held-out gates, the next
steps are causal QK+OV composition and only then cross-model replication.

## [2026-08-14] Post-hoc anatomy isolates a late-layer sign signal

### OBSERVED

A reproducible exploratory analysis reaggregated the immutable 8,640
program-case rows without fitting or selecting a new program. It retained the
original estimand—median component cases inside each of eight prompt blocks,
then an equal block mean—and exposed all eight block values in the figures.
The frozen Tier-A support left `10.73` percentage points of adaptive-oracle
top-20 capture unexplained (95% paired block-bootstrap CI
`7.14`--`14.33`). Direct-DLA magnitude ranking lost `6.83` points relative to
probability support (`-9.71`--`-4.21`). In contrast, the real Tier-A sign rule
beat a scrambled head/context sign rule on identical probability support by
`18.95` points (`12.73`--`27.56`). Each of these paired directions held in all
eight blocks, giving the minimum two-sided exact sign-flip value
`2/256=0.0078125`.

The layer decomposition localized the separation. At layers 2 and 6, Tier-A
support was `48.38%` and `48.61%`, but direct-DLA support fell to `38.72%` and
`37.74%`. At layer 10, probability and direct-DLA support were similar
(`41.63%` and `41.15%`; paired difference `-0.47` points, CI
`-2.71`--`1.82`), while Tier-A and direct-DLA-selected sign correctness rose to
`82.56%` and `92.82%`. The same-support scrambled sign control was `45.44%`.
The layer-10 Tier-A sign lift was `37.12` points (`28.92`--`46.54`) and
positive in all blocks.

For diagnosis, the analysis introduced
`net_signed_capture = top20_capture * (2 * sign_correctness - 1)` at the
component-case level. Direct-DLA improved this non-preregistered metric from
`14.61%` to `16.63%`, a paired `+2.02` points (`1.28`--`2.61`), positive in
seven blocks with exact sign-flip `p=0.015625`. The layer-10 gain was `+4.30`
points (`1.43`--`6.97`); layers 2 and 6 did not improve.

No exploratory layer-head cell met the `0.88` oracle-support-ratio gate. Five
of 36 met the `0.80` sign point threshold, all at layer 10, but the minimum
possible two-sided eight-block sign-flip value cannot clear the first 36-cell
Holm threshold. Block `test_03` was unusually easy at `94.24%` Tier-A capture;
leaving it out reduced the overall estimate from `45.92%` to `39.02%`.

### INTERPRETATION

Inference, exploratory on this retrospective corpus: support prediction and
sign prediction should be treated as separate research problems. The current
direct OV projection contains a useful late-layer directional signal and can
reduce wrong-sign energy, but neither global DLA magnitude nor a static token
dictionary solves context-dependent support. The small signed-effect gain is
not grounds to reverse the failed preregistered verdict because its metric was
defined after evaluation and support still fails.

Validation-only strata provide a bounded next hypothesis. At layer 10 with
`gamma=0`, `beta=0.5` improved maximum-attention-edge validation support by
`5.58` points over probability, and `beta=1.0` improved maximum-edge-norm
support by `5.59` points; whole heads still preferred `beta=0`. These fixed
coefficients can be evaluated on genuinely fresh blocks with support
non-inferiority and sign gates. Only after such a readout passes should QK+OV
composition resume.

### OPEN QUESTIONS

Does the layer-10 edge trade-off reproduce on fresh prompts, or is it a
four-validation-block fluctuation? Can a semantic or learned support predictor
close the `10.73`-point oracle gap without hiding complexity in an opaque
decoder? Does the late-layer sign signal survive finite interventions and
transfer across model families?

## [2026-08-14] A frozen layer-10 edge program passes on fresh WikiText blocks

### OBSERVED

Kubernetes Job `ov-gpt2-l10-edge-pareto-20260814-001` ran from immutable
source commit `7b24e40f25fdbf6af5c6f860c82b8e853ddfbf4b` on one NVIDIA H200. Its
program, corpus, aggregation, bootstrap, and gates were hash-frozen before any
fresh target JVP was acquired. The data comprised 32 independent 64-token
blocks from distinct WikiText test articles, with zero 16-token-window overlap
against prior experiment blocks, the complete generic corpus, or another
selected block. The nested evaluation comprised 1,536 selected-edge cases,
2,304 exact component cases including whole-head controls, and 6,912
program/case rows.

The endpoint was `L10_EDGE_PARETO_PASS`. Relative to probability-only support,
the frozen candidate improved top-20 Fisher-energy capture by `0.0152905`
(one-sided 95% lower `0.0091677`; two-sided interval
`[0.0079605,0.0226846]`; 24/32 blocks positive). Candidate Fisher-weighted
sign correctness was `0.8536282` (lower `0.8336735`; two-sided interval
`[0.8294456,0.8752455]`), passing the `0.85` point and `0.80` lower-bound
gates. Net signed capture improved by `0.0455988` (lower `0.0377068`;
two-sided interval `[0.0360600,0.0550031]`; 30/32 positive), passing the
`0.03` point-gain gate. On identical candidate-selected support, correct-head
signs beat `(h+1) mod 12` wrong-head signs by `0.4039342` (lower `0.3671475`;
two-sided interval `[0.3593752,0.4464059]`; 32/32 positive).

The candidate's absolute top-20 capture was `0.5211751`, versus `0.5058846`
for probability rank; net signed capture was `0.3073850`, versus `0.2617862`.
The more aggressive descriptive `beta=2` program traded support down to
`0.4765333` while raising sign correctness to `0.9064738`, confirming that the
moderate validation-selected weights occupy the useful support/sign regime.
Maximum-attention and maximum-edge-norm rules selected the same source for
470/768 head/query/block pairs (`61.20%`).

All six numerical gates passed. The 32 baselines, 32 component captures, and
64 exact FP64 direct-position JVP calls passed on their first attempt; no
technical reserve, replacement, retry, checkpoint reuse, or pod restart
occurred. All eight input hashes, ten final-output hashes, and 128 checkpoint
hashes independently matched. Core runtime was 33.26 seconds, with 2.31 GiB
peak allocated GPU memory.

### INTERPRETATION

Inference, high confidence for this preregistered GPT-2 layer-10 edge
estimand: centered direct-OV logits at q31/q47 carry directional information
specific relative to the cyclic adjacent-head control, and modest
DLA-magnitude weighting can improve both support and signed effect over
probability rank on genuinely fresh text. The prior late-layer observation
was therefore not merely a four-validation-block fluctuation. Separating
support from direction and restricting the claim to the two selected
late-layer edge definitions converted the earlier global negative result into
a narrow positive readout result.

The claim remains deliberately bounded. The point sign gate passed by only
`0.00363`, the adjacent-head comparison is not an exhaustive head-specificity
test, the two edge views often coincide, and several blocks show weaker or
negative support effects. The program also consumes model-derived
probability and direct-OV projection signals. It is an interpretable,
probability-conditioned signed edge readout, not a standalone OV replacement,
whole-head faithfulness result, finite-intervention explanation, QK+OV
composition, early-layer result, or cross-model characterization.

The preregistered stopping decision now applies: terminate the scalar-DLA beta
branch and never retune on these 32 fresh blocks. A richer OV basis, finite
intervention validation, or QK+OV composition requires a separately frozen
research branch and fresh data.

### OPEN QUESTIONS

Does the signed edge readout remain faithful under finite interventions rather
than exact local derivatives? Can a richer but still auditable semantic basis
reduce dependence on model probability while retaining the observed support
and direction gains? How should an independently validated OV edge program be
composed with QK source selection without hiding either circuit's errors?

## [2026-08-14] Sparse token coordinates recover a third of finite edge effects in development

### OBSERVED

Kubernetes Job `ov-gpt2-l10-causal-dev-20260814-003` ran from immutable
source commit `336fa70fe881323702d96e7edb3352e0196384a2` on one NVIDIA H200.
It reused the completed 32-block layer-10 corpus strictly as development data:
2,048 tokens, 1,536 edge cases, and 6,144 program/control rows. For every
layer-10 q31/q47 maximum-attention or maximum-edge-norm edge, the frozen
program selected 20 probability-centered tied-unembedding rows. An FP64 QR
lift reconstructed the natural edge's 20 selected centered-DLA values, and a
full-scale hook replaced that edge at `transformer.h[10].attn.c_proj`.

Candidate direct-position Fisher recovery was `0.34938` (one-sided 95% lower
`0.28953`) and suffix recovery was `0.34209` (lower `0.28186`). Direct and
suffix KL recovery were `0.33813` and `0.33138`. The candidate retained only
`0.12910` of residual-vector L2 energy while capturing `0.61753` of finite
direct Fisher support and achieving `0.86543` selected-sign correctness.

Against probability-selected token rows, direct Fisher recovery improved by
`0.03448` (lower `0.01701`; 24/32 blocks positive). Against token support
selected from cyclic adjacent heads, it improved by `0.04797` (lower
`0.02712`; 27/32 positive). Keeping candidate support and selected-effect
magnitudes but assigning adjacent-head signs drove recovery to `-2.33361`;
the candidate contrast was `+2.68299` (lower `+1.82387`; 32/32 positive).

All retained-run numerical gates passed. Maximum basis condition number was
`22,869.29`; maximum selected-value relative error was `1.73e-14`; maximum
projection-idempotence error was `7.18e-16`. The matched natural arm agreed
with the archived single-sequence baseline to maximum relative L2
`1.36e-6` and minimum cosine `0.9999999999992`. Core runtime was `37.21`
seconds and peak allocated GPU memory was `2.06` GiB.

Three development attempts in the broader identity-audit family stopped
before usable scientific output. Run 002 used an over-tight absolute
batch-versus-single hidden tolerance (`5.19e-4` observed); after adding a
fixed-amplitude sign-only arm, runs 004 and 005 exceeded successive absolute
realized-shift thresholds (`3.81e-6` and `1.53e-5`). No fourth relaxation was
attempted. The optional sign-only arm was retired; the successful candidate,
probability, wrong-sign, and adjacent-support arms were retained.

### INTERPRETATION

Inference, development-only: a small lexical subspace can causally preserve a
meaningful fraction of these late-layer edge effects despite retaining little
Euclidean residual energy. The paired probability and adjacent-support gains
suggest that the frozen support rule carries context- and head-specific
information, while the wrong-sign failure shows that token labels without
direction are not sufficient. Confidence is moderate because all finite
outcomes here reuse the prior 32 blocks and therefore set expectations and
gates rather than confirm them.

This is an activation-conditional compression ceiling, not an autonomous OV
program: reconstruction still reads the natural edge vector and baseline
probabilities. It does, however, test whether the proposed word-shaped target
basis survives an actual finite intervention, which is the prerequisite for
attempting text-to-program synthesis against that target.

### OPEN QUESTIONS

Will the absolute recovery and paired support gains reproduce on the sealed
WikiText validation blocks? Can a future program predict the selected signed
amplitudes without reading the natural edge? What stable normalization would
make a sign-only magnitude ablation informative without introducing
pseudoinverse-driven intervention-norm confounds?

## [2026-08-14] Fresh causal confirmation aborts before a scientific endpoint

### OBSERVED

Kubernetes Job `ov-gpt2-l10-causal-replacement-20260814-001` ran the frozen
six-arm protocol from immutable source commit
`b5501957a51151db9cfbc9d0af0941181befc21d` on one NVIDIA H200. Source and
protocol hashes passed inside the pod. The pod had zero restarts, used no
reserve, and exited with code 1 after 32 seconds.

All 32 primary blocks were acquired in memory. Eleven blocks completed finite
interventions, corresponding to 2,112 computed program-case rows, before the
next query batch stopped at the preregistered no-op identity audit. The
realized intervention-shift error was `9.5367e-7` against a `1e-5` gate. The
no-op hidden relative-L2 error was `2.1774e-6` against `1e-5`, and cosine was
`0.9999999999976` against a `0.999999` minimum. Those checks passed. Maximum
absolute no-op hidden error was `0.00146484375`, exceeding its frozen `0.001`
gate.

The runner persisted only its config, sealed block list, and progress counter.
It wrote no case table, block aggregate, bootstrap interval, primary gate
decision, scientific endpoint, raw activation, or tensor checkpoint. The 32
primary blocks are now model-exposed; all eight technical reserves remain
unused. Exact partial artifacts and the complete pod log are archived under
`results/experiments/gpt2_l10_causal_sparse_replacement/fresh_evaluation_failed_run_001/`.

### INTERPRETATION

Inference: passing relative-L2 and cosine by wide margins while narrowly
failing only the maximum absolute comparison is consistent with
scale-dependent float32 batch-versus-single kernel drift. It is not evidence
against the lexical basis. However, the absolute criterion was frozen, so the
run is numerically invalid and scientifically inconclusive. The positive
finite-replacement numbers remain development evidence only; fresh
generalization was neither confirmed nor rejected.

The broader identity-audit failure family had already stopped three
development attempts under different fixes. The standing rule therefore
requires stopping rather than introducing another post-exposure tolerance or
reusing the same prompts. This causal k=20 branch terminates without a fresh
scientific endpoint.

### OPEN QUESTIONS

Can a future branch freeze a batch-invariant identity check, such as
same-batch duplicate-natural agreement plus a relative criterion, entirely on
development data before acquiring a new corpus? Will the development recovery
and head-specific support gains reproduce on genuinely new blocks after that
infrastructure is fixed? Can a text-only program predict the selected signed
coordinates without reading the natural edge vector?

## [2026-08-14] Norm-matched controls require both OV-coordinate amplitude and direction

### OBSERVED

Exploratory Kubernetes Job `ov-gpt2-l10-causal-dev-20260814-009` reused the
32 development blocks on one H200. It evaluated 1,536 edge cases and 7,680
program/control rows with no primary acceptance test. The candidate result
reproduced run 003: direct Fisher recovery `0.34938`, suffix recovery
`0.34209`, and residual-L2 energy fraction `0.12910`.

The repaired sign-only and wrong-sign controls were each residual-norm matched
to the candidate. Candidate support with correct signs but equal selected
magnitudes achieved direct recovery `-0.25661` (95% interval
`[-0.38754,-0.12940]`). The candidate contrast was `+0.60599` (one-sided
lower `+0.51415`; 31/32 blocks positive). Candidate support and absolute
selected profile with cyclic adjacent-head signs achieved `-0.64964`
(`[-0.84753,-0.47629]`); the candidate contrast was `+0.99902` (lower
`+0.85067`; 31/32 positive).

All repaired numerical audits passed. Maximum control norm relative error was
`3.87e-16`, maximum control selected-profile error `4.13e-13`, minimum
intended-sign agreement `1.0`, and maximum scale-aware realized-shift error
`5.12e-8`. Runtime was 47.45 seconds and peak allocated GPU memory was 1.80
GiB. The 64 raw intervention checkpoints written by this exploratory runner
(860,329,472 bytes) were deleted from the PVC artifact and never retained in
the repository result after scalar metric archival. Run 009 exactly repeated
the same protocol and reused sample as run 008, so it adds no independent
evidence; run 009 is the canonical compact archive.

### INTERPRETATION

Inference, development-only: matching total reconstruction energy does not
make simplified signed-coordinate programs faithful. Correct token labels and
signs with a flat magnitude profile are worse than ablation, as are the
candidate magnitudes paired with adjacent-head directions. The useful target
therefore includes a non-uniform signed amplitude for each selected token,
not merely a token set or a sign set. This is a sharper proposed OV program
output format: a sparse list of `(token_id, signed_amplitude)` pairs.

This post-stop exploratory result cannot repair the already exposed fresh
evaluation and is not evidence of generalization. No additional confirmation
is authorized on those blocks.

### OPEN QUESTIONS

Can a text-only synthesizer predict the sparse signed amplitudes without
reading `B @ e`? Would quantizing the amplitudes into a small discrete codebook
retain causal fidelity while making the target easier to synthesize? A new
confirmation would require an independently frozen numerical audit and a new
unexposed corpus.

## [2026-08-14] A sparse lexical OV basis passes finite causal confirmation

### OBSERVED

After the user authorized a new GPT-2-only branch, the numerical protocol was
repaired on development data and the already exposed first-generation
primaries were excluded permanently. A deterministic second-generation corpus
was then sealed from pinned WikiText train shard 0. Its 32 primary and eight
unused reserve blocks have zero heading or 16-token overlap with 104 prior
blocks and 100 generic prompts, and zero pairwise 16-token overlap. The
manifest, builder, raw shard, tokenizer assets, protocol, runner, model assets,
and source snapshot were all hash-bound before any new OV outcome was opened.

Kubernetes Job `ov-gpt2-l10-causal-replacement-20260814-002` ran once with
zero retries on one NVIDIA H200 from immutable source commit
`7398e535ddf44dd45a713b73765ac334caf03159`. It evaluated 32 independent
64-token blocks, 1,536 selected-edge cases, 7,680 program/control rows, and
192 finite forward chunks. All seven primary gates and all numerical gates
passed, producing terminal endpoint
`L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS`.

Candidate direct Fisher recovery was `0.33260` (one-sided 95% lower `0.22042`,
two-sided interval `[0.19797,0.45677]`), direct KL recovery `0.32274` (lower
`0.20876`, interval `[0.18589,0.44993]`), and suffix Fisher recovery `0.31110`
(lower `0.19236`, interval `[0.16689,0.44249]`). The candidate retained
`0.12355` residual-L2 energy, captured `0.63445` direct Fisher support, and
reached `0.87905` selected-sign correctness.

Direct Fisher recovery improved over probability-selected support by
`0.03119` (lower `0.01577`, interval `[0.01310,0.05233]`; 21/32 positive) and
over adjacent-head-selected support by `0.04730` (lower `0.02558`, interval
`[0.02171,0.07550]`; 21/32 positive). The norm-matched controls were much
sharper. Correct candidate signs with uniform selected magnitudes scored
`-0.31643`; the candidate gain was `+0.64904` (lower `+0.52460`; 31/32
positive). Candidate relative magnitudes with adjacent-head signs scored
`-0.79302`; the candidate gain was `+1.12562` (lower `+0.92013`; 31/32
positive).

The fresh central estimates closely matched development: direct Fisher,
direct KL, and suffix Fisher declined only `0.01678`, `0.01538`, and `0.03099`.
Fresh block heterogeneity was larger. Absolute recovery remained positive on
28/32 blocks; the valid lower-tail block `causal2_05` scored `-0.9070` direct
Fisher recovery and was retained. Every leave-one-block-out point estimate
remained above its frozen point gate. Probability-support advantage was the
least robust descriptive component: deleting its two largest positive blocks
post hoc reduces its mean to `0.01958`, just below the `0.02` point gate.

Numerical validity was strong: maximum basis condition `87,131.57`, control
norm error `3.20e-16`, selected-profile error `1.40e-12`, scale-aware
realized-shift error `7.01e-8`, and exact same-batch natural equality. All nine
output hashes and the exact 96-file acquisition/intervention checkpoint
inventory independently matched. Runtime was 46.69 seconds with 1.80 GiB peak
allocated GPU memory.

### INTERPRETATION

Inference, high confidence within the frozen estimand: 20
probability-centered tied-unembedding coordinates are a causally useful basis
for selected GPT-2-small layer-10 OV edges at q31/q47. Roughly one eighth of
residual energy carries roughly one third of the direct and downstream finite
effect. The support comparisons show a modest correct-head selection benefit,
while the norm-matched controls show a large, reproducible requirement for
the specific non-uniform signed amplitude profile. A concrete synthesized OV
target can therefore be a sparse list of `(token_id, signed_amplitude)` pairs.

This does not complete program synthesis. The present encoder consumes the
natural next-token distribution and natural edge coordinates, so it is an
activation-conditional compression ceiling rather than a text-to-OV Python
program. It covers two selected edge definitions at two positions in one late
layer, not whole heads, all contexts, generation, QK+OV composition, early
layers, or other models. The probability-support contrast also merits more
caution than the highly stable magnitude/direction contrasts.

The frozen stopping rule now terminates this k=20 centered-token-basis branch.
No tuning, rerun, or reserve substitution is permitted on these 32 primaries.

### OPEN QUESTIONS

Can a text-only or context-only synthesizer predict the 20 signed amplitudes
without reading the target edge? Can amplitude quantization or a small
discrete codebook preserve the confirmed causal effect while making program
generation easier? How should multiple validated edge programs be aggregated
into a whole-head OV program before any QK composition is attempted?

## [2026-08-14] Probability-centering makes the proposed context decoder numerically unsafe

### OBSERVED

The first context-program acquisition completed on 512 fit and 64 selection
blocks, but its probability-centered 20-row basis failed the frozen condition
gate before model selection. A hash-bound post-failure diagnostic examined
41,472 query/source/mixed bases and 373,248 decoder-method rows without opening
causal-development, untouched-final, or reserve data. All 1,152 acquired input
tensors matched their manifest hashes.

Every centered basis had algebraic rank 20 at relative tolerance `1e-12`, but
290 (`0.699%`) exceeded condition number `1e8`. Failures concentrated in query
support: 228/12,288 fit-query bases and 48/1,536 selection-query bases failed.
The overall median condition was `51.61`, the 99th percentile was `4.35e7`,
and the maximum was `1.50e11`. The exact pseudoinverse's worst observed
operator gain was `1.27e10`. Relative spectral ridge `1e-4` reduced that worst
gain to `789.55` while retaining `99.28%` of the exact decoder's mean oracle
energy recovery.

The mechanism is an affine near-dependency: when query logit-lens mass lies
almost entirely on the selected top-20 rows, subtracting its probability-
weighted mean makes those rows have an almost-zero weighted sum. The
subsequent fit therefore used raw selected unembedding rows. On selection,
that basis had maximum condition `23.385` and maximum pseudoinverse gain
`2.154`, while preserving essentially the same oracle capture.

### INTERPRETATION

Inference, high confidence for this decoder construction: probability-
centering is semantically attractive but numerically incompatible with an
unregularized minimum-norm lift in the observed tail. Full rank is not an
adequate safety criterion. Raw rows provide direct token-logit coordinates and
a stable decoder, while spectral regularization remains a possible future
causal-control parameter rather than a repair to the centered representation.

This diagnostic uses true unit writes only as oracle labels. It says nothing
about whether a context program predicts those coordinates or whether either
basis is causally faithful.

### OPEN QUESTIONS

Can a causally selected ridge strength reduce harmful off-support effects in
the stable raw-row basis? Is there a different centered construction whose
null direction is removed explicitly while retaining a human-readable
coordinate meaning?

## [2026-08-14] A context-only sparse OV program generalizes internally but not causally

### OBSERVED

Kubernetes Job `ov-gpt2-l10-context-fit-20260814-003` ran on one H200 from
immutable source commit `5433fcd06728b58c0439fde7785a226e7980b7d2`.
It used 512 fit blocks (32,768 tokens; 12,288 edge cases) and 64 disjoint
selection blocks (4,096 tokens; 1,536 cases). For each layer-10 head it selected
a Ridge or depth-4 tree and a query/source/mixed top-20 support. The exported
Python program reads token/position features, the QK argmax source and weight,
and query/source pre-OV logit-lens probabilities; it cannot read V, a natural
OV edge, or final probabilities. Exact replay covered 30,720 coordinates per
arm with maximum error `3.55e-15`.

Selection equal-block/head residual recovery was `0.027298`, versus
`-0.007579` static, `-0.000480` position-only, `-0.055870` cyclic wrong head,
and `0.058036` for exact amplitudes on the same support. The program therefore
retained `47.04%` of that support-specific diagnostic value.

The program was then frozen before Kubernetes Job
`ov-gpt2-l10-context-causal-20260814-001`, run once from immutable source
commit `335de3b82a7a84f574309141ffa78d46fb05a111`. The causal-development
evaluation used all 64 authorized new blocks: 4,096 tokens, 1,536 QK-selected
head edges, and 7,680 replacement rows. It opened zero untouched-final or
reserve blocks. All 276 output/checkpoint hashes, exact inventory, numerical
gates, and independently recomputed aggregate estimates passed.

Block-pooled residual recovery was `0.019359` (95% interval
`[0.015328,0.023376]`). Direct Fisher recovery was `0.018101`
(`[-0.014394,0.055707]`), suffix Fisher recovery `0.012043`
(`[-0.020582,0.049412]`), direct KL recovery `0.017846`
(`[-0.014518,0.055269]`), and suffix KL recovery `0.011840`
(`[-0.020748,0.049351]`). Direct TV recovery was `-0.014664` and suffix TV
recovery was `-0.054570`, with the latter interval wholly negative. Median
direct Fisher recovery was `-0.0173`; 39/64 blocks were negative.

Paired direct Fisher differences favored the context program over static by
`+0.122850`, position-only by `+0.059860`, and cyclic wrong head by
`+0.076991`, with all corresponding 95% intervals positive. Those controls
were themselves worse than ablation. The wrong-head arm also changes support,
features, and predictor together, so it tests package-level indexing rather
than head identity in isolation.

The equal-weight mean of the 12 causal head-specific residual estimates was
`0.027373`, nearly identical to selection; its exact-amplitude diagnostic was
`0.059156`, retaining `46.27%`. Internal coordinate generalization therefore
did not collapse. Instead, the objective was misaligned. H4 and H8 recovered
`0.0980` and `0.0968` residual energy but had direct Fisher recovery
`-0.1998` and `-0.2697`. The selected-support exact-amplitude diagnostic was
also limited: aggregate residual recovery `0.06918`, direct Fisher recovery
`0.09292` with interval `[-0.06371,0.20628]`, and one block at `-3.835`
direct Fisher recovery.

### INTERPRETATION

Inference, high confidence for internal generalization and moderate confidence
for mechanism: a compact context-conditioned Python program predicts a real,
head-indexed sparse-coordinate signal on new documents, but residual-L2
selection is insufficient for causal fidelity. Both learned amplitude errors
and the selected-token/minimum-norm decoder's uncontrolled off-support effects
matter. Beating harmful static/position/wrong-head controls does not turn the
near-zero absolute Fisher/KL result into a success.

This is one natural QK-argmax edge at q31/q47 in GPT-2 layer 10, not a whole-
head replacement, raw-token-only program, full OV solution, QK+OV
composition, or cross-model result. The final 64 blocks remain sealed because
the development result has already motivated method changes.

### OPEN QUESTIONS

Can a training-only Jacobian/Fisher objective select a regularized decoder and
calibrate program amplitudes without exposing a target at inference time? Will
that refinement show positive absolute finite Fisher/KL recovery before the
untouched-final partition is opened exactly once? Does a different sparse
basis avoid the exact-amplitude diagnostic's harmful off-support tail?

## [2026-08-14] Frozen Fisher calibration passes the one-time untouched GPT-2 evaluation

### OBSERVED

The follow-up kept the base context program, its per-head support/model choices,
and all twelve nonnegative scalar calibrations frozen. The scalars were fitted
with an exact FP64 categorical-Fisher objective on the original 512 fit blocks.
Before opening the final partition, exact finite intervention on the 64
development-selection blocks confirmed a calibrated-minus-unscaled gain of
`+0.019785` in direct Fisher recovery (one-sided lower bound `+0.012450`),
`+0.020181` in direct KL recovery (lower `+0.012999`), and `+0.022976` in suffix
Fisher recovery (lower `+0.015446`). That development-only check passed all
three frozen gates.

The terminal Kubernetes job
`ov-gpt2-l10-context-fisher-final-20260814-001` then evaluated all and only 64
untouched-final WikiText blocks on one NVIDIA H200. This comprised 4,096
tokens, 1,536 QK-selected head-edge cases, and 3,072 replacement rows. The
process materialized and hash-froze both calibrated and unscaled predictions
for all blocks before capturing any V/OV target. It opened zero fit, selection,
causal-development, or technical-reserve target blocks.

The calibrated program's absolute direct Fisher recovery was `0.035806`
(95% interval `[0.012307,0.061661]`; one-sided lower bound `0.015804`; 39/64
blocks positive). Direct KL recovery was `0.034179`
(`[0.011178,0.060052]`; lower `0.014447`; 39/64 positive), and suffix Fisher
recovery was `0.035388` (`[0.011935,0.061005]`; lower `0.015622`; 40/64
positive). The identical unscaled base program reached only `0.005946`,
`0.005158`, and `0.001783` on those three metrics, with every corresponding
95% interval crossing zero.

Block-paired calibrated-minus-unscaled gains were `+0.029860` for direct
Fisher (95% interval `[+0.013715,+0.045467]`; one-sided lower `+0.016178`;
45/64 positive), `+0.029020` for direct KL
(`[+0.011662,+0.045141]`; lower `+0.014517`; 45/64 positive), and `+0.033605`
for suffix Fisher (`[+0.017229,+0.049302]`; lower `+0.019853`; 48/64
positive). All six predeclared terminal gates passed: three positive absolute
lower bounds, two positive direct calibrated-gain lower bounds, and suffix
Fisher calibrated-gain noninferiority above the `-0.01` margin. The scientific
endpoint is therefore `UNTOUCHED_FINAL_CONFIRMATORY_PASS`.

The held-out magnitude is smaller than on the development finite-selection
partition: calibrated direct Fisher recovery fell from `0.071339` to
`0.035806`. The paired gain increased from `+0.019785` to `+0.029860` because
unscaled recovery fell more sharply, from `0.051555` to `0.005946`. This is a
replicated calibration advantage, not evidence of high absolute faithfulness.
Metric geometry still matters: calibration improved every Fisher/KL paired
contrast, but residual-L2 recovery was lower for calibrated than unscaled
predictions (`0.017951` versus `0.021546`). Direct and suffix TV recovery for
the calibrated program were `0.004739` and `-0.004703`, with intervals crossing
zero.

The result is heterogeneous across heads. Descriptively, calibration repaired
large negative unscaled direct-Fisher estimates for H0, H4, and H8 by
approximately `+0.146`, `+0.258`, and `+0.476`; H7 remained negative at
`-0.065`, and H6 changed by `-0.002`. These head-normalized percentages are
not additive and their exploratory intervals are not multiplicity corrected;
the terminal decision uses block-pooled Fisher energy across all heads.

Independent replay reproduced all 2,304 block-metric cells, 27,648 per-head
block-metric cells, 36 aggregate fields, 18 paired fields, and 432 per-head
aggregate fields exactly from the 3,072 case rows. The shared 20,000-draw
bootstrap matrix rehashed to
`20da8af45eb5ca8fc25d6d91f0a62c91312a9ed664ef83640f86b3ce9dba448b`.
All 343 artifact files were declared exactly and all declared hashes matched:
18 compact outputs, four copied fit-provenance files, 64 base predictions, 64
final predictions, 64 fresh targets, 128 intervention checkpoints, and the
manifest. The job succeeded with zero container restarts. Maximum realized
shift error was `1.91e-6`, same-batch natural error was exactly zero, maximum
natural relative-L2 error was `2.73e-6`, and the minimum natural cosine was
`0.9999999999965`.

One immutable audit-table field has a non-primary reporting defect. The 1,536
calibrated rows in `reconstruction_lift_audit.csv` duplicate the unscaled
`reconstruction_l2_norm` value rather than displaying the scale-adjusted norm.
That descriptive field is not used by the intervention, case metrics,
aggregates, bootstrap, or terminal gates. Separately stored calibrated
coordinates, realized shifts, and arm-specific energies all passed their exact
checks, so this issue does not affect the numerical results or endpoint.

### INTERPRETATION

Inference, high confidence for this frozen estimand: a simple head-specific
scalar learned in categorical-Fisher geometry fixes a real amplitude mismatch
in the context-to-sparse-OV program. The gain survives exact finite forward
passes, downstream suffix propagation, and a one-time target-blind evaluation
on 64 untouched blocks. This is stronger than the earlier development result,
where absolute Fisher/KL recovery was unresolved.

The positive endpoint remains deliberately narrow. The program recovers only
about `3.6%` of the ablated downstream Fisher/KL effect, so roughly `96.4%`
remains unexplained under this metric. It emits 20 `(token_id,
signed_amplitude)` coordinates for one QK-argmax edge per head at q31/q47 in
GPT-2 layer 10. It is not a whole-head replacement, all-position program, full
OV grounding, QK+OV composition, generation evaluation, cross-model result,
or safety-mechanism audit. The predictor also uses natural QK routing and
pre-OV logit-lens probabilities, so it is context-conditioned rather than a
raw-text-only symbolic explanation.

The untouched-final result is terminal for this exact scalar-calibration
branch. Its targets are now exposed; neither the program nor the scales may be
retuned and this endpoint must not be rerun or replaced with reserve blocks.

### OPEN QUESTIONS

The unresolved research problem is structural rather than another scalar
tuning problem: how can a program predict support and residual-space effects
that account for the missing approximately 96% of downstream causal energy?
A future, separately preregistered branch could learn a richer Fisher-aligned
decoder, model more than one source edge and two query positions, or aggregate
edge programs into a whole-head computation. Those are new experiments, not
continuations or repairs of this completed endpoint.
