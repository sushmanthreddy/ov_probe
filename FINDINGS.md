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
