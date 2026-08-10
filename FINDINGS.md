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
