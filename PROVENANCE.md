# Workstream B provenance

This file is append-only. Add one line for every non-trivial idea, hypothesis,
method choice, or design decision.

[2026-08-10] Treat the SPAR Expected Outcomes as authoritative and retain full QK+OV program synthesis as the unresolved project deliverable | source: bau-brief
[2026-08-10] Use empirical OV-basis characterization as the immediate Workstream B milestone without representing it as the final source deliverable | source: human
[2026-08-10] Test logit lens, then Jacobian lens, then a trained activation readout as candidate OV bases | source: bau-brief
[2026-08-10] Pin and inspect the official Jacobian Lens implementation instead of rederiving its Jacobian computation | source: repo
[2026-08-10] Treat per-head Jacobian Lens support as a substantive, explicitly validated extension because the public API records whole residual blocks | source: bau-brief
[2026-08-10] Use TransformerLens `blocks.L.attn.hook_result.H` as the initial per-head activation route for evaluating InversionView-style readout | source: repo
[2026-08-10] Do not assume InversionView supplies a reusable inversion decoder, and hold derivative reuse pending license clarification | source: agent
[2026-08-10] Route all model and package caches to the 150 GB data volume before any dependency or model operation | source: human
[2026-08-10] Correction: the exact logit-lens then Jacobian-lens then trained-readout sequence comes from the supplied standing brief, not the Bau source | source: human
[2026-08-10] Read Hugging Face credentials only from the process environment and never provide a committed fallback | source: human
[2026-08-10] Keep paper-style static OV gain/label preservation and J-composed Q/K/V/O rankings distinct from input-conditioned head outputs | source: paper
[2026-08-10] Use `(layer, head, destination, source)` edges reconstructed from attention pattern, values, and `W_O` as the source-site-correct empirical unit | source: agent
[2026-08-10] Fit a separate `resid_mid` Jacobian for head writes and retain the pinned whole-block Jacobian only as a baseline | source: agent
[2026-08-10] Use canonical source-indexed promote/suppress token-ID lists as the first discrete OV program target | source: agent
[2026-08-10] Treat public jlens top-k logits as distinct from the paper's sparse nonnegative gradient-pursuit J-space coordinates | source: repo
[2026-08-10] Evaluate additive logit effects with full-context final-normalization tangents or actual interventions, never standalone normalization of a head vector | source: agent
[2026-08-10] Keep OV on the pinned Jacobian-Lens Transformers 5.x stack in its own venv and reuse only platform PyTorch | source: repo
