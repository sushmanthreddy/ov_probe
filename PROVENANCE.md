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
[2026-08-10] Record Hugging Face GPT-2 `ln_2` input as the exact `resid_mid` source and `c_proj` output only as its evaluation-mode equivalent | source: repo
[2026-08-10] Validate source-site choice with live tiny-GPT-2 reconstruction identities and central-difference interventions before lexical experiments | source: agent
[2026-08-10] Use centered raw `head_result @ W_U` signed token IDs as the first, explicitly `J=I`, lexical baseline | source: human
[2026-08-10] Reject the ambient 768-dimensional isotropic null and replace it with random coefficients passed through the same head's `W_O` plus a separate position shuffle | source: agent
[2026-08-10] Evaluate signed token targets with sentence-half cross-fitted dictionaries, same-layer head specificity, and head retrieval at interior positions | source: agent
[2026-08-10] Retain only aggregate metrics and discrete token targets after each prompt and discard raw activation and logit tensors | source: human
[2026-08-10] Treat fixed per-head dictionary stability as a context-free baseline rather than evidence of source-conditioned OV computation | source: agent
[2026-08-11] Use the user-provided Kubernetes GPU path and verify it first with a one-GPU CUDA smoke Job | source: human
[2026-08-11] Stage GPU experiments from immutable OV commits onto the existing RWX data volume and pin the proven CUDA image digest | source: agent
[2026-08-11] Run a bounded pretrained GPT-2 go/no-go Jacobian pilot before scaling corpus fitting or interpreting head and edge targets | source: agent
[2026-08-11] Validate the first GPU Jacobian against uniform valid-position interventions that exactly match the estimator's positional reduction | source: repo
[2026-08-11] Treat the successful prompt-matched calibration as plumbing evidence only; require disjoint-prompt single-position interventions for reusable-basis evidence | source: agent
[2026-08-11] Fit exact-site Jacobians on joined sentence blocks 0--3 and 25--28 and reserve blocks 50--53 and 75--78 for held-out validation | source: agent
[2026-08-11] For a single-position source patch, compare the position-averaged estimator with the summed valid target-residual change; retain uniform-source target-mean shifts as the exact reduction gate | source: repo
[2026-08-11] Withhold individual head and edge interpretation unless direct source-site equivalence, uniform prediction, epsilon consistency, and live reconstruction gates all pass | source: agent
[2026-08-11] Run the held-out 15-fit Jacobian protocol as Kubernetes Job ov-gpt2-jacobian-generalization-20260811-001 on the verified H200 image from immutable source commit 42cd0b9c2e61ab30b68141cede01d82d057f7400 | source: human
[2026-08-11] Treat source-position/context averaging as the leading explanation for early-layer prediction failure and test a local position-conditioned Jacobian before scaling a global corpus map | source: agent
[2026-08-11] Reuse the 61 held-out central-difference vectors and extract q31/q47 Jacobians for layers 2, 6, and 10 jointly in one backward graph per validation prompt | source: agent
[2026-08-11] Compare same-prompt exact-q, same-prompt wrong-q, other-prompt same-q, other-prompt wrong-q, prompt-average, and train-average maps to separate local correctness from mismatch | source: agent
[2026-08-11] Require exact local maps to pass layerwise median and casewise causal gates before interpreting position or context dependence | source: agent
[2026-08-11] Run the two-call local-Jacobian protocol as Kubernetes Job ov-gpt2-local-jacobian-20260811-001 on the H200 from immutable source commit a7037e273bc46b99cb3882fc4f2a7c5cf498e4a0 | source: human
[2026-08-11] Treat position/context averages as regularized coarse predictors and exact local maps as diagnostic upper bounds, not reusable programs without held-out routing | source: agent
[2026-08-11] Condition cross-fitted signed raw-logit dictionaries on the attention-argmax source token and compare against position-only, query-token, and next-head-source controls | source: agent
[2026-08-11] Use one coherent global donor-sentence permutation per position slot and draw, shared across folds, layers, and heads, for the source-conditioning null | source: agent
[2026-08-11] Require Holm correction over all 144 heads for a model-wide head claim while retaining within-layer Holm only as an exploratory diagnostic | source: agent
[2026-08-11] Resume the completed attention checkpoint after fixing conditional-dictionary backfill, preserving the original token and attention observations | source: repo
[2026-08-11] Run the 999-draw source-key cross-fit as Kubernetes Job ov-gpt2-source-key-crossfit-20260811-001 on the H200 from immutable source commit 413d268150f111e376aabb799ab917ee94b2bfcb | source: human
[2026-08-11] Measure shared two-sided low-rank energy in the four completed local Jacobians before choosing trained-readout correction capacity | source: agent
[2026-08-11] Treat shared-subspace energy fit and measured on the same four maps as descriptive geometry, never held-out routing evidence | source: agent
[2026-08-11] Fit 12 prompt-local Jacobian experts and select a bounded cosine-softmax router on four validation blocks before evaluating eight untouched prompt blocks | source: agent
[2026-08-11] Run the trained local-J mixture as Kubernetes Job ov-gpt2-trained-local-j-mixture-20260811-001 on the H200 from immutable source commit a7b2fab9d94c89e468f2ee02c39a2350cb40a687 | source: human
[2026-08-11] Project empirical and predicted central differences through the tied centered unembedding while preserving an exact residual reconstruction gate | source: agent
[2026-08-11] Use prompt blocks as the paired inference unit and Holm-correct the 15 predeclared overall causal-logit metrics across three context controls | source: agent
[2026-08-11] Run causal vocabulary projection as Kubernetes Job ov-gpt2-causal-logits-20260811-002 on the H200 from immutable analysis commit 81b8d45c8a5c9293c37566aad5c6a02ae90a5b60 | source: human
[2026-08-11] Separate every downstream-position derivative and use a sum-of-squares vocabulary envelope to distinguish intrinsic density from sign cancellation or moving compact support | source: agent
[2026-08-11] Predeclare block-bootstrap thresholds for diffuse, cancellation-dominant, support-dispersion, and mixed position-resolved classifications | source: agent
[2026-08-11] Run position-resolved causal logits as Kubernetes Job ov-gpt2-position-causal-logits-20260811-002 on the H200 from immutable analysis commit 81612ec305b19f3698cb3654bd0672788c4af401 | source: human
[2026-08-11] Retain the canonical v2 summary because it separates pooled medians from structured classification intervals; treat v1 as superseded | source: repo
[2026-08-11] Reweight each position-resolved causal logit derivative by its unperturbed GPT-2 next-token distribution and measure categorical-Fisher energy and probability flow | source: agent
[2026-08-11] Reuse all 96 canonical derivative checkpoints and run only eight fresh unperturbed baseline forwards for the probability-weighted core | source: agent
[2026-08-11] Treat adaptive Fisher top-k as probability-concentration-sensitive and separately measure capture by baseline top-20/top-100 plausible-token sets | source: agent
[2026-08-11] Use a fixed cyclic block mismatch descriptively and exact enumeration of all 8! block-to-probability assignments for the primary matched-context endpoint | source: agent
[2026-08-11] Gate epsilon stability for every block-by-layer-by-query-by-head stratum using all 36 components in both derivative checkpoint sets | source: agent
[2026-08-11] Supersede the first probability-weighted pass after its float32 probability-flow zero-sum audit failed; recompute probability centering, flow, and Fisher accumulation in float64 and persist every identity audit before interpreting outcomes | source: agent
[2026-08-11] Run the float64 probability-weighted rerun as Kubernetes Job ov-gpt2-probability-causal-logits-20260811-002 on the H200 from immutable analysis commit 8736dd4cea8001907dc1e5931e403ac22f33fc76 | source: human
[2026-08-11] Reject a smaller-epsilon float32 ladder as the first follow-up because retained-position reconstruction error worsened at epsilon 0.02; adjudicate the eight weak layer-10 failures with exact forward-mode JVPs and float64 finite differences at the original epsilon pair | source: agent
[2026-08-11] Freeze the canonical v2 float32 probability distribution, promote the tied readout to float64 for cross-precision comparisons, and attribute mechanisms separately within each of the eight previously failed query-by-head strata | source: agent
[2026-08-11] Run the exact layer-10 JVP and precision adjudication as Kubernetes Job ov-gpt2-layer10-jvp-precision-20260811-001 on the H200 from immutable analysis commit f872604df2375598945925217704c3a80a6d5301 | source: human
[2026-08-11] After exact adjudication assigns all eight failed layer-10 strata to float32 derivative precision, extend the exact FP32/FP64 JVP protocol to layers 2 and 6 and require every block-by-layer-by-query-by-head stratum to pass before causal vocabulary interpretation | source: agent
[2026-08-11] Run the all-layer exact-JVP acquisition as Kubernetes Job ov-gpt2-all-layer-exact-jvp-20260811-001 on the H200 from immutable analysis commit 23f5cfcceaa0ae7bda420ebad494dcc6a34b52d5 | source: human
[2026-08-11] Preserve the completed all-layer exact-JVP run as invalid because only its comparison to stored float32 reverse Jacobians exceeded the predeclared relative-error threshold; adjudicate that isolated reference mismatch separately without relaxing the failed gate | source: agent
[2026-08-11] Adjudicate three predeclared reverse-J failure witnesses plus a strong layer-10 negative control using float64 intervention-site equivalence, Richardson extrapolation, JVP/VJP adjoint duality, batch stability, checkpoint replay, and matched float32 batch-path attribution | source: agent
[2026-08-11] Use exact float64 JVP derivatives as the primary final causal readout, retain the passed float32 exact-JVP corpus as an operational cross-precision control, and freeze canonical probabilities from the original float32 baseline logits | source: agent
[2026-08-11] Treat reverse-adjudication run 001 as invalid after observing that an ln_2 pre-hook perturbs only the normalized MLP branch, not the already-bound identity-residual alias; rerun adjoint and matched-batch attribution at the actual attention c_proj causal site | source: agent
[2026-08-11] Run the corrected c_proj-site reverse-reference adjudication as Kubernetes Job ov-gpt2-reverse-jacobian-adjudication-20260811-002 on the H200 from immutable analysis commit 7e999bbfce75a4db8d79d4eac307ce5331451cbe | source: human
[2026-08-11] Run the final exact FP64 JVP probability-weighted causal readout as Kubernetes Job ov-gpt2-exact-jvp-probability-readout-20260811-001 on the H200 from immutable analysis commit 7e999bbfce75a4db8d79d4eac307ce5331451cbe | source: human
[2026-08-11] Archive full final metric tables and compact exact-JVP/adjudication lineage in the repository while retaining large derivative checkpoints in their hash-bound canonical data-volume artifacts | source: agent
[2026-08-13] Treat adaptive exact-JVP top-k tokens as an oracle ceiling rather than a synthesized program; acquire train/validation-only direct FP64 JVP labels, freeze a validation-selected executable readout before opening test derivatives, and evaluate with eight prompt blocks as the independent unit | source: agent
[2026-08-13] Report a probability-plus-direct-DLA formula as a Tier-A interpretable readout and a metadata-indexed static signed dictionary as a stricter Tier-B symbolic baseline; do not call either a full OV replacement or a completed QK+OV program | source: agent
[2026-08-13] Run train/validation-only OV program synthesis as Kubernetes Job ov-gpt2-ov-symbolic-synthesis-20260813-002 on the H200 from immutable source commit 81eb2371732ef3a34d2f6ccc1941b6b93bf2f079 | source: human
[2026-08-13] Evaluate the hash-frozen program as Kubernetes Job ov-gpt2-ov-symbolic-evaluation-20260813-001 from immutable source commit 640a709922e9aef26c197b41a603de90cec61b85; call the reuse of previously summarized test blocks retrospective held-out evaluation, not fresh blind generalization | source: agent
[2026-08-13] Preserve the failed Tier-A and Tier-B results as the final outcome of the simple token-effect grammar; do not compose with QK programs or scale across models until a richer OV readout beats probability-only under the preregistered held-out gates | source: agent
[2026-08-13] Archive both complete hash-bound symbolic-readout artifacts, including synthesis checkpoints and all evaluation rows, under results/experiments/gpt2_ov_symbolic_readout/ | source: agent
[2026-08-14] Decompose the failed symbolic readout into support capture, sign correctness, same-support scrambled-sign lift, and a post-hoc net-signed-capture diagnostic while retaining prompt blocks as the independent unit | source: agent
[2026-08-14] Treat the apparent layer-10 sign advantage and five sign-threshold layer-head cells as exploratory because the eight-block corpus cannot support multiplicity-corrected head claims | source: agent
[2026-08-14] Propose, but do not yet run, a fresh-block layer-10 edge experiment using validation-only beta values 0.5 for max-attention edges, 1.0 for max-edge-norm edges, and 0 for whole heads | source: agent
[2026-08-14] Use 32 deterministic 64-token blocks from distinct articles in pinned WikiText test revision b08601e04326c79dfdd32d625aee71d232d685c3, rejecting any 16-token overlap with prior blocks, the complete generic corpus, or another fresh block | source: agent
[2026-08-14] Freeze gpt2-l10-edge-support-sign-pareto-v1 with prompt blocks as independent units, one shared seed-20260814 block-bootstrap matrix, four support/sign/net/control gates, narrow CUDA-only technical replacement, and a fresh-only no-resume policy | source: agent
[2026-08-14] Run the fresh GPT-2 layer-10 edge experiment as Kubernetes Job ov-gpt2-l10-edge-pareto-20260814-001 on one H200 from immutable source commit 7b24e40f25fdbf6af5c6f860c82b8e853ddfbf4b | source: human
[2026-08-14] Accept L10_EDGE_PARETO_PASS after all four scientific gates, all six numerical gates, and all artifact hashes pass on 32 primary blocks with no reserves or retries | source: repo
[2026-08-14] Terminate the scalar-DLA beta branch without retuning on the fresh blocks; retain the result as a narrow probability-conditioned signed OV-edge readout rather than a full OV replacement or QK+OV characterization | source: agent
[2026-08-14] Define a causal compression lift by matching selected probability-centered tied-unembedding coordinates with an FP64 thin-QR minimum-norm residual reconstruction, then replace one natural edge at the layer-10 c_proj output | source: agent
[2026-08-14] Use the completed 32-block Pareto corpus only as development data for causal gates; reserve a non-overlapping 32+8 WikiText validation-split sample for confirmation | source: agent
[2026-08-14] Run the successful six-arm causal development experiment as Kubernetes Job ov-gpt2-l10-causal-dev-20260814-003 from immutable source commit 336fa70fe881323702d96e7edb3352e0196384a2 | source: human
[2026-08-14] Retire the optional fixed-amplitude sign-only control after the identity-audit family stopped three development attempts; do not relax its float32 thresholds a fourth time or use it in confirmation | source: agent
[2026-08-14] Require fresh causal compression to show absolute direct and suffix recovery plus paired advantages over probability support, wrong signs, and adjacent-head-selected support | source: agent
[2026-08-14] Freeze the six-arm fresh causal protocol at SHA-256 d322d4b2cef348517f43897a508f41bcd68007490937ed57a18b2ea7165501a3 and launch only runner SHA-256 7402f49e71b86601c357af27d53450641b224416c0f3f73962ca9c62787c9418 from immutable source b5501957a51151db9cfbc9d0af0941181befc21d | source: agent
[2026-08-14] Run fresh causal confirmation as Kubernetes Job ov-gpt2-l10-causal-replacement-20260814-001 on one H200 with 32 fixed primaries, zero retries, no reserve substitution, and no retained activation tensors | source: human
[2026-08-14] Classify fresh run 001 as TECHNICAL_ABORT_NO_SCIENTIFIC_ENDPOINT after the absolute no-op hidden error 0.00146484375 exceeded its frozen 0.001 gate while relative-L2, cosine, and realized-shift checks passed | source: repo
[2026-08-14] Terminate the k=20 causal sparse-basis branch without relaxing the identity gate or reusing the exposed fresh blocks because the identity-audit failure family has recurred at least three times under different fixes | source: agent
[2026-08-14] Treat duplicate development runs 008/009 as exploratory post-stop evidence only and retain run 009 canonically: norm-match sign-only and wrong-sign residual reconstructions to the candidate to separate amplitude-profile and direction effects without changing the fresh endpoint | source: agent
[2026-08-14] Delete all 64 raw intervention checkpoints from each duplicate norm-matched run after retaining scalar metrics, audit tables, source manifest hashes, and plots; no raw tensors remain in the repository or either PVC artifact | source: bau-brief
[2026-08-14] Reopen only a separately frozen GPT-2 causal-basis branch after the user explicitly requested continued one-model research; do not reuse the 32 model-exposed first-generation primaries and do not extend to another model | source: human
[2026-08-14] Replace the scale-dependent absolute no-op identity as a strict criterion with exact same-batch natural equality plus the already passing relative-L2/cosine checks, retaining 0.01 only as a gross absolute failure cap and freezing this on development evidence before the second-generation outcome | source: agent
[2026-08-14] Select 32 primaries plus eight unused reserves deterministically from pinned WikiText train shard 0, firewalling all 104 prior blocks and 100 generic prompts at heading and 16-token-window level, and bind the raw shard, tokenizer assets, builder source, manifest, protocol, runner, model assets, and immutable source snapshot by SHA-256 | source: agent
[2026-08-14] Run the second-generation endpoint exactly once as Kubernetes Job ov-gpt2-l10-causal-replacement-20260814-002 on one H200 from immutable source commit 7398e535ddf44dd45a713b73765ac334caf03159 with zero retries and no reserve substitution | source: human
[2026-08-14] Accept L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS after all seven primary gates, all numerical gates, all nine output hashes, and the exact 96-checkpoint inventory pass on 32 independent blocks | source: repo
[2026-08-14] Treat sparse `(token_id, signed_amplitude)` pairs as a causally validated output basis for selected GPT-2 layer-10 OV edges, but not as autonomous text-to-OV synthesis, a whole-head program, QK+OV composition, or a cross-model result; terminate this k=20 branch without retuning on the final blocks | source: agent
