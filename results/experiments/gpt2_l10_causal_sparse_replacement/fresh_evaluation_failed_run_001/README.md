# Fresh evaluation run 001: technical abort

This run has **no scientific endpoint**. It must not be reported as either a
confirmation or a rejection of the sparse OV basis.

Kubernetes Job `ov-gpt2-l10-causal-replacement-20260814-001` ran the frozen
six-arm protocol from immutable source commit
`b5501957a51151db9cfbc9d0af0941181befc21d` on one NVIDIA H200. It acquired
the 32 sealed primary blocks in memory, completed interventions for 11 blocks
(2,112 program-case rows), and then stopped at the preregistered intervention
identity audit. No scientific case table or aggregate was persisted.

The realized patch error (`9.54e-7`), relative no-op error (`2.18e-6`), and
no-op cosine (`0.9999999999976`) all passed. The maximum absolute no-op error
was `0.00146484375`, above the frozen `0.001` threshold. This pattern is
consistent with scale-dependent float32 batch-versus-single kernel drift, but
that explanation is an interpretation, not a license to override the gate.

No reserve was substituted, Kubernetes made no retry, and no raw activation
or tensor checkpoint was written. Because related identity-audit failures had
already stopped three development attempts under different fixes, the
standing stopping rule requires termination rather than another tolerance
change. The 32 primary blocks are now model-exposed and cannot be reused for
an uncontaminated confirmation.

`failure.json` is the compact machine-readable record. The three JSON files
are the only partial runner outputs; `causal_job_001.log` is the complete pod
log.
