# Replacing Attention Heads

Lightweight workspace for testing symbolic hypothesis programs against attention heads in BERT, GPT-2, and TinyLlama.

<!-- Original repository: https://github.com/AmiriHayes/LLM-Interpretability -->

<!-- Preprint: https://www.overleaf.com/6482759765tsfvtgdxygym#4ec445 -->

## What This Contains

- `code/make_prorams.ipynb`: Generates symbolic hypothesis programs for attention heads. (makes programs)
- `code/write_data.ipynb`: Generates IoU and interpolation CSV files. (scores programs)
- `code/all_experiments.ipynb`: Produces figures, best-fit mappings, and replacement experiments. (tests programs)

- `data/`: Input assets and generated score tables.
- `results/`: Best fits, plots, and replacement run outputs.

## Quick Start

1. Run `code/write_data.ipynb` to generate/update data CSVs. (takes hours, data is included in repo)
2. Run `code/all_experiments.ipynb` to generate figures and experiment outputs.
3. Check outputs in `results/plots` and `results/replacement_run`.

## OV experiments

The OV workstream has an isolated environment, an exact-source-site experiment
on a tiny Hugging Face GPT-2, a capped pretrained GPT-2-small raw-logit-lens
sweep, exact-site average and position-local Jacobian experiments, a
source-conditioned lexical cross-fit, and held-out trained-router plus
position-resolved and exact probability-weighted causal-logit experiments on
the Kubernetes H200 path:

```bash
./scripts/bootstrap_ov_env.sh
.venv/bin/python -m ovprobe.cpu_audit
.venv/bin/python -m ovprobe.tiny_gpt2_experiment
.venv/bin/python -m ovprobe.gpt2_logit_lens_experiment \
  --n-sentences 100 \
  --positions-per-sentence 2 \
  --position-strategy interior \
  --dictionary-size 50 \
  --local-files-only \
  --output-dir results/experiments/gpt2_logit_lens_dictionary_sweep
```

The pretrained sweep measures a raw linear lexical baseline, not causal
faithfulness, sparse J-space occupancy, or model quality. See
`GPT2_OV_PROBE_DESIGN.md` for the distinctions, completed causal-site gates,
source-conditioning controls, trained-router result, and position-resolved
vocabulary-density result. The latest exact-JVP probability readout finds an
adaptive order-tens Fisher-energy core with a long tail; full auditable tables
are in `results/experiments/gpt2_exact_jvp_probability_weighted_causal_logits/`.
The follow-up frozen-program experiment is a valid negative result: its
validation-selected support rule reduced to probability rank and captured
`45.92%` of top-20 Fisher energy on eight retrospective held-out blocks,
exactly matching the probability-only baseline and failing all five acceptance
gates. Full artifacts and the executable program are in
`results/experiments/gpt2_ov_symbolic_readout/`.

The fresh-corpus follow-up now reaches the narrower positive endpoint
`L10_EDGE_PARETO_PASS`. On 32 independent WikiText blocks, the frozen
layer-10 edge program improved top-20 Fisher support by `+1.529` percentage
points, reached `85.363%` Fisher-weighted sign correctness, improved net signed
capture by `+4.560` points, and beat a same-support wrong-head sign control by
`+40.393` points. All preregistered lower-bound gates passed. This establishes
a useful probability-conditioned signed OV-edge readout—not a full OV
replacement or complete attention-head program. See
`results/experiments/gpt2_l10_edge_support_sign_pareto/` for the frozen
protocol, complete results, plots, and claim boundary.

The finite-intervention follow-up then tested whether 20 selected lexical
coordinates are a causally sufficient OV basis. On 32 development blocks it
recovered `34.94%` of direct and `34.21%` of suffix Fisher effect while
retaining only `12.91%` of residual L2 energy; correct-head support beat
probability support by `+3.45` points and adjacent-head support by `+4.80`
points. The frozen fresh run is technically inconclusive: it stopped after 11
blocks on an absolute float32 no-op identity gate, before any scientific
aggregate was written. It is neither a confirmatory pass nor a basis
rejection. The full result, stopping rationale, and mentor-facing plots are in
`results/experiments/gpt2_l10_causal_sparse_replacement/`.

A final exploratory development control, evaluated only on the reused
blocks, norm-matched reconstruction energy. Correct signs with flattened
magnitudes scored `-0.257` direct Fisher recovery, while the candidate scored
`0.349`; adjacent-head signs scored `-0.650`. This isolates both signed
direction and non-uniform amplitude as necessary parts of the candidate
coordinate target, but does not supply fresh confirmation.

### Finite OV-basis follow-up

![Causal sparse-basis development recovery](results/experiments/gpt2_l10_causal_sparse_replacement/figs/causal_development_recovery.png)

![Causal sparse-basis identity audit](results/experiments/gpt2_l10_causal_sparse_replacement/figs/causal_identity_audit.png)

![Norm-matched causal controls](results/experiments/gpt2_l10_causal_sparse_replacement/figs/causal_magnitude_direction_controls.png)

### Latest OV readout result

![GPT-2 layer-10 preregistered gates](results/experiments/gpt2_l10_edge_support_sign_pareto/gpt2_l10_edge_pareto_primary_gates.png)

### How the follow-up was motivated

![OV symbolic readout overview](results/experiments/gpt2_ov_symbolic_readout/exploratory_failure_analysis/ov_symbolic_readout_overview.png)

The post-hoc failure analysis localizes the missing capability more precisely.
Tier A leaves `10.73` percentage points of adaptive-oracle support unexplained;
ranking by DLA magnitude loses `6.83` points of support, but real OV signs beat
the same-support scrambled control by `18.95` points. A secondary, explicitly
exploratory net-signed-capture score improves by `2.02` points under DLA
ranking, concentrated at layer 10. This motivates a narrow fresh-block
layer-10 edge experiment. That experiment is now complete and passed; the
scalar-DLA beta branch terminates without retuning on its fresh blocks. QK+OV
composition and cross-model generalization remain outside this result.

## Notes

- Paths in notebooks are set relative to `code/` (for example, `../data`, `../results`).
- The notebooks attempt to use consistent logging tags: `[INFO]`, `[WARN]`, `[DONE]`.
