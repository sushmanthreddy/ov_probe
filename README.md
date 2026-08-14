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

The finite-intervention follow-up now reaches the terminal positive endpoint
`L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS`. After an earlier corpus was exposed
by a purely numerical abort, a separately frozen second-generation protocol
was evaluated once on 32 new disjoint WikiText blocks. The 20-token
probability-centered basis recovered `33.26%` of direct Fisher effect,
`32.27%` of direct KL effect, and `31.11%` of suffix Fisher effect while
retaining only `12.36%` of residual L2 energy. All seven preregistered point
and one-sided lower-bound gates passed.

The control pattern is especially informative. Candidate recovery beat
probability support by `+3.12` points and adjacent-head support by `+4.73`
points. At matched reconstruction norm, correct signs with equal magnitudes
scored `-0.316`, while adjacent-head signs scored `-0.793`; candidate gains
were `+0.649` and `+1.126`. This confirms that a useful OV target must retain
the selected token IDs and their non-uniform signed amplitudes. It remains an
activation-conditional basis result, not text-to-OV program synthesis or a
whole-head characterization. Complete outputs, provenance, and plots are in
`results/experiments/gpt2_l10_causal_sparse_replacement/`.

### Finite OV-basis follow-up

![Causal sparse-basis confirmatory gates](results/experiments/gpt2_l10_causal_sparse_replacement/figs/causal_confirmatory_primary_gates.png)

![Causal sparse-basis arm comparison](results/experiments/gpt2_l10_causal_sparse_replacement/figs/causal_confirmatory_arm_comparison.png)

![Development and confirmation stability](results/experiments/gpt2_l10_causal_sparse_replacement/figs/causal_development_confirmation_stability.png)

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
