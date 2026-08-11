"""Run a bounded, unsupervised GPT-2-small OV logit-lens sweep.

Only aggregate metrics and token-set stability scores are retained.  Per-prompt
head activations and vocabulary score tensors are released after each forward.
The scientific output is the sentence-cross-fitted signed dictionary analysis.
Its geometry control passes random coefficients through the same head's W_O;
an absolute-cosine position shuffle is retained only as a diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ovprobe.gpt2_ov import head_results_from_c_proj_input

MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SEED = 20260810
ABSOLUTE_COSINE_DIAGNOSTIC_METRIC = "absolute_full_logit_cosine"


def _register_projection_input_hooks(
    model: nn.Module, captured: dict[int, torch.Tensor]
) -> list[torch.utils.hooks.RemovableHandle]:
    handles = []
    for layer, block in enumerate(model.transformer.h):

        def capture(
            module: nn.Module,
            inputs: tuple[Any, ...],
            *,
            layer_index: int = layer,
        ) -> None:
            del module
            captured[layer_index] = inputs[0].detach()

        handles.append(block.attn.c_proj.register_forward_pre_hook(capture))
    return handles


def _intersection_fraction(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left[:, :, None] == right[:, None, :]).any(dim=2).sum(dim=1) / left.shape[1]


def _jaccard(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    intersection = (left[:, :, None] == right[:, None, :]).any(dim=2).sum(dim=1)
    return intersection / (2 * left.shape[1] - intersection)


def _lexical_vocabulary_mask(tokenizer: Any) -> torch.Tensor:
    lexical = []
    for token_id in range(len(tokenizer)):
        decoded = tokenizer.decode([token_id])
        stripped = decoded.strip()
        lexical.append(
            bool(stripped)
            and stripped.isprintable()
            and re.search(r"[A-Za-z]", stripped) is not None
        )
    return torch.tensor(lexical, dtype=torch.float32)


def _score_metrics(
    scores: torch.Tensor,
    full_scores: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    top_k: int,
    lexical_mask: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    centered = scores - scores.mean(dim=1, keepdim=True)
    full_centered = full_scores - full_scores.mean(dim=1, keepdim=True)
    energy = centered.square().sum(dim=1).clamp_min(torch.finfo(centered.dtype).tiny)
    score_std = torch.sqrt(energy / centered.shape[1])
    fourth_moment = centered.square().square().sum(dim=1).clamp_min(
        torch.finfo(centered.dtype).tiny
    )
    participation_ratio = energy.square() / fourth_moment
    extreme_values = torch.topk(centered.abs(), 2 * top_k, dim=1).values
    extreme_energy_fraction = extreme_values.square().sum(dim=1) / energy

    denominator = torch.sqrt(energy) * torch.linalg.vector_norm(full_centered, dim=1)
    cosine = (centered * full_centered).sum(dim=1) / denominator.clamp_min(
        torch.finfo(centered.dtype).tiny
    )
    target_score = centered.gather(1, target_ids[:, None]).squeeze(1)
    target_z = target_score / score_std.clamp_min(torch.finfo(centered.dtype).tiny)
    n_greater = (centered > target_score[:, None]).sum(dim=1)
    target_rank_percentile = 1.0 - n_greater / (centered.shape[1] - 1)

    top_ids = torch.topk(centered, top_k, dim=1).indices
    bottom_ids = torch.topk(-centered, top_k, dim=1).indices
    full_top_ids = torch.topk(full_centered, top_k, dim=1).indices
    full_bottom_ids = torch.topk(-full_centered, top_k, dim=1).indices
    direct_overlap = 0.5 * (
        _intersection_fraction(top_ids, full_top_ids)
        + _intersection_fraction(bottom_ids, full_bottom_ids)
    )
    reversed_overlap = 0.5 * (
        _intersection_fraction(top_ids, full_bottom_ids)
        + _intersection_fraction(bottom_ids, full_top_ids)
    )
    lexical_mask = lexical_mask.to(top_ids.device)
    lexical_fraction = 0.5 * (
        lexical_mask[top_ids].mean(dim=1) + lexical_mask[bottom_ids].mean(dim=1)
    )
    metrics = {
        "score_l2_norm": torch.linalg.vector_norm(scores, dim=1),
        "score_std": score_std,
        "full_logit_cosine": cosine,
        "absolute_full_logit_cosine": cosine.abs(),
        "target_token_z": target_z,
        "absolute_target_token_z": target_z.abs(),
        "target_rank_percentile": target_rank_percentile,
        "participation_ratio": participation_ratio,
        "participation_ratio_fraction": participation_ratio / centered.shape[1],
        f"top_{2 * top_k}_energy_fraction": extreme_energy_fraction,
        "signed_full_logit_overlap": direct_overlap,
        "reversed_full_logit_overlap": reversed_overlap,
        "signed_lexical_fraction": lexical_fraction,
    }
    return metrics, top_ids, bottom_ids


def _bootstrap_interval(
    values: np.ndarray, *, generator: np.random.Generator, draws: int
) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), float(values[0])
    indices = generator.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _query_positions(
    seq_len: int, *, count: int, strategy: str
) -> torch.Tensor:
    available = seq_len - 1
    n_positions = min(count, available)
    if n_positions < 2:
        raise ValueError(
            f"sequence length {seq_len} leaves fewer than two next-token sites"
        )
    if strategy == "terminal":
        return torch.arange(seq_len - n_positions - 1, seq_len - 1)
    if strategy == "interior":
        positions = [
            ((slot + 1) * available) // (n_positions + 1)
            for slot in range(n_positions)
        ]
        return torch.tensor(positions, dtype=torch.long)
    raise ValueError(f"unknown query-position strategy: {strategy!r}")


def _frequent_signed_dictionary(
    rows: list[dict[str, Any]],
    *,
    promote_key: str,
    suppress_key: str,
    dictionary_size: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    promote_counts = Counter(
        token_id for row in rows for token_id in row[promote_key]
    )
    suppress_counts = Counter(
        token_id for row in rows for token_id in row[suppress_key]
    )

    def select(counts: Counter[int]) -> tuple[int, ...]:
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return tuple(token_id for token_id, _ in ranked[:dictionary_size])

    return select(promote_counts), select(suppress_counts)


def _signed_dictionary_score(
    promote_ids: tuple[int, ...],
    suppress_ids: tuple[int, ...],
    dictionary: tuple[tuple[int, ...], tuple[int, ...]],
) -> tuple[float, float, float]:
    promote = set(promote_ids)
    suppress = set(suppress_ids)
    dictionary_promote = set(dictionary[0])
    dictionary_suppress = set(dictionary[1])
    denominator = len(promote_ids) + len(suppress_ids)
    consistent = (
        len(promote & dictionary_promote)
        + len(suppress & dictionary_suppress)
    ) / denominator
    flipped = (
        len(promote & dictionary_suppress)
        + len(suppress & dictionary_promote)
    ) / denominator
    return consistent, flipped, consistent - flipped


def _holm_adjust(p_values: dict[int, float]) -> dict[int, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[int, float] = {}
    running_max = 0.0
    n_hypotheses = len(ordered)
    for rank, (layer, p_value) in enumerate(ordered):
        candidate = min(1.0, (n_hypotheses - rank) * p_value)
        running_max = max(running_max, candidate)
        adjusted[layer] = running_max
    return adjusted


def _analyze_signed_dictionaries(
    observation_rows: list[dict[str, Any]],
    *,
    n_layers: int,
    n_heads: int,
    dictionary_size: int,
    bootstrap_draws: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    sentence_indices = sorted({row["sentence_index"] for row in observation_rows})
    midpoint = len(sentence_indices) // 2
    folds = [
        (
            "first_half",
            set(sentence_indices[:midpoint]),
            set(sentence_indices[midpoint:]),
        ),
        (
            "second_half",
            set(sentence_indices[midpoint:]),
            set(sentence_indices[:midpoint]),
        ),
    ]
    variants = {
        "real": ("promote_token_ids", "suppress_token_ids"),
        "subspace_control": (
            "control_promote_token_ids",
            "control_suppress_token_ids",
        ),
    }
    head_values: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    sentence_layer_deltas: dict[tuple[int, int], list[float]] = defaultdict(list)
    dictionary_records: list[dict[str, Any]] = []

    for fold_name, train_sentences, test_sentences in folds:
        train_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for row in observation_rows:
            if row["sentence_index"] in train_sentences:
                train_groups[(row["layer"], row["head"])].append(row)
        dictionaries: dict[
            str, dict[tuple[int, int], tuple[tuple[int, ...], tuple[int, ...]]]
        ] = {variant: {} for variant in variants}
        for variant, (promote_key, suppress_key) in variants.items():
            for layer in range(n_layers):
                for head in range(n_heads):
                    key = (layer, head)
                    dictionaries[variant][key] = _frequent_signed_dictionary(
                        train_groups[key],
                        promote_key=promote_key,
                        suppress_key=suppress_key,
                        dictionary_size=dictionary_size,
                    )
        for layer in range(n_layers):
            for head in range(n_heads):
                real_dictionary = dictionaries["real"][(layer, head)]
                control_dictionary = dictionaries["subspace_control"][(layer, head)]
                dictionary_records.append(
                    {
                        "training_fold": fold_name,
                        "layer": layer,
                        "head": head,
                        "promote_token_ids": list(real_dictionary[0]),
                        "suppress_token_ids": list(real_dictionary[1]),
                        "subspace_control_promote_token_ids": list(
                            control_dictionary[0]
                        ),
                        "subspace_control_suppress_token_ids": list(
                            control_dictionary[1]
                        ),
                    }
                )

        polarities = {}
        for layer in range(n_layers):
            for head in range(n_heads):
                mean_cosine = np.mean(
                    [row["full_logit_cosine"] for row in train_groups[(layer, head)]]
                )
                polarities[(layer, head)] = 1.0 if mean_cosine >= 0 else -1.0

        for row in observation_rows:
            if row["sentence_index"] not in test_sentences:
                continue
            layer = row["layer"]
            head = row["head"]
            key = (layer, head)
            row_results: dict[str, dict[str, float]] = {}
            for variant, (promote_key, suppress_key) in variants.items():
                candidate_scores = []
                own_consistent = own_flipped = own_stability = 0.0
                for candidate_head in range(n_heads):
                    consistent, flipped, stability = _signed_dictionary_score(
                        row[promote_key],
                        row[suppress_key],
                        dictionaries[variant][(layer, candidate_head)],
                    )
                    candidate_scores.append(stability)
                    if candidate_head == head:
                        own_consistent = consistent
                        own_flipped = flipped
                        own_stability = stability
                other_scores = [
                    score
                    for candidate_head, score in enumerate(candidate_scores)
                    if candidate_head != head
                ]
                specificity = own_stability - float(np.mean(other_scores))
                predicted_head = max(
                    range(n_heads),
                    key=lambda candidate: (candidate_scores[candidate], -candidate),
                )
                row_results[variant] = {
                    "consistent": own_consistent,
                    "flipped": own_flipped,
                    "stability": own_stability,
                    "specificity": specificity,
                    "retrieval_correct": float(predicted_head == head),
                }
                for metric_name, value in row_results[variant].items():
                    head_values[key][f"{variant}_{metric_name}"].append(value)
                head_values[key][
                    f"{variant}_slot_{row['position_slot']}_stability"
                ].append(own_stability)

            specificity_delta = (
                row_results["real"]["specificity"]
                - row_results["subspace_control"]["specificity"]
            )
            sentence_layer_deltas[(row["sentence_index"], layer)].append(
                specificity_delta
            )
            oriented_cosine = polarities[key] * row["full_logit_cosine"]
            head_values[key]["crossfit_oriented_cosine"].append(oriented_cosine)
            head_values[key]["crossfit_polarity_flip"].append(
                float(oriented_cosine < 0)
            )

    per_head_rows = []
    for layer in range(n_layers):
        for head in range(n_heads):
            values = head_values[(layer, head)]
            row: dict[str, Any] = {
                "layer": layer,
                "head": head,
                "n_crossfit_observations": len(values["real_stability"]),
            }
            for metric_name, samples in sorted(values.items()):
                row[f"mean_{metric_name}"] = float(np.mean(samples))
            row["mean_specificity_delta_vs_subspace_control"] = (
                row["mean_real_specificity"]
                - row["mean_subspace_control_specificity"]
            )
            per_head_rows.append(row)

    bootstrap_generator = np.random.default_rng(SEED + 101)
    permutation_generator = np.random.default_rng(SEED + 102)
    per_layer_rows = []
    raw_p_values: dict[int, float] = {}
    for layer in range(n_layers):
        head_rows = [row for row in per_head_rows if row["layer"] == layer]
        sentence_values = np.asarray(
            [
                np.mean(sentence_layer_deltas[(sentence_index, layer)])
                for sentence_index in sentence_indices
            ]
        )
        ci_low, ci_high = _bootstrap_interval(
            sentence_values,
            generator=bootstrap_generator,
            draws=bootstrap_draws,
        )
        observed_mean = float(sentence_values.mean())
        signs = permutation_generator.choice(
            (-1.0, 1.0), size=(bootstrap_draws, len(sentence_values))
        )
        null_means = (signs * sentence_values).mean(axis=1)
        raw_p_value = float(
            (np.count_nonzero(null_means >= observed_mean) + 1)
            / (bootstrap_draws + 1)
        )
        raw_p_values[layer] = raw_p_value
        per_layer_rows.append(
            {
                "layer": layer,
                "mean_real_stability": float(
                    np.mean([row["mean_real_stability"] for row in head_rows])
                ),
                "mean_real_specificity": float(
                    np.mean([row["mean_real_specificity"] for row in head_rows])
                ),
                "mean_subspace_control_stability": float(
                    np.mean(
                        [
                            row["mean_subspace_control_stability"]
                            for row in head_rows
                        ]
                    )
                ),
                "mean_subspace_control_specificity": float(
                    np.mean(
                        [
                            row["mean_subspace_control_specificity"]
                            for row in head_rows
                        ]
                    )
                ),
                "mean_specificity_delta_vs_subspace_control": float(
                    np.mean(
                        [
                            row["mean_specificity_delta_vs_subspace_control"]
                            for row in head_rows
                        ]
                    )
                ),
                "mean_real_retrieval_accuracy": float(
                    np.mean(
                        [row["mean_real_retrieval_correct"] for row in head_rows]
                    )
                ),
                "mean_subspace_control_retrieval_accuracy": float(
                    np.mean(
                        [
                            row["mean_subspace_control_retrieval_correct"]
                            for row in head_rows
                        ]
                    )
                ),
                "mean_crossfit_oriented_cosine": float(
                    np.mean(
                        [row["mean_crossfit_oriented_cosine"] for row in head_rows]
                    )
                ),
                "mean_crossfit_polarity_flip": float(
                    np.mean(
                        [row["mean_crossfit_polarity_flip"] for row in head_rows]
                    )
                ),
                "specificity_delta_sentence_bootstrap_ci_low": ci_low,
                "specificity_delta_sentence_bootstrap_ci_high": ci_high,
                "specificity_delta_sign_flip_p_raw": raw_p_value,
            }
        )

    adjusted_p_values = _holm_adjust(raw_p_values)
    significant_layers = []
    for row in per_layer_rows:
        layer = row["layer"]
        row["specificity_delta_sign_flip_p_holm"] = adjusted_p_values[layer]
        if (
            row["mean_specificity_delta_vs_subspace_control"] > 0
            and adjusted_p_values[layer] < 0.05
        ):
            significant_layers.append(layer)
    onset_layer = next(
        (
            layer
            for layer in range(n_layers - 1)
            if layer in significant_layers and layer + 1 in significant_layers
        ),
        None,
    )
    summary = {
        "dictionary_size_per_sign": dictionary_size,
        "top_k_per_sign": len(observation_rows[0]["promote_token_ids"]),
        "split": {
            "first_half_train": sentence_indices[:midpoint],
            "second_half_train": sentence_indices[midpoint:],
            "symmetric_crossfit": True,
        },
        "specificity_definition": (
            "own signed (consistent-minus-flipped) dictionary coverage minus "
            "the mean coverage under the other 11 heads in the same layer"
        ),
        "retrieval_chance": 1.0 / n_heads,
        "cluster_unit": "sentence",
        "multiple_comparison": "Holm over 12 layerwise cluster sign-flip p-values",
        "holm_significant_layers": significant_layers,
        "provisional_onset_layer": onset_layer,
    }
    return per_head_rows, per_layer_rows, dictionary_records, summary


def run_logit_lens_sweep(
    *,
    sentences_path: Path,
    output_dir: Path,
    n_sentences: int,
    positions_per_sentence: int,
    position_strategy: str,
    top_k: int,
    noise_fraction: float,
    dictionary_size: int,
    threads: int,
    bootstrap_draws: int,
    cache_dir: Path,
    local_files_only: bool,
) -> dict[str, Any]:
    start_time = time.monotonic()
    torch.set_num_threads(threads)
    raw_sentences = sentences_path.read_bytes()
    sentences = json.loads(raw_sentences)
    if not isinstance(sentences, list) or not all(
        isinstance(sentence, str) for sentence in sentences
    ):
        raise ValueError("sentence corpus must be a JSON list of strings")
    if not 1 <= n_sentences <= len(sentences):
        raise ValueError(
            f"n_sentences must be in [1, {len(sentences)}], got {n_sentences}"
        )
    if positions_per_sentence < 2:
        raise ValueError("positions_per_sentence must be at least two for shuffling")
    if top_k <= 0 or 2 * top_k > 50257:
        raise ValueError("top_k must be positive and leave disjoint signed sets")
    if dictionary_size < top_k:
        raise ValueError("dictionary_size must be at least top_k")
    if not 0 < noise_fraction < 1:
        raise ValueError("noise_fraction must lie strictly between zero and one")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if type(model).__name__ != "GPT2LMHeadModel":
        raise TypeError(f"expected GPT2LMHeadModel, got {type(model).__name__}")
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("this bounded experiment is preregistered for CPU")
    n_layers = model.config.n_layer
    n_heads = model.config.n_head
    d_model = model.config.n_embd
    vocab_size = model.config.vocab_size
    if len(tokenizer) != vocab_size:
        raise ValueError(
            f"tokenizer/model vocabulary mismatch: {len(tokenizer)} vs {vocab_size}"
        )
    if 2 * top_k > vocab_size:
        raise ValueError("top_k is too large for this model vocabulary")

    lexical_mask = _lexical_vocabulary_mask(tokenizer)
    unembedding = model.lm_head.weight.detach()
    captured: dict[int, torch.Tensor] = {}
    handles = _register_projection_input_hooks(model, captured)
    output_weights = torch.stack(
        [
            block.attn.c_proj.weight.detach().reshape(
                n_heads, d_model // n_heads, d_model
            )
            for block in model.transformer.h
        ]
    )
    observation_rows: list[dict[str, Any]] = []
    processed_sentence_indices: list[int] = []
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    try:
        for sentence_index, sentence in enumerate(sentences[:n_sentences]):
            encoded = tokenizer(
                sentence,
                return_tensors="pt",
                truncation=True,
                max_length=128,
            )
            input_ids = encoded.input_ids
            seq_len = input_ids.shape[1]
            query_positions = _query_positions(
                seq_len,
                count=positions_per_sentence,
                strategy=position_strategy,
            )
            n_positions = len(query_positions)
            captured.clear()
            with torch.inference_mode():
                outputs = model(input_ids=input_ids, use_cache=False)
            if set(captured) != set(range(n_layers)):
                raise RuntimeError(
                    f"projection hooks fired for {sorted(captured)}, "
                    "expected all layers"
                )

            head_by_layer = []
            for layer, block in enumerate(model.transformer.h):
                head_by_layer.append(
                    head_results_from_c_proj_input(
                        captured[layer][0, query_positions],
                        block.attn.c_proj.weight.detach(),
                        n_heads,
                    )
                )
            head_tensor = torch.stack(head_by_layer, dim=0).permute(1, 0, 2, 3)
            head_vectors = head_tensor.reshape(
                n_positions * n_layers * n_heads, d_model
            )
            layer_ids = torch.arange(n_layers).repeat_interleave(n_heads).repeat(
                n_positions
            )
            head_ids = torch.arange(n_heads).repeat(n_layers).repeat(n_positions)
            position_slots = torch.arange(n_positions).repeat_interleave(
                n_layers * n_heads
            )
            full_scores = outputs.logits[0, query_positions][position_slots]
            target_ids = input_ids[0, query_positions + 1][position_slots]

            head_norms = torch.linalg.vector_norm(head_vectors, dim=1, keepdim=True)
            observation_weights = output_weights.reshape(
                n_layers * n_heads, d_model // n_heads, d_model
            ).repeat(n_positions, 1, 1)
            latent_control = torch.randn(
                head_vectors.shape[0],
                d_model // n_heads,
                generator=generator,
                dtype=head_vectors.dtype,
            )
            controls = torch.einsum(
                "nd,ndo->no", latent_control, observation_weights
            )
            controls = controls / torch.linalg.vector_norm(
                controls, dim=1, keepdim=True
            ).clamp_min(torch.finfo(controls.dtype).tiny)
            controls = controls * head_norms
            position_shuffle_controls = torch.roll(
                head_tensor, shifts=1, dims=0
            ).reshape_as(head_vectors)
            position_shuffle_controls = position_shuffle_controls / (
                torch.linalg.vector_norm(
                    position_shuffle_controls, dim=1, keepdim=True
                ).clamp_min(torch.finfo(position_shuffle_controls.dtype).tiny)
            )
            position_shuffle_controls = position_shuffle_controls * head_norms
            noise = torch.randn(
                head_vectors.shape, generator=generator, dtype=head_vectors.dtype
            )
            noise = noise / torch.linalg.vector_norm(
                noise, dim=1, keepdim=True
            ).clamp_min(torch.finfo(noise.dtype).tiny)
            perturbed = head_vectors + noise_fraction * head_norms * noise

            with torch.inference_mode():
                real_scores = head_vectors @ unembedding.T
                control_scores = controls @ unembedding.T
                position_shuffle_scores = position_shuffle_controls @ unembedding.T
                perturbed_scores = perturbed @ unembedding.T
                real_metrics, real_top, real_bottom = _score_metrics(
                    real_scores,
                    full_scores,
                    target_ids,
                    top_k=top_k,
                    lexical_mask=lexical_mask,
                )
                control_metrics, control_top, control_bottom = _score_metrics(
                    control_scores,
                    full_scores,
                    target_ids,
                    top_k=top_k,
                    lexical_mask=lexical_mask,
                )
                position_shuffle_metrics, _, _ = _score_metrics(
                    position_shuffle_scores,
                    full_scores,
                    target_ids,
                    top_k=top_k,
                    lexical_mask=lexical_mask,
                )
                perturbed_centered = perturbed_scores - perturbed_scores.mean(
                    dim=1, keepdim=True
                )
                perturbed_top = torch.topk(
                    perturbed_centered, top_k, dim=1
                ).indices
                perturbed_bottom = torch.topk(
                    -perturbed_centered, top_k, dim=1
                ).indices
                signed_jaccard = 0.5 * (
                    _jaccard(real_top, perturbed_top)
                    + _jaccard(real_bottom, perturbed_bottom)
                )

            metric_arrays = {
                name: values.cpu().numpy() for name, values in real_metrics.items()
            }
            control_arrays = {
                name: values.cpu().numpy()
                for name, values in control_metrics.items()
            }
            position_shuffle_arrays = {
                name: values.cpu().numpy()
                for name, values in position_shuffle_metrics.items()
            }
            stability_array = signed_jaccard.cpu().numpy()
            for row_index in range(head_vectors.shape[0]):
                row: dict[str, Any] = {
                    "sentence_index": sentence_index,
                    "position_slot": int(position_slots[row_index]),
                    "query_token_index": int(
                        query_positions[position_slots[row_index]]
                    ),
                    "layer": int(layer_ids[row_index]),
                    "head": int(head_ids[row_index]),
                }
                for metric_name, values in metric_arrays.items():
                    row[metric_name] = float(values[row_index])
                    row[f"control_{metric_name}"] = float(
                        control_arrays[metric_name][row_index]
                    )
                    row[f"position_shuffle_control_{metric_name}"] = float(
                        position_shuffle_arrays[metric_name][row_index]
                    )
                row["signed_topk_jaccard_at_noise"] = float(
                    stability_array[row_index]
                )
                row["promote_token_ids"] = tuple(
                    int(token_id) for token_id in real_top[row_index]
                )
                row["suppress_token_ids"] = tuple(
                    int(token_id) for token_id in real_bottom[row_index]
                )
                row["control_promote_token_ids"] = tuple(
                    int(token_id) for token_id in control_top[row_index]
                )
                row["control_suppress_token_ids"] = tuple(
                    int(token_id) for token_id in control_bottom[row_index]
                )
                observation_rows.append(row)
            processed_sentence_indices.append(sentence_index)

            del (
                control_scores,
                controls,
                full_scores,
                head_vectors,
                latent_control,
                noise,
                observation_weights,
                outputs,
                perturbed,
                perturbed_scores,
                position_shuffle_controls,
                position_shuffle_scores,
                real_scores,
            )
    finally:
        for handle in handles:
            handle.remove()
        captured.clear()

    if len(processed_sentence_indices) != n_sentences:
        raise RuntimeError(
            f"processed {len(processed_sentence_indices)} of {n_sentences} sentences"
        )
    metric_names = list(real_metrics)
    grouped_heads: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    grouped_layers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in observation_rows:
        grouped_heads[(row["layer"], row["head"])].append(row)
        grouped_layers[row["layer"]].append(row)

    per_head_rows = []
    for (layer, head), rows in sorted(grouped_heads.items()):
        summary: dict[str, Any] = {
            "layer": layer,
            "head": head,
            "n_observations": len(rows),
        }
        for metric_name in metric_names:
            real = np.asarray([row[metric_name] for row in rows])
            control = np.asarray([row[f"control_{metric_name}"] for row in rows])
            position_control = np.asarray(
                [row[f"position_shuffle_control_{metric_name}"] for row in rows]
            )
            summary[f"mean_{metric_name}"] = float(real.mean())
            summary[f"median_{metric_name}"] = float(np.median(real))
            summary[f"mean_control_{metric_name}"] = float(control.mean())
            summary[f"mean_delta_{metric_name}"] = float((real - control).mean())
            summary[f"mean_position_shuffle_control_{metric_name}"] = float(
                position_control.mean()
            )
            summary[f"mean_position_shuffle_delta_{metric_name}"] = float(
                (real - position_control).mean()
            )
        summary["mean_signed_topk_jaccard_at_noise"] = float(
            np.mean([row["signed_topk_jaccard_at_noise"] for row in rows])
        )
        per_head_rows.append(summary)

    bootstrap_generator = np.random.default_rng(SEED)
    per_layer_rows = []
    sentence_layer_primary_deltas: dict[int, list[float]] = {}
    for layer, rows in sorted(grouped_layers.items()):
        summary = {"layer": layer, "n_observations": len(rows)}
        for metric_name in metric_names:
            real = np.asarray([row[metric_name] for row in rows])
            control = np.asarray([row[f"control_{metric_name}"] for row in rows])
            position_control = np.asarray(
                [row[f"position_shuffle_control_{metric_name}"] for row in rows]
            )
            summary[f"mean_{metric_name}"] = float(real.mean())
            summary[f"median_{metric_name}"] = float(np.median(real))
            summary[f"mean_control_{metric_name}"] = float(control.mean())
            summary[f"mean_delta_{metric_name}"] = float((real - control).mean())
            summary[f"mean_position_shuffle_control_{metric_name}"] = float(
                position_control.mean()
            )
            summary[f"mean_position_shuffle_delta_{metric_name}"] = float(
                (real - position_control).mean()
            )
        summary["mean_signed_topk_jaccard_at_noise"] = float(
            np.mean([row["signed_topk_jaccard_at_noise"] for row in rows])
        )
        layer_head_rows = [row for row in per_head_rows if row["layer"] == layer]
        summary[
            "fraction_heads_primary_mean_above_position_shuffle_mean"
        ] = float(
            np.mean(
                [
                    row[f"mean_{ABSOLUTE_COSINE_DIAGNOSTIC_METRIC}"]
                    > row[
                        f"mean_position_shuffle_control_"
                        f"{ABSOLUTE_COSINE_DIAGNOSTIC_METRIC}"
                    ]
                    for row in layer_head_rows
                ]
            )
        )
        per_sentence = []
        for sentence_index in processed_sentence_indices:
            sentence_rows = [
                row for row in rows if row["sentence_index"] == sentence_index
            ]
            per_sentence.append(
                float(
                    np.mean(
                        [
                            row[ABSOLUTE_COSINE_DIAGNOSTIC_METRIC]
                            - row[
                                f"position_shuffle_control_"
                                f"{ABSOLUTE_COSINE_DIAGNOSTIC_METRIC}"
                            ]
                            for row in sentence_rows
                        ]
                    )
                )
            )
        sentence_layer_primary_deltas[layer] = per_sentence
        low, high = _bootstrap_interval(
            np.asarray(per_sentence),
            generator=bootstrap_generator,
            draws=bootstrap_draws,
        )
        summary["primary_delta_sentence_bootstrap_ci_low"] = low
        summary["primary_delta_sentence_bootstrap_ci_high"] = high
        per_layer_rows.append(summary)

    positive_layers = {
        row["layer"]
        for row in per_layer_rows
        if row["primary_delta_sentence_bootstrap_ci_low"] > 0
    }
    onset_layer = next(
        (
            layer
            for layer in range(n_layers - 1)
            if layer in positive_layers and layer + 1 in positive_layers
        ),
        None,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    per_head_path = output_dir / "per_head.csv"
    per_layer_path = output_dir / "per_layer.csv"
    _write_csv(per_head_path, per_head_rows)
    _write_csv(per_layer_path, per_layer_rows)
    target_path = output_dir / "signed_token_targets.jsonl"
    with target_path.open("w") as handle:
        for row in observation_rows:
            target_record = {
                "sentence_index": row["sentence_index"],
                "position_slot": row["position_slot"],
                "query_token_index": row["query_token_index"],
                "layer": row["layer"],
                "head": row["head"],
                "promote_token_ids": row["promote_token_ids"],
                "suppress_token_ids": row["suppress_token_ids"],
                "subspace_control_promote_token_ids": row[
                    "control_promote_token_ids"
                ],
                "subspace_control_suppress_token_ids": row[
                    "control_suppress_token_ids"
                ],
            }
            handle.write(json.dumps(target_record, sort_keys=True) + "\n")

    dictionary_summaries = {}
    dictionary_artifacts = {}
    for candidate_size in sorted({top_k, 2 * top_k, dictionary_size}):
        (
            dictionary_head_rows,
            dictionary_layer_rows,
            dictionary_records,
            dictionary_summary,
        ) = _analyze_signed_dictionaries(
            observation_rows,
            n_layers=n_layers,
            n_heads=n_heads,
            dictionary_size=candidate_size,
            bootstrap_draws=bootstrap_draws,
        )
        suffix = f"k{candidate_size}"
        dictionary_head_path = output_dir / f"signed_dictionary_per_head_{suffix}.csv"
        dictionary_layer_path = (
            output_dir / f"signed_dictionary_per_layer_{suffix}.csv"
        )
        dictionary_path = output_dir / f"crossfit_dictionaries_{suffix}.json"
        _write_csv(dictionary_head_path, dictionary_head_rows)
        _write_csv(dictionary_layer_path, dictionary_layer_rows)
        dictionary_path.write_text(
            json.dumps(dictionary_records, indent=2, sort_keys=True) + "\n"
        )
        dictionary_summaries[str(candidate_size)] = dictionary_summary
        dictionary_artifacts[str(candidate_size)] = {
            "per_head": str(dictionary_head_path),
            "per_layer": str(dictionary_layer_path),
            "dictionaries": str(dictionary_path),
        }
    summary = {
        "schema_version": 1,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Exploratory GPT-2-small raw-linear OV logit-lens pilot. It does not "
            "establish semantic correctness, causal faithfulness, or sparse J-space."
        ),
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "class": type(model).__name__,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_model": d_model,
            "vocab_size": vocab_size,
            "dtype": str(next(model.parameters()).dtype),
            "device": str(next(model.parameters()).device),
        },
        "environment": {
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "cuda_available": torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
        },
        "corpus": {
            "path": str(sentences_path),
            "sha256": hashlib.sha256(raw_sentences).hexdigest(),
            "selected_sentence_indices": processed_sentence_indices,
            "positions_per_sentence": positions_per_sentence,
            "position_strategy": position_strategy,
        },
        "method": {
            "readout": "centered raw head_result @ tied unembedding.T",
            "query_positions": (
                "evenly spaced interior next-token pairs"
                if position_strategy == "interior"
                else "last available next-token pairs"
            ),
            "top_k_per_sign": top_k,
            "smallness_metric": (
                f"participation ratio and centered-score energy in top {2 * top_k} "
                "absolute vocabulary coordinates"
            ),
            "stability_noise_fraction_of_head_l2": noise_fraction,
            "controls": {
                "head_subspace": (
                    "one deterministic random coefficient vector passed through "
                    "the same head W_O and norm-matched per observation"
                ),
                "position_shuffle": (
                    "cyclic shift across the selected query positions within each "
                    "sentence/head, then norm-match; primary context-alignment null"
                ),
            },
            "absolute_cosine_diagnostic_metric": (
                ABSOLUTE_COSINE_DIAGNOSTIC_METRIC
            ),
            "absolute_cosine_diagnostic_control": "position_shuffle",
            "absolute_cosine_diagnostic_onset_rule": (
                "first of two consecutive layers whose sentence-bootstrap 95% CI "
                "for real-minus-control diagnostic metric is strictly positive"
            ),
            "bootstrap_draws": bootstrap_draws,
        },
        "counts": {
            "sentences": len(processed_sentence_indices),
            "positions": len(processed_sentence_indices) * positions_per_sentence,
            "heads": n_layers * n_heads,
            "observations": len(observation_rows),
        },
        "result": {
            "absolute_cosine_position_shuffle_diagnostic": {
                "onset_layer": onset_layer,
                "positive_ci_layers": sorted(positive_layers),
                "sentence_layer_deltas": sentence_layer_primary_deltas,
                "warning": (
                    "Absolute cosine discards polarity and is not the primary "
                    "programmability result."
                ),
            },
            "signed_dictionary_crossfit_by_size": dictionary_summaries,
        },
        "artifacts": {
            "per_head": str(per_head_path),
            "per_layer": str(per_layer_path),
            "signed_token_targets": str(target_path),
            "signed_dictionary_sweep": dictionary_artifacts,
        },
        "runtime_seconds": time.monotonic() - start_time,
    }
    summary_path = output_dir / "summary.json"
    summary["artifacts"]["summary"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sentences",
        type=Path,
        default=Path("data/generic_sentences.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/experiments/gpt2_logit_lens_pilot"),
    )
    parser.add_argument("--n-sentences", type=int, default=12)
    parser.add_argument("--positions-per-sentence", type=int, default=4)
    parser.add_argument(
        "--position-strategy",
        choices=("terminal", "interior"),
        default="terminal",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dictionary-size", type=int, default=50)
    parser.add_argument("--noise-fraction", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    cache_value = os.environ.get("HF_HUB_CACHE")
    data_root = os.environ.get("OV_PROBE_DATA_ROOT")
    if not cache_value or not data_root:
        raise SystemExit("source scripts/session_env.sh before running this experiment")
    cache_dir = Path(cache_value).resolve()
    if not cache_dir.is_relative_to(Path(data_root).resolve()):
        raise SystemExit(f"HF_HUB_CACHE must be below OV_PROBE_DATA_ROOT: {cache_dir}")
    summary = run_logit_lens_sweep(
        sentences_path=args.sentences,
        output_dir=args.output_dir,
        n_sentences=args.n_sentences,
        positions_per_sentence=args.positions_per_sentence,
        position_strategy=args.position_strategy,
        top_k=args.top_k,
        noise_fraction=args.noise_fraction,
        dictionary_size=args.dictionary_size,
        threads=args.threads,
        bootstrap_draws=args.bootstrap_draws,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
