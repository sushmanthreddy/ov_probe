"""Project the causal router experiment into vocabulary-score derivative space.

The source experiment differentiates the sum of GPT-2's final-LayerNorm
outputs over the suffix.  The LM head is linear, so multiplying those measured
and predicted vectors by the tied unembedding is an exact linear projection.
The measured reference remains a central finite-difference estimate at
epsilon 0.05.  This analysis retains only aggregate metrics and top-k token-set
overlap; full vocabulary vectors are released after each site.  Its target is
the sum of suffix-position logit sensitivities, not a single next-token logit
or a generated continuation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    _atomic_csv,
    _atomic_json,
)
from ovprobe.gpt2_jacobian_gpu_experiment import (
    MODEL_ID,
    MODEL_REVISION,
    _prediction_metrics,
)
from ovprobe.gpt2_trained_local_j_mixture_gpu_experiment import (
    QUERY_POSITIONS,
    SOURCE_LAYERS,
    _mixture_matrix,
    _router_weights,
)
from ovprobe.source_site import transport_residual


ANALYSIS_NAME = "gpt2-trained-local-j-mixture-causal-logits-v2"
EPSILON = 0.05
TOP_K = 10
RECONSTRUCTION_MAX_ABS_TOLERANCE = 3e-5
LOGIT_ORACLE_MIN_MEDIAN_COSINE = 0.99
LOGIT_ORACLE_MAX_MEDIAN_RELATIVE_L2 = 0.05


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def _residual_key(values: dict[str, Any]) -> tuple[str, int, int, int, str, str]:
    return (
        str(values["block_id"]),
        int(values["layer"]),
        int(values["query_position"]),
        int(values["head"]),
        str(values["component_kind"]),
        str(values["predictor"]),
    )


def _load_residual_reference(
    path: Path,
) -> dict[tuple[str, int, int, int, str, str], dict[str, str]]:
    with path.open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if abs(float(row["epsilon"]) - EPSILON) < 1e-12
        ]
    reference = {_residual_key(row): row for row in rows}
    if len(reference) != len(rows):
        raise RuntimeError("duplicate residual-space reference keys")
    return reference


def _validate_jacobian_payload(
    payload: dict[str, Any], *, block_id: str, fingerprint: str
) -> None:
    if payload.get("call_id") != f"suffix_local_jacobian_{block_id}":
        raise RuntimeError(f"Jacobian call mismatch for {block_id}")
    if payload.get("protocol_fingerprint") != fingerprint:
        raise RuntimeError(f"Jacobian fingerprint mismatch for {block_id}")
    if payload.get("seq_len") != 64:
        raise RuntimeError(f"Jacobian sequence length mismatch for {block_id}")
    if payload.get("target") != "sum(transformer.ln_f output[:, q:, :])":
        raise RuntimeError(f"Jacobian target mismatch for {block_id}")
    if payload.get("source") != "transformer.h[layer].ln_2 input at q":
        raise RuntimeError(f"Jacobian source mismatch for {block_id}")
    for layer in SOURCE_LAYERS:
        for query in QUERY_POSITIONS:
            matrix = payload["jacobians"][layer][query]
            if matrix.shape != (768, 768) or not bool(torch.isfinite(matrix).all()):
                raise RuntimeError(
                    f"invalid Jacobian for {block_id}/layer{layer}/q{query}"
                )
            context = payload["contexts"][layer][query]
            if set(context) != {"query", "suffix"}:
                raise RuntimeError(
                    f"invalid context keys for {block_id}/layer{layer}/q{query}"
                )
            if any(
                value.shape != (768,) or not bool(torch.isfinite(value).all())
                for value in context.values()
            ):
                raise RuntimeError(
                    f"invalid context for {block_id}/layer{layer}/q{query}"
                )


def _audit_residual_reconstruction(
    *,
    records: list[dict[str, Any]],
    predictions: dict[str, torch.Tensor],
    empirical: torch.Tensor,
    reference: dict[tuple[str, int, int, int, str, str], dict[str, str]],
    seen: set[tuple[str, int, int, int, str, str]],
    max_differences: dict[str, float],
) -> int:
    compared = 0
    fields = (
        "relative_l2_error",
        "cosine",
        "prediction_l2_norm",
        "empirical_l2_norm",
    )
    for component_index, record in enumerate(records):
        for predictor, prediction_batch in predictions.items():
            key = _residual_key({**record, "predictor": predictor})
            if key not in reference:
                raise RuntimeError(f"missing residual-space reference row: {key}")
            if key in seen:
                raise RuntimeError(f"duplicate reconstructed residual row: {key}")
            seen.add(key)
            observed = _prediction_metrics(
                prediction_batch[component_index], empirical[component_index]
            )
            expected = reference[key]
            for field in fields:
                difference = abs(observed[field] - float(expected[field]))
                max_differences[field] = max(max_differences[field], difference)
                if difference > RECONSTRUCTION_MAX_ABS_TOLERANCE:
                    raise RuntimeError(
                        f"residual reconstruction drift for {key}/{field}: "
                        f"{difference} > {RECONSTRUCTION_MAX_ABS_TOLERANCE}"
                    )
                compared += 1
    return compared


def _predictors_for_site(
    *,
    block_id: str,
    shuffled_context_block: str,
    layer: int,
    query: int,
    vectors: torch.Tensor,
    train_ids: list[str],
    jacobians: dict[str, dict[int, dict[int, torch.Tensor]]],
    contexts: dict[str, dict[int, dict[int, dict[str, torch.Tensor]]]],
    mode: str,
    temperature: float,
) -> dict[str, torch.Tensor]:
    expert_contexts = [contexts[key][layer][query] for key in train_ids]
    weights, similarities = _router_weights(
        contexts[block_id][layer][query],
        expert_contexts,
        mode=mode,
        temperature=temperature,
    )
    expert_matrices = [jacobians[key][layer][query] for key in train_ids]
    router = _mixture_matrix(weights, expert_matrices)
    uniform = torch.stack(expert_matrices).mean(0)
    nearest = expert_matrices[int(torch.argmax(similarities))]

    wrong_query = QUERY_POSITIONS[1 - QUERY_POSITIONS.index(query)]
    wrong_q_average = torch.stack(
        [jacobians[key][layer][wrong_query] for key in train_ids]
    ).mean(0)
    wrong_context_weights, _ = _router_weights(
        contexts[block_id][layer][wrong_query],
        expert_contexts,
        mode=mode,
        temperature=temperature,
    )
    wrong_context = _mixture_matrix(wrong_context_weights, expert_matrices)
    shuffled_weights, _ = _router_weights(
        contexts[shuffled_context_block][layer][query],
        expert_contexts,
        mode=mode,
        temperature=temperature,
    )
    shuffled = _mixture_matrix(shuffled_weights, expert_matrices)
    oracle = jacobians[block_id][layer][query]
    return {
        "context_softmax_router": transport_residual(vectors, router),
        "train_q_average_uniform": transport_residual(vectors, uniform),
        "nearest_context_expert": transport_residual(vectors, nearest),
        "wrong_q_train_average": transport_residual(vectors, wrong_q_average),
        "wrong_q_context_router": transport_residual(vectors, wrong_context),
        "shuffled_prompt_context_router": transport_residual(vectors, shuffled),
        "raw_identity_j_eq_i": vectors,
        "test_local_j_oracle": transport_residual(vectors, oracle),
    }


def _vocabulary_metrics(
    predictions: dict[str, torch.Tensor],
    empirical: torch.Tensor,
    centered_unembedding: torch.Tensor,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    names = list(predictions)
    vectors = torch.cat(
        [predictions[name] for name in names] + [empirical], dim=0
    ).to(centered_unembedding)
    scores = vectors @ centered_unembedding.T
    n_cases = len(empirical)
    predicted_scores = scores[:-n_cases].reshape(len(names), n_cases, -1)
    empirical_scores = scores[-n_cases:]

    empirical_norm = torch.linalg.vector_norm(empirical_scores, dim=1)
    empirical_energy = empirical_scores.square().sum(dim=1).clamp_min(
        torch.finfo(empirical_scores.dtype).tiny
    )
    empirical_fourth = empirical_scores.square().square().sum(dim=1).clamp_min(
        torch.finfo(empirical_scores.dtype).tiny
    )
    empirical_top_abs = torch.topk(empirical_scores.abs(), 2 * TOP_K, dim=1).values
    empirical_top = torch.topk(empirical_scores, TOP_K, dim=1).indices
    empirical_bottom = torch.topk(-empirical_scores, TOP_K, dim=1).indices
    empirical_signed_energy = (
        empirical_scores.gather(1, empirical_top).square().sum(dim=1)
        + empirical_scores.gather(1, empirical_bottom).square().sum(dim=1)
    )
    actual = {
        "vocabulary_participation_ratio": empirical_energy.square()
        / empirical_fourth,
        "top_20_energy_fraction": empirical_top_abs.square().sum(dim=1)
        / empirical_energy,
        "signed_20_energy_fraction": empirical_signed_energy / empirical_energy,
    }

    metrics: dict[str, dict[str, torch.Tensor]] = {}
    for method_index, name in enumerate(names):
        prediction = predicted_scores[method_index]
        difference = prediction - empirical_scores
        prediction_norm = torch.linalg.vector_norm(prediction, dim=1)
        cosine = (prediction * empirical_scores).sum(dim=1) / (
            prediction_norm * empirical_norm
        ).clamp_min(torch.finfo(prediction.dtype).tiny)
        relative_l2 = torch.linalg.vector_norm(difference, dim=1) / (
            empirical_norm.clamp_min(torch.finfo(prediction.dtype).tiny)
        )
        top = torch.topk(prediction, TOP_K, dim=1).indices
        bottom = torch.topk(-prediction, TOP_K, dim=1).indices
        top_intersection = (
            (top[:, :, None] == empirical_top[:, None, :]).any(dim=2).sum(dim=1)
        )
        bottom_intersection = (
            (bottom[:, :, None] == empirical_bottom[:, None, :])
            .any(dim=2)
            .sum(dim=1)
        )
        reversed_top = (
            (top[:, :, None] == empirical_bottom[:, None, :]).any(dim=2).sum(dim=1)
        )
        reversed_bottom = (
            (bottom[:, :, None] == empirical_top[:, None, :]).any(dim=2).sum(dim=1)
        )
        prediction_energy = prediction.square().sum(dim=1).clamp_min(
            torch.finfo(prediction.dtype).tiny
        )
        prediction_fourth = prediction.square().square().sum(dim=1).clamp_min(
            torch.finfo(prediction.dtype).tiny
        )
        prediction_top_abs = torch.topk(
            prediction.abs(), 2 * TOP_K, dim=1
        ).values
        predicted_set_empirical_energy = (
            empirical_scores.gather(1, top).square().sum(dim=1)
            + empirical_scores.gather(1, bottom).square().sum(dim=1)
        )
        empirical_at_predicted_top = empirical_scores.gather(1, top)
        empirical_at_predicted_bottom = empirical_scores.gather(1, bottom)
        sign_correct_empirical_energy = (
            empirical_at_predicted_top.clamp_min(0).square().sum(dim=1)
            + empirical_at_predicted_bottom.clamp_max(0).square().sum(dim=1)
        )
        wrong_sign_empirical_energy = (
            empirical_at_predicted_top.clamp_max(0).square().sum(dim=1)
            + empirical_at_predicted_bottom.clamp_min(0).square().sum(dim=1)
        )
        top_jaccard = top_intersection / (2 * TOP_K - top_intersection)
        bottom_jaccard = bottom_intersection / (2 * TOP_K - bottom_intersection)
        metrics[name] = {
            "centered_logit_cosine": cosine,
            "centered_logit_relative_l2_error": relative_l2,
            "promote_top10_overlap": top_intersection / TOP_K,
            "suppress_top10_overlap": bottom_intersection / TOP_K,
            "signed_top10_overlap": (top_intersection + bottom_intersection)
            / (2 * TOP_K),
            "signed_top10_jaccard": (top_jaccard + bottom_jaccard) / 2,
            "reversed_top10_overlap": (reversed_top + reversed_bottom)
            / (2 * TOP_K),
            "predicted_vocabulary_participation_ratio": (
                prediction_energy.square() / prediction_fourth
            ),
            "predicted_top_20_energy_fraction": (
                prediction_top_abs.square().sum(dim=1) / prediction_energy
            ),
            "predicted_signed20_empirical_energy_capture": (
                predicted_set_empirical_energy / empirical_energy
            ),
            "predicted_sign_correct_empirical_energy_capture": (
                sign_correct_empirical_energy / empirical_energy
            ),
            "predicted_wrong_sign_empirical_energy_capture": (
                wrong_sign_empirical_energy / empirical_energy
            ),
            "predicted_signed20_energy_capture_fraction_of_oracle": (
                predicted_set_empirical_energy
                / empirical_signed_energy.clamp_min(
                    torch.finfo(prediction.dtype).tiny
                )
            ),
        }
    del scores, predicted_scores, empirical_scores
    return metrics, actual


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "centered_logit_cosine",
        "centered_logit_relative_l2_error",
        "promote_top10_overlap",
        "suppress_top10_overlap",
        "signed_top10_overlap",
        "signed_top10_jaccard",
        "reversed_top10_overlap",
        "predicted_vocabulary_participation_ratio",
        "predicted_top_20_energy_fraction",
        "predicted_signed20_empirical_energy_capture",
        "predicted_sign_correct_empirical_energy_capture",
        "predicted_wrong_sign_empirical_energy_capture",
        "predicted_signed20_energy_capture_fraction_of_oracle",
    )

    def one(selected: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {"cases": len(selected)}
        for metric in metric_names:
            values = [float(row[metric]) for row in selected]
            result[f"mean_{metric}"] = statistics.fmean(values)
            result[f"median_{metric}"] = statistics.median(values)
        return result

    result = {}
    for predictor in sorted({str(row["predictor"]) for row in rows}):
        selected = [row for row in rows if row["predictor"] == predictor]
        result[predictor] = {
            **one(selected),
            "by_layer": {
                str(layer): one(
                    [row for row in selected if int(row["layer"]) == layer]
                )
                for layer in SOURCE_LAYERS
            },
            "by_query_position": {
                str(query): one(
                    [
                        row
                        for row in selected
                        if int(row["query_position"]) == query
                    ]
                )
                for query in QUERY_POSITIONS
            },
        }
    return result


def run_analysis(
    *,
    artifact_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
    source_experiment_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if any(
        len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
        for value in (analysis_source_commit, source_experiment_commit)
    ):
        raise RuntimeError("source commits must be full lowercase Git hashes")
    started = time.monotonic()
    config_path = artifact_dir / "config.json"
    history_path = artifact_dir / "training_history.json"
    source_summary_path = artifact_dir / "summary.json"
    config = json.loads(config_path.read_text())
    history = json.loads(history_path.read_text())
    source_summary = json.loads(source_summary_path.read_text())
    if config.get("model_id") != MODEL_ID:
        raise RuntimeError("source model ID mismatch")
    if config.get("model_revision") != MODEL_REVISION:
        raise RuntimeError("source model revision mismatch")
    if not source_summary["oracle_gate"]["passed"]:
        raise RuntimeError("source experiment oracle gate did not pass")
    fingerprint = str(config["protocol_fingerprint"])
    if history.get("protocol_fingerprint") != fingerprint:
        raise RuntimeError("training-history fingerprint mismatch")
    if source_summary.get("protocol_fingerprint") != fingerprint:
        raise RuntimeError("source-summary fingerprint mismatch")
    if tuple(config.get("source_layers", ())) != SOURCE_LAYERS:
        raise RuntimeError("source layer protocol mismatch")
    if tuple(config.get("query_positions", ())) != QUERY_POSITIONS:
        raise RuntimeError("query-position protocol mismatch")
    if EPSILON not in tuple(config.get("intervention_epsilons", ())):
        raise RuntimeError("analysis epsilon is absent from source protocol")

    split_ids = {
        split: [
            key for key, block in config["blocks"].items() if block["split"] == split
        ]
        for split in ("train", "validation", "test")
    }
    expected_split_counts = {"train": 12, "validation": 4, "test": 8}
    observed_split_counts = {key: len(value) for key, value in split_ids.items()}
    if observed_split_counts != expected_split_counts:
        raise RuntimeError(
            f"source split counts changed: {observed_split_counts}"
        )
    selected = history["selected"]
    mode = str(selected["context_mode"])
    temperature = float(selected["temperature"])
    if mode not in {"query", "query_suffix"} or temperature <= 0:
        raise RuntimeError("invalid selected router")
    source_selected = source_summary.get("selected_router", {})
    if (
        source_selected.get("context_mode") != mode
        or float(source_selected.get("temperature", -1.0)) != temperature
    ):
        raise RuntimeError("source-summary router selection mismatch")
    residual_path = artifact_dir / "heldout_metrics.csv"
    residual_reference = _load_residual_reference(residual_path)
    residual_seen: set[tuple[str, int, int, int, str, str]] = set()
    reconstruction_max_differences = {
        field: 0.0
        for field in (
            "relative_l2_error",
            "cosine",
            "prediction_l2_norm",
            "empirical_l2_norm",
        )
    }
    reconstruction_comparisons = 0
    checkpoints = artifact_dir / "checkpoints"
    jacobians = {}
    contexts = {}
    for block_id in config["blocks"]:
        payload = _checkpoint(checkpoints / "jacobians" / f"{block_id}.pt")
        _validate_jacobian_payload(
            payload, block_id=block_id, fingerprint=fingerprint
        )
        jacobians[block_id] = payload["jacobians"]
        contexts[block_id] = payload["contexts"]

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
    ).to("cuda").eval()
    model.requires_grad_(False)
    if (
        type(model).__name__ != "GPT2LMHeadModel"
        or model.config.n_layer != 12
        or model.config.n_head != 12
        or model.config.n_embd != 768
        or model.lm_head.weight.shape != (model.config.vocab_size, 768)
        or model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr()
    ):
        raise RuntimeError("analysis is fixed to tied-unembedding GPT-2-small")
    centered_unembedding = model.lm_head.weight.detach()
    centered_unembedding = centered_unembedding - centered_unembedding.mean(
        dim=0, keepdim=True
    )
    torch.cuda.reset_peak_memory_stats()

    rows: list[dict[str, Any]] = []
    test_ids = split_ids["test"]
    for test_index, block_id in enumerate(test_ids):
        shuffled_context_block = test_ids[(test_index + 1) % len(test_ids)]
        component_payload = _checkpoint(
            checkpoints / "components" / f"{block_id}.pt"
        )
        if component_payload.get("call_id") != f"natural_components_{block_id}":
            raise RuntimeError(f"component call mismatch for {block_id}")
        if component_payload.get("protocol_fingerprint") != fingerprint:
            raise RuntimeError(f"component fingerprint mismatch for {block_id}")
        components = component_payload["components"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records = components[layer][query]
                if len(records) != 36:
                    raise RuntimeError(
                        f"component count mismatch for {block_id}/layer{layer}/q{query}"
                    )
                vectors = torch.stack([record["tensor"] for record in records])
                if vectors.shape != (36, 768) or not bool(torch.isfinite(vectors).all()):
                    raise RuntimeError(
                        f"invalid components for {block_id}/layer{layer}/q{query}"
                    )
                predictions = _predictors_for_site(
                    block_id=block_id,
                    shuffled_context_block=shuffled_context_block,
                    layer=layer,
                    query=query,
                    vectors=vectors,
                    train_ids=split_ids["train"],
                    jacobians=jacobians,
                    contexts=contexts,
                    mode=mode,
                    temperature=temperature,
                )
                call_id = (
                    f"test_intervention_{block_id}_layer{layer}_q{query}_"
                    f"eps{EPSILON:g}"
                )
                intervention = _checkpoint(
                    checkpoints / "interventions" / f"{call_id}.pt"
                )
                if intervention.get("call_id") != call_id:
                    raise RuntimeError(f"intervention call mismatch for {call_id}")
                if intervention.get("protocol_fingerprint") != fingerprint:
                    raise RuntimeError(
                        f"intervention fingerprint mismatch for {call_id}"
                    )
                empirical = (intervention["plus"] - intervention["minus"]) / (
                    2 * EPSILON
                )
                if empirical.shape != vectors.shape:
                    raise RuntimeError(
                        f"empirical shape mismatch for {call_id}: "
                        f"{tuple(empirical.shape)} != {tuple(vectors.shape)}"
                    )
                if (
                    not bool(torch.isfinite(empirical).all())
                    or bool((torch.linalg.vector_norm(empirical, dim=1) == 0).any())
                ):
                    raise RuntimeError(f"invalid empirical target for {call_id}")
                reconstruction_comparisons += _audit_residual_reconstruction(
                    records=records,
                    predictions=predictions,
                    empirical=empirical,
                    reference=residual_reference,
                    seen=residual_seen,
                    max_differences=reconstruction_max_differences,
                )
                metric_batches, actual = _vocabulary_metrics(
                    predictions, empirical, centered_unembedding
                )
                for component_index, record in enumerate(records):
                    metadata = {
                        key: value for key, value in record.items() if key != "tensor"
                    }
                    for predictor, values in metric_batches.items():
                        rows.append(
                            {
                                **metadata,
                                "epsilon": EPSILON,
                                "predictor": predictor,
                                **{
                                    key: float(value[component_index])
                                    for key, value in values.items()
                                },
                                "empirical_vocabulary_participation_ratio": float(
                                    actual["vocabulary_participation_ratio"][
                                        component_index
                                    ]
                                ),
                                "empirical_top_20_energy_fraction": float(
                                    actual["top_20_energy_fraction"][component_index]
                                ),
                                "empirical_signed_20_energy_fraction": float(
                                    actual["signed_20_energy_fraction"][
                                        component_index
                                    ]
                                ),
                            }
                        )
                _atomic_csv(artifact_dir / "causal_logit_metrics.csv", rows)

    expected_cases = len(test_ids) * len(SOURCE_LAYERS) * len(QUERY_POSITIONS) * 36
    expected_rows = expected_cases * 8
    if len(rows) != expected_rows:
        raise RuntimeError(f"metric row count {len(rows)} != {expected_rows}")
    if residual_seen != set(residual_reference):
        raise RuntimeError(
            "residual reconstruction coverage mismatch: "
            f"seen={len(residual_seen)} reference={len(residual_reference)}"
        )

    aggregate = _aggregate(rows)
    actual_rows = [
        row for row in rows if row["predictor"] == "test_local_j_oracle"
    ]
    oracle = aggregate["test_local_j_oracle"]
    oracle_layer_passes = {
        str(layer): bool(
            oracle["by_layer"][str(layer)]["median_centered_logit_cosine"]
            >= LOGIT_ORACLE_MIN_MEDIAN_COSINE
            and oracle["by_layer"][str(layer)][
                "median_centered_logit_relative_l2_error"
            ]
            <= LOGIT_ORACLE_MAX_MEDIAN_RELATIVE_L2
        )
        for layer in SOURCE_LAYERS
    }
    logit_oracle_gate = {
        "passed": bool(
            oracle["median_centered_logit_cosine"]
            >= LOGIT_ORACLE_MIN_MEDIAN_COSINE
            and oracle["median_centered_logit_relative_l2_error"]
            <= LOGIT_ORACLE_MAX_MEDIAN_RELATIVE_L2
            and all(oracle_layer_passes.values())
        ),
        "thresholds": {
            "min_median_centered_logit_cosine": LOGIT_ORACLE_MIN_MEDIAN_COSINE,
            "max_median_centered_logit_relative_l2_error": (
                LOGIT_ORACLE_MAX_MEDIAN_RELATIVE_L2
            ),
        },
        "layer_passes": oracle_layer_passes,
        "metrics": {
            "median_centered_logit_cosine": oracle[
                "median_centered_logit_cosine"
            ],
            "median_centered_logit_relative_l2_error": oracle[
                "median_centered_logit_relative_l2_error"
            ],
            "by_layer": {
                str(layer): {
                    "median_centered_logit_cosine": oracle["by_layer"][
                        str(layer)
                    ]["median_centered_logit_cosine"],
                    "median_centered_logit_relative_l2_error": oracle[
                        "by_layer"
                    ][str(layer)]["median_centered_logit_relative_l2_error"],
                }
                for layer in SOURCE_LAYERS
            },
        },
    }
    source_files_sha256 = {
        "config": _sha256(config_path),
        "training_history": _sha256(history_path),
        "summary": _sha256(source_summary_path),
        "heldout_metrics": _sha256(residual_path),
    }
    analysis_source_sha256 = _sha256(Path(__file__))
    analysis_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "analysis_name": ANALYSIS_NAME,
                "analysis_source_commit": analysis_source_commit,
                "analysis_source_sha256": analysis_source_sha256,
                "source_experiment_commit": source_experiment_commit,
                "source_protocol_fingerprint": fingerprint,
                "source_files_sha256": source_files_sha256,
                "epsilon": EPSILON,
                "top_k_per_sign": TOP_K,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    metrics_path = artifact_dir / "causal_logit_metrics.csv"
    summary_path = artifact_dir / "causal_logit_summary.json"
    manifest_path = artifact_dir / "causal_logit_manifest.json"
    summary = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "source_protocol_fingerprint": fingerprint,
        "source_commits": {
            "analysis": analysis_source_commit,
            "source_experiment": source_experiment_commit,
        },
        "source_files_sha256": source_files_sha256,
        "analysis_source_sha256": analysis_source_sha256,
        "epsilon": EPSILON,
        "top_k_per_sign": TOP_K,
        "score_definition": (
            "center_over_vocabulary((predicted Jacobian derivative or epsilon-0.05 "
            "central finite difference of the suffix-summed final-ln_f state) "
            "@ tied GPT-2 unembedding.T)"
        ),
        "scope_note": (
            "Scores sum sensitivities over suffix positions t >= q; they are not "
            "a single next-token distribution or a generated continuation. "
            "Energy-capture fields are squared centered-logit derivative energy, "
            "not probability mass or behavior explained."
        ),
        "selected_router": {"context_mode": mode, "temperature": temperature},
        "counts": {"metric_rows": len(rows), "cases_per_predictor": len(actual_rows)},
        "residual_reconstruction_gate": {
            "passed": True,
            "absolute_tolerance": RECONSTRUCTION_MAX_ABS_TOLERANCE,
            "scalar_comparisons": reconstruction_comparisons,
            "max_absolute_differences": reconstruction_max_differences,
        },
        "logit_oracle_gate": logit_oracle_gate,
        "heldout": aggregate,
        "empirical_reduced_target_shape": {
            "median_vocabulary_participation_ratio": statistics.median(
                row["empirical_vocabulary_participation_ratio"] for row in actual_rows
            ),
            "median_top_20_energy_fraction": statistics.median(
                row["empirical_top_20_energy_fraction"] for row in actual_rows
            ),
            "median_signed_20_energy_fraction": statistics.median(
                row["empirical_signed_20_energy_fraction"]
                for row in actual_rows
            ),
            "by_layer": {
                str(layer): {
                    "median_vocabulary_participation_ratio": statistics.median(
                        row["empirical_vocabulary_participation_ratio"]
                        for row in actual_rows
                        if int(row["layer"]) == layer
                    ),
                    "median_top_20_energy_fraction": statistics.median(
                        row["empirical_top_20_energy_fraction"]
                        for row in actual_rows
                        if int(row["layer"]) == layer
                    ),
                    "median_signed_20_energy_fraction": statistics.median(
                        row["empirical_signed_20_energy_fraction"]
                        for row in actual_rows
                        if int(row["layer"]) == layer
                    ),
                }
                for layer in SOURCE_LAYERS
            },
            "by_query_position": {
                str(query): {
                    "median_vocabulary_participation_ratio": statistics.median(
                        row["empirical_vocabulary_participation_ratio"]
                        for row in actual_rows
                        if int(row["query_position"]) == query
                    ),
                    "median_top_20_energy_fraction": statistics.median(
                        row["empirical_top_20_energy_fraction"]
                        for row in actual_rows
                        if int(row["query_position"]) == query
                    ),
                    "median_signed_20_energy_fraction": statistics.median(
                        row["empirical_signed_20_energy_fraction"]
                        for row in actual_rows
                        if int(row["query_position"]) == query
                    ),
                }
                for query in QUERY_POSITIONS
            },
        },
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "runtime_seconds": time.monotonic() - started,
        "artifacts": {
            "metrics": str(metrics_path),
            "summary": str(summary_path),
            "manifest": str(manifest_path),
        },
    }
    _atomic_json(summary_path, summary)
    manifest = {
        "schema_version": 1,
        "analysis_fingerprint": analysis_fingerprint,
        "source_protocol_fingerprint": fingerprint,
        "outputs_sha256": {
            "causal_logit_metrics.csv": _sha256(metrics_path),
            "causal_logit_summary.json": _sha256(summary_path),
        },
    }
    _atomic_json(manifest_path, manifest)
    if not logit_oracle_gate["passed"]:
        raise RuntimeError("projected local-J oracle gate failed")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    parser.add_argument("--source-experiment-commit", required=True)
    args = parser.parse_args()
    cache_value = os.environ.get("HF_HUB_CACHE")
    data_root = os.environ.get("OV_PROBE_DATA_ROOT")
    if not cache_value or not data_root:
        raise SystemExit("source scripts/session_env.sh before running this analysis")
    cache_dir = Path(cache_value).resolve()
    if not cache_dir.is_relative_to(Path(data_root).resolve()):
        raise SystemExit("HF_HUB_CACHE must be below OV_PROBE_DATA_ROOT")
    summary = run_analysis(
        artifact_dir=args.artifact_dir,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
        source_experiment_commit=args.source_experiment_commit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
