"""Analyze exact GPT-2 causal derivatives under canonical token probabilities.

This analysis-only experiment replaces the finite-difference derivative in the
canonical probability-weighted causal-logit analysis with the hash-bound
float64 exact JVP corpus.  It reuses the frozen canonical v2 baseline hidden
states, the pinned tied unembedding, and the v2 support/assignment estimands.
No intervention, finite difference, or epsilon-stability gate is evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ovprobe import gpt2_probability_weighted_causal_logits_gpu_experiment as probability_v2
from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    _atomic_csv,
    _atomic_json,
)
from ovprobe.gpt2_jacobian_gpu_experiment import MODEL_ID, MODEL_REVISION
from ovprobe.gpt2_position_resolved_causal_logits_gpu_experiment import (
    ANALYSIS_NAME as POSITION_ANALYSIS_NAME,
    D_MODEL,
    MAX_SEQ_LEN,
    N_COMPONENTS_PER_SITE,
    QUERY_POSITIONS,
    SOURCE_LAYERS,
)
from ovprobe.gpt2_probability_weighted_causal_logits_gpu_experiment import (
    ANALYSIS_NAME as PROBABILITY_ANALYSIS_NAME,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    FLOW_MAX_RELATIVE_SUM_ERROR,
    FLOW_TOP_K_PER_SIGN,
    HALF_ENERGY_THRESHOLD,
    MATCHED_ALIGNMENT_MAX_P,
    MATCHED_ALIGNMENT_MIN_DELTA,
    ORDER_HUNDREDS_ENERGY_THRESHOLD,
    PROBABILITY_ACCUMULATION_DTYPE,
    SOFTMAX_MAX_ABSOLUTE_SUM_ERROR,
    TOP_K_LARGE,
    TOP_K_SMALL,
    _assignment_permutation_test,
    _block_metric_summary,
    _case_summary_strata,
    _descriptive_block_metric,
    _offset_bin,
    _summary_strata,
    _support_outcome,
)


ANALYSIS_NAME = "gpt2-exact-jvp-probability-weighted-causal-logits-v1"
ALL_LAYER_ANALYSIS_NAME = "gpt2-all-layer-exact-jvp-v1"
LAYER10_ANALYSIS_NAME = "gpt2-layer10-jvp-precision-v1"
REVERSE_ADJUDICATION_ANALYSIS_NAME = (
    "gpt2-reverse-jacobian-precision-adjudication-v1"
)
LAYER10_ADJUDICATION = "FLOAT32_DERIVATIVE_NUMERICAL_PRECISION_DOMINANT"
REVERSE_ADJUDICATION_LABELS = {
    "JVP_INJECTION_VALID__STORED_REVERSE_J_BATCH_PATH",
    "JVP_INJECTION_VALID__STORED_REVERSE_J_NUMERICAL",
}
COMPONENT_KINDS = (
    "whole_head",
    "max_attention_edge",
    "max_edge_norm_edge",
)
EXACT_DERIVATIVE_DTYPE = torch.float64
EXACT_DERIVATIVE_PRECISION = "float64"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _checkpoint(path: Path) -> dict[str, Any]:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict):
        raise RuntimeError(f"expected checkpoint mapping: {path}")
    return value


def _validate_hash_map(root: Path, hashes: Any, *, label: str) -> None:
    if not isinstance(hashes, dict) or not hashes:
        raise RuntimeError(f"empty or invalid {label} hash map")
    for name, expected in hashes.items():
        relative = Path(str(name))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"unsafe relative path in {label}: {name}")
        path = root / relative
        if (
            not path.is_file()
            or not isinstance(expected, str)
            or len(expected) != 64
            or _sha256(path) != expected
        ):
            raise RuntimeError(f"{label} hash mismatch: {path}")


def _token_ids_sha256(token_ids: list[int]) -> str:
    tensor = torch.tensor([token_ids], dtype=torch.long)
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _probability_metrics_float64(
    scores: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    next_token_ids: torch.Tensor | None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Compute the canonical v2 estimands and keep every metric float64."""
    if scores.ndim != 3 or scores.shape[2] != probabilities.shape[1]:
        raise RuntimeError("score/probability vocabulary shape mismatch")
    if probabilities.shape[0] != scores.shape[1]:
        raise RuntimeError("score/probability position shape mismatch")
    if probabilities.dtype != PROBABILITY_ACCUMULATION_DTYPE:
        raise RuntimeError("probability tensor is not float64")
    probability_scores = scores.to(PROBABILITY_ACCUMULATION_DTYPE)
    tiny = torch.finfo(PROBABILITY_ACCUMULATION_DTYPE).tiny
    probability_sum_error = float(
        (probabilities.sum(dim=1) - 1.0).abs().max().item()
    )
    probability_mean = torch.einsum(
        "cpv,pv->cp", probability_scores, probabilities
    )
    centered = probability_scores - probability_mean[:, :, None]
    flow = centered * probabilities[None, :, :]
    fisher_contribution = centered.square() * probabilities[None, :, :]
    fisher = fisher_contribution.sum(dim=2).clamp_min(tiny)
    flow_relative_sum_error = float(
        (
            flow.sum(dim=2).abs()
            / flow.abs().sum(dim=2).clamp_min(tiny)
        )
        .max()
        .item()
    )
    total_variation = 0.5 * flow.abs().sum(dim=2)
    fisher_participation = fisher.square() / fisher_contribution.square().sum(
        dim=2
    ).clamp_min(tiny)

    sorted_fisher = torch.sort(
        fisher_contribution, dim=2, descending=True
    ).values
    cumulative_fisher = torch.cumsum(sorted_fisher, dim=2)
    adaptive20 = sorted_fisher[:, :, :TOP_K_SMALL].sum(dim=2) / fisher
    adaptive100 = sorted_fisher[:, :, :TOP_K_LARGE].sum(dim=2) / fisher
    count50 = (
        torch.searchsorted(
            cumulative_fisher,
            (HALF_ENERGY_THRESHOLD * fisher)[:, :, None],
        ).squeeze(2)
        + 1
    ).to(PROBABILITY_ACCUMULATION_DTYPE)
    count90 = (
        torch.searchsorted(
            cumulative_fisher,
            (0.90 * fisher)[:, :, None],
        ).squeeze(2)
        + 1
    ).to(PROBABILITY_ACCUMULATION_DTYPE)
    del cumulative_fisher, sorted_fisher

    probability_top100 = torch.topk(
        probabilities, TOP_K_LARGE, dim=1
    ).indices
    expanded_top100 = probability_top100[None, :, :].expand(
        scores.shape[0], -1, -1
    )
    baseline_top = fisher_contribution.gather(2, expanded_top100)
    baseline20 = baseline_top[:, :, :TOP_K_SMALL].sum(dim=2) / fisher
    baseline100 = baseline_top.sum(dim=2) / fisher
    probability_top_values = probabilities.gather(1, probability_top100)
    probability_mass20 = probability_top_values[:, :TOP_K_SMALL].sum(dim=1)
    probability_mass100 = probability_top_values.sum(dim=1)

    positive_total = flow.clamp_min(0).sum(dim=2).clamp_min(tiny)
    negative_total = (-flow).clamp_min(0).sum(dim=2).clamp_min(tiny)
    positive_top10 = torch.topk(flow, FLOW_TOP_K_PER_SIGN, dim=2).values
    negative_top10 = torch.topk(-flow, FLOW_TOP_K_PER_SIGN, dim=2).values
    positive_capture = positive_top10.clamp_min(0).sum(dim=2) / positive_total
    negative_capture = negative_top10.clamp_min(0).sum(dim=2) / negative_total

    uniform_centered = probability_scores - probability_scores.mean(
        dim=2, keepdim=True
    )
    raw_energy = uniform_centered.square().sum(dim=2).clamp_min(tiny)
    raw_top20 = (
        torch.topk(uniform_centered.abs(), TOP_K_SMALL, dim=2)
        .values.square()
        .sum(dim=2)
        / raw_energy
    )

    metrics: dict[str, torch.Tensor] = {
        "fisher_energy": fisher,
        "local_total_variation_coefficient": total_variation,
        "fisher_participation_ratio": fisher_participation,
        "adaptive_top_20_fisher_fraction": adaptive20,
        "adaptive_top_100_fisher_fraction": adaptive100,
        "tokens_for_50_percent_fisher": count50,
        "tokens_for_90_percent_fisher": count90,
        "baseline_top_20_fisher_fraction": baseline20,
        "baseline_top_100_fisher_fraction": baseline100,
        "baseline_top_20_probability_mass": probability_mass20[None, :].expand(
            scores.shape[0], -1
        ),
        "baseline_top_100_probability_mass": probability_mass100[None, :].expand(
            scores.shape[0], -1
        ),
        "positive_flow_top_10_fraction": positive_capture,
        "negative_flow_top_10_fraction": negative_capture,
        "raw_centered_logit_top_20_energy_fraction": raw_top20,
        "probability_mean_logit_derivative": probability_mean,
    }
    if next_token_ids is not None:
        if next_token_ids.shape != (scores.shape[1],):
            raise RuntimeError("next-token target shape mismatch")
        valid = next_token_ids >= 0
        safe_ids = next_token_ids.clamp_min(0)
        gather_ids = safe_ids[None, :, None].expand(scores.shape[0], -1, -1)
        target_score = centered.gather(2, gather_ids).squeeze(2)
        target_flow = flow.gather(2, gather_ids).squeeze(2)
        target_probability = probabilities.gather(
            1, safe_ids[:, None]
        ).squeeze(1)
        target_rank = (
            (probabilities > target_probability[:, None]).sum(dim=1) + 1
        ).to(PROBABILITY_ACCUMULATION_DTYPE)
        nan_score = torch.full_like(target_score, torch.nan)
        nan_position = torch.full_like(target_probability, torch.nan)
        nan_rank = torch.full_like(target_rank, torch.nan)
        metrics.update(
            {
                "observed_next_token_log_probability_derivative": torch.where(
                    valid[None, :], target_score, nan_score
                ),
                "observed_next_token_probability_derivative": torch.where(
                    valid[None, :], target_flow, nan_score
                ),
                "observed_next_token_standardized_score": torch.where(
                    valid[None, :],
                    target_score / torch.sqrt(fisher),
                    nan_score,
                ),
                "observed_next_token_probability": torch.where(
                    valid, target_probability, nan_position
                )[None, :].expand(scores.shape[0], -1),
                "observed_next_token_probability_rank": torch.where(
                    valid, target_rank, nan_rank
                )[None, :].expand(scores.shape[0], -1),
            }
        )
    if any(value.dtype != torch.float64 for value in metrics.values()):
        raise RuntimeError("probability metric downcast detected")
    return (
        {key: value.detach().cpu() for key, value in metrics.items()},
        {
            "max_absolute_probability_sum_error": probability_sum_error,
            "max_relative_probability_flow_sum_error": flow_relative_sum_error,
        },
    )


def _mismatch_metrics_float64(
    scores: torch.Tensor, probabilities: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if scores.ndim != 3 or scores.shape[2] != probabilities.shape[1]:
        raise RuntimeError("score/probability vocabulary shape mismatch")
    if probabilities.shape[0] != scores.shape[1]:
        raise RuntimeError("score/probability position shape mismatch")
    if probabilities.dtype != PROBABILITY_ACCUMULATION_DTYPE:
        raise RuntimeError("probability tensor is not float64")
    probability_scores = scores.to(PROBABILITY_ACCUMULATION_DTYPE)
    tiny = torch.finfo(PROBABILITY_ACCUMULATION_DTYPE).tiny
    mean = torch.einsum("cpv,pv->cp", probability_scores, probabilities)
    centered = probability_scores - mean[:, :, None]
    flow = centered * probabilities[None, :, :]
    contribution = centered.square() * probabilities[None, :, :]
    fisher = contribution.sum(dim=2).clamp_min(tiny)
    top100 = torch.topk(probabilities, TOP_K_LARGE, dim=1).indices
    selected = contribution.gather(
        2, top100[None, :, :].expand(scores.shape[0], -1, -1)
    )
    probability_values = probabilities.gather(1, top100)
    metrics = {
        "fisher_energy": fisher,
        "baseline_top_20_fisher_fraction": (
            selected[:, :, :TOP_K_SMALL].sum(dim=2) / fisher
        ),
        "baseline_top_100_fisher_fraction": selected.sum(dim=2) / fisher,
        "baseline_top_20_probability_mass": probability_values[
            :, :TOP_K_SMALL
        ].sum(dim=1)[None, :].expand(scores.shape[0], -1),
        "baseline_top_100_probability_mass": probability_values.sum(dim=1)[
            None, :
        ].expand(scores.shape[0], -1),
    }
    if any(value.dtype != torch.float64 for value in metrics.values()):
        raise RuntimeError("mismatch probability metric downcast detected")
    return (
        {key: value.detach().cpu() for key, value in metrics.items()},
        {
            "max_absolute_probability_sum_error": float(
                (probabilities.sum(dim=1) - 1.0).abs().max().item()
            ),
            "max_relative_probability_flow_sum_error": float(
                (
                    flow.sum(dim=2).abs()
                    / flow.abs().sum(dim=2).clamp_min(tiny)
                )
                .max()
                .item()
            ),
        },
    )


def _alignment_endpoint_float64(
    scores: torch.Tensor, probabilities: torch.Tensor
) -> torch.Tensor:
    """Return baseline-top-100 Fisher capture without a storage downcast."""
    if scores.ndim != 3 or scores.shape[2] != probabilities.shape[1]:
        raise RuntimeError("score/probability vocabulary shape mismatch")
    if probabilities.shape[0] != scores.shape[1]:
        raise RuntimeError("score/probability position shape mismatch")
    if probabilities.dtype != PROBABILITY_ACCUMULATION_DTYPE:
        raise RuntimeError("probability tensor is not float64")
    probability_scores = scores.to(PROBABILITY_ACCUMULATION_DTYPE)
    tiny = torch.finfo(PROBABILITY_ACCUMULATION_DTYPE).tiny
    mean = torch.einsum("cpv,pv->cp", probability_scores, probabilities)
    centered = probability_scores - mean[:, :, None]
    contribution = centered.square() * probabilities[None, :, :]
    fisher = contribution.sum(dim=2).clamp_min(tiny)
    top100 = torch.topk(probabilities, TOP_K_LARGE, dim=1).indices
    selected = contribution.gather(
        2, top100[None, :, :].expand(scores.shape[0], -1, -1)
    )
    result = selected.sum(dim=2) / fisher
    if result.dtype != torch.float64:
        raise RuntimeError("assignment endpoint downcast detected")
    return result.detach().cpu()


def _validate_model(model: nn.Module) -> None:
    if (
        type(model).__name__ != "GPT2LMHeadModel"
        or model.config.n_layer != 12
        or model.config.n_head != 12
        or model.config.n_embd != D_MODEL
        or model.lm_head.bias is not None
        or model.lm_head.weight.data_ptr()
        != model.transformer.wte.weight.data_ptr()
        or model.lm_head.weight.dtype != torch.float32
    ):
        raise RuntimeError("experiment requires float32 tied-unembedding GPT-2-small")


def _component_records(
    payload: dict[str, Any],
    *,
    block_id: str,
    layer: int,
    query: int,
    source_fingerprint: str,
    input_token_ids: list[int],
) -> list[dict[str, Any]]:
    if (
        payload.get("call_id") != f"natural_components_{block_id}"
        or payload.get("protocol_fingerprint") != source_fingerprint
    ):
        raise RuntimeError(f"component checkpoint identity mismatch: {block_id}")
    records = payload["components"][layer][query]
    expected_order = [
        (head, kind) for head in range(12) for kind in COMPONENT_KINDS
    ]
    observed_order = [
        (int(record["head"]), str(record["component_kind"]))
        for record in records
    ]
    if observed_order != expected_order or len(records) != N_COMPONENTS_PER_SITE:
        raise RuntimeError(
            f"component order changed for {block_id}/layer{layer}/q{query}"
        )
    for record in records:
        vector = record.get("tensor")
        kind = str(record.get("component_kind"))
        source_position = record.get("source_position")
        source_token_id = record.get("source_token_id")
        if (
            record.get("block_id") != block_id
            or int(record.get("layer", -1)) != layer
            or int(record.get("query_position", -1)) != query
            or not torch.is_tensor(vector)
            or vector.shape != (D_MODEL,)
            or vector.dtype != torch.float32
            or not bool(torch.isfinite(vector).all())
        ):
            raise RuntimeError(
                f"invalid component record for {block_id}/layer{layer}/q{query}"
            )
        if kind == "whole_head":
            if source_position is not None or source_token_id is not None:
                raise RuntimeError("whole-head component unexpectedly has a source token")
        else:
            if (
                not isinstance(source_position, int)
                or not 0 <= source_position <= query
                or source_token_id != input_token_ids[source_position]
            ):
                raise RuntimeError("edge component source identity changed")
    return records


def _load_exact_float64_derivative(
    path: Path,
    *,
    block_id: str,
    layer: int,
    query: int,
    analysis_fingerprint: str,
    source_fingerprint: str,
    input_token_ids: list[int],
) -> torch.Tensor:
    payload = _checkpoint(path)
    sequence = payload.get("central_sequence")
    summed = payload.get("central_summed")
    expected_shape = (N_COMPONENTS_PER_SITE, MAX_SEQ_LEN - query, D_MODEL)
    if (
        payload.get("schema_version") != 1
        or payload.get("call_id")
        != f"exact_jvp_float64_{block_id}_layer{layer}_q{query}"
        or payload.get("analysis_fingerprint") != analysis_fingerprint
        or payload.get("source_protocol_fingerprint") != source_fingerprint
        or payload.get("input_ids_sha256")
        != _token_ids_sha256(input_token_ids)
        or payload.get("component_indices")
        != list(range(N_COMPONENTS_PER_SITE))
        or payload.get("precision") != EXACT_DERIVATIVE_PRECISION
        or not torch.is_tensor(sequence)
        or sequence.shape != expected_shape
        or sequence.dtype != EXACT_DERIVATIVE_DTYPE
        or not bool(torch.isfinite(sequence).all())
        or not torch.is_tensor(summed)
        or summed.shape != (N_COMPONENTS_PER_SITE, D_MODEL)
        or summed.dtype != EXACT_DERIVATIVE_DTYPE
        or not bool(torch.isfinite(summed).all())
        or len(payload.get("sign_audit", ())) != N_COMPONENTS_PER_SITE
        or len(payload.get("reverse_jacobian_audit", ()))
        != N_COMPONENTS_PER_SITE
        or len(payload.get("sequence_sum_audit", ()))
        != N_COMPONENTS_PER_SITE
    ):
        raise RuntimeError(f"invalid exact float64 derivative checkpoint: {path}")
    return sequence


def _jvp_relative_path(
    *, precision: str, block_id: str, layer: int, query: int
) -> str:
    return (
        f"checkpoints/jvp/{precision}/"
        f"jvp_{block_id}_layer{layer}_q{query}.pt"
    )


def _case_rows(position_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in position_rows:
        key = (
            row["block_id"],
            int(row["layer"]),
            int(row["query_position"]),
            int(row["head"]),
            row["component_kind"],
        )
        groups.setdefault(key, []).append(row)
    rows_out: list[dict[str, Any]] = []
    for rows in groups.values():
        rows.sort(key=lambda row: int(row["target_offset"]))
        first = rows[0]
        fisher = [float(row["matched_fisher_energy"]) for row in rows]
        total_fisher = sum(fisher)
        direct_fisher = fisher[0]
        observed_scores = [
            float(
                row[
                    "matched_observed_next_token_log_probability_derivative"
                ]
            )
            for row in rows
            if row[
                "matched_observed_next_token_log_probability_derivative"
            ]
            is not None
        ]
        bin_fisher = {
            name: sum(
                float(row["matched_fisher_energy"])
                for row in rows
                if row["offset_bin"] == name
            )
            for name in (
                "direct_0",
                "near_1_4",
                "middle_5_15",
                "far_16_plus",
            )
        }
        rows_out.append(
            {
                "block_id": first["block_id"],
                "layer": first["layer"],
                "query_position": first["query_position"],
                "head": first["head"],
                "component_kind": first["component_kind"],
                "source_position": first["source_position"],
                "source_token_id": first["source_token_id"],
                "mismatched_baseline_block": first[
                    "mismatched_baseline_block"
                ],
                "derivative_method": "exact_jvp",
                "derivative_precision": EXACT_DERIVATIVE_PRECISION,
                "suffix_positions": len(rows),
                "total_suffix_fisher_energy": total_fisher,
                "total_suffix_local_kl_quadratic_coefficient": 0.5
                * total_fisher,
                "direct_fisher_energy_fraction": direct_fisher
                / max(total_fisher, 1e-30),
                "near_1_4_fisher_energy_fraction": bin_fisher["near_1_4"]
                / max(total_fisher, 1e-30),
                "middle_5_15_fisher_energy_fraction": bin_fisher[
                    "middle_5_15"
                ]
                / max(total_fisher, 1e-30),
                "far_16_plus_fisher_energy_fraction": bin_fisher[
                    "far_16_plus"
                ]
                / max(total_fisher, 1e-30),
                "propagated_to_direct_fisher_ratio": (
                    total_fisher - direct_fisher
                )
                / max(direct_fisher, 1e-30),
                "position_fisher_effective_count": total_fisher**2
                / max(sum(value**2 for value in fisher), 1e-30),
                "teacher_forced_continuation_log_likelihood_derivative": sum(
                    observed_scores
                ),
                "mean_teacher_forced_next_token_log_likelihood_derivative": statistics.fmean(
                    observed_scores
                ),
                "median_adaptive_top_20_fisher_fraction": statistics.median(
                    float(row["matched_adaptive_top_20_fisher_fraction"])
                    for row in rows
                ),
                "median_adaptive_top_100_fisher_fraction": statistics.median(
                    float(row["matched_adaptive_top_100_fisher_fraction"])
                    for row in rows
                ),
                "median_baseline_top_20_fisher_fraction": statistics.median(
                    float(row["matched_baseline_top_20_fisher_fraction"])
                    for row in rows
                ),
                "median_baseline_top_100_fisher_fraction": statistics.median(
                    float(row["matched_baseline_top_100_fisher_fraction"])
                    for row in rows
                ),
                "median_fisher_participation_ratio": statistics.median(
                    float(row["matched_fisher_participation_ratio"])
                    for row in rows
                ),
                "median_tokens_for_50_percent_fisher": statistics.median(
                    float(row["matched_tokens_for_50_percent_fisher"])
                    for row in rows
                ),
                "median_tokens_for_90_percent_fisher": statistics.median(
                    float(row["matched_tokens_for_90_percent_fisher"])
                    for row in rows
                ),
                "median_baseline_top_20_probability_mass": statistics.median(
                    float(row["matched_baseline_top_20_probability_mass"])
                    for row in rows
                ),
                "median_baseline_top_100_probability_mass": statistics.median(
                    float(row["matched_baseline_top_100_probability_mass"])
                    for row in rows
                ),
                "median_positive_flow_top_10_fraction": statistics.median(
                    float(row["matched_positive_flow_top_10_fraction"])
                    for row in rows
                ),
                "median_negative_flow_top_10_fraction": statistics.median(
                    float(row["matched_negative_flow_top_10_fraction"])
                    for row in rows
                ),
                "median_raw_centered_logit_top_20_energy_fraction": statistics.median(
                    float(
                        row[
                            "matched_raw_centered_logit_top_20_energy_fraction"
                        ]
                    )
                    for row in rows
                ),
                "median_matched_minus_mismatched_baseline_top_100_fisher_fraction": statistics.median(
                    float(
                        row[
                            "matched_minus_mismatched_baseline_top_100_fisher_fraction"
                        ]
                    )
                    for row in rows
                ),
            }
        )
    return rows_out


def run_experiment(
    *,
    source_artifact_dir: Path,
    position_artifact_dir: Path,
    probability_artifact_dir: Path,
    all_layer_jvp_artifact_dir: Path,
    layer10_jvp_artifact_dir: Path,
    reverse_adjudication_artifact_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
    source_experiment_commit: str,
    position_analysis_commit: str,
    probability_analysis_commit: str,
    all_layer_analysis_commit: str,
    layer10_analysis_commit: str,
    reverse_adjudication_analysis_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for commit in (
        analysis_source_commit,
        source_experiment_commit,
        position_analysis_commit,
        probability_analysis_commit,
        all_layer_analysis_commit,
        layer10_analysis_commit,
        reverse_adjudication_analysis_commit,
    ):
        _validate_commit(commit)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()

    source_config_path = source_artifact_dir / "config.json"
    source_summary_path = source_artifact_dir / "summary.json"
    position_config_path = position_artifact_dir / "config.json"
    position_summary_path = position_artifact_dir / "summary.json"
    position_manifest_path = position_artifact_dir / "manifest.json"
    probability_config_path = probability_artifact_dir / "config.json"
    probability_summary_path = probability_artifact_dir / "summary.json"
    probability_manifest_path = probability_artifact_dir / "manifest.json"
    all_layer_config_path = all_layer_jvp_artifact_dir / "config.json"
    all_layer_summary_path = all_layer_jvp_artifact_dir / "summary.json"
    all_layer_manifest_path = all_layer_jvp_artifact_dir / "manifest.json"
    layer10_config_path = layer10_jvp_artifact_dir / "config.json"
    layer10_summary_path = layer10_jvp_artifact_dir / "summary.json"
    layer10_manifest_path = layer10_jvp_artifact_dir / "manifest.json"
    reverse_adjudication_config_path = (
        reverse_adjudication_artifact_dir / "config.json"
    )
    reverse_adjudication_summary_path = (
        reverse_adjudication_artifact_dir / "summary.json"
    )
    reverse_adjudication_manifest_path = (
        reverse_adjudication_artifact_dir / "manifest.json"
    )

    source_config = _read_json(source_config_path)
    source_summary = _read_json(source_summary_path)
    position_config = _read_json(position_config_path)
    position_summary = _read_json(position_summary_path)
    position_manifest = _read_json(position_manifest_path)
    probability_config = _read_json(probability_config_path)
    probability_summary = _read_json(probability_summary_path)
    probability_manifest = _read_json(probability_manifest_path)
    all_layer_config = _read_json(all_layer_config_path)
    all_layer_summary = _read_json(all_layer_summary_path)
    all_layer_manifest = _read_json(all_layer_manifest_path)
    layer10_config = _read_json(layer10_config_path)
    layer10_summary = _read_json(layer10_summary_path)
    layer10_manifest = _read_json(layer10_manifest_path)
    reverse_adjudication_config = _read_json(reverse_adjudication_config_path)
    reverse_adjudication_summary = _read_json(reverse_adjudication_summary_path)
    reverse_adjudication_manifest = _read_json(reverse_adjudication_manifest_path)

    source_fingerprint = str(source_config["protocol_fingerprint"])
    position_fingerprint = str(position_config["analysis_fingerprint"])
    probability_fingerprint = str(probability_config["analysis_fingerprint"])
    all_layer_fingerprint = str(all_layer_config["analysis_fingerprint"])
    layer10_fingerprint = str(layer10_config["analysis_fingerprint"])
    reverse_adjudication_fingerprint = str(
        reverse_adjudication_config["analysis_fingerprint"]
    )

    if (
        source_summary.get("protocol_fingerprint") != source_fingerprint
        or not source_summary.get("oracle_gate", {}).get("passed", False)
        or source_config.get("model_id") != MODEL_ID
        or source_config.get("model_revision") != MODEL_REVISION
        or tuple(source_config.get("source_layers", ())) != SOURCE_LAYERS
        or tuple(source_config.get("query_positions", ())) != QUERY_POSITIONS
        or source_config.get("all_heads") != list(range(12))
        or source_config.get("component_kinds") != list(COMPONENT_KINDS)
    ):
        raise RuntimeError("canonical source protocol or oracle validity changed")

    source_config_sha256 = _sha256(source_config_path)
    source_summary_sha256 = _sha256(source_summary_path)
    position_config_sha256 = _sha256(position_config_path)
    position_summary_sha256 = _sha256(position_summary_path)
    position_manifest_sha256 = _sha256(position_manifest_path)
    probability_config_sha256 = _sha256(probability_config_path)
    probability_summary_sha256 = _sha256(probability_summary_path)
    probability_manifest_sha256 = _sha256(probability_manifest_path)
    all_layer_config_sha256 = _sha256(all_layer_config_path)
    all_layer_summary_sha256 = _sha256(all_layer_summary_path)
    all_layer_manifest_sha256 = _sha256(all_layer_manifest_path)
    layer10_config_sha256 = _sha256(layer10_config_path)
    layer10_summary_sha256 = _sha256(layer10_summary_path)
    layer10_manifest_sha256 = _sha256(layer10_manifest_path)
    reverse_adjudication_config_sha256 = _sha256(
        reverse_adjudication_config_path
    )
    reverse_adjudication_summary_sha256 = _sha256(
        reverse_adjudication_summary_path
    )
    reverse_adjudication_manifest_sha256 = _sha256(
        reverse_adjudication_manifest_path
    )

    if (
        position_config.get("analysis_name") != POSITION_ANALYSIS_NAME
        or position_summary.get("analysis_name") != POSITION_ANALYSIS_NAME
        or position_summary.get("analysis_fingerprint") != position_fingerprint
        or position_manifest.get("analysis_fingerprint") != position_fingerprint
        or position_manifest.get("source_protocol_fingerprint")
        != source_fingerprint
        or position_config.get("source_protocol_fingerprint")
        != source_fingerprint
        or position_config.get("source_config_sha256") != source_config_sha256
        or position_config.get("source_summary_sha256") != source_summary_sha256
        or position_config.get("analysis_source_commit")
        != position_analysis_commit
        or position_config.get("source_experiment_commit")
        != source_experiment_commit
    ):
        raise RuntimeError("canonical position-v2 artifact join changed")
    _validate_hash_map(
        position_artifact_dir,
        position_manifest.get("outputs_sha256"),
        label="position-v2 outputs",
    )

    applicable_probability_gates = (
        "baseline_reconstruction_gate",
        "absolute_position_overlap_gate",
        "probability_identity_gate",
    )
    if (
        probability_config.get("analysis_name") != PROBABILITY_ANALYSIS_NAME
        or probability_summary.get("analysis_name") != PROBABILITY_ANALYSIS_NAME
        or probability_summary.get("analysis_fingerprint")
        != probability_fingerprint
        or probability_manifest.get("analysis_fingerprint")
        != probability_fingerprint
        or probability_manifest.get("source_protocol_fingerprint")
        != source_fingerprint
        or probability_manifest.get("position_analysis_fingerprint")
        != position_fingerprint
        or probability_config.get("source_protocol_fingerprint")
        != source_fingerprint
        or probability_config.get("position_analysis_fingerprint")
        != position_fingerprint
        or probability_config.get("source_config_sha256")
        != source_config_sha256
        or probability_config.get("source_summary_sha256")
        != source_summary_sha256
        or probability_config.get("position_config_sha256")
        != position_config_sha256
        or probability_config.get("position_summary_sha256")
        != position_summary_sha256
        or probability_config.get("position_manifest_sha256")
        != position_manifest_sha256
        or probability_config.get("analysis_source_commit")
        != probability_analysis_commit
        or probability_config.get("source_experiment_commit")
        != source_experiment_commit
        or probability_config.get("position_analysis_commit")
        != position_analysis_commit
        or any(
            not probability_summary.get(name, {}).get("passed", False)
            for name in applicable_probability_gates
        )
    ):
        raise RuntimeError("canonical probability-v2 artifact join changed")
    _validate_hash_map(
        probability_artifact_dir,
        probability_manifest.get("outputs_sha256"),
        label="probability-v2 outputs",
    )

    if (
        layer10_config.get("analysis_name") != LAYER10_ANALYSIS_NAME
        or layer10_summary.get("analysis_name") != LAYER10_ANALYSIS_NAME
        or layer10_summary.get("analysis_fingerprint") != layer10_fingerprint
        or layer10_manifest.get("analysis_fingerprint") != layer10_fingerprint
        or layer10_config.get("source_protocol_fingerprint")
        != source_fingerprint
        or layer10_config.get("position_analysis_fingerprint")
        != position_fingerprint
        or layer10_config.get("probability_analysis_fingerprint")
        != probability_fingerprint
        or layer10_config.get("source_config_sha256") != source_config_sha256
        or layer10_config.get("source_summary_sha256") != source_summary_sha256
        or layer10_config.get("position_config_sha256")
        != position_config_sha256
        or layer10_config.get("position_summary_sha256")
        != position_summary_sha256
        or layer10_config.get("position_manifest_sha256")
        != position_manifest_sha256
        or layer10_config.get("probability_config_sha256")
        != probability_config_sha256
        or layer10_config.get("probability_summary_sha256")
        != probability_summary_sha256
        or layer10_config.get("probability_manifest_sha256")
        != probability_manifest_sha256
        or layer10_config.get("analysis_source_commit")
        != layer10_analysis_commit
        or layer10_config.get("source_experiment_commit")
        != source_experiment_commit
        or layer10_config.get("position_analysis_commit")
        != position_analysis_commit
        or not layer10_summary.get("validity_passed", False)
        or layer10_summary.get("adjudication") != LAYER10_ADJUDICATION
    ):
        raise RuntimeError("layer-10 exact-JVP artifact join or validity changed")
    _validate_hash_map(
        layer10_jvp_artifact_dir,
        layer10_manifest.get("outputs_sha256"),
        label="layer-10 outputs",
    )
    _validate_hash_map(
        layer10_jvp_artifact_dir,
        layer10_manifest.get("generated_checkpoint_sha256"),
        label="layer-10 checkpoints",
    )

    if (
        all_layer_config.get("analysis_name") != ALL_LAYER_ANALYSIS_NAME
        or all_layer_summary.get("analysis_name") != ALL_LAYER_ANALYSIS_NAME
        or all_layer_summary.get("analysis_fingerprint")
        != all_layer_fingerprint
        or all_layer_manifest.get("analysis_fingerprint")
        != all_layer_fingerprint
        or all_layer_config.get("source_protocol_fingerprint")
        != source_fingerprint
        or all_layer_config.get("probability_analysis_fingerprint")
        != probability_fingerprint
        or all_layer_config.get("layer10_analysis_fingerprint")
        != layer10_fingerprint
        or all_layer_config.get("source_config_sha256") != source_config_sha256
        or all_layer_config.get("source_summary_sha256")
        != source_summary_sha256
        or all_layer_config.get("probability_config_sha256")
        != probability_config_sha256
        or all_layer_config.get("probability_summary_sha256")
        != probability_summary_sha256
        or all_layer_config.get("probability_manifest_sha256")
        != probability_manifest_sha256
        or all_layer_config.get("layer10_config_sha256")
        != layer10_config_sha256
        or all_layer_config.get("layer10_summary_sha256")
        != layer10_summary_sha256
        or all_layer_config.get("layer10_manifest_sha256")
        != layer10_manifest_sha256
        or all_layer_config.get("analysis_source_commit")
        != all_layer_analysis_commit
        or all_layer_config.get("source_experiment_commit")
        != source_experiment_commit
        or all_layer_config.get("layer10_analysis_commit")
        != layer10_analysis_commit
        or tuple(all_layer_config.get("layers", ())) != SOURCE_LAYERS
        or tuple(all_layer_config.get("generated_layers", ())) != (2, 6)
        or all_layer_config.get("reused_layers") != [10]
        or tuple(all_layer_config.get("queries", ())) != QUERY_POSITIONS
        or all_layer_config.get("heads") != list(range(12))
        or all_layer_config.get("component_kinds") != list(COMPONENT_KINDS)
        or all_layer_config.get("precisions") != ["float32", "float64"]
    ):
        raise RuntimeError("all-layer exact-JVP artifact join changed")
    _validate_hash_map(
        all_layer_jvp_artifact_dir,
        all_layer_manifest.get("outputs_sha256"),
        label="all-layer outputs",
    )
    _validate_hash_map(
        all_layer_jvp_artifact_dir,
        all_layer_manifest.get("generated_checkpoint_sha256"),
        label="all-layer checkpoints",
    )

    inherited_failure_signature = _fingerprint(
        {
            "validity_passed": all_layer_summary.get("validity_passed"),
            "interpretation_status": all_layer_summary.get(
                "interpretation_status"
            ),
            "reverse_jacobian_gates": all_layer_summary.get(
                "reverse_jacobian_gates"
            ),
        }
    )
    inherited_passed_gate_signature = _fingerprint(
        {
            "jvp_integrity_gates": all_layer_summary.get(
                "jvp_integrity_gates"
            ),
            "sequence_sum_reduction_audits": all_layer_summary.get(
                "sequence_sum_reduction_audits"
            ),
            "baseline_precision_gates": all_layer_summary.get(
                "baseline_precision_gates"
            ),
            "exact_jvp_cross_precision_gate": all_layer_summary.get(
                "exact_jvp_cross_precision_gate"
            ),
            "probability_identity_gate": all_layer_summary.get(
                "probability_identity_gate"
            ),
        }
    )
    expected_precision_gate_keys = {"float32", "float64"}
    all_layer_other_gates_passed = bool(
        set(all_layer_summary.get("jvp_integrity_gates", {}))
        == expected_precision_gate_keys
        and set(all_layer_summary.get("sequence_sum_reduction_audits", {}))
        == expected_precision_gate_keys
        and set(all_layer_summary.get("baseline_precision_gates", {}))
        == expected_precision_gate_keys
        and all(
            gate.get("passed", False)
            for gate in all_layer_summary.get("jvp_integrity_gates", {}).values()
        )
        and all(
            gate.get("passed", False)
            for gate in all_layer_summary.get(
                "sequence_sum_reduction_audits", {}
            ).values()
        )
        and all(
            gate.get("passed", False)
            for gate in all_layer_summary.get(
                "baseline_precision_gates", {}
            ).values()
        )
        and all_layer_summary.get("exact_jvp_cross_precision_gate", {}).get(
            "passed", False
        )
        and all_layer_summary.get("probability_identity_gate", {}).get(
            "passed", False
        )
    )
    reverse_gates = all_layer_summary.get("reverse_jacobian_gates", {})
    if (
        all_layer_summary.get("validity_passed") is not False
        or all_layer_summary.get("interpretation_status")
        != "INVALID_OR_INCONCLUSIVE"
        or not all_layer_other_gates_passed
        or set(reverse_gates) != {"float32", "float64"}
        or any(gate.get("passed") is not False for gate in reverse_gates.values())
    ):
        raise RuntimeError(
            "all-layer source does not have the isolated reverse-J failure signature"
        )
    if (
        reverse_adjudication_config.get("analysis_name")
        != REVERSE_ADJUDICATION_ANALYSIS_NAME
        or reverse_adjudication_summary.get("analysis_name")
        != REVERSE_ADJUDICATION_ANALYSIS_NAME
        or reverse_adjudication_summary.get("analysis_fingerprint")
        != reverse_adjudication_fingerprint
        or reverse_adjudication_manifest.get("analysis_fingerprint")
        != reverse_adjudication_fingerprint
        or reverse_adjudication_config.get("analysis_source_commit")
        != reverse_adjudication_analysis_commit
        or reverse_adjudication_config.get("all_layer_analysis_fingerprint")
        != all_layer_fingerprint
        or reverse_adjudication_config.get("all_layer_config_sha256")
        != all_layer_config_sha256
        or reverse_adjudication_config.get("all_layer_summary_sha256")
        != all_layer_summary_sha256
        or reverse_adjudication_config.get("all_layer_manifest_sha256")
        != all_layer_manifest_sha256
        or reverse_adjudication_summary.get("validity_passed") is not True
        or reverse_adjudication_summary.get("interpretation_status")
        != "INTERPRETABLE_DIAGNOSTIC"
        or reverse_adjudication_summary.get("adjudication_label")
        not in REVERSE_ADJUDICATION_LABELS
        or reverse_adjudication_summary.get("inherited_failure_signature")
        != inherited_failure_signature
        or reverse_adjudication_summary.get(
            "inherited_passed_gate_signature"
        )
        != inherited_passed_gate_signature
    ):
        raise RuntimeError(
            "reverse-J precision adjudication join, signature, or validity changed"
        )
    _validate_hash_map(
        reverse_adjudication_artifact_dir,
        reverse_adjudication_manifest.get("outputs_sha256"),
        label="reverse-J adjudication outputs",
    )

    test_ids = [
        key
        for key, block in source_config["blocks"].items()
        if block["split"] == "test"
    ]
    if test_ids != [f"test_{index:02d}" for index in range(8)]:
        raise RuntimeError(f"test split order changed: {test_ids}")
    mismatch_map = {
        block: test_ids[(index + 1) % len(test_ids)]
        for index, block in enumerate(test_ids)
    }

    component_paths = {
        f"{block_id}.pt": source_artifact_dir
        / "checkpoints"
        / "components"
        / f"{block_id}.pt"
        for block_id in test_ids
    }
    component_hashes = {
        name: _sha256(path) for name, path in component_paths.items()
    }
    probability_input_hashes = probability_manifest.get(
        "input_checkpoint_sha256", {}
    )
    layer10_input_hashes = layer10_manifest.get("input_checkpoint_sha256", {})
    all_layer_input_hashes = all_layer_manifest.get(
        "input_checkpoint_sha256", {}
    )
    if (
        any(not path.is_file() for path in component_paths.values())
        or probability_input_hashes.get("source_components") != component_hashes
        or layer10_input_hashes.get("components") != component_hashes
        or all_layer_input_hashes.get("components") != component_hashes
        or all_layer_config.get("input_checkpoint_sha256", {}).get("components")
        != component_hashes
    ):
        raise RuntimeError("canonical component checkpoint hash join changed")

    probability_baseline_manifest = probability_manifest.get(
        "baseline_checkpoint_sha256", {}
    )
    expected_baseline_names = {f"{block_id}.pt" for block_id in test_ids}
    if set(probability_baseline_manifest) != expected_baseline_names:
        raise RuntimeError("canonical probability baseline set changed")
    baseline_sequences: dict[str, torch.Tensor] = {}
    baseline_hashes: dict[str, str] = {}
    for block_id in test_ids:
        name = f"{block_id}.pt"
        path = probability_artifact_dir / "checkpoints" / "baselines" / name
        expected_hash = probability_baseline_manifest[name]
        if not path.is_file() or _sha256(path) != expected_hash:
            raise RuntimeError(f"canonical probability baseline changed: {path}")
        payload = _checkpoint(path)
        sequence = payload.get("sequence")
        if (
            payload.get("schema_version") != 1
            or payload.get("call_id") != f"probability_baseline_{block_id}"
            or payload.get("analysis_fingerprint") != probability_fingerprint
            or payload.get("input_ids_sha256")
            != _token_ids_sha256(source_config["blocks"][block_id]["token_ids"])
            or not torch.is_tensor(sequence)
            or sequence.shape != (MAX_SEQ_LEN, D_MODEL)
            or sequence.dtype != torch.float32
            or not bool(torch.isfinite(sequence).all())
        ):
            raise RuntimeError(f"invalid canonical probability baseline: {path}")
        baseline_sequences[block_id] = sequence
        baseline_hashes[name] = expected_hash
    if (
        layer10_input_hashes.get("probability_v2_baselines") != baseline_hashes
        or all_layer_input_hashes.get("probability_v2_baselines")
        != baseline_hashes
        or all_layer_config.get("input_checkpoint_sha256", {}).get(
            "probability_v2_baselines"
        )
        != baseline_hashes
    ):
        raise RuntimeError("exact-JVP/canonical-baseline hash join changed")

    layer10_generated_hashes = layer10_manifest.get(
        "generated_checkpoint_sha256", {}
    )
    all_layer_generated_hashes = all_layer_manifest.get(
        "generated_checkpoint_sha256", {}
    )
    expected_all_layer_generated = {
        _jvp_relative_path(
            precision=precision,
            block_id=block_id,
            layer=layer,
            query=query,
        )
        for precision in ("float32", "float64")
        for block_id in test_ids
        for layer in (2, 6)
        for query in QUERY_POSITIONS
    }
    if set(all_layer_generated_hashes) != expected_all_layer_generated:
        raise RuntimeError("all-layer generated JVP checkpoint set changed")
    expected_layer10_jvps = {
        _jvp_relative_path(
            precision=precision,
            block_id=block_id,
            layer=10,
            query=query,
        )
        for precision in ("float32", "float64")
        for block_id in test_ids
        for query in QUERY_POSITIONS
    }
    if not expected_layer10_jvps.issubset(layer10_generated_hashes):
        raise RuntimeError("layer-10 exact JVP checkpoint set is incomplete")
    layer10_jvp_hashes = {
        name: layer10_generated_hashes[name] for name in expected_layer10_jvps
    }
    if (
        all_layer_input_hashes.get("reused_layer10_jvps")
        != layer10_jvp_hashes
        or all_layer_config.get("input_checkpoint_sha256", {}).get(
            "reused_layer10_jvps"
        )
        != layer10_jvp_hashes
    ):
        raise RuntimeError("all-layer/layer-10 JVP checkpoint join changed")

    exact_float64_hashes: dict[str, str] = {}
    for block_id in test_ids:
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                relative = _jvp_relative_path(
                    precision="float64",
                    block_id=block_id,
                    layer=layer,
                    query=query,
                )
                if layer == 10:
                    path = layer10_jvp_artifact_dir / relative
                    expected_hash = layer10_jvp_hashes[relative]
                    key = f"layer10/{relative}"
                else:
                    path = all_layer_jvp_artifact_dir / relative
                    expected_hash = all_layer_generated_hashes[relative]
                    key = f"all_layer/{relative}"
                if not path.is_file() or _sha256(path) != expected_hash:
                    raise RuntimeError(f"exact float64 JVP hash mismatch: {path}")
                exact_float64_hashes[key] = expected_hash
    if len(exact_float64_hashes) != 48:
        raise RuntimeError("exact float64 JVP input count changed")

    artifact_sha256 = {
        "source_config.json": source_config_sha256,
        "source_summary.json": source_summary_sha256,
        "position_config.json": position_config_sha256,
        "position_summary.json": position_summary_sha256,
        "position_manifest.json": position_manifest_sha256,
        "probability_config.json": probability_config_sha256,
        "probability_summary.json": probability_summary_sha256,
        "probability_manifest.json": probability_manifest_sha256,
        "all_layer_config.json": all_layer_config_sha256,
        "all_layer_summary.json": all_layer_summary_sha256,
        "all_layer_manifest.json": all_layer_manifest_sha256,
        "layer10_config.json": layer10_config_sha256,
        "layer10_summary.json": layer10_summary_sha256,
        "layer10_manifest.json": layer10_manifest_sha256,
        "reverse_adjudication_config.json": reverse_adjudication_config_sha256,
        "reverse_adjudication_summary.json": reverse_adjudication_summary_sha256,
        "reverse_adjudication_manifest.json": reverse_adjudication_manifest_sha256,
    }
    protocol = {
        "analysis_name": ANALYSIS_NAME,
        "analysis_source_commit": analysis_source_commit,
        "analysis_source_sha256": _sha256(Path(__file__)),
        "canonical_probability_helper_sha256": _sha256(
            Path(str(probability_v2.__file__))
        ),
        "source_experiment_commit": source_experiment_commit,
        "position_analysis_commit": position_analysis_commit,
        "probability_analysis_commit": probability_analysis_commit,
        "all_layer_analysis_commit": all_layer_analysis_commit,
        "layer10_analysis_commit": layer10_analysis_commit,
        "reverse_adjudication_analysis_commit": reverse_adjudication_analysis_commit,
        "source_protocol_fingerprint": source_fingerprint,
        "position_analysis_fingerprint": position_fingerprint,
        "probability_analysis_fingerprint": probability_fingerprint,
        "all_layer_analysis_fingerprint": all_layer_fingerprint,
        "layer10_analysis_fingerprint": layer10_fingerprint,
        "reverse_adjudication_analysis_fingerprint": reverse_adjudication_fingerprint,
        "reverse_adjudication_label": reverse_adjudication_summary[
            "adjudication_label"
        ],
        "inherited_all_layer_failure_signature": inherited_failure_signature,
        "inherited_all_layer_passed_gate_signature": inherited_passed_gate_signature,
        "input_artifact_sha256": artifact_sha256,
        "input_checkpoint_sha256": {
            "source_components": component_hashes,
            "canonical_probability_baselines": baseline_hashes,
            "exact_jvp_float64": exact_float64_hashes,
        },
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "layers": list(SOURCE_LAYERS),
        "queries": list(QUERY_POSITIONS),
        "heads": list(range(12)),
        "component_kinds": list(COMPONENT_KINDS),
        "components_per_site": N_COMPONENTS_PER_SITE,
        "derivative_method": "exact_forward_mode_jvp",
        "derivative_dtype": "float64",
        "derivative_primary_rationale": (
            "The float64 exact JVP evaluates the same fixed representable model "
            "weights with stable analytic operations; the passed float32 exact "
            "JVP corpus is the operational cross-precision control."
        ),
        "probability_source": "canonical_v2_frozen_baseline_checkpoints",
        "readout_source": "pinned_float32_tied_unembedding_exactly_promoted_to_float64",
        "probability_accumulation_dtype": "float64",
        "probability_metric_storage_dtype": "float64",
        "mismatch_control": mismatch_map,
        "top_k": {
            "small": TOP_K_SMALL,
            "large": TOP_K_LARGE,
            "probability_flow_per_sign": FLOW_TOP_K_PER_SIGN,
        },
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "independent_unit": "eight held-out prompt blocks",
        },
        "validity_thresholds": {
            "softmax_max_absolute_sum_error": SOFTMAX_MAX_ABSOLUTE_SUM_ERROR,
            "flow_max_relative_sum_error": FLOW_MAX_RELATIVE_SUM_ERROR,
        },
        "outcome_thresholds": {
            "half_energy_fraction": HALF_ENERGY_THRESHOLD,
            "order_hundreds_energy_fraction": ORDER_HUNDREDS_ENERGY_THRESHOLD,
            "matched_alignment_min_fraction_difference": MATCHED_ALIGNMENT_MIN_DELTA,
            "matched_alignment_max_one_sided_assignment_p": MATCHED_ALIGNMENT_MAX_P,
        },
        "excluded_methods": [
            "finite_difference_derivatives",
            "finite_difference_epsilon_stability_gates",
            "finite_epsilon_kl_claims",
        ],
    }
    analysis_fingerprint = _fingerprint(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    config = {**protocol, "analysis_fingerprint": analysis_fingerprint}
    if config_path.exists():
        existing = _read_json(config_path)
        if existing.get("analysis_fingerprint") != analysis_fingerprint:
            raise RuntimeError("existing output uses a different analysis protocol")
    _atomic_json(config_path, config)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cuda").eval()
    model.requires_grad_(False)
    _validate_model(model)
    unembedding_float32 = model.lm_head.weight.detach()
    unembedding_float64 = unembedding_float32.to(torch.float64)

    baseline_probabilities = {
        block_id: torch.softmax(
            (
                baseline_sequences[block_id].to("cuda")
                @ unembedding_float32.T
            ).to(PROBABILITY_ACCUMULATION_DTYPE),
            dim=1,
        )
        for block_id in test_ids
    }
    if any(
        probabilities.dtype != torch.float64
        for probabilities in baseline_probabilities.values()
    ):
        raise RuntimeError("canonical probability construction downcast detected")
    overlap_rows = [
        {
            "block_id": block_id,
            "hidden_max_abs": float(
                (
                    baseline_sequences[block_id][QUERY_POSITIONS[0] :][
                        QUERY_POSITIONS[1] - QUERY_POSITIONS[0] :
                    ]
                    - baseline_sequences[block_id][QUERY_POSITIONS[1] :]
                )
                .abs()
                .max()
            ),
            "probability_max_abs": float(
                (
                    baseline_probabilities[block_id][QUERY_POSITIONS[0] :][
                        QUERY_POSITIONS[1] - QUERY_POSITIONS[0] :
                    ]
                    - baseline_probabilities[block_id][QUERY_POSITIONS[1] :]
                )
                .abs()
                .max()
            ),
        }
        for block_id in test_ids
    ]
    position_overlap_gate = {
        "passed": all(
            row["hidden_max_abs"] == 0.0
            and row["probability_max_abs"] == 0.0
            for row in overlap_rows
        ),
        "description": (
            "For identical absolute target positions, q47 must exactly equal "
            "q31 offsets 16 through 32 in the frozen canonical baseline."
        ),
        "blocks": overlap_rows,
    }
    if not position_overlap_gate["passed"]:
        raise RuntimeError("q31/q47 canonical baseline alignment failed")

    component_payloads = {
        block_id: _checkpoint(component_paths[f"{block_id}.pt"])
        for block_id in test_ids
    }
    position_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    assignment_position_values: dict[
        tuple[str, str, int, int, int, str], list[float]
    ] = {}
    completed_sites = 0
    validated_component_records = 0
    validated_derivative_calls = 0
    for block_id in test_ids:
        input_token_ids = source_config["blocks"][block_id]["token_ids"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records = _component_records(
                    component_payloads[block_id],
                    block_id=block_id,
                    layer=layer,
                    query=query,
                    source_fingerprint=source_fingerprint,
                    input_token_ids=input_token_ids,
                )
                validated_component_records += len(records)
                relative = _jvp_relative_path(
                    precision="float64",
                    block_id=block_id,
                    layer=layer,
                    query=query,
                )
                if layer == 10:
                    derivative_path = layer10_jvp_artifact_dir / relative
                    derivative_fingerprint = layer10_fingerprint
                    derivative_origin = "layer10_exact_jvp_reused_by_all_layer"
                else:
                    derivative_path = all_layer_jvp_artifact_dir / relative
                    derivative_fingerprint = all_layer_fingerprint
                    derivative_origin = "all_layer_exact_jvp"
                derivative = _load_exact_float64_derivative(
                    derivative_path,
                    block_id=block_id,
                    layer=layer,
                    query=query,
                    analysis_fingerprint=derivative_fingerprint,
                    source_fingerprint=source_fingerprint,
                    input_token_ids=input_token_ids,
                ).to("cuda")
                validated_derivative_calls += 1
                scores = torch.matmul(derivative, unembedding_float64.T)
                if scores.dtype != torch.float64:
                    raise RuntimeError("exact-JVP/readout score dtype changed")
                matched_probabilities = baseline_probabilities[block_id][query:]
                mismatch_id = mismatch_map[block_id]
                mismatched_probabilities = baseline_probabilities[mismatch_id][query:]
                suffix_len = MAX_SEQ_LEN - query
                next_token_values = [
                    input_token_ids[position + 1]
                    if position + 1 < MAX_SEQ_LEN
                    else -1
                    for position in range(query, MAX_SEQ_LEN)
                ]
                next_tokens = torch.tensor(
                    next_token_values, device="cuda", dtype=torch.long
                )

                matched_metrics, matched_identities = (
                    _probability_metrics_float64(
                        scores,
                        matched_probabilities,
                        next_token_ids=next_tokens,
                    )
                )
                mismatched_metrics, mismatched_identities = (
                    _mismatch_metrics_float64(
                        scores, mismatched_probabilities
                    )
                )
                assignment_metrics: dict[str, torch.Tensor] = {}
                for probability_block in test_ids:
                    if probability_block == block_id:
                        assignment_metrics[probability_block] = matched_metrics[
                            "baseline_top_100_fisher_fraction"
                        ]
                    elif probability_block == mismatch_id:
                        assignment_metrics[probability_block] = mismatched_metrics[
                            "baseline_top_100_fisher_fraction"
                        ]
                    else:
                        assignment_metrics[probability_block] = (
                            _alignment_endpoint_float64(
                                scores,
                                baseline_probabilities[probability_block][query:],
                            )
                        )
                identity_rows.extend(
                    {
                        "block_id": block_id,
                        "layer": layer,
                        "query_position": query,
                        "derivative_method": "exact_jvp",
                        "derivative_precision": EXACT_DERIVATIVE_PRECISION,
                        "context": context,
                        **identities,
                    }
                    for context, identities in (
                        ("matched_exact_jvp", matched_identities),
                        (
                            "cyclic_mismatched_exact_jvp",
                            mismatched_identities,
                        ),
                    )
                )

                for component_index, record in enumerate(records):
                    metadata = {
                        key: value
                        for key, value in record.items()
                        if key != "tensor"
                    }
                    for offset in range(suffix_len):
                        next_token_id = (
                            next_token_values[offset]
                            if next_token_values[offset] >= 0
                            else None
                        )
                        row: dict[str, Any] = {
                            **metadata,
                            "derivative_method": "exact_jvp",
                            "derivative_precision": EXACT_DERIVATIVE_PRECISION,
                            "derivative_origin": derivative_origin,
                            "target_position": query + offset,
                            "target_offset": offset,
                            "offset_bin": _offset_bin(offset),
                            "observed_next_token_id": next_token_id,
                            "mismatched_baseline_block": mismatch_id,
                        }
                        for name, tensor in matched_metrics.items():
                            value = float(tensor[component_index, offset])
                            row[f"matched_{name}"] = (
                                None if math.isnan(value) else value
                            )
                        for name, tensor in mismatched_metrics.items():
                            row[f"mismatched_{name}"] = float(
                                tensor[component_index, offset]
                            )
                        row["matched_local_kl_quadratic_coefficient"] = (
                            0.5 * row["matched_fisher_energy"]
                        )
                        for size in (20, 100):
                            key = f"baseline_top_{size}_fisher_fraction"
                            row[f"matched_minus_mismatched_{key}"] = (
                                row[f"matched_{key}"]
                                - row[f"mismatched_{key}"]
                            )
                        row["matched_log_fisher_energy_ratio"] = math.log(
                            max(row["matched_fisher_energy"], 1e-30)
                            / max(row["mismatched_fisher_energy"], 1e-30)
                        )
                        for probability_block, values in assignment_metrics.items():
                            assignment_position_values.setdefault(
                                (
                                    block_id,
                                    probability_block,
                                    layer,
                                    query,
                                    int(record["head"]),
                                    str(record["component_kind"]),
                                ),
                                [],
                            ).append(float(values[component_index, offset]))
                        position_rows.append(row)
                completed_sites += 1
                _atomic_json(
                    output_dir / "analysis_progress.json",
                    {
                        "completed_sites": completed_sites,
                        "position_rows": len(position_rows),
                        "identity_audits": len(identity_rows),
                        "last_site": {
                            "block_id": block_id,
                            "layer": layer,
                            "query_position": query,
                        },
                    },
                )
                del (
                    derivative,
                    scores,
                    matched_metrics,
                    mismatched_metrics,
                    assignment_metrics,
                )

    expected_rows = 8 * len(SOURCE_LAYERS) * N_COMPONENTS_PER_SITE * sum(
        MAX_SEQ_LEN - query for query in QUERY_POSITIONS
    )
    if len(position_rows) != expected_rows:
        raise RuntimeError(
            f"position row count changed: {len(position_rows)} != {expected_rows}"
        )
    observed_target_rows = sum(
        row["observed_next_token_id"] is not None for row in position_rows
    )
    if observed_target_rows != 41_472:
        raise RuntimeError(
            f"observed-next-token row count changed: {observed_target_rows}"
        )
    if len(identity_rows) != 8 * len(SOURCE_LAYERS) * len(QUERY_POSITIONS) * 2:
        raise RuntimeError("probability identity audit count changed")
    if validated_component_records != 1_728 or validated_derivative_calls != 48:
        raise RuntimeError("component/JVP validation count changed")

    position_path = output_dir / "position_metrics.csv"
    case_path = output_dir / "case_metrics.csv"
    identity_path = output_dir / "probability_identity_audit.csv"
    assignment_path = output_dir / "assignment_control.csv"
    _atomic_csv(position_path, position_rows)
    _atomic_csv(identity_path, identity_rows)

    case_rows = _case_rows(position_rows)
    if len(case_rows) != 1_728:
        raise RuntimeError(f"case row count changed: {len(case_rows)}")
    _atomic_csv(case_path, case_rows)

    assignment_case_values: dict[tuple[str, str], list[float]] = {
        (derivative_block, probability_block): []
        for derivative_block in test_ids
        for probability_block in test_ids
    }
    for key, values in assignment_position_values.items():
        derivative_block, probability_block, _, _, _, _ = key
        assignment_case_values[(derivative_block, probability_block)].append(
            statistics.median(values)
        )
    assignment_rows, assignment_test = _assignment_permutation_test(
        test_ids=test_ids,
        case_values=assignment_case_values,
        mismatch_map=mismatch_map,
    )
    if len(assignment_rows) != 64:
        raise RuntimeError("assignment block-pair count changed")
    _atomic_csv(assignment_path, assignment_rows)

    identity_gate = {
        "passed": bool(
            max(
                row["max_absolute_probability_sum_error"]
                for row in identity_rows
            )
            <= SOFTMAX_MAX_ABSOLUTE_SUM_ERROR
            and max(
                row["max_relative_probability_flow_sum_error"]
                for row in identity_rows
            )
            <= FLOW_MAX_RELATIVE_SUM_ERROR
        ),
        "audits": len(identity_rows),
        "max_absolute_probability_sum_error": max(
            row["max_absolute_probability_sum_error"] for row in identity_rows
        ),
        "max_relative_probability_flow_sum_error": max(
            row["max_relative_probability_flow_sum_error"]
            for row in identity_rows
        ),
        "thresholds": protocol["validity_thresholds"],
    }
    canonical_baseline_gate = {
        "passed": True,
        "checkpoints": len(baseline_sequences),
        "checkpoint_dtype": "float32",
        "probability_dtype": "float64",
        "canonical_v2_baseline_reconstruction_gate": probability_summary[
            "baseline_reconstruction_gate"
        ],
        "hash_bound_by_manifest": True,
    }
    component_order_gate = {
        "passed": True,
        "sites": completed_sites,
        "records": validated_component_records,
        "expected_order": [
            {"head": head, "component_kind": kind}
            for head in range(12)
            for kind in COMPONENT_KINDS
        ],
    }
    exact_jvp_input_gate = {
        "passed": True,
        "effective_validity": "PASSED_VIA_HASH_BOUND_REVERSE_ADJUDICATION",
        "float64_primary_calls": validated_derivative_calls,
        "float32_operational_control_passed": all_layer_summary[
            "jvp_integrity_gates"
        ]["float32"]["passed"],
        "all_layer_generated_calls": 32,
        "layer10_reused_calls": 16,
        "all_layer_validity_passed": all_layer_summary["validity_passed"],
        "reverse_adjudication_validity_passed": reverse_adjudication_summary[
            "validity_passed"
        ],
        "reverse_adjudication_label": reverse_adjudication_summary[
            "adjudication_label"
        ],
        "all_layer_cross_precision_passed": all_layer_summary[
            "exact_jvp_cross_precision_gate"
        ]["passed"],
        "hash_bound_checkpoints": len(exact_float64_hashes),
    }
    artifact_join_gate = {
        "passed": True,
        "effective_all_layer_validity": (
            "PASSED_VIA_HASH_BOUND_REVERSE_ADJUDICATION"
        ),
        "source_oracle_passed": source_summary["oracle_gate"]["passed"],
        "canonical_probability_applicable_gates": {
            name: probability_summary[name]["passed"]
            for name in applicable_probability_gates
        },
        "all_layer_validity_passed": all_layer_summary["validity_passed"],
        "all_layer_other_gates_passed": all_layer_other_gates_passed,
        "reverse_adjudication_validity_passed": reverse_adjudication_summary[
            "validity_passed"
        ],
        "reverse_adjudication_label": reverse_adjudication_summary[
            "adjudication_label"
        ],
        "layer10_validity_passed": layer10_summary["validity_passed"],
        "artifact_json_files": len(artifact_sha256),
        "note": (
            "Finite-difference derivative, derivative-sum, unweighted-alignment, "
            "and epsilon-stability gates are not inputs to this exact-JVP analysis."
        ),
    }
    position_strata = _summary_strata(position_rows)
    case_strata = _case_summary_strata(case_rows)
    outcomes = {
        name: _support_outcome(case_strata[name])
        for name in (
            "overall",
            "layer_2",
            "layer_6",
            "layer_10",
            "query_31",
            "query_47",
        )
    }
    validity_passed = all(
        gate["passed"]
        for gate in (
            artifact_join_gate,
            canonical_baseline_gate,
            position_overlap_gate,
            component_order_gate,
            exact_jvp_input_gate,
            identity_gate,
        )
    )

    torch.cuda.synchronize()
    progress_path = output_dir / "analysis_progress.json"
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "manifest.json"
    summary = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "source_commits": {
            "analysis": analysis_source_commit,
            "source_experiment": source_experiment_commit,
            "position_analysis": position_analysis_commit,
            "probability_analysis": probability_analysis_commit,
            "all_layer_exact_jvp": all_layer_analysis_commit,
            "layer10_adjudication": layer10_analysis_commit,
            "reverse_jacobian_adjudication": reverse_adjudication_analysis_commit,
        },
        "target_definition": (
            "For each exact FP64 position-resolved JVP logit derivative g and "
            "frozen canonical next-token distribution p, use s=g-E_p[g], "
            "probability flow p*s, and categorical-Fisher energy sum_v p_v*s_v^2."
        ),
        "probability_accumulation_dtype": "float64",
        "probability_metric_storage_dtype": "float64",
        "scope_note": (
            "These are exact forward-mode local derivatives and local quadratic "
            "KL coefficients, not finite-difference sensitivities, finite-epsilon "
            "KL measurements, or generation effects."
        ),
        "inference_protocol": {
            "independent_unit": "eight held-out prompt blocks",
            "primary_support_aggregation": (
                "Median positions within each component case, then equal weight "
                "for q31/q47, layers, heads, and component kinds within each block."
            ),
            "matched_context_endpoint": (
                "Baseline-top-100 Fisher capture with exact enumeration of all "
                "8! block-to-probability assignments."
            ),
            "position_strata_note": (
                "Position-level summaries are descriptive; primary outcome labels "
                "use the query-balanced case strata."
            ),
            "reuse_note": (
                "This is a fixed-corpus exact-derivative follow-up, not a fresh "
                "held-out replication."
            ),
        },
        "counts": {
            "test_blocks": len(test_ids),
            "frozen_baseline_checkpoints": len(baseline_sequences),
            "exact_float64_jvp_calls": validated_derivative_calls,
            "validated_component_records": validated_component_records,
            "position_metric_rows": len(position_rows),
            "position_rows_with_observed_next_token": observed_target_rows,
            "case_metric_rows": len(case_rows),
            "probability_identity_audits": len(identity_rows),
            "assignment_block_pairs": len(assignment_rows),
        },
        "artifact_join_gate": artifact_join_gate,
        "canonical_baseline_gate": canonical_baseline_gate,
        "absolute_position_overlap_gate": position_overlap_gate,
        "component_order_gate": component_order_gate,
        "exact_jvp_input_gate": exact_jvp_input_gate,
        "probability_identity_gate": identity_gate,
        "validity_passed": validity_passed,
        "interpretation_status": (
            "INTERPRETABLE_EXACT_JVP_CAUSAL_READOUT"
            if validity_passed
            else "INVALID_OR_INCONCLUSIVE"
        ),
        "outcomes": outcomes,
        "matched_context_assignment_test": assignment_test,
        "case_strata": case_strata,
        "position_strata": position_strata,
        "case_summaries": {
            metric: _block_metric_summary(
                case_rows, metric, seed=BOOTSTRAP_SEED + 50_000 + index
            )
            for index, metric in enumerate(
                (
                    "direct_fisher_energy_fraction",
                    "propagated_to_direct_fisher_ratio",
                    "position_fisher_effective_count",
                    "mean_teacher_forced_next_token_log_likelihood_derivative",
                    "median_adaptive_top_20_fisher_fraction",
                    "median_baseline_top_20_fisher_fraction",
                    "median_baseline_top_100_fisher_fraction",
                    "median_tokens_for_50_percent_fisher",
                    "median_tokens_for_90_percent_fisher",
                )
            )
        },
        "fixed_cyclic_mismatch_descriptive": {
            "median_matched_minus_mismatched_baseline_top_100_fisher_fraction": _descriptive_block_metric(
                case_rows,
                "median_matched_minus_mismatched_baseline_top_100_fisher_fraction",
            )
        },
        "mismatch_control": {
            "mapping": mismatch_map,
            "description": (
                "Each exact derivative is reweighted by the next held-out prompt "
                "block's frozen baseline distribution at the same absolute position."
            ),
        },
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "derivative_dtype": "float64",
            "probability_accumulation_dtype": "float64",
        },
        "runtime_seconds": time.monotonic() - started,
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "artifacts": {
            "config": str(config_path),
            "analysis_progress": str(progress_path),
            "position_metrics": str(position_path),
            "case_metrics": str(case_path),
            "probability_identity_audit": str(identity_path),
            "assignment_control": str(assignment_path),
            "summary": str(summary_path),
            "manifest": str(manifest_path),
            "all_layer_exact_jvp_input": str(all_layer_jvp_artifact_dir),
            "layer10_exact_jvp_input": str(layer10_jvp_artifact_dir),
            "reverse_jacobian_adjudication_input": str(
                reverse_adjudication_artifact_dir
            ),
            "canonical_probability_v2_input": str(probability_artifact_dir),
        },
    }
    _atomic_json(summary_path, summary)
    outputs = {
        "config.json": config_path,
        "analysis_progress.json": progress_path,
        "position_metrics.csv": position_path,
        "case_metrics.csv": case_path,
        "probability_identity_audit.csv": identity_path,
        "assignment_control.csv": assignment_path,
        "summary.json": summary_path,
    }
    manifest = {
        "schema_version": 1,
        "analysis_fingerprint": analysis_fingerprint,
        "source_protocol_fingerprint": source_fingerprint,
        "position_analysis_fingerprint": position_fingerprint,
        "probability_analysis_fingerprint": probability_fingerprint,
        "all_layer_analysis_fingerprint": all_layer_fingerprint,
        "layer10_analysis_fingerprint": layer10_fingerprint,
        "reverse_adjudication_analysis_fingerprint": reverse_adjudication_fingerprint,
        "input_artifact_sha256": artifact_sha256,
        "input_checkpoint_sha256": protocol["input_checkpoint_sha256"],
        "outputs_sha256": {
            name: _sha256(path) for name, path in outputs.items()
        },
    }
    _atomic_json(manifest_path, manifest)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-artifact-dir", type=Path, required=True)
    parser.add_argument("--position-artifact-dir", type=Path, required=True)
    parser.add_argument("--probability-artifact-dir", type=Path, required=True)
    parser.add_argument("--all-layer-jvp-artifact-dir", type=Path, required=True)
    parser.add_argument("--layer10-jvp-artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--reverse-adjudication-artifact-dir", type=Path, required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    parser.add_argument("--source-experiment-commit", required=True)
    parser.add_argument("--position-analysis-commit", required=True)
    parser.add_argument("--probability-analysis-commit", required=True)
    parser.add_argument("--all-layer-analysis-commit", required=True)
    parser.add_argument("--layer10-analysis-commit", required=True)
    parser.add_argument("--reverse-adjudication-analysis-commit", required=True)
    args = parser.parse_args()
    cache_value = os.environ.get("HF_HUB_CACHE")
    cache_dir = args.cache_dir or (
        Path(cache_value)
        if cache_value
        else Path.home() / ".cache" / "huggingface" / "hub"
    )
    summary = run_experiment(
        source_artifact_dir=args.source_artifact_dir,
        position_artifact_dir=args.position_artifact_dir,
        probability_artifact_dir=args.probability_artifact_dir,
        all_layer_jvp_artifact_dir=args.all_layer_jvp_artifact_dir,
        layer10_jvp_artifact_dir=args.layer10_jvp_artifact_dir,
        reverse_adjudication_artifact_dir=args.reverse_adjudication_artifact_dir,
        output_dir=args.output_dir,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
        source_experiment_commit=args.source_experiment_commit,
        position_analysis_commit=args.position_analysis_commit,
        probability_analysis_commit=args.probability_analysis_commit,
        all_layer_analysis_commit=args.all_layer_analysis_commit,
        layer10_analysis_commit=args.layer10_analysis_commit,
        reverse_adjudication_analysis_commit=(
            args.reverse_adjudication_analysis_commit
        ),
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if summary["validity_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
