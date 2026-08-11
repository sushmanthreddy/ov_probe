"""Measure position-resolved causal logits under GPT-2's baseline distribution.

The preceding position-resolved experiment found that empirical causal logit
sensitivities are diffuse when all vocabulary coordinates receive equal
Euclidean weight.  This follow-up asks whether those same sensitivities are
compact where the model assigns behavioral probability.  It reuses both
epsilon derivative checkpoint sets, performs one fresh unperturbed forward per
held-out prompt block, and evaluates categorical-Fisher energy and probability
flow.  It does not refit a Jacobian/router or rerun an intervention.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    _atomic_csv,
    _atomic_json,
    _atomic_torch_save,
)
from ovprobe.gpt2_jacobian_gpu_experiment import (
    MODEL_ID,
    MODEL_REVISION,
    _prediction_metrics,
)
from ovprobe.gpt2_position_resolved_causal_logits_gpu_experiment import (
    CONTROL_EPSILON,
    D_MODEL,
    MAX_SEQ_LEN,
    N_COMPONENTS_PER_SITE,
    PRIMARY_EPSILON,
    QUERY_POSITIONS,
    SOURCE_LAYERS,
)


ANALYSIS_NAME = "gpt2-probability-weighted-causal-logits-v2"
PROBABILITY_ACCUMULATION_DTYPE = torch.float64
TOP_K_SMALL = 20
TOP_K_LARGE = 100
FLOW_TOP_K_PER_SIGN = 10
BOOTSTRAP_DRAWS = 2_000
BOOTSTRAP_SEED = 20_260_811
BASELINE_MIN_COSINE = 0.999999
BASELINE_MAX_RELATIVE_L2 = 1e-5
SOFTMAX_MAX_ABSOLUTE_SUM_ERROR = 2e-6
FLOW_MAX_RELATIVE_SUM_ERROR = 1e-5
EPSILON_MIN_BLOCK_MEDIAN_COSINE = 0.99
EPSILON_MAX_BLOCK_MEDIAN_TOP20_DIFFERENCE = 0.02
EPSILON_MIN_BLOCK_MEDIAN_FISHER_RATIO = 0.8
EPSILON_MAX_BLOCK_MEDIAN_FISHER_RATIO = 1.2
HALF_ENERGY_THRESHOLD = 0.50
ORDER_HUNDREDS_ENERGY_THRESHOLD = 0.80
MATCHED_ALIGNMENT_MIN_DELTA = 0.02
MATCHED_ALIGNMENT_MAX_P = 0.05
MIN_STABILITY_FISHER_ENERGY = 1e-12
MAX_LOW_ENERGY_STABILITY_FRACTION = 0.01
UNWEIGHTED_ALIGNMENT_MAX_ABSOLUTE_DIFFERENCE = 5e-6
DERIVATIVE_SUM_MIN_BLOCK_MEDIAN_COSINE = 0.99
DERIVATIVE_SUM_MAX_BLOCK_MEDIAN_RELATIVE_L2 = 0.02


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def _offset_bin(offset: int) -> str:
    if offset == 0:
        return "direct_0"
    if offset <= 4:
        return "near_1_4"
    if offset <= 15:
        return "middle_5_15"
    return "far_16_plus"


def _baseline_sequence(
    model: nn.Module, input_ids: torch.Tensor
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    captured: dict[str, Any] = {}

    def capture(module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        tensor = output if torch.is_tensor(output) else output[0]
        captured["sequence"] = tensor.detach().float().cpu()
        captured["gpu_suffix_sums"] = {
            query: tensor[:, query:, :].sum(dim=1).detach().float().cpu()
            for query in QUERY_POSITIONS
        }

    handle = model.transformer.ln_f.register_forward_hook(capture)
    try:
        with torch.no_grad():
            model.transformer(
                input_ids=input_ids,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )
    finally:
        handle.remove()
    if set(captured) != {"sequence", "gpu_suffix_sums"}:
        raise RuntimeError("baseline final-LayerNorm hook did not fire exactly")
    sequence = captured["sequence"].squeeze(0)
    if sequence.shape != (MAX_SEQ_LEN, D_MODEL):
        raise RuntimeError(f"baseline sequence shape changed: {tuple(sequence.shape)}")
    gpu_suffix_sums = {
        query: captured["gpu_suffix_sums"][query].squeeze(0)
        for query in QUERY_POSITIONS
    }
    if any(value.shape != (D_MODEL,) for value in gpu_suffix_sums.values()):
        raise RuntimeError("baseline GPU suffix-sum shape changed")
    return sequence, gpu_suffix_sums


def _checkpointed_baseline(
    *,
    path: Path,
    block_id: str,
    analysis_fingerprint: str,
    input_ids: torch.Tensor,
    compute: Any,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[str, Any]]:
    call_id = f"probability_baseline_{block_id}"
    expected_ids_sha256 = hashlib.sha256(
        input_ids.detach().cpu().numpy().tobytes()
    ).hexdigest()
    if path.exists():
        payload = _checkpoint(path)
        if payload.get("call_id") != call_id:
            raise RuntimeError(f"baseline call mismatch at {path}")
        if payload.get("analysis_fingerprint") != analysis_fingerprint:
            raise RuntimeError(f"baseline analysis mismatch at {path}")
        if payload.get("input_ids_sha256") != expected_ids_sha256:
            raise RuntimeError(f"baseline token mismatch at {path}")
        sequence = payload["sequence"]
        gpu_suffix_sums = payload["gpu_suffix_sums"]
        if (
            sequence.shape != (MAX_SEQ_LEN, D_MODEL)
            or sequence.dtype != torch.float32
            or not bool(torch.isfinite(sequence).all())
        ):
            raise RuntimeError(f"baseline checkpoint shape changed at {path}")
        if set(gpu_suffix_sums) != set(QUERY_POSITIONS):
            raise RuntimeError(f"baseline suffix sums changed at {path}")
        if any(
            value.shape != (D_MODEL,)
            or value.dtype != torch.float32
            or not bool(torch.isfinite(value).all())
            for value in gpu_suffix_sums.values()
        ):
            raise RuntimeError(f"invalid baseline suffix sum at {path}")
        return sequence, gpu_suffix_sums, {**payload["runtime"], "reused": True}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    sequence, gpu_suffix_sums = compute()
    torch.cuda.synchronize()
    runtime = {
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    _atomic_torch_save(
        path,
        {
            "schema_version": 1,
            "call_id": call_id,
            "analysis_fingerprint": analysis_fingerprint,
            "input_ids_sha256": expected_ids_sha256,
            "sequence": sequence,
            "gpu_suffix_sums": gpu_suffix_sums,
            "runtime": runtime,
        },
    )
    return sequence, gpu_suffix_sums, {**runtime, "reused": False}


def _bootstrap_interval(block_values: list[float], *, seed: int) -> list[float]:
    generator = random.Random(seed)
    draws = [
        statistics.fmean(
            block_values[generator.randrange(len(block_values))]
            for _ in block_values
        )
        for _ in range(BOOTSTRAP_DRAWS)
    ]
    draws.sort()

    def quantile(probability: float) -> float:
        position = probability * (len(draws) - 1)
        low = math.floor(position)
        high = math.ceil(position)
        if low == high:
            return draws[low]
        weight = position - low
        return draws[low] * (1 - weight) + draws[high] * weight

    return [quantile(0.025), quantile(0.975)]


def _block_metric_summary(
    rows: list[dict[str, Any]], metric: str, *, seed: int
) -> dict[str, Any]:
    blocks = sorted({str(row["block_id"]) for row in rows})
    if blocks != [f"test_{index:02d}" for index in range(8)]:
        raise RuntimeError(f"block inference set changed for {metric}: {blocks}")
    block_values = [
        statistics.median(
            float(row[metric])
            for row in rows
            if row["block_id"] == block and row[metric] is not None
        )
        for block in blocks
    ]
    return {
        "equal_block_mean_of_block_medians": statistics.fmean(block_values),
        "block_medians": dict(zip(blocks, block_values, strict=True)),
        "paired_block_bootstrap_ci_95": _bootstrap_interval(
            block_values, seed=seed
        ),
    }


def _descriptive_block_metric(
    rows: list[dict[str, Any]], metric: str
) -> dict[str, Any]:
    blocks = sorted({str(row["block_id"]) for row in rows})
    block_values = {
        block: statistics.median(
            float(row[metric]) for row in rows if row["block_id"] == block
        )
        for block in blocks
    }
    return {
        "equal_block_mean_of_block_medians": statistics.fmean(
            block_values.values()
        ),
        "block_medians": block_values,
        "inference": (
            "Descriptive only; the fixed cyclic mapping couples neighboring "
            "block contrasts. Exact assignment inference is reported separately."
        ),
    }


def _summary_strata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    predicates = {
        "overall": lambda row: True,
        **{
            f"layer_{layer}": lambda row, value=layer: int(row["layer"]) == value
            for layer in SOURCE_LAYERS
        },
        **{
            f"query_{query}": lambda row, value=query: int(row["query_position"])
            == value
            for query in QUERY_POSITIONS
        },
        **{
            f"component_{kind}": lambda row, value=kind: row["component_kind"]
            == value
            for kind in (
                "whole_head",
                "max_attention_edge",
                "max_edge_norm_edge",
            )
        },
        **{
            f"offset_{name}": lambda row, value=name: row["offset_bin"] == value
            for name in (
                "direct_0",
                "near_1_4",
                "middle_5_15",
                "far_16_plus",
            )
        },
    }
    metrics = (
        "matched_adaptive_top_20_fisher_fraction",
        "matched_adaptive_top_100_fisher_fraction",
        "matched_baseline_top_20_fisher_fraction",
        "matched_baseline_top_100_fisher_fraction",
        "matched_fisher_participation_ratio",
        "matched_tokens_for_50_percent_fisher",
        "matched_tokens_for_90_percent_fisher",
        "matched_baseline_top_20_probability_mass",
        "matched_baseline_top_100_probability_mass",
        "matched_positive_flow_top_10_fraction",
        "matched_negative_flow_top_10_fraction",
        "matched_raw_centered_logit_top_20_energy_fraction",
    )
    output: dict[str, Any] = {}
    seed_index = 0
    for name, predicate in predicates.items():
        selected = [row for row in rows if predicate(row)]
        summaries = {}
        for metric in metrics:
            summaries[metric] = _block_metric_summary(
                selected,
                metric,
                seed=BOOTSTRAP_SEED + 100 * seed_index + len(summaries),
            )
        seed_index += 1
        output[name] = {"rows": len(selected), "metrics": summaries}
    return output


def _case_summary_strata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    predicates = {
        "overall": lambda row: True,
        **{
            f"layer_{layer}": lambda row, value=layer: int(row["layer"]) == value
            for layer in SOURCE_LAYERS
        },
        **{
            f"query_{query}": lambda row, value=query: int(row["query_position"])
            == value
            for query in QUERY_POSITIONS
        },
    }
    metrics = (
        "median_adaptive_top_20_fisher_fraction",
        "median_adaptive_top_100_fisher_fraction",
        "median_baseline_top_20_fisher_fraction",
        "median_baseline_top_100_fisher_fraction",
        "median_fisher_participation_ratio",
        "median_tokens_for_50_percent_fisher",
        "median_tokens_for_90_percent_fisher",
        "median_baseline_top_20_probability_mass",
        "median_baseline_top_100_probability_mass",
        "median_positive_flow_top_10_fraction",
        "median_negative_flow_top_10_fraction",
        "median_raw_centered_logit_top_20_energy_fraction",
    )
    output: dict[str, Any] = {}
    for stratum_index, (name, predicate) in enumerate(predicates.items()):
        selected = [row for row in rows if predicate(row)]
        output[name] = {
            "cases": len(selected),
            "metrics": {
                metric: _block_metric_summary(
                    selected,
                    metric,
                    seed=BOOTSTRAP_SEED + 20_000 + stratum_index * 100 + index,
                )
                for index, metric in enumerate(metrics)
            },
        }
    return output


def _support_outcome(stratum: dict[str, Any]) -> dict[str, Any]:
    metrics = stratum["metrics"]
    adaptive20 = metrics["median_adaptive_top_20_fisher_fraction"][
        "paired_block_bootstrap_ci_95"
    ]
    adaptive100 = metrics["median_adaptive_top_100_fisher_fraction"][
        "paired_block_bootstrap_ci_95"
    ]
    baseline20 = metrics["median_baseline_top_20_fisher_fraction"][
        "paired_block_bootstrap_ci_95"
    ]
    baseline100 = metrics["median_baseline_top_100_fisher_fraction"][
        "paired_block_bootstrap_ci_95"
    ]
    if adaptive20[0] >= HALF_ENERGY_THRESHOLD:
        if baseline20[0] >= HALF_ENERGY_THRESHOLD:
            support_label = "ORDER_TENS_BASELINE_ALIGNED"
        elif baseline100[0] >= ORDER_HUNDREDS_ENERGY_THRESHOLD:
            support_label = "ORDER_TENS_ADAPTIVE_ORDER_HUNDREDS_BASELINE"
        else:
            support_label = "ORDER_TENS_ADAPTIVE_ONLY"
    elif adaptive20[1] < HALF_ENERGY_THRESHOLD and adaptive100[0] >= ORDER_HUNDREDS_ENERGY_THRESHOLD:
        support_label = "ORDER_HUNDREDS_ADAPTIVE"
    elif adaptive100[1] < HALF_ENERGY_THRESHOLD:
        support_label = "DIFFUSE_BEYOND_100"
    else:
        support_label = "MIXED_OR_INCONCLUSIVE"
    return {
        "support_scale": support_label,
        "thresholds": {
            "half_energy_fraction": HALF_ENERGY_THRESHOLD,
            "order_hundreds_energy_fraction": ORDER_HUNDREDS_ENERGY_THRESHOLD,
        },
    }


def _probability_metrics(
    scores: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    next_token_ids: torch.Tensor | None,
    retain_state: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, dict[str, float]]:
    if scores.ndim != 3 or scores.shape[2] != probabilities.shape[1]:
        raise RuntimeError("score/probability vocabulary shape mismatch")
    if probabilities.shape[0] != scores.shape[1]:
        raise RuntimeError("score/probability position shape mismatch")
    probability_scores = scores.to(PROBABILITY_ACCUMULATION_DTYPE)
    if probabilities.dtype != PROBABILITY_ACCUMULATION_DTYPE:
        raise RuntimeError("probability tensor is not float64")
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
        ).max().item()
    )
    total_variation = 0.5 * flow.abs().sum(dim=2)
    fisher_pr = fisher.square() / fisher_contribution.square().sum(dim=2).clamp_min(
        tiny
    )

    sorted_fisher = torch.sort(fisher_contribution, dim=2, descending=True).values
    cumulative_fisher = torch.cumsum(sorted_fisher, dim=2)
    adaptive20 = sorted_fisher[:, :, :TOP_K_SMALL].sum(dim=2) / fisher
    adaptive100 = sorted_fisher[:, :, :TOP_K_LARGE].sum(dim=2) / fisher
    count50 = torch.searchsorted(
        cumulative_fisher,
        (HALF_ENERGY_THRESHOLD * fisher)[:, :, None],
    ).squeeze(2) + 1
    count90 = torch.searchsorted(
        cumulative_fisher,
        (0.90 * fisher)[:, :, None],
    ).squeeze(2) + 1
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

    uniform_centered = scores - scores.mean(dim=2, keepdim=True)
    raw_energy = uniform_centered.square().sum(dim=2).clamp_min(
        torch.finfo(scores.dtype).tiny
    )
    raw_top20 = torch.topk(
        uniform_centered.abs(), TOP_K_SMALL, dim=2
    ).values.square().sum(dim=2) / raw_energy

    metrics: dict[str, torch.Tensor] = {
        "fisher_energy": fisher,
        "local_total_variation_coefficient": total_variation,
        "fisher_participation_ratio": fisher_pr,
        "adaptive_top_20_fisher_fraction": adaptive20,
        "adaptive_top_100_fisher_fraction": adaptive100,
        "tokens_for_50_percent_fisher": count50.float(),
        "tokens_for_90_percent_fisher": count90.float(),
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
        )
        nan_score = torch.full_like(target_score, torch.nan)
        nan_position = torch.full_like(target_probability, torch.nan)
        nan_rank = torch.full_like(target_rank.float(), torch.nan)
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
                    valid, target_rank.float(), nan_rank
                )[None, :].expand(scores.shape[0], -1),
            }
        )
    cpu_metrics = {
        key: value.detach().float().cpu() for key, value in metrics.items()
    }
    state = (
        {
            "centered": centered,
            "fisher_energy": fisher,
            "adaptive_top20": adaptive20,
        }
        if retain_state
        else None
    )
    identities = {
        "max_absolute_probability_sum_error": probability_sum_error,
        "max_relative_probability_flow_sum_error": flow_relative_sum_error,
    }
    return cpu_metrics, state, identities


def _epsilon_stability(
    primary: dict[str, torch.Tensor],
    control: dict[str, torch.Tensor],
    probabilities: torch.Tensor,
) -> dict[str, torch.Tensor]:
    tiny = torch.finfo(primary["centered"].dtype).tiny
    left = primary["centered"]
    right = control["centered"]
    ordinary_cosine = (left * right).sum(dim=2) / (
        torch.linalg.vector_norm(left, dim=2)
        * torch.linalg.vector_norm(right, dim=2)
    ).clamp_min(tiny)
    weighted_dot = (left * right * probabilities[None, :, :]).sum(dim=2)
    fisher_cosine = weighted_dot / torch.sqrt(
        primary["fisher_energy"] * control["fisher_energy"]
    ).clamp_min(tiny)
    eligible = (
        primary["fisher_energy"] >= MIN_STABILITY_FISHER_ENERGY
    ) & (control["fisher_energy"] >= MIN_STABILITY_FISHER_ENERGY)
    return {
        "probability_centered_logit_cosine": ordinary_cosine.detach().float().cpu(),
        "fisher_weighted_cosine": fisher_cosine.detach().float().cpu(),
        "absolute_adaptive_top_20_fisher_fraction_difference": (
            primary["adaptive_top20"] - control["adaptive_top20"]
        ).abs().detach().float().cpu(),
        "control_to_primary_fisher_energy_ratio": (
            control["fisher_energy"] / primary["fisher_energy"].clamp_min(tiny)
        ).detach().float().cpu(),
        "primary_fisher_energy": primary["fisher_energy"].detach().float().cpu(),
        "control_fisher_energy": control["fisher_energy"].detach().float().cpu(),
        "stability_eligible": eligible.detach().cpu(),
    }


def _stability_state(
    scores: torch.Tensor, probabilities: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    probability_scores = scores.to(PROBABILITY_ACCUMULATION_DTYPE)
    if probabilities.dtype != PROBABILITY_ACCUMULATION_DTYPE:
        raise RuntimeError("probability tensor is not float64")
    tiny = torch.finfo(PROBABILITY_ACCUMULATION_DTYPE).tiny
    mean = torch.einsum("cpv,pv->cp", probability_scores, probabilities)
    centered = probability_scores - mean[:, :, None]
    flow = centered * probabilities[None, :, :]
    contribution = centered.square() * probabilities[None, :, :]
    fisher = contribution.sum(dim=2).clamp_min(tiny)
    adaptive20 = torch.topk(contribution, TOP_K_SMALL, dim=2).values.sum(
        dim=2
    ) / fisher
    identities = {
        "max_absolute_probability_sum_error": float(
            (probabilities.sum(dim=1) - 1.0).abs().max().item()
        ),
        "max_relative_probability_flow_sum_error": float(
            (
                flow.sum(dim=2).abs()
                / flow.abs().sum(dim=2).clamp_min(tiny)
            ).max().item()
        ),
    }
    return {
        "centered": centered,
        "fisher_energy": fisher,
        "adaptive_top20": adaptive20,
    }, identities


def _mismatch_metrics(
    scores: torch.Tensor, probabilities: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    probability_scores = scores.to(PROBABILITY_ACCUMULATION_DTYPE)
    if probabilities.dtype != PROBABILITY_ACCUMULATION_DTYPE:
        raise RuntimeError("probability tensor is not float64")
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
        "fisher_energy": fisher.detach().float().cpu(),
        "baseline_top_20_fisher_fraction": (
            selected[:, :, :TOP_K_SMALL].sum(dim=2) / fisher
        ).detach().float().cpu(),
        "baseline_top_100_fisher_fraction": (
            selected.sum(dim=2) / fisher
        ).detach().float().cpu(),
        "baseline_top_20_probability_mass": probability_values[
            :, :TOP_K_SMALL
        ].sum(dim=1)[None, :].expand(scores.shape[0], -1).detach().float().cpu(),
        "baseline_top_100_probability_mass": probability_values.sum(dim=1)[
            None, :
        ].expand(scores.shape[0], -1).detach().float().cpu(),
    }
    identities = {
        "max_absolute_probability_sum_error": float(
            (probabilities.sum(dim=1) - 1.0).abs().max().item()
        ),
        "max_relative_probability_flow_sum_error": float(
            (
                flow.sum(dim=2).abs()
                / flow.abs().sum(dim=2).clamp_min(tiny)
            ).max().item()
        ),
    }
    return metrics, identities


def _alignment_endpoint(
    scores: torch.Tensor, probabilities: torch.Tensor
) -> torch.Tensor:
    """Return Fisher capture by the baseline top-100 set for one assignment."""
    probability_scores = scores.to(PROBABILITY_ACCUMULATION_DTYPE)
    if probabilities.dtype != PROBABILITY_ACCUMULATION_DTYPE:
        raise RuntimeError("probability tensor is not float64")
    tiny = torch.finfo(PROBABILITY_ACCUMULATION_DTYPE).tiny
    mean = torch.einsum("cpv,pv->cp", probability_scores, probabilities)
    centered = probability_scores - mean[:, :, None]
    contribution = centered.square() * probabilities[None, :, :]
    fisher = contribution.sum(dim=2).clamp_min(tiny)
    top100 = torch.topk(probabilities, TOP_K_LARGE, dim=1).indices
    selected = contribution.gather(
        2, top100[None, :, :].expand(scores.shape[0], -1, -1)
    )
    return (selected.sum(dim=2) / fisher).detach().float().cpu()


def _assignment_permutation_test(
    *,
    test_ids: list[str],
    case_values: dict[tuple[str, str], list[float]],
    mismatch_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pair_rows: list[dict[str, Any]] = []
    matrix: dict[tuple[str, str], float] = {}
    expected_cases = len(SOURCE_LAYERS) * len(QUERY_POSITIONS) * N_COMPONENTS_PER_SITE
    for derivative_block in test_ids:
        for probability_block in test_ids:
            values = case_values[(derivative_block, probability_block)]
            if len(values) != expected_cases:
                raise RuntimeError(
                    f"assignment case count changed for {derivative_block}/"
                    f"{probability_block}: {len(values)}"
                )
            score = statistics.median(values)
            matrix[(derivative_block, probability_block)] = score
            pair_rows.append(
                {
                    "derivative_block": derivative_block,
                    "probability_block": probability_block,
                    "component_cases": len(values),
                    "median_case_median_baseline_top_100_fisher_fraction": score,
                    "is_matched": derivative_block == probability_block,
                    "is_fixed_cyclic_mismatch": mismatch_map[derivative_block]
                    == probability_block,
                }
            )

    observed = statistics.fmean(
        matrix[(block_id, block_id)] for block_id in test_ids
    )
    cyclic = statistics.fmean(
        matrix[(block_id, mismatch_map[block_id])] for block_id in test_ids
    )
    assignment_scores = [
        statistics.fmean(
            matrix[(derivative_block, probability_block)]
            for derivative_block, probability_block in zip(
                test_ids, assignment, strict=True
            )
        )
        for assignment in itertools.permutations(test_ids)
    ]
    greater_equal = sum(score >= observed for score in assignment_scores)
    exact_p = greater_equal / len(assignment_scores)
    null_mean = statistics.fmean(assignment_scores)
    effect = observed - null_mean
    if exact_p <= MATCHED_ALIGNMENT_MAX_P and effect >= MATCHED_ALIGNMENT_MIN_DELTA:
        label = "MATCHED_BASELINE_ENRICHED"
    else:
        label = "NO_SUBSTANTIVE_MATCHED_ENRICHMENT"
    return pair_rows, {
        "endpoint": (
            "Within each derivative/probability block pair, median across "
            "positions within each of 216 equally weighted component cases, then "
            "median across cases; test the mean of eight matched block scores."
        ),
        "matched_score": observed,
        "fixed_cyclic_mismatch_score": cyclic,
        "matched_minus_fixed_cyclic_mismatch": observed - cyclic,
        "all_assignment_null_mean": null_mean,
        "matched_minus_assignment_null_mean": effect,
        "one_sided_exact_assignment_p": exact_p,
        "assignments": len(assignment_scores),
        "greater_or_equal_assignments": greater_equal,
        "classification": label,
        "thresholds": {
            "min_fraction_difference": MATCHED_ALIGNMENT_MIN_DELTA,
            "max_one_sided_p": MATCHED_ALIGNMENT_MAX_P,
        },
        "note": (
            "The fixed cyclic mismatch is descriptive because its neighboring "
            "contrasts are dependent; inference enumerates all 8! assignments."
        ),
    }


def _epsilon_stratum_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = sorted({str(row["block_id"]) for row in rows})
    if blocks != [f"test_{index:02d}" for index in range(8)]:
        raise RuntimeError("epsilon stability block set changed")
    metrics = (
        "probability_centered_logit_cosine",
        "fisher_weighted_cosine",
        "absolute_adaptive_top_20_fisher_fraction_difference",
        "control_to_primary_fisher_energy_ratio",
    )
    eligible = [row for row in rows if bool(row["stability_eligible"])]
    excluded_fraction = 1.0 - len(eligible) / len(rows)
    empty_eligible_blocks = [
        block
        for block in blocks
        if not any(row["block_id"] == block for row in eligible)
    ]
    if empty_eligible_blocks:
        return {
            "rows": len(rows),
            "eligible_rows": len(eligible),
            "low_energy_excluded_fraction": excluded_fraction,
            "empty_eligible_blocks": empty_eligible_blocks,
            "passed": False,
            "reason": (
                "At least one prompt block had no row above the predeclared "
                "minimum Fisher-energy threshold."
            ),
        }
    block_medians = {
        metric: {
            block: statistics.median(
                float(row[metric])
                for row in eligible
                if row["block_id"] == block
            )
            for block in blocks
        }
        for metric in metrics
    }
    passed = bool(
        min(block_medians["probability_centered_logit_cosine"].values())
        >= EPSILON_MIN_BLOCK_MEDIAN_COSINE
        and min(block_medians["fisher_weighted_cosine"].values())
        >= EPSILON_MIN_BLOCK_MEDIAN_COSINE
        and max(
            block_medians[
                "absolute_adaptive_top_20_fisher_fraction_difference"
            ].values()
        )
        <= EPSILON_MAX_BLOCK_MEDIAN_TOP20_DIFFERENCE
        and min(
            block_medians["control_to_primary_fisher_energy_ratio"].values()
        )
        >= EPSILON_MIN_BLOCK_MEDIAN_FISHER_RATIO
        and max(
            block_medians["control_to_primary_fisher_energy_ratio"].values()
        )
        <= EPSILON_MAX_BLOCK_MEDIAN_FISHER_RATIO
        and excluded_fraction <= MAX_LOW_ENERGY_STABILITY_FRACTION
    )
    return {
        "rows": len(rows),
        "eligible_rows": len(eligible),
        "low_energy_excluded_fraction": excluded_fraction,
        "empty_eligible_blocks": [],
        "passed": passed,
        "minimum_block_median_probability_centered_logit_cosine": min(
            block_medians["probability_centered_logit_cosine"].values()
        ),
        "minimum_block_median_fisher_weighted_cosine": min(
            block_medians["fisher_weighted_cosine"].values()
        ),
        "maximum_block_median_absolute_top20_difference": max(
            block_medians[
                "absolute_adaptive_top_20_fisher_fraction_difference"
            ].values()
        ),
        "minimum_block_median_fisher_energy_ratio": min(
            block_medians["control_to_primary_fisher_energy_ratio"].values()
        ),
        "maximum_block_median_fisher_energy_ratio": max(
            block_medians["control_to_primary_fisher_energy_ratio"].values()
        ),
        "block_medians": block_medians,
    }


def run_experiment(
    *,
    source_artifact_dir: Path,
    position_artifact_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
    source_experiment_commit: str,
    position_analysis_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for commit in (
        analysis_source_commit,
        source_experiment_commit,
        position_analysis_commit,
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
    source_config = json.loads(source_config_path.read_text())
    source_summary = json.loads(source_summary_path.read_text())
    position_config = json.loads(position_config_path.read_text())
    position_summary = json.loads(position_summary_path.read_text())
    position_manifest = json.loads(position_manifest_path.read_text())
    source_fingerprint = str(source_config["protocol_fingerprint"])
    position_fingerprint = str(position_config["analysis_fingerprint"])
    if source_summary.get("protocol_fingerprint") != source_fingerprint:
        raise RuntimeError("source summary fingerprint mismatch")
    if position_summary.get("analysis_fingerprint") != position_fingerprint:
        raise RuntimeError("position summary fingerprint mismatch")
    if position_manifest.get("analysis_fingerprint") != position_fingerprint:
        raise RuntimeError("position manifest fingerprint mismatch")
    if not source_summary["oracle_gate"]["passed"]:
        raise RuntimeError("source oracle gate failed")
    if not position_summary["reconstruction_gate"]["passed"]:
        raise RuntimeError("position reconstruction gate failed")
    if not position_summary["epsilon_stability_gate"]["passed"]:
        raise RuntimeError("position epsilon gate failed")
    if position_summary.get("global_classification") != "DIFFUSE_PER_POSITION":
        raise RuntimeError("position source classification changed")
    if position_config.get("analysis_source_commit") != position_analysis_commit:
        raise RuntimeError("position source commit mismatch")
    if position_config.get("source_experiment_commit") != source_experiment_commit:
        raise RuntimeError("trained source commit mismatch")
    if source_config.get("model_id") != MODEL_ID or source_config.get(
        "model_revision"
    ) != MODEL_REVISION:
        raise RuntimeError("source model pin mismatch")
    if tuple(source_config.get("source_layers", ())) != SOURCE_LAYERS:
        raise RuntimeError("source layer set mismatch")
    if tuple(source_config.get("query_positions", ())) != QUERY_POSITIONS:
        raise RuntimeError("source query set mismatch")
    if source_config.get("all_heads") != list(range(12)):
        raise RuntimeError("source head set mismatch")
    if source_config.get("component_kinds") != [
        "whole_head",
        "max_attention_edge",
        "max_edge_norm_edge",
    ]:
        raise RuntimeError("source component-kind order mismatch")
    if tuple(source_config.get("intervention_epsilons", ())) != (
        PRIMARY_EPSILON,
        CONTROL_EPSILON,
    ):
        raise RuntimeError("source epsilon set mismatch")

    position_hashes = position_manifest.get("outputs_sha256", {})
    for name, expected in position_hashes.items():
        path = position_artifact_dir / Path(name).name
        if not path.exists() or _sha256(path) != expected:
            raise RuntimeError(f"position output hash mismatch: {path}")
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
    source_checkpoints = source_artifact_dir / "checkpoints"
    derivative_checkpoints = position_artifact_dir / "checkpoints" / "position_derivatives"
    derivative_paths: list[Path] = []
    intervention_paths: list[Path] = []
    for block_id in test_ids:
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                for epsilon in (PRIMARY_EPSILON, CONTROL_EPSILON):
                    source_call_id = (
                        f"test_intervention_{block_id}_layer{layer}_q{query}_"
                        f"eps{epsilon:g}"
                    )
                    intervention_paths.append(
                        source_checkpoints / "interventions" / f"{source_call_id}.pt"
                    )
                    derivative_paths.append(
                        derivative_checkpoints
                        / f"position_resolved_{source_call_id}.pt"
                    )
    component_paths = [
        source_checkpoints / "components" / f"{block_id}.pt"
        for block_id in test_ids
    ]
    if (
        len(derivative_paths) != 96
        or len(intervention_paths) != 96
        or len(component_paths) != 8
        or any(not path.is_file() for path in derivative_paths)
        or any(not path.is_file() for path in intervention_paths)
        or any(not path.is_file() for path in component_paths)
    ):
        raise RuntimeError("canonical input checkpoint set is incomplete")
    input_checkpoint_sha256 = {
        "position_derivatives": {
            path.name: _sha256(path) for path in derivative_paths
        },
        "source_interventions": {
            path.name: _sha256(path) for path in intervention_paths
        },
        "source_components": {
            path.name: _sha256(path) for path in component_paths
        },
    }

    analysis_source_sha256 = _sha256(Path(__file__))
    protocol = {
        "analysis_name": ANALYSIS_NAME,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_protocol_fingerprint": source_fingerprint,
        "position_analysis_fingerprint": position_fingerprint,
        "source_config_sha256": _sha256(source_config_path),
        "source_summary_sha256": _sha256(source_summary_path),
        "position_config_sha256": _sha256(position_config_path),
        "position_summary_sha256": _sha256(position_summary_path),
        "position_manifest_sha256": _sha256(position_manifest_path),
        "input_checkpoint_sha256": input_checkpoint_sha256,
        "analysis_source_sha256": analysis_source_sha256,
        "analysis_source_commit": analysis_source_commit,
        "source_experiment_commit": source_experiment_commit,
        "position_analysis_commit": position_analysis_commit,
        "primary_epsilon": PRIMARY_EPSILON,
        "control_epsilon": CONTROL_EPSILON,
        "layers": list(SOURCE_LAYERS),
        "queries": list(QUERY_POSITIONS),
        "components_per_site": N_COMPONENTS_PER_SITE,
        "probability_accumulation_dtype": "float64",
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
            "baseline_min_cosine": BASELINE_MIN_COSINE,
            "baseline_max_relative_l2": BASELINE_MAX_RELATIVE_L2,
            "softmax_max_absolute_sum_error": SOFTMAX_MAX_ABSOLUTE_SUM_ERROR,
            "flow_max_relative_sum_error": FLOW_MAX_RELATIVE_SUM_ERROR,
            "epsilon_min_every_block_median_cosine": EPSILON_MIN_BLOCK_MEDIAN_COSINE,
            "epsilon_max_every_block_median_top20_difference": EPSILON_MAX_BLOCK_MEDIAN_TOP20_DIFFERENCE,
            "epsilon_fisher_energy_ratio_interval": [
                EPSILON_MIN_BLOCK_MEDIAN_FISHER_RATIO,
                EPSILON_MAX_BLOCK_MEDIAN_FISHER_RATIO,
            ],
            "minimum_stability_fisher_energy": MIN_STABILITY_FISHER_ENERGY,
            "maximum_low_energy_stability_fraction": MAX_LOW_ENERGY_STABILITY_FRACTION,
            "unweighted_alignment_max_absolute_difference": UNWEIGHTED_ALIGNMENT_MAX_ABSOLUTE_DIFFERENCE,
            "derivative_sum_min_block_median_cosine": DERIVATIVE_SUM_MIN_BLOCK_MEDIAN_COSINE,
            "derivative_sum_max_block_median_relative_l2": DERIVATIVE_SUM_MAX_BLOCK_MEDIAN_RELATIVE_L2,
        },
        "outcome_thresholds": {
            "half_energy_fraction": HALF_ENERGY_THRESHOLD,
            "order_hundreds_energy_fraction": ORDER_HUNDREDS_ENERGY_THRESHOLD,
            "matched_alignment_min_fraction_difference": MATCHED_ALIGNMENT_MIN_DELTA,
            "matched_alignment_max_one_sided_assignment_p": MATCHED_ALIGNMENT_MAX_P,
        },
    }
    analysis_fingerprint = _fingerprint(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    config = {**protocol, "analysis_fingerprint": analysis_fingerprint}
    if config_path.exists():
        existing = json.loads(config_path.read_text())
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
    if (
        type(model).__name__ != "GPT2LMHeadModel"
        or model.config.n_layer != 12
        or model.config.n_head != 12
        or model.config.n_embd != D_MODEL
        or model.lm_head.bias is not None
        or model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr()
    ):
        raise RuntimeError("experiment is fixed to tied-unembedding GPT-2-small")
    unembedding = model.lm_head.weight.detach()

    if len(list(derivative_checkpoints.glob("*.pt"))) != 96:
        raise RuntimeError("position derivative checkpoint count changed")
    baseline_checkpoint_dir = output_dir / "checkpoints" / "baselines"
    baselines: dict[str, torch.Tensor] = {}
    baseline_progress: list[dict[str, Any]] = []
    reconstruction_rows: list[dict[str, Any]] = []
    for block_id in test_ids:
        token_ids = torch.tensor(
            [source_config["blocks"][block_id]["token_ids"]],
            dtype=torch.long,
            device="cuda",
        )
        baseline, gpu_suffix_sums, runtime = _checkpointed_baseline(
            path=baseline_checkpoint_dir / f"{block_id}.pt",
            block_id=block_id,
            analysis_fingerprint=analysis_fingerprint,
            input_ids=token_ids,
            compute=lambda ids=token_ids: _baseline_sequence(model, ids),
        )
        baselines[block_id] = baseline
        baseline_progress.append({"block_id": block_id, **runtime})
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                observed = gpu_suffix_sums[query]
                for epsilon in (PRIMARY_EPSILON, CONTROL_EPSILON):
                    call_id = (
                        f"test_intervention_{block_id}_layer{layer}_q{query}_"
                        f"eps{epsilon:g}"
                    )
                    source_payload = _checkpoint(
                        source_checkpoints / "interventions" / f"{call_id}.pt"
                    )
                    if source_payload.get("call_id") != call_id:
                        raise RuntimeError(f"source intervention call mismatch: {call_id}")
                    if source_payload.get("protocol_fingerprint") != source_fingerprint:
                        raise RuntimeError(f"source intervention fingerprint mismatch: {call_id}")
                    metrics = _prediction_metrics(
                        observed, source_payload["baseline"]
                    )
                    reconstruction_rows.append(
                        {
                            "block_id": block_id,
                            "layer": layer,
                            "query_position": query,
                            "epsilon": epsilon,
                            **metrics,
                        }
                    )
        _atomic_json(output_dir / "baseline_progress.json", baseline_progress)

    baseline_gate = {
        "passed": bool(
            min(row["cosine"] for row in reconstruction_rows)
            >= BASELINE_MIN_COSINE
            and max(row["relative_l2_error"] for row in reconstruction_rows)
            <= BASELINE_MAX_RELATIVE_L2
        ),
        "comparisons": len(reconstruction_rows),
        "min_cosine": min(row["cosine"] for row in reconstruction_rows),
        "max_relative_l2_error": max(
            row["relative_l2_error"] for row in reconstruction_rows
        ),
        "max_abs_error": max(row["max_abs_error"] for row in reconstruction_rows),
        "thresholds": {
            "min_cosine": BASELINE_MIN_COSINE,
            "max_relative_l2_error": BASELINE_MAX_RELATIVE_L2,
        },
    }
    if not baseline_gate["passed"]:
        raise RuntimeError(f"baseline reconstruction gate failed: {baseline_gate}")

    baseline_probabilities = {
        block_id: torch.softmax(
            (baseline.to("cuda") @ unembedding.T).to(
                PROBABILITY_ACCUMULATION_DTYPE
            ),
            dim=1,
        )
        for block_id, baseline in baselines.items()
    }
    overlap_rows = [
        {
            "block_id": block_id,
            "hidden_max_abs": float(
                (
                    baselines[block_id][QUERY_POSITIONS[0] :][
                        QUERY_POSITIONS[1] - QUERY_POSITIONS[0] :
                    ]
                    - baselines[block_id][QUERY_POSITIONS[1] :]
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
            "For identical absolute target positions, the q47 baseline slice "
            "must exactly equal q31 offsets 16 through 32."
        ),
        "blocks": overlap_rows,
    }
    if not position_overlap_gate["passed"]:
        raise RuntimeError("q31/q47 absolute-position baseline alignment failed")
    component_payloads = {
        block_id: _checkpoint(source_checkpoints / "components" / f"{block_id}.pt")
        for block_id in test_ids
    }
    canonical_unweighted: dict[tuple[str, int, int, int, str, int], float] = {}
    with (position_artifact_dir / "position_metrics.csv").open(
        newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            if row["view"] != "tied_unembedding":
                continue
            key = (
                row["block_id"],
                int(row["layer"]),
                int(row["query_position"]),
                int(row["head"]),
                row["component_kind"],
                int(row["target_position"]),
            )
            if key in canonical_unweighted:
                raise RuntimeError(f"duplicate canonical position metric: {key}")
            canonical_unweighted[key] = float(row["top_20_energy_fraction"])
    expected_unweighted = (
        8
        * len(SOURCE_LAYERS)
        * N_COMPONENTS_PER_SITE
        * sum(MAX_SEQ_LEN - query for query in QUERY_POSITIONS)
    )
    if len(canonical_unweighted) != expected_unweighted:
        raise RuntimeError(
            f"canonical tied metric count changed: {len(canonical_unweighted)}"
        )
    position_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    derivative_sum_rows: list[dict[str, Any]] = []
    unweighted_alignment_differences: list[float] = []
    assignment_position_values: dict[
        tuple[str, str, int, int, int, str], list[float]
    ] = {}
    completed_sites = 0
    for block_id in test_ids:
        component_payload = component_payloads[block_id]
        if component_payload.get("call_id") != f"natural_components_{block_id}":
            raise RuntimeError(f"component call mismatch for {block_id}")
        if component_payload.get("protocol_fingerprint") != source_fingerprint:
            raise RuntimeError(f"component fingerprint mismatch for {block_id}")
        components = component_payload["components"]
        input_token_ids = source_config["blocks"][block_id]["token_ids"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records = components[layer][query]
                if len(records) != N_COMPONENTS_PER_SITE:
                    raise RuntimeError("component count changed")
                expected_record_order = [
                    (head, kind)
                    for head in range(12)
                    for kind in (
                        "whole_head",
                        "max_attention_edge",
                        "max_edge_norm_edge",
                    )
                ]
                observed_record_order = [
                    (int(record["head"]), str(record["component_kind"]))
                    for record in records
                ]
                if observed_record_order != expected_record_order or any(
                    record["block_id"] != block_id
                    or int(record["layer"]) != layer
                    or int(record["query_position"]) != query
                    for record in records
                ):
                    raise RuntimeError(
                        f"component metadata/order changed for {block_id}/{layer}/{query}"
                    )
                derivatives: dict[float, torch.Tensor] = {}
                for epsilon in (PRIMARY_EPSILON, CONTROL_EPSILON):
                    source_call_id = (
                        f"test_intervention_{block_id}_layer{layer}_q{query}_"
                        f"eps{epsilon:g}"
                    )
                    call_id = f"position_resolved_{source_call_id}"
                    payload = _checkpoint(
                        derivative_checkpoints / f"{call_id}.pt"
                    )
                    if payload.get("call_id") != call_id:
                        raise RuntimeError(f"derivative call mismatch: {call_id}")
                    if payload.get("analysis_fingerprint") != position_fingerprint:
                        raise RuntimeError(f"derivative analysis mismatch: {call_id}")
                    if payload.get("source_protocol_fingerprint") != source_fingerprint:
                        raise RuntimeError(f"derivative source mismatch: {call_id}")
                    if payload.get("component_indices") != list(
                        range(N_COMPONENTS_PER_SITE)
                    ):
                        raise RuntimeError(f"derivative component order changed: {call_id}")
                    derivative = payload["central_sequence"]
                    expected_shape = (
                        N_COMPONENTS_PER_SITE,
                        MAX_SEQ_LEN - query,
                        D_MODEL,
                    )
                    if (
                        derivative.shape != expected_shape
                        or derivative.dtype != torch.float32
                        or not bool(torch.isfinite(derivative).all())
                    ):
                        raise RuntimeError(f"invalid derivative at {call_id}")
                    source_payload = _checkpoint(
                        source_checkpoints
                        / "interventions"
                        / f"{source_call_id}.pt"
                    )
                    if source_payload.get("call_id") != source_call_id:
                        raise RuntimeError(
                            f"source intervention call mismatch: {source_call_id}"
                        )
                    if source_payload.get("protocol_fingerprint") != source_fingerprint:
                        raise RuntimeError(
                            f"source intervention fingerprint mismatch: {source_call_id}"
                        )
                    expected_sum = (
                        source_payload["plus"] - source_payload["minus"]
                    ) / (2.0 * epsilon)
                    observed_sum = derivative.sum(dim=1)
                    for component_index, (observed, expected) in enumerate(
                        zip(observed_sum, expected_sum, strict=True)
                    ):
                        derivative_sum_rows.append(
                            {
                                "block_id": block_id,
                                "layer": layer,
                                "query_position": query,
                                "epsilon": epsilon,
                                "component_index": component_index,
                                **_prediction_metrics(observed, expected),
                            }
                        )
                    derivatives[epsilon] = derivative.to("cuda")

                primary_scores = torch.matmul(
                    derivatives[PRIMARY_EPSILON], unembedding.T
                )
                control_scores = torch.matmul(
                    derivatives[CONTROL_EPSILON], unembedding.T
                )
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
                    next_token_values,
                    device="cuda",
                    dtype=torch.long,
                )

                matched_metrics, primary_state, matched_identities = _probability_metrics(
                    primary_scores,
                    matched_probabilities,
                    next_token_ids=next_tokens,
                    retain_state=True,
                )
                control_state, control_identities = _stability_state(
                    control_scores,
                    matched_probabilities,
                )
                if primary_state is None:
                    raise RuntimeError("epsilon state was not retained")
                stability = _epsilon_stability(
                    primary_state, control_state, matched_probabilities
                )
                mismatched_metrics, mismatched_identities = _mismatch_metrics(
                    primary_scores,
                    mismatched_probabilities,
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
                        assignment_metrics[probability_block] = _alignment_endpoint(
                            primary_scores,
                            baseline_probabilities[probability_block][query:],
                        )
                identity_rows.extend(
                    {
                        "block_id": block_id,
                        "layer": layer,
                        "query_position": query,
                        "context": context,
                        **identities,
                    }
                    for context, identities in (
                        ("matched_primary", matched_identities),
                        ("matched_control", control_identities),
                        ("cyclic_mismatched_primary", mismatched_identities),
                    )
                )

                for component_index, record in enumerate(records):
                    metadata = {
                        key: value for key, value in record.items() if key != "tensor"
                    }
                    for offset in range(suffix_len):
                        next_token_id = (
                            next_token_values[offset]
                            if next_token_values[offset] >= 0
                            else None
                        )
                        row: dict[str, Any] = {
                            **metadata,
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
                            if name.startswith("observed_next_token"):
                                continue
                            row[f"mismatched_{name}"] = float(
                                tensor[component_index, offset]
                            )
                        row["matched_predicted_kl_at_epsilon_0_05"] = (
                            0.5
                            * PRIMARY_EPSILON**2
                            * row["matched_fisher_energy"]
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
                        canonical_key = (
                            block_id,
                            layer,
                            query,
                            int(record["head"]),
                            str(record["component_kind"]),
                            query + offset,
                        )
                        canonical_value = canonical_unweighted.pop(
                            canonical_key, None
                        )
                        if canonical_value is None:
                            raise RuntimeError(
                                f"missing canonical unweighted metric: {canonical_key}"
                            )
                        unweighted_alignment_differences.append(
                            abs(
                                row[
                                    "matched_raw_centered_logit_top_20_energy_fraction"
                                ]
                                - canonical_value
                            )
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
                        stability_rows.append(
                            {
                                **metadata,
                                "target_position": query + offset,
                                "target_offset": offset,
                                "offset_bin": _offset_bin(offset),
                                **{
                                    key: (
                                        bool(value[component_index, offset])
                                        if key == "stability_eligible"
                                        else float(value[component_index, offset])
                                    )
                                    for key, value in stability.items()
                                },
                            }
                        )
                completed_sites += 1
                _atomic_json(
                    output_dir / "analysis_progress.json",
                    {
                        "completed_sites": completed_sites,
                        "position_rows": len(position_rows),
                        "stability_rows": len(stability_rows),
                        "last_site": {
                            "block_id": block_id,
                            "layer": layer,
                            "query_position": query,
                        },
                    },
                )
                del (
                    primary_scores,
                    control_scores,
                    primary_state,
                    control_state,
                    matched_metrics,
                    mismatched_metrics,
                    assignment_metrics,
                    derivatives,
                )

    expected_rows = (
        8
        * len(SOURCE_LAYERS)
        * N_COMPONENTS_PER_SITE
        * sum(MAX_SEQ_LEN - query for query in QUERY_POSITIONS)
    )
    if len(position_rows) != expected_rows or len(stability_rows) != expected_rows:
        raise RuntimeError(
            f"row count changed: {len(position_rows)}, {len(stability_rows)} != {expected_rows}"
        )
    observed_target_rows = sum(
        row["observed_next_token_id"] is not None for row in position_rows
    )
    if observed_target_rows != 41_472:
        raise RuntimeError(
            f"observed-next-token row count changed: {observed_target_rows}"
        )
    if canonical_unweighted:
        raise RuntimeError(
            f"unconsumed canonical tied metrics: {len(canonical_unweighted)}"
        )
    if len(unweighted_alignment_differences) != expected_rows:
        raise RuntimeError("unweighted alignment comparison count changed")
    unweighted_alignment_gate = {
        "passed": max(unweighted_alignment_differences)
        <= UNWEIGHTED_ALIGNMENT_MAX_ABSOLUTE_DIFFERENCE,
        "comparisons": len(unweighted_alignment_differences),
        "max_absolute_top20_energy_fraction_difference": max(
            unweighted_alignment_differences
        ),
        "threshold": UNWEIGHTED_ALIGNMENT_MAX_ABSOLUTE_DIFFERENCE,
        "reference": (
            "Canonical v2 tied-unembedding position_metrics.csv at epsilon 0.05"
        ),
    }
    derivative_groups: dict[tuple[str, int, int, float], list[dict[str, Any]]] = {}
    for row in derivative_sum_rows:
        derivative_groups.setdefault(
            (
                str(row["block_id"]),
                int(row["layer"]),
                int(row["query_position"]),
                float(row["epsilon"]),
            ),
            [],
        ).append(row)
    if len(derivative_groups) != 8 * len(SOURCE_LAYERS) * len(QUERY_POSITIONS) * 2:
        raise RuntimeError("derivative-sum group count changed")
    if any(len(rows) != N_COMPONENTS_PER_SITE for rows in derivative_groups.values()):
        raise RuntimeError("derivative-sum component count changed")
    derivative_group_summaries = [
        {
            "block_id": key[0],
            "layer": key[1],
            "query_position": key[2],
            "epsilon": key[3],
            "components": len(rows),
            "median_cosine": statistics.median(
                float(row["cosine"]) for row in rows
            ),
            "median_relative_l2_error": statistics.median(
                float(row["relative_l2_error"]) for row in rows
            ),
            "max_relative_l2_error": max(
                float(row["relative_l2_error"]) for row in rows
            ),
        }
        for key, rows in derivative_groups.items()
    ]
    derivative_sum_gate = {
        "passed": bool(
            min(row["median_cosine"] for row in derivative_group_summaries)
            >= DERIVATIVE_SUM_MIN_BLOCK_MEDIAN_COSINE
            and max(
                row["median_relative_l2_error"]
                for row in derivative_group_summaries
            )
            <= DERIVATIVE_SUM_MAX_BLOCK_MEDIAN_RELATIVE_L2
        ),
        "comparisons": len(derivative_sum_rows),
        "groups": len(derivative_group_summaries),
        "minimum_group_median_cosine": min(
            row["median_cosine"] for row in derivative_group_summaries
        ),
        "maximum_group_median_relative_l2_error": max(
            row["median_relative_l2_error"]
            for row in derivative_group_summaries
        ),
        "maximum_case_relative_l2_error": max(
            row["max_relative_l2_error"] for row in derivative_group_summaries
        ),
        "thresholds": {
            "minimum_group_median_cosine": DERIVATIVE_SUM_MIN_BLOCK_MEDIAN_COSINE,
            "maximum_group_median_relative_l2_error": DERIVATIVE_SUM_MAX_BLOCK_MEDIAN_RELATIVE_L2,
        },
        "group_summaries": derivative_group_summaries,
        "note": (
            "The canonical source gate used a separate GPU sum and is exact; "
            "this independent sum of retained float32 position tensors is gated "
            "on group medians because relative error is unstable for weak cases."
        ),
    }
    if len(identity_rows) != 8 * len(SOURCE_LAYERS) * len(QUERY_POSITIONS) * 3:
        raise RuntimeError("identity audit row count changed")

    position_path = output_dir / "position_metrics.csv"
    stability_path = output_dir / "epsilon_stability.csv"
    case_path = output_dir / "case_metrics.csv"
    identity_path = output_dir / "probability_identity_audit.csv"
    _atomic_csv(position_path, position_rows)
    _atomic_csv(stability_path, stability_rows)
    _atomic_csv(identity_path, identity_rows)

    case_rows: list[dict[str, Any]] = []
    case_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in position_rows:
        key = (
            row["block_id"],
            int(row["layer"]),
            int(row["query_position"]),
            int(row["head"]),
            row["component_kind"],
        )
        case_groups.setdefault(key, []).append(row)
    for rows in case_groups.values():
        rows.sort(key=lambda row: int(row["target_offset"]))
        first = rows[0]
        fisher = [float(row["matched_fisher_energy"]) for row in rows]
        total_fisher = sum(fisher)
        direct_fisher = fisher[0]
        observed_scores = [
            float(row["matched_observed_next_token_log_probability_derivative"])
            for row in rows
            if row["matched_observed_next_token_log_probability_derivative"] is not None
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
        case_rows.append(
            {
                "block_id": first["block_id"],
                "layer": first["layer"],
                "query_position": first["query_position"],
                "head": first["head"],
                "component_kind": first["component_kind"],
                "source_position": first["source_position"],
                "source_token_id": first["source_token_id"],
                "mismatched_baseline_block": first["mismatched_baseline_block"],
                "suffix_positions": len(rows),
                "total_suffix_fisher_energy": total_fisher,
                "direct_fisher_energy_fraction": direct_fisher
                / max(total_fisher, 1e-30),
                "near_1_4_fisher_energy_fraction": bin_fisher["near_1_4"]
                / max(total_fisher, 1e-30),
                "middle_5_15_fisher_energy_fraction": bin_fisher["middle_5_15"]
                / max(total_fisher, 1e-30),
                "far_16_plus_fisher_energy_fraction": bin_fisher["far_16_plus"]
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
    if len(case_rows) != 8 * len(SOURCE_LAYERS) * len(QUERY_POSITIONS) * N_COMPONENTS_PER_SITE:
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
    assignment_path = output_dir / "assignment_control.csv"
    _atomic_csv(assignment_path, assignment_rows)

    identity_gate = {
        "passed": bool(
            max(row["max_absolute_probability_sum_error"] for row in identity_rows)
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
            row["max_relative_probability_flow_sum_error"] for row in identity_rows
        ),
        "thresholds": {
            "max_absolute_probability_sum_error": SOFTMAX_MAX_ABSOLUTE_SUM_ERROR,
            "max_relative_probability_flow_sum_error": FLOW_MAX_RELATIVE_SUM_ERROR,
        },
    }
    epsilon_predicates = {
        "overall": lambda row: True,
        **{
            f"layer_{layer}": lambda row, value=layer: int(row["layer"]) == value
            for layer in SOURCE_LAYERS
        },
        **{
            f"query_{query}": lambda row, value=query: int(row["query_position"])
            == value
            for query in QUERY_POSITIONS
        },
        **{
            f"layer_{layer}_query_{query}": lambda row, l=layer, q=query: int(
                row["layer"]
            )
            == l
            and int(row["query_position"]) == q
            for layer in SOURCE_LAYERS
            for query in QUERY_POSITIONS
        },
        **{
            f"layer_{layer}_query_{query}_head_{head}": (
                lambda row, l=layer, q=query, h=head: int(row["layer"]) == l
                and int(row["query_position"]) == q
                and int(row["head"]) == h
            )
            for layer in SOURCE_LAYERS
            for query in QUERY_POSITIONS
            for head in range(12)
        },
    }
    epsilon_strata = {
        name: _epsilon_stratum_summary(
            [row for row in stability_rows if predicate(row)]
        )
        for name, predicate in epsilon_predicates.items()
    }
    epsilon_gate = {
        "passed": all(value["passed"] for value in epsilon_strata.values()),
        "all_heads": True,
        "independent_unit": (
            "Eight held-out prompt blocks; every block median must pass in "
            "overall, layer, query, layer-by-query, and layer-by-query-by-head strata."
        ),
        "strata": epsilon_strata,
        "thresholds": protocol["validity_thresholds"],
    }
    position_strata = _summary_strata(position_rows)
    case_strata = _case_summary_strata(case_rows)
    outcomes = {
        name: _support_outcome(case_strata[name])
        for name in ("overall", "layer_2", "layer_6", "layer_10", "query_31", "query_47")
    }
    validity_passed = all(
        (
            baseline_gate["passed"],
            position_overlap_gate["passed"],
            derivative_sum_gate["passed"],
            unweighted_alignment_gate["passed"],
            identity_gate["passed"],
            epsilon_gate["passed"],
        )
    )

    torch.cuda.synchronize()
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
        },
        "target_definition": (
            "For each empirical position-resolved central logit derivative g and "
            "unperturbed next-token distribution p, use s=g-E_p[g], probability "
            "flow p*s, and categorical-Fisher energy sum_v p_v*s_v^2."
        ),
        "probability_accumulation_dtype": "float64",
        "scope_note": (
            "These are teacher-forced local finite-difference sensitivities and "
            "quadratic KL predictions, not measured finite-epsilon KL or generation effects."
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
                "This is a preregistered follow-up on the fixed eight-block corpus, "
                "not a fresh held-out replication."
            ),
        },
        "counts": {
            "test_blocks": len(test_ids),
            "baseline_forwards": len(baseline_progress),
            "baseline_reconstruction_comparisons": len(reconstruction_rows),
            "position_metric_rows": len(position_rows),
            "position_rows_with_observed_next_token": observed_target_rows,
            "case_metric_rows": len(case_rows),
            "all_head_epsilon_stability_rows": len(stability_rows),
            "identity_audits": len(identity_rows),
            "position_derivative_sum_comparisons": len(derivative_sum_rows),
            "assignment_block_pairs": len(assignment_rows),
        },
        "baseline_reconstruction_gate": baseline_gate,
        "absolute_position_overlap_gate": position_overlap_gate,
        "position_derivative_sum_gate": derivative_sum_gate,
        "unweighted_metric_alignment_gate": unweighted_alignment_gate,
        "probability_identity_gate": identity_gate,
        "all_head_epsilon_stability_gate": epsilon_gate,
        "validity_passed": validity_passed,
        "interpretation_status": (
            "INTERPRETABLE" if validity_passed else "INVALID_OR_INCONCLUSIVE"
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
            metric: _descriptive_block_metric(case_rows, metric)
            for metric in (
                "median_matched_minus_mismatched_baseline_top_100_fisher_fraction",
            )
        },
        "mismatch_control": {
            "mapping": mismatch_map,
            "description": (
                "Each derivative is reweighted by the next held-out prompt block's "
                "baseline distribution at the same absolute target position."
            ),
        },
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "probability_accumulation_dtype": "float64",
        },
        "runtime_seconds": time.monotonic() - started,
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "artifacts": {
            "config": str(config_path),
            "baseline_progress": str(output_dir / "baseline_progress.json"),
            "analysis_progress": str(output_dir / "analysis_progress.json"),
            "position_metrics": str(position_path),
            "case_metrics": str(case_path),
            "epsilon_stability": str(stability_path),
            "probability_identity_audit": str(identity_path),
            "assignment_control": str(assignment_path),
            "summary": str(summary_path),
            "manifest": str(manifest_path),
            "baseline_checkpoints": str(baseline_checkpoint_dir),
        },
    }
    _atomic_json(summary_path, summary)
    outputs = {
        "config.json": config_path,
        "baseline_progress.json": output_dir / "baseline_progress.json",
        "analysis_progress.json": output_dir / "analysis_progress.json",
        "position_metrics.csv": position_path,
        "case_metrics.csv": case_path,
        "epsilon_stability.csv": stability_path,
        "probability_identity_audit.csv": identity_path,
        "assignment_control.csv": assignment_path,
        "summary.json": summary_path,
    }
    manifest = {
        "schema_version": 1,
        "analysis_fingerprint": analysis_fingerprint,
        "source_protocol_fingerprint": source_fingerprint,
        "position_analysis_fingerprint": position_fingerprint,
        "input_checkpoint_sha256": input_checkpoint_sha256,
        "outputs_sha256": {name: _sha256(path) for name, path in outputs.items()},
        "baseline_checkpoint_sha256": {
            path.name: _sha256(path)
            for path in sorted(baseline_checkpoint_dir.glob("*.pt"))
        },
    }
    _atomic_json(manifest_path, manifest)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-artifact-dir", type=Path, required=True)
    parser.add_argument("--position-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "HF_HUB_CACHE",
                os.environ.get("HF_HOME", ".cache/huggingface"),
            )
        ),
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    parser.add_argument("--source-experiment-commit", required=True)
    parser.add_argument("--position-analysis-commit", required=True)
    args = parser.parse_args()
    summary = run_experiment(
        source_artifact_dir=args.source_artifact_dir,
        position_artifact_dir=args.position_artifact_dir,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
        source_experiment_commit=args.source_experiment_commit,
        position_analysis_commit=args.position_analysis_commit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
