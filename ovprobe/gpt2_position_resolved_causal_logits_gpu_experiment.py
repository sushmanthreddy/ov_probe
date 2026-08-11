"""Resolve held-out causal vocabulary sensitivities by downstream position.

The trained local-J experiment measured the sum of final-LayerNorm outputs at
positions ``t >= q``.  A dense vocabulary projection of that sum can arise
either because every position is diffuse or because compact positionwise
effects cancel or change support.  This bounded follow-up reuses the frozen
test split and natural attention-write components, reruns only the causal
interventions, and retains the final-LayerNorm derivative separately at every
suffix position.

The primary epsilon is 0.05 for all 1,728 components.  Epsilon 0.02 is repeated
for heads 0, 6, and 11 as a local-linearity control.  Vocabulary structure is
measured with both the tied unembedding and a row-normalized-unembedding
diagnostic.  No Jacobian or router is fitted in this experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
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
from ovprobe.gpt2_trained_local_j_mixture_gpu_experiment import (
    QUERY_POSITIONS,
    SOURCE_LAYERS,
)


ANALYSIS_NAME = "gpt2-position-resolved-causal-logits-v2"
PRIMARY_EPSILON = 0.05
CONTROL_EPSILON = 0.02
CONTROL_HEADS = (0, 6, 11)
TOP_K = 10
N_COMPONENTS_PER_SITE = 36
N_HEADS = 12
D_MODEL = 768
MAX_SEQ_LEN = 64
BOOTSTRAP_DRAWS = 2_000
BOOTSTRAP_SEED = 20_260_810
RECONSTRUCTION_MIN_COSINE = 0.999999
RECONSTRUCTION_MAX_RELATIVE_L2 = 1e-5
EPSILON_MIN_MEDIAN_COSINE = 0.99
EPSILON_MAX_MEDIAN_TOP20_ABS_DIFFERENCE = 0.002

DIFFUSE_MAX_UPPER = 0.02
COMPACT_MIN_LOWER = 0.05
CANCELLATION_MIN_RATIO = 4.0
CANCELLATION_MIN_L1 = 0.50
DISPERSION_MAX_ENVELOPE = 0.02
DISPERSION_MAX_L1 = 0.20


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _offset_bin(offset: int) -> str:
    if offset == 0:
        return "direct_0"
    if offset <= 4:
        return "near_1_4"
    if offset <= 15:
        return "middle_5_15"
    return "far_16_plus"


def _suffix_sequence(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    query: int,
    source_module: nn.Module,
    directions: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(directions) != len(scales):
        raise ValueError("direction/scale batch mismatch")
    captured: dict[str, torch.Tensor] = {}

    def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        del module, inputs
        changed = output.clone()
        changed[:, query, :] += scales.to(output)[:, None] * directions.to(output)
        return changed

    def capture(module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        tensor = output if torch.is_tensor(output) else output[0]
        suffix = tensor[:, query:, :]
        captured["sequence"] = suffix.detach().float().cpu()
        # Match the source experiment's GPU reduction before the CPU transfer.
        captured["summed"] = suffix.sum(dim=1).detach().float().cpu()

    handles = [
        source_module.register_forward_hook(perturb),
        model.transformer.ln_f.register_forward_hook(capture),
    ]
    try:
        with torch.no_grad():
            model.transformer(
                input_ids=input_ids.expand(len(directions), -1),
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != {"sequence", "summed"}:
        raise RuntimeError("position-resolved target hook did not fire exactly")
    return captured["sequence"], captured["summed"]


def _run_interventions(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vectors: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    directions = torch.cat((vectors, vectors), dim=0)
    scales = torch.cat(
        (
            torch.full((len(vectors),), epsilon),
            torch.full((len(vectors),), -epsilon),
        )
    )
    sequence, summed = _suffix_sequence(
        model,
        input_ids,
        query=query,
        source_module=model.transformer.h[layer].attn.c_proj,
        directions=directions,
        scales=scales,
    )
    count = len(vectors)
    central_sequence = (sequence[:count] - sequence[count:]) / (2.0 * epsilon)
    central_summed = (summed[:count] - summed[count:]) / (2.0 * epsilon)
    return central_sequence, central_summed


def _reconstruction_metrics(
    observed: torch.Tensor, expected: torch.Tensor
) -> dict[str, Any]:
    rows = [
        _prediction_metrics(left, right)
        for left, right in zip(observed, expected, strict=True)
    ]
    return {
        "cases": len(rows),
        "min_cosine": min(row["cosine"] for row in rows),
        "median_cosine": statistics.median(row["cosine"] for row in rows),
        "max_relative_l2_error": max(row["relative_l2_error"] for row in rows),
        "median_relative_l2_error": statistics.median(
            row["relative_l2_error"] for row in rows
        ),
        "max_abs_error": max(row["max_abs_error"] for row in rows),
    }


def _checkpointed_derivative(
    *,
    path: Path,
    call_id: str,
    analysis_fingerprint: str,
    source_protocol_fingerprint: str,
    component_indices: list[int],
    compute: Any,
    expected_summed: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if path.exists():
        payload = _checkpoint(path)
        if payload.get("call_id") != call_id:
            raise RuntimeError(f"derivative call mismatch at {path}")
        if payload.get("analysis_fingerprint") != analysis_fingerprint:
            raise RuntimeError(f"derivative analysis mismatch at {path}")
        if payload.get("source_protocol_fingerprint") != source_protocol_fingerprint:
            raise RuntimeError(f"derivative source mismatch at {path}")
        if payload.get("component_indices") != component_indices:
            raise RuntimeError(f"derivative component subset mismatch at {path}")
        return payload["central_sequence"], {**payload["runtime"], "reused": True}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    central_sequence, central_summed = compute()
    torch.cuda.synchronize()
    reconstruction = _reconstruction_metrics(central_summed, expected_summed)
    sequence_sum = central_sequence.sum(dim=1)
    sequence_sum_reconstruction = _reconstruction_metrics(
        sequence_sum, central_summed
    )
    runtime = {
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "source_sum_reconstruction": reconstruction,
        "sequence_sum_reconstruction": sequence_sum_reconstruction,
    }
    _atomic_torch_save(
        path,
        {
            "schema_version": 1,
            "call_id": call_id,
            "analysis_fingerprint": analysis_fingerprint,
            "source_protocol_fingerprint": source_protocol_fingerprint,
            "component_indices": component_indices,
            "central_sequence": central_sequence,
            "runtime": runtime,
        },
    )
    return central_sequence, {**runtime, "reused": False}


def _set_overlap(
    left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    return (left[..., :, None] == right[..., None, :]).any(dim=-1).sum(dim=-1)


def _analyze_view(
    *,
    view: str,
    primary: torch.Tensor,
    control: torch.Tensor,
    control_indices: list[int],
    unembedding: torch.Tensor,
    records: list[dict[str, Any]],
    block_id: str,
    layer: int,
    query: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    n_components, suffix_len, width = primary.shape
    if (n_components, width) != (N_COMPONENTS_PER_SITE, D_MODEL):
        raise RuntimeError("primary derivative shape changed")
    if control.shape != (len(control_indices), suffix_len, width):
        raise RuntimeError("control derivative shape changed")
    combined = torch.cat((primary, control), dim=0).to(unembedding)
    scores = (combined.reshape(-1, width) @ unembedding.T).reshape(
        len(combined), suffix_len, -1
    )
    primary_scores = scores[:n_components]
    control_scores = scores[n_components:]
    tiny = torch.finfo(primary_scores.dtype).tiny

    energy = primary_scores.square().sum(dim=2).clamp_min(tiny)
    fourth = primary_scores.square().square().sum(dim=2).clamp_min(tiny)
    top_abs = torch.topk(primary_scores.abs(), 2 * TOP_K, dim=2).values
    top = torch.topk(primary_scores, TOP_K, dim=2).indices
    bottom = torch.topk(-primary_scores, TOP_K, dim=2).indices
    position_pr = energy.square() / fourth
    position_top20 = top_abs.square().sum(dim=2) / energy
    position_signed20 = (
        primary_scores.gather(2, top).square().sum(dim=2)
        + primary_scores.gather(2, bottom).square().sum(dim=2)
    ) / energy
    position_norm = torch.sqrt(energy)

    summed = primary_scores.sum(dim=1)
    summed_energy = summed.square().sum(dim=1).clamp_min(tiny)
    summed_top_abs = torch.topk(summed.abs(), 2 * TOP_K, dim=1).values
    summed_top20 = summed_top_abs.square().sum(dim=1) / summed_energy
    summed_top = torch.topk(summed, TOP_K, dim=1).indices
    summed_bottom = torch.topk(-summed, TOP_K, dim=1).indices
    direct_overlap = (
        _set_overlap(top, summed_top[:, None, :])
        + _set_overlap(bottom, summed_bottom[:, None, :])
    ) / (2 * TOP_K)

    envelope = primary_scores.square().sum(dim=1)
    envelope_energy = envelope.sum(dim=1).clamp_min(tiny)
    envelope_top20 = torch.topk(envelope, 2 * TOP_K, dim=1).values.sum(dim=1)
    envelope_top20 = envelope_top20 / envelope_energy
    l1_cancellation = 1.0 - summed.abs().sum(dim=1) / (
        primary_scores.abs().sum(dim=(1, 2)).clamp_min(tiny)
    )
    l2_coherence = torch.sqrt(summed_energy) / position_norm.sum(dim=1).clamp_min(tiny)
    adjacent_top_intersection = _set_overlap(top[:, :-1], top[:, 1:])
    adjacent_bottom_intersection = _set_overlap(bottom[:, :-1], bottom[:, 1:])
    adjacent_jaccard = 0.5 * (
        adjacent_top_intersection / (2 * TOP_K - adjacent_top_intersection)
        + adjacent_bottom_intersection / (2 * TOP_K - adjacent_bottom_intersection)
    )

    position_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    for component_index, record in enumerate(records):
        metadata = {key: value for key, value in record.items() if key != "tensor"}
        for offset in range(suffix_len):
            position_rows.append(
                {
                    **metadata,
                    "view": view,
                    "target_position": query + offset,
                    "target_offset": offset,
                    "offset_bin": _offset_bin(offset),
                    "vocabulary_participation_ratio": float(
                        position_pr[component_index, offset]
                    ),
                    "top_20_energy_fraction": float(
                        position_top20[component_index, offset]
                    ),
                    "signed_20_energy_fraction": float(
                        position_signed20[component_index, offset]
                    ),
                    "centered_score_l2_norm": float(
                        position_norm[component_index, offset]
                    ),
                    "signed_top10_overlap_with_suffix_sum": float(
                        direct_overlap[component_index, offset]
                    ),
                }
            )
        union_size = int(
            torch.unique(
                torch.cat(
                    (
                        top[component_index].reshape(-1),
                        bottom[component_index].reshape(-1),
                    )
                )
            ).numel()
        )
        median_position_top20 = float(
            torch.median(position_top20[component_index])
        )
        aggregate_top20 = float(summed_top20[component_index])
        case_rows.append(
            {
                **metadata,
                "view": view,
                "suffix_positions": suffix_len,
                "median_position_vocabulary_participation_ratio": float(
                    torch.median(position_pr[component_index])
                ),
                "median_position_top_20_energy_fraction": median_position_top20,
                "median_position_signed_20_energy_fraction": float(
                    torch.median(position_signed20[component_index])
                ),
                "energy_envelope_top_20_fraction": float(
                    envelope_top20[component_index]
                ),
                "suffix_sum_top_20_energy_fraction": aggregate_top20,
                "position_to_suffix_concentration_ratio": (
                    median_position_top20 / max(aggregate_top20, tiny)
                ),
                "l1_cancellation": float(l1_cancellation[component_index]),
                "l2_coherence": float(l2_coherence[component_index]),
                "unique_signed_top10_union_size": union_size,
                "mean_adjacent_signed_top10_jaccard": float(
                    adjacent_jaccard[component_index].mean()
                ),
                "mean_position_signed_top10_overlap_with_suffix_sum": float(
                    direct_overlap[component_index].mean()
                ),
            }
        )

    selected_primary = primary_scores[control_indices]
    selected_energy = selected_primary.square().sum(dim=2).clamp_min(tiny)
    control_energy = control_scores.square().sum(dim=2).clamp_min(tiny)
    epsilon_cosine = (selected_primary * control_scores).sum(dim=2) / (
        torch.sqrt(selected_energy * control_energy).clamp_min(tiny)
    )
    selected_top_abs = torch.topk(selected_primary.abs(), 2 * TOP_K, dim=2).values
    control_top_abs = torch.topk(control_scores.abs(), 2 * TOP_K, dim=2).values
    selected_top20 = selected_top_abs.square().sum(dim=2) / selected_energy
    control_top20 = control_top_abs.square().sum(dim=2) / control_energy
    control_top = torch.topk(control_scores, TOP_K, dim=2).indices
    control_bottom = torch.topk(-control_scores, TOP_K, dim=2).indices
    selected_top = top[control_indices]
    selected_bottom = bottom[control_indices]
    epsilon_overlap = (
        _set_overlap(selected_top, control_top)
        + _set_overlap(selected_bottom, control_bottom)
    ) / (2 * TOP_K)
    stability_rows: list[dict[str, Any]] = []
    for control_slot, component_index in enumerate(control_indices):
        record = records[component_index]
        metadata = {key: value for key, value in record.items() if key != "tensor"}
        for offset in range(suffix_len):
            stability_rows.append(
                {
                    **metadata,
                    "view": view,
                    "target_position": query + offset,
                    "target_offset": offset,
                    "offset_bin": _offset_bin(offset),
                    "epsilon_0_02_vs_0_05_cosine": float(
                        epsilon_cosine[control_slot, offset]
                    ),
                    "absolute_top_20_energy_fraction_difference": float(
                        abs(
                            control_top20[control_slot, offset]
                            - selected_top20[control_slot, offset]
                        )
                    ),
                    "signed_top10_overlap": float(
                        epsilon_overlap[control_slot, offset]
                    ),
                }
            )
    del scores, primary_scores, control_scores
    return position_rows, case_rows, stability_rows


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


def _classification(
    rows: list[dict[str, Any]], *, seed: int
) -> dict[str, Any]:
    metrics = (
        "median_position_top_20_energy_fraction",
        "energy_envelope_top_20_fraction",
        "position_to_suffix_concentration_ratio",
        "l1_cancellation",
    )
    blocks = sorted({str(row["block_id"]) for row in rows})
    if len(blocks) != 8:
        raise RuntimeError("classification requires eight prompt blocks")
    result: dict[str, Any] = {}
    for metric_index, metric in enumerate(metrics):
        block_values = [
            statistics.median(
                float(row[metric]) for row in rows if row["block_id"] == block
            )
            for block in blocks
        ]
        result[metric] = {
            "equal_block_mean_of_block_medians": statistics.fmean(block_values),
            "block_medians": dict(zip(blocks, block_values, strict=True)),
            "paired_block_bootstrap_ci_95": _bootstrap_interval(
                block_values, seed=seed + metric_index
            ),
        }
    position_ci = result["median_position_top_20_energy_fraction"][
        "paired_block_bootstrap_ci_95"
    ]
    envelope_ci = result["energy_envelope_top_20_fraction"][
        "paired_block_bootstrap_ci_95"
    ]
    ratio_ci = result["position_to_suffix_concentration_ratio"][
        "paired_block_bootstrap_ci_95"
    ]
    cancellation_ci = result["l1_cancellation"]["paired_block_bootstrap_ci_95"]
    if position_ci[1] < DIFFUSE_MAX_UPPER and envelope_ci[1] < DIFFUSE_MAX_UPPER:
        label = "DIFFUSE_PER_POSITION"
    elif (
        position_ci[0] > COMPACT_MIN_LOWER
        and envelope_ci[0] > COMPACT_MIN_LOWER
        and ratio_ci[0] > CANCELLATION_MIN_RATIO
        and cancellation_ci[0] > CANCELLATION_MIN_L1
    ):
        label = "SIGN_CANCELLATION_DOMINANT"
    elif (
        position_ci[0] > COMPACT_MIN_LOWER
        and envelope_ci[1] < DISPERSION_MAX_ENVELOPE
        and cancellation_ci[1] < DISPERSION_MAX_L1
    ):
        label = "POSITION_SUPPORT_DISPERSION"
    else:
        label = "MIXED_OR_INCONCLUSIVE"
    result["classification"] = label
    return result


def _summary_strata(
    case_rows: list[dict[str, Any]], position_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    seed_offset = 0
    for view in ("tied_unembedding", "row_normalized_unembedding"):
        view_cases = [row for row in case_rows if row["view"] == view]
        view_positions = [row for row in position_rows if row["view"] == view]
        strata: dict[str, Any] = {}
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
        for name, predicate in predicates.items():
            selected_cases = [row for row in view_cases if predicate(row)]
            selected_positions = [row for row in view_positions if predicate(row)]
            classification = _classification(
                selected_cases, seed=BOOTSTRAP_SEED + seed_offset * 10
            )
            seed_offset += 1
            strata[name] = {
                **classification,
                "case_count": len(selected_cases),
                "position_count": len(selected_positions),
                "pooled_position_median_vocabulary_participation_ratio": statistics.median(
                    float(row["vocabulary_participation_ratio"])
                    for row in selected_positions
                ),
                "pooled_position_median_top_20_energy_fraction": statistics.median(
                    float(row["top_20_energy_fraction"])
                    for row in selected_positions
                ),
                "pooled_position_median_signed_20_energy_fraction": statistics.median(
                    float(row["signed_20_energy_fraction"])
                    for row in selected_positions
                ),
            }
        output[view] = strata
    return output


def _epsilon_stability_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = sorted({str(row["block_id"]) for row in rows})
    if len(blocks) != 8:
        raise RuntimeError("epsilon stability requires eight prompt blocks")
    block_cosines = {
        block: statistics.median(
            float(row["epsilon_0_02_vs_0_05_cosine"])
            for row in rows
            if row["block_id"] == block
        )
        for block in blocks
    }
    block_top20_differences = {
        block: statistics.median(
            float(row["absolute_top_20_energy_fraction_difference"])
            for row in rows
            if row["block_id"] == block
        )
        for block in blocks
    }
    block_overlaps = {
        block: statistics.median(
            float(row["signed_top10_overlap"])
            for row in rows
            if row["block_id"] == block
        )
        for block in blocks
    }
    return {
        "cases": len(rows),
        "passed": bool(
            min(block_cosines.values()) >= EPSILON_MIN_MEDIAN_COSINE
            and max(block_top20_differences.values())
            <= EPSILON_MAX_MEDIAN_TOP20_ABS_DIFFERENCE
        ),
        "equal_block_mean_of_block_median_cosine": statistics.fmean(
            block_cosines.values()
        ),
        "minimum_block_median_cosine": min(block_cosines.values()),
        "equal_block_mean_of_block_median_absolute_top20_difference": (
            statistics.fmean(block_top20_differences.values())
        ),
        "maximum_block_median_absolute_top20_difference": max(
            block_top20_differences.values()
        ),
        "equal_block_mean_of_block_median_signed_top10_overlap": statistics.fmean(
            block_overlaps.values()
        ),
        "block_median_cosine": block_cosines,
        "block_median_absolute_top20_difference": block_top20_differences,
        "block_median_signed_top10_overlap": block_overlaps,
    }


def run_experiment(
    *,
    source_artifact_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
    source_experiment_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    _validate_commit(analysis_source_commit)
    _validate_commit(source_experiment_commit)
    started = time.monotonic()
    source_config_path = source_artifact_dir / "config.json"
    source_summary_path = source_artifact_dir / "summary.json"
    source_config = json.loads(source_config_path.read_text())
    source_summary = json.loads(source_summary_path.read_text())
    source_fingerprint = str(source_config["protocol_fingerprint"])
    if source_summary.get("protocol_fingerprint") != source_fingerprint:
        raise RuntimeError("source summary fingerprint mismatch")
    if not source_summary["oracle_gate"]["passed"]:
        raise RuntimeError("source oracle gate failed")
    if source_config.get("model_id") != MODEL_ID or source_config.get(
        "model_revision"
    ) != MODEL_REVISION:
        raise RuntimeError("source model pin mismatch")
    if tuple(source_config.get("source_layers", ())) != SOURCE_LAYERS:
        raise RuntimeError("source layer set mismatch")
    if tuple(source_config.get("query_positions", ())) != QUERY_POSITIONS:
        raise RuntimeError("source query set mismatch")
    if tuple(source_config.get("intervention_epsilons", ())) != (
        PRIMARY_EPSILON,
        CONTROL_EPSILON,
    ):
        raise RuntimeError("source epsilon protocol mismatch")
    test_ids = [
        key
        for key, block in source_config["blocks"].items()
        if block["split"] == "test"
    ]
    if test_ids != [f"test_{index:02d}" for index in range(8)]:
        raise RuntimeError(f"test split order changed: {test_ids}")

    analysis_source_sha256 = _sha256(Path(__file__))
    protocol = {
        "analysis_name": ANALYSIS_NAME,
        "source_protocol_fingerprint": source_fingerprint,
        "source_config_sha256": _sha256(source_config_path),
        "source_summary_sha256": _sha256(source_summary_path),
        "analysis_source_sha256": analysis_source_sha256,
        "analysis_source_commit": analysis_source_commit,
        "source_experiment_commit": source_experiment_commit,
        "primary_epsilon": PRIMARY_EPSILON,
        "control_epsilon": CONTROL_EPSILON,
        "control_heads": list(CONTROL_HEADS),
        "layers": list(SOURCE_LAYERS),
        "queries": list(QUERY_POSITIONS),
        "top_k_per_sign": TOP_K,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "classification_thresholds": {
            "diffuse_max_upper": DIFFUSE_MAX_UPPER,
            "compact_min_lower": COMPACT_MIN_LOWER,
            "cancellation_min_ratio": CANCELLATION_MIN_RATIO,
            "cancellation_min_l1": CANCELLATION_MIN_L1,
            "dispersion_max_envelope": DISPERSION_MAX_ENVELOPE,
            "dispersion_max_l1": DISPERSION_MAX_L1,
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
        or model.config.n_head != N_HEADS
        or model.config.n_embd != D_MODEL
        or model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr()
    ):
        raise RuntimeError("experiment is fixed to tied-unembedding GPT-2-small")
    tied = model.lm_head.weight.detach()
    tied = tied - tied.mean(dim=0, keepdim=True)
    row_normalized = F.normalize(model.lm_head.weight.detach(), dim=1)
    row_normalized = row_normalized - row_normalized.mean(dim=0, keepdim=True)
    views = {
        "tied_unembedding": tied,
        "row_normalized_unembedding": row_normalized,
    }

    checkpoints = output_dir / "checkpoints" / "position_derivatives"
    source_checkpoints = source_artifact_dir / "checkpoints"
    progress: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    for block_id in test_ids:
        block = source_config["blocks"][block_id]
        input_ids = torch.tensor(
            [block["token_ids"]], dtype=torch.long, device="cuda"
        )
        component_payload = _checkpoint(
            source_checkpoints / "components" / f"{block_id}.pt"
        )
        if component_payload.get("call_id") != f"natural_components_{block_id}":
            raise RuntimeError(f"component call mismatch for {block_id}")
        if component_payload.get("protocol_fingerprint") != source_fingerprint:
            raise RuntimeError(f"component fingerprint mismatch for {block_id}")
        components = component_payload["components"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records = components[layer][query]
                if len(records) != N_COMPONENTS_PER_SITE:
                    raise RuntimeError("component count changed")
                vectors = torch.stack([record["tensor"] for record in records])
                if vectors.shape != (N_COMPONENTS_PER_SITE, D_MODEL):
                    raise RuntimeError("component tensor shape changed")
                control_indices = [
                    index
                    for index, record in enumerate(records)
                    if int(record["head"]) in CONTROL_HEADS
                ]
                if len(control_indices) != len(CONTROL_HEADS) * 3:
                    raise RuntimeError("epsilon-control component subset changed")

                derivatives: dict[float, torch.Tensor] = {}
                all_indices = list(range(N_COMPONENTS_PER_SITE))
                for epsilon, retained_indices in (
                    (PRIMARY_EPSILON, all_indices),
                    (CONTROL_EPSILON, control_indices),
                ):
                    source_call_id = (
                        f"test_intervention_{block_id}_layer{layer}_q{query}_"
                        f"eps{epsilon:g}"
                    )
                    source_intervention = _checkpoint(
                        source_checkpoints
                        / "interventions"
                        / f"{source_call_id}.pt"
                    )
                    if source_intervention.get("call_id") != source_call_id:
                        raise RuntimeError(f"source call mismatch for {source_call_id}")
                    if (
                        source_intervention.get("protocol_fingerprint")
                        != source_fingerprint
                    ):
                        raise RuntimeError(
                            f"source fingerprint mismatch for {source_call_id}"
                        )
                    expected = (
                        source_intervention["plus"]
                        - source_intervention["minus"]
                    ) / (2.0 * epsilon)
                    call_id = f"position_resolved_{source_call_id}"
                    derivative, runtime = _checkpointed_derivative(
                        path=checkpoints / f"{call_id}.pt",
                        call_id=call_id,
                        analysis_fingerprint=analysis_fingerprint,
                        source_protocol_fingerprint=source_fingerprint,
                        component_indices=all_indices,
                        compute=lambda selected=vectors, eps=epsilon: (
                            _run_interventions(
                                model,
                                input_ids,
                                layer=layer,
                                query=query,
                                vectors=selected,
                                epsilon=eps,
                            )
                        ),
                        expected_summed=expected,
                    )
                    derivatives[epsilon] = derivative[retained_indices]
                    progress.append(
                        {
                            **runtime,
                            "call_id": call_id,
                            "block_id": block_id,
                            "layer": layer,
                            "query_position": query,
                            "epsilon": epsilon,
                            "intervention_components": len(all_indices),
                            "retained_components": len(retained_indices),
                        }
                    )
                    _atomic_json(output_dir / "progress.json", progress)

                for view, unembedding in views.items():
                    site_position, site_case, site_stability = _analyze_view(
                        view=view,
                        primary=derivatives[PRIMARY_EPSILON],
                        control=derivatives[CONTROL_EPSILON],
                        control_indices=control_indices,
                        unembedding=unembedding,
                        records=records,
                        block_id=block_id,
                        layer=layer,
                        query=query,
                    )
                    position_rows.extend(site_position)
                    case_rows.extend(site_case)
                    stability_rows.extend(site_stability)

    expected_position_rows = 2 * 8 * len(SOURCE_LAYERS) * N_COMPONENTS_PER_SITE * sum(
        MAX_SEQ_LEN - query for query in QUERY_POSITIONS
    )
    expected_case_rows = 2 * 8 * len(SOURCE_LAYERS) * len(QUERY_POSITIONS) * N_COMPONENTS_PER_SITE
    expected_stability_rows = 2 * 8 * len(SOURCE_LAYERS) * len(CONTROL_HEADS) * 3 * sum(
        MAX_SEQ_LEN - query for query in QUERY_POSITIONS
    )
    if len(position_rows) != expected_position_rows:
        raise RuntimeError(
            f"position row count {len(position_rows)} != {expected_position_rows}"
        )
    if len(case_rows) != expected_case_rows:
        raise RuntimeError(f"case row count {len(case_rows)} != {expected_case_rows}")
    if len(stability_rows) != expected_stability_rows:
        raise RuntimeError(
            f"stability row count {len(stability_rows)} != {expected_stability_rows}"
        )

    position_path = output_dir / "position_metrics.csv"
    case_path = output_dir / "case_cancellation_metrics.csv"
    stability_path = output_dir / "epsilon_stability.csv"
    _atomic_csv(position_path, position_rows)
    _atomic_csv(case_path, case_rows)
    _atomic_csv(stability_path, stability_rows)

    reconstruction_rows = [
        row["source_sum_reconstruction"] for row in progress
    ]
    reconstruction_gate = {
        "passed": bool(
            min(row["min_cosine"] for row in reconstruction_rows)
            >= RECONSTRUCTION_MIN_COSINE
            and max(row["max_relative_l2_error"] for row in reconstruction_rows)
            <= RECONSTRUCTION_MAX_RELATIVE_L2
        ),
        "thresholds": {
            "min_case_cosine": RECONSTRUCTION_MIN_COSINE,
            "max_case_relative_l2_error": RECONSTRUCTION_MAX_RELATIVE_L2,
        },
        "min_case_cosine": min(row["min_cosine"] for row in reconstruction_rows),
        "max_case_relative_l2_error": max(
            row["max_relative_l2_error"] for row in reconstruction_rows
        ),
        "max_abs_error": max(row["max_abs_error"] for row in reconstruction_rows),
    }
    tied_stability = [
        row for row in stability_rows if row["view"] == "tied_unembedding"
    ]
    epsilon_strata = {
        "overall": _epsilon_stability_summary(tied_stability),
        **{
            f"layer_{layer}": _epsilon_stability_summary(
                [row for row in tied_stability if int(row["layer"]) == layer]
            )
            for layer in SOURCE_LAYERS
        },
        **{
            f"query_{query}": _epsilon_stability_summary(
                [
                    row
                    for row in tied_stability
                    if int(row["query_position"]) == query
                ]
            )
            for query in QUERY_POSITIONS
        },
    }
    epsilon_gate = {
        "passed": all(value["passed"] for value in epsilon_strata.values()),
        "thresholds": {
            "min_every_block_median_centered_logit_cosine": (
                EPSILON_MIN_MEDIAN_COSINE
            ),
            "max_every_block_median_absolute_top20_energy_difference": (
                EPSILON_MAX_MEDIAN_TOP20_ABS_DIFFERENCE
            ),
        },
        "cases": len(tied_stability),
        "independent_unit": (
            "Eight held-out prompt blocks; gates require every block median to pass "
            "within overall, layer, and query strata."
        ),
        "strata": epsilon_strata,
    }
    strata = _summary_strata(case_rows, position_rows)
    tied_layer_classes = [
        strata["tied_unembedding"][f"layer_{layer}"]["classification"]
        for layer in SOURCE_LAYERS
    ]
    tied_query_classes = [
        strata["tied_unembedding"][f"query_{query}"]["classification"]
        for query in QUERY_POSITIONS
    ]
    layer_majorities = [
        value
        for value in set(tied_layer_classes)
        if tied_layer_classes.count(value) >= 2
    ]
    majority = layer_majorities[0] if len(layer_majorities) == 1 else None
    global_classification = (
        majority
        if majority is not None
        and all(
            value in {majority, "MIXED_OR_INCONCLUSIVE"}
            for value in tied_query_classes
        )
        else "MIXED_OR_INCONCLUSIVE"
    )
    geometry_sensitive = any(
        strata["tied_unembedding"][f"layer_{layer}"]["classification"]
        != strata["row_normalized_unembedding"][f"layer_{layer}"]["classification"]
        for layer in SOURCE_LAYERS
    )
    torch.cuda.synchronize()
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "manifest.json"
    summary = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "source_protocol_fingerprint": source_fingerprint,
        "source_commits": {
            "analysis": analysis_source_commit,
            "source_experiment": source_experiment_commit,
        },
        "target_definition": (
            "center_over_vocabulary(d/d epsilon of each final-ln_f output at "
            "t>=q under a natural c_proj-output write intervention, projected "
            "through the tied unembedding)"
        ),
        "scope_note": (
            "Each row is a local finite-difference next-token-logit sensitivity at "
            "one downstream position, not probability mass or a generation effect."
        ),
        "counts": {
            "test_blocks": len(test_ids),
            "primary_components": 8 * 3 * 2 * 36,
            "epsilon_control_intervention_components": 8 * 3 * 2 * 36,
            "epsilon_control_retained_components": 8 * 3 * 2 * 9,
            "position_metric_rows": len(position_rows),
            "case_metric_rows": len(case_rows),
            "epsilon_stability_rows": len(stability_rows),
            "derivative_checkpoints": len(progress),
        },
        "reconstruction_gate": reconstruction_gate,
        "epsilon_stability_gate": epsilon_gate,
        "classification_protocol": {
            "independent_unit": "eight held-out prompt blocks",
            "bootstrap": (
                "2,000 percentile resamples of eight block medians, seed 20260810"
            ),
            "thresholds": protocol["classification_thresholds"],
            "global_rule": (
                "At least two of three layers agree and neither query stratum "
                "has a contradictory non-mixed classification."
            ),
        },
        "global_classification": global_classification,
        "unembedding_geometry_sensitive": geometry_sensitive,
        "strata": strata,
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
        "runtime_seconds": time.monotonic() - started,
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "artifacts": {
            "config": str(config_path),
            "progress": str(output_dir / "progress.json"),
            "position_metrics": str(position_path),
            "case_cancellation_metrics": str(case_path),
            "epsilon_stability": str(stability_path),
            "summary": str(summary_path),
            "manifest": str(manifest_path),
            "derivative_checkpoints": str(checkpoints),
        },
    }
    _atomic_json(summary_path, summary)
    manifest = {
        "schema_version": 1,
        "analysis_fingerprint": analysis_fingerprint,
        "source_protocol_fingerprint": source_fingerprint,
        "outputs_sha256": {
            path.name: _sha256(path)
            for path in (
                config_path,
                output_dir / "progress.json",
                position_path,
                case_path,
                stability_path,
                summary_path,
            )
        },
    }
    _atomic_json(manifest_path, manifest)
    if not reconstruction_gate["passed"]:
        raise RuntimeError("source suffix reconstruction gate failed")
    if not epsilon_gate["passed"]:
        raise RuntimeError("per-position epsilon stability gate failed")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    parser.add_argument("--source-experiment-commit", required=True)
    args = parser.parse_args()
    cache_value = os.environ.get("HF_HUB_CACHE")
    data_root = os.environ.get("OV_PROBE_DATA_ROOT")
    if not cache_value or not data_root:
        raise SystemExit("set HF_HUB_CACHE and OV_PROBE_DATA_ROOT")
    cache_dir = Path(cache_value).resolve()
    if not cache_dir.is_relative_to(Path(data_root).resolve()):
        raise SystemExit("HF_HUB_CACHE must be below OV_PROBE_DATA_ROOT")
    summary = run_experiment(
        source_artifact_dir=args.source_artifact_dir,
        output_dir=args.output_dir,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
        source_experiment_commit=args.source_experiment_commit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
