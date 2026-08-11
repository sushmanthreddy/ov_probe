"""Adjudicate layer-10 finite-difference instability with exact JVPs.

The probability-weighted causal-logit experiment found eight layer-10
head/query strata whose epsilon=.05 and epsilon=.02 derivatives did not meet
the predeclared cosine gate.  This experiment keeps the corpus, components,
readout, and thresholds fixed, then separates truncation error from numerical
cancellation by comparing:

* exact forward-mode JVPs in float32 and float64;
* canonical float32 central differences at epsilon=.05 and .02; and
* fresh float64 central differences at the same two epsilons.

Every exact JVP is independently checked against the existing reverse-mode
suffix-summed Jacobian.  This is a diagnostic follow-up on the same eight
blocks, not a fresh held-out replication.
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

from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    _atomic_csv,
    _atomic_json,
    _atomic_torch_save,
)
from ovprobe.gpt2_jacobian_gpu_experiment import MODEL_ID, MODEL_REVISION
from ovprobe.gpt2_position_resolved_causal_logits_gpu_experiment import (
    D_MODEL,
    MAX_SEQ_LEN,
    N_COMPONENTS_PER_SITE,
    QUERY_POSITIONS,
    SOURCE_LAYERS,
)
from ovprobe.gpt2_probability_weighted_causal_logits_gpu_experiment import (
    EPSILON_MAX_BLOCK_MEDIAN_FISHER_RATIO,
    EPSILON_MAX_BLOCK_MEDIAN_TOP20_DIFFERENCE,
    EPSILON_MIN_BLOCK_MEDIAN_COSINE,
    EPSILON_MIN_BLOCK_MEDIAN_FISHER_RATIO,
    MAX_LOW_ENERGY_STABILITY_FRACTION,
    MIN_STABILITY_FISHER_ENERGY,
    PROBABILITY_ACCUMULATION_DTYPE,
    _epsilon_stratum_summary,
    _stability_state,
)


ANALYSIS_NAME = "gpt2-layer10-jvp-precision-v1"
TARGET_LAYER = 10
FINITE_DIFFERENCE_EPSILONS = (0.05, 0.02)
PRECISIONS = ("float32", "float64")
COMPONENT_KINDS = (
    "whole_head",
    "max_attention_edge",
    "max_edge_norm_edge",
)
JVP_MIN_COSINE = 0.999999
JVP_MAX_RELATIVE_L2 = 1e-5
PREFIX_MAX_ENERGY_FRACTION = 1e-8
BOOTSTRAP_SEED = 20_260_812
PREVIOUSLY_FAILED_STRATA = (
    "query_31_head_0",
    "query_31_head_5",
    "query_31_head_8",
    "query_31_head_9",
    "query_31_head_11",
    "query_47_head_5",
    "query_47_head_9",
    "query_47_head_10",
)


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


def _tensor_metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    left = left.detach().to(dtype=torch.float64, device="cpu")
    right = right.detach().to(dtype=torch.float64, device="cpu")
    if left.shape != right.shape:
        raise RuntimeError(
            f"metric tensor shape mismatch: {tuple(left.shape)} vs {tuple(right.shape)}"
        )
    difference = left - right
    left_flat = left.reshape(-1)
    right_flat = right.reshape(-1)
    tiny = torch.finfo(torch.float64).tiny
    right_norm = torch.linalg.vector_norm(right_flat)
    left_norm = torch.linalg.vector_norm(left_flat)
    cosine = (left_flat @ right_flat) / (left_norm * right_norm).clamp_min(tiny)
    return {
        "max_abs_error": float(difference.abs().max()),
        "relative_l2_error": float(
            torch.linalg.vector_norm(difference.reshape(-1))
            / right_norm.clamp_min(tiny)
        ),
        "cosine": float(cosine),
        "left_l2_norm": float(left_norm),
        "right_l2_norm": float(right_norm),
    }


def _epsilon_stability_float64(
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
        "probability_centered_logit_cosine": ordinary_cosine.detach().cpu(),
        "fisher_weighted_cosine": fisher_cosine.detach().cpu(),
        "absolute_adaptive_top_20_fisher_fraction_difference": (
            primary["adaptive_top20"] - control["adaptive_top20"]
        ).abs().detach().cpu(),
        "control_to_primary_fisher_energy_ratio": (
            control["fisher_energy"]
            / primary["fisher_energy"].clamp_min(tiny)
        ).detach().cpu(),
        "primary_fisher_energy": primary["fisher_energy"].detach().cpu(),
        "control_fisher_energy": control["fisher_energy"].detach().cpu(),
        "stability_eligible": eligible.detach().cpu(),
    }


def _validate_model(model: nn.Module, dtype: torch.dtype) -> None:
    if (
        type(model).__name__ != "GPT2LMHeadModel"
        or model.config.n_layer != 12
        or model.config.n_head != 12
        or model.config.n_embd != D_MODEL
        or model.lm_head.bias is not None
        or model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr()
        or model.lm_head.weight.dtype != dtype
    ):
        raise RuntimeError("experiment requires tied-unembedding GPT-2-small")


def _component_records(
    payload: dict[str, Any],
    *,
    block_id: str,
    query: int,
    source_fingerprint: str,
    layer: int = TARGET_LAYER,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    if payload.get("call_id") != f"natural_components_{block_id}":
        raise RuntimeError(f"component call mismatch for {block_id}")
    if payload.get("protocol_fingerprint") != source_fingerprint:
        raise RuntimeError(f"component fingerprint mismatch for {block_id}")
    records = payload["components"][layer][query]
    expected = [
        (head, kind)
        for head in range(12)
        for kind in COMPONENT_KINDS
    ]
    observed = [
        (int(record["head"]), str(record["component_kind"]))
        for record in records
    ]
    if observed != expected or len(records) != N_COMPONENTS_PER_SITE:
        raise RuntimeError(
            f"component order changed for {block_id}/layer{layer}/q{query}"
        )
    vectors = torch.stack([record["tensor"] for record in records])
    if (
        vectors.shape != (N_COMPONENTS_PER_SITE, D_MODEL)
        or vectors.dtype != torch.float32
        or not bool(torch.isfinite(vectors).all())
    ):
        raise RuntimeError(
            f"invalid component vectors for {block_id}/layer{layer}/q{query}"
        )
    return records, vectors


def _model_baseline(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        output = model.transformer(
            input_ids=input_ids,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
        ).last_hidden_state
    sequence = output.squeeze(0).detach().cpu()
    if sequence.shape != (MAX_SEQ_LEN, D_MODEL):
        raise RuntimeError("baseline sequence shape changed")
    return sequence


def _checkpointed_baseline(
    *,
    path: Path,
    block_id: str,
    precision: str,
    analysis_fingerprint: str,
    input_ids: torch.Tensor,
    compute: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    input_hash = hashlib.sha256(input_ids.detach().cpu().numpy().tobytes()).hexdigest()
    call_id = f"jvp_baseline_{precision}_{block_id}"
    expected_dtype = getattr(torch, precision)
    if path.exists():
        payload = _checkpoint(path)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("input_ids_sha256") != input_hash
        ):
            raise RuntimeError(f"baseline checkpoint identity mismatch at {path}")
        sequence = payload["sequence"]
        if (
            sequence.shape != (MAX_SEQ_LEN, D_MODEL)
            or sequence.dtype != expected_dtype
            or not bool(torch.isfinite(sequence).all())
        ):
            raise RuntimeError(f"invalid baseline checkpoint at {path}")
        return sequence, {**payload["runtime"], "reused": True}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    sequence = compute()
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
            "input_ids_sha256": input_hash,
            "sequence": sequence,
            "runtime": runtime,
        },
    )
    return sequence, {**runtime, "reused": False}


def _run_jvp(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    query: int,
    vectors: torch.Tensor,
    layer: int = TARGET_LAYER,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    model_dtype = model.lm_head.weight.dtype
    signed_vectors = torch.cat((vectors, -vectors), dim=0).to(
        device="cuda", dtype=model_dtype
    )
    batch_ids = input_ids.expand(len(signed_vectors), -1)
    position_mask = torch.nn.functional.one_hot(
        torch.tensor(query, device="cuda"), num_classes=MAX_SEQ_LEN
    ).to(dtype=model_dtype)[None, :, None]
    source_module = model.transformer.h[layer].attn.c_proj

    def forward(alpha: torch.Tensor) -> torch.Tensor:
        def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
            del module, inputs
            return output + alpha * signed_vectors[:, None, :] * position_mask

        handle = source_module.register_forward_hook(perturb)
        try:
            return model.transformer(
                input_ids=batch_ids,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            ).last_hidden_state
        finally:
            handle.remove()

    alpha = torch.zeros((), device="cuda", dtype=model_dtype)
    tangent_alpha = torch.ones_like(alpha)
    with torch.no_grad():
        primal, tangent = torch.func.jvp(
            forward,
            (alpha,),
            (tangent_alpha,),
            strict=True,
        )
    count = len(vectors)
    positive = tangent[:count]
    corrected_negative = -tangent[count:]
    central = 0.5 * (positive + corrected_negative)
    central_summed = central[:, query:].sum(dim=1)
    return (
        primal.detach().cpu(),
        central.detach().cpu(),
        positive.detach().cpu(),
        corrected_negative.detach().cpu(),
        central_summed.detach().cpu(),
    )


def _checkpointed_jvp(
    *,
    path: Path,
    block_id: str,
    query: int,
    precision: str,
    analysis_fingerprint: str,
    source_fingerprint: str,
    input_ids: torch.Tensor,
    baseline: torch.Tensor,
    vectors: torch.Tensor,
    reverse_jacobian: torch.Tensor,
    compute: Any,
    layer: int = TARGET_LAYER,
) -> tuple[
    torch.Tensor,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    call_id = f"exact_jvp_{precision}_{block_id}_layer{layer}_q{query}"
    input_hash = hashlib.sha256(input_ids.detach().cpu().numpy().tobytes()).hexdigest()
    expected_dtype = getattr(torch, precision)
    if path.exists():
        payload = _checkpoint(path)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("source_protocol_fingerprint") != source_fingerprint
            or payload.get("input_ids_sha256") != input_hash
            or payload.get("component_indices") != list(range(N_COMPONENTS_PER_SITE))
        ):
            raise RuntimeError(f"JVP checkpoint identity mismatch at {path}")
        central = payload["central_sequence"]
        central_summed = payload["central_summed"]
        sign_rows = payload["sign_audit"]
        reverse_rows = payload["reverse_jacobian_audit"]
        sequence_sum_rows = payload["sequence_sum_audit"]
        runtime = {**payload["runtime"], "reused": True}
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        (
            primal,
            central_full,
            positive_full,
            negative_full,
            central_summed,
        ) = compute()
        torch.cuda.synchronize()
        runtime = {
            "seconds": time.monotonic() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        baseline_typed = baseline.to(primal.dtype)
        primal_rows = [
            _tensor_metrics(primal[index], baseline_typed)
            for index in range(len(primal))
        ]
        sign_rows = []
        reverse_rows = []
        sequence_sum_rows = []
        expected_summed = vectors.to(reverse_jacobian.dtype) @ reverse_jacobian.T
        for component_index in range(N_COMPONENTS_PER_SITE):
            sign_rows.append(
                {
                    "component_index": component_index,
                    **_tensor_metrics(
                        positive_full[component_index, query:],
                        negative_full[component_index, query:],
                    ),
                }
            )
            reverse_rows.append(
                {
                    "component_index": component_index,
                    **_tensor_metrics(
                        central_summed[component_index],
                        expected_summed[component_index],
                    ),
                }
            )
            sequence_sum_rows.append(
                {
                    "component_index": component_index,
                    **_tensor_metrics(
                        central_full[component_index, query:].sum(dim=0),
                        central_summed[component_index],
                    ),
                }
            )
        total_energy = central_full.square().sum(dim=(1, 2))
        prefix_energy = central_full[:, :query].square().sum(dim=(1, 2))
        prefix_fractions = prefix_energy / total_energy.clamp_min(
            torch.finfo(central_full.dtype).tiny
        )
        central = central_full[:, query:].contiguous()
        runtime.update(
            {
                "primal_min_cosine": min(row["cosine"] for row in primal_rows),
                "primal_max_relative_l2_error": max(
                    row["relative_l2_error"] for row in primal_rows
                ),
                "sign_min_cosine": min(row["cosine"] for row in sign_rows),
                "sign_max_relative_l2_error": max(
                    row["relative_l2_error"] for row in sign_rows
                ),
                "max_prefix_energy_fraction": float(prefix_fractions.max()),
            }
        )
        _atomic_torch_save(
            path,
            {
                "schema_version": 1,
                "call_id": call_id,
                "analysis_fingerprint": analysis_fingerprint,
                "source_protocol_fingerprint": source_fingerprint,
                "input_ids_sha256": input_hash,
                "component_indices": list(range(N_COMPONENTS_PER_SITE)),
                "precision": precision,
                "central_sequence": central,
                "central_summed": central_summed,
                "sign_audit": sign_rows,
                "reverse_jacobian_audit": reverse_rows,
                "sequence_sum_audit": sequence_sum_rows,
                "runtime": runtime,
            },
        )
        runtime = {**runtime, "reused": False}

    suffix_len = MAX_SEQ_LEN - query
    if (
        central.shape != (N_COMPONENTS_PER_SITE, suffix_len, D_MODEL)
        or central.dtype != expected_dtype
        or not bool(torch.isfinite(central).all())
        or central_summed.shape != (N_COMPONENTS_PER_SITE, D_MODEL)
        or central_summed.dtype != expected_dtype
        or not bool(torch.isfinite(central_summed).all())
        or len(sign_rows) != N_COMPONENTS_PER_SITE
        or len(reverse_rows) != N_COMPONENTS_PER_SITE
        or len(sequence_sum_rows) != N_COMPONENTS_PER_SITE
    ):
        raise RuntimeError(f"invalid JVP checkpoint at {path}")
    return central, sign_rows, reverse_rows, sequence_sum_rows, runtime


def _run_finite_difference(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    query: int,
    vectors: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    model_dtype = model.lm_head.weight.dtype
    directions = torch.cat((vectors, vectors), dim=0).to(
        device="cuda", dtype=model_dtype
    )
    scales = torch.cat(
        (
            torch.full(
                (len(vectors),), epsilon, device="cuda", dtype=model_dtype
            ),
            torch.full(
                (len(vectors),), -epsilon, device="cuda", dtype=model_dtype
            ),
        )
    )
    batch_ids = input_ids.expand(len(directions), -1)
    position_mask = torch.nn.functional.one_hot(
        torch.tensor(query, device="cuda"), num_classes=MAX_SEQ_LEN
    ).to(dtype=model_dtype)[None, :, None]
    source_module = model.transformer.h[TARGET_LAYER].attn.c_proj

    def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        del module, inputs
        return output + scales[:, None, None] * directions[:, None, :] * position_mask

    handle = source_module.register_forward_hook(perturb)
    try:
        with torch.no_grad():
            output = model.transformer(
                input_ids=batch_ids,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            ).last_hidden_state[:, query:, :]
    finally:
        handle.remove()
    count = len(vectors)
    return ((output[:count] - output[count:]) / (2.0 * epsilon)).detach().cpu()


def _checkpointed_finite_difference(
    *,
    path: Path,
    block_id: str,
    query: int,
    epsilon: float,
    analysis_fingerprint: str,
    source_fingerprint: str,
    input_ids: torch.Tensor,
    compute: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    call_id = (
        f"finite_difference_float64_{block_id}_layer{TARGET_LAYER}_q{query}_"
        f"eps{epsilon:g}"
    )
    input_hash = hashlib.sha256(input_ids.detach().cpu().numpy().tobytes()).hexdigest()
    if path.exists():
        payload = _checkpoint(path)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("source_protocol_fingerprint") != source_fingerprint
            or payload.get("input_ids_sha256") != input_hash
            or payload.get("component_indices") != list(range(N_COMPONENTS_PER_SITE))
        ):
            raise RuntimeError(f"finite-difference checkpoint mismatch at {path}")
        central = payload["central_sequence"]
        runtime = {**payload["runtime"], "reused": True}
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        central = compute()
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
                "source_protocol_fingerprint": source_fingerprint,
                "input_ids_sha256": input_hash,
                "component_indices": list(range(N_COMPONENTS_PER_SITE)),
                "epsilon": epsilon,
                "precision": "float64",
                "central_sequence": central,
                "runtime": runtime,
            },
        )
        runtime = {**runtime, "reused": False}
    if (
        central.shape != (N_COMPONENTS_PER_SITE, MAX_SEQ_LEN - query, D_MODEL)
        or central.dtype != torch.float64
        or not bool(torch.isfinite(central).all())
    ):
        raise RuntimeError(f"invalid finite-difference checkpoint at {path}")
    return central, runtime


def _metadata(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "tensor"}


def _validated_derivative_sequence(
    path: Path,
    *,
    call_id: str,
    analysis_fingerprint: str,
    source_fingerprint: str,
    query: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    payload = _checkpoint(path)
    sequence = payload.get("central_sequence")
    if (
        payload.get("call_id") != call_id
        or payload.get("analysis_fingerprint") != analysis_fingerprint
        or payload.get("source_protocol_fingerprint") != source_fingerprint
        or payload.get("component_indices") != list(range(N_COMPONENTS_PER_SITE))
        or not torch.is_tensor(sequence)
        or sequence.shape
        != (N_COMPONENTS_PER_SITE, MAX_SEQ_LEN - query, D_MODEL)
        or sequence.dtype != dtype
        or not bool(torch.isfinite(sequence).all())
    ):
        raise RuntimeError(f"invalid derivative checkpoint: {path}")
    return sequence


def _comparison_rows(
    *,
    comparison: str,
    left_derivative: torch.Tensor,
    right_derivative: torch.Tensor,
    probabilities: torch.Tensor,
    unembedding: torch.Tensor,
    records: list[dict[str, Any]],
    block_id: str,
    query: int,
    layer: int = TARGET_LAYER,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    suffix_len = MAX_SEQ_LEN - query

    def scores(derivative: torch.Tensor) -> torch.Tensor:
        value = derivative.to(device="cuda", dtype=unembedding.dtype)
        return (value.reshape(-1, D_MODEL) @ unembedding.T).reshape(
            N_COMPONENTS_PER_SITE, suffix_len, -1
        )

    left_state, left_identity = _stability_state(
        scores(left_derivative), probabilities
    )
    right_state, right_identity = _stability_state(
        scores(right_derivative), probabilities
    )
    stability = _epsilon_stability_float64(
        left_state, right_state, probabilities
    )
    rows: list[dict[str, Any]] = []
    for component_index, record in enumerate(records):
        for offset in range(suffix_len):
            rows.append(
                {
                    **_metadata(record),
                    "comparison": comparison,
                    "target_position": query + offset,
                    "target_offset": offset,
                    **{
                        name: float(values[component_index, offset])
                        if values.dtype != torch.bool
                        else bool(values[component_index, offset])
                        for name, values in stability.items()
                    },
                }
            )
    identities = [
        {
            "comparison": comparison,
            "side": side,
            "block_id": block_id,
            "layer": layer,
            "query_position": query,
            **identity,
        }
        for side, identity in (("left", left_identity), ("right", right_identity))
    ]
    del left_state, right_state
    return rows, identities


def _stability_strata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    predicates = {
        "overall": lambda row: True,
        **{
            f"query_{query}": lambda row, q=query: int(row["query_position"]) == q
            for query in QUERY_POSITIONS
        },
        **{
            f"query_{query}_head_{head}": (
                lambda row, q=query, h=head: int(row["query_position"]) == q
                and int(row["head"]) == h
            )
            for query in QUERY_POSITIONS
            for head in range(12)
        },
    }
    return {
        name: _epsilon_stratum_summary(
            [row for row in rows if predicate(row)]
        )
        for name, predicate in predicates.items()
    }


def _gate_from_audits(
    rows: list[dict[str, Any]], *, precision: str
) -> dict[str, Any]:
    selected = [row for row in rows if row["precision"] == precision]
    return {
        "passed": bool(
            min(float(row["primal_min_cosine"]) for row in selected)
            >= JVP_MIN_COSINE
            and max(
                float(row["primal_max_relative_l2_error"]) for row in selected
            )
            <= JVP_MAX_RELATIVE_L2
            and min(float(row["sign_min_cosine"]) for row in selected)
            >= JVP_MIN_COSINE
            and max(
                float(row["sign_max_relative_l2_error"]) for row in selected
            )
            <= JVP_MAX_RELATIVE_L2
            and max(float(row["max_prefix_energy_fraction"]) for row in selected)
            <= PREFIX_MAX_ENERGY_FRACTION
        ),
        "calls": len(selected),
        "minimum_primal_cosine": min(
            float(row["primal_min_cosine"]) for row in selected
        ),
        "maximum_primal_relative_l2_error": max(
            float(row["primal_max_relative_l2_error"]) for row in selected
        ),
        "minimum_sign_corrected_cosine": min(
            float(row["sign_min_cosine"]) for row in selected
        ),
        "maximum_sign_corrected_relative_l2_error": max(
            float(row["sign_max_relative_l2_error"]) for row in selected
        ),
        "maximum_prefix_energy_fraction": max(
            float(row["max_prefix_energy_fraction"]) for row in selected
        ),
        "thresholds": {
            "minimum_cosine": JVP_MIN_COSINE,
            "maximum_relative_l2_error": JVP_MAX_RELATIVE_L2,
            "maximum_prefix_energy_fraction": PREFIX_MAX_ENERGY_FRACTION,
        },
    }


def _baseline_gate(rows: list[dict[str, Any]], *, precision: str) -> dict[str, Any]:
    selected = [row for row in rows if row["precision"] == precision]
    return {
        "passed": bool(
            min(float(row["cosine"]) for row in selected) >= JVP_MIN_COSINE
            and max(float(row["relative_l2_error"]) for row in selected)
            <= JVP_MAX_RELATIVE_L2
        ),
        "comparisons": len(selected),
        "minimum_cosine": min(float(row["cosine"]) for row in selected),
        "maximum_relative_l2_error": max(
            float(row["relative_l2_error"]) for row in selected
        ),
        "thresholds": {
            "minimum_cosine": JVP_MIN_COSINE,
            "maximum_relative_l2_error": JVP_MAX_RELATIVE_L2,
        },
    }


def _reverse_gate(rows: list[dict[str, Any]], *, precision: str) -> dict[str, Any]:
    selected = [row for row in rows if row["precision"] == precision]
    block_query_head_medians: list[dict[str, Any]] = []
    for layer in sorted({int(row["layer"]) for row in selected}):
        for block_id in sorted({str(row["block_id"]) for row in selected}):
            for query in QUERY_POSITIONS:
                for head in range(12):
                    group = [
                        row
                        for row in selected
                        if int(row["layer"]) == layer
                        and row["block_id"] == block_id
                        and int(row["query_position"]) == query
                        and int(row["head"]) == head
                    ]
                    if len(group) != len(COMPONENT_KINDS):
                        raise RuntimeError(
                            "reverse-J layer/block/query/head group changed"
                        )
                    block_query_head_medians.append(
                        {
                            "layer": layer,
                            "block_id": block_id,
                            "query_position": query,
                            "head": head,
                            "median_cosine": statistics.median(
                                float(row["cosine"]) for row in group
                            ),
                            "median_relative_l2_error": statistics.median(
                                float(row["relative_l2_error"]) for row in group
                            ),
                        }
                    )
    return {
        "passed": bool(
            min(row["median_cosine"] for row in block_query_head_medians)
            >= JVP_MIN_COSINE
            and max(
                row["median_relative_l2_error"]
                for row in block_query_head_medians
            )
            <= JVP_MAX_RELATIVE_L2
        ),
        "comparisons": len(selected),
        "minimum_block_query_head_median_cosine": min(
            row["median_cosine"] for row in block_query_head_medians
        ),
        "maximum_block_query_head_median_relative_l2_error": max(
            row["median_relative_l2_error"] for row in block_query_head_medians
        ),
        "block_query_head_medians": block_query_head_medians,
        "thresholds": {
            "minimum_median_cosine": JVP_MIN_COSINE,
            "maximum_median_relative_l2_error": JVP_MAX_RELATIVE_L2,
        },
    }


def run_experiment(
    *,
    source_artifact_dir: Path,
    position_artifact_dir: Path,
    probability_artifact_dir: Path,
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
    probability_config_path = probability_artifact_dir / "config.json"
    probability_summary_path = probability_artifact_dir / "summary.json"
    probability_manifest_path = probability_artifact_dir / "manifest.json"
    source_config = json.loads(source_config_path.read_text())
    source_summary = json.loads(source_summary_path.read_text())
    position_config = json.loads(position_config_path.read_text())
    position_summary = json.loads(position_summary_path.read_text())
    position_manifest = json.loads(position_manifest_path.read_text())
    probability_config = json.loads(probability_config_path.read_text())
    probability_summary = json.loads(probability_summary_path.read_text())
    probability_manifest = json.loads(probability_manifest_path.read_text())
    source_fingerprint = str(source_config["protocol_fingerprint"])
    position_fingerprint = str(position_config["analysis_fingerprint"])
    probability_fingerprint = str(probability_config["analysis_fingerprint"])
    if (
        source_summary.get("protocol_fingerprint") != source_fingerprint
        or position_summary.get("analysis_fingerprint") != position_fingerprint
        or position_manifest.get("analysis_fingerprint") != position_fingerprint
        or probability_summary.get("analysis_fingerprint")
        != probability_fingerprint
        or probability_manifest.get("analysis_fingerprint")
        != probability_fingerprint
        or not source_summary["oracle_gate"]["passed"]
        or not position_summary["reconstruction_gate"]["passed"]
    ):
        raise RuntimeError("canonical source/position validity changed")
    prior_gate_names = (
        "baseline_reconstruction_gate",
        "absolute_position_overlap_gate",
        "position_derivative_sum_gate",
        "unweighted_metric_alignment_gate",
        "probability_identity_gate",
    )
    prior_failed_strata = [
        name
        for name, value in probability_summary[
            "all_head_epsilon_stability_gate"
        ]["strata"].items()
        if not value["passed"]
    ]
    expected_prior_failed_strata = [
        f"layer_10_{name}" for name in PREVIOUSLY_FAILED_STRATA
    ]
    if (
        probability_summary.get("analysis_name")
        != "gpt2-probability-weighted-causal-logits-v2"
        or probability_summary.get("validity_passed") is not False
        or probability_summary["all_head_epsilon_stability_gate"]["passed"]
        is not False
        or any(not probability_summary[name]["passed"] for name in prior_gate_names)
        or set(prior_failed_strata) != set(expected_prior_failed_strata)
    ):
        raise RuntimeError("probability-v2 failure signature changed")
    for name, expected in probability_manifest.get("outputs_sha256", {}).items():
        path = probability_artifact_dir / name
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"probability-v2 output hash mismatch: {path}")
    if (
        position_config.get("analysis_source_commit") != position_analysis_commit
        or position_config.get("source_experiment_commit")
        != source_experiment_commit
        or position_config.get("source_protocol_fingerprint") != source_fingerprint
        or position_summary.get("source_protocol_fingerprint") != source_fingerprint
        or position_config.get("source_config_sha256") != _sha256(source_config_path)
        or position_config.get("source_summary_sha256")
        != _sha256(source_summary_path)
    ):
        raise RuntimeError("canonical source commit mismatch")
    if (
        probability_config.get("source_protocol_fingerprint") != source_fingerprint
        or probability_config.get("position_analysis_fingerprint")
        != position_fingerprint
        or probability_config.get("source_experiment_commit")
        != source_experiment_commit
        or probability_config.get("position_analysis_commit")
        != position_analysis_commit
        or probability_config.get("source_config_sha256")
        != _sha256(source_config_path)
        or probability_config.get("source_summary_sha256")
        != _sha256(source_summary_path)
        or probability_config.get("position_config_sha256")
        != _sha256(position_config_path)
        or probability_config.get("position_summary_sha256")
        != _sha256(position_summary_path)
        or probability_config.get("position_manifest_sha256")
        != _sha256(position_manifest_path)
    ):
        raise RuntimeError("probability-v2 artifact join mismatch")
    if (
        source_config.get("model_id") != MODEL_ID
        or source_config.get("model_revision") != MODEL_REVISION
        or tuple(source_config.get("source_layers", ())) != SOURCE_LAYERS
        or tuple(source_config.get("query_positions", ())) != QUERY_POSITIONS
        or source_config.get("all_heads") != list(range(12))
        or source_config.get("component_kinds") != list(COMPONENT_KINDS)
    ):
        raise RuntimeError("canonical source protocol changed")

    test_ids = [
        key for key, block in source_config["blocks"].items() if block["split"] == "test"
    ]
    if test_ids != [f"test_{index:02d}" for index in range(8)]:
        raise RuntimeError("test block order changed")
    source_checkpoints = source_artifact_dir / "checkpoints"
    canonical_derivative_dir = (
        position_artifact_dir / "checkpoints" / "position_derivatives"
    )
    component_paths = [
        source_checkpoints / "components" / f"{block_id}.pt" for block_id in test_ids
    ]
    jacobian_paths = [
        source_checkpoints / "jacobians" / f"{block_id}.pt" for block_id in test_ids
    ]
    canonical_paths = [
        canonical_derivative_dir
        / (
            f"position_resolved_test_intervention_{block_id}_layer{TARGET_LAYER}_"
            f"q{query}_eps{epsilon:g}.pt"
        )
        for block_id in test_ids
        for query in QUERY_POSITIONS
        for epsilon in FINITE_DIFFERENCE_EPSILONS
    ]
    all_input_paths = component_paths + jacobian_paths + canonical_paths
    if any(not path.is_file() for path in all_input_paths):
        raise RuntimeError("JVP adjudication input checkpoint set is incomplete")
    input_hashes = {
        "components": {path.name: _sha256(path) for path in component_paths},
        "reverse_jacobians": {path.name: _sha256(path) for path in jacobian_paths},
        "canonical_float32_derivatives": {
            path.name: _sha256(path) for path in canonical_paths
        },
    }
    probability_input_hashes = probability_manifest.get(
        "input_checkpoint_sha256", {}
    )
    for family, probability_family in (
        ("components", "source_components"),
        ("canonical_float32_derivatives", "position_derivatives"),
    ):
        expected_family = probability_input_hashes.get(probability_family, {})
        for name, actual in input_hashes[family].items():
            if expected_family.get(name) != actual:
                raise RuntimeError(
                    f"probability-v2 input checkpoint mismatch: {family}/{name}"
                )
    canonical_probability_baselines: dict[str, torch.Tensor] = {}
    probability_baseline_hashes: dict[str, str] = {}
    for block_id in test_ids:
        name = f"{block_id}.pt"
        path = probability_artifact_dir / "checkpoints" / "baselines" / name
        expected_hash = probability_manifest.get("baseline_checkpoint_sha256", {}).get(
            name
        )
        if not path.is_file() or expected_hash is None or _sha256(path) != expected_hash:
            raise RuntimeError(f"probability-v2 baseline hash mismatch: {path}")
        payload = _checkpoint(path)
        sequence = payload["sequence"]
        if (
            payload.get("call_id") != f"probability_baseline_{block_id}"
            or payload.get("analysis_fingerprint") != probability_fingerprint
            or sequence.shape != (MAX_SEQ_LEN, D_MODEL)
            or sequence.dtype != torch.float32
            or not bool(torch.isfinite(sequence).all())
        ):
            raise RuntimeError(f"invalid probability-v2 baseline: {path}")
        canonical_probability_baselines[block_id] = sequence
        probability_baseline_hashes[name] = expected_hash
    input_hashes["probability_v2_baselines"] = probability_baseline_hashes

    protocol = {
        "analysis_name": ANALYSIS_NAME,
        "analysis_source_commit": analysis_source_commit,
        "analysis_source_sha256": _sha256(Path(__file__)),
        "source_experiment_commit": source_experiment_commit,
        "position_analysis_commit": position_analysis_commit,
        "source_protocol_fingerprint": source_fingerprint,
        "position_analysis_fingerprint": position_fingerprint,
        "probability_analysis_fingerprint": probability_fingerprint,
        "source_config_sha256": _sha256(source_config_path),
        "source_summary_sha256": _sha256(source_summary_path),
        "position_config_sha256": _sha256(position_config_path),
        "position_summary_sha256": _sha256(position_summary_path),
        "position_manifest_sha256": _sha256(position_manifest_path),
        "probability_config_sha256": _sha256(probability_config_path),
        "probability_summary_sha256": _sha256(probability_summary_path),
        "probability_manifest_sha256": _sha256(probability_manifest_path),
        "input_checkpoint_sha256": input_hashes,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "target_layer": TARGET_LAYER,
        "queries": list(QUERY_POSITIONS),
        "heads": list(range(12)),
        "component_kinds": list(COMPONENT_KINDS),
        "precisions": list(PRECISIONS),
        "finite_difference_epsilons": list(FINITE_DIFFERENCE_EPSILONS),
        "jvp_batch": "[V,-V] with scalar alpha=0 and tangent=1",
        "jvp_source": "transformer.h[10].attn.c_proj output at q",
        "jvp_target": "transformer.ln_f output at every position",
        "probability_accumulation_dtype": "float64",
        "precision_adjudication_readout": (
            "Freeze the canonical v2 float32 baseline probabilities; project all "
            "common-readout comparisons with the tied weights promoted to float64."
        ),
        "previously_failed_strata": list(PREVIOUSLY_FAILED_STRATA),
        "validity_thresholds": {
            "jvp_min_cosine": JVP_MIN_COSINE,
            "jvp_max_relative_l2": JVP_MAX_RELATIVE_L2,
            "prefix_max_energy_fraction": PREFIX_MAX_ENERGY_FRACTION,
            "epsilon_min_every_block_median_cosine": EPSILON_MIN_BLOCK_MEDIAN_COSINE,
            "epsilon_max_every_block_median_top20_difference": EPSILON_MAX_BLOCK_MEDIAN_TOP20_DIFFERENCE,
            "epsilon_fisher_energy_ratio_interval": [
                EPSILON_MIN_BLOCK_MEDIAN_FISHER_RATIO,
                EPSILON_MAX_BLOCK_MEDIAN_FISHER_RATIO,
            ],
            "minimum_stability_fisher_energy": MIN_STABILITY_FISHER_ENERGY,
            "maximum_low_energy_stability_fraction": MAX_LOW_ENERGY_STABILITY_FRACTION,
        },
        "bootstrap_seed": BOOTSTRAP_SEED,
        "numeric_environment": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(),
            "device_capability": list(torch.cuda.get_device_capability()),
        },
    }
    analysis_fingerprint = _fingerprint(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    config = {**protocol, "analysis_fingerprint": analysis_fingerprint}
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        if existing.get("analysis_fingerprint") != analysis_fingerprint:
            raise RuntimeError("existing output uses a different JVP protocol")
    _atomic_json(config_path, config)

    component_payloads = {
        block_id: _checkpoint(path)
        for block_id, path in zip(test_ids, component_paths, strict=True)
    }
    jacobian_payloads = {
        block_id: _checkpoint(path)
        for block_id, path in zip(test_ids, jacobian_paths, strict=True)
    }
    baselines: dict[str, dict[str, torch.Tensor]] = {precision: {} for precision in PRECISIONS}
    unembeddings: dict[str, torch.Tensor] = {}
    progress: list[dict[str, Any]] = []
    jvp_audit_rows: list[dict[str, Any]] = []
    reverse_rows: list[dict[str, Any]] = []
    sequence_sum_rows: list[dict[str, Any]] = []
    baseline_audit_rows: list[dict[str, Any]] = []
    jvp_root = output_dir / "checkpoints" / "jvp"
    finite_root = output_dir / "checkpoints" / "finite_difference_float64"
    baseline_root = output_dir / "checkpoints" / "baselines"

    for precision in PRECISIONS:
        dtype = getattr(torch, precision)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            dtype=dtype,
            attn_implementation="eager",
        ).to("cuda").eval()
        model.requires_grad_(False)
        _validate_model(model, dtype)
        unembeddings[precision] = model.lm_head.weight.detach().cpu()

        for block_id in test_ids:
            input_ids = torch.tensor(
                [source_config["blocks"][block_id]["token_ids"]],
                device="cuda",
                dtype=torch.long,
            )
            baseline, baseline_runtime = _checkpointed_baseline(
                path=baseline_root / precision / f"{block_id}.pt",
                block_id=block_id,
                precision=precision,
                analysis_fingerprint=analysis_fingerprint,
                input_ids=input_ids,
                compute=lambda model=model, ids=input_ids: _model_baseline(model, ids),
            )
            baselines[precision][block_id] = baseline
            baseline_audit_rows.append(
                {
                    "precision": precision,
                    "block_id": block_id,
                    **_tensor_metrics(
                        baseline,
                        canonical_probability_baselines[block_id].to(baseline.dtype),
                    ),
                }
            )
            progress.append(
                {
                    "call_type": "baseline",
                    "precision": precision,
                    "block_id": block_id,
                    **baseline_runtime,
                }
            )
            _atomic_json(output_dir / "progress.json", progress)

            component_payload = component_payloads[block_id]
            jacobian_payload = jacobian_payloads[block_id]
            if (
                jacobian_payload.get("call_id")
                != f"suffix_local_jacobian_{block_id}"
                or jacobian_payload.get("protocol_fingerprint") != source_fingerprint
            ):
                raise RuntimeError(f"reverse Jacobian identity mismatch for {block_id}")
            for query in QUERY_POSITIONS:
                records, vectors = _component_records(
                    component_payload,
                    block_id=block_id,
                    query=query,
                    source_fingerprint=source_fingerprint,
                )
                reverse_jacobian = jacobian_payload["jacobians"][TARGET_LAYER][query]
                if (
                    reverse_jacobian.shape != (D_MODEL, D_MODEL)
                    or reverse_jacobian.dtype != torch.float32
                    or not bool(torch.isfinite(reverse_jacobian).all())
                ):
                    raise RuntimeError(f"invalid reverse Jacobian for {block_id}/q{query}")
                (
                    jvp,
                    sign_audits,
                    reverse_audits,
                    sequence_sum_audits,
                    runtime,
                ) = _checkpointed_jvp(
                    path=jvp_root
                    / precision
                    / f"jvp_{block_id}_layer{TARGET_LAYER}_q{query}.pt",
                    block_id=block_id,
                    query=query,
                    precision=precision,
                    analysis_fingerprint=analysis_fingerprint,
                    source_fingerprint=source_fingerprint,
                    input_ids=input_ids,
                    baseline=baseline,
                    vectors=vectors,
                    reverse_jacobian=reverse_jacobian.to(dtype),
                    compute=lambda model=model, ids=input_ids, q=query, v=vectors: _run_jvp(
                        model, ids, query=q, vectors=v
                    ),
                )
                del jvp
                audit_metadata = {
                    "precision": precision,
                    "block_id": block_id,
                    "layer": TARGET_LAYER,
                    "query_position": query,
                }
                jvp_audit_rows.append({**audit_metadata, **runtime})
                for record, row in zip(records, reverse_audits, strict=True):
                    reverse_rows.append(
                        {**audit_metadata, **_metadata(record), **row}
                    )
                for record, row in zip(
                    records, sequence_sum_audits, strict=True
                ):
                    sequence_sum_rows.append(
                        {**audit_metadata, **_metadata(record), **row}
                    )
                progress.append(
                    {
                        "call_type": "jvp",
                        **audit_metadata,
                        **runtime,
                    }
                )
                _atomic_json(output_dir / "progress.json", progress)

                if precision == "float64":
                    for epsilon in FINITE_DIFFERENCE_EPSILONS:
                        derivative, fd_runtime = _checkpointed_finite_difference(
                            path=finite_root
                            / (
                                f"finite_difference_{block_id}_layer{TARGET_LAYER}_"
                                f"q{query}_eps{epsilon:g}.pt"
                            ),
                            block_id=block_id,
                            query=query,
                            epsilon=epsilon,
                            analysis_fingerprint=analysis_fingerprint,
                            source_fingerprint=source_fingerprint,
                            input_ids=input_ids,
                            compute=lambda model=model, ids=input_ids, q=query, v=vectors, eps=epsilon: _run_finite_difference(
                                model, ids, query=q, vectors=v, epsilon=eps
                            ),
                        )
                        del derivative
                        progress.append(
                            {
                                "call_type": "finite_difference",
                                "precision": precision,
                                "block_id": block_id,
                                "layer": TARGET_LAYER,
                                "query_position": query,
                                "epsilon": epsilon,
                                **fd_runtime,
                            }
                        )
                        _atomic_json(output_dir / "progress.json", progress)
        del model
        torch.cuda.empty_cache()

    if not torch.equal(
        unembeddings["float64"], unembeddings["float32"].double()
    ):
        raise RuntimeError("float32/float64 tied unembedding values diverged")

    comparison_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    comparison_names = (
        "canonical_v2_fp32_fd_0.05_vs_0.02",
        "common_readout_fp32_fd_0.05_vs_0.02",
        "common_readout_fp64_fd_0.05_vs_0.02",
        "common_readout_fp32_fd_0.05_vs_jvp",
        "common_readout_fp32_fd_0.02_vs_jvp",
        "common_readout_fp64_fd_0.05_vs_jvp",
        "common_readout_fp64_fd_0.02_vs_jvp",
        "common_readout_jvp_fp32_vs_fp64",
        "common_readout_fd_0.05_fp32_vs_fp64",
        "common_readout_fd_0.02_fp32_vs_fp64",
    )
    for block_id in test_ids:
        component_payload = component_payloads[block_id]
        for query in QUERY_POSITIONS:
            records, _ = _component_records(
                component_payload,
                block_id=block_id,
                query=query,
                source_fingerprint=source_fingerprint,
            )
            derivatives: dict[str, torch.Tensor] = {}
            for precision in PRECISIONS:
                derivatives[f"jvp_{precision}"] = _validated_derivative_sequence(
                    jvp_root
                    / precision
                    / f"jvp_{block_id}_layer{TARGET_LAYER}_q{query}.pt",
                    call_id=(
                        f"exact_jvp_{precision}_{block_id}_layer{TARGET_LAYER}_"
                        f"q{query}"
                    ),
                    analysis_fingerprint=analysis_fingerprint,
                    source_fingerprint=source_fingerprint,
                    query=query,
                    dtype=getattr(torch, precision),
                )
            for epsilon in FINITE_DIFFERENCE_EPSILONS:
                canonical_name = (
                    f"position_resolved_test_intervention_{block_id}_"
                    f"layer{TARGET_LAYER}_q{query}_eps{epsilon:g}.pt"
                )
                source_call_id = (
                    f"test_intervention_{block_id}_layer{TARGET_LAYER}_q{query}_"
                    f"eps{epsilon:g}"
                )
                derivatives[f"fd32_{epsilon:g}"] = _validated_derivative_sequence(
                    canonical_derivative_dir / canonical_name,
                    call_id=f"position_resolved_{source_call_id}",
                    analysis_fingerprint=position_fingerprint,
                    source_fingerprint=source_fingerprint,
                    query=query,
                    dtype=torch.float32,
                )
                derivatives[f"fd64_{epsilon:g}"] = _validated_derivative_sequence(
                    finite_root
                    / (
                        f"finite_difference_{block_id}_layer{TARGET_LAYER}_"
                        f"q{query}_eps{epsilon:g}.pt"
                    ),
                    call_id=(
                        f"finite_difference_float64_{block_id}_layer{TARGET_LAYER}_"
                        f"q{query}_eps{epsilon:g}"
                    ),
                    analysis_fingerprint=analysis_fingerprint,
                    source_fingerprint=source_fingerprint,
                    query=query,
                    dtype=torch.float64,
                )

            unembedding32 = unembeddings["float32"].to("cuda")
            unembedding64 = unembeddings["float64"].to("cuda")
            baseline32 = canonical_probability_baselines[block_id].to("cuda")
            probabilities32 = torch.softmax(
                (baseline32 @ unembedding32.T).to(PROBABILITY_ACCUMULATION_DTYPE),
                dim=1,
            )[query:]
            specifications = (
                (
                    comparison_names[0],
                    derivatives["fd32_0.05"],
                    derivatives["fd32_0.02"],
                    probabilities32,
                    unembedding32,
                ),
                (
                    comparison_names[1],
                    derivatives["fd32_0.05"],
                    derivatives["fd32_0.02"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[2],
                    derivatives["fd64_0.05"],
                    derivatives["fd64_0.02"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[3],
                    derivatives["fd32_0.05"],
                    derivatives["jvp_float32"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[4],
                    derivatives["fd32_0.02"],
                    derivatives["jvp_float32"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[5],
                    derivatives["fd64_0.05"],
                    derivatives["jvp_float64"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[6],
                    derivatives["fd64_0.02"],
                    derivatives["jvp_float64"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[7],
                    derivatives["jvp_float32"],
                    derivatives["jvp_float64"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[8],
                    derivatives["fd32_0.05"],
                    derivatives["fd64_0.05"],
                    probabilities32,
                    unembedding64,
                ),
                (
                    comparison_names[9],
                    derivatives["fd32_0.02"],
                    derivatives["fd64_0.02"],
                    probabilities32,
                    unembedding64,
                ),
            )
            for name, left, right, probabilities, unembedding in specifications:
                rows, identities = _comparison_rows(
                    comparison=name,
                    left_derivative=left,
                    right_derivative=right,
                    probabilities=probabilities,
                    unembedding=unembedding,
                    records=records,
                    block_id=block_id,
                    query=query,
                )
                comparison_rows.extend(rows)
                identity_rows.extend(identities)
            del derivatives, probabilities32

    expected_position_rows = 10 * 8 * N_COMPONENTS_PER_SITE * sum(
        MAX_SEQ_LEN - query for query in QUERY_POSITIONS
    )
    if len(comparison_rows) != expected_position_rows:
        raise RuntimeError("JVP comparison row count changed")
    comparison_summaries: dict[str, Any] = {}
    for name in comparison_names:
        selected = [row for row in comparison_rows if row["comparison"] == name]
        strata = _stability_strata(selected)
        comparison_summaries[name] = {
            "passed": all(value["passed"] for value in strata.values()),
            "rows": len(selected),
            "failed_strata": [
                key for key, value in strata.items() if not value["passed"]
            ],
            "strata": strata,
        }

    jvp_gates = {
        precision: _gate_from_audits(jvp_audit_rows, precision=precision)
        for precision in PRECISIONS
    }
    reverse_gates = {
        precision: _reverse_gate(reverse_rows, precision=precision)
        for precision in PRECISIONS
    }
    sequence_sum_audits = {
        precision: _reverse_gate(sequence_sum_rows, precision=precision)
        for precision in PRECISIONS
    }
    baseline_gates = {
        precision: _baseline_gate(baseline_audit_rows, precision=precision)
        for precision in PRECISIONS
    }
    exact_precision_stable = comparison_summaries[
        "common_readout_jvp_fp32_vs_fp64"
    ]["passed"]
    jvp_valid = bool(
        all(gate["passed"] for gate in jvp_gates.values())
        and reverse_gates["float32"]["passed"]
        and baseline_gates["float32"]["passed"]
    )
    identity_gate = {
        "passed": bool(
            max(
                row["max_absolute_probability_sum_error"] for row in identity_rows
            )
            <= 2e-6
            and max(
                row["max_relative_probability_flow_sum_error"]
                for row in identity_rows
            )
            <= 1e-5
        ),
        "audits": len(identity_rows),
        "max_absolute_probability_sum_error": max(
            row["max_absolute_probability_sum_error"] for row in identity_rows
        ),
        "max_relative_probability_flow_sum_error": max(
            row["max_relative_probability_flow_sum_error"] for row in identity_rows
        ),
    }
    canonical_failures = comparison_summaries[
        "canonical_v2_fp32_fd_0.05_vs_0.02"
    ]["failed_strata"]
    canonical_reproduced = bool(
        not comparison_summaries[
            "canonical_v2_fp32_fd_0.05_vs_0.02"
        ]["passed"]
        and set(canonical_failures) == set(PREVIOUSLY_FAILED_STRATA)
    )
    validity_passed = bool(
        jvp_valid and identity_gate["passed"] and canonical_reproduced
    )
    def stratum_pass(comparison: str, stratum: str) -> bool:
        return bool(
            comparison_summaries[comparison]["strata"][stratum]["passed"]
        )

    adjudication_by_stratum: dict[str, str] = {}
    for stratum in PREVIOUSLY_FAILED_STRATA:
        if not validity_passed:
            label = "JVP_INVALID_OR_INCONCLUSIVE"
        elif not stratum_pass(
            "common_readout_jvp_fp32_vs_fp64", stratum
        ):
            label = "EXACT_DERIVATIVE_PRECISION_SENSITIVE_OR_MIXED"
        elif stratum_pass(
            "common_readout_fp32_fd_0.05_vs_0.02", stratum
        ):
            label = "FLOAT32_READOUT_PROJECTION_PRECISION"
        elif (
            stratum_pass("common_readout_fp64_fd_0.05_vs_0.02", stratum)
            and stratum_pass("common_readout_fp64_fd_0.02_vs_jvp", stratum)
            and stratum_pass("common_readout_fp64_fd_0.05_vs_jvp", stratum)
        ):
            label = "FLOAT32_DERIVATIVE_NUMERICAL_PRECISION"
        elif (
            not stratum_pass("common_readout_fp64_fd_0.05_vs_0.02", stratum)
            and stratum_pass("common_readout_fp64_fd_0.02_vs_jvp", stratum)
            and not stratum_pass(
                "common_readout_fp64_fd_0.05_vs_jvp", stratum
            )
        ):
            label = "FINITE_EPSILON_NONLINEARITY"
        else:
            label = "MIXED_OR_INCONCLUSIVE"
        adjudication_by_stratum[stratum] = label
    adjudication_counts = {
        label: list(adjudication_by_stratum.values()).count(label)
        for label in sorted(set(adjudication_by_stratum.values()))
    }
    if len(adjudication_counts) == 1:
        unanimous = next(iter(adjudication_counts))
        adjudication = (
            unanimous
            if unanimous
            in {
                "JVP_INVALID_OR_INCONCLUSIVE",
                "EXACT_DERIVATIVE_PRECISION_SENSITIVE_OR_MIXED",
                "MIXED_OR_INCONCLUSIVE",
            }
            else f"{unanimous}_DOMINANT"
        )
    else:
        adjudication = "HETEROGENEOUS_MECHANISMS"

    progress_path = output_dir / "progress.json"
    jvp_audit_path = output_dir / "jvp_call_audit.csv"
    reverse_path = output_dir / "reverse_jacobian_audit.csv"
    sequence_sum_path = output_dir / "sequence_sum_audit.csv"
    baseline_audit_path = output_dir / "baseline_precision_audit.csv"
    comparison_path = output_dir / "probability_stability.csv"
    identity_path = output_dir / "probability_identity_audit.csv"
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "manifest.json"
    _atomic_csv(jvp_audit_path, jvp_audit_rows)
    _atomic_csv(reverse_path, reverse_rows)
    _atomic_csv(sequence_sum_path, sequence_sum_rows)
    _atomic_csv(baseline_audit_path, baseline_audit_rows)
    _atomic_csv(comparison_path, comparison_rows)
    _atomic_csv(identity_path, identity_rows)

    torch.cuda.synchronize()
    summary = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "source_commits": {
            "analysis": analysis_source_commit,
            "source_experiment": source_experiment_commit,
            "position_analysis": position_analysis_commit,
        },
        "scope": (
            "All 12 layer-10 heads and three canonical component kinds at q31/q47 "
            "on the fixed eight held-out blocks; diagnostic follow-up, not a new split."
        ),
        "counts": {
            "blocks": len(test_ids),
            "queries": len(QUERY_POSITIONS),
            "components": 8 * 2 * N_COMPONENTS_PER_SITE,
            "jvp_calls": 2 * 8 * 2,
            "fresh_float64_finite_difference_calls": 2 * 8 * 2,
            "probability_stability_rows": len(comparison_rows),
            "reverse_jacobian_comparisons": len(reverse_rows),
            "sequence_sum_comparisons": len(sequence_sum_rows),
            "baseline_precision_comparisons": len(baseline_audit_rows),
            "probability_identity_audits": len(identity_rows),
        },
        "jvp_integrity_gates": jvp_gates,
        "reverse_jacobian_gates": reverse_gates,
        "sequence_sum_reduction_audits": sequence_sum_audits,
        "baseline_precision_gates": baseline_gates,
        "probability_identity_gate": identity_gate,
        "comparison_summaries": comparison_summaries,
        "canonical_v2_failure_reproduction": {
            "passed": canonical_reproduced,
            "expected_failed_strata": list(PREVIOUSLY_FAILED_STRATA),
            "observed_failed_strata": canonical_failures,
        },
        "adjudication": adjudication,
        "adjudication_by_previously_failed_stratum": adjudication_by_stratum,
        "adjudication_counts": adjudication_counts,
        "validity_passed": validity_passed,
        "interpretation_status": (
            "INTERPRETABLE_DIAGNOSTIC" if validity_passed else "INVALID_OR_INCONCLUSIVE"
        ),
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        },
        "runtime_seconds": time.monotonic() - started,
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "artifacts": {
            "config": str(config_path),
            "progress": str(progress_path),
            "jvp_call_audit": str(jvp_audit_path),
            "reverse_jacobian_audit": str(reverse_path),
            "sequence_sum_audit": str(sequence_sum_path),
            "baseline_precision_audit": str(baseline_audit_path),
            "probability_stability": str(comparison_path),
            "probability_identity_audit": str(identity_path),
            "summary": str(summary_path),
            "manifest": str(manifest_path),
            "jvp_checkpoints": str(jvp_root),
            "float64_finite_difference_checkpoints": str(finite_root),
            "baseline_checkpoints": str(baseline_root),
        },
    }
    _atomic_json(summary_path, summary)
    outputs = {
        "config.json": config_path,
        "progress.json": progress_path,
        "jvp_call_audit.csv": jvp_audit_path,
        "reverse_jacobian_audit.csv": reverse_path,
        "sequence_sum_audit.csv": sequence_sum_path,
        "baseline_precision_audit.csv": baseline_audit_path,
        "probability_stability.csv": comparison_path,
        "probability_identity_audit.csv": identity_path,
        "summary.json": summary_path,
    }
    generated_checkpoints = sorted(
        path
        for root in (jvp_root, finite_root, baseline_root)
        for path in root.rglob("*.pt")
    )
    manifest = {
        "schema_version": 1,
        "analysis_fingerprint": analysis_fingerprint,
        "input_checkpoint_sha256": input_hashes,
        "outputs_sha256": {name: _sha256(path) for name, path in outputs.items()},
        "generated_checkpoint_sha256": {
            str(path.relative_to(output_dir)): _sha256(path)
            for path in generated_checkpoints
        },
    }
    _atomic_json(manifest_path, manifest)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-artifact-dir", type=Path, required=True)
    parser.add_argument("--position-artifact-dir", type=Path, required=True)
    parser.add_argument("--probability-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    parser.add_argument("--source-experiment-commit", required=True)
    parser.add_argument("--position-analysis-commit", required=True)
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
        output_dir=args.output_dir,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
        source_experiment_commit=args.source_experiment_commit,
        position_analysis_commit=args.position_analysis_commit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if summary["validity_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
