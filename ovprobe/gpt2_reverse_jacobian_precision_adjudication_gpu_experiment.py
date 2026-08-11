"""Adjudicate the isolated stored reverse-J mismatch in the exact-JVP corpus.

This diagnostic keeps the invalid all-layer run immutable and uses independent
float64 derivative constructions on a predeclared sentinel panel.  It checks
central-difference Richardson convergence, forward/reverse adjoint duality at
the c_proj causal site, batch-size stability, checkpoint replay, and the
original float32 batch-64 reverse-J path.  An ln_2 pre-hook is retained only as
a non-equivalence diagnostic because it cannot perturb the already-bound
identity-residual alias of resid_mid.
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

from ovprobe.gpt2_all_layer_exact_jvp_gpu_experiment import (
    ANALYSIS_NAME as ALL_LAYER_ANALYSIS_NAME,
)
from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    _atomic_csv,
    _atomic_json,
)
from ovprobe.gpt2_jacobian_gpu_experiment import MODEL_ID, MODEL_REVISION
from ovprobe.gpt2_layer10_jvp_precision_gpu_experiment import (
    ANALYSIS_NAME as LAYER10_ANALYSIS_NAME,
    _checkpoint,
    _component_records,
    _run_jvp,
    _tensor_metrics,
    _validate_model,
)
from ovprobe.gpt2_position_resolved_causal_logits_gpu_experiment import (
    D_MODEL,
    MAX_SEQ_LEN,
    N_COMPONENTS_PER_SITE,
)


ANALYSIS_NAME = "gpt2-reverse-jacobian-precision-adjudication-v2"
INTERPRETABLE_STATUS = "INTERPRETABLE_DIAGNOSTIC"
INVALID_STATUS = "INVALID_OR_INCONCLUSIVE"
LABEL_BATCH_PATH = "JVP_INJECTION_VALID__STORED_REVERSE_J_BATCH_PATH"
LABEL_NUMERICAL = "JVP_INJECTION_VALID__STORED_REVERSE_J_NUMERICAL"
LABEL_INVALID = "JVP_OR_INJECTION_INVALID"
LABEL_INCONCLUSIVE = "INCONCLUSIVE"
COMPONENT_KINDS = (
    "whole_head",
    "max_attention_edge",
    "max_edge_norm_edge",
)
RICHARDSON_STEPS = (2e-3, 1e-3, 5e-4)
N_ADJOINT_PROBES = 8
FP64_SITE_MAX_RELATIVE_L2 = 1e-10
FP64_RICHARDSON_MAX_RELATIVE_L2 = 1e-7
FP64_RICHARDSON_CONVERGENCE_MAX_RELATIVE_L2 = 1e-8
FP64_ADJOINT_MAX_NORMALIZED_ERROR = 1e-10
FP64_BATCH_MAX_RELATIVE_L2 = 1e-9
FP64_REPLAY_MAX_RELATIVE_L2 = 1e-10
FP64_MIN_COSINE = 1.0 - 1e-10
STORED_REVERSE_FAILURE_THRESHOLD = 1e-5
FP32_MATCHED_BATCH_MAX_RELATIVE_L2 = 5e-6
FP32_MATCHED_BATCH_MIN_IMPROVEMENT = 3.0
ADJOINT_SEED = 20260811

WITNESSES = (
    {
        "witness_id": "fp32_worst",
        "block_id": "test_05",
        "layer": 2,
        "query_position": 31,
        "head": 3,
        "expected_reverse_failure": True,
    },
    {
        "witness_id": "fp64_worst",
        "block_id": "test_02",
        "layer": 2,
        "query_position": 47,
        "head": 9,
        "expected_reverse_failure": True,
    },
    {
        "witness_id": "layer6_witness",
        "block_id": "test_05",
        "layer": 6,
        "query_position": 47,
        "head": 9,
        "expected_reverse_failure": True,
    },
    {
        "witness_id": "layer10_negative_control",
        "block_id": "test_06",
        "layer": 10,
        "query_position": 47,
        "head": 7,
        "expected_reverse_failure": False,
    },
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _validate_hash_map(root: Path, hashes: Any, *, label: str) -> None:
    if not isinstance(hashes, dict) or not hashes:
        raise RuntimeError(f"empty or invalid {label} hash map")
    for name, expected in hashes.items():
        relative = Path(str(name))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"unsafe path in {label}: {name}")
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


def _jvp_relative_path(
    *, precision: str, block_id: str, layer: int, query: int
) -> str:
    return (
        f"checkpoints/jvp/{precision}/"
        f"jvp_{block_id}_layer{layer}_q{query}.pt"
    )


def _additive_forward(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vector: torch.Tensor,
    alpha: torch.Tensor,
    site: str,
) -> torch.Tensor:
    dtype = model.lm_head.weight.dtype
    direction = vector.to(device="cuda", dtype=dtype)
    mask = torch.nn.functional.one_hot(
        torch.tensor(query, device="cuda"), num_classes=MAX_SEQ_LEN
    ).to(dtype=dtype)[None, :, None]
    perturbation = alpha * direction[None, None, :] * mask
    if site == "c_proj_output":
        module = model.transformer.h[layer].attn.c_proj

        def hook(
            hooked_module: nn.Module, inputs: Any, output: torch.Tensor
        ) -> torch.Tensor:
            del hooked_module, inputs
            return output + perturbation

        handle = module.register_forward_hook(hook)
    elif site == "ln_2_input":
        module = model.transformer.h[layer].ln_2

        def pre_hook(hooked_module: nn.Module, inputs: Any) -> tuple[Any, ...]:
            del hooked_module
            return (inputs[0] + perturbation, *inputs[1:])

        handle = module.register_forward_pre_hook(pre_hook)
    else:
        raise RuntimeError(f"unknown intervention site: {site}")
    try:
        return model.transformer(
            input_ids=input_ids,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
        ).last_hidden_state
    finally:
        handle.remove()


def _single_jvp(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vector: torch.Tensor,
    site: str,
) -> torch.Tensor:
    dtype = model.lm_head.weight.dtype
    alpha = torch.zeros((), device="cuda", dtype=dtype)
    with torch.no_grad():
        _, tangent = torch.func.jvp(
            lambda scale: _additive_forward(
                model,
                input_ids,
                layer=layer,
                query=query,
                vector=vector,
                alpha=scale,
                site=site,
            ),
            (alpha,),
            (torch.ones_like(alpha),),
            strict=True,
        )
    return tangent[0, query:].sum(dim=0).detach().cpu()


def _central_difference(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vector: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    dtype = model.lm_head.weight.dtype
    with torch.no_grad():
        plus = _additive_forward(
            model,
            input_ids,
            layer=layer,
            query=query,
            vector=vector,
            alpha=torch.tensor(epsilon, device="cuda", dtype=dtype),
            site="c_proj_output",
        )[0, query:].sum(dim=0)
        minus = _additive_forward(
            model,
            input_ids,
            layer=layer,
            query=query,
            vector=vector,
            alpha=torch.tensor(-epsilon, device="cuda", dtype=dtype),
            site="c_proj_output",
        )[0, query:].sum(dim=0)
    return ((plus - minus) / (2.0 * epsilon)).detach().cpu()


def _adjoint_rows(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vectors: torch.Tensor,
    jvps: list[torch.Tensor],
    witness_id: str,
    seed: int,
) -> list[dict[str, Any]]:
    dtype = model.lm_head.weight.dtype
    delta = torch.zeros(D_MODEL, device="cuda", dtype=dtype, requires_grad=True)
    mask = torch.nn.functional.one_hot(
        torch.tensor(query, device="cuda"), num_classes=MAX_SEQ_LEN
    ).to(dtype=dtype)[None, :, None]

    def hook(
        module: nn.Module, inputs: Any, output: torch.Tensor
    ) -> torch.Tensor:
        del module, inputs
        return output + delta[None, None, :] * mask

    handle = model.transformer.h[layer].attn.c_proj.register_forward_hook(hook)
    try:
        target = model.transformer(
            input_ids=input_ids,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
        ).last_hidden_state[0, query:].sum(dim=0)
    finally:
        handle.remove()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    probes = (
        torch.randint(0, 2, (N_ADJOINT_PROBES, D_MODEL), generator=generator)
        .mul(2)
        .sub(1)
        .to(dtype=dtype, device="cuda")
        / math.sqrt(D_MODEL)
    )
    rows: list[dict[str, Any]] = []
    tiny = torch.finfo(dtype).tiny
    for probe_index, probe in enumerate(probes):
        gradient = torch.autograd.grad(
            target,
            delta,
            grad_outputs=probe,
            retain_graph=probe_index < N_ADJOINT_PROBES - 1,
        )[0]
        for component_offset, (vector, jvp) in enumerate(
            zip(vectors, jvps, strict=True)
        ):
            vector_gpu = vector.to(device="cuda", dtype=dtype)
            jvp_gpu = jvp.to(device="cuda", dtype=dtype)
            forward_scalar = probe @ jvp_gpu
            reverse_scalar = gradient @ vector_gpu
            absolute_error = (forward_scalar - reverse_scalar).abs()
            scale = (
                torch.linalg.vector_norm(probe)
                * torch.linalg.vector_norm(jvp_gpu)
            ).clamp_min(tiny)
            rows.append(
                {
                    "witness_id": witness_id,
                    "component_offset": component_offset,
                    "probe_index": probe_index,
                    "forward_scalar": float(forward_scalar),
                    "reverse_scalar": float(reverse_scalar),
                    "absolute_error": float(absolute_error),
                    "normalized_error": float(absolute_error / scale),
                }
            )
    return rows


def _batch64_stitched_jvp(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vector: torch.Tensor,
) -> torch.Tensor:
    batch_size = 64
    batch_ids = input_ids.expand(batch_size, -1)
    dtype = model.lm_head.weight.dtype
    alpha = torch.zeros((), device="cuda", dtype=dtype)
    with torch.no_grad():
        _, tangent = torch.func.jvp(
            lambda scale: _additive_forward(
                model,
                batch_ids,
                layer=layer,
                query=query,
                vector=vector,
                alpha=scale,
                site="c_proj_output",
            ),
            (alpha,),
            (torch.ones_like(alpha),),
            strict=True,
        )
    summed = tangent[:, query:].sum(dim=1)
    dimensions = torch.arange(D_MODEL, device="cuda")
    return summed[dimensions.remainder(batch_size), dimensions].detach().cpu()


def _checkpoint_payload(
    path: Path,
    *,
    precision: str,
    block_id: str,
    layer: int,
    query: int,
    analysis_fingerprint: str,
    source_fingerprint: str,
    token_ids: list[int],
) -> dict[str, Any]:
    payload = _checkpoint(path)
    dtype = getattr(torch, precision)
    sequence = payload.get("central_sequence")
    summed = payload.get("central_summed")
    if (
        payload.get("schema_version") != 1
        or payload.get("call_id")
        != f"exact_jvp_{precision}_{block_id}_layer{layer}_q{query}"
        or payload.get("analysis_fingerprint") != analysis_fingerprint
        or payload.get("source_protocol_fingerprint") != source_fingerprint
        or payload.get("input_ids_sha256") != _token_ids_sha256(token_ids)
        or payload.get("component_indices")
        != list(range(N_COMPONENTS_PER_SITE))
        or payload.get("precision") != precision
        or not torch.is_tensor(sequence)
        or sequence.shape
        != (N_COMPONENTS_PER_SITE, MAX_SEQ_LEN - query, D_MODEL)
        or sequence.dtype != dtype
        or not bool(torch.isfinite(sequence).all())
        or not torch.is_tensor(summed)
        or summed.shape != (N_COMPONENTS_PER_SITE, D_MODEL)
        or summed.dtype != dtype
        or not bool(torch.isfinite(summed).all())
    ):
        raise RuntimeError(f"invalid exact-JVP checkpoint: {path}")
    return payload


def _group_median(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.median(float(row[key]) for row in rows)


def run_experiment(
    *,
    source_artifact_dir: Path,
    all_layer_jvp_artifact_dir: Path,
    layer10_jvp_artifact_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
    source_experiment_commit: str,
    all_layer_analysis_commit: str,
    layer10_analysis_commit: str,
) -> dict[str, Any]:
    started = time.monotonic()
    for commit in (
        analysis_source_commit,
        source_experiment_commit,
        all_layer_analysis_commit,
        layer10_analysis_commit,
    ):
        _validate_commit(commit)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(ADJOINT_SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    source_config_path = source_artifact_dir / "config.json"
    source_summary_path = source_artifact_dir / "summary.json"
    all_layer_config_path = all_layer_jvp_artifact_dir / "config.json"
    all_layer_summary_path = all_layer_jvp_artifact_dir / "summary.json"
    all_layer_manifest_path = all_layer_jvp_artifact_dir / "manifest.json"
    layer10_config_path = layer10_jvp_artifact_dir / "config.json"
    layer10_summary_path = layer10_jvp_artifact_dir / "summary.json"
    layer10_manifest_path = layer10_jvp_artifact_dir / "manifest.json"
    source_config = _read_json(source_config_path)
    source_summary = _read_json(source_summary_path)
    all_layer_config = _read_json(all_layer_config_path)
    all_layer_summary = _read_json(all_layer_summary_path)
    all_layer_manifest = _read_json(all_layer_manifest_path)
    layer10_config = _read_json(layer10_config_path)
    layer10_summary = _read_json(layer10_summary_path)
    layer10_manifest = _read_json(layer10_manifest_path)

    source_fingerprint = str(source_config["protocol_fingerprint"])
    all_layer_fingerprint = str(all_layer_config["analysis_fingerprint"])
    layer10_fingerprint = str(layer10_config["analysis_fingerprint"])
    all_layer_config_sha256 = _sha256(all_layer_config_path)
    all_layer_summary_sha256 = _sha256(all_layer_summary_path)
    all_layer_manifest_sha256 = _sha256(all_layer_manifest_path)
    if (
        source_summary.get("protocol_fingerprint") != source_fingerprint
        or all_layer_config.get("analysis_name") != ALL_LAYER_ANALYSIS_NAME
        or all_layer_summary.get("analysis_name") != ALL_LAYER_ANALYSIS_NAME
        or all_layer_summary.get("analysis_fingerprint")
        != all_layer_fingerprint
        or all_layer_manifest.get("analysis_fingerprint")
        != all_layer_fingerprint
        or all_layer_config.get("analysis_source_commit")
        != all_layer_analysis_commit
        or all_layer_config.get("source_experiment_commit")
        != source_experiment_commit
        or layer10_config.get("analysis_name") != LAYER10_ANALYSIS_NAME
        or layer10_summary.get("analysis_name") != LAYER10_ANALYSIS_NAME
        or layer10_summary.get("analysis_fingerprint") != layer10_fingerprint
        or layer10_manifest.get("analysis_fingerprint") != layer10_fingerprint
        or layer10_config.get("analysis_source_commit")
        != layer10_analysis_commit
        or not layer10_summary.get("validity_passed", False)
        or all_layer_config.get("source_protocol_fingerprint")
        != source_fingerprint
        or all_layer_config.get("source_config_sha256")
        != _sha256(source_config_path)
        or all_layer_config.get("source_summary_sha256")
        != _sha256(source_summary_path)
        or all_layer_config.get("layer10_analysis_fingerprint")
        != layer10_fingerprint
        or all_layer_config.get("layer10_config_sha256")
        != _sha256(layer10_config_path)
        or all_layer_config.get("layer10_summary_sha256")
        != _sha256(layer10_summary_path)
        or all_layer_config.get("layer10_manifest_sha256")
        != _sha256(layer10_manifest_path)
        or all_layer_config.get("model_id") != MODEL_ID
        or all_layer_config.get("model_revision") != MODEL_REVISION
    ):
        raise RuntimeError("source/all-layer/layer-10 artifact join changed")
    _validate_hash_map(
        all_layer_jvp_artifact_dir,
        all_layer_manifest.get("outputs_sha256"),
        label="all-layer outputs",
    )
    _validate_hash_map(
        all_layer_jvp_artifact_dir,
        all_layer_manifest.get("generated_checkpoint_sha256"),
        label="all-layer generated checkpoints",
    )
    _validate_hash_map(
        layer10_jvp_artifact_dir,
        layer10_manifest.get("outputs_sha256"),
        label="layer-10 outputs",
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
    inherited_other_gates_pass = bool(
        all(
            gate.get("passed", False)
            for name in (
                "jvp_integrity_gates",
                "sequence_sum_reduction_audits",
                "baseline_precision_gates",
            )
            for gate in all_layer_summary.get(name, {}).values()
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
        or all_layer_summary.get("interpretation_status") != INVALID_STATUS
        or not inherited_other_gates_pass
        or set(reverse_gates) != {"float32", "float64"}
        or any(gate.get("passed") is not False for gate in reverse_gates.values())
    ):
        raise RuntimeError("all-layer run lacks the isolated reverse-J failure")

    test_ids = [
        key
        for key, block in source_config["blocks"].items()
        if block["split"] == "test"
    ]
    if test_ids != [f"test_{index:02d}" for index in range(8)]:
        raise RuntimeError("source test split changed")
    component_hashes = all_layer_config.get("input_checkpoint_sha256", {}).get(
        "components", {}
    )
    reverse_hashes = all_layer_config.get("input_checkpoint_sha256", {}).get(
        "reverse_jacobians", {}
    )
    for block_id in test_ids:
        for subdirectory, hashes in (
            ("components", component_hashes),
            ("jacobians", reverse_hashes),
        ):
            path = source_artifact_dir / "checkpoints" / subdirectory / f"{block_id}.pt"
            if hashes.get(f"{block_id}.pt") != _sha256(path):
                raise RuntimeError(f"source checkpoint hash mismatch: {path}")

    all_layer_generated_hashes = all_layer_manifest[
        "generated_checkpoint_sha256"
    ]
    layer10_generated_hashes = layer10_manifest[
        "generated_checkpoint_sha256"
    ]
    expected_jvp_hashes: dict[tuple[str, str, int, int], tuple[Path, str, str]] = {}
    for witness in WITNESSES:
        block_id = str(witness["block_id"])
        layer = int(witness["layer"])
        query = int(witness["query_position"])
        for precision in ("float32", "float64"):
            relative = _jvp_relative_path(
                precision=precision,
                block_id=block_id,
                layer=layer,
                query=query,
            )
            if layer == 10:
                path = layer10_jvp_artifact_dir / relative
                expected_hash = layer10_generated_hashes.get(relative)
                fingerprint = layer10_fingerprint
            else:
                path = all_layer_jvp_artifact_dir / relative
                expected_hash = all_layer_generated_hashes.get(relative)
                fingerprint = all_layer_fingerprint
            if expected_hash != _sha256(path):
                raise RuntimeError(f"sentinel JVP hash mismatch: {path}")
            expected_jvp_hashes[(precision, block_id, layer, query)] = (
                path,
                str(expected_hash),
                fingerprint,
            )

    input_artifact_sha256 = {
        "source_config.json": _sha256(source_config_path),
        "source_summary.json": _sha256(source_summary_path),
        "all_layer_config.json": all_layer_config_sha256,
        "all_layer_summary.json": all_layer_summary_sha256,
        "all_layer_manifest.json": all_layer_manifest_sha256,
        "layer10_config.json": _sha256(layer10_config_path),
        "layer10_summary.json": _sha256(layer10_summary_path),
        "layer10_manifest.json": _sha256(layer10_manifest_path),
    }
    protocol = {
        "analysis_name": ANALYSIS_NAME,
        "analysis_source_commit": analysis_source_commit,
        "analysis_source_sha256": _sha256(Path(__file__)),
        "source_experiment_commit": source_experiment_commit,
        "all_layer_analysis_commit": all_layer_analysis_commit,
        "layer10_analysis_commit": layer10_analysis_commit,
        "source_protocol_fingerprint": source_fingerprint,
        "all_layer_analysis_fingerprint": all_layer_fingerprint,
        "layer10_analysis_fingerprint": layer10_fingerprint,
        "all_layer_config_sha256": all_layer_config_sha256,
        "all_layer_summary_sha256": all_layer_summary_sha256,
        "all_layer_manifest_sha256": all_layer_manifest_sha256,
        "input_artifact_sha256": input_artifact_sha256,
        "input_checkpoint_sha256": {
            "components": component_hashes,
            "stored_reverse_jacobians": reverse_hashes,
            "sentinel_exact_jvps": {
                f"{precision}/{block}/layer{layer}/q{query}": value[1]
                for (precision, block, layer, query), value in expected_jvp_hashes.items()
            },
        },
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "witnesses": list(WITNESSES),
        "component_kinds": list(COMPONENT_KINDS),
        "richardson_steps": list(RICHARDSON_STEPS),
        "adjoint_probes": N_ADJOINT_PROBES,
        "adjoint_seed": ADJOINT_SEED,
        "validity_thresholds": {
            "fp64_richardson_max_relative_l2": FP64_RICHARDSON_MAX_RELATIVE_L2,
            "fp64_richardson_convergence_max_relative_l2": FP64_RICHARDSON_CONVERGENCE_MAX_RELATIVE_L2,
            "fp64_adjoint_max_normalized_error": FP64_ADJOINT_MAX_NORMALIZED_ERROR,
            "fp64_batch_max_relative_l2": FP64_BATCH_MAX_RELATIVE_L2,
            "fp64_replay_max_relative_l2": FP64_REPLAY_MAX_RELATIVE_L2,
            "fp64_min_cosine": FP64_MIN_COSINE,
            "stored_reverse_failure_threshold": STORED_REVERSE_FAILURE_THRESHOLD,
        },
        "attribution_thresholds": {
            "fp32_matched_batch_max_relative_l2": FP32_MATCHED_BATCH_MAX_RELATIVE_L2,
            "fp32_matched_batch_min_improvement": FP32_MATCHED_BATCH_MIN_IMPROVEMENT,
        },
    }
    analysis_fingerprint = _fingerprint(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    config = {**protocol, "analysis_fingerprint": analysis_fingerprint}
    if config_path.exists():
        existing = _read_json(config_path)
        if existing.get("analysis_fingerprint") != analysis_fingerprint:
            raise RuntimeError("existing output uses a different protocol")
    _atomic_json(config_path, config)

    component_payloads = {
        block_id: _checkpoint(
            source_artifact_dir / "checkpoints" / "components" / f"{block_id}.pt"
        )
        for block_id in {str(item["block_id"]) for item in WITNESSES}
    }
    reverse_payloads = {
        block_id: _checkpoint(
            source_artifact_dir / "checkpoints" / "jacobians" / f"{block_id}.pt"
        )
        for block_id in {str(item["block_id"]) for item in WITNESSES}
    }
    for block_id, payload in reverse_payloads.items():
        if (
            payload.get("call_id") != f"suffix_local_jacobian_{block_id}"
            or payload.get("protocol_fingerprint") != source_fingerprint
        ):
            raise RuntimeError(f"stored reverse-J identity mismatch: {block_id}")

    witness_rows: list[dict[str, Any]] = []
    adjoint_rows: list[dict[str, Any]] = []
    progress: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats()
    model64 = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float64,
        attn_implementation="eager",
    ).to("cuda").eval()
    model64.requires_grad_(False)
    _validate_model(model64, torch.float64)

    fp64_cache: dict[str, dict[str, Any]] = {}
    for witness_index, witness in enumerate(WITNESSES):
        witness_started = time.monotonic()
        witness_id = str(witness["witness_id"])
        block_id = str(witness["block_id"])
        layer = int(witness["layer"])
        query = int(witness["query_position"])
        head = int(witness["head"])
        token_ids = source_config["blocks"][block_id]["token_ids"]
        input_ids = torch.tensor([token_ids], device="cuda", dtype=torch.long)
        records, all_vectors = _component_records(
            component_payloads[block_id],
            block_id=block_id,
            query=query,
            source_fingerprint=source_fingerprint,
            layer=layer,
        )
        indices = [head * len(COMPONENT_KINDS) + offset for offset in range(3)]
        selected_vectors = all_vectors[indices]
        selected_records = [records[index] for index in indices]

        path64, _, fingerprint64 = expected_jvp_hashes[
            ("float64", block_id, layer, query)
        ]
        cached64 = _checkpoint_payload(
            path64,
            precision="float64",
            block_id=block_id,
            layer=layer,
            query=query,
            analysis_fingerprint=fingerprint64,
            source_fingerprint=source_fingerprint,
            token_ids=token_ids,
        )
        _, fresh_sequence64, _, _, fresh_summed64 = _run_jvp(
            model64, input_ids, query=query, vectors=all_vectors, layer=layer
        )
        replay_sequence_metrics = _tensor_metrics(
            fresh_sequence64[:, query:], cached64["central_sequence"]
        )
        replay_sum_metrics = _tensor_metrics(
            fresh_summed64, cached64["central_summed"]
        )
        stored_reverse = reverse_payloads[block_id]["jacobians"][layer][query].double()
        jvp_cproj: list[torch.Tensor] = []
        jvp_ln2: list[torch.Tensor] = []
        for component_offset, (record, vector, component_index) in enumerate(
            zip(selected_records, selected_vectors, indices, strict=True)
        ):
            cproj = _single_jvp(
                model64,
                input_ids,
                layer=layer,
                query=query,
                vector=vector,
                site="c_proj_output",
            )
            ln2 = _single_jvp(
                model64,
                input_ids,
                layer=layer,
                query=query,
                vector=vector,
                site="ln_2_input",
            )
            jvp_cproj.append(cproj)
            jvp_ln2.append(ln2)
            batch72 = fresh_summed64[component_index]
            cached = cached64["central_summed"][component_index]
            stored_projection = vector.double() @ stored_reverse.T
            site_metrics = _tensor_metrics(cproj, ln2)
            batch_metrics = _tensor_metrics(cproj, batch72)
            cached_metrics = _tensor_metrics(batch72, cached)
            stored_metrics = _tensor_metrics(cproj, stored_projection)
            finite_differences = [
                _central_difference(
                    model64,
                    input_ids,
                    layer=layer,
                    query=query,
                    vector=vector,
                    epsilon=epsilon,
                )
                for epsilon in RICHARDSON_STEPS
            ]
            richardson_coarse = (
                4.0 * finite_differences[1] - finite_differences[0]
            ) / 3.0
            richardson_fine = (
                4.0 * finite_differences[2] - finite_differences[1]
            ) / 3.0
            richardson_metrics = _tensor_metrics(cproj, richardson_fine)
            convergence_metrics = _tensor_metrics(
                richardson_fine, richardson_coarse
            )
            witness_rows.append(
                {
                    "witness_id": witness_id,
                    "block_id": block_id,
                    "layer": layer,
                    "query_position": query,
                    "head": head,
                    "component_offset": component_offset,
                    "component_index": component_index,
                    "component_kind": record["component_kind"],
                    "expected_reverse_failure": witness[
                        "expected_reverse_failure"
                    ],
                    "fp64_site_relative_l2_error": site_metrics[
                        "relative_l2_error"
                    ],
                    "fp64_site_cosine": site_metrics["cosine"],
                    "fp64_batch1_vs_batch72_relative_l2_error": batch_metrics[
                        "relative_l2_error"
                    ],
                    "fp64_batch1_vs_batch72_cosine": batch_metrics["cosine"],
                    "fp64_fresh_vs_cached_relative_l2_error": cached_metrics[
                        "relative_l2_error"
                    ],
                    "fp64_fresh_vs_cached_cosine": cached_metrics["cosine"],
                    "fp64_jvp_vs_richardson_relative_l2_error": richardson_metrics[
                        "relative_l2_error"
                    ],
                    "fp64_jvp_vs_richardson_cosine": richardson_metrics[
                        "cosine"
                    ],
                    "fp64_richardson_convergence_relative_l2_error": convergence_metrics[
                        "relative_l2_error"
                    ],
                    "fp64_richardson_convergence_cosine": convergence_metrics[
                        "cosine"
                    ],
                    "fp64_jvp_vs_stored_reverse_relative_l2_error": stored_metrics[
                        "relative_l2_error"
                    ],
                    "fp64_jvp_vs_stored_reverse_cosine": stored_metrics["cosine"],
                }
            )
        adjoint_rows.extend(
            _adjoint_rows(
                model64,
                input_ids,
                layer=layer,
                query=query,
                vectors=selected_vectors,
                jvps=jvp_cproj,
                witness_id=witness_id,
                seed=ADJOINT_SEED + witness_index,
            )
        )
        fp64_cache[witness_id] = {
            "indices": indices,
            "cached_summed": cached64["central_summed"],
        }
        progress.append(
            {
                "precision": "float64",
                "witness_id": witness_id,
                "seconds": time.monotonic() - witness_started,
                "replay_sequence_relative_l2_error": replay_sequence_metrics[
                    "relative_l2_error"
                ],
                "replay_sum_relative_l2_error": replay_sum_metrics[
                    "relative_l2_error"
                ],
            }
        )
        _atomic_json(output_dir / "progress.json", progress)

    del model64
    torch.cuda.empty_cache()
    model32 = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cuda").eval()
    model32.requires_grad_(False)
    _validate_model(model32, torch.float32)

    for witness in WITNESSES:
        witness_started = time.monotonic()
        witness_id = str(witness["witness_id"])
        block_id = str(witness["block_id"])
        layer = int(witness["layer"])
        query = int(witness["query_position"])
        head = int(witness["head"])
        token_ids = source_config["blocks"][block_id]["token_ids"]
        input_ids = torch.tensor([token_ids], device="cuda", dtype=torch.long)
        records, all_vectors = _component_records(
            component_payloads[block_id],
            block_id=block_id,
            query=query,
            source_fingerprint=source_fingerprint,
            layer=layer,
        )
        indices = fp64_cache[witness_id]["indices"]
        path32, _, fingerprint32 = expected_jvp_hashes[
            ("float32", block_id, layer, query)
        ]
        cached32 = _checkpoint_payload(
            path32,
            precision="float32",
            block_id=block_id,
            layer=layer,
            query=query,
            analysis_fingerprint=fingerprint32,
            source_fingerprint=source_fingerprint,
            token_ids=token_ids,
        )
        stored_reverse = reverse_payloads[block_id]["jacobians"][layer][query]
        for component_offset, component_index in enumerate(indices):
            vector = all_vectors[component_index]
            ordinary = cached32["central_summed"][component_index]
            batch64 = _batch64_stitched_jvp(
                model32,
                input_ids,
                layer=layer,
                query=query,
                vector=vector,
            )
            stored_projection = vector @ stored_reverse.T
            ordinary_metrics = _tensor_metrics(ordinary, stored_projection)
            matched_metrics = _tensor_metrics(batch64, stored_projection)
            matching_row = next(
                row
                for row in witness_rows
                if row["witness_id"] == witness_id
                and row["component_offset"] == component_offset
            )
            matching_row.update(
                {
                    "fp32_cached_vs_stored_reverse_relative_l2_error": ordinary_metrics[
                        "relative_l2_error"
                    ],
                    "fp32_cached_vs_stored_reverse_cosine": ordinary_metrics[
                        "cosine"
                    ],
                    "fp32_batch64_stitched_vs_stored_relative_l2_error": matched_metrics[
                        "relative_l2_error"
                    ],
                    "fp32_batch64_stitched_vs_stored_cosine": matched_metrics[
                        "cosine"
                    ],
                    "fp32_batch_path_improvement_ratio": ordinary_metrics[
                        "relative_l2_error"
                    ]
                    / max(matched_metrics["relative_l2_error"], 1e-30),
                    "component_kind_confirmed": records[component_index][
                        "component_kind"
                    ],
                }
            )
        progress.append(
            {
                "precision": "float32",
                "witness_id": witness_id,
                "seconds": time.monotonic() - witness_started,
            }
        )
        _atomic_json(output_dir / "progress.json", progress)

    if len(witness_rows) != 12 or len(adjoint_rows) != 96:
        raise RuntimeError("sentinel output count changed")
    ln2_pre_hook_equivalence_observed = bool(
        max(row["fp64_site_relative_l2_error"] for row in witness_rows)
        <= FP64_SITE_MAX_RELATIVE_L2
        and min(row["fp64_site_cosine"] for row in witness_rows)
        >= FP64_MIN_COSINE
    )
    richardson_gate = bool(
        max(
            row["fp64_jvp_vs_richardson_relative_l2_error"]
            for row in witness_rows
        )
        <= FP64_RICHARDSON_MAX_RELATIVE_L2
        and max(
            row["fp64_richardson_convergence_relative_l2_error"]
            for row in witness_rows
        )
        <= FP64_RICHARDSON_CONVERGENCE_MAX_RELATIVE_L2
        and min(row["fp64_jvp_vs_richardson_cosine"] for row in witness_rows)
        >= FP64_MIN_COSINE
    )
    adjoint_gate = bool(
        max(row["normalized_error"] for row in adjoint_rows)
        <= FP64_ADJOINT_MAX_NORMALIZED_ERROR
    )
    batch_gate = bool(
        max(
            row["fp64_batch1_vs_batch72_relative_l2_error"]
            for row in witness_rows
        )
        <= FP64_BATCH_MAX_RELATIVE_L2
        and min(row["fp64_batch1_vs_batch72_cosine"] for row in witness_rows)
        >= FP64_MIN_COSINE
    )
    replay_gate = bool(
        max(
            row["fp64_fresh_vs_cached_relative_l2_error"]
            for row in witness_rows
        )
        <= FP64_REPLAY_MAX_RELATIVE_L2
    )
    witness_groups = {
        str(witness["witness_id"]): [
            row
            for row in witness_rows
            if row["witness_id"] == witness["witness_id"]
        ]
        for witness in WITNESSES
    }
    failure_reproduction = {
        witness_id: max(
            _group_median(rows, "fp32_cached_vs_stored_reverse_relative_l2_error"),
            _group_median(rows, "fp64_jvp_vs_stored_reverse_relative_l2_error"),
        )
        > STORED_REVERSE_FAILURE_THRESHOLD
        for witness_id, rows in witness_groups.items()
        if rows[0]["expected_reverse_failure"]
    }
    negative_control_pass = bool(
        max(
            _group_median(
                witness_groups["layer10_negative_control"],
                "fp32_cached_vs_stored_reverse_relative_l2_error",
            ),
            _group_median(
                witness_groups["layer10_negative_control"],
                "fp64_jvp_vs_stored_reverse_relative_l2_error",
            ),
        )
        <= STORED_REVERSE_FAILURE_THRESHOLD
    )
    sentinel_signature_gate = bool(
        all(failure_reproduction.values()) and negative_control_pass
    )
    independent_gate = bool(
        richardson_gate
        and adjoint_gate
        and batch_gate
        and replay_gate
        and sentinel_signature_gate
    )
    failed_rows = [
        row for row in witness_rows if row["expected_reverse_failure"]
    ]
    matched_batch_by_witness = {
        witness_id: {
            "median_relative_l2_error": _group_median(
                rows,
                "fp32_batch64_stitched_vs_stored_relative_l2_error",
            ),
            "median_improvement_ratio": _group_median(
                rows, "fp32_batch_path_improvement_ratio"
            ),
        }
        for witness_id, rows in witness_groups.items()
        if rows[0]["expected_reverse_failure"]
    }
    matched_batch_attribution = bool(
        all(
            values["median_relative_l2_error"]
            <= FP32_MATCHED_BATCH_MAX_RELATIVE_L2
            and values["median_improvement_ratio"]
            >= FP32_MATCHED_BATCH_MIN_IMPROVEMENT
            for values in matched_batch_by_witness.values()
        )
    )
    if independent_gate and matched_batch_attribution:
        diagnostic_outcome = LABEL_BATCH_PATH
        validity_passed = True
    elif independent_gate:
        diagnostic_outcome = LABEL_NUMERICAL
        validity_passed = True
    elif not (richardson_gate and adjoint_gate and replay_gate):
        diagnostic_outcome = LABEL_INVALID
        validity_passed = False
    else:
        diagnostic_outcome = LABEL_INCONCLUSIVE
        validity_passed = False
    adjudication_label = diagnostic_outcome if validity_passed else None

    witness_path = output_dir / "witness_metrics.csv"
    adjoint_path = output_dir / "adjoint_duality.csv"
    progress_path = output_dir / "progress.json"
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "manifest.json"
    _atomic_csv(witness_path, witness_rows)
    _atomic_csv(adjoint_path, adjoint_rows)
    torch.cuda.synchronize()
    summary = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "source_commits": {
            "analysis": analysis_source_commit,
            "source_experiment": source_experiment_commit,
            "all_layer_exact_jvp": all_layer_analysis_commit,
            "layer10_adjudication": layer10_analysis_commit,
        },
        "scope": (
            "Predeclared three-failure plus negative-control sentinel panel for "
            "the isolated stored reverse-J mismatch."
        ),
        "inherited_failure_signature": inherited_failure_signature,
        "inherited_passed_gate_signature": inherited_passed_gate_signature,
        "inherited_all_layer_validity_passed": all_layer_summary[
            "validity_passed"
        ],
        "inherited_all_layer_other_gates_passed": inherited_other_gates_pass,
        "gates": {
            "ln2_pre_hook_non_equivalence_diagnostic": {
                "applicable_to_validity": False,
                "equivalence_observed": ln2_pre_hook_equivalence_observed,
                "maximum_relative_l2_error": max(
                    row["fp64_site_relative_l2_error"] for row in witness_rows
                ),
                "minimum_cosine": min(
                    row["fp64_site_cosine"] for row in witness_rows
                ),
                "reason": (
                    "An ln_2 pre-hook perturbs only the LayerNorm/MLP branch; "
                    "the recorded resid_mid tensor also feeds the already-bound "
                    "identity residual branch."
                ),
            },
            "fp64_richardson": {
                "passed": richardson_gate,
                "maximum_jvp_relative_l2_error": max(
                    row["fp64_jvp_vs_richardson_relative_l2_error"]
                    for row in witness_rows
                ),
                "maximum_convergence_relative_l2_error": max(
                    row["fp64_richardson_convergence_relative_l2_error"]
                    for row in witness_rows
                ),
            },
            "fp64_adjoint_duality": {
                "passed": adjoint_gate,
                "projections": len(adjoint_rows),
                "maximum_normalized_error": max(
                    row["normalized_error"] for row in adjoint_rows
                ),
            },
            "fp64_batch_stability": {
                "passed": batch_gate,
                "maximum_relative_l2_error": max(
                    row["fp64_batch1_vs_batch72_relative_l2_error"]
                    for row in witness_rows
                ),
            },
            "checkpoint_replay": {
                "passed": replay_gate,
                "maximum_fp64_relative_l2_error": max(
                    row["fp64_fresh_vs_cached_relative_l2_error"]
                    for row in witness_rows
                ),
            },
            "sentinel_failure_signature": {
                "passed": sentinel_signature_gate,
                "failure_reproduction": failure_reproduction,
                "negative_control_passed": negative_control_pass,
            },
        },
        "fp32_matched_batch_attribution": {
            "passed": matched_batch_attribution,
            "by_witness": matched_batch_by_witness,
            "median_matched_batch_relative_l2_error": _group_median(
                failed_rows,
                "fp32_batch64_stitched_vs_stored_relative_l2_error",
            ),
            "median_improvement_ratio": _group_median(
                failed_rows, "fp32_batch_path_improvement_ratio"
            ),
        },
        "adjudication_label": adjudication_label,
        "diagnostic_outcome": diagnostic_outcome,
        "validity_passed": validity_passed,
        "interpretation_status": (
            INTERPRETABLE_STATUS if validity_passed else INVALID_STATUS
        ),
        "counts": {
            "witnesses": len(WITNESSES),
            "component_directions": len(witness_rows),
            "adjoint_projections": len(adjoint_rows),
        },
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device": torch.cuda.get_device_name(0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "artifacts": {
            "config": str(config_path),
            "witness_metrics": str(witness_path),
            "adjoint_duality": str(adjoint_path),
            "progress": str(progress_path),
            "summary": str(summary_path),
            "manifest": str(manifest_path),
        },
    }
    _atomic_json(summary_path, summary)
    outputs = {
        "config.json": config_path,
        "witness_metrics.csv": witness_path,
        "adjoint_duality.csv": adjoint_path,
        "progress.json": progress_path,
        "summary.json": summary_path,
    }
    manifest = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "source_commits": summary["source_commits"],
        "outputs_sha256": {
            name: _sha256(path) for name, path in outputs.items()
        },
        "input_artifact_sha256": input_artifact_sha256,
        "input_checkpoint_sha256": protocol["input_checkpoint_sha256"],
    }
    _atomic_json(manifest_path, manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-artifact-dir", type=Path, required=True)
    parser.add_argument("--all-layer-jvp-artifact-dir", type=Path, required=True)
    parser.add_argument("--layer10-jvp-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    parser.add_argument("--source-experiment-commit", required=True)
    parser.add_argument("--all-layer-analysis-commit", required=True)
    parser.add_argument("--layer10-analysis-commit", required=True)
    args = parser.parse_args()
    summary = run_experiment(
        source_artifact_dir=args.source_artifact_dir,
        all_layer_jvp_artifact_dir=args.all_layer_jvp_artifact_dir,
        layer10_jvp_artifact_dir=args.layer10_jvp_artifact_dir,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
        source_experiment_commit=args.source_experiment_commit,
        all_layer_analysis_commit=args.all_layer_analysis_commit,
        layer10_analysis_commit=args.layer10_analysis_commit,
    )
    return 0 if summary["validity_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
