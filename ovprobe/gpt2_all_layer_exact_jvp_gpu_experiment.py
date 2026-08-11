"""Acquire and validate exact causal derivatives for all target layers.

The layer-10 precision adjudication established that the failed epsilon gate
was caused by float32 finite-difference precision, while exact FP32 and FP64
JVPs agreed.  This experiment extends the same exact-JVP protocol to layers 2
and 6, reuses the hash-bound layer-10 JVPs, and requires cross-precision
probability-weighted stability for every block/layer/query/head stratum before
the derivative corpus can be used for the final causal vocabulary readout.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    _atomic_csv,
    _atomic_json,
)
from ovprobe.gpt2_jacobian_gpu_experiment import MODEL_ID, MODEL_REVISION
from ovprobe.gpt2_layer10_jvp_precision_gpu_experiment import (
    ANALYSIS_NAME as LAYER10_ANALYSIS_NAME,
    COMPONENT_KINDS,
    JVP_MAX_RELATIVE_L2,
    JVP_MIN_COSINE,
    PRECISIONS,
    _baseline_gate,
    _checkpoint,
    _checkpointed_jvp,
    _comparison_rows,
    _component_records,
    _gate_from_audits,
    _metadata,
    _reverse_gate,
    _run_jvp,
    _tensor_metrics,
    _validate_commit,
    _validate_model,
    _validated_derivative_sequence,
)
from ovprobe.gpt2_position_resolved_causal_logits_gpu_experiment import (
    D_MODEL,
    MAX_SEQ_LEN,
    N_COMPONENTS_PER_SITE,
    QUERY_POSITIONS,
    SOURCE_LAYERS,
)
from ovprobe.gpt2_probability_weighted_causal_logits_gpu_experiment import (
    PROBABILITY_ACCUMULATION_DTYPE,
    _epsilon_stratum_summary,
)


ANALYSIS_NAME = "gpt2-all-layer-exact-jvp-v1"
GENERATED_LAYERS = (2, 6)
EXPECTED_LAYER10_ADJUDICATION = (
    "FLOAT32_DERIVATIVE_NUMERICAL_PRECISION_DOMINANT"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _validate_hash_map(root: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"artifact hash mismatch: {path}")


def _all_layer_stability_strata(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
            f"layer_{layer}_query_{query}": (
                lambda row, l=layer, q=query: int(row["layer"]) == l
                and int(row["query_position"]) == q
            )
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
    return {
        name: _epsilon_stratum_summary(
            [row for row in rows if predicate(row)]
        )
        for name, predicate in predicates.items()
    }


def _layer10_jvp_path(
    root: Path, *, precision: str, block_id: str, query: int
) -> Path:
    return (
        root
        / "checkpoints"
        / "jvp"
        / precision
        / f"jvp_{block_id}_layer10_q{query}.pt"
    )


def _generated_jvp_path(
    root: Path,
    *,
    precision: str,
    block_id: str,
    layer: int,
    query: int,
) -> Path:
    return (
        root
        / "checkpoints"
        / "jvp"
        / precision
        / f"jvp_{block_id}_layer{layer}_q{query}.pt"
    )


def run_experiment(
    *,
    source_artifact_dir: Path,
    probability_artifact_dir: Path,
    layer10_jvp_artifact_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
    source_experiment_commit: str,
    layer10_analysis_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for commit in (
        analysis_source_commit,
        source_experiment_commit,
        layer10_analysis_commit,
    ):
        _validate_commit(commit)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()

    source_config_path = source_artifact_dir / "config.json"
    source_summary_path = source_artifact_dir / "summary.json"
    probability_config_path = probability_artifact_dir / "config.json"
    probability_summary_path = probability_artifact_dir / "summary.json"
    probability_manifest_path = probability_artifact_dir / "manifest.json"
    layer10_config_path = layer10_jvp_artifact_dir / "config.json"
    layer10_summary_path = layer10_jvp_artifact_dir / "summary.json"
    layer10_manifest_path = layer10_jvp_artifact_dir / "manifest.json"
    source_config = json.loads(source_config_path.read_text())
    source_summary = json.loads(source_summary_path.read_text())
    probability_config = json.loads(probability_config_path.read_text())
    probability_summary = json.loads(probability_summary_path.read_text())
    probability_manifest = json.loads(probability_manifest_path.read_text())
    layer10_config = json.loads(layer10_config_path.read_text())
    layer10_summary = json.loads(layer10_summary_path.read_text())
    layer10_manifest = json.loads(layer10_manifest_path.read_text())
    source_fingerprint = str(source_config["protocol_fingerprint"])
    probability_fingerprint = str(probability_config["analysis_fingerprint"])
    layer10_fingerprint = str(layer10_config["analysis_fingerprint"])

    if (
        source_summary.get("protocol_fingerprint") != source_fingerprint
        or not source_summary["oracle_gate"]["passed"]
        or probability_summary.get("analysis_fingerprint")
        != probability_fingerprint
        or probability_manifest.get("analysis_fingerprint")
        != probability_fingerprint
        or probability_config.get("source_protocol_fingerprint")
        != source_fingerprint
        or probability_config.get("source_experiment_commit")
        != source_experiment_commit
        or layer10_summary.get("analysis_fingerprint") != layer10_fingerprint
        or layer10_manifest.get("analysis_fingerprint") != layer10_fingerprint
        or layer10_config.get("analysis_source_commit")
        != layer10_analysis_commit
        or layer10_config.get("source_experiment_commit")
        != source_experiment_commit
        or layer10_config.get("source_protocol_fingerprint")
        != source_fingerprint
        or layer10_config.get("probability_analysis_fingerprint")
        != probability_fingerprint
        or layer10_summary.get("analysis_name") != LAYER10_ANALYSIS_NAME
        or not layer10_summary["validity_passed"]
        or layer10_summary.get("adjudication")
        != EXPECTED_LAYER10_ADJUDICATION
    ):
        raise RuntimeError("exact-JVP source artifact join or validity changed")
    _validate_hash_map(
        layer10_jvp_artifact_dir,
        layer10_manifest.get("outputs_sha256", {}),
    )
    _validate_hash_map(
        layer10_jvp_artifact_dir,
        layer10_manifest.get("generated_checkpoint_sha256", {}),
    )
    _validate_hash_map(
        probability_artifact_dir,
        probability_manifest.get("outputs_sha256", {}),
    )

    test_ids = [
        key for key, block in source_config["blocks"].items() if block["split"] == "test"
    ]
    if test_ids != [f"test_{index:02d}" for index in range(8)]:
        raise RuntimeError("test block order changed")
    if (
        tuple(source_config.get("source_layers", ())) != SOURCE_LAYERS
        or tuple(source_config.get("query_positions", ())) != QUERY_POSITIONS
        or source_config.get("all_heads") != list(range(12))
        or source_config.get("component_kinds") != list(COMPONENT_KINDS)
        or source_config.get("model_id") != MODEL_ID
        or source_config.get("model_revision") != MODEL_REVISION
    ):
        raise RuntimeError("source component/model protocol changed")

    source_checkpoints = source_artifact_dir / "checkpoints"
    component_paths = [
        source_checkpoints / "components" / f"{block_id}.pt" for block_id in test_ids
    ]
    jacobian_paths = [
        source_checkpoints / "jacobians" / f"{block_id}.pt" for block_id in test_ids
    ]
    if any(not path.is_file() for path in component_paths + jacobian_paths):
        raise RuntimeError("component/Jacobian checkpoint set is incomplete")
    component_hashes = {path.name: _sha256(path) for path in component_paths}
    jacobian_hashes = {path.name: _sha256(path) for path in jacobian_paths}
    layer10_input_hashes = layer10_manifest.get("input_checkpoint_sha256", {})
    if (
        layer10_input_hashes.get("components") != component_hashes
        or layer10_input_hashes.get("reverse_jacobians") != jacobian_hashes
    ):
        raise RuntimeError("layer-10 JVP source checkpoint join changed")

    canonical_baselines: dict[str, torch.Tensor] = {}
    probability_baseline_hashes: dict[str, str] = {}
    layer10_baselines: dict[str, dict[str, torch.Tensor]] = {
        precision: {} for precision in PRECISIONS
    }
    layer10_generated_hashes = layer10_manifest["generated_checkpoint_sha256"]
    for block_id in test_ids:
        name = f"{block_id}.pt"
        probability_path = (
            probability_artifact_dir / "checkpoints" / "baselines" / name
        )
        probability_expected = probability_manifest[
            "baseline_checkpoint_sha256"
        ][name]
        if _sha256(probability_path) != probability_expected:
            raise RuntimeError(f"canonical probability baseline changed: {name}")
        probability_payload = _checkpoint(probability_path)
        sequence = probability_payload["sequence"]
        if (
            probability_payload.get("analysis_fingerprint")
            != probability_fingerprint
            or sequence.shape != (MAX_SEQ_LEN, D_MODEL)
            or sequence.dtype != torch.float32
            or not bool(torch.isfinite(sequence).all())
        ):
            raise RuntimeError(f"invalid canonical probability baseline: {name}")
        canonical_baselines[block_id] = sequence
        probability_baseline_hashes[name] = probability_expected
        for precision in PRECISIONS:
            relative = f"checkpoints/baselines/{precision}/{name}"
            path = layer10_jvp_artifact_dir / relative
            if _sha256(path) != layer10_generated_hashes[relative]:
                raise RuntimeError(f"layer-10 precision baseline changed: {relative}")
            payload = _checkpoint(path)
            baseline = payload["sequence"]
            if (
                payload.get("analysis_fingerprint") != layer10_fingerprint
                or baseline.shape != (MAX_SEQ_LEN, D_MODEL)
                or baseline.dtype != getattr(torch, precision)
                or not bool(torch.isfinite(baseline).all())
            ):
                raise RuntimeError(f"invalid layer-10 baseline: {relative}")
            layer10_baselines[precision][block_id] = baseline

    layer10_jvp_hashes = {
        relative: expected
        for relative, expected in layer10_generated_hashes.items()
        if relative.startswith("checkpoints/jvp/")
    }
    protocol = {
        "analysis_name": ANALYSIS_NAME,
        "analysis_source_commit": analysis_source_commit,
        "analysis_source_sha256": _sha256(Path(__file__)),
        "source_experiment_commit": source_experiment_commit,
        "layer10_analysis_commit": layer10_analysis_commit,
        "source_protocol_fingerprint": source_fingerprint,
        "probability_analysis_fingerprint": probability_fingerprint,
        "layer10_analysis_fingerprint": layer10_fingerprint,
        "source_config_sha256": _sha256(source_config_path),
        "source_summary_sha256": _sha256(source_summary_path),
        "probability_config_sha256": _sha256(probability_config_path),
        "probability_summary_sha256": _sha256(probability_summary_path),
        "probability_manifest_sha256": _sha256(probability_manifest_path),
        "layer10_config_sha256": _sha256(layer10_config_path),
        "layer10_summary_sha256": _sha256(layer10_summary_path),
        "layer10_manifest_sha256": _sha256(layer10_manifest_path),
        "input_checkpoint_sha256": {
            "components": component_hashes,
            "reverse_jacobians": jacobian_hashes,
            "probability_v2_baselines": probability_baseline_hashes,
            "reused_layer10_jvps": layer10_jvp_hashes,
        },
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "layers": list(SOURCE_LAYERS),
        "generated_layers": list(GENERATED_LAYERS),
        "reused_layers": [10],
        "queries": list(QUERY_POSITIONS),
        "heads": list(range(12)),
        "component_kinds": list(COMPONENT_KINDS),
        "precisions": list(PRECISIONS),
        "jvp_batch": "[V,-V] with scalar alpha=0 and tangent=1",
        "precision_stability_readout": (
            "Canonical v2 float32 probabilities with tied weights exactly promoted "
            "to float64; all probability reductions remain float64."
        ),
        "validity_thresholds": {
            "jvp_min_cosine": JVP_MIN_COSINE,
            "jvp_max_relative_l2": JVP_MAX_RELATIVE_L2,
            "inherited_probability_stability": layer10_config[
                "validity_thresholds"
            ],
        },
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
            raise RuntimeError("existing output uses a different exact-JVP protocol")
    _atomic_json(config_path, config)

    component_payloads = {
        block_id: _checkpoint(path)
        for block_id, path in zip(test_ids, component_paths, strict=True)
    }
    jacobian_payloads = {
        block_id: _checkpoint(path)
        for block_id, path in zip(test_ids, jacobian_paths, strict=True)
    }
    jvp_audit_rows = _read_csv(
        layer10_jvp_artifact_dir / "jvp_call_audit.csv"
    )
    reverse_rows = _read_csv(
        layer10_jvp_artifact_dir / "reverse_jacobian_audit.csv"
    )
    sequence_sum_rows = _read_csv(
        layer10_jvp_artifact_dir / "sequence_sum_audit.csv"
    )
    baseline_audit_rows = _read_csv(
        layer10_jvp_artifact_dir / "baseline_precision_audit.csv"
    )
    progress: list[dict[str, Any]] = []
    unembeddings: dict[str, torch.Tensor] = {}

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
            baseline = layer10_baselines[precision][block_id]
            component_payload = component_payloads[block_id]
            jacobian_payload = jacobian_payloads[block_id]
            if (
                jacobian_payload.get("call_id")
                != f"suffix_local_jacobian_{block_id}"
                or jacobian_payload.get("protocol_fingerprint")
                != source_fingerprint
            ):
                raise RuntimeError(f"reverse Jacobian identity mismatch: {block_id}")
            for layer in GENERATED_LAYERS:
                for query in QUERY_POSITIONS:
                    records, vectors = _component_records(
                        component_payload,
                        block_id=block_id,
                        query=query,
                        source_fingerprint=source_fingerprint,
                        layer=layer,
                    )
                    reverse_jacobian = jacobian_payload["jacobians"][layer][query]
                    jvp, _, reverse_audits, sum_audits, runtime = _checkpointed_jvp(
                        path=_generated_jvp_path(
                            output_dir,
                            precision=precision,
                            block_id=block_id,
                            layer=layer,
                            query=query,
                        ),
                        block_id=block_id,
                        query=query,
                        precision=precision,
                        analysis_fingerprint=analysis_fingerprint,
                        source_fingerprint=source_fingerprint,
                        input_ids=input_ids,
                        baseline=baseline,
                        vectors=vectors,
                        reverse_jacobian=reverse_jacobian.to(dtype),
                        compute=lambda model=model, ids=input_ids, q=query, v=vectors, l=layer: _run_jvp(
                            model, ids, query=q, vectors=v, layer=l
                        ),
                        layer=layer,
                    )
                    del jvp
                    metadata = {
                        "precision": precision,
                        "block_id": block_id,
                        "layer": layer,
                        "query_position": query,
                    }
                    jvp_audit_rows.append({**metadata, **runtime})
                    for record, row in zip(records, reverse_audits, strict=True):
                        reverse_rows.append({**metadata, **_metadata(record), **row})
                    for record, row in zip(records, sum_audits, strict=True):
                        sequence_sum_rows.append(
                            {**metadata, **_metadata(record), **row}
                        )
                    progress.append({"call_type": "jvp", **metadata, **runtime})
                    _atomic_json(output_dir / "progress.json", progress)
        del model
        torch.cuda.empty_cache()

    if not torch.equal(
        unembeddings["float64"], unembeddings["float32"].double()
    ):
        raise RuntimeError("float32/float64 tied unembedding values diverged")

    precision_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    for block_id in test_ids:
        probability_baseline = canonical_baselines[block_id].to("cuda")
        unembedding32 = unembeddings["float32"].to("cuda")
        unembedding64 = unembeddings["float64"].to("cuda")
        probabilities = torch.softmax(
            (probability_baseline @ unembedding32.T).to(
                PROBABILITY_ACCUMULATION_DTYPE
            ),
            dim=1,
        )
        component_payload = component_payloads[block_id]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records, _ = _component_records(
                    component_payload,
                    block_id=block_id,
                    query=query,
                    source_fingerprint=source_fingerprint,
                    layer=layer,
                )
                derivatives: dict[str, torch.Tensor] = {}
                for precision in PRECISIONS:
                    if layer == 10:
                        path = _layer10_jvp_path(
                            layer10_jvp_artifact_dir,
                            precision=precision,
                            block_id=block_id,
                            query=query,
                        )
                        fingerprint = layer10_fingerprint
                    else:
                        path = _generated_jvp_path(
                            output_dir,
                            precision=precision,
                            block_id=block_id,
                            layer=layer,
                            query=query,
                        )
                        fingerprint = analysis_fingerprint
                    derivatives[precision] = _validated_derivative_sequence(
                        path,
                        call_id=(
                            f"exact_jvp_{precision}_{block_id}_layer{layer}_q{query}"
                        ),
                        analysis_fingerprint=fingerprint,
                        source_fingerprint=source_fingerprint,
                        query=query,
                        dtype=getattr(torch, precision),
                    )
                rows, identities = _comparison_rows(
                    comparison="exact_jvp_fp32_vs_fp64",
                    left_derivative=derivatives["float32"],
                    right_derivative=derivatives["float64"],
                    probabilities=probabilities[query:],
                    unembedding=unembedding64,
                    records=records,
                    block_id=block_id,
                    query=query,
                    layer=layer,
                )
                precision_rows.extend(rows)
                identity_rows.extend(identities)

    expected_rows = 8 * len(SOURCE_LAYERS) * N_COMPONENTS_PER_SITE * sum(
        MAX_SEQ_LEN - query for query in QUERY_POSITIONS
    )
    if len(precision_rows) != expected_rows:
        raise RuntimeError("exact-JVP precision row count changed")
    strata = _all_layer_stability_strata(precision_rows)
    precision_gate = {
        "passed": all(value["passed"] for value in strata.values()),
        "all_heads": True,
        "failed_strata": [
            name for name, value in strata.items() if not value["passed"]
        ],
        "strata": strata,
        "thresholds": layer10_config["validity_thresholds"],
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
    identity_gate = {
        "passed": bool(
            max(
                float(row["max_absolute_probability_sum_error"])
                for row in identity_rows
            )
            <= 2e-6
            and max(
                float(row["max_relative_probability_flow_sum_error"])
                for row in identity_rows
            )
            <= 1e-5
        ),
        "audits": len(identity_rows),
        "max_absolute_probability_sum_error": max(
            float(row["max_absolute_probability_sum_error"])
            for row in identity_rows
        ),
        "max_relative_probability_flow_sum_error": max(
            float(row["max_relative_probability_flow_sum_error"])
            for row in identity_rows
        ),
    }
    validity_passed = bool(
        all(gate["passed"] for gate in jvp_gates.values())
        and reverse_gates["float32"]["passed"]
        and baseline_gates["float32"]["passed"]
        and precision_gate["passed"]
        and identity_gate["passed"]
    )

    progress_path = output_dir / "progress.json"
    jvp_audit_path = output_dir / "jvp_call_audit.csv"
    reverse_path = output_dir / "reverse_jacobian_audit.csv"
    sequence_sum_path = output_dir / "sequence_sum_audit.csv"
    baseline_path = output_dir / "baseline_precision_audit.csv"
    precision_path = output_dir / "exact_jvp_precision_stability.csv"
    identity_path = output_dir / "probability_identity_audit.csv"
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "manifest.json"
    _atomic_csv(jvp_audit_path, jvp_audit_rows)
    _atomic_csv(reverse_path, reverse_rows)
    _atomic_csv(sequence_sum_path, sequence_sum_rows)
    _atomic_csv(baseline_path, baseline_audit_rows)
    _atomic_csv(precision_path, precision_rows)
    _atomic_csv(identity_path, identity_rows)

    torch.cuda.synchronize()
    summary = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "source_commits": {
            "analysis": analysis_source_commit,
            "source_experiment": source_experiment_commit,
            "layer10_adjudication": layer10_analysis_commit,
        },
        "scope": (
            "Exact forward-mode causal derivatives for all 8 blocks, layers 2/6/10, "
            "queries 31/47, 12 heads, and three canonical component kinds."
        ),
        "counts": {
            "blocks": len(test_ids),
            "layers": len(SOURCE_LAYERS),
            "queries": len(QUERY_POSITIONS),
            "component_cases": 8
            * len(SOURCE_LAYERS)
            * len(QUERY_POSITIONS)
            * N_COMPONENTS_PER_SITE,
            "new_jvp_calls": 2
            * len(GENERATED_LAYERS)
            * len(test_ids)
            * len(QUERY_POSITIONS),
            "reused_layer10_jvp_calls": 2 * len(test_ids) * len(QUERY_POSITIONS),
            "exact_jvp_precision_rows": len(precision_rows),
            "reverse_jacobian_comparisons": len(reverse_rows),
            "sequence_sum_comparisons": len(sequence_sum_rows),
            "probability_identity_audits": len(identity_rows),
        },
        "jvp_integrity_gates": jvp_gates,
        "reverse_jacobian_gates": reverse_gates,
        "sequence_sum_reduction_audits": sequence_sum_audits,
        "baseline_precision_gates": baseline_gates,
        "exact_jvp_cross_precision_gate": precision_gate,
        "probability_identity_gate": identity_gate,
        "validity_passed": validity_passed,
        "interpretation_status": (
            "INTERPRETABLE_EXACT_DERIVATIVES"
            if validity_passed
            else "INVALID_OR_INCONCLUSIVE"
        ),
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        },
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
            "baseline_precision_audit": str(baseline_path),
            "exact_jvp_precision_stability": str(precision_path),
            "probability_identity_audit": str(identity_path),
            "summary": str(summary_path),
            "manifest": str(manifest_path),
            "generated_jvp_checkpoints": str(output_dir / "checkpoints" / "jvp"),
            "reused_layer10_jvp_artifact": str(layer10_jvp_artifact_dir),
        },
    }
    _atomic_json(summary_path, summary)
    outputs = {
        "config.json": config_path,
        "progress.json": progress_path,
        "jvp_call_audit.csv": jvp_audit_path,
        "reverse_jacobian_audit.csv": reverse_path,
        "sequence_sum_audit.csv": sequence_sum_path,
        "baseline_precision_audit.csv": baseline_path,
        "exact_jvp_precision_stability.csv": precision_path,
        "probability_identity_audit.csv": identity_path,
        "summary.json": summary_path,
    }
    generated = sorted((output_dir / "checkpoints" / "jvp").rglob("*.pt"))
    manifest = {
        "schema_version": 1,
        "analysis_fingerprint": analysis_fingerprint,
        "input_checkpoint_sha256": protocol["input_checkpoint_sha256"],
        "outputs_sha256": {name: _sha256(path) for name, path in outputs.items()},
        "generated_checkpoint_sha256": {
            str(path.relative_to(output_dir)): _sha256(path) for path in generated
        },
    }
    _atomic_json(manifest_path, manifest)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-artifact-dir", type=Path, required=True)
    parser.add_argument("--probability-artifact-dir", type=Path, required=True)
    parser.add_argument("--layer10-jvp-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    parser.add_argument("--source-experiment-commit", required=True)
    parser.add_argument("--layer10-analysis-commit", required=True)
    args = parser.parse_args()
    cache_value = os.environ.get("HF_HUB_CACHE")
    cache_dir = args.cache_dir or (
        Path(cache_value)
        if cache_value
        else Path.home() / ".cache" / "huggingface" / "hub"
    )
    summary = run_experiment(
        source_artifact_dir=args.source_artifact_dir,
        probability_artifact_dir=args.probability_artifact_dir,
        layer10_jvp_artifact_dir=args.layer10_jvp_artifact_dir,
        output_dir=args.output_dir,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
        source_experiment_commit=args.source_experiment_commit,
        layer10_analysis_commit=args.layer10_analysis_commit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if summary["validity_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
