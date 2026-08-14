"""Fit and validate a leakage-safe Fisher scalar for the GPT-2 L10 OV program.

This is a development-only proxy experiment.  It consumes the SHA-pinned
``fit`` and ``selection`` artifacts produced by the frozen context-program fit,
and it has no code path for the causal-development, untouched-final, or
technical-reserve partitions.

The information boundary is deliberately staged:

1. Replay the executable program on *allowed pre-OV features only*, lift its
   twenty raw-unembedding coordinates, and globally freeze all fit/selection
   residual predictions.
2. Open only fit targets, calculate exact FP64 direct-query JVPs, and fit once
   a global scalar and twelve nonnegative per-head scalars.
3. Hash-freeze those scalars before opening any selection target, then evaluate
   the exact-JVP categorical-Fisher proxy on all 64 selection blocks.

For head ``h`` the primary calibration is

    s_h = clip(sum_b (sum_q z(e) dot z(r)) / F_b
               / sum_b (sum_q ||z(r)||^2) / F_b, 0, 2),

where ``F_b`` is total Fisher target energy in block ``b``, ``e`` is the
natural QK-argmax edge write, ``r`` is the frozen program
reconstruction, and ``z`` is the direct-query exact JVP followed by the
categorical-Fisher geometry at the natural output distribution.  This runner
does not perform finite interventions and never opens the final split.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ovprobe import gpt2_l10_context_program_causal_gpu_experiment as base
from ovprobe.gpt2_l10_context_program import (
    D_MODEL,
    FEATURE_NAMES,
    MAX_BASIS_CONDITION,
    MAX_Q_ORTHOGONALITY_ERROR,
    MAX_SELECTED_VALUE_RELATIVE_ERROR,
    MAX_SEQ_LEN,
    MIXED_SUPPORT_RULE,
    N_HEADS,
    RANK_RELATIVE_TOLERANCE,
    SUPPORT_MODES,
    TOP_K,
    ContextProgramValidityError,
    lift_sparse_targets,
)


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-program-fisher-scalar-calibration-v1"
PHASE = "development_fit_selection_proxy"
MODEL_ID = base.MODEL_ID
MODEL_REVISION = base.MODEL_REVISION
TARGET_LAYER = base.TARGET_LAYER
QUERY_POSITIONS = base.QUERY_POSITIONS
VOCAB_SIZE = base.VOCAB_SIZE
BASIS_NAME = base.BASIS_NAME
EXPECTED_SOFTWARE = base.EXPECTED_SOFTWARE
EXPECTED_MODEL_ASSETS = base.EXPECTED_MODEL_ASSETS
EXPECTED_ROLE_COUNTS = base.EXPECTED_ROLE_COUNTS
EXPECTED_ORDERED_TOKEN_WINDOW_HASH = base.EXPECTED_ORDERED_TOKEN_WINDOW_HASH
EXPECTED_PARTITION_HASHES = base.EXPECTED_PARTITION_HASHES
EXPECTED_SELECTION_FINGERPRINT = base.EXPECTED_SELECTION_FINGERPRINT

FIT_ROLE = "fit"
SELECTION_ROLE = "selection"
AUTHORIZED_ROLES = (FIT_ROLE, SELECTION_ROLE)
FORBIDDEN_ROLES = ("causal_development", "untouched_final", "technical_reserve")
EXPECTED_BLOCKS = {FIT_ROLE: 512, SELECTION_ROLE: 64}
SCALE_MIN = 0.0
SCALE_MAX = 2.0
PRIMARY_PROGRAM = "per_head_scalar"
PROGRAMS = (
    "unscaled",
    "global_scalar",
    PRIMARY_PROGRAM,
    "cyclic_head_scalar",
    "zero",
    "per_case_nonnegative_oracle",
    "residual_l2_head_scalar",
)
MIN_PRIMARY_GAIN = 0.01
MIN_ONE_SIDED_LOWER = 0.0
MIN_ABSOLUTE_RECOVERY = 0.0
MIN_FINITE_ENERGY = 1e-24
MAX_JVP_SIGN_RELATIVE_ERROR = 1e-9
MIN_JVP_SIGN_COSINE = 0.9999999999
MAX_JVP_PRIMAL_RELATIVE_ERROR = 1e-9
MIN_JVP_PRIMAL_COSINE = 0.9999999999


class FisherCalibrationValidityFailure(RuntimeError):
    """A provenance, leakage, numerical, or frozen-selection gate failed."""


class TechnicalGpuFailure(RuntimeError):
    """A CUDA or runtime failure that does not constitute a scientific result."""


def _source_hashes(analysis_source_commit: str) -> dict[str, str]:
    base._validate_commit(analysis_source_commit)
    root = Path(__file__).resolve().parent.parent
    if root != Path.cwd().resolve() or root.name != analysis_source_commit:
        raise FisherCalibrationValidityFailure(
            "executed source must be a commit-named immutable snapshot"
        )
    paths = (
        "ovprobe/gpt2_l10_context_program_fisher_calibration_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program_causal_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program.py",
        "ovprobe/gpt2_ov.py",
        "code/prepare_gpt2_l10_context_program_corpus.py",
    )
    result: dict[str, str] = {}
    for relative in paths:
        path = root / relative
        if not path.is_file():
            raise FisherCalibrationValidityFailure(f"missing source input: {path}")
        result[f"source/{relative}"] = base._sha256(path)
    return result


def _validate_protocol_and_corpus(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    source_hashes: dict[str, str],
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, tuple[str, ...]],
    int,
    int,
]:
    protocol = base._read_json(protocol_path)
    corpus = base._read_json(corpus_path)
    base._validate_selection_fingerprint(corpus)
    if (
        protocol.get("schema_version") != SCHEMA_VERSION
        or protocol.get("analysis_name") != ANALYSIS_NAME
        or protocol.get("phase") != PHASE
        or protocol.get("executed_source_sha256") != source_hashes
    ):
        raise FisherCalibrationValidityFailure("calibration protocol identity changed")
    observed_software = {
        package: importlib.metadata.version(package) for package in EXPECTED_SOFTWARE
    }
    if protocol.get("software") != EXPECTED_SOFTWARE or observed_software != EXPECTED_SOFTWARE:
        raise FisherCalibrationValidityFailure(
            f"software environment changed: {observed_software}"
        )
    model = protocol.get("model", {})
    if (
        model.get("id") != MODEL_ID
        or model.get("revision") != MODEL_REVISION
        or model.get("layer") != TARGET_LAYER
        or tuple(model.get("queries", ())) != QUERY_POSITIONS
        or model.get("asset_sha256") != EXPECTED_MODEL_ASSETS
    ):
        raise FisherCalibrationValidityFailure("model protocol changed")
    calibration = protocol.get("calibration", {})
    expected_calibration = {
        "fit_role": FIT_ROLE,
        "selection_role": SELECTION_ROLE,
        "proxy": "exact_fp64_direct_query_categorical_fisher",
        "formula": "clip(sum_b(sum_q_dot_bqh/F_b)/sum_b(sum_q_pred_energy_bqh/F_b),0,2)",
        "scale_clip": [SCALE_MIN, SCALE_MAX],
        "programs": list(PROGRAMS),
        "primary_program": PRIMARY_PROGRAM,
        "prediction_basis": BASIS_NAME,
        "prediction_decoder": "fp64_thin_qr_minimum_norm",
        "fit_weighting": "equal_block_mean_recovery",
        "probability_source": "fresh_pinned_fp32_natural_final_hidden_promoted_before_fp64_unembedding",
    }
    if calibration != expected_calibration:
        raise FisherCalibrationValidityFailure("calibration definition changed")
    expected_jvp_gates = {
        "maximum_primal_relative_l2_error": MAX_JVP_PRIMAL_RELATIVE_ERROR,
        "maximum_signed_relative_l2_error": MAX_JVP_SIGN_RELATIVE_ERROR,
        "minimum_primal_cosine": MIN_JVP_PRIMAL_COSINE,
        "minimum_signed_cosine": MIN_JVP_SIGN_COSINE,
        "require_all_cases_finite": True,
        "tf32_allowed": False,
        "unembedding_fp32_cast64_must_equal_fp64_load": True,
    }
    if protocol.get("jvp", {}).get("numerical_gates") != expected_jvp_gates:
        raise FisherCalibrationValidityFailure("JVP numerical gates changed")
    gate = protocol.get("selection_gate", {})
    expected_gate = {
        "minimum_mean_paired_gain_over_unscaled": MIN_PRIMARY_GAIN,
        "minimum_one_sided_95pct_bootstrap_lower": MIN_ONE_SIDED_LOWER,
        "minimum_absolute_mean_recovery": MIN_ABSOLUTE_RECOVERY,
        "resampling_unit": "block",
    }
    if gate != expected_gate:
        raise FisherCalibrationValidityFailure("selection gate changed")
    bootstrap = protocol.get("bootstrap", {})
    if set(bootstrap) != {"draws", "seed"}:
        raise FisherCalibrationValidityFailure("bootstrap must pin draws and seed")
    draws, seed = int(bootstrap["draws"]), int(bootstrap["seed"])
    if not 1_000 <= draws <= 100_000 or seed < 0:
        raise FisherCalibrationValidityFailure("invalid bootstrap configuration")

    corpus_spec = protocol.get("corpus", {})
    if (
        corpus_spec.get("manifest_sha256") != base._sha256(corpus_path)
        or corpus_spec.get("schema_version") != SCHEMA_VERSION
        or corpus_spec.get("protocol_name") != base.CORPUS_PROTOCOL_NAME
        or corpus_spec.get("authorized_roles") != list(AUTHORIZED_ROLES)
        or corpus_spec.get("forbidden_roles") != list(FORBIDDEN_ROLES)
        or corpus_spec.get("role_counts") != EXPECTED_ROLE_COUNTS
        or corpus_spec.get("ordered_token_window_hash_sha256")
        != EXPECTED_ORDERED_TOKEN_WINDOW_HASH
        or corpus_spec.get("partition_ordered_token_window_hash_sha256")
        != EXPECTED_PARTITION_HASHES
        or corpus_spec.get("selection_fingerprint")
        != EXPECTED_SELECTION_FINGERPRINT
    ):
        raise FisherCalibrationValidityFailure("protocol/corpus binding changed")
    if (
        corpus.get("schema_version") != SCHEMA_VERSION
        or corpus.get("protocol_name") != base.CORPUS_PROTOCOL_NAME
        or corpus.get("ordered_token_window_hash_sha256")
        != EXPECTED_ORDERED_TOKEN_WINDOW_HASH
        or corpus.get("partition_ordered_token_window_hash_sha256")
        != EXPECTED_PARTITION_HASHES
        or corpus.get("selection_fingerprint") != EXPECTED_SELECTION_FINGERPRINT
    ):
        raise FisherCalibrationValidityFailure("corpus identity changed")
    expected_raw_hash = corpus.get("dataset", {}).get("source_file_sha256")
    if (
        not isinstance(expected_raw_hash, str)
        or corpus_spec.get("raw_corpus_sha256") != expected_raw_hash
        or base._sha256(raw_corpus_path) != expected_raw_hash
    ):
        raise FisherCalibrationValidityFailure("raw corpus SHA-256 changed")

    blocks = corpus.get("blocks")
    if not isinstance(blocks, list):
        raise FisherCalibrationValidityFailure("corpus blocks must be a list")
    counts: dict[str, int] = defaultdict(int)
    selected: dict[str, dict[str, dict[str, Any]]] = {
        role: {} for role in AUTHORIZED_ROLES
    }
    order: dict[str, list[str]] = {role: [] for role in AUTHORIZED_ROLES}
    all_ids: set[str] = set()
    selected_token_hashes: set[str] = set()
    for raw in blocks:
        if not isinstance(raw, dict):
            raise FisherCalibrationValidityFailure("malformed corpus block")
        role, block_id = str(raw.get("role")), str(raw.get("block_id"))
        if (
            role not in EXPECTED_ROLE_COUNTS
            or block_id in all_ids
            or not block_id.startswith(role + "_")
        ):
            raise FisherCalibrationValidityFailure("invalid corpus block identity")
        all_ids.add(block_id)
        counts[role] += 1
        # Forbidden-role token payloads are never selected or inspected below.
        if role not in AUTHORIZED_ROLES:
            continue
        token_ids = [int(value) for value in raw.get("token_ids", ())]
        token_hash = base._token_ids_sha256(token_ids)
        if (
            len(token_ids) != MAX_SEQ_LEN
            or raw.get("token_ids_sha256") != token_hash
            or token_hash in selected_token_hashes
            or int(raw.get("role_index", -1)) != len(order[role])
        ):
            raise FisherCalibrationValidityFailure(f"invalid selected block: {block_id}")
        selected_token_hashes.add(token_hash)
        selected[role][block_id] = raw
        order[role].append(block_id)
    if dict(counts) != EXPECTED_ROLE_COUNTS or any(
        len(order[role]) != EXPECTED_BLOCKS[role] for role in AUTHORIZED_ROLES
    ):
        raise FisherCalibrationValidityFailure("corpus role inventory changed")
    return (
        protocol,
        selected,
        {role: tuple(values) for role, values in order.items()},
        draws,
        seed,
    )


def _validate_upstream_fit_artifacts(
    *,
    artifact_dir: Path,
    manifest_path: Path,
    expected_manifest_sha: str,
    block_order: dict[str, tuple[str, ...]],
    hash_targets: bool,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    root = artifact_dir.resolve()
    if manifest_path.resolve() != root / "manifest.json":
        raise FisherCalibrationValidityFailure("fit artifact root/manifest mismatch")
    if base._sha256(manifest_path) != expected_manifest_sha:
        raise FisherCalibrationValidityFailure("upstream fit manifest SHA changed")
    manifest = base._read_json(manifest_path)
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("analysis_name") != base.FIT_ANALYSIS_NAME
        or manifest.get("scientific_endpoint") != base.FIT_ENDPOINT
        or manifest.get("forbidden_roles_opened") != []
    ):
        raise FisherCalibrationValidityFailure("upstream fit manifest identity changed")
    expected_relatives = {
        kind: {
            f"artifacts/{kind}/{block_id}.pt"
            for role in AUTHORIZED_ROLES
            for block_id in block_order[role]
        }
        for kind in ("allowed", "targets")
    }
    allowed_hashes = manifest.get("allowed_artifact_sha256")
    target_hashes = manifest.get("target_artifact_sha256")
    if (
        not isinstance(allowed_hashes, dict)
        or set(allowed_hashes) != expected_relatives["allowed"]
        or not isinstance(target_hashes, dict)
        or set(target_hashes) != expected_relatives["targets"]
    ):
        raise FisherCalibrationValidityFailure("upstream artifact manifest inventory changed")
    observed_allowed = {
        str(path.relative_to(root))
        for path in (root / "artifacts" / "allowed").glob("*.pt")
    }
    observed_targets = {
        str(path.relative_to(root))
        for path in (root / "artifacts" / "targets").glob("*.pt")
    }
    if observed_allowed != expected_relatives["allowed"] or observed_targets != expected_relatives["targets"]:
        raise FisherCalibrationValidityFailure("upstream on-disk artifact inventory changed")
    for relative, expected in allowed_hashes.items():
        if base._sha256(root / relative) != expected:
            raise FisherCalibrationValidityFailure(f"allowed artifact changed: {relative}")
    if hash_targets:
        for relative, expected in target_hashes.items():
            if base._sha256(root / relative) != expected:
                raise FisherCalibrationValidityFailure(f"target artifact changed: {relative}")
    return manifest, dict(allowed_hashes), dict(target_hashes)


def _load_jvp_model(cache_dir: Path, local_files_only: bool) -> nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float64,
        attn_implementation="eager",
    ).to("cuda").eval()
    model.requires_grad_(False)
    if (
        type(model).__name__ != "GPT2LMHeadModel"
        or model.config.n_layer != 12
        or model.config.n_head != N_HEADS
        or model.config.n_embd != D_MODEL
        or model.lm_head.weight.dtype != torch.float64
        or model.lm_head.bias is not None
        or model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr()
    ):
        raise FisherCalibrationValidityFailure("requires pinned FP64 tied-unembedding GPT-2")
    return model


def _load_probability_model(cache_dir: Path, local_files_only: bool) -> nn.Module:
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
        or model.lm_head.weight.dtype != torch.float32
        or model.lm_head.bias is not None
        or model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr()
    ):
        raise FisherCalibrationValidityFailure("requires pinned FP32 tied-unembedding GPT-2")
    return model


def _baseline_checkpoint(
    *,
    model: nn.Module,
    input_ids: torch.Tensor,
    block_id: str,
    role: str,
    analysis_fingerprint: str,
    output_path: Path,
) -> dict[str, Any]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        with torch.no_grad():
            hidden = model.transformer(
                input_ids=input_ids,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            ).last_hidden_state[0, list(QUERY_POSITIONS)].detach().cpu()
        torch.cuda.synchronize()
    except RuntimeError as error:
        if "CUDA" in str(error) or "cuda" in str(error) or "out of memory" in str(error).lower():
            raise TechnicalGpuFailure(str(error)) from error
        raise
    if (
        hidden.shape != (len(QUERY_POSITIONS), D_MODEL)
        or hidden.dtype != torch.float32
        or not bool(torch.isfinite(hidden).all())
    ):
        raise FisherCalibrationValidityFailure("invalid FP32 natural baseline")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "fresh_fp32_natural_final_hidden",
        "analysis_fingerprint": analysis_fingerprint,
        "block_id": block_id,
        "role": role,
        "input_ids_sha256": base._token_ids_sha256(
            input_ids[0].detach().cpu().tolist()
        ),
        "query_positions": list(QUERY_POSITIONS),
        "hidden": hidden,
        "hidden_sha256": base._tensor_sha256(hidden),
        "runtime_seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }
    base._atomic_torch(output_path, payload)
    return payload


def _load_baseline_checkpoint(
    path: Path,
    *,
    expected_sha: str,
    block_id: str,
    role: str,
    analysis_fingerprint: str,
    input_ids_sha256: str,
) -> dict[str, Any]:
    if base._sha256(path) != expected_sha:
        raise FisherCalibrationValidityFailure(f"baseline checkpoint changed: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    hidden = payload.get("hidden")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("artifact_kind") != "fresh_fp32_natural_final_hidden"
        or payload.get("analysis_fingerprint") != analysis_fingerprint
        or payload.get("block_id") != block_id
        or payload.get("role") != role
        or payload.get("input_ids_sha256") != input_ids_sha256
        or payload.get("query_positions") != list(QUERY_POSITIONS)
        or not torch.is_tensor(hidden)
        or hidden.shape != (len(QUERY_POSITIONS), D_MODEL)
        or hidden.dtype != torch.float32
        or not bool(torch.isfinite(hidden).all())
        or base._tensor_sha256(hidden) != payload.get("hidden_sha256")
    ):
        raise FisherCalibrationValidityFailure(f"invalid baseline checkpoint: {path}")
    return payload


def _feature_rows(tensor: torch.Tensor) -> tuple[Mapping[str, float], ...]:
    if tensor.shape != (TOP_K, len(FEATURE_NAMES)) or tensor.dtype != torch.float64:
        raise FisherCalibrationValidityFailure("malformed upstream feature rows")
    return tuple(
        MappingProxyType(
            {name: float(value) for name, value in zip(FEATURE_NAMES, row, strict=True)}
        )
        for row in tensor.tolist()
    )


def _prediction_checkpoint(
    *,
    upstream_root: Path,
    block: dict[str, Any],
    role: str,
    allowed_sha: str,
    program: Any,
    program_metadata: dict[str, Any],
    unembedding: torch.Tensor,
    output_path: Path,
    analysis_fingerprint: str,
) -> dict[str, Any]:
    allowed_path = upstream_root / "artifacts" / "allowed" / f"{block['block_id']}.pt"
    if base._sha256(allowed_path) != allowed_sha:
        raise FisherCalibrationValidityFailure("allowed artifact changed before replay")
    payload = torch.load(allowed_path, map_location="cpu", weights_only=True)
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("artifact_kind") != "allowed_preov_features"
        or payload.get("analysis_name") != base.FIT_ANALYSIS_NAME
        or payload.get("block_id") != block["block_id"]
        or payload.get("role") != role
        or payload.get("token_ids_sha256") != block["token_ids_sha256"]
        or tuple(payload.get("feature_names", ())) != FEATURE_NAMES
        or tuple(payload.get("support_names", ())) != SUPPORT_MODES
    ):
        raise FisherCalibrationValidityFailure("allowed artifact identity changed")
    cases = payload.get("cases")
    expected_order = [(query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)]
    if not isinstance(cases, list) or [
        (case.get("query_position"), case.get("head")) for case in cases
    ] != expected_order:
        raise FisherCalibrationValidityFailure("allowed case order changed")
    reconstructions: list[torch.Tensor] = []
    audit_rows: list[dict[str, Any]] = []
    case_metadata: list[dict[str, Any]] = []
    support_index = {name: index for index, name in enumerate(SUPPORT_MODES)}
    for case in cases:
        head = int(case["head"])
        mode = str(program.selected_support(head))
        if mode != program_metadata["support_mode_by_head"][head]:
            raise FisherCalibrationValidityFailure("program support selector changed")
        mode_index = support_index[mode]
        support_ids = case["support_token_ids"][mode_index]
        rows = _feature_rows(case["feature_rows"][mode_index])
        batch_values = [float(value) for value in program.predict_feature_rows(head, rows)]
        scalar_values = [float(program.predict_row(head, row)) for row in rows]
        if (
            len(batch_values) != TOP_K
            or any(not math.isfinite(value) for value in batch_values)
            or max(abs(a - b) for a, b in zip(batch_values, scalar_values, strict=True)) > 1e-12
        ):
            raise FisherCalibrationValidityFailure("program replay failed")
        coordinates = torch.tensor(batch_values, device="cuda", dtype=torch.float64)
        basis = unembedding[support_ids.to(device="cuda")]
        try:
            unit_reconstruction, audit = lift_sparse_targets(basis=basis, targets=coordinates)
        except ContextProgramValidityError as error:
            raise FisherCalibrationValidityFailure(str(error)) from error
        probability = float(case["attention_probability"])
        reconstruction = (unit_reconstruction * probability).detach().cpu()
        if reconstruction.shape != (D_MODEL,) or not bool(torch.isfinite(reconstruction).all()):
            raise FisherCalibrationValidityFailure("nonfinite program reconstruction")
        reconstructions.append(reconstruction)
        audit_rows.append(
            {
                "query_position": int(case["query_position"]),
                "head": head,
                "support_mode": mode,
                "basis_condition": float(audit["basis_condition"]),
                "q_orthogonality_error": float(audit["q_orthogonality_error"]),
                "selected_value_relative_error": float(audit["selected_value_relative_error"]),
                "batch_scalar_maximum_absolute_error": max(
                    abs(a - b) for a, b in zip(batch_values, scalar_values, strict=True)
                ),
            }
        )
        case_metadata.append(
            {
                "case_key": str(case["case_key"]),
                "query_position": int(case["query_position"]),
                "head": head,
                "source_position": int(case["source_position"]),
                "attention_probability": probability,
                "support_mode": mode,
                "support_token_ids_sha256": base._tensor_sha256(support_ids),
            }
        )
    result = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "frozen_program_edge_reconstructions",
        "analysis_fingerprint": analysis_fingerprint,
        "program_artifact_sha256": program_metadata["artifact_sha256"],
        "upstream_allowed_sha256": allowed_sha,
        "block_id": block["block_id"],
        "role": role,
        "token_ids_sha256": block["token_ids_sha256"],
        "upstream_block_key": str(payload["block_key"]),
        "cases": case_metadata,
        "reconstructions": torch.stack(reconstructions),
        "audit_rows": audit_rows,
    }
    base._atomic_torch(output_path, result)
    return result


def _load_prediction_checkpoint(
    path: Path,
    *,
    expected_sha: str,
    block_id: str,
    role: str,
    analysis_fingerprint: str,
    program_sha: str,
    allowed_sha: str,
) -> dict[str, Any]:
    if base._sha256(path) != expected_sha:
        raise FisherCalibrationValidityFailure(f"prediction checkpoint changed: {block_id}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("artifact_kind") != "frozen_program_edge_reconstructions"
        or payload.get("analysis_fingerprint") != analysis_fingerprint
        or payload.get("program_artifact_sha256") != program_sha
        or payload.get("upstream_allowed_sha256") != allowed_sha
        or payload.get("block_id") != block_id
        or payload.get("role") != role
        or not isinstance(payload.get("upstream_block_key"), str)
        or payload.get("reconstructions", torch.empty(0)).shape
        != (len(QUERY_POSITIONS) * N_HEADS, D_MODEL)
        or payload["reconstructions"].dtype != torch.float64
        or not bool(torch.isfinite(payload["reconstructions"]).all())
        or len(payload.get("cases", ())) != len(QUERY_POSITIONS) * N_HEADS
        or [
            (case.get("query_position"), case.get("head"))
            for case in payload["cases"]
        ]
        != [(query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)]
        or len(payload.get("audit_rows", ())) != len(QUERY_POSITIONS) * N_HEADS
    ):
        raise FisherCalibrationValidityFailure(f"invalid prediction checkpoint: {block_id}")
    return payload


def _run_direct_jvp(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    query: int,
    vectors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    signed = torch.cat((vectors, -vectors), dim=0).to("cuda", torch.float64)
    batch_ids = input_ids.expand(len(signed), -1)
    mask = torch.nn.functional.one_hot(
        torch.tensor(query, device="cuda"), num_classes=MAX_SEQ_LEN
    ).to(torch.float64)[None, :, None]
    source_module = model.transformer.h[TARGET_LAYER].attn.c_proj

    def forward(alpha: torch.Tensor) -> torch.Tensor:
        def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
            del module, inputs
            return output + alpha * signed[:, None, :] * mask

        handle = source_module.register_forward_hook(perturb)
        try:
            return model.transformer(
                input_ids=batch_ids,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            ).last_hidden_state[:, query, :]
        finally:
            handle.remove()

    alpha = torch.zeros((), device="cuda", dtype=torch.float64)
    with torch.no_grad():
        primal, tangent = torch.func.jvp(
            forward, (alpha,), (torch.ones_like(alpha),), strict=True
        )
    count = len(vectors)
    positive = tangent[:count]
    corrected_negative = -tangent[count:]
    central = 0.5 * (positive + corrected_negative)
    return tuple(value.detach().cpu() for value in (primal, central, positive, corrected_negative))


def _metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    left, right = left.double().reshape(-1), right.double().reshape(-1)
    if not bool(torch.isfinite(left).all()) or not bool(torch.isfinite(right).all()):
        raise FisherCalibrationValidityFailure("nonfinite exact-JVP audit tensor")
    tiny = torch.finfo(torch.float64).tiny
    difference = left - right
    result = {
        "max_abs_error": float(difference.abs().max()),
        "relative_l2_error": float(
            torch.linalg.vector_norm(difference)
            / torch.linalg.vector_norm(right).clamp_min(tiny)
        ),
        "cosine": float(
            (left @ right)
            / (
                torch.linalg.vector_norm(left)
                * torch.linalg.vector_norm(right)
            ).clamp_min(tiny)
        ),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise FisherCalibrationValidityFailure("nonfinite exact-JVP audit metric")
    return result


def _fisher_terms(
    *,
    central: torch.Tensor,
    fp32_baseline_hidden: torch.Tensor,
    unembedding_float64: torch.Tensor,
) -> tuple[list[dict[str, float]], dict[str, float | str]]:
    effects = central.to("cuda") @ unembedding_float64.T
    # Canonical probability construction: acquire the natural final hidden in
    # FP32, promote it exactly, then use the exactly promoted FP64 tied
    # unembedding.  The FP64 JVP primal is diagnostic, never the Fisher p.
    baseline_logits = (
        fp32_baseline_hidden.to(device="cuda", dtype=torch.float64)
        @ unembedding_float64.T
    )
    probabilities = torch.softmax(baseline_logits, dim=-1)
    centered = effects - (effects * probabilities).sum(dim=-1, keepdim=True)
    if (
        not bool(torch.isfinite(probabilities).all())
        or not bool(torch.isfinite(centered).all())
        or bool((probabilities < 0.0).any())
    ):
        raise FisherCalibrationValidityFailure("nonfinite categorical-Fisher geometry")
    target, prediction = centered[:N_HEADS], centered[N_HEADS:]
    target_energy = (probabilities * target.square()).sum(dim=-1)
    prediction_energy = (probabilities * prediction.square()).sum(dim=-1)
    dot = (probabilities * target * prediction).sum(dim=-1)
    rows: list[dict[str, float]] = []
    for head in range(N_HEADS):
        values = {
            "target_energy": float(target_energy[head]),
            "prediction_energy": float(prediction_energy[head]),
            "dot": float(dot[head]),
        }
        if (
            not all(math.isfinite(value) for value in values.values())
            or values["target_energy"] <= MIN_FINITE_ENERGY
            or values["prediction_energy"] < 0.0
        ):
            raise FisherCalibrationValidityFailure("invalid categorical-Fisher terms")
        cauchy_limit = values["target_energy"] * values["prediction_energy"]
        if values["dot"] * values["dot"] > cauchy_limit * (1.0 + 1e-10) + 1e-24:
            raise FisherCalibrationValidityFailure("categorical-Fisher Cauchy gate failed")
        rows.append(values)
    probability_sum_error = float(abs(probabilities.sum() - 1.0))
    maximum_centered_mean = float(
        (centered * probabilities).sum(dim=-1).abs().max()
    )
    if probability_sum_error > 1e-12 or maximum_centered_mean > 1e-10:
        raise FisherCalibrationValidityFailure("probability/centering audit failed")
    return rows, {
        "probability_sum_absolute_error": probability_sum_error,
        "probability_minimum": float(probabilities.min()),
        "probability_maximum": float(probabilities.max()),
        "probability_sha256": base._tensor_sha256(probabilities),
        "maximum_centered_probability_mean_absolute": maximum_centered_mean,
        "maximum_cauchy_ratio": max(
            row["dot"] * row["dot"]
            / max(MIN_FINITE_ENERGY, row["target_energy"] * row["prediction_energy"])
            for row in rows
        ),
    }


def _jvp_checkpoint(
    *,
    model: nn.Module,
    unembedding: torch.Tensor,
    input_ids: torch.Tensor,
    prediction: dict[str, Any],
    target_path: Path,
    target_sha: str,
    baseline: dict[str, Any],
    baseline_sha: str,
    query: int,
    output_path: Path,
    analysis_fingerprint: str,
    prediction_sha: str,
) -> tuple[dict[str, Any], float, int]:
    if base._sha256(target_path) != target_sha:
        raise FisherCalibrationValidityFailure("upstream target changed before JVP")
    target = torch.load(target_path, map_location="cpu", weights_only=True)
    if (
        target.get("schema_version") != SCHEMA_VERSION
        or target.get("artifact_kind") != "target_unit_source_writes"
        or target.get("analysis_name") != base.FIT_ANALYSIS_NAME
        or target.get("block_key") != prediction["upstream_block_key"]
        or len(target.get("cases", ())) != len(QUERY_POSITIONS) * N_HEADS
    ):
        raise FisherCalibrationValidityFailure("upstream target artifact identity changed")
    prediction_cases = prediction["cases"]
    if [case["case_key"] for case in target["cases"]] != [
        case["case_key"] for case in prediction_cases
    ]:
        raise FisherCalibrationValidityFailure("allowed/target case keys changed")
    if any(
        not torch.is_tensor(case.get("unit_write"))
        or case["unit_write"].shape != (D_MODEL,)
        or case["unit_write"].dtype != torch.float64
        or not bool(torch.isfinite(case["unit_write"]).all())
        for case in target["cases"]
    ):
        raise FisherCalibrationValidityFailure("invalid upstream unit write")
    indices = [
        index for index, case in enumerate(prediction_cases)
        if int(case["query_position"]) == query
    ]
    if len(indices) != N_HEADS or [int(prediction_cases[index]["head"]) for index in indices] != list(range(N_HEADS)):
        raise FisherCalibrationValidityFailure("query/head case order changed")
    natural = torch.stack(
        [
            target["cases"][index]["unit_write"].double()
            * float(prediction_cases[index]["attention_probability"])
            for index in indices
        ]
    )
    reconstructed = prediction["reconstructions"][indices].double()
    vectors = torch.cat((natural, reconstructed), dim=0)
    if vectors.shape != (2 * N_HEADS, D_MODEL) or not bool(torch.isfinite(vectors).all()):
        raise FisherCalibrationValidityFailure("invalid JVP vectors")
    residual_target_energy = natural.square().sum(dim=-1)
    residual_prediction_energy = reconstructed.square().sum(dim=-1)
    residual_dot = (natural * reconstructed).sum(dim=-1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        primal, central, positive, corrected_negative = _run_direct_jvp(
            model, input_ids, query=query, vectors=vectors
        )
        torch.cuda.synchronize()
    except RuntimeError as error:
        if "CUDA" in str(error) or "cuda" in str(error) or "out of memory" in str(error).lower():
            raise TechnicalGpuFailure(str(error)) from error
        raise
    runtime = time.monotonic() - started
    jvp_primal_hidden = primal[0]
    if any(
        not bool(torch.isfinite(value).all())
        for value in (primal, central, positive, corrected_negative)
    ):
        raise FisherCalibrationValidityFailure("nonfinite exact JVP output")
    primal_rows = [_metrics(row, jvp_primal_hidden) for row in primal]
    sign_rows = [
        _metrics(left, right)
        for left, right in zip(positive, corrected_negative, strict=True)
    ]
    integrity = {
        "maximum_primal_relative_l2_error": max(row["relative_l2_error"] for row in primal_rows),
        "minimum_primal_cosine": min(row["cosine"] for row in primal_rows),
        "maximum_sign_relative_l2_error": max(row["relative_l2_error"] for row in sign_rows),
        "minimum_sign_cosine": min(row["cosine"] for row in sign_rows),
    }
    if (
        integrity["maximum_primal_relative_l2_error"] > MAX_JVP_PRIMAL_RELATIVE_ERROR
        or integrity["minimum_primal_cosine"] < MIN_JVP_PRIMAL_COSINE
        or integrity["maximum_sign_relative_l2_error"] > MAX_JVP_SIGN_RELATIVE_ERROR
        or integrity["minimum_sign_cosine"] < MIN_JVP_SIGN_COSINE
    ):
        raise FisherCalibrationValidityFailure("exact JVP integrity gate failed")
    query_index = QUERY_POSITIONS.index(query)
    terms, fisher_audit = _fisher_terms(
        central=central,
        fp32_baseline_hidden=baseline["hidden"][query_index],
        unembedding_float64=unembedding,
    )
    rows = [
        {
            "head": head,
            **values,
            "residual_target_energy": float(residual_target_energy[head]),
            "residual_prediction_energy": float(residual_prediction_energy[head]),
            "residual_dot": float(residual_dot[head]),
        }
        for head, values in enumerate(terms)
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "exact_direct_query_fisher_terms",
        "analysis_fingerprint": analysis_fingerprint,
        "block_id": prediction["block_id"],
        "role": prediction["role"],
        "query_position": query,
        "input_ids_sha256": base._token_ids_sha256(input_ids[0].detach().cpu().tolist()),
        "prediction_checkpoint_sha256": prediction_sha,
        "upstream_target_sha256": target_sha,
        "fp32_baseline_checkpoint_sha256": baseline_sha,
        "vector_sha256": base._tensor_sha256(vectors),
        "central_direct": central,
        "central_direct_sha256": base._tensor_sha256(central),
        "jvp_primal_hidden": jvp_primal_hidden,
        "jvp_primal_hidden_sha256": base._tensor_sha256(jvp_primal_hidden),
        "terms": rows,
        "integrity": integrity,
        "fisher_audit": fisher_audit,
        "runtime_seconds": runtime,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }
    base._atomic_torch(output_path, payload)
    return payload, runtime, int(torch.cuda.max_memory_allocated())


def _load_jvp_checkpoint(
    path: Path,
    *,
    expected_sha: str,
    block_id: str,
    role: str,
    query: int,
    analysis_fingerprint: str,
    prediction_sha: str,
    target_sha: str,
    baseline_sha: str,
) -> dict[str, Any]:
    if base._sha256(path) != expected_sha:
        raise FisherCalibrationValidityFailure(f"JVP checkpoint changed: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    central = payload.get("central_direct")
    jvp_primal_hidden = payload.get("jvp_primal_hidden")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("artifact_kind") != "exact_direct_query_fisher_terms"
        or payload.get("analysis_fingerprint") != analysis_fingerprint
        or payload.get("block_id") != block_id
        or payload.get("role") != role
        or payload.get("query_position") != query
        or payload.get("prediction_checkpoint_sha256") != prediction_sha
        or payload.get("upstream_target_sha256") != target_sha
        or payload.get("fp32_baseline_checkpoint_sha256") != baseline_sha
        or not torch.is_tensor(central)
        or central.shape != (2 * N_HEADS, D_MODEL)
        or central.dtype != torch.float64
        or not bool(torch.isfinite(central).all())
        or base._tensor_sha256(central) != payload.get("central_direct_sha256")
        or not torch.is_tensor(jvp_primal_hidden)
        or jvp_primal_hidden.shape != (D_MODEL,)
        or jvp_primal_hidden.dtype != torch.float64
        or not bool(torch.isfinite(jvp_primal_hidden).all())
        or base._tensor_sha256(jvp_primal_hidden)
        != payload.get("jvp_primal_hidden_sha256")
        or len(payload.get("terms", ())) != N_HEADS
        or [int(row.get("head", -1)) for row in payload.get("terms", ())]
        != list(range(N_HEADS))
        or any(
            not all(
                math.isfinite(float(row.get(field, math.nan)))
                for field in (
                    "target_energy",
                    "prediction_energy",
                    "dot",
                    "residual_target_energy",
                    "residual_prediction_energy",
                    "residual_dot",
                )
            )
            or float(row["target_energy"]) <= MIN_FINITE_ENERGY
            or float(row["prediction_energy"]) < 0.0
            for row in payload.get("terms", ())
        )
    ):
        raise FisherCalibrationValidityFailure(f"invalid JVP checkpoint: {path}")
    integrity = payload.get("integrity", {})
    fisher_audit = payload.get("fisher_audit", {})
    required_audit_values = (
        integrity.get("maximum_primal_relative_l2_error", math.nan),
        integrity.get("minimum_primal_cosine", math.nan),
        integrity.get("maximum_sign_relative_l2_error", math.nan),
        integrity.get("minimum_sign_cosine", math.nan),
        fisher_audit.get("probability_sum_absolute_error", math.nan),
        fisher_audit.get("maximum_centered_probability_mean_absolute", math.nan),
        fisher_audit.get("maximum_cauchy_ratio", math.nan),
    )
    if (
        not all(math.isfinite(float(value)) for value in required_audit_values)
        or float(integrity.get("maximum_primal_relative_l2_error", math.inf))
        > MAX_JVP_PRIMAL_RELATIVE_ERROR
        or float(integrity.get("minimum_primal_cosine", -math.inf))
        < MIN_JVP_PRIMAL_COSINE
        or float(integrity.get("maximum_sign_relative_l2_error", math.inf))
        > MAX_JVP_SIGN_RELATIVE_ERROR
        or float(integrity.get("minimum_sign_cosine", -math.inf))
        < MIN_JVP_SIGN_COSINE
        or float(fisher_audit.get("probability_sum_absolute_error", math.inf))
        > 1e-12
        or float(
            fisher_audit.get("maximum_centered_probability_mean_absolute", math.inf)
        )
        > 1e-10
        or float(fisher_audit.get("maximum_cauchy_ratio", math.inf)) > 1.0 + 1e-10
    ):
        raise FisherCalibrationValidityFailure(f"stored JVP integrity failed: {path}")
    return payload


def _scale(dot: float, prediction_energy: float) -> tuple[float, float]:
    if not math.isfinite(dot) or not math.isfinite(prediction_energy) or prediction_energy < 0.0:
        raise FisherCalibrationValidityFailure("invalid scalar-fit sufficient statistic")
    if prediction_energy == 0.0:
        return 0.0, 0.0
    raw = dot / prediction_energy
    return raw, min(SCALE_MAX, max(SCALE_MIN, raw))


def _recovery(row: Mapping[str, float], scale: float) -> float:
    target = float(row["target_energy"])
    error = target - 2.0 * scale * float(row["dot"]) + scale * scale * float(row["prediction_energy"])
    return 1.0 - error / target


def _equal_block_geometry_scale(
    rows: list[dict[str, Any]],
    block_ids: tuple[str, ...],
    *,
    target_field: str,
    prediction_field: str,
    dot_field: str,
) -> dict[str, Any]:
    block_target: dict[str, float] = {}
    for block_id in block_ids:
        selected = [row for row in rows if row["block_id"] == block_id]
        if len(selected) != len(QUERY_POSITIONS) * N_HEADS:
            raise FisherCalibrationValidityFailure("fit block inventory changed")
        total = sum(float(row[target_field]) for row in selected)
        if not math.isfinite(total) or total <= MIN_FINITE_ENERGY:
            raise FisherCalibrationValidityFailure("invalid fit block target energy")
        block_target[block_id] = total

    by_head: dict[str, Any] = {}
    global_dot = sum(
        sum(float(row[dot_field]) for row in rows if row["block_id"] == block_id)
        / block_target[block_id]
        for block_id in block_ids
    )
    global_energy = sum(
        sum(
            float(row[prediction_field])
            for row in rows if row["block_id"] == block_id
        )
        / block_target[block_id]
        for block_id in block_ids
    )
    raw_global, global_scale = _scale(global_dot, global_energy)
    for head in range(N_HEADS):
        selected = [row for row in rows if int(row["head"]) == head]
        dot = sum(
            sum(
                float(row[dot_field])
                for row in selected if row["block_id"] == block_id
            )
            / block_target[block_id]
            for block_id in block_ids
        )
        energy = sum(
            sum(
                float(row[prediction_field])
                for row in selected if row["block_id"] == block_id
            )
            / block_target[block_id]
            for block_id in block_ids
        )
        raw, clipped = _scale(dot, energy)
        by_head[str(head)] = {
            "equal_block_weighted_dot": dot,
            "equal_block_weighted_prediction_energy": energy,
            "unclipped_scale": raw,
            "scale": clipped,
            "clipped": clipped != raw,
            "cases": len(selected),
            "blocks": len(block_ids),
        }
    return {
        "global": {
            "equal_block_weighted_dot": global_dot,
            "equal_block_weighted_prediction_energy": global_energy,
            "unclipped_scale": raw_global,
            "scale": global_scale,
            "clipped": global_scale != raw_global,
            "cases": len(rows),
            "blocks": len(block_ids),
        },
        "per_head": by_head,
        "block_target_energy": block_target,
    }


def _calibration_from_fit(
    rows: list[dict[str, Any]], block_ids: tuple[str, ...]
) -> dict[str, Any]:
    fisher = _equal_block_geometry_scale(
        rows,
        block_ids,
        target_field="target_energy",
        prediction_field="prediction_energy",
        dot_field="dot",
    )
    residual = _equal_block_geometry_scale(
        rows,
        block_ids,
        target_field="residual_target_energy",
        prediction_field="residual_prediction_energy",
        dot_field="residual_dot",
    )
    return {
        "formula": "clip(sum_b(sum_q_dot_bqh/F_b)/sum_b(sum_q_pred_energy_bqh/F_b),0,2)",
        "fit_weighting": "equal_block_mean_recovery",
        "scale_clip": [SCALE_MIN, SCALE_MAX],
        "global": fisher["global"],
        "per_head": fisher["per_head"],
        "fisher_block_target_energy": fisher["block_target_energy"],
        "residual_l2": residual,
    }


def _case_rows(
    raw_rows: list[dict[str, Any]], calibration: dict[str, Any]
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    global_scale = float(calibration["global"]["scale"])
    for row in raw_rows:
        head = int(row["head"])
        head_scale = float(calibration["per_head"][str(head)]["scale"])
        cyclic_scale = float(
            calibration["per_head"][str((head + 1) % N_HEADS)]["scale"]
        )
        residual_scale = float(
            calibration["residual_l2"]["per_head"][str(head)]["scale"]
        )
        residual_target = float(row["residual_target_energy"])
        if not math.isfinite(residual_target) or residual_target <= MIN_FINITE_ENERGY:
            raise FisherCalibrationValidityFailure(
                "invalid per-case residual target energy"
            )
        oracle_raw, _ = _scale(float(row["dot"]), float(row["prediction_energy"]))
        scales = {
            "unscaled": 1.0,
            "global_scalar": global_scale,
            "per_head_scalar": head_scale,
            "cyclic_head_scalar": cyclic_scale,
            "zero": 0.0,
            "per_case_nonnegative_oracle": max(0.0, oracle_raw),
            "residual_l2_head_scalar": residual_scale,
        }
        record = {**row}
        for program, scalar in scales.items():
            record[f"{program}_scalar"] = scalar
            record[f"{program}_recovery"] = _recovery(row, scalar)
            residual_error = (
                residual_target
                - 2.0 * scalar * float(row["residual_dot"])
                + scalar * scalar * float(row["residual_prediction_energy"])
            )
            record[f"{program}_residual_l2_recovery"] = (
                1.0 - residual_error / residual_target
            )
        if abs(float(record["zero_recovery"])) > 1e-15:
            raise FisherCalibrationValidityFailure("zero-scale Fisher algebra failed")
        result.append(record)
    return result


def _block_rows(rows: list[dict[str, Any]], block_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for block_id in block_ids:
        selected = [row for row in rows if row["block_id"] == block_id]
        if len(selected) != len(QUERY_POSITIONS) * N_HEADS:
            raise FisherCalibrationValidityFailure("block case inventory changed")
        target = sum(float(row["target_energy"]) for row in selected)
        record: dict[str, Any] = {"block_id": block_id, "target_energy": target}
        residual_target = sum(float(row["residual_target_energy"]) for row in selected)
        if (
            not math.isfinite(target)
            or target <= MIN_FINITE_ENERGY
            or not math.isfinite(residual_target)
            or residual_target <= MIN_FINITE_ENERGY
        ):
            raise FisherCalibrationValidityFailure("invalid block target energy")
        record["residual_target_energy"] = residual_target
        for program in PROGRAMS:
            error = 0.0
            residual_error = 0.0
            for row in selected:
                scale = float(row[f"{program}_scalar"])
                error += (
                    float(row["target_energy"])
                    - 2.0 * scale * float(row["dot"])
                    + scale * scale * float(row["prediction_energy"])
                )
                residual_error += (
                    float(row["residual_target_energy"])
                    - 2.0 * scale * float(row["residual_dot"])
                    + scale * scale * float(row["residual_prediction_energy"])
                )
            record[f"{program}_recovery"] = 1.0 - error / target
            record[f"{program}_residual_l2_recovery"] = (
                1.0 - residual_error / residual_target
            )
        record["per_head_gain_over_unscaled"] = (
            record["per_head_scalar_recovery"] - record["unscaled_recovery"]
        )
        record["global_gain_over_unscaled"] = (
            record["global_scalar_recovery"] - record["unscaled_recovery"]
        )
        result.append(record)
    return result


def _bootstrap(values: list[float], indices: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if indices.ndim != 2 or indices.shape[1] != len(array):
        raise FisherCalibrationValidityFailure("bootstrap index matrix changed")
    means = array[indices].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "two_sided_95pct_ci": [
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        ],
        "one_sided_95pct_lower": float(np.quantile(means, 0.05)),
        "positive_blocks": int((array > 0.0).sum()),
        "blocks": len(values),
    }


def _export_calibrated_program(
    *,
    base_program_path: Path,
    base_program_sha: str,
    base_program_fingerprint: str,
    calibration: dict[str, Any],
    output_path: Path,
) -> dict[str, str]:
    if base._sha256(base_program_path) != base_program_sha:
        raise FisherCalibrationValidityFailure("base program changed before export")
    scales = {
        head: float(calibration["per_head"][str(head)]["scale"])
        for head in range(N_HEADS)
    }
    calibration_fingerprint = base._fingerprint(
        {
            "base_program_sha256": base_program_sha,
            "base_program_fingerprint": base_program_fingerprint,
            "head_scale": scales,
            "formula": calibration["formula"],
            "fit_weighting": calibration["fit_weighting"],
        }
    )
    footer = f"""

# Fisher scalar calibration appended by {ANALYSIS_NAME}.
BASE_PROGRAM_SHA256 = {base_program_sha!r}
BASE_PROGRAM_FINGERPRINT = {base_program_fingerprint!r}
CALIBRATION_FINGERPRINT = {calibration_fingerprint!r}
HEAD_SCALE = {scales!r}
PROGRAM_FINGERPRINT = CALIBRATION_FINGERPRINT
_uncalibrated_predict_row = predict_row

def predict_row(head: int, row: Mapping[str, float]) -> float:
    checked = _validate_head(head)
    return float(HEAD_SCALE[checked]) * _uncalibrated_predict_row(checked, row)

def predict_feature_rows(
    head: int, rows: Sequence[Mapping[str, float]]
) -> tuple[float, ...]:
    return tuple(predict_row(head, row) for row in rows)
"""
    source = base_program_path.read_text(encoding="utf-8").rstrip() + footer
    if output_path.exists():
        if output_path.read_text(encoding="utf-8") != source:
            raise FisherCalibrationValidityFailure("calibrated program changed")
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(source, encoding="utf-8")
        os.replace(temporary, output_path)
    namespace: dict[str, Any] = {}
    exec(compile(source, str(output_path), "exec"), namespace)
    if (
        namespace.get("PROGRAM_FINGERPRINT") != calibration_fingerprint
        or namespace.get("BASE_PROGRAM_SHA256") != base_program_sha
        or namespace.get("HEAD_SCALE") != scales
        or not callable(namespace.get("predict_row"))
        or not callable(namespace.get("predict_feature_rows"))
    ):
        raise FisherCalibrationValidityFailure("calibrated program replay failed")
    return {
        "path": output_path.name,
        "sha256": base._sha256(output_path),
        "calibration_fingerprint": calibration_fingerprint,
        "base_program_sha256": base_program_sha,
    }


def _completed_result(
    output_dir: Path, analysis_fingerprint: str
) -> dict[str, Any] | None:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = base._read_json(manifest_path)
    if (
        manifest.get("complete") is not True
        or manifest.get("analysis_name") != ANALYSIS_NAME
        or manifest.get("analysis_fingerprint") != analysis_fingerprint
    ):
        raise FisherCalibrationValidityFailure("existing completion manifest is invalid")
    for relative, sha in {
        **manifest.get("outputs_sha256", {}),
        **manifest.get("checkpoint_sha256", {}),
    }.items():
        if base._sha256(output_dir / relative) != sha:
            raise FisherCalibrationValidityFailure(f"completed artifact changed: {relative}")
    return base._read_json(output_dir / "summary.json")


def run(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    fit_artifact_dir: Path,
    fit_artifact_manifest_path: Path,
    fit_manifest_path: Path,
    fit_summary_path: Path,
    fit_replay_audit_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if output_dir.is_file():
        raise FisherCalibrationValidityFailure("output path is a file")
    if not torch.cuda.is_available():
        raise TechnicalGpuFailure("this exact-JVP experiment is CUDA-only")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()
    sources = _source_hashes(analysis_source_commit)
    protocol, blocks, block_order, bootstrap_draws, bootstrap_seed = (
        _validate_protocol_and_corpus(
            protocol_path=protocol_path,
            corpus_path=corpus_path,
            raw_corpus_path=raw_corpus_path,
            source_hashes=sources,
        )
    )
    artifact_path, program, program_metadata = base._load_program_artifact(
        protocol_path, protocol
    )
    fit_paths, fit_hashes, fit_metadata = base._validate_fit_provenance(
        protocol_path=protocol_path,
        protocol=protocol,
        fit_manifest_path=fit_manifest_path,
        fit_summary_path=fit_summary_path,
        fit_replay_audit_path=fit_replay_audit_path,
        program_path=artifact_path,
        program_metadata=program_metadata,
    )
    if fit_artifact_manifest_path.resolve() != fit_artifact_dir.resolve() / "manifest.json":
        raise FisherCalibrationValidityFailure("CLI full fit artifact inputs disagree")
    upstream_manifest, allowed_hashes, target_hashes = _validate_upstream_fit_artifacts(
        artifact_dir=fit_artifact_dir,
        manifest_path=fit_artifact_manifest_path,
        expected_manifest_sha=fit_hashes["manifest"],
        block_order=block_order,
        hash_targets=False,
    )
    model_assets = base._validate_model_assets(cache_dir, protocol)
    input_hashes = {
        "protocol": base._sha256(protocol_path),
        "corpus": base._sha256(corpus_path),
        "raw_corpus": base._sha256(raw_corpus_path),
        "upstream_fit_manifest": base._sha256(fit_artifact_manifest_path),
        "program_artifact": base._sha256(artifact_path),
        **sources,
        **{f"fit_provenance/{key}": value for key, value in fit_hashes.items()},
        **{f"model_asset/{key}": value for key, value in model_assets.items()},
    }
    analysis_fingerprint = base._fingerprint(
        {
            "analysis_name": ANALYSIS_NAME,
            "analysis_source_commit": analysis_source_commit,
            "input_sha256": input_hashes,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "analysis_source_commit": analysis_source_commit,
        "input_sha256": input_hashes,
        "fit_provenance": fit_metadata,
        "upstream_fit_analysis_fingerprint": upstream_manifest["analysis_fingerprint"],
        "program": program_metadata,
        "protocol": protocol,
    }
    config_path = output_dir / "config.json"
    if config_path.exists():
        if base._read_json(config_path) != config:
            raise FisherCalibrationValidityFailure("resume configuration changed")
    else:
        base._atomic_json(config_path, config)
    completed = _completed_result(output_dir, analysis_fingerprint)
    if completed is not None:
        return completed

    selection_jvp_exists = any(
        (output_dir / "checkpoints" / "jvp" / SELECTION_ROLE).glob("*.pt")
    )
    selection_baseline_exists = any(
        (output_dir / "checkpoints" / "baselines" / SELECTION_ROLE).glob("*.pt")
    )
    if (selection_jvp_exists or selection_baseline_exists) and not (
        output_dir / "calibration_freeze.json"
    ).is_file():
        raise FisherCalibrationValidityFailure(
            "selection baseline/JVP exists without the historical calibration freeze"
        )
    downstream_exists = any((output_dir / "checkpoints" / "jvp").rglob("*.pt")) or (
        output_dir / "calibration_freeze.json"
    ).exists()
    prediction_freeze_path = output_dir / "prediction_freeze.json"
    prediction_hashes: dict[str, str] = {}
    if prediction_freeze_path.exists():
        freeze = base._read_json(prediction_freeze_path)
        if (
            freeze.get("analysis_fingerprint") != analysis_fingerprint
            or freeze.get("roles") != list(AUTHORIZED_ROLES)
            or freeze.get("block_order")
            != {key: list(value) for key, value in block_order.items()}
            or set(freeze.get("prediction_checkpoint_sha256", {}))
            != {
                f"checkpoints/predictions/{block_id}.pt"
                for role in AUTHORIZED_ROLES
                for block_id in block_order[role]
            }
            or freeze.get("target_artifacts_opened_before_freeze") != 0
        ):
            raise FisherCalibrationValidityFailure("prediction freeze changed")
        prediction_hashes = dict(freeze.get("prediction_checkpoint_sha256", {}))
    elif downstream_exists:
        raise FisherCalibrationValidityFailure("downstream checkpoint exists without prediction freeze")

    model = _load_jvp_model(cache_dir, local_files_only)
    probability_model = _load_probability_model(cache_dir, local_files_only)
    unembedding = model.lm_head.weight.detach()
    unembedding_float32 = probability_model.lm_head.weight.detach()
    if not torch.equal(unembedding_float32.to(torch.float64), unembedding):
        maximum_error = float(
            (unembedding_float32.to(torch.float64) - unembedding).abs().max()
        )
        raise FisherCalibrationValidityFailure(
            f"FP32-to-FP64 unembedding identity failed: {maximum_error}"
        )
    expected_prediction_paths = {
        f"checkpoints/predictions/{block_id}.pt"
        for role in AUTHORIZED_ROLES
        for block_id in block_order[role]
    }
    if not prediction_freeze_path.exists():
        for role in AUTHORIZED_ROLES:
            for index, block_id in enumerate(block_order[role]):
                relative = f"checkpoints/predictions/{block_id}.pt"
                path = output_dir / relative
                allowed_relative = f"artifacts/allowed/{block_id}.pt"
                if path.exists():
                    sha = base._sha256(path)
                    _load_prediction_checkpoint(
                        path,
                        expected_sha=sha,
                        block_id=block_id,
                        role=role,
                        analysis_fingerprint=analysis_fingerprint,
                        program_sha=program_metadata["artifact_sha256"],
                        allowed_sha=allowed_hashes[allowed_relative],
                    )
                else:
                    _prediction_checkpoint(
                        upstream_root=fit_artifact_dir,
                        block=blocks[role][block_id],
                        role=role,
                        allowed_sha=allowed_hashes[allowed_relative],
                        program=program,
                        program_metadata=program_metadata,
                        unembedding=unembedding,
                        output_path=path,
                        analysis_fingerprint=analysis_fingerprint,
                    )
                    sha = base._sha256(path)
                prediction_hashes[relative] = sha
                base._atomic_json(
                    output_dir / "prediction_progress.json",
                    {
                        "role": role,
                        "completed_in_role": index + 1,
                        "prediction_checkpoints": len(prediction_hashes),
                        "target_artifacts_opened": 0,
                    },
                )
        if set(prediction_hashes) != expected_prediction_paths:
            raise FisherCalibrationValidityFailure("prediction checkpoint inventory changed")
        base._atomic_json(
            prediction_freeze_path,
            {
                "schema_version": SCHEMA_VERSION,
                "analysis_fingerprint": analysis_fingerprint,
                "phase": "all_fit_and_selection_predictions_frozen_before_any_target_open",
                "roles": list(AUTHORIZED_ROLES),
                "block_order": {key: list(value) for key, value in block_order.items()},
                "prediction_checkpoint_sha256": dict(sorted(prediction_hashes.items())),
                "target_artifacts_opened_before_freeze": 0,
                "forbidden_role_blocks_opened": 0,
            },
        )
    if set(prediction_hashes) != expected_prediction_paths or any(
        base._sha256(output_dir / relative) != sha
        for relative, sha in prediction_hashes.items()
    ):
        raise FisherCalibrationValidityFailure("frozen prediction inventory changed")
    prediction_freeze_sha = base._sha256(prediction_freeze_path)
    del program

    checkpoint_hashes: dict[str, str] = dict(prediction_hashes)
    raw_rows_by_role: dict[str, list[dict[str, Any]]] = {role: [] for role in AUTHORIZED_ROLES}
    jvp_audits: list[dict[str, Any]] = []
    maximum_peak = 0

    def acquire_role(role: str) -> None:
        nonlocal maximum_peak
        for block_index, block_id in enumerate(block_order[role]):
            prediction_relative = f"checkpoints/predictions/{block_id}.pt"
            prediction = _load_prediction_checkpoint(
                output_dir / prediction_relative,
                expected_sha=prediction_hashes[prediction_relative],
                block_id=block_id,
                role=role,
                analysis_fingerprint=analysis_fingerprint,
                program_sha=program_metadata["artifact_sha256"],
                allowed_sha=allowed_hashes[f"artifacts/allowed/{block_id}.pt"],
            )
            target_relative = f"artifacts/targets/{block_id}.pt"
            target_path = fit_artifact_dir / target_relative
            target_sha = target_hashes[target_relative]
            if base._sha256(target_path) != target_sha:
                raise FisherCalibrationValidityFailure(f"target artifact changed: {target_relative}")
            token_ids = [int(value) for value in blocks[role][block_id]["token_ids"]]
            input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
            input_ids_sha = base._token_ids_sha256(token_ids)
            baseline_relative = f"checkpoints/baselines/{role}/{block_id}.pt"
            baseline_path = output_dir / baseline_relative
            if baseline_path.exists():
                baseline_sha = base._sha256(baseline_path)
                baseline = _load_baseline_checkpoint(
                    baseline_path,
                    expected_sha=baseline_sha,
                    block_id=block_id,
                    role=role,
                    analysis_fingerprint=analysis_fingerprint,
                    input_ids_sha256=input_ids_sha,
                )
            else:
                baseline = _baseline_checkpoint(
                    model=probability_model,
                    input_ids=input_ids,
                    block_id=block_id,
                    role=role,
                    analysis_fingerprint=analysis_fingerprint,
                    output_path=baseline_path,
                )
                baseline_sha = base._sha256(baseline_path)
            checkpoint_hashes[baseline_relative] = baseline_sha
            maximum_peak = max(
                maximum_peak, int(baseline["cuda_peak_allocated_bytes"])
            )
            for query in QUERY_POSITIONS:
                relative = f"checkpoints/jvp/{role}/{block_id}_q{query}.pt"
                path = output_dir / relative
                if path.exists():
                    sha = base._sha256(path)
                    payload = _load_jvp_checkpoint(
                        path,
                        expected_sha=sha,
                        block_id=block_id,
                        role=role,
                        query=query,
                        analysis_fingerprint=analysis_fingerprint,
                        prediction_sha=prediction_hashes[prediction_relative],
                        target_sha=target_sha,
                        baseline_sha=baseline_sha,
                    )
                    reused = True
                else:
                    payload, _, peak = _jvp_checkpoint(
                        model=model,
                        unembedding=unembedding,
                        input_ids=input_ids,
                        prediction=prediction,
                        target_path=target_path,
                        target_sha=target_sha,
                        baseline=baseline,
                        baseline_sha=baseline_sha,
                        query=query,
                        output_path=path,
                        analysis_fingerprint=analysis_fingerprint,
                        prediction_sha=prediction_hashes[prediction_relative],
                    )
                    maximum_peak = max(maximum_peak, peak)
                    sha = base._sha256(path)
                    reused = False
                checkpoint_hashes[relative] = sha
                integrity = payload["integrity"]
                jvp_audits.append(
                    {
                        "role": role,
                        "block_id": block_id,
                        "query_position": query,
                        "checkpoint_sha256": sha,
                        "upstream_target_sha256": target_sha,
                        "reused": reused,
                        "runtime_seconds": float(payload["runtime_seconds"]),
                        "cuda_peak_allocated_bytes": int(payload["cuda_peak_allocated_bytes"]),
                        **integrity,
                        **payload["fisher_audit"],
                    }
                )
                for term in payload["terms"]:
                    raw_rows_by_role[role].append(
                        {
                            "block_id": block_id,
                            "query_position": query,
                            "head": int(term["head"]),
                            "target_energy": float(term["target_energy"]),
                            "prediction_energy": float(term["prediction_energy"]),
                            "dot": float(term["dot"]),
                            "residual_target_energy": float(
                                term["residual_target_energy"]
                            ),
                            "residual_prediction_energy": float(
                                term["residual_prediction_energy"]
                            ),
                            "residual_dot": float(term["residual_dot"]),
                        }
                    )
            base._atomic_json(
                output_dir / f"{role}_progress.json",
                {
                    "completed_blocks": block_index + 1,
                    "jvp_calls": len(raw_rows_by_role[role]) // N_HEADS,
                    "prediction_freeze_sha256": prediction_freeze_sha,
                },
            )

    acquire_role(FIT_ROLE)
    expected_fit_rows = EXPECTED_BLOCKS[FIT_ROLE] * len(QUERY_POSITIONS) * N_HEADS
    if len(raw_rows_by_role[FIT_ROLE]) != expected_fit_rows:
        raise FisherCalibrationValidityFailure("fit JVP row inventory changed")
    calibration = _calibration_from_fit(
        raw_rows_by_role[FIT_ROLE], block_order[FIT_ROLE]
    )
    fit_jvp_inventory = {
        key: value for key, value in checkpoint_hashes.items()
        if key.startswith("checkpoints/jvp/fit/")
    }
    fit_baseline_inventory = {
        key: value for key, value in checkpoint_hashes.items()
        if key.startswith("checkpoints/baselines/fit/")
    }
    calibrated_program = _export_calibrated_program(
        base_program_path=artifact_path,
        base_program_sha=program_metadata["artifact_sha256"],
        base_program_fingerprint=program_metadata["program_fingerprint"],
        calibration=calibration,
        output_path=output_dir / "calibrated_program.py",
    )
    calibration_freeze = {
        "schema_version": SCHEMA_VERSION,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "fit_only_calibration_frozen_before_selection_targets_open",
        "prediction_freeze_sha256": prediction_freeze_sha,
        "fit_blocks": EXPECTED_BLOCKS[FIT_ROLE],
        "fit_cases": expected_fit_rows,
        "selection_target_artifacts_opened_before_freeze": 0,
        "forbidden_role_blocks_opened": 0,
        "fit_jvp_checkpoint_sha256": dict(sorted(fit_jvp_inventory.items())),
        "fit_baseline_checkpoint_sha256": dict(
            sorted(fit_baseline_inventory.items())
        ),
        "calibration": calibration,
        "calibrated_program": calibrated_program,
    }
    calibration_path = output_dir / "calibration_freeze.json"
    if calibration_path.exists():
        if base._read_json(calibration_path) != calibration_freeze:
            raise FisherCalibrationValidityFailure("frozen calibration changed")
    else:
        base._atomic_json(calibration_path, calibration_freeze)
    calibration_sha = base._sha256(calibration_path)

    acquire_role(SELECTION_ROLE)
    expected_selection_rows = EXPECTED_BLOCKS[SELECTION_ROLE] * len(QUERY_POSITIONS) * N_HEADS
    if len(raw_rows_by_role[SELECTION_ROLE]) != expected_selection_rows:
        raise FisherCalibrationValidityFailure("selection JVP row inventory changed")

    # Only after all selection JVPs are fixed do we calculate the gate.
    fit_cases = _case_rows(raw_rows_by_role[FIT_ROLE], calibration)
    selection_cases = _case_rows(raw_rows_by_role[SELECTION_ROLE], calibration)
    fit_blocks = _block_rows(fit_cases, block_order[FIT_ROLE])
    selection_blocks = _block_rows(selection_cases, block_order[SELECTION_ROLE])
    if (
        statistics.fmean(
            float(row["per_head_scalar_recovery"]) for row in fit_blocks
        )
        + 1e-12
        < statistics.fmean(float(row["unscaled_recovery"]) for row in fit_blocks)
        or statistics.fmean(
            float(row["residual_l2_head_scalar_residual_l2_recovery"])
            for row in fit_blocks
        )
        + 1e-12
        < statistics.fmean(
            float(row["unscaled_residual_l2_recovery"]) for row in fit_blocks
        )
        or any(
            float(row["per_case_nonnegative_oracle_recovery"])
            + 1e-12
            < float(row["unscaled_recovery"])
            for row in (*fit_cases, *selection_cases)
        )
        or any(
            abs(float(row["zero_recovery"])) > 1e-15
            for row in (*fit_blocks, *selection_blocks)
        )
    ):
        raise FisherCalibrationValidityFailure("scale/recovery algebra audit failed")
    bootstrap_rng = np.random.default_rng(bootstrap_seed)
    bootstrap_indices = bootstrap_rng.integers(
        0,
        len(selection_blocks),
        size=(bootstrap_draws, len(selection_blocks)),
        endpoint=False,
    )
    bootstrap_indices_sha = base._tensor_sha256(
        torch.from_numpy(bootstrap_indices)
    )
    paired = _bootstrap(
        [float(row["per_head_gain_over_unscaled"]) for row in selection_blocks],
        bootstrap_indices,
    )
    absolute = _bootstrap(
        [float(row["per_head_scalar_recovery"]) for row in selection_blocks],
        bootstrap_indices,
    )
    global_paired = _bootstrap(
        [float(row["global_gain_over_unscaled"]) for row in selection_blocks],
        bootstrap_indices,
    )
    per_head_over_global = _bootstrap(
        [
            float(row["per_head_scalar_recovery"])
            - float(row["global_scalar_recovery"])
            for row in selection_blocks
        ],
        bootstrap_indices,
    )
    gate_checks = {
        "mean_paired_gain_at_least_0.01": paired["mean"] >= MIN_PRIMARY_GAIN,
        "one_sided_95pct_lower_positive": paired["one_sided_95pct_lower"] > MIN_ONE_SIDED_LOWER,
        "absolute_mean_recovery_positive": absolute["mean"] > MIN_ABSOLUTE_RECOVERY,
        "absolute_one_sided_95pct_lower_positive": (
            absolute["one_sided_95pct_lower"] > MIN_ABSOLUTE_RECOVERY
        ),
    }
    gate = {
        "passed": all(gate_checks.values()),
        "checks": gate_checks,
        "primary_paired_gain_over_unscaled": paired,
        "primary_absolute_recovery": absolute,
        "global_paired_gain_over_unscaled": global_paired,
        "descriptive_per_head_gain_over_global": per_head_over_global,
        "descriptive_per_head_over_global_at_least_0.005": (
            per_head_over_global["mean"] >= 0.005
        ),
        "shared_bootstrap_index_matrix_sha256": bootstrap_indices_sha,
    }

    lift_audit_rows: list[dict[str, Any]] = []
    for role in AUTHORIZED_ROLES:
        for block_id in block_order[role]:
            relative = f"checkpoints/predictions/{block_id}.pt"
            payload = _load_prediction_checkpoint(
                output_dir / relative,
                expected_sha=prediction_hashes[relative],
                block_id=block_id,
                role=role,
                analysis_fingerprint=analysis_fingerprint,
                program_sha=program_metadata["artifact_sha256"],
                allowed_sha=allowed_hashes[f"artifacts/allowed/{block_id}.pt"],
            )
            lift_audit_rows.extend(
                {"role": role, "block_id": block_id, **row}
                for row in payload["audit_rows"]
            )
    if (
        max(float(row["basis_condition"]) for row in lift_audit_rows) >= MAX_BASIS_CONDITION
        or max(float(row["q_orthogonality_error"]) for row in lift_audit_rows) > MAX_Q_ORTHOGONALITY_ERROR
        or max(float(row["selected_value_relative_error"]) for row in lift_audit_rows) > MAX_SELECTED_VALUE_RELATIVE_ERROR
    ):
        raise FisherCalibrationValidityFailure("sparse lift validity gate failed")

    # At this point target hashes may be audited globally without weakening the
    # prediction/calibration temporal firewall.
    _validate_upstream_fit_artifacts(
        artifact_dir=fit_artifact_dir,
        manifest_path=fit_artifact_manifest_path,
        expected_manifest_sha=fit_hashes["manifest"],
        block_order=block_order,
        hash_targets=True,
    )
    expected_jvp_paths = {
        f"checkpoints/jvp/{role}/{block_id}_q{query}.pt"
        for role in AUTHORIZED_ROLES
        for block_id in block_order[role]
        for query in QUERY_POSITIONS
    }
    expected_baseline_paths = {
        f"checkpoints/baselines/{role}/{block_id}.pt"
        for role in AUTHORIZED_ROLES
        for block_id in block_order[role]
    }
    if set(checkpoint_hashes) != (
        expected_prediction_paths | expected_baseline_paths | expected_jvp_paths
    ) or any(
        base._sha256(output_dir / relative) != sha
        for relative, sha in checkpoint_hashes.items()
    ):
        raise FisherCalibrationValidityFailure("final checkpoint inventory changed")

    base._atomic_csv(output_dir / "fit_case_metrics.csv", fit_cases)
    base._atomic_csv(output_dir / "fit_block_metrics.csv", fit_blocks)
    base._atomic_csv(output_dir / "selection_case_metrics.csv", selection_cases)
    base._atomic_csv(output_dir / "selection_block_metrics.csv", selection_blocks)
    base._atomic_csv(output_dir / "jvp_audit.csv", jvp_audits)
    base._atomic_csv(output_dir / "sparse_lift_audit.csv", lift_audit_rows)
    calibration_rows = [
        {"geometry": "fisher", "scope": "global", "head": None, **calibration["global"]},
        *(
            {
                "geometry": "fisher",
                "scope": "head",
                "head": head,
                **calibration["per_head"][str(head)],
            }
            for head in range(N_HEADS)
        ),
        {
            "geometry": "residual_l2",
            "scope": "global",
            "head": None,
            **calibration["residual_l2"]["global"],
        },
        *(
            {
                "geometry": "residual_l2",
                "scope": "head",
                "head": head,
                **calibration["residual_l2"]["per_head"][str(head)],
            }
            for head in range(N_HEADS)
        ),
    ]
    base._atomic_csv(output_dir / "calibration_audit.csv", calibration_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": PHASE,
        "scientific_endpoint": "SELECTION_PROXY_COMPLETE",
        "validity_passed": True,
        "primary_acceptance": gate,
        "calibration": calibration,
        "calibrated_program": calibrated_program,
        "fit_recovery": {
            program: statistics.fmean(
                float(row[f"{program}_recovery"]) for row in fit_blocks
            )
            for program in PROGRAMS
        },
        "selection_recovery": {
            program: statistics.fmean(
                float(row[f"{program}_recovery"]) for row in selection_blocks
            )
            for program in PROGRAMS
        },
        "fit_residual_l2_recovery": {
            program: statistics.fmean(
                float(row[f"{program}_residual_l2_recovery"])
                for row in fit_blocks
            )
            for program in PROGRAMS
        },
        "selection_residual_l2_recovery": {
            program: statistics.fmean(
                float(row[f"{program}_residual_l2_recovery"])
                for row in selection_blocks
            )
            for program in PROGRAMS
        },
        "counts": {
            "fit_blocks": EXPECTED_BLOCKS[FIT_ROLE],
            "selection_blocks": EXPECTED_BLOCKS[SELECTION_ROLE],
            "fit_cases": len(fit_cases),
            "selection_cases": len(selection_cases),
            "exact_jvp_calls": len(jvp_audits),
            "signed_vectors_per_jvp_call": 4 * N_HEADS,
            "causal_development_blocks_used": 0,
            "untouched_final_blocks_used": 0,
            "technical_reserve_blocks_used": 0,
        },
        "information_boundary": {
            "all_program_predictions_frozen_before_any_target_artifact_open": True,
            "fit_calibration_frozen_before_any_selection_target_artifact_open": True,
            "program_inputs": "upstream SHA-pinned allowed pre-OV features only",
            "fit_targets": "upstream SHA-pinned fit unit writes only",
            "selection_targets": "opened only after calibration freeze",
            "final_output_probabilities_passed_to_program": False,
            "forbidden_roles_opened": [],
        },
        "numerical_validity": {
            "precision": "float64",
            "tf32_disabled": True,
            "maximum_jvp_sign_relative_l2_error": max(
                float(row["maximum_sign_relative_l2_error"]) for row in jvp_audits
            ),
            "minimum_jvp_sign_cosine": min(
                float(row["minimum_sign_cosine"]) for row in jvp_audits
            ),
            "maximum_basis_condition": max(
                float(row["basis_condition"]) for row in lift_audit_rows
            ),
            "maximum_probability_sum_absolute_error": max(
                float(row["probability_sum_absolute_error"])
                for row in jvp_audits
            ),
            "maximum_centered_probability_mean_absolute": max(
                float(row["maximum_centered_probability_mean_absolute"])
                for row in jvp_audits
            ),
            "maximum_cauchy_ratio": max(
                float(row["maximum_cauchy_ratio"]) for row in jvp_audits
            ),
            "fp32_unembedding_promotes_exactly_to_fp64": True,
            "scale_recovery_algebra_passed": True,
        },
        "prediction_freeze_sha256": prediction_freeze_sha,
        "calibration_freeze_sha256": calibration_sha,
        "bootstrap": {
            "draws": bootstrap_draws,
            "seed": bootstrap_seed,
            "resampling_unit": "block",
            "shared_across_all_arms_and_contrasts": True,
            "index_matrix_sha256": bootstrap_indices_sha,
        },
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device_name": torch.cuda.get_device_name(0),
            "maximum_peak_allocated_bytes": maximum_peak,
        },
        "claim_boundary": "GPT-2 L10 fit/selection exact-JVP proxy only; no finite causal or untouched-final claim.",
    }
    base._atomic_json(output_dir / "summary.json", summary)
    output_names = (
        "config.json",
        "prediction_progress.json",
        "prediction_freeze.json",
        "fit_progress.json",
        "selection_progress.json",
        "calibration_freeze.json",
        "calibrated_program.py",
        "fit_case_metrics.csv",
        "fit_block_metrics.csv",
        "selection_case_metrics.csv",
        "selection_block_metrics.csv",
        "jvp_audit.csv",
        "sparse_lift_audit.csv",
        "calibration_audit.csv",
        "summary.json",
    )
    base._atomic_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "analysis_fingerprint": analysis_fingerprint,
            "scientific_endpoint": summary["scientific_endpoint"],
            "input_sha256": input_hashes,
            "upstream_allowed_artifact_sha256": allowed_hashes,
            "upstream_target_artifact_sha256": target_hashes,
            "outputs_sha256": {
                name: base._sha256(output_dir / name) for name in output_names
            },
            "checkpoint_sha256": dict(sorted(checkpoint_hashes.items())),
            "prediction_freeze_sha256": prediction_freeze_sha,
            "calibration_freeze_sha256": calibration_sha,
            "forbidden_roles_opened": [],
            "complete": True,
        },
    )
    return summary


def _write_failure(output_dir: Path, endpoint: str, error: RuntimeError) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base._atomic_json(
        output_dir / "failure.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "scientific_endpoint": endpoint,
            "validity_passed": False if endpoint == "VALIDITY_FAILURE" else None,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "complete": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--raw-corpus", type=Path, required=True)
    parser.add_argument("--fit-artifact-dir", type=Path, required=True)
    parser.add_argument("--fit-artifact-manifest", type=Path, required=True)
    parser.add_argument("--fit-manifest", type=Path, required=True)
    parser.add_argument("--fit-summary", type=Path, required=True)
    parser.add_argument("--fit-replay-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    args = parser.parse_args()
    try:
        result = run(
            protocol_path=args.protocol,
            corpus_path=args.corpus,
            raw_corpus_path=args.raw_corpus,
            fit_artifact_dir=args.fit_artifact_dir,
            fit_artifact_manifest_path=args.fit_artifact_manifest,
            fit_manifest_path=args.fit_manifest,
            fit_summary_path=args.fit_summary,
            fit_replay_audit_path=args.fit_replay_audit,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            analysis_source_commit=args.analysis_source_commit,
        )
    except (
        FisherCalibrationValidityFailure,
        base.CausalProgramValidityFailure,
        ContextProgramValidityError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        _write_failure(args.output_dir, "VALIDITY_FAILURE", error)
        raise
    except (TechnicalGpuFailure, RuntimeError, OSError) as error:
        _write_failure(args.output_dir, "TECHNICALLY_INCOMPLETE", error)
        raise
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
