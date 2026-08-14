"""Finite selection check for the Fisher-calibrated GPT-2 L10 OV program.

This experiment consumes the hash-frozen, attention-scaled residual
reconstructions written by the completed Fisher calibration experiment.  It
does not regenerate or refit predictions.  For every one of the 64 selection
blocks it compares the unscaled reconstruction with the frozen per-head
Fisher-scaled reconstruction by replacing one natural QK-selected layer-10
edge at a time and running the remaining GPT-2 computation exactly.

The untouched-final, causal-development, and technical-reserve tensor
artifacts have no code path in this runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers

from ovprobe import gpt2_l10_context_program_causal_gpu_experiment as causal


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-fisher-finite-selection-v1"
EXPECTED_ROLE = "selection"
EXPECTED_BLOCKS = 64
QUERY_POSITIONS = (31, 47)
N_HEADS = 12
D_MODEL = 768
TOP_K = 20
TARGET_LAYER = 10
ARMS = ("natural", "ablation", "context_program", "unscaled_program")
REPLACEMENT_ARMS = ARMS[2:]
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 2_026_081_416
SUFFIX_FISHER_NONINFERIORITY_MARGIN = -0.01
CALIBRATION_ANALYSIS_NAME = (
    "gpt2-l10-context-program-fisher-scalar-calibration-v1"
)
CALIBRATION_ENDPOINT = "SELECTION_PROXY_COMPLETE"
CALIBRATION_FINGERPRINT = (
    "11b51bb5898515a1d04705cdccb283d776a7c7a98cecfe5b6d39b580875bac22"
)
BASE_PROGRAM_SHA256 = (
    "437f2eec85f94f704e51896cc8dc074098dfbe31cbcfb0d0d1ce07c90f88d69d"
)
CALIBRATED_PROGRAM_SHA256 = (
    "7467ed58e18a7b26a8d20bb670faffd0823c26f4a8270510afdf5d5b68eca79e"
)
CALIBRATED_PROGRAM_FINGERPRINT = (
    "fb5f5752e2c92b3fbd4f7b1965dc790336d693042c65c263b9c41a19acdae23f"
)
CALIBRATION_MANIFEST_SHA256 = (
    "1caa44a56a89ba6e8085531f920ad94bb089533861679a4f9ffa1bcb32ef8fa5"
)
CALIBRATION_SUMMARY_SHA256 = (
    "b178d90596838fb1f8a3dfce0dbc0405ff5efc1102df8ddd09dd1fe5330f2379"
)
CALIBRATION_FREEZE_SHA256 = (
    "7a45a54c1151b9edab9e5fc36d5768d11ce16dc5c6354686296da4633fa18d3a"
)
PREDICTION_FREEZE_SHA256 = (
    "82a3f297049b265cf4eb4c0375843bb5dabf753890f81b6dad954d7b0039d1dc"
)
FIT_MANIFEST_SHA256 = (
    "fb7f16d1566689697dbd32d798a1cd2a608be384048387d6bd897fde8a65ec4a"
)
CORPUS_SHA256 = (
    "c0e90de8b7dfd21194f86644537ed3e4c83ac2f0307f95bf3d75b246c22b2cc0"
)
RAW_CORPUS_SHA256 = (
    "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
)
EXPECTED_PARTITION_HASH = (
    "6cb2b10dbf919a7bd875fcae73daaba70d329ab2246ab255c5a37f82e3acad98"
)
EXPECTED_SOFTWARE = {
    "numpy": "2.2.6",
    "torch": "2.5.1+cu124",
    "transformers": "5.9.0",
}


class FiniteSelectionValidityFailure(RuntimeError):
    """A frozen-input, numerical, identity, or protocol gate failed."""


class TechnicalGpuFailure(RuntimeError):
    """A narrowly classified CUDA execution failure."""


def _sha256(path: Path) -> str:
    return causal._sha256(path)


def _read_json(path: Path) -> dict[str, Any]:
    return causal._read_json(path)


def _atomic_json(path: Path, value: Any) -> None:
    causal._atomic_json(path, value)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    causal._atomic_csv(path, rows)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return causal._tensor_sha256(tensor)


def _source_hashes(analysis_source_commit: str) -> dict[str, str]:
    causal._validate_commit(analysis_source_commit)
    source_root = Path(__file__).resolve().parent.parent
    if source_root != Path.cwd().resolve() or source_root.name != analysis_source_commit:
        raise FiniteSelectionValidityFailure(
            "executed source is not the commit-named immutable snapshot"
        )
    relatives = (
        "ovprobe/gpt2_l10_context_fisher_finite_selection_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program_causal_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program.py",
        "ovprobe/gpt2_ov.py",
        "code/prepare_gpt2_l10_context_program_corpus.py",
    )
    result: dict[str, str] = {}
    for relative in relatives:
        path = source_root / relative
        if not path.is_file():
            raise FiniteSelectionValidityFailure(f"missing source input: {relative}")
        result[f"source/{relative}"] = _sha256(path)
    return result


def _configure_causal_helpers() -> None:
    # The imported helpers resolve these module globals at call time.  Pinning
    # them here produces the same numerical implementation as the completed
    # causal-development run while reducing the intervention to four arms.
    causal.ARMS = ARMS
    causal.REPLACEMENT_ARMS = REPLACEMENT_ARMS
    causal.PREDICTED_ARMS = REPLACEMENT_ARMS
    causal.CASES_PER_CHUNK = 8
    if (
        causal.ARMS != ARMS
        or causal.REPLACEMENT_ARMS != REPLACEMENT_ARMS
        or causal.PREDICTED_ARMS != REPLACEMENT_ARMS
        or causal.CASES_PER_CHUNK != 8
    ):
        raise FiniteSelectionValidityFailure("finite helper arm configuration failed")


def _validate_protocol_and_corpus(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    source_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], tuple[str, ...]]:
    if _sha256(corpus_path) != CORPUS_SHA256:
        raise FiniteSelectionValidityFailure("corpus manifest changed")
    if _sha256(raw_corpus_path) != RAW_CORPUS_SHA256:
        raise FiniteSelectionValidityFailure("raw corpus changed")
    protocol = _read_json(protocol_path)
    if (
        protocol.get("schema_version") != SCHEMA_VERSION
        or protocol.get("analysis_name") != ANALYSIS_NAME
        or protocol.get("phase") != "development_finite_selection"
        or protocol.get("executed_source_sha256") != source_hashes
        or protocol.get("bootstrap")
        != {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED}
        or protocol.get("intervention", {}).get("arms") != list(ARMS)
        or protocol.get("intervention", {}).get("cases_per_chunk") != 8
        or protocol.get("software") != EXPECTED_SOFTWARE
        or np.__version__ != EXPECTED_SOFTWARE["numpy"]
        or torch.__version__ != EXPECTED_SOFTWARE["torch"]
        or transformers.__version__ != EXPECTED_SOFTWARE["transformers"]
    ):
        raise FiniteSelectionValidityFailure("finite-selection protocol changed")
    gate = protocol.get("finite_selection_gate", {})
    if gate != {
        "direct_fisher_paired_one_sided_95pct_lower": 0.0,
        "direct_kl_paired_one_sided_95pct_lower": 0.0,
        "suffix_fisher_paired_one_sided_95pct_lower": (
            SUFFIX_FISHER_NONINFERIORITY_MARGIN
        ),
        "resampling_unit": "block",
    }:
        raise FiniteSelectionValidityFailure("finite-selection gates changed")
    corpus_spec = protocol.get("corpus", {})
    if (
        corpus_spec.get("manifest_sha256") != CORPUS_SHA256
        or corpus_spec.get("raw_corpus_sha256") != RAW_CORPUS_SHA256
        or corpus_spec.get("authorized_roles") != [EXPECTED_ROLE]
        or corpus_spec.get("forbidden_roles")
        != ["fit", "causal_development", "untouched_final", "technical_reserve"]
        or corpus_spec.get("partition_ordered_token_window_hash_sha256", {}).get(
            EXPECTED_ROLE
        )
        != EXPECTED_PARTITION_HASH
    ):
        raise FiniteSelectionValidityFailure("protocol corpus boundary changed")
    corpus = _read_json(corpus_path)
    if (
        corpus.get("schema_version") != 1
        or corpus.get("protocol_name")
        != "gpt2-l10-context-sparse-program-development-v1"
        or corpus.get("partition_ordered_token_window_hash_sha256", {}).get(
            EXPECTED_ROLE
        )
        != EXPECTED_PARTITION_HASH
    ):
        raise FiniteSelectionValidityFailure("corpus metadata changed")
    blocks = corpus.get("blocks")
    if not isinstance(blocks, list):
        raise FiniteSelectionValidityFailure("corpus block inventory is invalid")
    selected = [block for block in blocks if block.get("role") == EXPECTED_ROLE]
    selected.sort(key=lambda row: int(row["role_index"]))
    block_ids = tuple(str(block["block_id"]) for block in selected)
    if (
        len(selected) != EXPECTED_BLOCKS
        or block_ids != tuple(f"selection_{index:03d}" for index in range(64))
        or [int(block["role_index"]) for block in selected] != list(range(64))
        or any(len(block.get("token_ids", ())) != causal.MAX_SEQ_LEN for block in selected)
        or any(
            causal._token_ids_sha256([int(value) for value in block["token_ids"]])
            != block.get("token_ids_sha256")
            for block in selected
        )
    ):
        raise FiniteSelectionValidityFailure("selection block inventory changed")
    return protocol, {str(block["block_id"]): block for block in selected}, block_ids


def _load_calibrated_program(path: Path) -> tuple[types.ModuleType, dict[int, float]]:
    if _sha256(path) != CALIBRATED_PROGRAM_SHA256:
        raise FiniteSelectionValidityFailure("calibrated program changed")
    source = path.read_text(encoding="utf-8")
    module = types.ModuleType("_frozen_fisher_calibrated_program")
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception as error:
        raise FiniteSelectionValidityFailure(
            f"calibrated program did not load: {type(error).__name__}: {error}"
        ) from error
    raw_scales = getattr(module, "HEAD_SCALE", None)
    scales = (
        {int(key): float(value) for key, value in raw_scales.items()}
        if isinstance(raw_scales, dict)
        else {}
    )
    if (
        getattr(module, "BASE_PROGRAM_SHA256", None) != BASE_PROGRAM_SHA256
        or getattr(module, "CALIBRATION_FINGERPRINT", None)
        != CALIBRATED_PROGRAM_FINGERPRINT
        or getattr(module, "PROGRAM_FINGERPRINT", None)
        != CALIBRATED_PROGRAM_FINGERPRINT
        or set(scales) != set(range(N_HEADS))
        or any(not math.isfinite(value) or not 0.0 <= value <= 2.0 for value in scales.values())
    ):
        raise FiniteSelectionValidityFailure("calibrated program metadata changed")
    return module, scales


def _validate_upstream(
    *,
    protocol: dict[str, Any],
    calibration_artifact_dir: Path,
    calibration_manifest_path: Path,
    fit_artifact_dir: Path,
    fit_manifest_path: Path,
    block_ids: tuple[str, ...],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[int, float],
    dict[str, str],
    dict[str, str],
    dict[str, str],
]:
    if calibration_manifest_path.resolve() != calibration_artifact_dir.resolve() / "manifest.json":
        raise FiniteSelectionValidityFailure("calibration manifest path disagrees")
    if fit_manifest_path.resolve() != fit_artifact_dir.resolve() / "manifest.json":
        raise FiniteSelectionValidityFailure("fit manifest path disagrees")
    pinned = protocol.get("calibration_artifact", {})
    expected_root_hashes = {
        "manifest.json": CALIBRATION_MANIFEST_SHA256,
        "summary.json": CALIBRATION_SUMMARY_SHA256,
        "calibration_freeze.json": CALIBRATION_FREEZE_SHA256,
        "prediction_freeze.json": PREDICTION_FREEZE_SHA256,
        "calibrated_program.py": CALIBRATED_PROGRAM_SHA256,
    }
    if (
        pinned.get("artifact_directory_basename") != calibration_artifact_dir.name
        or pinned.get("sealed_output_sha256") != expected_root_hashes
        or pinned.get("analysis_fingerprint") != CALIBRATION_FINGERPRINT
        or pinned.get("scientific_endpoint") != CALIBRATION_ENDPOINT
    ):
        raise FiniteSelectionValidityFailure("calibration artifact pin changed")
    for name, expected in expected_root_hashes.items():
        if _sha256(calibration_artifact_dir / name) != expected:
            raise FiniteSelectionValidityFailure(f"calibration output changed: {name}")
    manifest = _read_json(calibration_manifest_path)
    summary = _read_json(calibration_artifact_dir / "summary.json")
    calibration_freeze = _read_json(calibration_artifact_dir / "calibration_freeze.json")
    prediction_freeze = _read_json(calibration_artifact_dir / "prediction_freeze.json")
    proxy_checks = summary.get("primary_acceptance", {}).get("checks", {})
    if (
        manifest.get("complete") is not True
        or manifest.get("analysis_name") != CALIBRATION_ANALYSIS_NAME
        or manifest.get("analysis_fingerprint") != CALIBRATION_FINGERPRINT
        or manifest.get("scientific_endpoint") != CALIBRATION_ENDPOINT
        or manifest.get("calibration_freeze_sha256") != CALIBRATION_FREEZE_SHA256
        or manifest.get("prediction_freeze_sha256") != PREDICTION_FREEZE_SHA256
        or summary.get("validity_passed") is not True
        or summary.get("scientific_endpoint") != CALIBRATION_ENDPOINT
        or summary.get("primary_acceptance", {}).get("passed") is not True
        or set(proxy_checks)
        != {
            "absolute_mean_recovery_positive",
            "absolute_one_sided_95pct_lower_positive",
            "mean_paired_gain_at_least_0.01",
            "one_sided_95pct_lower_positive",
        }
        or not all(value is True for value in proxy_checks.values())
        or summary.get("calibration_freeze_sha256") != CALIBRATION_FREEZE_SHA256
        or summary.get("prediction_freeze_sha256") != PREDICTION_FREEZE_SHA256
        or calibration_freeze.get("analysis_fingerprint") != CALIBRATION_FINGERPRINT
        or prediction_freeze.get("analysis_fingerprint") != CALIBRATION_FINGERPRINT
        or calibration_freeze.get("selection_target_artifacts_opened_before_freeze") != 0
        or calibration_freeze.get("forbidden_role_blocks_opened") != 0
        or prediction_freeze.get("target_artifacts_opened_before_freeze") != 0
        or prediction_freeze.get("forbidden_role_blocks_opened") != 0
        or manifest.get("forbidden_roles_opened") != []
        or prediction_freeze.get("roles") != ["fit", "selection"]
        or len(prediction_freeze.get("prediction_checkpoint_sha256", {})) != 576
    ):
        raise FiniteSelectionValidityFailure("completed calibration identity changed")
    for name, expected in expected_root_hashes.items():
        if name == "manifest.json":
            continue
        if manifest.get("outputs_sha256", {}).get(name) != expected:
            raise FiniteSelectionValidityFailure(
                f"calibration manifest binding changed: {name}"
            )
    _, scales = _load_calibrated_program(
        calibration_artifact_dir / "calibrated_program.py"
    )
    frozen_scales = calibration_freeze.get("calibration", {}).get("per_head", {})
    summary_scales = summary.get("calibration", {}).get("per_head", {})
    frozen_scale_values = {
        head: float(frozen_scales.get(str(head), {}).get("scale", math.nan))
        for head in range(N_HEADS)
    }
    summary_scale_values = {
        head: float(summary_scales.get(str(head), {}).get("scale", math.nan))
        for head in range(N_HEADS)
    }
    if any(
        not math.isfinite(frozen_scale_values[head])
        or not math.isfinite(summary_scale_values[head])
        or scales[head] != frozen_scale_values[head]
        or scales[head] != summary_scale_values[head]
        for head in range(N_HEADS)
    ):
        raise FiniteSelectionValidityFailure("frozen head scales disagree")
    fit_pinned = protocol.get("upstream_fit_artifact", {})
    if (
        fit_pinned
        != {
            "artifact_directory_basename": fit_artifact_dir.name,
            "manifest_sha256": FIT_MANIFEST_SHA256,
            "scientific_endpoint": "DEVELOPMENT_PROGRAM_SELECTED",
        }
        or fit_artifact_dir.name != "gpt2_l10_context_program_fit_20260814_003"
        or _sha256(fit_manifest_path) != FIT_MANIFEST_SHA256
    ):
        raise FiniteSelectionValidityFailure("upstream fit manifest changed")
    fit_manifest = _read_json(fit_manifest_path)
    if (
        fit_manifest.get("schema_version") != SCHEMA_VERSION
        or fit_manifest.get("analysis_name")
        != "gpt2-l10-context-sparse-program-fit-v2"
        or fit_manifest.get("analysis_fingerprint")
        != "f0d4ef3b46c233072afd3bc5ce917b64b3b09b6d9a8dc8ea2ddb9bcad450c0b1"
        or fit_manifest.get("scientific_endpoint") != "DEVELOPMENT_PROGRAM_SELECTED"
        or fit_manifest.get("forbidden_roles_opened") != []
        or len(fit_manifest.get("allowed_artifact_sha256", {})) != 576
        or len(fit_manifest.get("target_artifact_sha256", {})) != 576
        or manifest.get("upstream_allowed_artifact_sha256")
        != fit_manifest.get("allowed_artifact_sha256")
        or manifest.get("upstream_target_artifact_sha256")
        != fit_manifest.get("target_artifact_sha256")
    ):
        raise FiniteSelectionValidityFailure("upstream fit binding changed")
    checkpoint_map = manifest.get("checkpoint_sha256", {})
    prediction_map = prediction_freeze.get("prediction_checkpoint_sha256", {})
    allowed_map = fit_manifest.get("allowed_artifact_sha256", {})
    target_map = fit_manifest.get("target_artifact_sha256", {})
    selection_predictions: dict[str, str] = {}
    selection_allowed: dict[str, str] = {}
    selection_targets: dict[str, str] = {}
    for block_id in block_ids:
        prediction_relative = f"checkpoints/predictions/{block_id}.pt"
        allowed_relative = f"artifacts/allowed/{block_id}.pt"
        target_relative = f"artifacts/targets/{block_id}.pt"
        expected_prediction = prediction_map.get(prediction_relative)
        if (
            not isinstance(expected_prediction, str)
            or checkpoint_map.get(prediction_relative) != expected_prediction
            or not isinstance(allowed_map.get(allowed_relative), str)
            or not isinstance(target_map.get(target_relative), str)
        ):
            raise FiniteSelectionValidityFailure(
                f"selection artifact map changed: {block_id}"
            )
        selection_predictions[prediction_relative] = expected_prediction
        selection_allowed[allowed_relative] = allowed_map[allowed_relative]
        selection_targets[target_relative] = target_map[target_relative]
    return (
        manifest,
        summary,
        calibration_freeze,
        scales,
        selection_predictions,
        selection_allowed,
        selection_targets,
    )


def _prepare_cases(
    *,
    block: dict[str, Any],
    prediction_path: Path,
    prediction_sha: str,
    allowed_path: Path,
    allowed_sha: str,
    target_path: Path,
    target_sha: str,
    scales: dict[int, float],
    unembedding: torch.Tensor,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for path, expected in (
        (prediction_path, prediction_sha),
        (allowed_path, allowed_sha),
        (target_path, target_sha),
    ):
        if _sha256(path) != expected:
            raise FiniteSelectionValidityFailure(f"input tensor changed: {path}")
    prediction = torch.load(prediction_path, map_location="cpu", weights_only=True)
    allowed = torch.load(allowed_path, map_location="cpu", weights_only=True)
    target = torch.load(target_path, map_location="cpu", weights_only=True)
    block_id = str(block["block_id"])
    token_ids = [int(value) for value in block["token_ids"]]
    expected_order = [
        (query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)
    ]
    if (
        prediction.get("schema_version") != SCHEMA_VERSION
        or prediction.get("artifact_kind") != "frozen_program_edge_reconstructions"
        or prediction.get("analysis_fingerprint") != CALIBRATION_FINGERPRINT
        or prediction.get("program_artifact_sha256") != BASE_PROGRAM_SHA256
        or prediction.get("block_id") != block_id
        or prediction.get("role") != EXPECTED_ROLE
        or prediction.get("token_ids_sha256") != block["token_ids_sha256"]
        or prediction.get("upstream_allowed_sha256") != allowed_sha
        or prediction.get("reconstructions", torch.empty(0)).shape != (24, D_MODEL)
        or prediction["reconstructions"].dtype != torch.float64
        or not bool(torch.isfinite(prediction["reconstructions"]).all())
        or [(row.get("query_position"), row.get("head")) for row in prediction.get("cases", ())]
        != expected_order
        or allowed.get("artifact_kind") != "allowed_preov_features"
        or allowed.get("block_id") != block_id
        or allowed.get("role") != EXPECTED_ROLE
        or allowed.get("token_ids_sha256") != block["token_ids_sha256"]
        or target.get("artifact_kind") != "target_unit_source_writes"
        or allowed.get("block_key") != target.get("block_key")
        or prediction.get("upstream_block_key") != target.get("block_key")
        or len(allowed.get("cases", ())) != 24
        or len(target.get("cases", ())) != 24
    ):
        raise FiniteSelectionValidityFailure(f"selection tensor identity changed: {block_id}")
    prediction_cases = prediction["cases"]
    allowed_cases = allowed["cases"]
    target_cases = target["cases"]
    if (
        [row.get("case_key") for row in prediction_cases]
        != [row.get("case_key") for row in allowed_cases]
        or [row.get("case_key") for row in prediction_cases]
        != [row.get("case_key") for row in target_cases]
        or [(row.get("query_position"), row.get("head")) for row in allowed_cases]
        != expected_order
    ):
        raise FiniteSelectionValidityFailure(f"case ordering changed: {block_id}")
    support_names = tuple(str(value) for value in allowed.get("support_names", ()))
    if support_names != tuple(causal.SUPPORT_MODES):
        raise FiniteSelectionValidityFailure("support-name order changed")
    output: list[dict[str, Any]] = []
    maximum_target_coordinate_error = 0.0
    maximum_scaled_coordinate_error = 0.0
    for index, (prediction_case, allowed_case, target_case) in enumerate(
        zip(prediction_cases, allowed_cases, target_cases, strict=True)
    ):
        query = int(prediction_case["query_position"])
        head = int(prediction_case["head"])
        source_position = int(prediction_case["source_position"])
        probability = float(prediction_case["attention_probability"])
        mode = str(prediction_case["support_mode"])
        if (
            mode not in support_names
            or not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0
            or not 0 <= source_position < causal.MAX_SEQ_LEN
            or not torch.is_tensor(allowed_case.get("support_token_ids"))
            or allowed_case["support_token_ids"].shape
            != (len(support_names), TOP_K)
            or not torch.is_tensor(allowed_case.get("feature_rows"))
            or allowed_case["feature_rows"].shape
            != (len(support_names), TOP_K, len(causal.FEATURE_NAMES))
            or not torch.is_tensor(target_case.get("unit_write"))
            or target_case["unit_write"].shape != (D_MODEL,)
            or target_case["unit_write"].dtype != torch.float64
            or not torch.is_tensor(target_case.get("coordinates"))
            or target_case["coordinates"].shape != (len(support_names), TOP_K)
            or target_case["coordinates"].dtype != torch.float64
        ):
            raise FiniteSelectionValidityFailure(f"invalid case tensor: {block_id}/{index}")
        mode_index = support_names.index(mode)
        support_ids = allowed_case["support_token_ids"][mode_index].clone()
        if (
            _tensor_sha256(support_ids)
            != prediction_case.get("support_token_ids_sha256")
            or support_ids.dtype != torch.int64
            or bool((support_ids < 0).any())
            or bool((support_ids >= causal.VOCAB_SIZE).any())
        ):
            raise FiniteSelectionValidityFailure(f"support changed: {block_id}/{index}")
        unit_write = target_case["unit_write"].to(device="cuda", dtype=torch.float64)
        natural_edge = unit_write * probability
        unscaled = prediction["reconstructions"][index].to(
            device="cuda", dtype=torch.float64
        )
        calibrated = unscaled * scales[head]
        basis = unembedding[support_ids.to(device="cuda")]
        exact_unit_coordinates = target_case["coordinates"][mode_index].to(
            device="cuda", dtype=torch.float64
        )
        exact_edge_coordinates = exact_unit_coordinates * probability
        observed_exact = basis @ natural_edge
        target_error = float((observed_exact - exact_edge_coordinates).abs().max())
        maximum_target_coordinate_error = max(maximum_target_coordinate_error, target_error)
        unscaled_coordinates = basis @ unscaled
        calibrated_coordinates = basis @ calibrated
        scaled_error = float(
            (calibrated_coordinates - scales[head] * unscaled_coordinates).abs().max()
        )
        maximum_scaled_coordinate_error = max(maximum_scaled_coordinate_error, scaled_error)
        if (
            not bool(torch.isfinite(natural_edge).all())
            or not bool(torch.isfinite(unscaled).all())
            or not bool(torch.isfinite(calibrated).all())
            or target_error > 1e-10
            or scaled_error > 1e-12
        ):
            raise FiniteSelectionValidityFailure(
                f"reconstruction identity failed: {block_id}/{index}"
            )
        feature_sha = _tensor_sha256(allowed_case["feature_rows"][mode_index])
        supports = {
            "context_program": support_ids,
            "unscaled_program": support_ids.clone(),
        }
        reconstructions = {
            "context_program": calibrated,
            "unscaled_program": unscaled,
        }
        predicted_targets = {
            "context_program": calibrated_coordinates,
            "unscaled_program": unscaled_coordinates,
        }
        exact_coordinates = {
            "context_program": exact_edge_coordinates,
            "unscaled_program": exact_edge_coordinates.clone(),
        }
        output.append(
            {
                "query_position": query,
                "head": head,
                "source_position": source_position,
                "source_token_id": token_ids[source_position],
                "attention_probability": probability,
                "support_mode": mode,
                "cyclic_support_mode": mode,
                "basis": causal.BASIS_NAME,
                "supports": supports,
                "feature_rows_sha256": {
                    "context_program": feature_sha,
                    "unscaled_program": feature_sha,
                },
                "vector": natural_edge,
                "unit_write": unit_write,
                "bases": {
                    "context_program": basis,
                    "unscaled_program": basis,
                },
                "exact_edge_coordinates": exact_coordinates,
                "exact_unit_coordinates": {
                    "context_program": exact_unit_coordinates,
                    "unscaled_program": exact_unit_coordinates,
                },
                "predicted_targets": predicted_targets,
                "reconstructions": reconstructions,
            }
        )
    return output, {
        "block_id": block_id,
        "prediction_checkpoint_sha256": prediction_sha,
        "allowed_artifact_sha256": allowed_sha,
        "target_artifact_sha256": target_sha,
        "cases": len(output),
        "maximum_target_coordinate_absolute_error": maximum_target_coordinate_error,
        "maximum_scaled_coordinate_absolute_error": maximum_scaled_coordinate_error,
    }


def _acceptance(paired: dict[str, Any]) -> dict[str, Any]:
    comparison = paired.get("unscaled_program", {})
    direct_fisher = comparison.get("direct_fisher_recovery", {})
    direct_kl = comparison.get("direct_kl_recovery", {})
    suffix_fisher = comparison.get("suffix_fisher_recovery", {})
    values = {
        "direct_fisher": direct_fisher,
        "direct_kl": direct_kl,
        "suffix_fisher": suffix_fisher,
    }
    if any(
        not isinstance(value.get("estimate"), float)
        or not math.isfinite(value["estimate"])
        or not isinstance(value.get("one_sided_lower_95"), float)
        or not math.isfinite(value["one_sided_lower_95"])
        for value in values.values()
    ):
        raise FiniteSelectionValidityFailure("primary paired inference is undefined")
    checks = {
        "direct_fisher_paired_lower_positive": (
            direct_fisher["one_sided_lower_95"] > 0.0
        ),
        "direct_kl_paired_lower_positive": direct_kl["one_sided_lower_95"] > 0.0,
        "suffix_fisher_noninferiority_lower_above_minus_0.01": (
            suffix_fisher["one_sided_lower_95"]
            > SUFFIX_FISHER_NONINFERIORITY_MARGIN
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "paired_calibrated_minus_unscaled": values,
    }


def run(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    calibration_artifact_dir: Path,
    calibration_manifest_path: Path,
    fit_artifact_dir: Path,
    fit_manifest_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FiniteSelectionValidityFailure(
            f"fresh-only run refuses existing output: {output_dir}"
        )
    if not torch.cuda.is_available():
        raise TechnicalGpuFailure("this finite experiment is CUDA-only")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if (
        torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise FiniteSelectionValidityFailure("TF32 was not fully disabled")
    _configure_causal_helpers()
    started = time.monotonic()
    source_hashes = _source_hashes(analysis_source_commit)
    protocol, blocks, block_ids = _validate_protocol_and_corpus(
        protocol_path=protocol_path,
        corpus_path=corpus_path,
        raw_corpus_path=raw_corpus_path,
        source_hashes=source_hashes,
    )
    (
        calibration_manifest,
        calibration_summary,
        calibration_freeze,
        scales,
        prediction_hashes,
        allowed_hashes,
        target_hashes,
    ) = _validate_upstream(
        protocol=protocol,
        calibration_artifact_dir=calibration_artifact_dir,
        calibration_manifest_path=calibration_manifest_path,
        fit_artifact_dir=fit_artifact_dir,
        fit_manifest_path=fit_manifest_path,
        block_ids=block_ids,
    )
    try:
        model_assets = causal._validate_model_assets(cache_dir, protocol)
        model = causal._load_model(cache_dir, local_files_only, torch.float32)
    except RuntimeError as error:
        if "cuda" in str(error).lower() or "out of memory" in str(error).lower():
            raise TechnicalGpuFailure(str(error)) from error
        raise
    unembedding = model.lm_head.weight.detach().double()
    if unembedding.shape != (causal.VOCAB_SIZE, D_MODEL):
        raise FiniteSelectionValidityFailure("unembedding shape changed")
    input_hashes = {
        "protocol": _sha256(protocol_path),
        "corpus": _sha256(corpus_path),
        "raw_corpus": _sha256(raw_corpus_path),
        "calibration_manifest": _sha256(calibration_manifest_path),
        "calibration_summary": _sha256(calibration_artifact_dir / "summary.json"),
        "calibration_freeze": _sha256(
            calibration_artifact_dir / "calibration_freeze.json"
        ),
        "prediction_freeze": _sha256(
            calibration_artifact_dir / "prediction_freeze.json"
        ),
        "calibrated_program": _sha256(
            calibration_artifact_dir / "calibrated_program.py"
        ),
        "fit_manifest": _sha256(fit_manifest_path),
        **source_hashes,
        **{f"model_asset/{name}": value for name, value in model_assets.items()},
    }
    analysis_fingerprint = causal._fingerprint(
        {
            "analysis_name": ANALYSIS_NAME,
            "analysis_source_commit": analysis_source_commit,
            "input_sha256": input_hashes,
        }
    )
    output_dir.mkdir(parents=True)
    _atomic_json(
        output_dir / "config.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "analysis_fingerprint": analysis_fingerprint,
            "analysis_source_commit": analysis_source_commit,
            "input_sha256": input_hashes,
            "protocol": protocol,
            "frozen_head_scales": scales,
            "upstream_calibration_analysis_fingerprint": CALIBRATION_FINGERPRINT,
        },
    )
    _atomic_json(
        output_dir / "analysis_block_selection.json",
        {
            "required_role": EXPECTED_ROLE,
            "analysis_blocks": list(block_ids),
            "independent_blocks": len(block_ids),
            "selection_rule": "all and only the 64 manifest selection blocks",
            "fit_tensor_blocks_used": 0,
            "causal_development_tensor_blocks_used": 0,
            "untouched_final_tensor_blocks_used": 0,
            "technical_reserve_tensor_blocks_used": 0,
        },
    )
    # Rehash every frozen prediction and every allowed-feature artifact before
    # opening even one target tensor in this process.  These predictions were
    # already globally frozen in the upstream calibration run; this second
    # boundary makes the finite-stage target-read order explicit and auditable.
    pretarget_prediction_hashes: dict[str, str] = {}
    pretarget_allowed_hashes: dict[str, str] = {}
    for relative, expected in prediction_hashes.items():
        observed = _sha256(calibration_artifact_dir / relative)
        if observed != expected:
            raise FiniteSelectionValidityFailure(
                f"prediction changed before finite target boundary: {relative}"
            )
        pretarget_prediction_hashes[relative] = observed
    for relative, expected in allowed_hashes.items():
        observed = _sha256(fit_artifact_dir / relative)
        if observed != expected:
            raise FiniteSelectionValidityFailure(
                f"allowed artifact changed before finite target boundary: {relative}"
            )
        pretarget_allowed_hashes[relative] = observed
    input_freeze_path = output_dir / "finite_input_freeze.json"
    _atomic_json(
        input_freeze_path,
        {
            "schema_version": SCHEMA_VERSION,
            "phase": "all_selection_base_reconstructions_and_scales_frozen_before_finite_target_reads",
            "analysis_fingerprint": analysis_fingerprint,
            "calibration_freeze_sha256": CALIBRATION_FREEZE_SHA256,
            "prediction_freeze_sha256": PREDICTION_FREEZE_SHA256,
            "calibrated_program_sha256": CALIBRATED_PROGRAM_SHA256,
            "prediction_checkpoint_sha256": pretarget_prediction_hashes,
            "allowed_artifact_sha256": pretarget_allowed_hashes,
            "selection_target_tensor_reads_before_freeze": 0,
            "forbidden_role_tensor_reads": 0,
        },
    )
    finite_input_freeze_sha256 = _sha256(input_freeze_path)
    case_rows: list[dict[str, Any]] = []
    artifact_audits: list[dict[str, Any]] = []
    identity_audits: list[dict[str, Any]] = []
    runtimes: list[dict[str, Any]] = []
    intervention_hashes: dict[str, str] = {}
    for block_index, block_id in enumerate(block_ids):
        block = blocks[block_id]
        token_ids = [int(value) for value in block["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        prediction_relative = f"checkpoints/predictions/{block_id}.pt"
        allowed_relative = f"artifacts/allowed/{block_id}.pt"
        target_relative = f"artifacts/targets/{block_id}.pt"
        prepared, artifact_audit = _prepare_cases(
            block=block,
            prediction_path=calibration_artifact_dir / prediction_relative,
            prediction_sha=prediction_hashes[prediction_relative],
            allowed_path=fit_artifact_dir / allowed_relative,
            allowed_sha=allowed_hashes[allowed_relative],
            target_path=fit_artifact_dir / target_relative,
            target_sha=target_hashes[target_relative],
            scales=scales,
            unembedding=unembedding,
        )
        artifact_audits.append(artifact_audit)
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline_started = time.monotonic()
            with torch.no_grad():
                baseline = model.transformer(
                    input_ids=input_ids,
                    use_cache=False,
                    output_attentions=False,
                    return_dict=True,
                ).last_hidden_state[0].detach()
            torch.cuda.synchronize()
        except RuntimeError as error:
            if "cuda" in str(error).lower() or "out of memory" in str(error).lower():
                raise TechnicalGpuFailure(str(error)) from error
            raise
        if baseline.shape != (causal.MAX_SEQ_LEN, D_MODEL) or not bool(
            torch.isfinite(baseline).all()
        ):
            raise FiniteSelectionValidityFailure("natural baseline is invalid")
        runtimes.append(
            {
                "phase": "natural_baseline",
                "block_id": block_id,
                "query_position": None,
                "seconds": time.monotonic() - baseline_started,
                "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            }
        )
        for query in QUERY_POSITIONS:
            query_cases = [
                case for case in prepared if int(case["query_position"]) == query
            ]
            if [int(case["head"]) for case in query_cases] != list(range(N_HEADS)):
                raise FiniteSelectionValidityFailure("query/head case order changed")
            checkpoint_path = (
                output_dir / "checkpoints" / f"{block_id}_q{query}.pt"
            )
            try:
                rows, identity, runtime = causal._run_query_interventions(
                    model=model,
                    input_ids=input_ids,
                    token_ids=token_ids,
                    block_id=block_id,
                    baseline=baseline,
                    query=query,
                    cases=query_cases,
                    unembedding=unembedding,
                    checkpoint_path=checkpoint_path,
                )
            except causal.CausalProgramValidityFailure as error:
                raise FiniteSelectionValidityFailure(str(error)) from error
            case_rows.extend(rows)
            identity_audits.append(
                {"block_id": block_id, "query_position": query, **identity}
            )
            runtimes.append({"phase": "finite_intervention", **runtime})
            relative = str(checkpoint_path.relative_to(output_dir))
            intervention_hashes[relative] = str(
                runtime["intervention_checkpoint_sha256"]
            )
        _atomic_json(
            output_dir / "evaluation_progress.json",
            {
                "completed_blocks": block_index + 1,
                "case_metric_rows": len(case_rows),
                "role": EXPECTED_ROLE,
            },
        )
        del prepared, baseline
    expected_case_rows = EXPECTED_BLOCKS * len(QUERY_POSITIONS) * N_HEADS * len(
        REPLACEMENT_ARMS
    )
    if len(case_rows) != expected_case_rows:
        raise FiniteSelectionValidityFailure("finite case-row count changed")
    expected_checkpoints = {
        f"checkpoints/{block_id}_q{query}.pt"
        for block_id in block_ids
        for query in QUERY_POSITIONS
    }
    observed_checkpoints = {
        str(path.relative_to(output_dir))
        for path in (output_dir / "checkpoints").glob("*.pt")
    }
    if set(intervention_hashes) != expected_checkpoints or observed_checkpoints != expected_checkpoints:
        raise FiniteSelectionValidityFailure("intervention checkpoint inventory changed")
    if any(
        _sha256(output_dir / relative) != expected
        for relative, expected in intervention_hashes.items()
    ):
        raise FiniteSelectionValidityFailure("intervention checkpoint changed")
    try:
        block_rows = causal._block_metrics(case_rows, block_ids)
        per_head_rows = causal._per_head_block_metrics(case_rows, block_ids)
        aggregates, paired = causal._aggregate(
            block_rows=block_rows,
            block_ids=block_ids,
            bootstrap_draws=BOOTSTRAP_DRAWS,
            bootstrap_seed=BOOTSTRAP_SEED,
        )
        per_head_summary = causal._aggregate_per_head(
            rows=per_head_rows,
            block_ids=block_ids,
            bootstrap_draws=BOOTSTRAP_DRAWS,
            bootstrap_seed=BOOTSTRAP_SEED,
        )
    except causal.CausalProgramValidityFailure as error:
        raise FiniteSelectionValidityFailure(str(error)) from error
    acceptance = _acceptance(paired)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_indices = rng.integers(
        0, EXPECTED_BLOCKS, size=(BOOTSTRAP_DRAWS, EXPECTED_BLOCKS), endpoint=False
    )
    bootstrap_index_sha = hashlib.sha256(bootstrap_indices.tobytes()).hexdigest()
    numerical_validity = {
        "tf32_disabled": not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "maximum_target_coordinate_absolute_error": max(
            float(row["maximum_target_coordinate_absolute_error"])
            for row in artifact_audits
        ),
        "maximum_scaled_coordinate_absolute_error": max(
            float(row["maximum_scaled_coordinate_absolute_error"])
            for row in artifact_audits
        ),
        "maximum_realized_shift_absolute_error": max(
            float(row["maximum_realized_shift_absolute_error"])
            for row in identity_audits
        ),
        "maximum_realized_shift_relative_l2_error": max(
            float(row["maximum_realized_shift_relative_l2_error"])
            for row in identity_audits
        ),
        "maximum_same_batch_natural_absolute_error": max(
            float(row["maximum_same_batch_natural_absolute_error"])
            for row in identity_audits
        ),
        "maximum_natural_hidden_absolute_error": max(
            float(row["maximum_natural_hidden_absolute_error"])
            for row in identity_audits
        ),
        "minimum_natural_hidden_cosine": min(
            float(row["minimum_natural_hidden_cosine"])
            for row in identity_audits
        ),
        "natural_no_op_nonzero_elements": sum(
            int(row["natural_no_op_nonzero_elements"]) for row in identity_audits
        ),
    }
    _atomic_csv(output_dir / "case_metrics.csv", case_rows)
    _atomic_csv(output_dir / "block_metrics.csv", block_rows)
    _atomic_csv(output_dir / "per_head_block_metrics.csv", per_head_rows)
    _atomic_csv(output_dir / "input_artifact_audit.csv", artifact_audits)
    _atomic_csv(output_dir / "intervention_identity_audit.csv", identity_audits)
    _atomic_csv(output_dir / "runtime.csv", runtimes)
    _atomic_json(
        output_dir / "aggregate.json",
        {"aggregates": aggregates, "paired_contrasts": paired},
    )
    _atomic_json(output_dir / "per_head_summary.json", per_head_summary)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "development_finite_selection",
        "validity_passed": True,
        "scientific_endpoint": (
            "FINITE_SELECTION_METHOD_PASS"
            if acceptance["passed"]
            else "FINITE_SELECTION_METHOD_FAIL"
        ),
        "primary_acceptance": acceptance,
        "aggregates": aggregates,
        "paired_contrasts": paired,
        "program_aliases": {
            "context_program": "frozen_per_head_fisher_calibrated_program",
            "unscaled_program": "same_frozen_base_program_without_scalars",
        },
        "frozen_head_scales": scales,
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "shared_index_matrix_sha256": bootstrap_index_sha,
        },
        "counts": {
            "independent_selection_blocks": EXPECTED_BLOCKS,
            "tokens": EXPECTED_BLOCKS * causal.MAX_SEQ_LEN,
            "qk_selected_edge_cases": EXPECTED_BLOCKS
            * len(QUERY_POSITIONS)
            * N_HEADS,
            "replacement_case_rows": len(case_rows),
            "finite_forward_chunks": sum(
                int(row.get("chunks", 0))
                for row in runtimes
                if row["phase"] == "finite_intervention"
            ),
            "fit_tensor_blocks_used": 0,
            "causal_development_tensor_blocks_used": 0,
            "untouched_final_tensor_blocks_used": 0,
            "technical_reserve_tensor_blocks_used": 0,
        },
        "numerical_validity": numerical_validity,
        "upstream": {
            "calibration_manifest_sha256": CALIBRATION_MANIFEST_SHA256,
            "calibration_analysis_fingerprint": calibration_manifest[
                "analysis_fingerprint"
            ],
            "calibration_proxy_passed": calibration_summary[
                "primary_acceptance"
            ]["passed"],
            "calibration_freeze_sha256": CALIBRATION_FREEZE_SHA256,
            "prediction_freeze_sha256": PREDICTION_FREEZE_SHA256,
            "calibrated_program_sha256": CALIBRATED_PROGRAM_SHA256,
            "base_program_sha256": calibration_freeze["calibrated_program"][
                "base_program_sha256"
            ],
            "finite_input_freeze_sha256": finite_input_freeze_sha256,
            "selection_target_tensor_reads_before_finite_input_freeze": 0,
        },
        "claim_boundary": protocol["claim_boundary"],
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device_name": torch.cuda.get_device_name(0),
            "maximum_peak_allocated_bytes": max(
                int(row["cuda_peak_allocated_bytes"]) for row in runtimes
            ),
        },
    }
    _atomic_json(output_dir / "summary.json", summary)
    output_names = (
        "config.json",
        "analysis_block_selection.json",
        "finite_input_freeze.json",
        "evaluation_progress.json",
        "case_metrics.csv",
        "block_metrics.csv",
        "per_head_block_metrics.csv",
        "input_artifact_audit.csv",
        "intervention_identity_audit.csv",
        "runtime.csv",
        "aggregate.json",
        "per_head_summary.json",
        "summary.json",
    )
    _atomic_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "analysis_fingerprint": analysis_fingerprint,
            "scientific_endpoint": summary["scientific_endpoint"],
            "input_sha256": input_hashes,
            "outputs_sha256": {
                name: _sha256(output_dir / name) for name in output_names
            },
            "intervention_checkpoint_sha256": dict(sorted(intervention_hashes.items())),
            "evaluated_prediction_checkpoint_sha256": prediction_hashes,
            "evaluated_allowed_artifact_sha256": allowed_hashes,
            "evaluated_target_artifact_sha256": target_hashes,
            "finite_input_freeze_sha256": finite_input_freeze_sha256,
            "forbidden_tensor_roles_opened": [],
            "complete": True,
        },
    )
    return summary


def _write_failure(
    *, output_dir: Path, error: RuntimeError, analysis_source_commit: str
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    if summary_path.is_file() and not (output_dir / "manifest.json").is_file():
        os.replace(summary_path, output_dir / "incomplete_summary.json")
    scientific_outputs = sorted(
        path.name
        for path in output_dir.iterdir()
        if path.name
        in {
            "case_metrics.csv",
            "block_metrics.csv",
            "aggregate.json",
            "summary.json",
            "incomplete_summary.json",
            "manifest.json",
        }
    )
    _atomic_json(
        output_dir / "failure.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_source_commit": analysis_source_commit,
            "validity_passed": False,
            "scientific_endpoint": (
                "TECHNICALLY_INCOMPLETE"
                if isinstance(error, TechnicalGpuFailure)
                else "VALIDITY_FAILURE"
            ),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "scientific_outputs_written": scientific_outputs,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--raw-corpus", type=Path, required=True)
    parser.add_argument("--calibration-artifact-dir", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--fit-artifact-dir", type=Path, required=True)
    parser.add_argument("--fit-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    args = parser.parse_args()
    output_preexisted = args.output_dir.exists()
    try:
        result = run(
            protocol_path=args.protocol,
            corpus_path=args.corpus,
            raw_corpus_path=args.raw_corpus,
            calibration_artifact_dir=args.calibration_artifact_dir,
            calibration_manifest_path=args.calibration_manifest,
            fit_artifact_dir=args.fit_artifact_dir,
            fit_manifest_path=args.fit_manifest,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            analysis_source_commit=args.analysis_source_commit,
        )
    except (
        FiniteSelectionValidityFailure,
        causal.CausalProgramValidityFailure,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        if not output_preexisted:
            _write_failure(
                output_dir=args.output_dir,
                error=error,
                analysis_source_commit=args.analysis_source_commit,
            )
        raise
    except (TechnicalGpuFailure, RuntimeError, OSError) as error:
        if not output_preexisted:
            classified = (
                error
                if isinstance(error, TechnicalGpuFailure)
                else TechnicalGpuFailure(str(error))
            )
            _write_failure(
                output_dir=args.output_dir,
                error=classified,
                analysis_source_commit=args.analysis_source_commit,
            )
        raise
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
