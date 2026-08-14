"""One-time untouched-final evaluation of the Fisher-calibrated GPT-2 L10 OV program.

This runner is deliberately restricted to the 64 ``untouched_final`` corpus
blocks.  Phase 1 uses the established causal runner's allowed-only acquisition
path: it captures L10 ``resid_pre`` and QK attention, executes the SHA-pinned
base Python program, and writes prediction checkpoints without exposing V, an
OV write, or any final-model target to experiment code.  A second compact
checkpoint materializes both the unscaled and frozen per-head Fisher-scaled
coordinate predictions.  All 128 prediction checkpoints and all twelve scales
are placed behind one global hash freeze.

Only after that freeze does Phase 2 acquire natural V/OV targets afresh from
the pinned GPT-2 model.  It compares natural, ablation, unscaled-program, and
Fisher-calibrated-program arms through the established exact layer-10
``c_proj`` finite-intervention implementation.  No development, selection, or
technical-reserve target tensor has a code path in this runner.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import time
import types
from collections import defaultdict
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from ovprobe import gpt2_l10_context_program_causal_gpu_experiment as causal


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-fisher-untouched-final-v1"
EXPECTED_ROLE = "untouched_final"
EXPECTED_BLOCKS = 64
EXPECTED_OUTPUT_BASENAME = (
    "gpt2_l10_context_fisher_untouched_final_20260814_001"
)
QUERY_POSITIONS = (31, 47)
N_HEADS = 12
D_MODEL = 768
TOP_K = 20
TARGET_LAYER = 10
PHASE1_ARMS = (
    "natural",
    "ablation",
    "context_program",
    "static_baseline",
    "position_baseline",
    "cyclic_wrong_head",
    "exact_amplitude_same_support_oracle",
)
PHASE1_REPLACEMENT_ARMS = PHASE1_ARMS[2:]
PHASE1_PREDICTED_ARMS = PHASE1_ARMS[2:6]
ARMS = ("natural", "ablation", "context_program", "unscaled_program")
REPLACEMENT_ARMS = ARMS[2:]
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 2_026_081_417
SUFFIX_FISHER_NONINFERIORITY_MARGIN = -0.01

BASE_PROGRAM_SHA256 = (
    "437f2eec85f94f704e51896cc8dc074098dfbe31cbcfb0d0d1ce07c90f88d69d"
)
BASE_PROGRAM_FINGERPRINT = (
    "f0d4ef3b46c233072afd3bc5ce917b64b3b09b6d9a8dc8ea2ddb9bcad450c0b1"
)
CALIBRATION_ANALYSIS_NAME = (
    "gpt2-l10-context-program-fisher-scalar-calibration-v1"
)
CALIBRATION_ANALYSIS_FINGERPRINT = (
    "11b51bb5898515a1d04705cdccb283d776a7c7a98cecfe5b6d39b580875bac22"
)
CALIBRATION_ENDPOINT = "SELECTION_PROXY_COMPLETE"
CALIBRATED_PROGRAM_SHA256 = (
    "7467ed58e18a7b26a8d20bb670faffd0823c26f4a8270510afdf5d5b68eca79e"
)
CALIBRATED_PROGRAM_FINGERPRINT = (
    "fb5f5752e2c92b3fbd4f7b1965dc790336d693042c65c263b9c41a19acdae23f"
)
CALIBRATION_ROOT_SHA256 = {
    "manifest.json": (
        "1caa44a56a89ba6e8085531f920ad94bb089533861679a4f9ffa1bcb32ef8fa5"
    ),
    "summary.json": (
        "b178d90596838fb1f8a3dfce0dbc0405ff5efc1102df8ddd09dd1fe5330f2379"
    ),
    "calibration_freeze.json": (
        "7a45a54c1151b9edab9e5fc36d5768d11ce16dc5c6354686296da4633fa18d3a"
    ),
    "prediction_freeze.json": (
        "82a3f297049b265cf4eb4c0375843bb5dabf753890f81b6dad954d7b0039d1dc"
    ),
    "calibrated_program.py": CALIBRATED_PROGRAM_SHA256,
}
CALIBRATION_ARTIFACT_BASENAME = (
    "gpt2_l10_context_fisher_calibration_20260814_001"
)

FINITE_ANALYSIS_NAME = "gpt2-l10-context-fisher-finite-selection-v1"
FINITE_ANALYSIS_FINGERPRINT = (
    "148f15305b8d81371a873686e2bda1153af8ae1647d2849807d48c00e668d152"
)
FINITE_ENDPOINT = "FINITE_SELECTION_METHOD_PASS"
FINITE_ARTIFACT_BASENAME = (
    "gpt2_l10_context_fisher_finite_selection_20260814_001"
)
FINITE_ROOT_SHA256 = {
    "manifest.json": (
        "5d73d71205b3922085bfe2e99702c7514265297f811357ccc48cb1ecb4791bbe"
    ),
    "summary.json": (
        "ae86f3b9a09214d73de16e7dee2e8e140e2663396f4147303a5812870725f470"
    ),
    "finite_input_freeze.json": (
        "4866f113acc71c11b549823a7c7cddd8535884eedf061babddb5bd3d7727b8d3"
    ),
    "aggregate.json": (
        "e56f055ee5f3f5e8e757b75b252a79946de4dabb7498ceed31b3f0d199589b4a"
    ),
}

CORPUS_SHA256 = (
    "c0e90de8b7dfd21194f86644537ed3e4c83ac2f0307f95bf3d75b246c22b2cc0"
)
RAW_CORPUS_SHA256 = (
    "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
)
EXPECTED_ORDERED_TOKEN_WINDOW_HASH = (
    "edaa7b6743817bed61110b0384f4284a5202a8a8df1ff32301d7fd8456d764d6"
)
EXPECTED_PARTITION_HASHES = {
    "fit": "e17197c5db94afb7f82ff726229a57188023a33c651053488ad4f64d1e5b64d5",
    "selection": "6cb2b10dbf919a7bd875fcae73daaba70d329ab2246ab255c5a37f82e3acad98",
    "causal_development": "55b01c15ac152dc34916ffe82eab55f309cb89722efa1c8b5e535f129d824fe8",
    "untouched_final": "6c526b6ab37fb3c51b4caadbe734b86c3f3b4180cfb71a845886ea4f6bfee44b",
    "technical_reserve": "d0632bdbbb266f5e7b63d4c9d72ceb11a590033d290cfc46142977c5a56e0e91",
}
EXPECTED_SELECTION_FINGERPRINT = (
    "87c14fcbd173b3e8a589a7ab6823452511cc2e478255239646e825a97aa51ccf"
)
EXPECTED_ROLE_COUNTS = {
    "fit": 512,
    "selection": 64,
    "causal_development": 64,
    "untouched_final": 64,
    "technical_reserve": 8,
}
EXPECTED_SOFTWARE = {
    "torch": "2.5.1+cu124",
    "transformers": "5.9.0",
    "numpy": "2.2.6",
    "scikit-learn": "1.6.1",
}
EXPECTED_MODEL_ASSETS = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
}


class UntouchedFinalValidityFailure(RuntimeError):
    """A frozen-input, leakage, identity, numerical, or protocol gate failed."""


class TechnicalGpuFailure(RuntimeError):
    """A narrowly classified CUDA execution failure."""


def _sha256(path: Path) -> str:
    return causal._sha256(path)


def _fingerprint(value: Any) -> str:
    return causal._fingerprint(value)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return causal._tensor_sha256(tensor)


def _token_ids_sha256(token_ids: list[int]) -> str:
    return causal._token_ids_sha256(token_ids)


def _read_json(path: Path) -> dict[str, Any]:
    return causal._read_json(path)


def _atomic_json(path: Path, value: Any) -> None:
    causal._atomic_json(path, value)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    causal._atomic_csv(path, rows)


def _atomic_torch(path: Path, value: Any) -> None:
    causal._atomic_torch(path, value)


def _source_hashes(analysis_source_commit: str) -> dict[str, str]:
    causal._validate_commit(analysis_source_commit)
    source_root = Path(__file__).resolve().parent.parent
    if source_root != Path.cwd().resolve() or source_root.name != analysis_source_commit:
        raise UntouchedFinalValidityFailure(
            "executed source is not the commit-named immutable snapshot"
        )
    relatives = (
        "ovprobe/gpt2_l10_context_fisher_untouched_final_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program_causal_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program.py",
        "ovprobe/gpt2_ov.py",
        "code/prepare_gpt2_l10_context_program_corpus.py",
    )
    result: dict[str, str] = {}
    for relative in relatives:
        path = source_root / relative
        if not path.is_file():
            raise UntouchedFinalValidityFailure(f"missing source input: {relative}")
        result[f"source/{relative}"] = _sha256(path)
    return result


def _configure_phase1_helpers() -> None:
    causal.ARMS = PHASE1_ARMS
    causal.REPLACEMENT_ARMS = PHASE1_REPLACEMENT_ARMS
    causal.PREDICTED_ARMS = PHASE1_PREDICTED_ARMS
    causal.CASES_PER_CHUNK = 8
    if (
        causal.ARMS != PHASE1_ARMS
        or causal.REPLACEMENT_ARMS != PHASE1_REPLACEMENT_ARMS
        or causal.PREDICTED_ARMS != PHASE1_PREDICTED_ARMS
        or causal.CASES_PER_CHUNK != 8
    ):
        raise UntouchedFinalValidityFailure("phase-1 helper configuration failed")


def _configure_finite_helpers() -> None:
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
        raise UntouchedFinalValidityFailure("finite helper configuration failed")


def _validate_protocol_and_corpus(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    source_hashes: dict[str, str],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], tuple[str, ...]]:
    if output_dir.name != EXPECTED_OUTPUT_BASENAME:
        raise UntouchedFinalValidityFailure(
            "output directory is not the one-time protocol-authorized basename"
        )
    if _sha256(corpus_path) != CORPUS_SHA256:
        raise UntouchedFinalValidityFailure("corpus manifest changed")
    if _sha256(raw_corpus_path) != RAW_CORPUS_SHA256:
        raise UntouchedFinalValidityFailure("raw corpus changed")
    protocol = _read_json(protocol_path)
    observed_software = {
        package: importlib.metadata.version(package) for package in EXPECTED_SOFTWARE
    }
    if (
        protocol.get("schema_version") != SCHEMA_VERSION
        or protocol.get("analysis_name") != ANALYSIS_NAME
        or protocol.get("phase") != "one_time_untouched_final"
        or protocol.get("executed_source_sha256") != source_hashes
        or protocol.get("software") != EXPECTED_SOFTWARE
        or observed_software != EXPECTED_SOFTWARE
        or protocol.get("bootstrap")
        != {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED}
        or protocol.get("intervention", {}).get("arms") != list(ARMS)
        or protocol.get("intervention", {}).get("cases_per_chunk") != 8
        or protocol.get("one_time_evaluation", {}).get(
            "authorized_output_directory_basename"
        )
        != EXPECTED_OUTPUT_BASENAME
        or protocol.get("one_time_evaluation", {}).get("terminal_endpoints")
        != {
            "pass": "UNTOUCHED_FINAL_CONFIRMATORY_PASS",
            "fail": "UNTOUCHED_FINAL_CONFIRMATORY_FAIL",
        }
        or protocol.get("leakage_firewall", {}).get(
            "expected_checkpoint_inventory"
        )
        != {
            "base_prediction": 64,
            "final_prediction": 64,
            "pre_target_total_pt_files": 128,
            "fresh_target": 64,
            "finite_intervention": 128,
            "total_pt_files": 320,
        }
    ):
        raise UntouchedFinalValidityFailure("untouched-final protocol changed")
    model = protocol.get("model", {})
    if (
        model.get("id") != causal.MODEL_ID
        or model.get("revision") != causal.MODEL_REVISION
        or model.get("layer") != TARGET_LAYER
        or model.get("queries") != list(QUERY_POSITIONS)
        or model.get("asset_sha256") != EXPECTED_MODEL_ASSETS
    ):
        raise UntouchedFinalValidityFailure("model protocol changed")
    expected_gate = {
        "absolute_calibrated_direct_fisher_one_sided_95pct_lower": 0.0,
        "absolute_calibrated_direct_kl_one_sided_95pct_lower": 0.0,
        "absolute_calibrated_suffix_fisher_one_sided_95pct_lower": 0.0,
        "paired_direct_fisher_one_sided_95pct_lower": 0.0,
        "paired_direct_kl_one_sided_95pct_lower": 0.0,
        "paired_suffix_fisher_one_sided_95pct_lower": (
            SUFFIX_FISHER_NONINFERIORITY_MARGIN
        ),
        "resampling_unit": "block",
    }
    if protocol.get("untouched_final_gate") != expected_gate:
        raise UntouchedFinalValidityFailure("untouched-final gates changed")
    expected_semantics = {
        "basis": causal.BASIS_NAME,
        "decoder": "fp64_thin_qr_minimum_norm",
        "maximum_basis_condition": causal.MAX_BASIS_CONDITION,
        "mixed_support_rule": causal.MIXED_SUPPORT_RULE,
        "rank_relative_tolerance": causal.RANK_RELATIVE_TOLERANCE,
        "reads_final_output_probabilities": False,
        "reads_natural_ov_as_input": False,
        "source_rule": "qk_argmax_attention",
        "supports": list(causal.SUPPORT_MODES),
        "top_k": TOP_K,
        "unit_target": "V_source_head @ W_O_head",
    }
    if protocol.get("program", {}).get("semantics") != expected_semantics:
        raise UntouchedFinalValidityFailure("program semantics changed")
    program_artifact = protocol.get("program_artifact", {})
    if (
        program_artifact.get("sha256") != BASE_PROGRAM_SHA256
        or program_artifact.get("program_fingerprint")
        != BASE_PROGRAM_FINGERPRINT
    ):
        raise UntouchedFinalValidityFailure("base program pin changed")
    corpus_spec = protocol.get("corpus", {})
    if (
        corpus_spec.get("manifest_sha256") != CORPUS_SHA256
        or corpus_spec.get("raw_corpus_sha256") != RAW_CORPUS_SHA256
        or corpus_spec.get("schema_version") != SCHEMA_VERSION
        or corpus_spec.get("protocol_name")
        != "gpt2-l10-context-sparse-program-development-v1"
        or corpus_spec.get("analysis_role") != EXPECTED_ROLE
        or corpus_spec.get("authorized_roles") != [EXPECTED_ROLE]
        or corpus_spec.get("forbidden_roles")
        != ["fit", "selection", "causal_development", "technical_reserve"]
        or corpus_spec.get("role_counts") != EXPECTED_ROLE_COUNTS
        or corpus_spec.get("ordered_token_window_hash_sha256")
        != EXPECTED_ORDERED_TOKEN_WINDOW_HASH
        or corpus_spec.get("partition_ordered_token_window_hash_sha256")
        != EXPECTED_PARTITION_HASHES
        or corpus_spec.get("selection_fingerprint")
        != EXPECTED_SELECTION_FINGERPRINT
    ):
        raise UntouchedFinalValidityFailure("protocol corpus boundary changed")
    corpus = _read_json(corpus_path)
    causal._validate_selection_fingerprint(corpus)
    if (
        corpus.get("schema_version") != SCHEMA_VERSION
        or corpus.get("protocol_name")
        != "gpt2-l10-context-sparse-program-development-v1"
        or corpus.get("ordered_token_window_hash_sha256")
        != EXPECTED_ORDERED_TOKEN_WINDOW_HASH
        or corpus.get("partition_ordered_token_window_hash_sha256")
        != EXPECTED_PARTITION_HASHES
        or corpus.get("selection_fingerprint") != EXPECTED_SELECTION_FINGERPRINT
    ):
        raise UntouchedFinalValidityFailure("corpus metadata changed")
    raw_blocks = corpus.get("blocks")
    if not isinstance(raw_blocks, list):
        raise UntouchedFinalValidityFailure("corpus block inventory is invalid")
    counts: dict[str, int] = defaultdict(int)
    all_ids: set[str] = set()
    selected: list[dict[str, Any]] = []
    selected_token_hashes: set[str] = set()
    for block in raw_blocks:
        if not isinstance(block, dict):
            raise UntouchedFinalValidityFailure("corpus block is not an object")
        role = str(block.get("role"))
        block_id = str(block.get("block_id"))
        if (
            role not in EXPECTED_ROLE_COUNTS
            or block_id in all_ids
            or not block_id.startswith(role + "_")
        ):
            raise UntouchedFinalValidityFailure("corpus role or ID inventory changed")
        all_ids.add(block_id)
        counts[role] += 1
        if role != EXPECTED_ROLE:
            continue
        token_ids = [int(value) for value in block.get("token_ids", ())]
        token_hash = _token_ids_sha256(token_ids)
        if (
            len(token_ids) != causal.MAX_SEQ_LEN
            or token_hash != block.get("token_ids_sha256")
            or token_hash in selected_token_hashes
        ):
            raise UntouchedFinalValidityFailure(
                f"invalid untouched-final block: {block_id}"
            )
        selected_token_hashes.add(token_hash)
        selected.append(block)
    selected.sort(key=lambda row: int(row["role_index"]))
    block_ids = tuple(str(block["block_id"]) for block in selected)
    if (
        dict(counts) != EXPECTED_ROLE_COUNTS
        or len(selected) != EXPECTED_BLOCKS
        or block_ids
        != tuple(f"untouched_final_{index:03d}" for index in range(EXPECTED_BLOCKS))
        or [int(block["role_index"]) for block in selected]
        != list(range(EXPECTED_BLOCKS))
        or corpus_spec.get("analysis_blocks") != list(block_ids)
    ):
        raise UntouchedFinalValidityFailure("untouched-final inventory changed")
    return protocol, {str(block["block_id"]): block for block in selected}, block_ids


def _load_calibrated_scales(
    path: Path,
) -> tuple[types.ModuleType, dict[int, float]]:
    if _sha256(path) != CALIBRATED_PROGRAM_SHA256:
        raise UntouchedFinalValidityFailure("calibrated program changed")
    module = types.ModuleType("_frozen_fisher_calibrated_program")
    source = path.read_text(encoding="utf-8")
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception as error:
        raise UntouchedFinalValidityFailure(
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
        or getattr(module, "BASE_PROGRAM_FINGERPRINT", None)
        != BASE_PROGRAM_FINGERPRINT
        or getattr(module, "CALIBRATION_FINGERPRINT", None)
        != CALIBRATED_PROGRAM_FINGERPRINT
        or getattr(module, "PROGRAM_FINGERPRINT", None)
        != CALIBRATED_PROGRAM_FINGERPRINT
        or set(scales) != set(range(N_HEADS))
        or any(
            not math.isfinite(value) or not 0.0 < value <= 2.0
            for value in scales.values()
        )
    ):
        raise UntouchedFinalValidityFailure("calibrated program metadata changed")
    return module, scales


def _validate_evidence_and_scales(
    *,
    protocol: dict[str, Any],
    calibration_artifact_dir: Path,
    calibration_manifest_path: Path,
    finite_artifact_dir: Path,
    finite_manifest_path: Path,
) -> tuple[types.ModuleType, dict[int, float], dict[str, Any]]:
    if (
        calibration_manifest_path.resolve()
        != calibration_artifact_dir.resolve() / "manifest.json"
        or finite_manifest_path.resolve()
        != finite_artifact_dir.resolve() / "manifest.json"
    ):
        raise UntouchedFinalValidityFailure("evidence manifest path disagrees")
    calibration_spec = protocol.get("calibration_artifact", {})
    if calibration_spec != {
        "analysis_fingerprint": CALIBRATION_ANALYSIS_FINGERPRINT,
        "artifact_directory_basename": CALIBRATION_ARTIFACT_BASENAME,
        "scientific_endpoint": CALIBRATION_ENDPOINT,
        "sealed_output_sha256": CALIBRATION_ROOT_SHA256,
    } or calibration_artifact_dir.name != CALIBRATION_ARTIFACT_BASENAME:
        raise UntouchedFinalValidityFailure("calibration artifact pin changed")
    finite_spec = protocol.get("finite_selection_evidence", {})
    if finite_spec != {
        "analysis_fingerprint": FINITE_ANALYSIS_FINGERPRINT,
        "artifact_directory_basename": FINITE_ARTIFACT_BASENAME,
        "scientific_endpoint": FINITE_ENDPOINT,
        "sealed_output_sha256": FINITE_ROOT_SHA256,
    } or finite_artifact_dir.name != FINITE_ARTIFACT_BASENAME:
        raise UntouchedFinalValidityFailure("finite-selection evidence pin changed")
    for root, expected_map in (
        (calibration_artifact_dir, CALIBRATION_ROOT_SHA256),
        (finite_artifact_dir, FINITE_ROOT_SHA256),
    ):
        for name, expected in expected_map.items():
            if _sha256(root / name) != expected:
                raise UntouchedFinalValidityFailure(f"sealed evidence changed: {root.name}/{name}")

    calibration_manifest = _read_json(calibration_manifest_path)
    calibration_summary = _read_json(calibration_artifact_dir / "summary.json")
    calibration_freeze = _read_json(
        calibration_artifact_dir / "calibration_freeze.json"
    )
    calibration_prediction_freeze = _read_json(
        calibration_artifact_dir / "prediction_freeze.json"
    )
    calibration_checks = calibration_summary.get("primary_acceptance", {}).get(
        "checks", {}
    )
    if (
        calibration_manifest.get("complete") is not True
        or calibration_manifest.get("analysis_name") != CALIBRATION_ANALYSIS_NAME
        or calibration_manifest.get("analysis_fingerprint")
        != CALIBRATION_ANALYSIS_FINGERPRINT
        or calibration_manifest.get("scientific_endpoint") != CALIBRATION_ENDPOINT
        or calibration_manifest.get("forbidden_roles_opened") != []
        or calibration_summary.get("validity_passed") is not True
        or calibration_summary.get("scientific_endpoint") != CALIBRATION_ENDPOINT
        or calibration_summary.get("primary_acceptance", {}).get("passed")
        is not True
        or set(calibration_checks)
        != {
            "absolute_mean_recovery_positive",
            "absolute_one_sided_95pct_lower_positive",
            "mean_paired_gain_at_least_0.01",
            "one_sided_95pct_lower_positive",
        }
        or not all(value is True for value in calibration_checks.values())
        or calibration_freeze.get("selection_target_artifacts_opened_before_freeze")
        != 0
        or calibration_freeze.get("forbidden_role_blocks_opened") != 0
        or calibration_prediction_freeze.get("target_artifacts_opened_before_freeze")
        != 0
        or calibration_prediction_freeze.get("forbidden_role_blocks_opened") != 0
    ):
        raise UntouchedFinalValidityFailure("completed calibration evidence changed")
    calibrated_program, scales = _load_calibrated_scales(
        calibration_artifact_dir / "calibrated_program.py"
    )
    frozen_scales = calibration_freeze.get("calibration", {}).get("per_head", {})
    summary_scales = calibration_summary.get("calibration", {}).get("per_head", {})
    if any(
        scales[head]
        != float(frozen_scales.get(str(head), {}).get("scale", math.nan))
        or scales[head]
        != float(summary_scales.get(str(head), {}).get("scale", math.nan))
        for head in range(N_HEADS)
    ):
        raise UntouchedFinalValidityFailure("calibration scale bindings disagree")

    finite_manifest = _read_json(finite_manifest_path)
    finite_summary = _read_json(finite_artifact_dir / "summary.json")
    finite_freeze = _read_json(finite_artifact_dir / "finite_input_freeze.json")
    finite_checks = finite_summary.get("primary_acceptance", {}).get("checks", {})
    if (
        finite_manifest.get("complete") is not True
        or finite_manifest.get("analysis_name") != FINITE_ANALYSIS_NAME
        or finite_manifest.get("analysis_fingerprint") != FINITE_ANALYSIS_FINGERPRINT
        or finite_manifest.get("scientific_endpoint") != FINITE_ENDPOINT
        or finite_manifest.get("forbidden_tensor_roles_opened") != []
        or finite_manifest.get("finite_input_freeze_sha256")
        != FINITE_ROOT_SHA256["finite_input_freeze.json"]
        or finite_manifest.get("outputs_sha256", {}).get("summary.json")
        != FINITE_ROOT_SHA256["summary.json"]
        or finite_manifest.get("outputs_sha256", {}).get("aggregate.json")
        != FINITE_ROOT_SHA256["aggregate.json"]
        or finite_summary.get("validity_passed") is not True
        or finite_summary.get("scientific_endpoint") != FINITE_ENDPOINT
        or finite_summary.get("primary_acceptance", {}).get("passed") is not True
        or finite_summary.get("bootstrap", {}).get("draws") != 20_000
        or finite_summary.get("bootstrap", {}).get("seed") != 2_026_081_416
        or finite_summary.get("counts", {}).get("independent_selection_blocks") != 64
        or set(finite_checks)
        != {
            "direct_fisher_paired_lower_positive",
            "direct_kl_paired_lower_positive",
            "suffix_fisher_noninferiority_lower_above_minus_0.01",
        }
        or not all(value is True for value in finite_checks.values())
        or finite_freeze.get("selection_target_tensor_reads_before_freeze") != 0
        or finite_freeze.get("forbidden_role_tensor_reads") != 0
        or finite_freeze.get("calibrated_program_sha256")
        != CALIBRATED_PROGRAM_SHA256
    ):
        raise UntouchedFinalValidityFailure("finite-selection pass evidence changed")
    finite_scales = finite_summary.get("frozen_head_scales", {})
    if any(float(finite_scales.get(str(head), math.nan)) != scales[head] for head in range(N_HEADS)):
        raise UntouchedFinalValidityFailure("finite-selection scales disagree")
    return calibrated_program, scales, {
        "calibration_analysis_fingerprint": CALIBRATION_ANALYSIS_FINGERPRINT,
        "calibration_manifest_sha256": CALIBRATION_ROOT_SHA256["manifest.json"],
        "calibration_program_sha256": CALIBRATED_PROGRAM_SHA256,
        "finite_selection_analysis_fingerprint": FINITE_ANALYSIS_FINGERPRINT,
        "finite_selection_manifest_sha256": FINITE_ROOT_SHA256["manifest.json"],
        "finite_selection_summary_sha256": FINITE_ROOT_SHA256["summary.json"],
        "finite_selection_input_freeze_sha256": FINITE_ROOT_SHA256[
            "finite_input_freeze.json"
        ],
        "finite_selection_passed": True,
    }


def _write_final_prediction_checkpoint(
    *,
    prepared: dict[str, Any],
    base_checkpoint_sha256: str,
    block_id: str,
    token_ids: list[int],
    program_metadata: dict[str, Any],
    calibrated_program: types.ModuleType,
    scales: dict[int, float],
    checkpoint_path: Path,
) -> tuple[str, dict[str, Any]]:
    expected_order = [
        (query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)
    ]
    if [
        (int(case["query_position"]), int(case["head"]))
        for case in prepared.get("cases", ())
    ] != expected_order:
        raise UntouchedFinalValidityFailure("phase-1 prediction order changed")
    checkpoint_cases: list[dict[str, Any]] = []
    for case in prepared["cases"]:
        query = int(case["query_position"])
        head = int(case["head"])
        support = case["supports"]["context_program"].detach().cpu().clone()
        unscaled = (
            case["unit_predictions"]["context_program"]
            .detach()
            .cpu()
            .to(dtype=torch.float64)
            .clone()
        )
        calibrated = unscaled * scales[head]
        feature_rows = [dict(row) for row in case["feature_rows"]["context_program"]]
        feature_sha = str(case["feature_rows_sha256"]["context_program"])
        frozen_rows = tuple(MappingProxyType(dict(row)) for row in feature_rows)
        calibrated_program_output = causal._validated_prediction_vector(
            calibrated_program.predict_feature_rows(head, frozen_rows),
            name="calibrated_predict_feature_rows",
            head=head,
        )
        if (
            support.shape != (TOP_K,)
            or support.dtype != torch.int64
            or unscaled.shape != (TOP_K,)
            or unscaled.dtype != torch.float64
            or not bool(torch.isfinite(unscaled).all())
            or not bool(torch.isfinite(calibrated).all())
            or _tensor_sha256(support)
            != case["support_sha256"]["context_program"]
            or _tensor_sha256(unscaled)
            != case["unit_prediction_sha256"]["context_program"]
            or _fingerprint(feature_rows) != feature_sha
            or not torch.equal(calibrated_program_output, calibrated)
        ):
            raise UntouchedFinalValidityFailure(
                f"base prediction changed while freezing: {block_id}/q{query}/h{head}"
            )
        checkpoint_cases.append(
            {
                "query_position": query,
                "head": head,
                "source_position": int(case["source_position"]),
                "source_token_id": int(case["source_token_id"]),
                "attention_probability": float(case["attention_probability"]),
                "support_mode": str(case["support_mode"]),
                "support_token_ids": support,
                "support_token_ids_sha256": _tensor_sha256(support),
                "feature_rows": feature_rows,
                "feature_rows_sha256": feature_sha,
                "unscaled_unit_coordinates": unscaled,
                "unscaled_unit_coordinates_sha256": _tensor_sha256(unscaled),
                "calibrated_unit_coordinates": calibrated,
                "calibrated_unit_coordinates_sha256": _tensor_sha256(calibrated),
                "frozen_head_scale": scales[head],
                "synthesized_pairs_sha256": case["synthesized_pairs_sha256"],
            }
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": "pre_target_unscaled_and_calibrated_prediction_freeze",
        "role": EXPECTED_ROLE,
        "block_id": block_id,
        "input_ids_sha256": _token_ids_sha256(token_ids),
        "base_prediction_checkpoint_sha256": base_checkpoint_sha256,
        "base_program_sha256": BASE_PROGRAM_SHA256,
        "base_program_fingerprint": BASE_PROGRAM_FINGERPRINT,
        "calibrated_program_sha256": CALIBRATED_PROGRAM_SHA256,
        "calibrated_program_fingerprint": CALIBRATED_PROGRAM_FINGERPRINT,
        "frozen_head_scales": scales,
        "frozen_head_scales_fingerprint": _fingerprint(scales),
        "basis": causal.BASIS_NAME,
        "resid_pre_sha256": prepared["resid_pre_sha256"],
        "qk_slice_sha256": prepared["qk_slice_sha256"],
        "target_captures_before_checkpoint": 0,
        "cases": checkpoint_cases,
    }
    _atomic_torch(checkpoint_path, payload)
    checkpoint_sha = _sha256(checkpoint_path)
    return checkpoint_sha, {
        "block_id": block_id,
        "base_prediction_checkpoint_sha256": base_checkpoint_sha256,
        "final_prediction_checkpoint_sha256": checkpoint_sha,
        "prediction_cases": len(checkpoint_cases),
        "unscaled_coordinate_vectors": len(checkpoint_cases),
        "calibrated_coordinate_vectors": len(checkpoint_cases),
        "calibrated_program_exact_replay_vectors": len(checkpoint_cases),
        "target_captures": 0,
    }


def _reload_final_prediction_checkpoint(
    *,
    checkpoint_path: Path,
    expected_checkpoint_sha256: str,
    expected_base_checkpoint_sha256: str,
    block_id: str,
    token_ids: list[int],
    program_metadata: dict[str, Any],
    scales: dict[int, float],
) -> dict[str, Any]:
    if _sha256(checkpoint_path) != expected_checkpoint_sha256:
        raise UntouchedFinalValidityFailure(
            f"final prediction checkpoint changed: {block_id}"
        )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("phase")
        != "pre_target_unscaled_and_calibrated_prediction_freeze"
        or payload.get("role") != EXPECTED_ROLE
        or payload.get("block_id") != block_id
        or payload.get("input_ids_sha256") != _token_ids_sha256(token_ids)
        or payload.get("base_prediction_checkpoint_sha256")
        != expected_base_checkpoint_sha256
        or payload.get("base_program_sha256") != BASE_PROGRAM_SHA256
        or payload.get("base_program_fingerprint") != BASE_PROGRAM_FINGERPRINT
        or payload.get("calibrated_program_sha256") != CALIBRATED_PROGRAM_SHA256
        or payload.get("calibrated_program_fingerprint")
        != CALIBRATED_PROGRAM_FINGERPRINT
        or payload.get("frozen_head_scales") != scales
        or payload.get("frozen_head_scales_fingerprint") != _fingerprint(scales)
        or payload.get("basis") != causal.BASIS_NAME
        or payload.get("target_captures_before_checkpoint") != 0
        or program_metadata.get("artifact_sha256") != BASE_PROGRAM_SHA256
        or program_metadata.get("program_fingerprint") != BASE_PROGRAM_FINGERPRINT
    ):
        raise UntouchedFinalValidityFailure(
            f"final prediction checkpoint identity changed: {block_id}"
        )
    qk_hashes = payload.get("qk_slice_sha256")
    resid_hash = payload.get("resid_pre_sha256")
    if (
        not isinstance(resid_hash, str)
        or len(resid_hash) != 64
        or not isinstance(qk_hashes, dict)
        or set(qk_hashes) != {str(query) for query in QUERY_POSITIONS}
        or any(not isinstance(value, str) or len(value) != 64 for value in qk_hashes.values())
    ):
        raise UntouchedFinalValidityFailure(
            f"allowed-state hash inventory changed: {block_id}"
        )
    raw_cases = payload.get("cases")
    expected_order = [
        (query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)
    ]
    if (
        not isinstance(raw_cases, list)
        or len(raw_cases) != len(expected_order)
        or [
            (int(case.get("query_position", -1)), int(case.get("head", -1)))
            for case in raw_cases
            if isinstance(case, dict)
        ]
        != expected_order
    ):
        raise UntouchedFinalValidityFailure(
            f"final prediction case order changed: {block_id}"
        )
    cases: list[dict[str, Any]] = []
    frozen_modes = program_metadata["support_mode_by_head"]
    for case in raw_cases:
        query = int(case["query_position"])
        head = int(case["head"])
        source = int(case.get("source_position", -1))
        probability = float(case.get("attention_probability", math.nan))
        support = case.get("support_token_ids")
        feature_rows = case.get("feature_rows")
        unscaled = case.get("unscaled_unit_coordinates")
        calibrated = case.get("calibrated_unit_coordinates")
        if (
            not 0 <= source <= query
            or int(case.get("source_token_id", -1)) != token_ids[source]
            or not math.isfinite(probability)
            or not 0.0 < probability <= 1.0
            or case.get("support_mode") != frozen_modes[head]
            or case.get("frozen_head_scale") != scales[head]
            or not torch.is_tensor(support)
            or support.shape != (TOP_K,)
            or support.dtype != torch.int64
            or len(set(int(value) for value in support)) != TOP_K
            or bool((support < 0).any())
            or bool((support >= causal.VOCAB_SIZE).any())
            or _tensor_sha256(support)
            != case.get("support_token_ids_sha256")
            or not isinstance(feature_rows, list)
            or len(feature_rows) != TOP_K
            or _fingerprint(feature_rows) != case.get("feature_rows_sha256")
            or not torch.is_tensor(unscaled)
            or unscaled.shape != (TOP_K,)
            or unscaled.dtype != torch.float64
            or not bool(torch.isfinite(unscaled).all())
            or _tensor_sha256(unscaled)
            != case.get("unscaled_unit_coordinates_sha256")
            or not torch.is_tensor(calibrated)
            or calibrated.shape != (TOP_K,)
            or calibrated.dtype != torch.float64
            or not bool(torch.isfinite(calibrated).all())
            or _tensor_sha256(calibrated)
            != case.get("calibrated_unit_coordinates_sha256")
            or not torch.equal(calibrated, unscaled * scales[head])
        ):
            raise UntouchedFinalValidityFailure(
                f"frozen final prediction changed: {block_id}/q{query}/h{head}"
            )
        expected_synthesis = _fingerprint(
            [
                [int(token_id), float(coordinate)]
                for token_id, coordinate in zip(support, unscaled, strict=True)
            ]
        )
        if case.get("synthesized_pairs_sha256") != expected_synthesis:
            raise UntouchedFinalValidityFailure(
                f"base synthesized pairs changed: {block_id}/q{query}/h{head}"
            )
        cases.append(
            {
                "query_position": query,
                "head": head,
                "source_position": source,
                "source_token_id": token_ids[source],
                "attention_probability": probability,
                "support_mode": str(case["support_mode"]),
                "support_token_ids": support,
                "support_token_ids_sha256": case["support_token_ids_sha256"],
                "feature_rows_sha256": str(case["feature_rows_sha256"]),
                "unscaled_unit_coordinates": unscaled,
                "unscaled_unit_coordinates_sha256": case[
                    "unscaled_unit_coordinates_sha256"
                ],
                "calibrated_unit_coordinates": calibrated,
                "calibrated_unit_coordinates_sha256": case[
                    "calibrated_unit_coordinates_sha256"
                ],
                "frozen_head_scale": scales[head],
            }
        )
    return {
        "resid_pre_sha256": resid_hash,
        "qk_slice_sha256": qk_hashes,
        "cases": cases,
        "checkpoint_sha256": expected_checkpoint_sha256,
    }


def _prepare_final_reconstructions(
    *,
    cases: list[dict[str, Any]],
    targets: dict[tuple[int, int], dict[str, Any]],
    unembedding: torch.Tensor,
    scales: dict[int, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prepared: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for case in cases:
        query = int(case["query_position"])
        head = int(case["head"])
        support_cpu = case["support_token_ids"]
        unscaled_unit_cpu = case["unscaled_unit_coordinates"]
        calibrated_unit_cpu = case["calibrated_unit_coordinates"]
        if (
            _tensor_sha256(support_cpu) != case["support_token_ids_sha256"]
            or _tensor_sha256(unscaled_unit_cpu)
            != case["unscaled_unit_coordinates_sha256"]
            or _tensor_sha256(calibrated_unit_cpu)
            != case["calibrated_unit_coordinates_sha256"]
            or not torch.equal(calibrated_unit_cpu, unscaled_unit_cpu * scales[head])
        ):
            raise UntouchedFinalValidityFailure(
                "in-memory prediction changed after global freeze"
            )
        target = targets[(query, head)]
        natural_edge = target["edge"].to(device="cuda", dtype=torch.float64)
        natural_unit = target["unit_write"].to(device="cuda", dtype=torch.float64)
        probability = float(case["attention_probability"])
        support = support_cpu.to(device="cuda")
        basis = unembedding[support]
        unscaled_unit_coordinates = unscaled_unit_cpu.to(
            device="cuda", dtype=torch.float64
        )
        calibrated_unit_coordinates = calibrated_unit_cpu.to(
            device="cuda", dtype=torch.float64
        )
        try:
            unscaled_unit_reconstruction, lift_audit = causal.lift_sparse_targets(
                basis=basis, targets=unscaled_unit_coordinates
            )
        except causal.ContextProgramValidityError as error:
            raise UntouchedFinalValidityFailure(str(error)) from error
        unscaled_reconstruction = unscaled_unit_reconstruction * probability
        calibrated_reconstruction = unscaled_reconstruction * scales[head]
        unscaled_edge_coordinates = unscaled_unit_coordinates * probability
        calibrated_edge_coordinates = calibrated_unit_coordinates * probability
        exact_unit_coordinates = basis @ natural_unit
        exact_edge_coordinates = exact_unit_coordinates * probability
        unscaled_achieved = basis @ unscaled_reconstruction
        calibrated_achieved = basis @ calibrated_reconstruction
        unscaled_relative_error = float(
            torch.linalg.vector_norm(unscaled_achieved - unscaled_edge_coordinates)
            / torch.linalg.vector_norm(unscaled_edge_coordinates).clamp_min(
                torch.finfo(torch.float64).tiny
            )
        )
        calibrated_relative_error = float(
            torch.linalg.vector_norm(
                calibrated_achieved - calibrated_edge_coordinates
            )
            / torch.linalg.vector_norm(calibrated_edge_coordinates).clamp_min(
                torch.finfo(torch.float64).tiny
            )
        )
        calibration_linearity_error = float(
            (calibrated_reconstruction - unscaled_reconstruction * scales[head])
            .abs()
            .max()
        )
        if (
            unscaled_relative_error > causal.MAX_SELECTED_VALUE_RELATIVE_ERROR
            or calibrated_relative_error
            > causal.MAX_SELECTED_VALUE_RELATIVE_ERROR
            or calibration_linearity_error != 0.0
            or not bool(torch.isfinite(natural_edge).all())
            or not bool(torch.isfinite(unscaled_reconstruction).all())
            or not bool(torch.isfinite(calibrated_reconstruction).all())
        ):
            raise UntouchedFinalValidityFailure(
                f"final reconstruction audit failed: q{query}/h{head}"
            )
        for program, relative_error in (
            ("unscaled_program", unscaled_relative_error),
            ("context_program", calibrated_relative_error),
        ):
            audits.append(
                {
                    "query_position": query,
                    "head": head,
                    "program": program,
                    "basis": causal.BASIS_NAME,
                    "frozen_head_scale": scales[head],
                    "achieved_edge_selected_value_relative_error": relative_error,
                    "calibration_linearity_absolute_error": (
                        calibration_linearity_error
                    ),
                    **lift_audit,
                }
            )
        supports = {
            "context_program": support,
            "unscaled_program": support.clone(),
        }
        prepared.append(
            {
                "query_position": query,
                "head": head,
                "source_position": int(case["source_position"]),
                "source_token_id": int(case["source_token_id"]),
                "attention_probability": probability,
                "support_mode": str(case["support_mode"]),
                "cyclic_support_mode": str(case["support_mode"]),
                "basis": causal.BASIS_NAME,
                "supports": supports,
                "feature_rows_sha256": {
                    "context_program": case["feature_rows_sha256"],
                    "unscaled_program": case["feature_rows_sha256"],
                },
                "vector": natural_edge,
                "unit_write": natural_unit,
                "bases": {
                    "context_program": basis,
                    "unscaled_program": basis,
                },
                "exact_edge_coordinates": {
                    "context_program": exact_edge_coordinates,
                    "unscaled_program": exact_edge_coordinates.clone(),
                },
                "exact_unit_coordinates": {
                    "context_program": exact_unit_coordinates,
                    "unscaled_program": exact_unit_coordinates.clone(),
                },
                "predicted_targets": {
                    "context_program": calibrated_edge_coordinates,
                    "unscaled_program": unscaled_edge_coordinates,
                },
                "reconstructions": {
                    "context_program": calibrated_reconstruction,
                    "unscaled_program": unscaled_reconstruction,
                },
            }
        )
    return prepared, audits


def _require_inference(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise UntouchedFinalValidityFailure(f"missing final inference: {name}")
    estimate = value.get("estimate")
    lower = value.get("one_sided_lower_95")
    if (
        not isinstance(estimate, float)
        or not math.isfinite(estimate)
        or not isinstance(lower, float)
        or not math.isfinite(lower)
    ):
        raise UntouchedFinalValidityFailure(f"undefined final inference: {name}")
    return value


def _acceptance(
    aggregates: dict[str, Any], paired: dict[str, Any]
) -> dict[str, Any]:
    calibrated = aggregates.get("context_program", {})
    paired_unscaled = paired.get("unscaled_program", {})
    absolute = {
        "direct_fisher": _require_inference(
            calibrated.get("direct_fisher_recovery"), "absolute direct Fisher"
        ),
        "direct_kl": _require_inference(
            calibrated.get("direct_kl_recovery"), "absolute direct KL"
        ),
        "suffix_fisher": _require_inference(
            calibrated.get("suffix_fisher_recovery"), "absolute suffix Fisher"
        ),
    }
    paired_values = {
        "direct_fisher": _require_inference(
            paired_unscaled.get("direct_fisher_recovery"), "paired direct Fisher"
        ),
        "direct_kl": _require_inference(
            paired_unscaled.get("direct_kl_recovery"), "paired direct KL"
        ),
        "suffix_fisher": _require_inference(
            paired_unscaled.get("suffix_fisher_recovery"), "paired suffix Fisher"
        ),
    }
    checks = {
        "absolute_calibrated_direct_fisher_lower_positive": (
            absolute["direct_fisher"]["one_sided_lower_95"] > 0.0
        ),
        "absolute_calibrated_direct_kl_lower_positive": (
            absolute["direct_kl"]["one_sided_lower_95"] > 0.0
        ),
        "absolute_calibrated_suffix_fisher_lower_positive": (
            absolute["suffix_fisher"]["one_sided_lower_95"] > 0.0
        ),
        "paired_direct_fisher_lower_positive": (
            paired_values["direct_fisher"]["one_sided_lower_95"] > 0.0
        ),
        "paired_direct_kl_lower_positive": (
            paired_values["direct_kl"]["one_sided_lower_95"] > 0.0
        ),
        "paired_suffix_fisher_noninferiority_lower_above_minus_0.01": (
            paired_values["suffix_fisher"]["one_sided_lower_95"]
            > SUFFIX_FISHER_NONINFERIORITY_MARGIN
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "absolute_calibrated": absolute,
        "paired_calibrated_minus_unscaled": paired_values,
    }


def run(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    fit_manifest_path: Path,
    fit_summary_path: Path,
    fit_replay_audit_path: Path,
    calibration_artifact_dir: Path,
    calibration_manifest_path: Path,
    finite_artifact_dir: Path,
    finite_manifest_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if output_dir.exists():
        raise UntouchedFinalValidityFailure(
            f"fresh-only one-time run refuses existing output: {output_dir}"
        )
    if not torch.cuda.is_available():
        raise TechnicalGpuFailure("this untouched-final experiment is CUDA-only")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if (
        torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise UntouchedFinalValidityFailure("TF32 was not fully disabled")
    started = time.monotonic()
    source_hashes = _source_hashes(analysis_source_commit)
    protocol, blocks, block_ids = _validate_protocol_and_corpus(
        protocol_path=protocol_path,
        corpus_path=corpus_path,
        raw_corpus_path=raw_corpus_path,
        source_hashes=source_hashes,
        output_dir=output_dir,
    )
    calibrated_program, scales, evidence = _validate_evidence_and_scales(
        protocol=protocol,
        calibration_artifact_dir=calibration_artifact_dir,
        calibration_manifest_path=calibration_manifest_path,
        finite_artifact_dir=finite_artifact_dir,
        finite_manifest_path=finite_manifest_path,
    )
    program_path, program, program_metadata = causal._load_program_artifact(
        protocol_path, protocol
    )
    if (
        program_metadata["artifact_sha256"] != BASE_PROGRAM_SHA256
        or program_metadata["program_fingerprint"] != BASE_PROGRAM_FINGERPRINT
    ):
        raise UntouchedFinalValidityFailure("loaded base program changed")
    fit_paths, fit_hashes, fit_audit = causal._validate_fit_provenance(
        protocol_path=protocol_path,
        protocol=protocol,
        fit_manifest_path=fit_manifest_path,
        fit_summary_path=fit_summary_path,
        fit_replay_audit_path=fit_replay_audit_path,
        program_path=program_path,
        program_metadata=program_metadata,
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
        raise UntouchedFinalValidityFailure("unembedding shape changed")
    input_hashes = {
        "protocol": _sha256(protocol_path),
        "corpus": _sha256(corpus_path),
        "raw_corpus": _sha256(raw_corpus_path),
        "base_program": _sha256(program_path),
        "fit_manifest": _sha256(fit_manifest_path),
        "fit_summary": _sha256(fit_summary_path),
        "fit_program_export_replay_audit": _sha256(fit_replay_audit_path),
        **{
            f"calibration/{name}": value
            for name, value in CALIBRATION_ROOT_SHA256.items()
        },
        **{
            f"finite_selection/{name}": value
            for name, value in FINITE_ROOT_SHA256.items()
        },
        **source_hashes,
        **{f"model_asset/{name}": value for name, value in model_assets.items()},
    }
    analysis_fingerprint = _fingerprint(
        {
            "analysis_name": ANALYSIS_NAME,
            "analysis_source_commit": analysis_source_commit,
            "input_sha256": input_hashes,
            "one_time_output_basename": EXPECTED_OUTPUT_BASENAME,
        }
    )
    output_dir.mkdir(parents=True)
    copied_fit_hashes = causal._copy_fit_provenance(
        output_dir=output_dir,
        fit_paths=fit_paths,
        fit_hashes=fit_hashes,
        program_path=program_path,
        program_sha=BASE_PROGRAM_SHA256,
    )
    _atomic_json(
        output_dir / "config.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "analysis_fingerprint": analysis_fingerprint,
            "analysis_source_commit": analysis_source_commit,
            "input_sha256": input_hashes,
            "protocol": protocol,
            "program_metadata": program_metadata,
            "fit_provenance": fit_audit,
            "frozen_head_scales": scales,
            "scale_fingerprint": _fingerprint(scales),
            "evidence": evidence,
        },
    )
    _atomic_json(
        output_dir / "analysis_block_selection.json",
        {
            "required_role": EXPECTED_ROLE,
            "analysis_blocks": list(block_ids),
            "independent_blocks": len(block_ids),
            "selection_rule": "all and only the 64 untouched-final blocks",
            "fit_target_blocks_used": 0,
            "selection_target_blocks_used": 0,
            "causal_development_target_blocks_used": 0,
            "technical_reserve_target_blocks_used": 0,
            "untouched_final_target_blocks_authorized": EXPECTED_BLOCKS,
        },
    )
    _atomic_json(
        output_dir / "run_phase.json",
        {
            "phase": "pre_target_allowed_prediction",
            "prediction_freeze_written": False,
            "untouched_final_blocks_exposed": 0,
        },
    )

    # Phase 1: use only allowed resid_pre/QK state and the pinned base program.
    # Both unscaled and calibrated coordinate vectors are materialized into a
    # separate checkpoint before any V or OV target is exposed to this process.
    _configure_phase1_helpers()
    phase1_audits: list[dict[str, Any]] = []
    runtimes: list[dict[str, Any]] = []
    base_prediction_inventory: dict[str, str] = {}
    final_prediction_inventory: dict[str, str] = {}
    for block_index, block_id in enumerate(block_ids):
        block = blocks[block_id]
        token_ids = [int(value) for value in block["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        base_path = (
            output_dir / "checkpoints" / "base_predictions" / f"{block_id}.pt"
        )
        try:
            prepared, base_audit, base_checkpoint = causal._materialize_block_predictions(
                model=model,
                program=program,
                program_metadata=program_metadata,
                token_ids=token_ids,
                input_ids=input_ids,
                block_id=block_id,
                unembedding=unembedding,
                checkpoint_path=base_path,
            )
        except causal.CausalProgramValidityFailure as error:
            raise UntouchedFinalValidityFailure(str(error)) from error
        base_relative = str(base_path.relative_to(output_dir))
        base_sha = str(base_checkpoint["sha256"])
        base_prediction_inventory[base_relative] = base_sha
        final_path = (
            output_dir / "checkpoints" / "final_predictions" / f"{block_id}.pt"
        )
        final_sha, final_audit = _write_final_prediction_checkpoint(
            prepared=prepared,
            base_checkpoint_sha256=base_sha,
            block_id=block_id,
            token_ids=token_ids,
            program_metadata=program_metadata,
            calibrated_program=calibrated_program,
            scales=scales,
            checkpoint_path=final_path,
        )
        final_relative = str(final_path.relative_to(output_dir))
        final_prediction_inventory[final_relative] = final_sha
        phase1_audits.append({**base_audit, **final_audit})
        runtimes.append(
            {
                "phase": "allowed_prediction",
                "block_id": block_id,
                "query_position": None,
                "seconds": float(base_audit["seconds"]),
                "cuda_peak_allocated_bytes": int(
                    base_audit["cuda_peak_allocated_bytes"]
                ),
            }
        )
        _atomic_json(
            output_dir / "prediction_progress.json",
            {
                "completed_blocks": block_index + 1,
                "base_prediction_checkpoints": len(base_prediction_inventory),
                "final_prediction_checkpoints": len(final_prediction_inventory),
                "target_captures": 0,
                "role": EXPECTED_ROLE,
            },
        )
        del prepared
    expected_base_paths = {
        f"checkpoints/base_predictions/{block_id}.pt" for block_id in block_ids
    }
    expected_final_paths = {
        f"checkpoints/final_predictions/{block_id}.pt" for block_id in block_ids
    }
    if (
        set(base_prediction_inventory) != expected_base_paths
        or set(final_prediction_inventory) != expected_final_paths
        or len(phase1_audits) != EXPECTED_BLOCKS
    ):
        raise UntouchedFinalValidityFailure("phase-1 checkpoint inventory changed")
    observed_phase1_checkpoint_paths = {
        str(path.relative_to(output_dir))
        for path in (output_dir / "checkpoints").rglob("*.pt")
    }
    expected_phase1_checkpoint_paths = expected_base_paths | expected_final_paths
    if (
        observed_phase1_checkpoint_paths != expected_phase1_checkpoint_paths
        or len(observed_phase1_checkpoint_paths) != 128
    ):
        raise UntouchedFinalValidityFailure(
            "exact 128-file pre-target checkpoint inventory changed"
        )
    prediction_freeze_path = output_dir / "prediction_freeze.json"
    _atomic_json(
        prediction_freeze_path,
        {
            "schema_version": SCHEMA_VERSION,
            "phase": "all_untouched_final_predictions_and_scales_frozen_before_any_V_or_OV_target_capture",
            "analysis_fingerprint": analysis_fingerprint,
            "role": EXPECTED_ROLE,
            "block_order": list(block_ids),
            "base_program_sha256": BASE_PROGRAM_SHA256,
            "base_program_fingerprint": BASE_PROGRAM_FINGERPRINT,
            "calibrated_program_sha256": CALIBRATED_PROGRAM_SHA256,
            "calibrated_program_fingerprint": CALIBRATED_PROGRAM_FINGERPRINT,
            "frozen_head_scales": scales,
            "frozen_head_scales_fingerprint": _fingerprint(scales),
            "base_prediction_checkpoint_sha256": base_prediction_inventory,
            "final_prediction_checkpoint_sha256": final_prediction_inventory,
            "pre_target_checkpoint_files": len(observed_phase1_checkpoint_paths),
            "untouched_final_target_captures_before_freeze": 0,
            "forbidden_role_target_captures": 0,
        },
    )
    prediction_freeze_sha = _sha256(prediction_freeze_path)
    if (
        {
            relative: _sha256(output_dir / relative)
            for relative in base_prediction_inventory
        }
        != base_prediction_inventory
        or {
            relative: _sha256(output_dir / relative)
            for relative in final_prediction_inventory
        }
        != final_prediction_inventory
        or _sha256(prediction_freeze_path) != prediction_freeze_sha
    ):
        raise UntouchedFinalValidityFailure(
            "prediction checkpoint changed at the global target boundary"
        )
    _atomic_csv(output_dir / "allowed_prediction_audit.csv", phase1_audits)
    _atomic_json(
        output_dir / "run_phase.json",
        {
            "phase": "post_freeze_target_acquisition",
            "prediction_freeze_written": True,
            "prediction_freeze_sha256": prediction_freeze_sha,
            "untouched_final_blocks_exposed": 0,
        },
    )

    # Phase 2: this is the first code path that captures V or a natural OV
    # target.  Every call independently verifies the global freeze hash.
    del program, calibrated_program
    _configure_finite_helpers()
    case_rows: list[dict[str, Any]] = []
    target_audits: list[dict[str, Any]] = []
    lift_audits: list[dict[str, Any]] = []
    identity_audits: list[dict[str, Any]] = []
    exposed_block_ids: list[str] = []
    target_inventory: dict[str, str] = {}
    intervention_inventory: dict[str, str] = {}
    for block_index, block_id in enumerate(block_ids):
        block = blocks[block_id]
        token_ids = [int(value) for value in block["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        base_relative = f"checkpoints/base_predictions/{block_id}.pt"
        final_relative = f"checkpoints/final_predictions/{block_id}.pt"
        prepared = _reload_final_prediction_checkpoint(
            checkpoint_path=output_dir / final_relative,
            expected_checkpoint_sha256=final_prediction_inventory[final_relative],
            expected_base_checkpoint_sha256=base_prediction_inventory[base_relative],
            block_id=block_id,
            token_ids=token_ids,
            program_metadata=program_metadata,
            scales=scales,
        )
        # Conservatively record exposure before entering the first function
        # that can capture V/OV.  A failure midway through acquisition must
        # still reveal that this final block was exposed.
        exposed_block_ids.append(block_id)
        _atomic_json(
            output_dir / "target_exposure_progress.json",
            {
                "role": EXPECTED_ROLE,
                "prediction_freeze_sha256": prediction_freeze_sha,
                "exposed_block_ids": exposed_block_ids,
                "exposed_blocks": len(exposed_block_ids),
                "last_exposure_entered": block_id,
            },
        )
        _atomic_json(
            output_dir / "run_phase.json",
            {
                "phase": "post_freeze_target_acquisition",
                "prediction_freeze_written": True,
                "prediction_freeze_sha256": prediction_freeze_sha,
                "untouched_final_blocks_exposed": len(exposed_block_ids),
                "last_exposure_entered": block_id,
            },
        )
        target_path = output_dir / "checkpoints" / "targets" / f"{block_id}.pt"
        try:
            targets, baseline, target_audit = causal._acquire_natural_targets(
                model=model,
                input_ids=input_ids,
                token_ids=token_ids,
                block_id=block_id,
                prepared=prepared,
                prediction_freeze_path=prediction_freeze_path,
                prediction_freeze_sha256=prediction_freeze_sha,
                checkpoint_path=target_path,
            )
        except causal.CausalProgramValidityFailure as error:
            raise UntouchedFinalValidityFailure(str(error)) from error
        target_audits.append(target_audit)
        target_relative = str(target_path.relative_to(output_dir))
        target_inventory[target_relative] = str(
            target_audit["target_checkpoint_sha256"]
        )
        runtimes.append(
            {
                "phase": "target_acquisition",
                "block_id": block_id,
                "query_position": None,
                "seconds": float(target_audit["seconds"]),
                "cuda_peak_allocated_bytes": int(
                    target_audit["cuda_peak_allocated_bytes"]
                ),
            }
        )
        causal_cases, block_lift_audits = _prepare_final_reconstructions(
            cases=prepared["cases"],
            targets=targets,
            unembedding=unembedding,
            scales=scales,
        )
        for audit in block_lift_audits:
            lift_audits.append({"block_id": block_id, **audit})
        for query in QUERY_POSITIONS:
            query_cases = [
                case for case in causal_cases if int(case["query_position"]) == query
            ]
            if [int(case["head"]) for case in query_cases] != list(range(N_HEADS)):
                raise UntouchedFinalValidityFailure("query/head case order changed")
            intervention_path = (
                output_dir
                / "checkpoints"
                / "interventions"
                / f"{block_id}_q{query}.pt"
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
                    checkpoint_path=intervention_path,
                )
            except causal.CausalProgramValidityFailure as error:
                raise UntouchedFinalValidityFailure(str(error)) from error
            case_rows.extend(rows)
            identity_audits.append(
                {"block_id": block_id, "query_position": query, **identity}
            )
            runtimes.append({"phase": "finite_intervention", **runtime})
            intervention_relative = str(intervention_path.relative_to(output_dir))
            intervention_inventory[intervention_relative] = str(
                runtime["intervention_checkpoint_sha256"]
            )
        _atomic_json(
            output_dir / "evaluation_progress.json",
            {
                "completed_blocks": block_index + 1,
                "target_checkpoints": len(target_inventory),
                "intervention_checkpoints": len(intervention_inventory),
                "case_metric_rows": len(case_rows),
                "role": EXPECTED_ROLE,
                "prediction_freeze_sha256": prediction_freeze_sha,
            },
        )
        del prepared, targets, causal_cases, baseline

    expected_case_rows = EXPECTED_BLOCKS * len(QUERY_POSITIONS) * N_HEADS * len(
        REPLACEMENT_ARMS
    )
    expected_target_paths = {
        f"checkpoints/targets/{block_id}.pt" for block_id in block_ids
    }
    expected_intervention_paths = {
        f"checkpoints/interventions/{block_id}_q{query}.pt"
        for block_id in block_ids
        for query in QUERY_POSITIONS
    }
    if (
        len(case_rows) != expected_case_rows
        or set(target_inventory) != expected_target_paths
        or set(intervention_inventory) != expected_intervention_paths
        or len(target_audits) != EXPECTED_BLOCKS
        or len(identity_audits) != EXPECTED_BLOCKS * len(QUERY_POSITIONS)
        or exposed_block_ids != list(block_ids)
    ):
        raise UntouchedFinalValidityFailure("final output inventory changed")
    for inventory in (
        base_prediction_inventory,
        final_prediction_inventory,
        target_inventory,
        intervention_inventory,
    ):
        if any(
            _sha256(output_dir / relative) != expected
            for relative, expected in inventory.items()
        ):
            raise UntouchedFinalValidityFailure("checkpoint changed before inference")
    if _sha256(prediction_freeze_path) != prediction_freeze_sha:
        raise UntouchedFinalValidityFailure("global prediction freeze changed")
    observed_checkpoint_paths = {
        str(path.relative_to(output_dir))
        for path in (output_dir / "checkpoints").rglob("*.pt")
    }
    expected_checkpoint_paths = (
        expected_base_paths
        | expected_final_paths
        | expected_target_paths
        | expected_intervention_paths
    )
    if (
        observed_checkpoint_paths != expected_checkpoint_paths
        or len(observed_checkpoint_paths) != 320
    ):
        raise UntouchedFinalValidityFailure(
            "exact 320-file checkpoint inventory changed"
        )
    _atomic_json(
        output_dir / "run_phase.json",
        {
            "phase": "post_target_frozen_inference",
            "prediction_freeze_written": True,
            "prediction_freeze_sha256": prediction_freeze_sha,
            "untouched_final_blocks_exposed": len(exposed_block_ids),
            "checkpoint_files": len(observed_checkpoint_paths),
        },
    )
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
        raise UntouchedFinalValidityFailure(str(error)) from error
    acceptance = _acceptance(aggregates, paired)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_indices = rng.integers(
        0, EXPECTED_BLOCKS, size=(BOOTSTRAP_DRAWS, EXPECTED_BLOCKS), endpoint=False
    )
    bootstrap_index_sha = hashlib.sha256(bootstrap_indices.tobytes()).hexdigest()
    numerical_validity = {
        "tf32_disabled": not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "maximum_allowed_target_resid_pre_absolute_error": max(
            float(row["maximum_allowed_target_resid_pre_absolute_error"])
            for row in target_audits
        ),
        "maximum_allowed_target_attention_absolute_error": max(
            float(row["maximum_allowed_target_attention_absolute_error"])
            for row in target_audits
        ),
        "maximum_unit_edge_absolute_error": max(
            float(row["maximum_unit_edge_absolute_error"])
            for row in target_audits
        ),
        "maximum_edge_sum_absolute_error": max(
            float(row["maximum_edge_sum_absolute_error"])
            for row in target_audits
        ),
        "maximum_selected_value_relative_error": max(
            float(row["achieved_edge_selected_value_relative_error"])
            for row in lift_audits
        ),
        "maximum_calibration_linearity_absolute_error": max(
            float(row["calibration_linearity_absolute_error"])
            for row in lift_audits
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
        "maximum_same_batch_natural_relative_l2_error": max(
            float(row["maximum_same_batch_natural_relative_l2_error"])
            for row in identity_audits
        ),
        "maximum_natural_hidden_absolute_error": max(
            float(row["maximum_natural_hidden_absolute_error"])
            for row in identity_audits
        ),
        "maximum_natural_hidden_relative_l2_error": max(
            float(row["maximum_natural_hidden_relative_l2_error"])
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
    _atomic_csv(output_dir / "target_acquisition_audit.csv", target_audits)
    _atomic_csv(output_dir / "reconstruction_lift_audit.csv", lift_audits)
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
        "phase": "one_time_untouched_final",
        "validity_passed": True,
        "scientific_endpoint": (
            "UNTOUCHED_FINAL_CONFIRMATORY_PASS"
            if acceptance["passed"]
            else "UNTOUCHED_FINAL_CONFIRMATORY_FAIL"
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
            "shared_index_matrix_scope": (
                "block_pooled_aggregates_and_paired_contrasts"
            ),
            "descriptive_per_head_seed_rule": (
                "bootstrap_seed_plus_head_plus_one"
            ),
        },
        "counts": {
            "independent_untouched_final_blocks": EXPECTED_BLOCKS,
            "tokens": EXPECTED_BLOCKS * causal.MAX_SEQ_LEN,
            "qk_selected_edge_cases": EXPECTED_BLOCKS
            * len(QUERY_POSITIONS)
            * N_HEADS,
            "replacement_case_rows": len(case_rows),
            "base_prediction_checkpoints": len(base_prediction_inventory),
            "final_prediction_checkpoints": len(final_prediction_inventory),
            "fresh_target_checkpoints": len(target_inventory),
            "untouched_final_blocks_exposed": len(exposed_block_ids),
            "untouched_final_target_blocks_opened": len(exposed_block_ids),
            "intervention_checkpoints": len(intervention_inventory),
            "fit_target_blocks_used": 0,
            "selection_target_blocks_used": 0,
            "causal_development_target_blocks_used": 0,
            "technical_reserve_target_blocks_used": 0,
        },
        "information_boundary": {
            "predictions_globally_frozen_before_any_target": True,
            "unscaled_and_calibrated_coordinates_materialized_before_targets": True,
            "untouched_final_target_captures_before_prediction_freeze": 0,
            "forbidden_role_target_captures": 0,
            "prediction_freeze_sha256": prediction_freeze_sha,
            "base_program_called_after_target_capture": False,
            "scale_fitted_selected_or_changed_after_target_capture": False,
        },
        "numerical_validity": numerical_validity,
        "upstream_evidence": evidence,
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
    _atomic_json(
        output_dir / "run_phase.json",
        {
            "phase": "complete",
            "prediction_freeze_written": True,
            "prediction_freeze_sha256": prediction_freeze_sha,
            "untouched_final_blocks_exposed": len(exposed_block_ids),
            "checkpoint_files": len(observed_checkpoint_paths),
            "scientific_endpoint": summary["scientific_endpoint"],
        },
    )
    output_names = (
        "config.json",
        "analysis_block_selection.json",
        "run_phase.json",
        "prediction_progress.json",
        "prediction_freeze.json",
        "allowed_prediction_audit.csv",
        "target_exposure_progress.json",
        "evaluation_progress.json",
        "case_metrics.csv",
        "block_metrics.csv",
        "per_head_block_metrics.csv",
        "target_acquisition_audit.csv",
        "reconstruction_lift_audit.csv",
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
            "fit_provenance_sha256": copied_fit_hashes,
            "base_prediction_checkpoint_sha256": base_prediction_inventory,
            "final_prediction_checkpoint_sha256": final_prediction_inventory,
            "target_checkpoint_sha256": target_inventory,
            "intervention_checkpoint_sha256": intervention_inventory,
            "prediction_freeze_sha256": prediction_freeze_sha,
            "forbidden_target_roles_opened": [],
            "untouched_final_target_captures_before_prediction_freeze": 0,
            "one_time_output_directory_basename": EXPECTED_OUTPUT_BASENAME,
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
    exposure_path = output_dir / "target_exposure_progress.json"
    exposure = (
        _read_json(exposure_path)
        if exposure_path.is_file()
        else {"exposed_block_ids": [], "exposed_blocks": 0}
    )
    exposed_block_ids = exposure.get("exposed_block_ids", [])
    exposed_blocks = exposure.get("exposed_blocks", 0)
    if (
        not isinstance(exposed_block_ids, list)
        or not isinstance(exposed_blocks, int)
        or exposed_blocks != len(exposed_block_ids)
    ):
        exposed_block_ids = []
        exposed_blocks = -1
    run_phase_path = output_dir / "run_phase.json"
    run_phase = (
        _read_json(run_phase_path)
        if run_phase_path.is_file()
        else {"phase": "before_output_initialization"}
    )
    last_recorded_phase = run_phase.get("phase", "invalid_phase_record")
    if not isinstance(last_recorded_phase, str):
        last_recorded_phase = "invalid_phase_record"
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
            "last_recorded_phase": last_recorded_phase,
            "scientific_outputs_written": scientific_outputs,
            "untouched_final_blocks_exposed": exposed_blocks,
            "untouched_final_exposed_block_ids": exposed_block_ids,
            "prediction_freeze_exists": (
                output_dir / "prediction_freeze.json"
            ).is_file(),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--raw-corpus", type=Path, required=True)
    parser.add_argument("--fit-manifest", type=Path, required=True)
    parser.add_argument("--fit-summary", type=Path, required=True)
    parser.add_argument("--fit-replay-audit", type=Path, required=True)
    parser.add_argument("--calibration-artifact-dir", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--finite-artifact-dir", type=Path, required=True)
    parser.add_argument("--finite-manifest", type=Path, required=True)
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
            fit_manifest_path=args.fit_manifest,
            fit_summary_path=args.fit_summary,
            fit_replay_audit_path=args.fit_replay_audit,
            calibration_artifact_dir=args.calibration_artifact_dir,
            calibration_manifest_path=args.calibration_manifest,
            finite_artifact_dir=args.finite_artifact_dir,
            finite_manifest_path=args.finite_manifest,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            analysis_source_commit=args.analysis_source_commit,
        )
    except (
        UntouchedFinalValidityFailure,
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
