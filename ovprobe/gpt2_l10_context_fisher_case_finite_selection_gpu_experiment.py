"""Finite selection experiment for the frozen GPT-2 case-amplitude program.

The numerical intervention engine is the already validated four-arm finite
selection runner.  This adapter changes only the primary reconstruction:

* ``context_program`` is the base reconstruction times the frozen per-case
  context scale;
* ``fixed_head_program`` is the previous frozen per-head Fisher-scaled program.

All 1,536 context scales are joined by block, query, head, and case key,
replayed from allowed pre-OV rows, and globally frozen before any selection
target tensor is opened.  This remains development-only evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ovprobe import gpt2_l10_context_fisher_finite_selection_gpu_experiment as finite
from ovprobe import gpt2_l10_context_program_causal_gpu_experiment as causal


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-fisher-case-finite-selection-v1"
CASE_PROGRAM_ANALYSIS_NAME = "gpt2-l10-context-fisher-case-scale-program-v1"
CASE_PROGRAM_ENDPOINT = "SELECTION_PROXY_GATE_PASSED"
CASE_PROGRAM_FINGERPRINT = (
    "f627c8266c13a0b863271370e766b0546e21d53317c37a35d61f01a4043d2606"
)
CASE_PROGRAM_SHA256 = (
    "9c20b9d7ec3bec674521c388749f43daeab3dc0e5788fd0cf4ad1daf30dbc797"
)
CASE_PROGRAM_MANIFEST_SHA256 = (
    "2285825d7f296ba9f9325a704057bb9f2ca1a1ff253677a898cfc14a19699d92"
)
CASE_PROGRAM_FREEZE_SHA256 = (
    "327d2296d959d1ac76bd00aeee78c199fe0e88fa5305e7a51bae0533150011ba"
)
CASE_SELECTION_FREEZE_SHA256 = (
    "84819e4442f957b720b0bd4211dad8c1d0fb5f0d61ee5f76d9d8a8cabc970f8e"
)
CASE_SELECTION_PREDICTIONS_SHA256 = (
    "b40e9a0e3618eff625fbf3ffb8cf627172fcf0b8f595e6be0788e94cbfe49899"
)
CASE_FIT_SUMMARY_SHA256 = (
    "c0215bfd1ceadb3b482cfdb3d1967be8864b0f9b9164a21dc0cf18d524ae0b87"
)
CASE_SELECTION_SUMMARY_SHA256 = (
    "0a5af95249ecf457a67983077bb3633366e2ecb0d6423fd4b6ebe94663ae8fe8"
)
CASE_PARAMETERS_SHA256 = (
    "e95fc56cce332b00a5c6b80bcb5d4458bafa1ae2263d342b2a719c306a6511e2"
)

BOOTSTRAP_SEED = 2_026_081_502
ARMS = ("natural", "ablation", "context_program", "fixed_head_program")
REPLACEMENT_ARMS = ARMS[2:]
MIN_DIRECT_FISHER_POINT_GAIN = 0.01
SCALE_MIN = 0.0
SCALE_MAX = 4.0
SCALE_REPLAY_TOLERANCE = 1e-12

CASE_SEALED_HASHES = {
    "manifest.json": CASE_PROGRAM_MANIFEST_SHA256,
    "program_freeze.json": CASE_PROGRAM_FREEZE_SHA256,
    "synthesized_case_program.py": CASE_PROGRAM_SHA256,
    "selection_prediction_freeze.json": CASE_SELECTION_FREEZE_SHA256,
    "selection_predictions.csv": CASE_SELECTION_PREDICTIONS_SHA256,
    "fit_summary.json": CASE_FIT_SUMMARY_SHA256,
    "selection_summary.json": CASE_SELECTION_SUMMARY_SHA256,
    "program_parameters.json": CASE_PARAMETERS_SHA256,
}


CaseKey = tuple[str, int, int]
_CASE_ARTIFACT_DIR: Path | None = None
_CASE_ROWS: dict[CaseKey, dict[str, Any]] = {}
_CASE_AUDIT: dict[str, Any] = {}
_LATEST_AGGREGATES: dict[str, Any] = {}
_MAX_CANDIDATE_COORDINATE_ERROR = 0.0

_ORIGINAL_SOURCE_HASHES = finite._source_hashes
_ORIGINAL_VALIDATE_UPSTREAM = finite._validate_upstream
_ORIGINAL_PREPARE_CASES = finite._prepare_cases
_ORIGINAL_ATOMIC_JSON = finite._atomic_json
_ORIGINAL_AGGREGATE = causal._aggregate


def _source_hashes(analysis_source_commit: str) -> dict[str, str]:
    causal._validate_commit(analysis_source_commit)
    source_root = Path(__file__).resolve().parent.parent
    if source_root != Path.cwd().resolve() or source_root.name != analysis_source_commit:
        raise finite.FiniteSelectionValidityFailure(
            "executed source is not the commit-named immutable snapshot"
        )
    relatives = (
        "ovprobe/gpt2_l10_context_fisher_case_finite_selection_gpu_experiment.py",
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
            raise finite.FiniteSelectionValidityFailure(
                f"missing source input: {relative}"
            )
        result[f"source/{relative}"] = finite._sha256(path)
    if _CASE_ARTIFACT_DIR is None:
        raise finite.FiniteSelectionValidityFailure("case artifact path was not configured")
    for name, expected in CASE_SEALED_HASHES.items():
        path = _CASE_ARTIFACT_DIR / name
        observed = finite._sha256(path)
        if observed != expected:
            raise finite.FiniteSelectionValidityFailure(
                f"frozen case-program artifact changed: {name}"
            )
        result[f"frozen_case_program/{name}"] = observed
    return result


def _load_program(path: Path) -> types.ModuleType:
    source = path.read_text(encoding="utf-8")
    module = types.ModuleType("_frozen_case_amplitude_program")
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception as error:
        raise finite.FiniteSelectionValidityFailure(
            f"case program did not load: {type(error).__name__}: {error}"
        ) from error
    if (
        getattr(module, "PROGRAM_KIND", None)
        != "gpt2_l10_context_fisher_case_scale_v1"
        or getattr(module, "PROGRAM_FINGERPRINT", None) != CASE_PROGRAM_FINGERPRINT
        or getattr(module, "BASE_PROGRAM_SHA256", None) != finite.BASE_PROGRAM_SHA256
        or getattr(module, "CASE_SCALE_CLIP", None) != (SCALE_MIN, SCALE_MAX)
        or not callable(getattr(module, "predict_case_scale", None))
        or not callable(getattr(module, "predict_base_feature_rows", None))
        or not callable(getattr(module, "predict_feature_rows", None))
    ):
        raise finite.FiniteSelectionValidityFailure("case program metadata changed")
    return module


def _load_case_rows(path: Path) -> dict[CaseKey, dict[str, Any]]:
    rows: dict[CaseKey, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            key = (
                str(raw["block_id"]),
                int(raw["query_position"]),
                int(raw["head"]),
            )
            scale = float(raw["candidate_scale"])
            if (
                key in rows
                or not key[0].startswith("selection_")
                or key[1] not in finite.QUERY_POSITIONS
                or not 0 <= key[2] < finite.N_HEADS
                or not math.isfinite(scale)
                or not SCALE_MIN <= scale <= SCALE_MAX
            ):
                raise finite.FiniteSelectionValidityFailure(
                    f"invalid frozen case-scale row: {key}"
                )
            rows[key] = {"case_key": str(raw["case_key"]), "scale": scale}
    expected_keys = {
        (f"selection_{block:03d}", query, head)
        for block in range(finite.EXPECTED_BLOCKS)
        for query in finite.QUERY_POSITIONS
        for head in range(finite.N_HEADS)
    }
    if set(rows) != expected_keys:
        raise finite.FiniteSelectionValidityFailure(
            "frozen case-scale inventory is incomplete"
        )
    return rows


def _validate_and_replay_case_artifact(
    *,
    protocol: dict[str, Any],
    fit_artifact_dir: Path,
    selection_allowed: dict[str, str],
) -> tuple[dict[CaseKey, dict[str, Any]], dict[str, Any]]:
    if _CASE_ARTIFACT_DIR is None:
        raise finite.FiniteSelectionValidityFailure("case artifact path was not configured")
    specification = protocol.get("case_program_artifact", {})
    expected_specification = {
        "artifact_directory_basename": _CASE_ARTIFACT_DIR.name,
        "analysis_name": CASE_PROGRAM_ANALYSIS_NAME,
        "program_fingerprint": CASE_PROGRAM_FINGERPRINT,
        "scientific_endpoint": CASE_PROGRAM_ENDPOINT,
        "sealed_output_sha256": CASE_SEALED_HASHES,
    }
    if specification != expected_specification:
        raise finite.FiniteSelectionValidityFailure("case-program artifact pin changed")
    for name, expected in CASE_SEALED_HASHES.items():
        if finite._sha256(_CASE_ARTIFACT_DIR / name) != expected:
            raise finite.FiniteSelectionValidityFailure(
                f"case-program sealed output changed: {name}"
            )
    manifest = finite._read_json(_CASE_ARTIFACT_DIR / "manifest.json")
    program_freeze = finite._read_json(_CASE_ARTIFACT_DIR / "program_freeze.json")
    prediction_freeze = finite._read_json(
        _CASE_ARTIFACT_DIR / "selection_prediction_freeze.json"
    )
    fit_summary = finite._read_json(_CASE_ARTIFACT_DIR / "fit_summary.json")
    selection_summary = finite._read_json(
        _CASE_ARTIFACT_DIR / "selection_summary.json"
    )
    if (
        manifest.get("complete") is not True
        or manifest.get("analysis_name") != CASE_PROGRAM_ANALYSIS_NAME
        or manifest.get("scientific_endpoint") != CASE_PROGRAM_ENDPOINT
        or manifest.get("program_freeze_sha256") != CASE_PROGRAM_FREEZE_SHA256
        or manifest.get("forbidden_roles_opened") != []
        or program_freeze.get("program_fingerprint") != CASE_PROGRAM_FINGERPRINT
        or program_freeze.get("selection_target_rows_opened") != 0
        or program_freeze.get("forbidden_roles_opened") != []
        or prediction_freeze.get("phase")
        != "all_selection_predictions_frozen_before_target_terms"
        or prediction_freeze.get("program_sha256") != CASE_PROGRAM_SHA256
        or prediction_freeze.get("predictions_sha256")
        != CASE_SELECTION_PREDICTIONS_SHA256
        or prediction_freeze.get("selection_target_rows_opened") != 0
        or fit_summary.get("scientific_endpoint") != "FIT_OOF_GATE_PASSED"
        or fit_summary.get("cross_fit", {}).get("promotion_gate", {}).get("passed")
        is not True
        or fit_summary.get("export_replay", {}).get("passed") is not True
        or selection_summary.get("scientific_endpoint") != CASE_PROGRAM_ENDPOINT
        or selection_summary.get("promotion_gate", {}).get("passed") is not True
        or selection_summary.get("information_boundary", {}).get(
            "all_predictions_frozen_before_target_terms"
        )
        is not True
        or selection_summary.get("information_boundary", {}).get(
            "technical_reserve_opened"
        )
        is not False
    ):
        raise finite.FiniteSelectionValidityFailure(
            "case-program completion or information boundary changed"
        )
    rows = _load_case_rows(_CASE_ARTIFACT_DIR / "selection_predictions.csv")
    program = _load_program(_CASE_ARTIFACT_DIR / "synthesized_case_program.py")
    maximum_scale_error = 0.0
    maximum_coordinate_error = 0.0
    replayed = 0
    support_index = {"query": 0, "source": 1, "mixed": 2}
    for relative, expected_hash in sorted(selection_allowed.items()):
        path = fit_artifact_dir / relative
        if finite._sha256(path) != expected_hash:
            raise finite.FiniteSelectionValidityFailure(
                f"allowed artifact changed during case-program replay: {relative}"
            )
        allowed = torch.load(path, map_location="cpu", weights_only=True)
        block_id = str(allowed.get("block_id"))
        if allowed.get("role") != finite.EXPECTED_ROLE:
            raise finite.FiniteSelectionValidityFailure("case replay opened wrong role")
        for case in allowed.get("cases", ()):
            query = int(case["query_position"])
            head = int(case["head"])
            key = (block_id, query, head)
            frozen = rows.get(key)
            if frozen is None or frozen["case_key"] != str(case["case_key"]):
                raise finite.FiniteSelectionValidityFailure(
                    f"case-scale join key changed: {key}"
                )
            mode = str(program.selected_support(head))
            index = support_index[mode]
            named_rows = tuple(
                {
                    name: float(value)
                    for name, value in zip(program.FEATURE_NAMES, values, strict=True)
                }
                for values in case["feature_rows"][index].tolist()
            )
            base_coordinates = program.predict_base_feature_rows(head, named_rows)
            observed_scale = float(
                program.predict_case_scale(head, named_rows, base_coordinates)
            )
            observed_coordinates = program.predict_feature_rows(head, named_rows)
            if (
                len(base_coordinates) != finite.TOP_K
                or len(observed_coordinates) != finite.TOP_K
                or not math.isfinite(observed_scale)
                or not SCALE_MIN <= observed_scale <= SCALE_MAX
                or not all(math.isfinite(float(value)) for value in base_coordinates)
                or not all(math.isfinite(float(value)) for value in observed_coordinates)
            ):
                raise finite.FiniteSelectionValidityFailure(
                    f"case program replay produced invalid values: {key}"
                )
            scale_error = abs(observed_scale - float(frozen["scale"]))
            coordinate_error = max(
                abs(observed - float(frozen["scale"]) * base)
                for observed, base in zip(
                    observed_coordinates, base_coordinates, strict=True
                )
            )
            maximum_scale_error = max(maximum_scale_error, scale_error)
            maximum_coordinate_error = max(maximum_coordinate_error, coordinate_error)
            replayed += 1
    if (
        replayed != finite.EXPECTED_BLOCKS * len(finite.QUERY_POSITIONS) * finite.N_HEADS
        or maximum_scale_error > SCALE_REPLAY_TOLERANCE
        or maximum_coordinate_error > SCALE_REPLAY_TOLERANCE
    ):
        raise finite.FiniteSelectionValidityFailure(
            "case-program global allowed-only replay failed"
        )
    return rows, {
        "cases": replayed,
        "maximum_scale_absolute_error": maximum_scale_error,
        "maximum_coordinate_absolute_error": maximum_coordinate_error,
        "absolute_tolerance": SCALE_REPLAY_TOLERANCE,
        "selection_target_tensor_reads": 0,
        "passed": True,
    }


def _validate_upstream_adapter(**kwargs: Any) -> Any:
    global _CASE_ROWS, _CASE_AUDIT
    result = _ORIGINAL_VALIDATE_UPSTREAM(**kwargs)
    selection_allowed = result[5]
    _CASE_ROWS, _CASE_AUDIT = _validate_and_replay_case_artifact(
        protocol=kwargs["protocol"],
        fit_artifact_dir=kwargs["fit_artifact_dir"],
        selection_allowed=selection_allowed,
    )
    finite_gate = kwargs["protocol"].get("case_program_finite_gate", {})
    if finite_gate != {
        "candidate_absolute_direct_fisher_one_sided_95pct_lower": 0.0,
        "candidate_absolute_direct_kl_one_sided_95pct_lower": 0.0,
        "candidate_absolute_suffix_fisher_one_sided_95pct_lower": 0.0,
        "direct_fisher_point_gain": MIN_DIRECT_FISHER_POINT_GAIN,
        "paired_direct_fisher_one_sided_95pct_lower": 0.0,
        "paired_direct_kl_one_sided_95pct_lower": 0.0,
        "paired_suffix_fisher_one_sided_95pct_lower": (
            finite.SUFFIX_FISHER_NONINFERIORITY_MARGIN
        ),
        "resampling_unit": "block",
    }:
        raise finite.FiniteSelectionValidityFailure(
            "case-program finite gate changed"
        )
    return result


def _prepare_cases_adapter(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    global _MAX_CANDIDATE_COORDINATE_ERROR
    block = kwargs["block"]
    allowed_path = kwargs["allowed_path"]
    allowed = torch.load(allowed_path, map_location="cpu", weights_only=True)
    block_id = str(block["block_id"])
    for case in allowed.get("cases", ()):
        key = (block_id, int(case["query_position"]), int(case["head"]))
        frozen = _CASE_ROWS.get(key)
        if frozen is None or frozen["case_key"] != str(case["case_key"]):
            raise finite.FiniteSelectionValidityFailure(
                f"finite case-scale join changed: {key}"
            )
    prepared, audit = _ORIGINAL_PREPARE_CASES(**kwargs)
    maximum_candidate_coordinate_error = 0.0
    for case in prepared:
        key = (block_id, int(case["query_position"]), int(case["head"]))
        scale = float(_CASE_ROWS[key]["scale"])
        base_reconstruction = case["reconstructions"]["unscaled_program"]
        fixed_reconstruction = case["reconstructions"]["context_program"]
        base_coordinates = case["predicted_targets"]["unscaled_program"]
        fixed_coordinates = case["predicted_targets"]["context_program"]
        candidate_reconstruction = base_reconstruction * scale
        candidate_coordinates = base_coordinates * scale
        observed_coordinates = case["bases"]["unscaled_program"] @ candidate_reconstruction
        error = float((observed_coordinates - candidate_coordinates).abs().max())
        maximum_candidate_coordinate_error = max(
            maximum_candidate_coordinate_error, error
        )
        if (
            not bool(torch.isfinite(candidate_reconstruction).all())
            or not bool(torch.isfinite(candidate_coordinates).all())
            or error > SCALE_REPLAY_TOLERANCE
        ):
            raise finite.FiniteSelectionValidityFailure(
                f"candidate reconstruction identity failed: {key}"
            )
        shared_support = case["supports"]["unscaled_program"]
        shared_basis = case["bases"]["unscaled_program"]
        shared_exact_edge = case["exact_edge_coordinates"]["unscaled_program"]
        shared_exact_unit = case["exact_unit_coordinates"]["unscaled_program"]
        shared_feature_hash = case["feature_rows_sha256"]["unscaled_program"]
        case["supports"] = {
            "context_program": shared_support,
            "fixed_head_program": shared_support.clone(),
        }
        case["bases"] = {
            "context_program": shared_basis,
            "fixed_head_program": shared_basis,
        }
        case["exact_edge_coordinates"] = {
            "context_program": shared_exact_edge,
            "fixed_head_program": shared_exact_edge.clone(),
        }
        case["exact_unit_coordinates"] = {
            "context_program": shared_exact_unit,
            "fixed_head_program": shared_exact_unit.clone(),
        }
        case["feature_rows_sha256"] = {
            "context_program": shared_feature_hash,
            "fixed_head_program": shared_feature_hash,
        }
        case["reconstructions"] = {
            "context_program": candidate_reconstruction,
            "fixed_head_program": fixed_reconstruction,
        }
        case["predicted_targets"] = {
            "context_program": candidate_coordinates,
            "fixed_head_program": fixed_coordinates,
        }
        case["case_program_scale"] = scale
    audit["maximum_candidate_scaled_coordinate_absolute_error"] = (
        maximum_candidate_coordinate_error
    )
    _MAX_CANDIDATE_COORDINATE_ERROR = max(
        _MAX_CANDIDATE_COORDINATE_ERROR, maximum_candidate_coordinate_error
    )
    return prepared, audit


def _atomic_json_adapter(path: Path, value: Any) -> None:
    if path.name == "finite_input_freeze.json":
        value = dict(value)
        value["phase"] = (
            "all_selection_base_reconstructions_case_scales_and_fixed_head_scales_"
            "frozen_before_finite_target_reads"
        )
        value["case_program_artifact_sha256"] = CASE_SEALED_HASHES
        value["case_program_fingerprint"] = CASE_PROGRAM_FINGERPRINT
        value["case_program_allowed_only_replay"] = _CASE_AUDIT
        value["case_scale_inventory_sha256"] = causal._fingerprint(
            [
                {
                    "block_id": key[0],
                    "query_position": key[1],
                    "head": key[2],
                    "case_key": row["case_key"],
                    "scale": row["scale"],
                }
                for key, row in sorted(_CASE_ROWS.items())
            ]
        )
    _ORIGINAL_ATOMIC_JSON(path, value)


def _aggregate_capture(*args: Any, **kwargs: Any) -> Any:
    global _LATEST_AGGREGATES
    aggregates, paired = _ORIGINAL_AGGREGATE(*args, **kwargs)
    _LATEST_AGGREGATES = aggregates
    return aggregates, paired


def _acceptance(paired: dict[str, Any]) -> dict[str, Any]:
    comparison = paired.get("fixed_head_program", {})
    direct_fisher = comparison.get("direct_fisher_recovery", {})
    direct_kl = comparison.get("direct_kl_recovery", {})
    suffix_fisher = comparison.get("suffix_fisher_recovery", {})
    candidate = _LATEST_AGGREGATES.get("context_program", {})
    absolute_direct_fisher = candidate.get("direct_fisher_recovery", {})
    absolute_direct_kl = candidate.get("direct_kl_recovery", {})
    absolute_suffix_fisher = candidate.get("suffix_fisher_recovery", {})
    required = (
        direct_fisher,
        direct_kl,
        suffix_fisher,
        absolute_direct_fisher,
        absolute_direct_kl,
        absolute_suffix_fisher,
    )
    if any(
        not isinstance(value.get("estimate"), float)
        or not math.isfinite(value["estimate"])
        or not isinstance(value.get("one_sided_lower_95"), float)
        or not math.isfinite(value["one_sided_lower_95"])
        for value in required
    ):
        raise finite.FiniteSelectionValidityFailure(
            "case-program primary finite inference is undefined"
        )
    checks = {
        "candidate_direct_fisher_absolute_lower_positive": (
            absolute_direct_fisher["one_sided_lower_95"] > 0.0
        ),
        "candidate_direct_kl_absolute_lower_positive": (
            absolute_direct_kl["one_sided_lower_95"] > 0.0
        ),
        "candidate_suffix_fisher_absolute_lower_positive": (
            absolute_suffix_fisher["one_sided_lower_95"] > 0.0
        ),
        "direct_fisher_paired_lower_positive": (
            direct_fisher["one_sided_lower_95"] > 0.0
        ),
        "direct_kl_paired_lower_positive": direct_kl["one_sided_lower_95"]
        > 0.0,
        "suffix_fisher_noninferiority_lower_above_minus_0.01": (
            suffix_fisher["one_sided_lower_95"]
            > finite.SUFFIX_FISHER_NONINFERIORITY_MARGIN
        ),
        "direct_fisher_point_gain_at_least_0.01": (
            direct_fisher["estimate"] >= MIN_DIRECT_FISHER_POINT_GAIN
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "absolute_candidate": {
            "direct_fisher": absolute_direct_fisher,
            "direct_kl": absolute_direct_kl,
            "suffix_fisher": absolute_suffix_fisher,
        },
        "paired_case_program_minus_fixed_head_baseline": {
            "direct_fisher": direct_fisher,
            "direct_kl": direct_kl,
            "suffix_fisher": suffix_fisher,
        },
    }


def _configure_adapter(case_program_artifact_dir: Path) -> None:
    global _CASE_ARTIFACT_DIR
    _CASE_ARTIFACT_DIR = case_program_artifact_dir.resolve()
    finite.ANALYSIS_NAME = ANALYSIS_NAME
    finite.BOOTSTRAP_SEED = BOOTSTRAP_SEED
    finite.ARMS = ARMS
    finite.REPLACEMENT_ARMS = REPLACEMENT_ARMS
    finite._source_hashes = _source_hashes
    finite._validate_upstream = _validate_upstream_adapter
    finite._prepare_cases = _prepare_cases_adapter
    finite._acceptance = _acceptance
    finite._atomic_json = _atomic_json_adapter
    causal._aggregate = _aggregate_capture


def _finalize_outputs(
    *, output_dir: Path, summary: dict[str, Any], case_program_artifact_dir: Path
) -> dict[str, Any]:
    summary["program_aliases"] = {
        "context_program": "frozen_context_conditioned_per_case_amplitude_program",
        "fixed_head_program": "frozen_fixed_per_head_fisher_baseline",
    }
    summary["frozen_baseline_head_scales"] = summary.pop("frozen_head_scales")
    summary["case_program"] = {
        "analysis_name": CASE_PROGRAM_ANALYSIS_NAME,
        "program_fingerprint": CASE_PROGRAM_FINGERPRINT,
        "program_sha256": CASE_PROGRAM_SHA256,
        "scale_clip": [SCALE_MIN, SCALE_MAX],
        "frozen_cases": len(_CASE_ROWS),
        "allowed_only_replay": _CASE_AUDIT,
    }
    summary["numerical_validity"][
        "maximum_candidate_scaled_coordinate_absolute_error"
    ] = _MAX_CANDIDATE_COORDINATE_ERROR
    summary["upstream"]["case_program_artifact_directory_basename"] = (
        case_program_artifact_dir.name
    )
    summary["upstream"]["case_program_artifact_sha256"] = CASE_SEALED_HASHES
    summary["upstream"]["case_program_selection_prediction_freeze_sha256"] = (
        CASE_SELECTION_FREEZE_SHA256
    )
    summary["upstream"]["case_program_selection_target_tensor_reads_before_freeze"] = 0
    summary["claim_status"] = "development_only_not_independent_confirmation"
    finite._atomic_json(output_dir / "summary.json", summary)

    config = finite._read_json(output_dir / "config.json")
    config["case_program_artifact"] = {
        "directory_basename": case_program_artifact_dir.name,
        "sealed_output_sha256": CASE_SEALED_HASHES,
        "program_fingerprint": CASE_PROGRAM_FINGERPRINT,
    }
    finite._atomic_json(output_dir / "config.json", config)
    manifest = finite._read_json(output_dir / "manifest.json")
    manifest["evaluated_case_program_artifact_sha256"] = CASE_SEALED_HASHES
    manifest["outputs_sha256"]["config.json"] = finite._sha256(
        output_dir / "config.json"
    )
    manifest["outputs_sha256"]["summary.json"] = finite._sha256(
        output_dir / "summary.json"
    )
    finite._atomic_json(output_dir / "manifest.json", manifest)
    return summary


def run(*, case_program_artifact_dir: Path, **kwargs: Any) -> dict[str, Any]:
    _configure_adapter(case_program_artifact_dir)
    summary = finite.run(**kwargs)
    return _finalize_outputs(
        output_dir=kwargs["output_dir"],
        summary=summary,
        case_program_artifact_dir=case_program_artifact_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--raw-corpus", type=Path, required=True)
    parser.add_argument("--case-program-artifact-dir", type=Path, required=True)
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
            case_program_artifact_dir=args.case_program_artifact_dir,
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
        finite.FiniteSelectionValidityFailure,
        causal.CausalProgramValidityFailure,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        if not output_preexisted:
            finite._write_failure(
                output_dir=args.output_dir,
                error=error,
                analysis_source_commit=args.analysis_source_commit,
            )
        raise
    except (finite.TechnicalGpuFailure, RuntimeError, OSError) as error:
        if not output_preexisted:
            classified = (
                error
                if isinstance(error, finite.TechnicalGpuFailure)
                else finite.TechnicalGpuFailure(str(error))
            )
            finite._write_failure(
                output_dir=args.output_dir,
                error=classified,
                analysis_source_commit=args.analysis_source_commit,
            )
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
