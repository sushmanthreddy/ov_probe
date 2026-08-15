"""Synthesize a readable context-conditioned Fisher amplitude program.

This is a GPT-2-only development experiment.  It leaves the frozen sparse
coordinate program, support, and decoder unchanged, and learns one compact
linear amplitude rule per layer-10 attention head.  Every input to the new
rule is computed from the twenty allowed pre-OV feature rows and the old
program's twenty predicted coordinates.

The experiment has two irreversible stages:

``fit``
    Use only the 512 fit blocks.  Select one shared ridge penalty with
    eight-fold whole-block cross-fitting, refit on all fit blocks, export a
    standard-library-only Python program, and hash-freeze it.

``selection``
    Replay the frozen program on all 64 selection blocks and hash-freeze every
    predicted scale before opening the stored Fisher sufficient statistics.
    This is a development proxy, never confirmatory evidence.

No model weights, V vectors, natural OV writes, causal-development blocks,
old final blocks, or technical-reserve blocks are read by this module.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import pprint
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-fisher-case-scale-program-v1"
PROGRAM_KIND = "gpt2_l10_context_fisher_case_scale_v1"

FIT_BLOCKS = 512
SELECTION_BLOCKS = 64
CASES_PER_BLOCK = 24
N_HEADS = 12
TOP_K = 20
FOLDS = 8
SCALE_MIN = 0.0
SCALE_MAX = 4.0
BASELINE_SCALE_MIN = 0.0
BASELINE_SCALE_MAX = 2.0
MIN_ENERGY = 1e-24

RIDGE_GRID: tuple[float | None, ...] = (None, 10.0, 1.0, 0.1, 0.01, 0.001, 0.0001)
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 2_026_081_501
MIN_OOF_GAIN = 0.01
MIN_SELECTION_GAIN = 0.005
MIN_GAP_FRACTION = 0.10

EXPECTED_BASE_PROGRAM_SHA256 = (
    "437f2eec85f94f704e51896cc8dc074098dfbe31cbcfb0d0d1ce07c90f88d69d"
)
EXPECTED_FIT_MANIFEST_SHA256 = (
    "fb7f16d1566689697dbd32d798a1cd2a608be384048387d6bd897fde8a65ec4a"
)
EXPECTED_CALIBRATION_MANIFEST_SHA256 = (
    "1caa44a56a89ba6e8085531f920ad94bb089533861679a4f9ffa1bcb32ef8fa5"
)
EXPECTED_FIT_METRICS_SHA256 = (
    "4f0b7b6c37bcbde5360ddcf4e979d912dbfd8c94f2c8a1c43a7e5a78bc2675b1"
)
EXPECTED_SELECTION_METRICS_SHA256 = (
    "c4b61b27db2711d501c293e66bce09d01331ecf84657c36413a8caa38239f7e4"
)
EXPECTED_CALIBRATION_FREEZE_SHA256 = (
    "7a45a54c1151b9edab9e5fc36d5768d11ce16dc5c6354686296da4633fa18d3a"
)

CASE_FEATURE_NAMES = (
    "query_is_47",
    "log1p_relative_distance",
    "log_attention_probability",
    "source_is_query",
    "mean_query_log_probability",
    "mean_source_log_probability",
    "rms_query_minus_source_log_probability",
    "prior_seen_fraction",
    "source_token_present",
    "log_base_coordinate_rms",
    "base_signed_mean_over_rms",
    "base_max_absolute_over_rms",
)


class CaseProgramValidityFailure(RuntimeError):
    """The data boundary, provenance, numerical contract, or replay failed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CaseProgramValidityFailure(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise CaseProgramValidityFailure(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_module(path: Path, name: str) -> types.ModuleType:
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise CaseProgramValidityFailure(f"cannot import program: {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _validate_roots(
    fit_root: Path, calibration_root: Path, *, include_selection_inputs: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    pinned = {
        fit_root / "synthesized_program.py": EXPECTED_BASE_PROGRAM_SHA256,
        fit_root / "manifest.json": EXPECTED_FIT_MANIFEST_SHA256,
        calibration_root / "manifest.json": EXPECTED_CALIBRATION_MANIFEST_SHA256,
        calibration_root / "fit_case_metrics.csv": EXPECTED_FIT_METRICS_SHA256,
    }
    if include_selection_inputs:
        pinned[calibration_root / "selection_case_metrics.csv"] = (
            EXPECTED_SELECTION_METRICS_SHA256
        )
        pinned[calibration_root / "calibration_freeze.json"] = (
            EXPECTED_CALIBRATION_FREEZE_SHA256
        )
    for path, expected in pinned.items():
        if not path.is_file() or _sha256(path) != expected:
            raise CaseProgramValidityFailure(f"pinned upstream input changed: {path}")

    fit_manifest = _read_json(fit_root / "manifest.json")
    calibration_manifest = _read_json(calibration_root / "manifest.json")
    if (
        fit_manifest.get("analysis_name") != "gpt2-l10-context-sparse-program-fit-v2"
        or fit_manifest.get("scientific_endpoint") != "DEVELOPMENT_PROGRAM_SELECTED"
        or fit_manifest.get("forbidden_roles_opened") != []
        or calibration_manifest.get("analysis_name")
        != "gpt2-l10-context-program-fisher-scalar-calibration-v1"
        or calibration_manifest.get("scientific_endpoint") != "SELECTION_PROXY_COMPLETE"
        or calibration_manifest.get("forbidden_roles_opened") != []
    ):
        raise CaseProgramValidityFailure("upstream scientific identity changed")
    if (
        calibration_manifest.get("outputs_sha256", {}).get("fit_case_metrics.csv")
        != EXPECTED_FIT_METRICS_SHA256
        or calibration_manifest.get("outputs_sha256", {}).get(
            "selection_case_metrics.csv"
        )
        != EXPECTED_SELECTION_METRICS_SHA256
        or calibration_manifest.get("calibration_freeze_sha256")
        != EXPECTED_CALIBRATION_FREEZE_SHA256
    ):
        raise CaseProgramValidityFailure("calibration manifest output binding changed")
    return fit_manifest, calibration_manifest


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise CaseProgramValidityFailure("cannot summarize an empty sequence")
    return math.fsum(float(value) for value in values) / len(values)


def _case_features(
    rows: Sequence[Mapping[str, float]], base_coordinates: Sequence[float]
) -> tuple[float, ...]:
    if len(rows) != TOP_K or len(base_coordinates) != TOP_K:
        raise CaseProgramValidityFailure("case features require twenty rows and coordinates")
    coordinates = tuple(float(value) for value in base_coordinates)
    rms = max(math.sqrt(_mean(tuple(value * value for value in coordinates))), 1e-300)
    query_logs = tuple(float(row["query_log_probability"]) for row in rows)
    source_logs = tuple(float(row["source_log_probability"]) for row in rows)
    differences = tuple(
        float(row["query_minus_source_log_probability"]) for row in rows
    )
    first = rows[0]
    result = (
        float(int(float(first["query_position"])) == 47),
        math.log1p(float(first["relative_distance"])),
        float(first["log_attention_probability"]),
        float(
            int(float(first["source_position"]))
            == int(float(first["query_position"]))
        ),
        _mean(query_logs),
        _mean(source_logs),
        math.sqrt(_mean(tuple(value * value for value in differences))),
        _mean(tuple(float(row["candidate_prior_count"]) > 0.0 for row in rows)),
        max(float(row["candidate_is_source_token"]) for row in rows),
        math.log(rms),
        _mean(coordinates) / rms,
        max(abs(value) for value in coordinates) / rms,
    )
    if len(result) != len(CASE_FEATURE_NAMES) or not all(map(math.isfinite, result)):
        raise CaseProgramValidityFailure("nonfinite or malformed case features")
    return result


def _load_allowed_records(
    *, role: str, fit_root: Path, fit_manifest: dict[str, Any], base_program: Any
) -> list[dict[str, Any]]:
    expected_blocks = FIT_BLOCKS if role == "fit" else SELECTION_BLOCKS
    allowed_hashes = fit_manifest.get("allowed_artifact_sha256", {})
    paths = sorted((fit_root / "artifacts" / "allowed").glob(f"{role}_*.pt"))
    if len(paths) != expected_blocks:
        raise CaseProgramValidityFailure(
            f"expected {expected_blocks} {role} allowed artifacts, found {len(paths)}"
        )
    support_index = {"query": 0, "source": 1, "mixed": 2}
    records: list[dict[str, Any]] = []
    for path in paths:
        relative = path.relative_to(fit_root).as_posix()
        if allowed_hashes.get(relative) != _sha256(path):
            raise CaseProgramValidityFailure(f"allowed artifact hash changed: {relative}")
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        block_id = str(artifact.get("block_id"))
        if artifact.get("role") != role or block_id != path.stem:
            raise CaseProgramValidityFailure(f"allowed artifact identity changed: {path}")
        if tuple(artifact.get("feature_names", ())) != tuple(base_program.FEATURE_NAMES):
            raise CaseProgramValidityFailure("allowed feature schema changed")
        cases = artifact.get("cases", ())
        if len(cases) != CASES_PER_BLOCK:
            raise CaseProgramValidityFailure(f"wrong case count in {path}")
        observed_keys: set[tuple[int, int]] = set()
        for case in cases:
            query = int(case["query_position"])
            head = int(case["head"])
            key = (query, head)
            if key in observed_keys or query not in (31, 47) or not 0 <= head < N_HEADS:
                raise CaseProgramValidityFailure(f"invalid case grid in {path}")
            observed_keys.add(key)
            mode = str(base_program.selected_support(head))
            index = support_index[mode]
            feature_tensor = case["feature_rows"]
            support_tensor = case["support_token_ids"]
            if tuple(feature_tensor.shape) != (3, TOP_K, len(base_program.FEATURE_NAMES)):
                raise CaseProgramValidityFailure("allowed feature tensor shape changed")
            if tuple(support_tensor.shape) != (3, TOP_K):
                raise CaseProgramValidityFailure("support tensor shape changed")
            named_rows = tuple(
                {
                    name: float(value)
                    for name, value in zip(base_program.FEATURE_NAMES, row, strict=True)
                }
                for row in feature_tensor[index].tolist()
            )
            base_coordinates = tuple(
                float(value)
                for value in base_program.predict_feature_rows(head, named_rows)
            )
            if len(base_coordinates) != TOP_K or not all(
                map(math.isfinite, base_coordinates)
            ):
                raise CaseProgramValidityFailure("base program produced invalid coordinates")
            records.append(
                {
                    "block_id": block_id,
                    "query_position": query,
                    "head": head,
                    "case_key": str(case["case_key"]),
                    "support_ids": tuple(int(value) for value in support_tensor[index]),
                    "rows": named_rows,
                    "base_coordinates": base_coordinates,
                    "features": _case_features(named_rows, base_coordinates),
                }
            )
    if len(records) != expected_blocks * CASES_PER_BLOCK:
        raise CaseProgramValidityFailure("allowed record inventory is incomplete")
    return records


def _allowed_freeze(records: list[dict[str, Any]], base_program_path: Path) -> dict[str, Any]:
    inventory = [
        {
            "block_id": row["block_id"],
            "query_position": row["query_position"],
            "head": row["head"],
            "case_key": row["case_key"],
            "support_ids": row["support_ids"],
            "features": row["features"],
            "base_coordinates": row["base_coordinates"],
        }
        for row in records
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "base_program_sha256": _sha256(base_program_path),
        "cases": len(records),
        "inventory_sha256": _fingerprint(inventory),
        "target_terms_opened": False,
    }


def _load_terms(path: Path, role: str) -> dict[tuple[str, int, int], dict[str, float]]:
    result: dict[tuple[str, int, int], dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            block_id = row["block_id"]
            key = (block_id, int(row["query_position"]), int(row["head"]))
            if not block_id.startswith(role + "_") or key in result:
                raise CaseProgramValidityFailure(f"invalid {role} Fisher row identity")
            values = {
                "target_energy": float(row["target_energy"]),
                "prediction_energy": float(row["prediction_energy"]),
                "dot": float(row["dot"]),
            }
            if (
                not all(map(math.isfinite, values.values()))
                or values["target_energy"] <= MIN_ENERGY
                or values["prediction_energy"] < 0.0
            ):
                raise CaseProgramValidityFailure(f"invalid Fisher sufficient terms: {key}")
            result[key] = values
    expected = (FIT_BLOCKS if role == "fit" else SELECTION_BLOCKS) * CASES_PER_BLOCK
    if len(result) != expected:
        raise CaseProgramValidityFailure(
            f"expected {expected} {role} Fisher rows, found {len(result)}"
        )
    return result


def _attach_terms(
    records: list[dict[str, Any]], terms: dict[tuple[str, int, int], dict[str, float]]
) -> None:
    keys: set[tuple[str, int, int]] = set()
    for record in records:
        key = (record["block_id"], record["query_position"], record["head"])
        if key not in terms:
            raise CaseProgramValidityFailure(f"missing Fisher terms for {key}")
        record.update(terms[key])
        keys.add(key)
    if keys != set(terms):
        raise CaseProgramValidityFailure("allowed/Fisher case inventories differ")


def _arrays(records: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = np.asarray([row["block_id"] for row in records], dtype=object)
    heads = np.asarray([row["head"] for row in records], dtype=np.int64)
    features = np.asarray([row["features"] for row in records], dtype=np.float64)
    target = np.asarray([row["target_energy"] for row in records], dtype=np.float64)
    prediction = np.asarray(
        [row["prediction_energy"] for row in records], dtype=np.float64
    )
    dot = np.asarray([row["dot"] for row in records], dtype=np.float64)
    block_target = {
        block: float(target[blocks == block].sum()) for block in sorted(set(blocks))
    }
    if any(value <= MIN_ENERGY or not math.isfinite(value) for value in block_target.values()):
        raise CaseProgramValidityFailure("invalid total block target energy")
    denominators = np.asarray([block_target[block] for block in blocks], dtype=np.float64)
    return {
        "blocks": blocks,
        "heads": heads,
        "features": features,
        "target": target,
        "prediction": prediction,
        "dot": dot,
        "block_target": block_target,
        "denominators": denominators,
    }


def _fit_head_model(
    arrays: dict[str, Any], mask: np.ndarray, head: int, ridge: float | None
) -> dict[str, Any]:
    selected = mask & (arrays["heads"] == head)
    if int(selected.sum()) == 0:
        raise CaseProgramValidityFailure(f"head {head} has no training rows")
    prediction = arrays["prediction"][selected]
    dot = arrays["dot"][selected]
    denominator = arrays["denominators"][selected]
    weights = prediction / denominator
    weight_sum = float(weights.sum())
    if weight_sum <= MIN_ENERGY:
        raise CaseProgramValidityFailure(f"head {head} has no Fisher prediction energy")
    baseline = float(np.sum(dot / denominator) / weight_sum)
    baseline = min(BASELINE_SCALE_MAX, max(BASELINE_SCALE_MIN, baseline))
    features = arrays["features"][selected]
    mean = np.sum(features * weights[:, None], axis=0) / weight_sum
    variance = np.sum((features - mean) ** 2 * weights[:, None], axis=0) / weight_sum
    scale = np.sqrt(np.maximum(variance, 0.0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    coefficient = np.zeros(len(CASE_FEATURE_NAMES), dtype=np.float64)
    if ridge is not None:
        standardized = (features - mean) / scale
        gram = (standardized.T * weights) @ standardized / weight_sum
        residual_dot = (dot - prediction * baseline) / denominator
        right = np.sum(standardized * residual_dot[:, None], axis=0) / weight_sum
        coefficient = np.linalg.solve(
            gram + float(ridge) * np.eye(len(CASE_FEATURE_NAMES)), right
        )
    values = (baseline, *mean.tolist(), *scale.tolist(), *coefficient.tolist())
    if not all(map(math.isfinite, values)):
        raise CaseProgramValidityFailure(f"nonfinite fitted model for head {head}")
    return {
        "baseline": baseline,
        "mean": tuple(float(value) for value in mean),
        "scale": tuple(float(value) for value in scale),
        "coefficient": tuple(float(value) for value in coefficient),
        "ridge": ridge,
    }


def _predict_scales(
    arrays: dict[str, Any], models: dict[int, dict[str, Any]], mask: np.ndarray
) -> np.ndarray:
    result = np.full(len(arrays["blocks"]), np.nan, dtype=np.float64)
    for head, model in models.items():
        selected = mask & (arrays["heads"] == head)
        standardized = (
            arrays["features"][selected] - np.asarray(model["mean"], dtype=np.float64)
        ) / np.asarray(model["scale"], dtype=np.float64)
        raw = float(model["baseline"]) + standardized @ np.asarray(
            model["coefficient"], dtype=np.float64
        )
        result[selected] = np.clip(raw, SCALE_MIN, SCALE_MAX)
    if bool(np.isnan(result[mask]).any()) or not bool(np.isfinite(result[mask]).all()):
        raise CaseProgramValidityFailure("model did not predict every selected row")
    return result


def _block_recovery(arrays: dict[str, Any], scales: np.ndarray) -> dict[str, float]:
    result: dict[str, float] = {}
    for block, denominator in arrays["block_target"].items():
        selected = arrays["blocks"] == block
        explained = np.sum(
            2.0 * scales[selected] * arrays["dot"][selected]
            - scales[selected] ** 2 * arrays["prediction"][selected]
        )
        result[block] = float(explained / denominator)
    return result


def _oracle_scales(arrays: dict[str, Any], cap: float | None) -> np.ndarray:
    values = np.divide(
        arrays["dot"],
        arrays["prediction"],
        out=np.zeros_like(arrays["dot"]),
        where=arrays["prediction"] > MIN_ENERGY,
    )
    upper = np.inf if cap is None else cap
    return np.clip(values, 0.0, upper)


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "blocks": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "standard_error": float(array.std(ddof=1) / math.sqrt(len(array))),
        "positive_blocks": int((array > 0.0).sum()),
    }


def _bootstrap(
    arms: dict[str, np.ndarray], *, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> tuple[dict[str, dict[str, float]], str]:
    lengths = {len(value) for value in arms.values()}
    if len(lengths) != 1:
        raise CaseProgramValidityFailure("bootstrap arms have unequal block counts")
    blocks = next(iter(lengths))
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, blocks, size=(draws, blocks), dtype=np.int32)
    digest = hashlib.sha256(indices.tobytes(order="C")).hexdigest()
    result: dict[str, dict[str, float]] = {}
    for name, values in arms.items():
        distribution = np.asarray(values, dtype=np.float64)[indices].mean(axis=1)
        result[name] = {
            "mean": float(np.mean(values)),
            "one_sided_95pct_lower": float(np.quantile(distribution, 0.05)),
            "two_sided_95pct_lower": float(np.quantile(distribution, 0.025)),
            "two_sided_95pct_upper": float(np.quantile(distribution, 0.975)),
        }
    return result, digest


def _folds(blocks: np.ndarray) -> np.ndarray:
    result = np.asarray([int(str(block).rsplit("_", 1)[1]) % FOLDS for block in blocks])
    unique_blocks = sorted(set(blocks))
    counts = {
        fold: len({block for block in unique_blocks if int(str(block).rsplit("_", 1)[1]) % FOLDS == fold})
        for fold in range(FOLDS)
    }
    if counts != {fold: FIT_BLOCKS // FOLDS for fold in range(FOLDS)}:
        raise CaseProgramValidityFailure(f"unexpected fold balance: {counts}")
    return result


def _cross_fit(arrays: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    fold_ids = _folds(arrays["blocks"])
    candidate_scales: dict[str, np.ndarray] = {}
    candidate_blocks: dict[str, np.ndarray] = {}
    ordered_blocks = sorted(arrays["block_target"])
    for ridge in RIDGE_GRID:
        label = "infinity" if ridge is None else format(ridge, ".10g")
        scales = np.full(len(fold_ids), np.nan, dtype=np.float64)
        for fold in range(FOLDS):
            train = fold_ids != fold
            validation = fold_ids == fold
            models = {
                head: _fit_head_model(arrays, train, head, ridge)
                for head in range(N_HEADS)
            }
            predicted = _predict_scales(arrays, models, validation)
            scales[validation] = predicted[validation]
        if bool(np.isnan(scales).any()):
            raise CaseProgramValidityFailure("cross-fit left predictions missing")
        block_map = _block_recovery(arrays, scales)
        candidate_scales[label] = scales
        candidate_blocks[label] = np.asarray(
            [block_map[block] for block in ordered_blocks], dtype=np.float64
        )

    means = {label: float(values.mean()) for label, values in candidate_blocks.items()}
    best_label = max(means, key=means.get)
    best_values = candidate_blocks[best_label]
    eligible: list[str] = []
    for ridge in RIDGE_GRID:
        label = "infinity" if ridge is None else format(ridge, ".10g")
        difference = best_values - candidate_blocks[label]
        standard_error = float(difference.std(ddof=1) / math.sqrt(len(difference)))
        if float(difference.mean()) <= standard_error + 1e-15:
            eligible.append(label)
    selected_label = eligible[0]
    selected_ridge = None if selected_label == "infinity" else float(selected_label)
    baseline = candidate_blocks["infinity"]
    selected = candidate_blocks[selected_label]
    bounded_oracle_scales = _oracle_scales(arrays, SCALE_MAX)
    bounded_oracle_map = _block_recovery(arrays, bounded_oracle_scales)
    bounded_oracle = np.asarray(
        [bounded_oracle_map[block] for block in ordered_blocks], dtype=np.float64
    )
    gain = selected - baseline
    oracle_gap = float(bounded_oracle.mean() - baseline.mean())
    gap_fraction = float(gain.mean() / oracle_gap) if oracle_gap > 0.0 else 0.0
    bootstrap, bootstrap_hash = _bootstrap(
        {
            "selected": selected,
            "baseline": baseline,
            "gain": gain,
            "bounded_oracle": bounded_oracle,
        }
    )
    summary = {
        "folds": FOLDS,
        "fold_assignment": "integer block suffix modulo eight",
        "candidate_mean_recovery": means,
        "best_mean_label": best_label,
        "one_standard_error_eligible": eligible,
        "selected_label": selected_label,
        "selected_ridge": selected_ridge,
        "baseline": _summary(baseline),
        "selected": _summary(selected),
        "paired_gain": {**_summary(gain), **bootstrap["gain"]},
        "bounded_oracle": _summary(bounded_oracle),
        "bounded_oracle_gap": oracle_gap,
        "gap_fraction_closed": gap_fraction,
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "index_matrix_sha256": bootstrap_hash,
            "resampling_unit": "block",
        },
    }
    summary["promotion_gate"] = {
        "point_gain_at_least_0.01": float(gain.mean()) >= MIN_OOF_GAIN,
        "one_sided_95pct_gain_lower_positive": bootstrap["gain"][
            "one_sided_95pct_lower"
        ]
        > 0.0,
        "closes_at_least_10pct_bounded_oracle_gap": gap_fraction >= MIN_GAP_FRACTION,
    }
    summary["promotion_gate"]["passed"] = all(summary["promotion_gate"].values())
    return summary, candidate_scales


def _program_parameters(
    arrays: dict[str, Any], selected_ridge: float | None
) -> dict[str, Any]:
    mask = np.ones(len(arrays["blocks"]), dtype=bool)
    models = {
        head: _fit_head_model(arrays, mask, head, selected_ridge)
        for head in range(N_HEADS)
    }
    return {
        "analysis_name": ANALYSIS_NAME,
        "program_kind": PROGRAM_KIND,
        "base_program_sha256": EXPECTED_BASE_PROGRAM_SHA256,
        "feature_names": CASE_FEATURE_NAMES,
        "scale_clip": (SCALE_MIN, SCALE_MAX),
        "ridge": selected_ridge,
        "models": models,
    }


def _export_program(base_path: Path, output_path: Path, parameters: dict[str, Any]) -> str:
    fingerprint = _fingerprint(parameters)
    models = parameters["models"]
    appendix = f'''\n\n# Context-conditioned Fisher amplitude program appended by {ANALYSIS_NAME}.
BASE_PROGRAM_FINGERPRINT = PROGRAM_FINGERPRINT
PROGRAM_FINGERPRINT = {fingerprint!r}
PROGRAM_KIND = {PROGRAM_KIND!r}
BASE_PROGRAM_SHA256 = {EXPECTED_BASE_PROGRAM_SHA256!r}
CASE_FEATURE_NAMES = {pprint.pformat(CASE_FEATURE_NAMES, width=100, sort_dicts=True)}
CASE_SCALE_CLIP = ({SCALE_MIN!r}, {SCALE_MAX!r})
CASE_RIDGE = {parameters["ridge"]!r}
CASE_MODELS = {pprint.pformat(models, width=100, sort_dicts=True)}
_BASE_PREDICT_ROW = predict_row
_BASE_PREDICT_FEATURE_ROWS = predict_feature_rows


def predict_base_row(head: int, row: Mapping[str, float]) -> float:
    """Return the original unscaled singleton coordinate."""
    return _BASE_PREDICT_ROW(head, row)


def predict_base_feature_rows(
    head: int, rows: Sequence[Mapping[str, float]]
) -> tuple[float, ...]:
    """Return the original program's twenty unscaled coordinates."""
    return _BASE_PREDICT_FEATURE_ROWS(head, rows)


def case_features(
    rows: Sequence[Mapping[str, float]], base_coordinates: Sequence[float]
) -> tuple[float, ...]:
    """Summarize one allowed pre-OV case in twelve readable numbers."""
    if len(rows) != TOP_K or len(base_coordinates) != TOP_K:
        raise ValueError("case_features expects exactly twenty rows and coordinates")
    coordinates = tuple(float(value) for value in base_coordinates)
    mean = lambda values: sum(float(value) for value in values) / len(values)
    rms = max((mean(tuple(value * value for value in coordinates))) ** 0.5, 1e-300)
    query_logs = tuple(float(row["query_log_probability"]) for row in rows)
    source_logs = tuple(float(row["source_log_probability"]) for row in rows)
    differences = tuple(float(row["query_minus_source_log_probability"]) for row in rows)
    first = rows[0]
    values = (
        float(int(float(first["query_position"])) == 47),
        __import__("math").log1p(float(first["relative_distance"])),
        float(first["log_attention_probability"]),
        float(int(float(first["source_position"])) == int(float(first["query_position"]))),
        mean(query_logs),
        mean(source_logs),
        mean(tuple(value * value for value in differences)) ** 0.5,
        mean(tuple(float(row["candidate_prior_count"]) > 0.0 for row in rows)),
        max(float(row["candidate_is_source_token"]) for row in rows),
        __import__("math").log(rms),
        mean(coordinates) / rms,
        max(abs(value) for value in coordinates) / rms,
    )
    if not all(__import__("math").isfinite(value) for value in values):
        raise ValueError("case features must be finite")
    return values


def explain_case_scale(
    head: int,
    rows: Sequence[Mapping[str, float]],
    base_coordinates: Sequence[float] | None = None,
):
    """Return the baseline and named additive terms used for one scale."""
    head = _validate_head(head)
    base = (
        tuple(float(value) for value in base_coordinates)
        if base_coordinates is not None
        else _BASE_PREDICT_FEATURE_ROWS(head, rows)
    )
    features = case_features(rows, base)
    model = CASE_MODELS[head]
    terms = tuple(
        (name, coefficient * ((value - mean) / scale))
        for name, value, mean, scale, coefficient in zip(
            CASE_FEATURE_NAMES,
            features,
            model["mean"],
            model["scale"],
            model["coefficient"],
            strict=True,
        )
    )
    raw = model["baseline"] + sum(value for _, value in terms)
    clipped = min(CASE_SCALE_CLIP[1], max(CASE_SCALE_CLIP[0], raw))
    return {{"baseline": model["baseline"], "terms": terms, "raw": raw, "scale": clipped}}


def predict_case_scale(
    head: int,
    rows: Sequence[Mapping[str, float]],
    base_coordinates: Sequence[float] | None = None,
) -> float:
    """Predict one nonnegative context-conditioned amplitude."""
    return float(explain_case_scale(head, rows, base_coordinates)["scale"])


def predict_feature_rows(
    head: int, rows: Sequence[Mapping[str, float]]
) -> tuple[float, ...]:
    """Return twenty coordinates multiplied by the predicted case amplitude."""
    base = _BASE_PREDICT_FEATURE_ROWS(head, rows)
    amplitude = predict_case_scale(head, rows, base)
    return tuple(amplitude * value for value in base)
'''
    output_path.write_text(base_path.read_text(encoding="utf-8") + appendix, encoding="utf-8")
    return fingerprint


def _replay_program(
    program_path: Path,
    records: list[dict[str, Any]],
    parameters: dict[str, Any],
) -> dict[str, Any]:
    program = _load_module(program_path, "_case_program_replay")
    expected_fingerprint = _fingerprint(parameters)
    if (
        getattr(program, "PROGRAM_KIND", None) != PROGRAM_KIND
        or getattr(program, "PROGRAM_FINGERPRINT", None) != expected_fingerprint
        or getattr(program, "BASE_PROGRAM_SHA256", None) != EXPECTED_BASE_PROGRAM_SHA256
        or tuple(getattr(program, "CASE_FEATURE_NAMES", ())) != CASE_FEATURE_NAMES
    ):
        raise CaseProgramValidityFailure("exported program identity replay failed")
    maximum_feature_error = 0.0
    maximum_scale_error = 0.0
    maximum_coordinate_error = 0.0
    for record in records:
        head = record["head"]
        observed_features = program.case_features(
            record["rows"], record["base_coordinates"]
        )
        maximum_feature_error = max(
            maximum_feature_error,
            max(
                abs(left - right)
                for left, right in zip(
                    observed_features, record["features"], strict=True
                )
            ),
        )
        model = parameters["models"][head]
        raw = float(model["baseline"]) + sum(
            coefficient * ((value - mean) / scale)
            for coefficient, value, mean, scale in zip(
                model["coefficient"],
                record["features"],
                model["mean"],
                model["scale"],
                strict=True,
            )
        )
        expected_scale = min(SCALE_MAX, max(SCALE_MIN, raw))
        observed_scale = program.predict_case_scale(
            head, record["rows"], record["base_coordinates"]
        )
        maximum_scale_error = max(maximum_scale_error, abs(expected_scale - observed_scale))
        observed_coordinates = program.predict_feature_rows(head, record["rows"])
        maximum_coordinate_error = max(
            maximum_coordinate_error,
            max(
                abs(observed - expected_scale * base)
                for observed, base in zip(
                    observed_coordinates, record["base_coordinates"], strict=True
                )
            ),
        )
    tolerance = 1e-12
    if max(maximum_feature_error, maximum_scale_error, maximum_coordinate_error) > tolerance:
        raise CaseProgramValidityFailure("exported program replay exceeded tolerance")
    return {
        "cases": len(records),
        "absolute_tolerance": tolerance,
        "maximum_feature_error": maximum_feature_error,
        "maximum_scale_error": maximum_scale_error,
        "maximum_coordinate_error": maximum_coordinate_error,
        "passed": True,
    }


def _plot_fit(output_dir: Path, cross_fit: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["fixed" if value == "infinity" else value for value in cross_fit["candidate_mean_recovery"]]
    values = [100.0 * cross_fit["candidate_mean_recovery"][key] for key in cross_fit["candidate_mean_recovery"]]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.plot(range(len(labels)), values, marker="o", color="#315a7d")
    selected = cross_fit["selected_label"]
    selected_index = list(cross_fit["candidate_mean_recovery"]).index(selected)
    axis.scatter([selected_index], [values[selected_index]], s=90, color="#c44e52", zorder=3)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_xlabel("Ridge penalty (fixed = no context correction)")
    axis.set_ylabel("8-fold OOF direct-Fisher recovery (%)")
    axis.set_title("Context-conditioned OV amplitude program selection")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "fit_oof_regularization.png", dpi=180)
    plt.close(figure)


def _run_fit(fit_root: Path, calibration_root: Path, output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise CaseProgramValidityFailure("fit output directory must be new and empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_manifest, _ = _validate_roots(
        fit_root, calibration_root, include_selection_inputs=False
    )
    base_path = fit_root / "synthesized_program.py"
    base_program = _load_module(base_path, "_case_program_base")
    records = _load_allowed_records(
        role="fit", fit_root=fit_root, fit_manifest=fit_manifest, base_program=base_program
    )
    allowed_freeze = _allowed_freeze(records, base_path)
    _write_json(output_dir / "fit_allowed_freeze.json", allowed_freeze)

    terms = _load_terms(calibration_root / "fit_case_metrics.csv", "fit")
    _attach_terms(records, terms)
    arrays = _arrays(records)
    cross_fit, candidate_scales = _cross_fit(arrays)
    if not cross_fit["promotion_gate"]["passed"]:
        endpoint = "FIT_OOF_GATE_FAILED"
    else:
        endpoint = "FIT_OOF_GATE_PASSED"
    selected_label = cross_fit["selected_label"]
    parameters = _program_parameters(arrays, cross_fit["selected_ridge"])
    program_path = output_dir / "synthesized_case_program.py"
    program_fingerprint = _export_program(base_path, program_path, parameters)
    replay = _replay_program(program_path, records, parameters)

    baseline_scales = candidate_scales["infinity"]
    selected_scales = candidate_scales[selected_label]
    bounded_oracle_scales = _oracle_scales(arrays, SCALE_MAX)
    case_rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        case_rows.append(
            {
                "block_id": record["block_id"],
                "query_position": record["query_position"],
                "head": record["head"],
                "fold": int(record["block_id"].rsplit("_", 1)[1]) % FOLDS,
                "baseline_scale": float(baseline_scales[index]),
                "candidate_scale": float(selected_scales[index]),
                "bounded_oracle_scale": float(bounded_oracle_scales[index]),
            }
        )
    _write_csv(output_dir / "fit_oof_case_scales.csv", case_rows)
    search_rows = [
        {
            "ridge": label,
            "mean_oof_recovery": recovery,
            "selected": label == selected_label,
        }
        for label, recovery in cross_fit["candidate_mean_recovery"].items()
    ]
    _write_csv(output_dir / "fit_candidate_search.csv", search_rows)
    parameter_path = output_dir / "program_parameters.json"
    _write_json(parameter_path, parameters)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": "fit_only",
        "scientific_endpoint": endpoint,
        "counts": {"blocks": FIT_BLOCKS, "cases": len(records), "heads": N_HEADS},
        "cross_fit": cross_fit,
        "program": {
            "kind": PROGRAM_KIND,
            "fingerprint": program_fingerprint,
            "sha256": _sha256(program_path),
            "base_program_sha256": EXPECTED_BASE_PROGRAM_SHA256,
            "scale_clip": [SCALE_MIN, SCALE_MAX],
            "case_features": list(CASE_FEATURE_NAMES),
            "ridge": cross_fit["selected_ridge"],
        },
        "export_replay": replay,
        "information_boundary": {
            "roles_opened": ["fit"],
            "selection_targets_opened": False,
            "causal_development_opened": False,
            "old_final_opened": False,
            "technical_reserve_opened": False,
        },
    }
    _write_json(output_dir / "fit_summary.json", summary)
    _plot_fit(output_dir, cross_fit)
    freeze_outputs = (
        "fit_allowed_freeze.json",
        "fit_candidate_search.csv",
        "fit_oof_case_scales.csv",
        "fit_oof_regularization.png",
        "fit_summary.json",
        "program_parameters.json",
        "synthesized_case_program.py",
    )
    freeze = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": "fit_program_frozen_before_selection_targets",
        "program_fingerprint": program_fingerprint,
        "outputs_sha256": {
            name: _sha256(output_dir / name) for name in freeze_outputs
        },
        "selection_target_rows_opened": 0,
        "forbidden_roles_opened": [],
    }
    _write_json(output_dir / "program_freeze.json", freeze)
    print(json.dumps(summary, indent=2, sort_keys=True))


def _load_frozen_program(output_dir: Path) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    freeze_path = output_dir / "program_freeze.json"
    if not freeze_path.is_file():
        raise CaseProgramValidityFailure("selection requires a completed program freeze")
    freeze = _read_json(freeze_path)
    if (
        freeze.get("analysis_name") != ANALYSIS_NAME
        or freeze.get("phase") != "fit_program_frozen_before_selection_targets"
        or freeze.get("selection_target_rows_opened") != 0
        or freeze.get("forbidden_roles_opened") != []
    ):
        raise CaseProgramValidityFailure("program freeze identity changed")
    for name, expected in freeze.get("outputs_sha256", {}).items():
        path = output_dir / name
        if not path.is_file() or _sha256(path) != expected:
            raise CaseProgramValidityFailure(f"frozen fit output changed: {name}")
    fit_summary = _read_json(output_dir / "fit_summary.json")
    if not fit_summary.get("cross_fit", {}).get("promotion_gate", {}).get("passed"):
        raise CaseProgramValidityFailure("fit OOF promotion gate did not pass")
    parameters = _read_json(output_dir / "program_parameters.json")
    program_path = output_dir / "synthesized_case_program.py"
    program = _load_module(program_path, "_case_program_selection")
    if (
        getattr(program, "PROGRAM_KIND", None) != PROGRAM_KIND
        or getattr(program, "PROGRAM_FINGERPRINT", None)
        != freeze.get("program_fingerprint")
    ):
        raise CaseProgramValidityFailure("frozen program identity failed")
    return program, fit_summary, parameters


def _plot_selection(
    output_dir: Path,
    summaries: dict[str, dict[str, float]],
    records: list[dict[str, Any]],
    candidate_scales: np.ndarray,
    baseline_scales: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Fixed head", "Context program", "Bounded oracle")
    keys = ("baseline", "candidate", "bounded_oracle")
    means = [100.0 * summaries[key]["mean"] for key in keys]
    lower = [100.0 * (summaries[key]["mean"] - summaries[key]["two_sided_95pct_lower"]) for key in keys]
    upper = [100.0 * (summaries[key]["two_sided_95pct_upper"] - summaries[key]["mean"]) for key in keys]
    figure, axis = plt.subplots(figsize=(7.0, 4.4))
    colors = ("#7f7f7f", "#315a7d", "#c44e52")
    axis.bar(labels, means, color=colors, yerr=np.asarray([lower, upper]), capsize=5)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Selection direct-Fisher recovery (%)")
    axis.set_title("Executable OV amplitude program: development proxy")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "selection_proxy_recovery.png", dpi=180)
    plt.close(figure)

    heads = np.asarray([row["head"] for row in records], dtype=np.int64)
    data = [candidate_scales[heads == head] - baseline_scales[heads == head] for head in range(N_HEADS)]
    figure, axis = plt.subplots(figsize=(8.2, 4.3))
    axis.boxplot(data, showfliers=False)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("GPT-2 layer-10 attention head")
    axis.set_ylabel("Context scale − fixed scale")
    axis.set_title("How much the readable program changes each head's amplitude")
    axis.set_xticks(range(1, N_HEADS + 1), range(N_HEADS))
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "selection_scale_adjustments.png", dpi=180)
    plt.close(figure)


def _run_selection(fit_root: Path, calibration_root: Path, output_dir: Path) -> None:
    fit_manifest, _ = _validate_roots(
        fit_root, calibration_root, include_selection_inputs=True
    )
    program, fit_summary, _ = _load_frozen_program(output_dir)
    if (output_dir / "selection_summary.json").exists():
        raise CaseProgramValidityFailure("selection endpoint already exists; refusing rerun")

    # Prediction phase: only allowed pre-OV artifacts and the frozen program.
    original_base_program = _load_module(
        fit_root / "synthesized_program.py", "_case_program_selection_base"
    )
    records = _load_allowed_records(
        role="selection",
        fit_root=fit_root,
        fit_manifest=fit_manifest,
        base_program=original_base_program,
    )
    candidate_scales = np.asarray(
        [
            program.predict_case_scale(
                row["head"], row["rows"], row["base_coordinates"]
            )
            for row in records
        ],
        dtype=np.float64,
    )
    if not bool(np.isfinite(candidate_scales).all()):
        raise CaseProgramValidityFailure("selection scales are nonfinite")
    prediction_rows = [
        {
            "block_id": row["block_id"],
            "query_position": row["query_position"],
            "head": row["head"],
            "case_key": row["case_key"],
            "candidate_scale": float(candidate_scales[index]),
        }
        for index, row in enumerate(records)
    ]
    prediction_path = output_dir / "selection_predictions.csv"
    _write_csv(prediction_path, prediction_rows)
    prediction_freeze = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": "all_selection_predictions_frozen_before_target_terms",
        "blocks": SELECTION_BLOCKS,
        "cases": len(records),
        "program_sha256": _sha256(output_dir / "synthesized_case_program.py"),
        "predictions_sha256": _sha256(prediction_path),
        "prediction_inventory_sha256": _fingerprint(prediction_rows),
        "selection_target_rows_opened": 0,
    }
    prediction_freeze_path = output_dir / "selection_prediction_freeze.json"
    _write_json(prediction_freeze_path, prediction_freeze)

    # Outcome phase starts only after the complete global prediction freeze.
    terms = _load_terms(calibration_root / "selection_case_metrics.csv", "selection")
    _attach_terms(records, terms)
    arrays = _arrays(records)
    calibration = _read_json(calibration_root / "calibration_freeze.json")
    head_scales = {
        int(head): float(specification["scale"])
        for head, specification in calibration["calibration"]["per_head"].items()
    }
    baseline_scales = np.asarray(
        [head_scales[int(head)] for head in arrays["heads"]], dtype=np.float64
    )
    bounded_oracle_scales = _oracle_scales(arrays, SCALE_MAX)
    unbounded_oracle_scales = _oracle_scales(arrays, None)
    scale_arms = {
        "baseline": baseline_scales,
        "candidate": candidate_scales,
        "bounded_oracle": bounded_oracle_scales,
        "nonnegative_oracle": unbounded_oracle_scales,
        "unscaled": np.ones(len(records), dtype=np.float64),
        "zero": np.zeros(len(records), dtype=np.float64),
    }
    ordered_blocks = sorted(arrays["block_target"])
    block_arms: dict[str, np.ndarray] = {}
    block_maps: dict[str, dict[str, float]] = {}
    for name, scales in scale_arms.items():
        block_map = _block_recovery(arrays, scales)
        block_maps[name] = block_map
        block_arms[name] = np.asarray(
            [block_map[block] for block in ordered_blocks], dtype=np.float64
        )
    block_arms["gain"] = block_arms["candidate"] - block_arms["baseline"]
    bootstrap, bootstrap_hash = _bootstrap(block_arms)
    oracle_gap = float(block_arms["bounded_oracle"].mean() - block_arms["baseline"].mean())
    gain = float(block_arms["gain"].mean())
    gap_fraction = gain / oracle_gap if oracle_gap > 0.0 else 0.0
    gates = {
        "candidate_absolute_lower_positive": bootstrap["candidate"][
            "one_sided_95pct_lower"
        ]
        > 0.0,
        "paired_gain_lower_positive": bootstrap["gain"]["one_sided_95pct_lower"]
        > 0.0,
        "point_gain_at_least_0.005": gain >= MIN_SELECTION_GAIN,
        "closes_at_least_10pct_bounded_oracle_gap": gap_fraction >= MIN_GAP_FRACTION,
    }
    gates["passed"] = all(gates.values())
    case_rows: list[dict[str, Any]] = []
    for index, row in enumerate(records):
        target = arrays["target"][index]
        prediction = arrays["prediction"][index]
        dot = arrays["dot"][index]
        candidate = candidate_scales[index]
        baseline = baseline_scales[index]
        case_rows.append(
            {
                "block_id": row["block_id"],
                "query_position": row["query_position"],
                "head": row["head"],
                "baseline_scale": float(baseline),
                "candidate_scale": float(candidate),
                "bounded_oracle_scale": float(bounded_oracle_scales[index]),
                "baseline_recovery": float((2.0 * baseline * dot - baseline * baseline * prediction) / target),
                "candidate_recovery": float((2.0 * candidate * dot - candidate * candidate * prediction) / target),
            }
        )
    _write_csv(output_dir / "selection_case_results.csv", case_rows)
    block_rows = [
        {
            "block_id": block,
            **{name + "_recovery": block_maps[name][block] for name in scale_arms},
            "candidate_gain_over_baseline": block_maps["candidate"][block]
            - block_maps["baseline"][block],
        }
        for block in ordered_blocks
    ]
    _write_csv(output_dir / "selection_block_results.csv", block_rows)
    arm_summaries = {
        name: {**_summary(values), **bootstrap[name]}
        for name, values in block_arms.items()
    }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": "selection_development_proxy",
        "scientific_endpoint": (
            "SELECTION_PROXY_GATE_PASSED" if gates["passed"] else "SELECTION_PROXY_GATE_FAILED"
        ),
        "counts": {"blocks": SELECTION_BLOCKS, "cases": len(records), "heads": N_HEADS},
        "fit_program": fit_summary["program"],
        "recovery": arm_summaries,
        "bounded_oracle_gap": oracle_gap,
        "gap_fraction_closed": gap_fraction,
        "promotion_gate": gates,
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "index_matrix_sha256": bootstrap_hash,
            "resampling_unit": "block",
            "shared_across_arms": True,
        },
        "information_boundary": {
            "selection_predictions_sha256": _sha256(prediction_path),
            "selection_prediction_freeze_sha256": _sha256(prediction_freeze_path),
            "all_predictions_frozen_before_target_terms": True,
            "roles_opened": ["fit", "selection"],
            "causal_development_opened": False,
            "old_final_opened": False,
            "technical_reserve_opened": False,
            "claim_status": "development_only",
        },
    }
    _write_json(output_dir / "selection_summary.json", summary)
    _plot_selection(output_dir, arm_summaries, records, candidate_scales, baseline_scales)
    outputs = (
        "selection_block_results.csv",
        "selection_case_results.csv",
        "selection_prediction_freeze.json",
        "selection_predictions.csv",
        "selection_proxy_recovery.png",
        "selection_scale_adjustments.png",
        "selection_summary.json",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "complete": True,
        "scientific_endpoint": summary["scientific_endpoint"],
        "program_freeze_sha256": _sha256(output_dir / "program_freeze.json"),
        "outputs_sha256": {name: _sha256(output_dir / name) for name in outputs},
        "forbidden_roles_opened": [],
    }
    _write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "selection"))
    parser.add_argument("--fit-root", type=Path, required=True)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    fit_root = args.fit_root.resolve()
    calibration_root = args.calibration_root.resolve()
    output_dir = args.output_dir.resolve()
    if args.stage == "fit":
        _run_fit(fit_root, calibration_root, output_dir)
    else:
        _run_selection(fit_root, calibration_root, output_dir)


if __name__ == "__main__":
    main()
