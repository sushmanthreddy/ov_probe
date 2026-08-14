#!/usr/bin/env python3
"""Post-failure conditioning diagnostic for the GPT-2 L10 sparse OV basis.

This is deliberately an acquisition-only, development diagnostic.  It consumes
the completed ``fit`` and ``selection`` allowed/target artifacts from a fit run
that stopped before model fitting.  It does not accept a corpus path, does not
load final-model outputs, and refuses directories containing a synthesized
program or fit/selection endpoint files.

For every acquired case and each query/source/mixed 20-token support, the script
reconstructs the pre-query-centred unembedding basis and measures its spectrum.
It then compares the existing exact Moore-Penrose lift with scale-relative
truncated-SVD and ridge lifts.  The stored target coordinates and unit OV write
are labels used only to quantify coordinate residual, unit-write residual
energy, and decoder norm amplification.  These are oracle decoder diagnostics,
not program-prediction or causal results.

The output directory must not already exist.  All results are first written to
a sibling staging directory and published by one rename only after every input
hash, artifact firewall, inventory, and output hash check succeeds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from safetensors import safe_open


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-basis-conditioning-post-failure-v1"
EXPECTED_SOURCE_ANALYSIS = "gpt2-l10-context-sparse-program-fit-v1"
EXPECTED_SOURCE_FINGERPRINT = (
    "108d5582804b6e0be63a2f84b5d9783c85d70cfdef8bdac9234f3e4c26b454b5"
)
EXPECTED_SOURCE_COMMIT = "bb03d2be658c82f1fd0adb7f3a582c7044f1301b"
EXPECTED_MODEL_ID = "openai-community/gpt2"
EXPECTED_MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
EXPECTED_LAYER = 10
EXPECTED_ROLES = ("fit", "selection")
FORBIDDEN_ROLES = ("causal_development", "untouched_final", "technical_reserve")
EXPECTED_ROLE_BLOCKS = {"fit": 512, "selection": 64}
QUERY_POSITIONS = (31, 47)
N_HEADS = 12
D_MODEL = 768
VOCAB_SIZE = 50_257
TOP_K = 20
SUPPORTS = ("query", "source", "mixed")
FEATURE_NAMES = (
    "query_position",
    "source_position",
    "relative_distance",
    "attention_probability",
    "log_attention_probability",
    "support_rank",
    "query_log_probability",
    "source_log_probability",
    "query_minus_source_log_probability",
    "candidate_is_query_token",
    "candidate_is_source_token",
    "candidate_prior_count",
    "candidate_nearest_prior_distance",
    "support_is_query",
    "support_is_source",
    "support_is_mixed",
)

# These are the gates frozen in gpt2_l10_context_program.py for the failed fit.
CURRENT_RANK_RELATIVE_TOLERANCE = 1e-12
CURRENT_MAX_BASIS_CONDITION = 1e8
EXPECTED_CONTROL_HASHES = {
    "config.json": "9aaf3ed02b65ecdc7cf11ae4035d247c2df3799a137daba02133394602e8bcfc",
    "acquisition_progress.json": "01f46e3188f671b3361a247e1f9231e55b1fe13dcb3e1108b1463157edfcc36e",
    "allowed_artifact_manifest.json": "88179f181d60c61c8da64ee6adb96c04bcb2058138a829652bb37186c1215db1",
    "target_artifact_manifest.json": "c8ed36a76cda79aba4bb433a56b796cd8e7e5a7a4625e4e9b3e1e4654fbf9643",
}
DEFAULT_TSVD_RELATIVE_THRESHOLDS = (1e-12, 1e-10, 1e-8, 1e-6)
# A ridge scale r means lambda=(r*s_max)^2.  Thus the corresponding singular
# direction is shrunk by one half at s=r*s_max.
DEFAULT_RIDGE_RELATIVE_SCALES = (1e-10, 1e-8, 1e-6, 1e-4)
SUMMARY_QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
COORDINATE_IDENTITY_RTOL = 1e-9
COORDINATE_IDENTITY_ATOL = 1e-10

FORBIDDEN_ALLOWED_KEYS = {
    "coordinate",
    "coordinates",
    "natural_vector",
    "target",
    "target_coordinates",
    "unit_write",
    "value",
    "value_projection",
}
ALLOWED_PAYLOAD_KEYS = {
    "schema_version",
    "artifact_kind",
    "analysis_name",
    "block_key",
    "block_id",
    "role",
    "token_ids_sha256",
    "feature_names",
    "support_names",
    "query_centers",
    "cases",
}
ALLOWED_CASE_KEYS = {
    "case_key",
    "query_position",
    "head",
    "source_position",
    "attention_probability",
    "support_token_ids",
    "feature_rows",
}
TARGET_PAYLOAD_KEYS = {
    "schema_version",
    "artifact_kind",
    "analysis_name",
    "block_key",
    "cases",
}
TARGET_CASE_KEYS = {"case_key", "unit_write", "coordinates"}
POST_ACQUISITION_OUTPUTS = (
    "acquisition.csv",
    "training_clipping.csv",
    "candidate_model_metrics.csv",
    "selected_models.csv",
    "selection_case_rows.csv",
    "selection_block_rows.csv",
    "synthesized_program.py",
    "program_export_replay_audit.json",
    "summary.json",
    "manifest.json",
)
HEX_SHA256 = set("0123456789abcdef")

BASIS_FIELDS_BASE = (
    "block_id",
    "role",
    "case_key",
    "query_position",
    "head",
    "source_position",
    "support",
    "support_index",
    "singular_value_max",
    "singular_value_min",
    "smallest_relative_singular_value",
    "condition_number",
    "log10_condition_number",
    "machine_relative_tolerance",
    "machine_rank",
    "current_rank",
    "current_decoder_gate_pass",
    "current_decoder_gate_reason",
    "target_coordinate_l2_norm",
    "unit_write_l2_norm",
    "coordinate_identity_max_abs_error",
    "coordinate_identity_relative_l2_error",
)
DECODER_FIELDS = (
    "block_id",
    "role",
    "case_key",
    "query_position",
    "head",
    "source_position",
    "support",
    "method_id",
    "method_family",
    "relative_parameter",
    "effective_rank",
    "effective_degrees_of_freedom",
    "current_decoder_gate_pass",
    "coordinate_l2_error",
    "coordinate_relative_l2_error",
    "unit_write_error_l2_energy",
    "unit_write_residual_energy_fraction",
    "unit_write_energy_recovery",
    "reconstruction_l2_norm",
    "reconstruction_to_unit_write_norm_ratio",
    "reconstruction_to_exact_norm_ratio",
    "target_specific_decoder_norm_gain",
    "operator_l2_norm_gain",
    "log10_operator_l2_norm_gain",
)
GROUP_SUMMARY_FIELDS = (
    "scope",
    "role",
    "support",
    "method_id",
    "method_family",
    "relative_parameter",
    "metric",
    "count",
    "finite_count",
    "nonfinite_count",
    "mean",
    "standard_deviation",
    "minimum",
    "q01",
    "q05",
    "q25",
    "median",
    "q75",
    "q95",
    "q99",
    "maximum",
)


class DiagnosticValidityError(RuntimeError):
    """An input boundary, provenance, or numerical invariant was violated."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(struct.pack(f"<{value.ndim}q", *value.shape))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DiagnosticValidityError(f"cannot read JSON: {path}") from error
    if not isinstance(value, dict):
        raise DiagnosticValidityError(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(HEX_SHA256)
    )


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_keys(child)


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise DiagnosticValidityError(
            f"{label} keys changed: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _require_finite_tensor(
    value: Any, shape: tuple[int, ...], label: str, *, integral: bool = False
) -> torch.Tensor:
    if not torch.is_tensor(value) or tuple(value.shape) != shape:
        raise DiagnosticValidityError(f"{label} has the wrong tensor shape")
    if integral:
        if value.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise DiagnosticValidityError(f"{label} must be an integer tensor")
    else:
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise DiagnosticValidityError(f"{label} must be a finite floating tensor")
    return value


def _parse_relative_values(text: str, label: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{label} must be comma-separated floats") from error
    if (
        not values
        or any(not math.isfinite(value) or value <= 0.0 or value >= 1.0 for value in values)
        or len(set(values)) != len(values)
    ):
        raise argparse.ArgumentTypeError(
            f"{label} values must be unique, finite, and strictly between zero and one"
        )
    return tuple(sorted(values))


def _parameter_slug(value: float) -> str:
    return f"{value:.0e}".replace("+", "p").replace("-", "m")


def _resolve_model_safetensors(
    *, explicit_path: Path | None, cache_dir: Path | None, revision: str
) -> tuple[Path, Path | None, str]:
    if (explicit_path is None) == (cache_dir is None):
        raise DiagnosticValidityError(
            "supply exactly one of --model-safetensors or --model-cache-dir"
        )
    if explicit_path is not None:
        # Do not resolve a Hugging Face snapshot symlink to its hash-named blob.
        path = explicit_path.expanduser().absolute()
        if not path.is_file():
            raise DiagnosticValidityError(
                "--model-safetensors must name an existing safetensors file"
            )
        return path, None, "explicit_safetensors"

    assert cache_dir is not None
    root = cache_dir.expanduser().resolve()
    candidates = (
        root / "model.safetensors",
        root / "snapshots" / revision / "model.safetensors",
        root
        / "models--openai-community--gpt2"
        / "snapshots"
        / revision
        / "model.safetensors",
    )
    # Keep the snapshot-side path instead of resolving its Hugging Face blob
    # symlink: config.json is a sibling in the snapshot, not in blobs/.
    found = sorted(
        {candidate.absolute() for candidate in candidates if candidate.is_file()},
        key=str,
    )
    if len(found) != 1:
        raise DiagnosticValidityError(
            f"expected one exact GPT-2 snapshot under --model-cache-dir, found {len(found)}"
        )
    config_path = found[0].with_name("config.json")
    if not config_path.is_file():
        raise DiagnosticValidityError("an exact cache snapshot must include config.json")
    return found[0], config_path.resolve(), "exact_huggingface_cache"


def _validate_source_config(
    config: Mapping[str, Any], progress: Mapping[str, Any]
) -> tuple[dict[str, Any], str, str]:
    if (
        config.get("schema_version") != 1
        or config.get("analysis_name") != EXPECTED_SOURCE_ANALYSIS
        or config.get("analysis_fingerprint") != EXPECTED_SOURCE_FINGERPRINT
        or config.get("analysis_source_commit") != EXPECTED_SOURCE_COMMIT
    ):
        raise DiagnosticValidityError("source run config schema/analysis changed")
    if set(config.get("opened_outcome_roles", ())) != set(EXPECTED_ROLES):
        raise DiagnosticValidityError("source config did not open exactly fit and selection")
    if set(config.get("unopened_outcome_roles", ())) != set(FORBIDDEN_ROLES):
        raise DiagnosticValidityError("source config forbidden-role declaration changed")
    protocol = config.get("protocol")
    if not isinstance(protocol, dict):
        raise DiagnosticValidityError("source config has no embedded protocol")
    model = protocol.get("model")
    program = protocol.get("program")
    corpus = protocol.get("corpus")
    if not all(isinstance(value, dict) for value in (model, program, corpus)):
        raise DiagnosticValidityError("source protocol sections are malformed")
    if (
        model.get("id") != EXPECTED_MODEL_ID
        or model.get("revision") != EXPECTED_MODEL_REVISION
        or model.get("layer") != EXPECTED_LAYER
        or tuple(model.get("queries", ())) != QUERY_POSITIONS
        or tuple(program.get("supports", ())) != SUPPORTS
        or program.get("top_k") != TOP_K
        or set(corpus.get("authorized_roles", ())) != set(EXPECTED_ROLES)
        or set(corpus.get("forbidden_roles", ())) != set(FORBIDDEN_ROLES)
    ):
        raise DiagnosticValidityError("source protocol is not the frozen GPT-2 L10 design")
    role_counts = corpus.get("role_counts")
    if not isinstance(role_counts, dict) or any(
        role_counts.get(role) != count for role, count in EXPECTED_ROLE_BLOCKS.items()
    ):
        raise DiagnosticValidityError("source protocol fit/selection block counts changed")
    expected_total = sum(EXPECTED_ROLE_BLOCKS.values())
    if (
        progress.get("completed_blocks") != expected_total
        or progress.get("total_blocks") != expected_total
        or progress.get("fit_blocks_completed") != EXPECTED_ROLE_BLOCKS["fit"]
        or progress.get("selection_blocks_completed") != EXPECTED_ROLE_BLOCKS["selection"]
        or progress.get("forbidden_roles_opened") != []
    ):
        raise DiagnosticValidityError("acquisition did not complete behind the role firewall")
    model_hashes = model.get("asset_sha256")
    if not isinstance(model_hashes, dict):
        raise DiagnosticValidityError("model asset hash declaration is missing")
    model_sha = model_hashes.get("model.safetensors")
    config_sha = model_hashes.get("config.json")
    if not _valid_sha256(model_sha) or not _valid_sha256(config_sha):
        raise DiagnosticValidityError("model asset hashes are malformed")
    return protocol, str(model_sha), str(config_sha)


def _read_artifact_manifest(
    path: Path, expected_kind: str, expected_prefix: str
) -> dict[str, str]:
    manifest = _read_json(path)
    if (
        manifest.get("schema_version") != 1
        or manifest.get("analysis_name") != EXPECTED_SOURCE_ANALYSIS
        or manifest.get("artifact_kind") != expected_kind
    ):
        raise DiagnosticValidityError(f"artifact manifest header changed: {path.name}")
    hashes = manifest.get("files_sha256")
    if not isinstance(hashes, dict) or len(hashes) != sum(EXPECTED_ROLE_BLOCKS.values()):
        raise DiagnosticValidityError(f"artifact manifest inventory is incomplete: {path.name}")
    result: dict[str, str] = {}
    seen_blocks: set[str] = set()
    for relative, digest in hashes.items():
        if not isinstance(relative, str) or not _valid_sha256(digest):
            raise DiagnosticValidityError(f"malformed artifact inventory row: {path.name}")
        relative_path = Path(relative)
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or len(relative_path.parts) != 3
            or tuple(relative_path.parts[:2]) != ("artifacts", expected_prefix)
            or relative_path.suffix != ".pt"
        ):
            raise DiagnosticValidityError(f"unsafe artifact path in {path.name}: {relative}")
        block_id = relative_path.stem
        if not block_id or block_id in seen_blocks:
            raise DiagnosticValidityError(f"duplicate artifact block in {path.name}")
        seen_blocks.add(block_id)
        result[relative] = str(digest)
    return result


def _validate_inventory(
    acquisition_dir: Path,
    allowed_hashes: Mapping[str, str],
    target_hashes: Mapping[str, str],
) -> tuple[str, ...]:
    allowed_blocks = {Path(path).stem for path in allowed_hashes}
    target_blocks = {Path(path).stem for path in target_hashes}
    if allowed_blocks != target_blocks:
        raise DiagnosticValidityError("allowed and target artifact block inventories differ")
    expected_paths = {acquisition_dir / path for path in (*allowed_hashes, *target_hashes)}
    actual_paths = set((acquisition_dir / "artifacts").rglob("*.pt"))
    if actual_paths != expected_paths:
        missing = len(expected_paths - actual_paths)
        extra = len(actual_paths - expected_paths)
        raise DiagnosticValidityError(
            f"artifact filesystem inventory differs from manifests: missing={missing}, extra={extra}"
        )
    if any(not path.is_file() for path in expected_paths):
        raise DiagnosticValidityError("artifact inventory contains a non-file")
    return tuple(sorted(allowed_blocks))


def _validate_allowed_payload(
    payload: Any,
    *,
    block_id: str,
    corpus_sha256: str,
) -> tuple[str, list[dict[str, Any]], dict[str, torch.Tensor]]:
    if not isinstance(payload, dict):
        raise DiagnosticValidityError(f"allowed payload is not a dictionary: {block_id}")
    _require_exact_keys(payload, ALLOWED_PAYLOAD_KEYS, f"allowed payload {block_id}")
    forbidden = {key for key in _walk_keys(payload) if key in FORBIDDEN_ALLOWED_KEYS}
    if forbidden:
        raise DiagnosticValidityError(
            f"target leakage in allowed artifact {block_id}: {sorted(forbidden)}"
        )
    if (
        payload.get("schema_version") != 1
        or payload.get("artifact_kind") != "allowed_preov_features"
        or payload.get("analysis_name") != EXPECTED_SOURCE_ANALYSIS
        or payload.get("block_id") != block_id
        or payload.get("role") not in EXPECTED_ROLES
        or tuple(payload.get("feature_names", ())) != FEATURE_NAMES
        or tuple(payload.get("support_names", ())) != SUPPORTS
    ):
        raise DiagnosticValidityError(f"allowed payload header changed: {block_id}")
    token_hash = payload.get("token_ids_sha256")
    if not _valid_sha256(token_hash):
        raise DiagnosticValidityError(f"invalid token hash: {block_id}")
    expected_block_key = _fingerprint(
        {
            "analysis_name": EXPECTED_SOURCE_ANALYSIS,
            "corpus_sha256": corpus_sha256,
            "block_id": block_id,
            "role": payload["role"],
            "token_ids_sha256": token_hash,
        }
    )
    if payload.get("block_key") != expected_block_key:
        raise DiagnosticValidityError(f"block key does not bind to config/corpus: {block_id}")
    centers = payload.get("query_centers")
    if not isinstance(centers, dict) or set(centers) != {str(q) for q in QUERY_POSITIONS}:
        raise DiagnosticValidityError(f"query-center inventory changed: {block_id}")
    checked_centers = {
        key: _require_finite_tensor(value, (D_MODEL,), f"query center {block_id}/{key}").double()
        for key, value in centers.items()
    }
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != len(QUERY_POSITIONS) * N_HEADS:
        raise DiagnosticValidityError(f"allowed case inventory changed: {block_id}")
    seen_pairs: set[tuple[int, int]] = set()
    seen_keys: set[str] = set()
    checked_cases: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise DiagnosticValidityError(f"allowed case is not a dictionary: {block_id}/{index}")
        _require_exact_keys(case, ALLOWED_CASE_KEYS, f"allowed case {block_id}/{index}")
        query = case.get("query_position")
        head = case.get("head")
        source = case.get("source_position")
        attention = case.get("attention_probability")
        case_key = case.get("case_key")
        if (
            query not in QUERY_POSITIONS
            or not isinstance(head, int)
            or head < 0
            or head >= N_HEADS
            or not isinstance(source, int)
            or source < 0
            or source > query
            or not isinstance(attention, (int, float))
            or not math.isfinite(float(attention))
            or float(attention) <= 0.0
            or float(attention) > 1.0
            or not _valid_sha256(case_key)
        ):
            raise DiagnosticValidityError(f"malformed allowed case: {block_id}/{index}")
        if (query, head) in seen_pairs or str(case_key) in seen_keys:
            raise DiagnosticValidityError(f"duplicate allowed case: {block_id}/{index}")
        seen_pairs.add((int(query), int(head)))
        seen_keys.add(str(case_key))
        support_ids = _require_finite_tensor(
            case.get("support_token_ids"),
            (len(SUPPORTS), TOP_K),
            f"support IDs {block_id}/{index}",
            integral=True,
        ).long()
        if bool((support_ids < 0).any()) or bool((support_ids >= VOCAB_SIZE).any()):
            raise DiagnosticValidityError(f"support token out of range: {block_id}/{index}")
        if any(len(set(row.tolist())) != TOP_K for row in support_ids):
            raise DiagnosticValidityError(f"duplicate support token: {block_id}/{index}")
        feature_rows = _require_finite_tensor(
            case.get("feature_rows"),
            (len(SUPPORTS), TOP_K, len(FEATURE_NAMES)),
            f"feature rows {block_id}/{index}",
        ).double()
        center_hash = _tensor_sha256(checked_centers[str(query)])
        expected_case_key = _fingerprint(
            {
                "analysis_name": EXPECTED_SOURCE_ANALYSIS,
                "corpus_sha256": corpus_sha256,
                "block_id": block_id,
                "token_ids_sha256": token_hash,
                "query": query,
                "head": head,
                "source": source,
                "query_center_sha256": center_hash,
                "support_token_ids_sha256": _tensor_sha256(support_ids),
                "feature_rows_sha256": _tensor_sha256(feature_rows),
            }
        )
        if case_key != expected_case_key:
            raise DiagnosticValidityError(f"case key failed recomputation: {block_id}/{index}")
        checked_cases.append(
            {
                **case,
                "support_token_ids": support_ids,
                "feature_rows": feature_rows,
            }
        )
    expected_pairs = {(query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)}
    if seen_pairs != expected_pairs:
        raise DiagnosticValidityError(f"query/head grid is incomplete: {block_id}")
    return str(payload["role"]), checked_cases, checked_centers


def _validate_target_payload(
    payload: Any, *, block_id: str, block_key: str
) -> dict[str, dict[str, torch.Tensor]]:
    if not isinstance(payload, dict):
        raise DiagnosticValidityError(f"target payload is not a dictionary: {block_id}")
    _require_exact_keys(payload, TARGET_PAYLOAD_KEYS, f"target payload {block_id}")
    if (
        payload.get("schema_version") != 1
        or payload.get("artifact_kind") != "target_unit_source_writes"
        or payload.get("analysis_name") != EXPECTED_SOURCE_ANALYSIS
        or payload.get("block_key") != block_key
    ):
        raise DiagnosticValidityError(f"target payload header/key changed: {block_id}")
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != len(QUERY_POSITIONS) * N_HEADS:
        raise DiagnosticValidityError(f"target case inventory changed: {block_id}")
    result: dict[str, dict[str, torch.Tensor]] = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise DiagnosticValidityError(f"target case is not a dictionary: {block_id}/{index}")
        _require_exact_keys(case, TARGET_CASE_KEYS, f"target case {block_id}/{index}")
        case_key = case.get("case_key")
        if not _valid_sha256(case_key) or str(case_key) in result:
            raise DiagnosticValidityError(f"invalid/duplicate target case key: {block_id}/{index}")
        result[str(case_key)] = {
            "unit_write": _require_finite_tensor(
                case.get("unit_write"), (D_MODEL,), f"unit write {block_id}/{index}"
            ).double(),
            "coordinates": _require_finite_tensor(
                case.get("coordinates"),
                (len(SUPPORTS), TOP_K),
                f"coordinates {block_id}/{index}",
            ).double(),
        }
    return result


def _load_unembedding(path: Path) -> tuple[torch.Tensor, str]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if "lm_head.weight" in keys:
            key = "lm_head.weight"
        elif "transformer.wte.weight" in keys:
            key = "transformer.wte.weight"
        elif "wte.weight" in keys:
            # Transformers 5.x stores GPT-2's tied embedding under this key.
            key = "wte.weight"
        else:
            raise DiagnosticValidityError(
                "checkpoint has no recognized GPT-2 tied-unembedding tensor"
            )
        unembedding = handle.get_tensor(key)
    if (
        not unembedding.is_floating_point()
        or tuple(unembedding.shape) != (VOCAB_SIZE, D_MODEL)
        or not bool(torch.isfinite(unembedding).all())
    ):
        raise DiagnosticValidityError("GPT-2 unembedding has the wrong shape or values")
    return unembedding.double(), key


def _method_specs(
    tsvd_thresholds: Sequence[float], ridge_scales: Sequence[float]
) -> tuple[dict[str, Any], ...]:
    specs: list[dict[str, Any]] = [
        {
            "method_id": "current_exact_pseudoinverse",
            "family": "exact_pseudoinverse",
            "relative_parameter": None,
        }
    ]
    specs.extend(
        {
            "method_id": f"truncated_svd_rtol_{_parameter_slug(value)}",
            "family": "truncated_svd",
            "relative_parameter": float(value),
        }
        for value in tsvd_thresholds
    )
    specs.extend(
        {
            "method_id": f"ridge_relative_scale_{_parameter_slug(value)}",
            "family": "ridge_spectral",
            "relative_parameter": float(value),
        }
        for value in ridge_scales
    )
    return tuple(specs)


def _decoder_spectral_coefficients(
    *,
    singular_values: torch.Tensor,
    target_spectral_coordinates: torch.Tensor,
    spec: Mapping[str, Any],
) -> tuple[torch.Tensor, int, float, float]:
    family = spec["family"]
    maximum = singular_values[0]
    positive = singular_values > 0.0
    if family == "exact_pseudoinverse":
        keep = positive
        filters = torch.where(keep, singular_values.reciprocal(), 0.0)
        effective_df = float(keep.sum())
    elif family == "truncated_svd":
        threshold = maximum * float(spec["relative_parameter"])
        keep = singular_values > threshold
        filters = torch.where(keep, singular_values.reciprocal(), 0.0)
        effective_df = float(keep.sum())
    elif family == "ridge_spectral":
        relative_scale = float(spec["relative_parameter"])
        ridge_lambda = (maximum * relative_scale).square()
        keep = positive
        filters = singular_values / (singular_values.square() + ridge_lambda)
        effective_df = float(
            (singular_values.square() / (singular_values.square() + ridge_lambda)).sum()
        )
    else:
        raise DiagnosticValidityError(f"unknown decoder family: {family}")
    coefficients = filters * target_spectral_coordinates
    if not bool(torch.isfinite(coefficients).all()):
        raise DiagnosticValidityError(f"nonfinite decoder result: {spec['method_id']}")
    operator_gain = float(filters.abs().max())
    return coefficients, int(keep.sum()), effective_df, operator_gain


def _append_metrics(
    store: dict[Any, dict[str, list[float]]], key: Any, values: Mapping[str, float]
) -> None:
    for metric, value in values.items():
        store[key][metric].append(float(value))


def _distribution(values: Sequence[float]) -> dict[str, int | float | None]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    result: dict[str, int | float | None] = {
        "count": int(array.size),
        "finite_count": int(finite.size),
        "nonfinite_count": int(array.size - finite.size),
    }
    names = ("q01", "q05", "q25", "median", "q75", "q95", "q99")
    if finite.size == 0:
        result.update(
            {
                "mean": None,
                "standard_deviation": None,
                "minimum": None,
                **{name: None for name in names},
                "maximum": None,
            }
        )
        return result
    quantiles = np.quantile(finite, SUMMARY_QUANTILES)
    result.update(
        {
            "mean": float(finite.mean()),
            "standard_deviation": float(finite.std()),
            "minimum": float(finite.min()),
            **{name: float(value) for name, value in zip(names, quantiles, strict=True)},
            "maximum": float(finite.max()),
        }
    )
    return result


def _summary_rows(
    store: Mapping[Any, Mapping[str, Sequence[float]]], *, decoder: bool
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in sorted(store, key=lambda value: tuple(str(item) for item in value)):
        if decoder:
            scope, role, support, method_id, family, parameter = key
        else:
            scope, role, support = key
            method_id, family, parameter = "", "", ""
        for metric in sorted(store[key]):
            rows.append(
                {
                    "scope": scope,
                    "role": role,
                    "support": support,
                    "method_id": method_id,
                    "method_family": family,
                    "relative_parameter": parameter,
                    "metric": metric,
                    **_distribution(store[key][metric]),
                }
            )
    return rows


def _write_rows(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _run(args: argparse.Namespace, staging_dir: Path) -> None:
    acquisition_dir = args.acquisition_dir.expanduser().resolve()
    if not acquisition_dir.is_dir():
        raise DiagnosticValidityError("--acquisition-dir must be an existing directory")
    for name in POST_ACQUISITION_OUTPUTS:
        if (acquisition_dir / name).exists():
            raise DiagnosticValidityError(
                f"refusing a run that progressed beyond acquisition: found {name}"
            )
    required = (
        "config.json",
        "acquisition_progress.json",
        "allowed_artifact_manifest.json",
        "target_artifact_manifest.json",
    )
    if any(not (acquisition_dir / name).is_file() for name in required):
        raise DiagnosticValidityError("acquisition-only directory is incomplete")
    control_hashes = {name: _sha256(acquisition_dir / name) for name in required}
    if control_hashes != EXPECTED_CONTROL_HASHES:
        raise DiagnosticValidityError(
            "acquisition control hashes do not match the exact failed _002 run"
        )

    source_config = _read_json(acquisition_dir / "config.json")
    progress = _read_json(acquisition_dir / "acquisition_progress.json")
    _, expected_model_sha, expected_model_config_sha = _validate_source_config(
        source_config, progress
    )
    corpus_sha = source_config.get("input_sha256", {}).get("corpus")
    if not _valid_sha256(corpus_sha):
        raise DiagnosticValidityError("source config corpus fingerprint is malformed")
    allowed_manifest_path = acquisition_dir / "allowed_artifact_manifest.json"
    target_manifest_path = acquisition_dir / "target_artifact_manifest.json"
    allowed_hashes = _read_artifact_manifest(
        allowed_manifest_path, "allowed_preov_features", "allowed"
    )
    target_hashes = _read_artifact_manifest(
        target_manifest_path, "target_unit_source_writes", "targets"
    )
    block_ids = _validate_inventory(acquisition_dir, allowed_hashes, target_hashes)

    model_path, model_config_path, model_source = _resolve_model_safetensors(
        explicit_path=args.model_safetensors,
        cache_dir=args.model_cache_dir,
        revision=EXPECTED_MODEL_REVISION,
    )
    observed_model_sha = _sha256(model_path)
    if observed_model_sha != expected_model_sha:
        raise DiagnosticValidityError("model.safetensors does not match the source protocol")
    model_input_hashes = {"model.safetensors": observed_model_sha}
    if model_config_path is not None:
        observed_config_sha = _sha256(model_config_path)
        if observed_config_sha != expected_model_config_sha:
            raise DiagnosticValidityError("cache config.json does not match the source protocol")
        model_input_hashes["config.json"] = observed_config_sha
    unembedding, unembedding_key = _load_unembedding(model_path)

    source_path = Path(__file__).resolve()
    source_sha = _sha256(source_path)
    method_specs = _method_specs(args.tsvd_relative_thresholds, args.ridge_relative_scales)
    analysis_fingerprint = _fingerprint(
        {
            "analysis_name": ANALYSIS_NAME,
            "source_sha256": source_sha,
            "source_run_analysis_fingerprint": source_config.get("analysis_fingerprint"),
            "source_control_sha256": control_hashes,
            "allowed_manifest_sha256": control_hashes["allowed_artifact_manifest.json"],
            "target_manifest_sha256": control_hashes["target_artifact_manifest.json"],
            "model_input_sha256": model_input_hashes,
            "method_specs": method_specs,
        }
    )

    rank_tolerances = tuple(
        sorted({CURRENT_RANK_RELATIVE_TOLERANCE, *args.tsvd_relative_thresholds})
    )
    rank_fields = tuple(
        f"rank_at_relative_tolerance_{_parameter_slug(value)}" for value in rank_tolerances
    )
    basis_fields = (*BASIS_FIELDS_BASE, *rank_fields)
    basis_metrics: dict[Any, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    decoder_metrics: dict[Any, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    role_blocks: Counter[str] = Counter()
    role_cases: Counter[str] = Counter()
    basis_count = 0
    decoder_count = 0
    current_gate_passes = 0
    artifact_bytes = 0

    input_audit_path = staging_dir / "input_artifact_audit.csv"
    basis_path = staging_dir / "basis_condition_rows.csv"
    decoder_path = staging_dir / "decoder_comparison_rows.csv"
    with (
        input_audit_path.open("x", encoding="utf-8", newline="") as audit_handle,
        basis_path.open("x", encoding="utf-8", newline="") as basis_handle,
        decoder_path.open("x", encoding="utf-8", newline="") as decoder_handle,
    ):
        audit_writer = csv.DictWriter(
            audit_handle,
            fieldnames=(
                "artifact_kind",
                "block_id",
                "relative_path",
                "expected_sha256",
                "observed_sha256",
                "bytes",
            ),
        )
        basis_writer = csv.DictWriter(basis_handle, fieldnames=basis_fields)
        decoder_writer = csv.DictWriter(decoder_handle, fieldnames=DECODER_FIELDS)
        audit_writer.writeheader()
        basis_writer.writeheader()
        decoder_writer.writeheader()

        for block_id in block_ids:
            allowed_relative = f"artifacts/allowed/{block_id}.pt"
            target_relative = f"artifacts/targets/{block_id}.pt"
            allowed_path = acquisition_dir / allowed_relative
            target_path = acquisition_dir / target_relative
            for kind, relative, path, expected_hash in (
                ("allowed_preov_features", allowed_relative, allowed_path, allowed_hashes[allowed_relative]),
                ("target_unit_source_writes", target_relative, target_path, target_hashes[target_relative]),
            ):
                observed_hash = _sha256(path)
                if observed_hash != expected_hash:
                    raise DiagnosticValidityError(f"artifact hash mismatch: {relative}")
                size = path.stat().st_size
                artifact_bytes += size
                audit_writer.writerow(
                    {
                        "artifact_kind": kind,
                        "block_id": block_id,
                        "relative_path": relative,
                        "expected_sha256": expected_hash,
                        "observed_sha256": observed_hash,
                        "bytes": size,
                    }
                )
            allowed_payload = torch.load(allowed_path, map_location="cpu", weights_only=True)
            target_payload = torch.load(target_path, map_location="cpu", weights_only=True)
            role, allowed_cases, centers = _validate_allowed_payload(
                allowed_payload, block_id=block_id, corpus_sha256=str(corpus_sha)
            )
            target_by_key = _validate_target_payload(
                target_payload, block_id=block_id, block_key=str(allowed_payload["block_key"])
            )
            if set(target_by_key) != {str(case["case_key"]) for case in allowed_cases}:
                raise DiagnosticValidityError(f"allowed/target cases do not join exactly: {block_id}")
            role_blocks[role] += 1
            role_cases[role] += len(allowed_cases)

            for case in allowed_cases:
                case_key = str(case["case_key"])
                query = int(case["query_position"])
                head = int(case["head"])
                source = int(case["source_position"])
                target = target_by_key[case_key]
                unit_write = target["unit_write"]
                unit_norm = float(torch.linalg.vector_norm(unit_write))
                unit_energy = unit_norm * unit_norm
                if not math.isfinite(unit_energy) or unit_energy <= 0.0:
                    raise DiagnosticValidityError(f"zero/nonfinite unit write: {block_id}/{case_key}")
                pending_decoder_rows: list[dict[str, Any]] = []

                for support_index, support in enumerate(SUPPORTS):
                    token_ids = case["support_token_ids"][support_index]
                    basis = unembedding[token_ids] - centers[str(query)]
                    coordinates = target["coordinates"][support_index]
                    coordinate_recomputed = basis @ unit_write
                    coordinate_delta = coordinate_recomputed - coordinates
                    coordinate_identity_max = float(coordinate_delta.abs().max())
                    coordinate_norm = float(torch.linalg.vector_norm(coordinates))
                    coordinate_recomputed_norm = float(
                        torch.linalg.vector_norm(coordinate_recomputed)
                    )
                    coordinate_identity_relative = float(
                        torch.linalg.vector_norm(coordinate_delta)
                        / max(
                            coordinate_norm,
                            coordinate_recomputed_norm,
                            torch.finfo(torch.float64).tiny,
                        )
                    )
                    coordinate_scale = float(coordinates.abs().max())
                    if coordinate_identity_max > (
                        COORDINATE_IDENTITY_ATOL + COORDINATE_IDENTITY_RTOL * coordinate_scale
                    ):
                        raise DiagnosticValidityError(
                            f"coordinates do not match exact checkpoint basis: {block_id}/{case_key}/{support}"
                        )

                    u_matrix, singular_values, vh_matrix = torch.linalg.svd(
                        basis, full_matrices=False
                    )
                    singular_max = float(singular_values[0])
                    singular_min = float(singular_values[-1])
                    if not math.isfinite(singular_max) or singular_max <= 0.0:
                        raise DiagnosticValidityError(
                            f"invalid basis spectrum: {block_id}/{case_key}/{support}"
                        )
                    condition = singular_max / singular_min if singular_min > 0.0 else math.inf
                    log_condition = math.log10(condition) if condition > 0.0 else -math.inf
                    relative_min = singular_min / singular_max
                    machine_tolerance = (
                        max(TOP_K, D_MODEL)
                        * torch.finfo(torch.float64).eps
                    )
                    machine_rank = int(
                        (singular_values > singular_values[0] * machine_tolerance).sum()
                    )
                    ranks = {
                        tolerance: int(
                            (singular_values > singular_values[0] * tolerance).sum()
                        )
                        for tolerance in rank_tolerances
                    }
                    current_rank = ranks[CURRENT_RANK_RELATIVE_TOLERANCE]
                    gate_pass = (
                        current_rank == TOP_K
                        and math.isfinite(condition)
                        and condition < CURRENT_MAX_BASIS_CONDITION
                    )
                    if current_rank != TOP_K:
                        gate_reason = "relative_rank_below_20"
                    elif not math.isfinite(condition):
                        gate_reason = "nonfinite_condition"
                    elif condition >= CURRENT_MAX_BASIS_CONDITION:
                        gate_reason = "condition_at_least_1e8"
                    else:
                        gate_reason = "pass"
                    current_gate_passes += int(gate_pass)
                    basis_count += 1

                    basis_row: dict[str, Any] = {
                        "block_id": block_id,
                        "role": role,
                        "case_key": case_key,
                        "query_position": query,
                        "head": head,
                        "source_position": source,
                        "support": support,
                        "support_index": support_index,
                        "singular_value_max": singular_max,
                        "singular_value_min": singular_min,
                        "smallest_relative_singular_value": relative_min,
                        "condition_number": condition,
                        "log10_condition_number": log_condition,
                        "machine_relative_tolerance": machine_tolerance,
                        "machine_rank": machine_rank,
                        "current_rank": current_rank,
                        "current_decoder_gate_pass": int(gate_pass),
                        "current_decoder_gate_reason": gate_reason,
                        "target_coordinate_l2_norm": coordinate_norm,
                        "unit_write_l2_norm": unit_norm,
                        "coordinate_identity_max_abs_error": coordinate_identity_max,
                        "coordinate_identity_relative_l2_error": coordinate_identity_relative,
                    }
                    for tolerance in rank_tolerances:
                        basis_row[
                            f"rank_at_relative_tolerance_{_parameter_slug(tolerance)}"
                        ] = ranks[tolerance]
                    basis_writer.writerow(basis_row)
                    basis_values = {
                        "condition_number": condition,
                        "log10_condition_number": log_condition,
                        "smallest_relative_singular_value": relative_min,
                        "machine_rank": float(machine_rank),
                        "current_rank": float(current_rank),
                        "current_decoder_gate_pass": float(gate_pass),
                        "coordinate_identity_relative_l2_error": coordinate_identity_relative,
                    }
                    basis_values.update(
                        {
                            f"rank_at_relative_tolerance_{_parameter_slug(tolerance)}": float(
                                ranks[tolerance]
                            )
                            for tolerance in rank_tolerances
                        }
                    )
                    _append_metrics(
                        basis_metrics,
                        ("role_support", role, support),
                        basis_values,
                    )
                    _append_metrics(
                        basis_metrics,
                        ("overall", "all", "all"),
                        basis_values,
                    )

                    target_spectral = u_matrix.T @ coordinates
                    unit_spectral = vh_matrix @ unit_write
                    exact_coefficients, _, _, _ = _decoder_spectral_coefficients(
                        singular_values=singular_values,
                        target_spectral_coordinates=target_spectral,
                        spec=method_specs[0],
                    )
                    exact_norm = float(torch.linalg.vector_norm(exact_coefficients))
                    for spec in method_specs:
                        coefficients, effective_rank, effective_df, operator_gain = (
                            _decoder_spectral_coefficients(
                                singular_values=singular_values,
                                target_spectral_coordinates=target_spectral,
                                spec=spec,
                            )
                        )
                        coordinate_error_spectral = (
                            singular_values * coefficients - target_spectral
                        )
                        coordinate_error_norm = float(
                            torch.linalg.vector_norm(coordinate_error_spectral)
                        )
                        reconstruction_energy = float(coefficients @ coefficients)
                        reconstruction_norm = math.sqrt(max(0.0, reconstruction_energy))
                        reconstruction_unit_dot = float(coefficients @ unit_spectral)
                        unit_error_energy = (
                            unit_energy
                            + reconstruction_energy
                            - 2.0 * reconstruction_unit_dot
                        )
                        roundoff_scale = max(
                            unit_energy, reconstruction_energy, abs(reconstruction_unit_dot), 1.0
                        )
                        if unit_error_energy < -1e-12 * roundoff_scale:
                            raise DiagnosticValidityError(
                                f"negative spectral residual energy: {block_id}/{case_key}/{support}"
                            )
                        unit_error_energy = max(0.0, unit_error_energy)
                        decoder_values = {
                            "coordinate_relative_l2_error": coordinate_error_norm
                            / max(coordinate_norm, torch.finfo(torch.float64).tiny),
                            "unit_write_residual_energy_fraction": unit_error_energy
                            / unit_energy,
                            "unit_write_energy_recovery": 1.0 - unit_error_energy / unit_energy,
                            "reconstruction_to_unit_write_norm_ratio": reconstruction_norm
                            / unit_norm,
                            "reconstruction_to_exact_norm_ratio": reconstruction_norm
                            / max(exact_norm, torch.finfo(torch.float64).tiny),
                            "target_specific_decoder_norm_gain": reconstruction_norm
                            / max(coordinate_norm, torch.finfo(torch.float64).tiny),
                            "operator_l2_norm_gain": operator_gain,
                            "log10_operator_l2_norm_gain": math.log10(operator_gain)
                            if operator_gain > 0.0
                            else -math.inf,
                        }
                        row = {
                            "block_id": block_id,
                            "role": role,
                            "case_key": case_key,
                            "query_position": query,
                            "head": head,
                            "source_position": source,
                            "support": support,
                            "method_id": spec["method_id"],
                            "method_family": spec["family"],
                            "relative_parameter": ""
                            if spec["relative_parameter"] is None
                            else spec["relative_parameter"],
                            "effective_rank": effective_rank,
                            "effective_degrees_of_freedom": effective_df,
                            "current_decoder_gate_pass": int(gate_pass),
                            "coordinate_l2_error": coordinate_error_norm,
                            **decoder_values,
                            "unit_write_error_l2_energy": unit_error_energy,
                            "reconstruction_l2_norm": reconstruction_norm,
                        }
                        pending_decoder_rows.append(row)
                        decoder_count += 1
                        parameter = (
                            "" if spec["relative_parameter"] is None else str(spec["relative_parameter"])
                        )
                        group_tail = (
                            str(spec["method_id"]),
                            str(spec["family"]),
                            parameter,
                        )
                        decoder_summary_values = {
                            **decoder_values,
                            "effective_rank": float(effective_rank),
                            "effective_degrees_of_freedom": effective_df,
                        }
                        _append_metrics(
                            decoder_metrics,
                            ("role_support", role, support, *group_tail),
                            decoder_summary_values,
                        )
                        _append_metrics(
                            decoder_metrics,
                            ("overall", "all", "all", *group_tail),
                            decoder_summary_values,
                        )
                for row in pending_decoder_rows:
                    decoder_writer.writerow(row)

    if dict(role_blocks) != EXPECTED_ROLE_BLOCKS:
        raise DiagnosticValidityError(
            f"payload role counts changed: observed={dict(role_blocks)}"
        )
    expected_cases = {
        role: blocks * len(QUERY_POSITIONS) * N_HEADS
        for role, blocks in EXPECTED_ROLE_BLOCKS.items()
    }
    if dict(role_cases) != expected_cases:
        raise DiagnosticValidityError(
            f"payload case counts changed: observed={dict(role_cases)}"
        )
    expected_basis = sum(expected_cases.values()) * len(SUPPORTS)
    if basis_count != expected_basis or decoder_count != expected_basis * len(method_specs):
        raise DiagnosticValidityError("diagnostic row inventory changed")

    basis_summary_rows = _summary_rows(basis_metrics, decoder=False)
    decoder_summary_rows = _summary_rows(decoder_metrics, decoder=True)
    _write_rows(
        staging_dir / "basis_group_summary.csv",
        GROUP_SUMMARY_FIELDS,
        basis_summary_rows,
    )
    _write_rows(
        staging_dir / "decoder_group_summary.csv",
        GROUP_SUMMARY_FIELDS,
        decoder_summary_rows,
    )

    source_state = {
        "classification": "complete_acquisition_no_fit_endpoint",
        "post_failure_development_diagnostic": True,
        "fitted_models_or_selection_metrics_read": False,
        "causal_development_artifacts_read": False,
        "untouched_final_artifacts_read": False,
        "final_model_outputs_read": False,
        "corpus_file_read": False,
    }
    diagnostic_config = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "post_failure_development_diagnostic",
        "source_state": source_state,
        "source_code": {"path": str(source_path), "sha256": source_sha},
        "source_run": {
            "directory": str(acquisition_dir),
            "analysis_name": source_config.get("analysis_name"),
            "analysis_fingerprint": source_config.get("analysis_fingerprint"),
            "analysis_source_commit": source_config.get("analysis_source_commit"),
            "control_files_sha256": control_hashes,
            "artifact_manifests": {
                "allowed_files": len(allowed_hashes),
                "target_files": len(target_hashes),
            },
            "corpus_sha256_recorded_but_not_opened": corpus_sha,
            "authorized_roles": list(EXPECTED_ROLES),
            "forbidden_roles": list(FORBIDDEN_ROLES),
        },
        "model": {
            "id": EXPECTED_MODEL_ID,
            "revision": EXPECTED_MODEL_REVISION,
            "input_kind": model_source,
            "safetensors_path": str(model_path),
            "input_sha256": model_input_hashes,
            "unembedding_key": unembedding_key,
            "shape": list(unembedding.shape),
        },
        "basis": {
            "definition": "unembedding[support_token_ids] - pre_L10_query_logit_lens_mean",
            "rows": TOP_K,
            "columns": D_MODEL,
            "supports": list(SUPPORTS),
            "current_rank_relative_tolerance": CURRENT_RANK_RELATIVE_TOLERANCE,
            "current_max_condition_exclusive": CURRENT_MAX_BASIS_CONDITION,
        },
        "decoder_methods": list(method_specs),
        "exact_decoder_interpretation": (
            "The current exact Moore-Penrose map is evaluated through an SVD for every basis so its "
            "amplification can be diagnosed.  The production QR implementation would refuse any row "
            "whose current_decoder_gate_pass field is zero; diagnostic evaluation is not a proposal "
            "to bypass that safety gate."
        ),
        "ridge_justification": (
            "Spectral ridge is included because coordinate prediction error in small-singular-value "
            "directions is amplified by an exact inverse.  lambda=(relative_scale*s_max)^2 makes "
            "regularization invariant to the overall basis scale and places half-shrinkage at the "
            "declared relative singular scale."
        ),
        "claim_boundary": (
            "This output diagnoses a failed development fit after acquisition.  It uses exact target "
            "coordinates and unit writes only as oracle labels for decoder conditioning.  It is not "
            "a fitted program result, a causal result, a held-out-final result, or evidence that any "
            "regularized decoder predicts OV computations from allowed program inputs."
        ),
    }
    _write_json(staging_dir / "diagnostic_config.json", diagnostic_config)

    overall_basis = {
        row["metric"]: {key: row[key] for key in GROUP_SUMMARY_FIELDS[7:]}
        for row in basis_summary_rows
        if row["scope"] == "overall"
    }
    overall_decoder: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in decoder_summary_rows:
        if row["scope"] == "overall":
            overall_decoder[str(row["method_id"])][str(row["metric"])] = {
                key: row[key] for key in GROUP_SUMMARY_FIELDS[7:]
            }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "post_failure_development_diagnostic",
        "scientific_endpoint": "POST_FAILURE_BASIS_CONDITIONING_DIAGNOSTIC_COMPLETE",
        "source_state": source_state,
        "counts": {
            "blocks": dict(role_blocks),
            "cases": dict(role_cases),
            "bases": basis_count,
            "decoder_rows": decoder_count,
            "decoder_methods": len(method_specs),
            "verified_artifact_files": len(allowed_hashes) + len(target_hashes),
            "verified_artifact_bytes": artifact_bytes,
            "forbidden_role_blocks_opened": 0,
        },
        "current_decoder_gate": {
            "passes": current_gate_passes,
            "failures": basis_count - current_gate_passes,
            "pass_fraction": current_gate_passes / basis_count,
            "rank_relative_tolerance": CURRENT_RANK_RELATIVE_TOLERANCE,
            "maximum_condition_exclusive": CURRENT_MAX_BASIS_CONDITION,
        },
        "overall_basis_distributions": overall_basis,
        "overall_decoder_distributions": dict(overall_decoder),
        "split_summary": (
            "basis_group_summary.csv and decoder_group_summary.csv contain separate fit/selection "
            "summaries for every query/source/mixed support, plus an explicitly marked overall row."
        ),
        "claim_boundary": diagnostic_config["claim_boundary"],
    }
    _write_json(staging_dir / "summary.json", summary)

    output_names = (
        "input_artifact_audit.csv",
        "basis_condition_rows.csv",
        "decoder_comparison_rows.csv",
        "basis_group_summary.csv",
        "decoder_group_summary.csv",
        "diagnostic_config.json",
        "summary.json",
    )
    output_hashes = {name: _sha256(staging_dir / name) for name in output_names}
    _write_json(
        staging_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "analysis_fingerprint": analysis_fingerprint,
            "scientific_endpoint": summary["scientific_endpoint"],
            "outputs_sha256": output_hashes,
            "source_control_sha256": control_hashes,
            "source_allowed_artifact_sha256": dict(allowed_hashes),
            "source_target_artifact_sha256": dict(target_hashes),
            "model_input_sha256": model_input_hashes,
        },
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model-safetensors", type=Path)
    model_group.add_argument("--model-cache-dir", type=Path)
    parser.add_argument(
        "--tsvd-relative-thresholds",
        type=lambda text: _parse_relative_values(text, "TSVD thresholds"),
        default=DEFAULT_TSVD_RELATIVE_THRESHOLDS,
        help="comma-separated scale-relative singular-value cutoffs",
    )
    parser.add_argument(
        "--ridge-relative-scales",
        type=lambda text: _parse_relative_values(text, "ridge scales"),
        default=DEFAULT_RIDGE_RELATIVE_SCALES,
        help="comma-separated r values for lambda=(r*s_max)^2",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    acquisition_dir = args.acquisition_dir.expanduser().resolve()
    if output_dir.exists():
        raise SystemExit(f"fresh-only output directory already exists: {output_dir}")
    if output_dir == acquisition_dir or acquisition_dir in output_dir.parents:
        raise SystemExit("output directory must not be inside the acquisition directory")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    try:
        _run(args, staging_dir)
        os.replace(staging_dir, output_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
