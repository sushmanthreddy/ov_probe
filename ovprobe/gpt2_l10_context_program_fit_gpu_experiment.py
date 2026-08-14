"""Fit a no-target-leakage sparse OV coordinate program for GPT-2 layer 10.

This development-only runner has a deliberately hard information boundary.
The program may read the input tokens, the layer-10 QK argmax source and its
attention probability, and query/source logit-lens values computed from
``resid_pre``.  It may not read V, the natural OV write, its coordinates, or
anything downstream of the target head.  V is opened only in a separately
materialized target artifact and is used as a supervised label.

The unit source write is ``V[source, head] @ W_O[head]``.  Attention scaling is
left out on purpose: QK supplies the scalar attention probability, while this
stage learns the OV value-to-output content.  This file performs acquisition,
fit-set training, and held-out development selection.  It does not open the
causal-development, untouched-final, or reserve corpus roles and does not perform
finite interventions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import pprint
import statistics
import struct
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch import nn

from ovprobe.gpt2_jacobian_gpu_experiment import (
    MODEL_ID,
    MODEL_REVISION,
    _capture_components,
    _require_identity,
    _tensor_identity_metrics,
)
from ovprobe.gpt2_l10_context_program import (
    FEATURE_NAMES,
    LOG_PROBABILITY_FLOOR,
    MAX_BASIS_CONDITION,
    RANK_RELATIVE_TOLERANCE,
    SUPPORT_MODES,
    VOCAB_SIZE,
    lift_sparse_targets,
)
from ovprobe.gpt2_ov_symbolic_readout_gpu_experiment import _load_model


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-sparse-program-fit-v2"
CORPUS_PROTOCOL_NAME = "gpt2-l10-context-sparse-program-development-v1"
TARGET_LAYER = 10
QUERY_POSITIONS = (31, 47)
MAX_SEQ_LEN = 64
D_MODEL = 768
N_HEADS = 12
HEAD_DIM = D_MODEL // N_HEADS
TOP_K = 20
SUPPORTS = tuple(SUPPORT_MODES)
SUPPORT_INDEX = {name: index for index, name in enumerate(SUPPORTS)}
BASIS_NAME = "selected_unembedding_rows"
FIT_BLOCKS = 512
SELECTION_BLOCKS = 64
ALLOWED_ROLES = ("fit", "selection")
FORBIDDEN_ROLES = ("causal_development", "untouched_final", "technical_reserve")
RIDGE_ALPHA = 10.0
TREE_MAX_DEPTH = 4
TREE_MIN_SAMPLES_LEAF = 128
CLIP_QUANTILES = (0.005, 0.995)
RIDGE_PREFERENCE_TOLERANCE = 0.005
TREE_RANDOM_STATE = 2_026_081_405
EXPORT_REPLAY_ABSOLUTE_TOLERANCE = 1e-12
EXPECTED_SOFTWARE = {
    "torch": "2.5.1+cu124",
    "transformers": "5.9.0",
    "numpy": "2.2.6",
    "scikit-learn": "1.6.1",
}

POSITION_FEATURE_NAMES = (
    "query_position",
    "source_position",
    "relative_distance",
    "support_rank",
)
POSITION_FEATURE_INDICES = tuple(FEATURE_NAMES.index(name) for name in POSITION_FEATURE_NAMES)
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


class ArtifactValidityFailure(RuntimeError):
    """The allowed/target firewall or a numerical invariant was violated."""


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


def _token_ids_sha256(token_ids: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(token_ids)}q", *token_ids)).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing empty CSV: {path}")
    fields = list(rows[0])
    seen = set(fields)
    for row in rows[1:]:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _atomic_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _executed_source_hashes(analysis_source_commit: str) -> dict[str, str]:
    source_root = Path(__file__).resolve().parent.parent
    if source_root != Path.cwd().resolve() or source_root.name != analysis_source_commit:
        raise RuntimeError("executed source tree is not the commit-named immutable snapshot")
    relative_paths = (
        "ovprobe/gpt2_l10_context_program_fit_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program.py",
        "ovprobe/gpt2_jacobian_gpu_experiment.py",
        "ovprobe/gpt2_ov_symbolic_readout_gpu_experiment.py",
        "code/prepare_gpt2_l10_context_program_corpus.py",
    )
    result: dict[str, str] = {}
    for relative in relative_paths:
        path = source_root / relative
        if not path.is_file():
            raise RuntimeError(f"missing executed source input: {path}")
        result[f"source/{relative}"] = _sha256(path)
    return result


def _validate_model_assets(cache_dir: Path, protocol: dict[str, Any]) -> dict[str, str]:
    snapshot = (
        cache_dir
        / "models--openai-community--gpt2"
        / "snapshots"
        / MODEL_REVISION
    )
    expected = protocol.get("model", {}).get("asset_sha256")
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("protocol has no pinned model asset hash map")
    observed: dict[str, str] = {}
    for name, expected_hash in expected.items():
        path = snapshot / str(name)
        if not path.is_file():
            raise RuntimeError(f"missing pinned GPT-2 asset: {path}")
        observed[str(name)] = _sha256(path)
        if observed[str(name)] != expected_hash:
            raise RuntimeError(f"pinned GPT-2 asset hash mismatch: {name}")
    return observed


def _validate_protocol_and_corpus(
    *,
    protocol_path: Path,
    corpus_path: Path,
    source_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]], tuple[str, ...], tuple[str, ...]]:
    protocol = _read_json(protocol_path)
    corpus = _read_json(corpus_path)
    expected_core = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": "development_fit_selection",
    }
    if any(protocol.get(key) != value for key, value in expected_core.items()):
        raise RuntimeError("fit protocol identity changed")
    if (
        protocol.get("model", {}).get("id") != MODEL_ID
        or protocol.get("model", {}).get("revision") != MODEL_REVISION
        or int(protocol.get("model", {}).get("layer", -1)) != TARGET_LAYER
        or tuple(protocol.get("model", {}).get("queries", ())) != QUERY_POSITIONS
    ):
        raise RuntimeError("fit protocol model target changed")
    expected_program = {
        "source_rule": "qk_argmax_attention",
        "unit_target": "V_source_head @ W_O_head",
        "basis": BASIS_NAME,
        "supports": list(SUPPORTS),
        "mixed_support_rule": "maximum_query_or_source_probability",
        "top_k": TOP_K,
        "decoder": "fp64_thin_qr_minimum_norm",
        "rank_relative_tolerance": RANK_RELATIVE_TOLERANCE,
        "maximum_basis_condition": MAX_BASIS_CONDITION,
        "reads_natural_ov_as_input": False,
        "reads_final_output_probabilities": False,
    }
    if protocol.get("program") != expected_program:
        raise RuntimeError("no-leakage program definition changed")
    expected_fit = {
        "clip_quantiles": list(CLIP_QUANTILES),
        "ridge_alpha": RIDGE_ALPHA,
        "tree_max_depth": TREE_MAX_DEPTH,
        "tree_min_samples_leaf": TREE_MIN_SAMPLES_LEAF,
        "selection_metric": "equal-block-mean residual_l2_energy_recovery",
        "ridge_preference_tolerance": RIDGE_PREFERENCE_TOLERANCE,
        "baselines": [
            "static_head_query_rank_mean",
            "position_only_ridge",
            "cyclic_wrong_head",
            "exact_support_ceiling",
        ],
    }
    if protocol.get("fit") != expected_fit:
        raise RuntimeError("fit/selection specification changed")
    observed_software = {
        package: importlib.metadata.version(package) for package in EXPECTED_SOFTWARE
    }
    if (
        protocol.get("software") != EXPECTED_SOFTWARE
        or observed_software != EXPECTED_SOFTWARE
    ):
        raise RuntimeError(
            f"fit software environment changed: {observed_software}"
        )
    if protocol.get("executed_source_sha256") != source_hashes:
        raise RuntimeError("protocol/executed-source hash map mismatch")
    corpus_spec = protocol.get("corpus", {})
    if (
        corpus_spec.get("manifest_sha256") != _sha256(corpus_path)
        or corpus_spec.get("protocol_name") != CORPUS_PROTOCOL_NAME
        or corpus_spec.get("role_counts", {}).get("fit") != FIT_BLOCKS
        or corpus_spec.get("role_counts", {}).get("selection") != SELECTION_BLOCKS
    ):
        raise RuntimeError("fit protocol/corpus binding changed")
    if (
        corpus.get("schema_version") != SCHEMA_VERSION
        or corpus.get("protocol_name") != CORPUS_PROTOCOL_NAME
    ):
        raise RuntimeError("development corpus identity changed")
    expected_fingerprint = corpus.get("selection_fingerprint")
    fingerprint_payload = {
        key: value for key, value in corpus.items() if key != "selection_fingerprint"
    }
    if expected_fingerprint != _fingerprint(fingerprint_payload):
        raise RuntimeError("development corpus selection fingerprint changed")
    raw_blocks = corpus.get("blocks")
    if not isinstance(raw_blocks, list):
        raise RuntimeError("development corpus blocks must be an ordered list")
    block_map: dict[str, dict[str, Any]] = {}
    role_ids: dict[str, list[str]] = defaultdict(list)
    for raw_block in raw_blocks:
        if not isinstance(raw_block, dict):
            raise RuntimeError("invalid corpus block record")
        block_id = str(raw_block.get("block_id"))
        role = str(raw_block.get("role"))
        if block_id in block_map or role not in set(ALLOWED_ROLES + FORBIDDEN_ROLES):
            raise RuntimeError("duplicate block or unknown corpus role")
        if not block_id.startswith(role + "_"):
            raise RuntimeError(f"block ID does not carry its role prefix: {block_id}")
        block_map[block_id] = raw_block
        role_ids[role].append(block_id)
    fit_ids = tuple(role_ids["fit"])
    selection_ids = tuple(role_ids["selection"])
    if len(fit_ids) != FIT_BLOCKS or len(selection_ids) != SELECTION_BLOCKS:
        raise RuntimeError("fit/selection corpus counts changed")
    # This is the only point at which token arrays are opened.  It deliberately
    # iterates only the two development roles; later roles remain unopened.
    for block_id in fit_ids + selection_ids:
        block = block_map[block_id]
        token_ids = [int(value) for value in block.get("token_ids", ())]
        if (
            len(token_ids) != MAX_SEQ_LEN
            or _token_ids_sha256(token_ids) != block.get("token_ids_sha256")
        ):
            raise RuntimeError(f"used development block hash changed: {block_id}")
    return protocol, corpus, block_map, fit_ids, selection_ids


def _validate_probability_vector_once(
    name: str, probabilities: torch.Tensor
) -> torch.Tensor:
    if (
        not torch.is_tensor(probabilities)
        or probabilities.shape != (VOCAB_SIZE,)
        or not probabilities.is_floating_point()
    ):
        raise ArtifactValidityFailure(
            f"{name} must be a floating tensor with shape ({VOCAB_SIZE},)"
        )
    value = probabilities.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(value).all()) or bool((value < 0.0).any()):
        raise ArtifactValidityFailure(f"{name} must be finite and nonnegative")
    total = float(value.sum())
    if not math.isclose(total, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ArtifactValidityFailure(f"{name} must sum to one; observed {total!r}")
    return value


def _stable_descending_topk_prevalidated(
    scores: torch.Tensor, k: int = TOP_K
) -> tuple[int, ...]:
    """Exact shared-module tie rule without repeating full-vector validation."""
    boundary = torch.topk(scores, k, largest=True, sorted=False).values.min()
    above = torch.nonzero(scores > boundary, as_tuple=False).flatten().tolist()
    above.sort(key=lambda token_id: (-float(scores[token_id]), token_id))
    if len(above) >= k:
        return tuple(int(value) for value in above[:k])
    remaining = k - len(above)
    tied = torch.nonzero(scores == boundary, as_tuple=False).flatten()[:remaining]
    selected = tuple(int(value) for value in above) + tuple(
        int(value) for value in tied.tolist()
    )
    if len(selected) != k or len(set(selected)) != k:
        raise ArtifactValidityFailure("stable support selection failed")
    return selected


def _prevalidated_feature_rows(
    *,
    support_mode: str,
    support: tuple[int, ...],
    query_probabilities: torch.Tensor,
    source_probabilities: torch.Tensor,
    token_ids: list[int],
    query: int,
    source: int,
    attention_probability: float,
) -> torch.Tensor:
    if (
        support_mode not in SUPPORTS
        or len(support) != TOP_K
        or len(set(support)) != TOP_K
        or any(token_id < 0 or token_id >= VOCAB_SIZE for token_id in support)
        or not 0 <= source <= query < len(token_ids)
        or not math.isfinite(attention_probability)
        or not 0.0 < attention_probability <= 1.0
    ):
        raise ArtifactValidityFailure("invalid prevalidated feature-row input")
    query_token = token_ids[query]
    source_token = token_ids[source]
    prior_positions: dict[int, list[int]] = {}
    for position, token_id in enumerate(token_ids[:query]):
        prior_positions.setdefault(token_id, []).append(position)
    mode_values = {
        "query": (1.0, 0.0, 0.0),
        "source": (0.0, 1.0, 0.0),
        "mixed": (0.0, 0.0, 1.0),
    }[support_mode]
    rows: list[list[float]] = []
    for rank, token_id in enumerate(support):
        query_probability = float(query_probabilities[token_id])
        source_probability = float(source_probabilities[token_id])
        query_log_probability = math.log(
            max(query_probability, LOG_PROBABILITY_FLOOR)
        )
        source_log_probability = math.log(
            max(source_probability, LOG_PROBABILITY_FLOOR)
        )
        occurrences = prior_positions.get(token_id, ())
        nearest_distance = query - occurrences[-1] if occurrences else query + 1
        rows.append(
            [
                float(query),
                float(source),
                float(query - source),
                attention_probability,
                math.log(attention_probability),
                float(rank),
                query_log_probability,
                source_log_probability,
                query_log_probability - source_log_probability,
                float(token_id == query_token),
                float(token_id == source_token),
                float(len(occurrences)),
                float(nearest_distance),
                mode_values[0],
                mode_values[1],
                mode_values[2],
            ]
        )
    result = torch.tensor(rows, dtype=torch.float64)
    if result.shape != (TOP_K, len(FEATURE_NAMES)) or not bool(torch.isfinite(result).all()):
        raise ArtifactValidityFailure("nonfinite or malformed allowed feature rows")
    return result


def _case_key(
    *,
    corpus_sha256: str,
    block_id: str,
    token_ids_sha256: str,
    query: int,
    head: int,
    source: int,
    query_center_sha256: str,
    support_token_ids: torch.Tensor,
    feature_rows: torch.Tensor,
) -> str:
    return _fingerprint(
        {
            "analysis_name": ANALYSIS_NAME,
            "corpus_sha256": corpus_sha256,
            "block_id": block_id,
            "token_ids_sha256": token_ids_sha256,
            "query": query,
            "head": head,
            "source": source,
            "query_center_sha256": query_center_sha256,
            "support_token_ids_sha256": _tensor_sha256(support_token_ids),
            "feature_rows_sha256": _tensor_sha256(feature_rows),
        }
    )


def _acquire_block(
    *,
    model: nn.Module,
    unembedding: torch.Tensor,
    block_id: str,
    role: str,
    token_ids: list[int],
    corpus_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if len(token_ids) != MAX_SEQ_LEN or any(
        token_id < 0 or token_id >= VOCAB_SIZE for token_id in token_ids
    ):
        raise ArtifactValidityFailure("invalid GPT-2 token block")
    input_ids = torch.tensor(token_ids, dtype=torch.long, device="cuda")[None, :]
    forward_started = time.monotonic()
    captured, patterns = _capture_components(model, input_ids, (TARGET_LAYER,))
    tensors = captured[TARGET_LAYER]
    _require_identity(
        f"{block_id} layer-{TARGET_LAYER} resid_mid",
        _tensor_identity_metrics(
            tensors["resid_mid"], tensors["resid_pre"] + tensors["c_proj_output"]
        ),
    )
    forward_seconds = time.monotonic() - forward_started
    resid_pre = tensors["resid_pre"]
    prelens_started = time.monotonic()
    with torch.no_grad():
        preov_logits = model.lm_head(model.transformer.ln_f(resid_pre))
        preov_probabilities = torch.softmax(preov_logits.double(), dim=-1)[0]
    del preov_logits
    if preov_probabilities.shape != (MAX_SEQ_LEN, unembedding.shape[0]):
        raise ArtifactValidityFailure("pre-OV logit-lens shape changed")
    torch.cuda.synchronize()
    prelens_seconds = time.monotonic() - prelens_started
    target_setup_started = time.monotonic()
    _, _, value_projection = tensors["qkv"].split(D_MODEL, dim=-1)
    values = value_projection.reshape(1, MAX_SEQ_LEN, N_HEADS, HEAD_DIM)
    output_weights = model.transformer.h[TARGET_LAYER].attn.c_proj.weight.detach().reshape(
        N_HEADS, HEAD_DIM, D_MODEL
    )
    target_seconds = time.monotonic() - target_setup_started
    feature_seconds = 0.0
    token_hash = _token_ids_sha256(token_ids)
    block_key = _fingerprint(
        {
            "analysis_name": ANALYSIS_NAME,
            "corpus_sha256": corpus_sha256,
            "block_id": block_id,
            "role": role,
            "token_ids_sha256": token_hash,
        }
    )
    query_centers: dict[str, torch.Tensor] = {}
    allowed_cases: list[dict[str, Any]] = []
    target_cases: list[dict[str, Any]] = []
    for query in QUERY_POSITIONS:
        query_probabilities = preov_probabilities[query]
        feature_started = time.monotonic()
        query_probabilities_cpu = _validate_probability_vector_once(
            "query probabilities", query_probabilities
        )
        query_support = _stable_descending_topk_prevalidated(
            query_probabilities_cpu
        )
        query_center_device = query_probabilities @ unembedding
        query_center = query_center_device.detach().cpu()
        query_center_sha256 = _tensor_sha256(query_center)
        query_centers[str(query)] = query_center
        source_probability_cache: dict[int, torch.Tensor] = {
            query: query_probabilities_cpu
        }
        source_support_cache: dict[int, tuple[int, ...]] = {
            query: query_support
        }
        mixed_support_cache: dict[int, tuple[int, ...]] = {
            query: query_support
        }
        feature_seconds += time.monotonic() - feature_started
        for head in range(N_HEADS):
            feature_started = time.monotonic()
            attention = patterns[TARGET_LAYER][0, head, query, : query + 1]
            source = int(torch.argmax(attention))
            attention_probability = float(attention[source])
            if source < 0 or source > query or not math.isfinite(attention_probability):
                raise ArtifactValidityFailure("invalid QK argmax source")
            if source not in source_probability_cache:
                source_probability_cache[source] = _validate_probability_vector_once(
                    "source probabilities", preov_probabilities[source]
                )
                source_support_cache[source] = _stable_descending_topk_prevalidated(
                    source_probability_cache[source]
                )
                mixed_support_cache[source] = _stable_descending_topk_prevalidated(
                    torch.maximum(
                        query_probabilities_cpu, source_probability_cache[source]
                    )
                )
            source_probabilities_cpu = source_probability_cache[source]
            supports = {
                "query": query_support,
                "source": source_support_cache[source],
                "mixed": mixed_support_cache[source],
            }
            support_token_ids = torch.tensor(
                [supports[name] for name in SUPPORTS], dtype=torch.int64
            )
            feature_rows = torch.stack(
                [
                    _prevalidated_feature_rows(
                        support_mode=name,
                        support=supports[name],
                        query_probabilities=query_probabilities_cpu,
                        source_probabilities=source_probabilities_cpu,
                        token_ids=token_ids,
                        query=query,
                        source=source,
                        attention_probability=attention_probability,
                    )
                    for name in SUPPORTS
                ]
            )
            case_key = _case_key(
                corpus_sha256=corpus_sha256,
                block_id=block_id,
                token_ids_sha256=token_hash,
                query=query,
                head=head,
                source=source,
                query_center_sha256=query_center_sha256,
                support_token_ids=support_token_ids,
                feature_rows=feature_rows,
            )
            allowed_cases.append(
                {
                    "case_key": case_key,
                    "query_position": query,
                    "head": head,
                    "source_position": source,
                    "attention_probability": attention_probability,
                    "support_token_ids": support_token_ids,
                    "feature_rows": feature_rows,
                }
            )
            feature_seconds += time.monotonic() - feature_started
            # This is the target-only side of the firewall.  No value-derived
            # scalar is copied into the allowed record above.
            target_started = time.monotonic()
            unit_write_device = (
                values[0, source, head].double() @ output_weights[head].double()
            )
            coordinate_rows: list[torch.Tensor] = []
            support_token_ids_device = support_token_ids.to(unembedding.device)
            for name in SUPPORTS:
                token_tensor = support_token_ids_device[SUPPORT_INDEX[name]]
                basis = unembedding[token_tensor]
                coordinate_rows.append(basis @ unit_write_device)
            coordinates_device = torch.stack(coordinate_rows)
            # Queue all four target computations before the first host transfer;
            # this preserves each individual matmul while avoiding three extra
            # CUDA synchronization points per case.
            unit_write = unit_write_device.detach().cpu()
            coordinates = coordinates_device.detach().cpu()
            if unit_write.shape != (D_MODEL,) or not bool(torch.isfinite(unit_write).all()):
                raise ArtifactValidityFailure("invalid unit source write")
            if coordinates.shape != (len(SUPPORTS), TOP_K) or not bool(
                torch.isfinite(coordinates).all()
            ):
                raise ArtifactValidityFailure("invalid target coordinate rows")
            target_cases.append(
                {
                    "case_key": case_key,
                    "unit_write": unit_write,
                    "coordinates": coordinates,
                }
            )
            target_seconds += time.monotonic() - target_started
    expected_cases = len(QUERY_POSITIONS) * N_HEADS
    if len(allowed_cases) != expected_cases or len(target_cases) != expected_cases:
        raise ArtifactValidityFailure("per-block case count changed")
    allowed_payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "allowed_preov_features",
        "analysis_name": ANALYSIS_NAME,
        "block_key": block_key,
        "block_id": block_id,
        "role": role,
        "token_ids_sha256": token_hash,
        "feature_names": list(FEATURE_NAMES),
        "support_names": list(SUPPORTS),
        "query_centers": query_centers,
        "cases": allowed_cases,
    }
    target_payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "target_unit_source_writes",
        "analysis_name": ANALYSIS_NAME,
        "block_key": block_key,
        "cases": target_cases,
    }
    runtime = {
        "block_id": block_id,
        "role": role,
        "cases": expected_cases,
        "forward_seconds": forward_seconds,
        "prelens_seconds": prelens_seconds,
        "features_seconds": feature_seconds,
        "targets_seconds": target_seconds,
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }
    return allowed_payload, target_payload, runtime


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_keys(child)


def _validate_allowed_payload(payload: dict[str, Any]) -> None:
    forbidden = {key for key in _walk_keys(payload) if key in FORBIDDEN_ALLOWED_KEYS}
    if forbidden:
        raise ArtifactValidityFailure(f"target leakage in allowed artifact: {sorted(forbidden)}")
    if (
        payload.get("artifact_kind") != "allowed_preov_features"
        or tuple(payload.get("feature_names", ())) != FEATURE_NAMES
        or tuple(payload.get("support_names", ())) != SUPPORTS
    ):
        raise ArtifactValidityFailure("allowed artifact schema changed")


def _materialize_artifacts(
    *,
    model: nn.Module,
    unembedding: torch.Tensor,
    corpus_sha256: str,
    block_map: dict[str, dict[str, Any]],
    fit_ids: tuple[str, ...],
    selection_ids: tuple[str, ...],
    output_dir: Path,
) -> tuple[dict[str, str], dict[str, str], list[dict[str, Any]]]:
    allowed_hashes: dict[str, str] = {}
    target_hashes: dict[str, str] = {}
    acquisition_rows: list[dict[str, Any]] = []
    all_ids = fit_ids + selection_ids
    for index, block_id in enumerate(all_ids):
        block = block_map[block_id]
        role = str(block["role"])
        token_ids = [int(value) for value in block["token_ids"]]
        allowed, target, runtime = _acquire_block(
            model=model,
            unembedding=unembedding,
            block_id=block_id,
            role=role,
            token_ids=token_ids,
            corpus_sha256=corpus_sha256,
        )
        _validate_allowed_payload(allowed)
        allowed_path = output_dir / "artifacts" / "allowed" / f"{block_id}.pt"
        target_path = output_dir / "artifacts" / "targets" / f"{block_id}.pt"
        # The allowed file is closed before the target file is created.  The
        # fitting code below subsequently reloads and hash-checks both sides.
        save_started = time.monotonic()
        _atomic_torch(allowed_path, allowed)
        _atomic_torch(target_path, target)
        allowed_relative = str(allowed_path.relative_to(output_dir))
        target_relative = str(target_path.relative_to(output_dir))
        allowed_hashes[allowed_relative] = _sha256(allowed_path)
        target_hashes[target_relative] = _sha256(target_path)
        save_seconds = time.monotonic() - save_started
        compute_seconds = float(runtime["seconds"])
        categorized_compute = math.fsum(
            float(runtime[name])
            for name in (
                "forward_seconds",
                "prelens_seconds",
                "features_seconds",
                "targets_seconds",
            )
        )
        runtime["uncategorized_compute_seconds"] = max(
            0.0, compute_seconds - categorized_compute
        )
        runtime["save_seconds"] = save_seconds
        runtime["seconds"] = compute_seconds + save_seconds
        acquisition_rows.append(runtime)
        _atomic_json(
            output_dir / "acquisition_progress.json",
            {
                "completed_blocks": index + 1,
                "total_blocks": len(all_ids),
                "fit_blocks_completed": min(index + 1, len(fit_ids)),
                "selection_blocks_completed": max(0, index + 1 - len(fit_ids)),
                "forbidden_roles_opened": [],
            },
        )
    _atomic_json(
        output_dir / "allowed_artifact_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "artifact_kind": "allowed_preov_features",
            "files_sha256": allowed_hashes,
        },
    )
    _atomic_json(
        output_dir / "target_artifact_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "artifact_kind": "target_unit_source_writes",
            "files_sha256": target_hashes,
        },
    )
    return allowed_hashes, target_hashes, acquisition_rows


def _joined_records(
    *,
    output_dir: Path,
    allowed_hashes: dict[str, str],
    target_hashes: dict[str, str],
    block_ids: tuple[str, ...],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for block_id in block_ids:
        allowed_relative = f"artifacts/allowed/{block_id}.pt"
        target_relative = f"artifacts/targets/{block_id}.pt"
        allowed_path = output_dir / allowed_relative
        target_path = output_dir / target_relative
        if (
            allowed_hashes.get(allowed_relative) != _sha256(allowed_path)
            or target_hashes.get(target_relative) != _sha256(target_path)
        ):
            raise ArtifactValidityFailure("allowed/target artifact hash changed before fit")
        allowed = torch.load(allowed_path, map_location="cpu", weights_only=True)
        target = torch.load(target_path, map_location="cpu", weights_only=True)
        _validate_allowed_payload(allowed)
        if (
            target.get("artifact_kind") != "target_unit_source_writes"
            or target.get("block_key") != allowed.get("block_key")
            or len(target.get("cases", ())) != len(allowed.get("cases", ()))
        ):
            raise ArtifactValidityFailure("target artifact schema/key changed")
        target_by_key = {case["case_key"]: case for case in target["cases"]}
        if len(target_by_key) != len(target["cases"]):
            raise ArtifactValidityFailure("duplicate target case key")
        centers = allowed["query_centers"]
        for case in allowed["cases"]:
            case_key = case["case_key"]
            target_case = target_by_key.pop(case_key, None)
            if target_case is None:
                raise ArtifactValidityFailure("allowed case has no hash-matched target")
            query = int(case["query_position"])
            result.append(
                {
                    "block_id": block_id,
                    "role": allowed["role"],
                    "query_position": query,
                    "head": int(case["head"]),
                    "source_position": int(case["source_position"]),
                    "attention_probability": float(case["attention_probability"]),
                    "support_token_ids": case["support_token_ids"].long(),
                    "feature_rows": case["feature_rows"].double(),
                    "query_center": centers[str(query)].double(),
                    "unit_write": target_case["unit_write"].double(),
                    "coordinates": target_case["coordinates"].double(),
                }
            )
        if target_by_key:
            raise ArtifactValidityFailure("target artifact has unmatched case keys")
    return result


def _fit_scalar_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    kind: str,
    feature_indices: tuple[int, ...],
    clip: tuple[float, float],
) -> dict[str, Any]:
    selected_X = X[:, feature_indices]
    clipped_y = np.clip(y, clip[0], clip[1])
    if kind == "ridge":
        scaler = StandardScaler()
        transformed = scaler.fit_transform(selected_X)
        estimator = Ridge(alpha=RIDGE_ALPHA)
        estimator.fit(transformed, clipped_y)
        return {
            "kind": "ridge",
            "feature_indices": feature_indices,
            "clip": clip,
            "scaler": scaler,
            "estimator": estimator,
        }
    if kind == "tree":
        estimator = DecisionTreeRegressor(
            max_depth=TREE_MAX_DEPTH,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            random_state=TREE_RANDOM_STATE,
        )
        estimator.fit(selected_X, clipped_y)
        return {
            "kind": "tree",
            "feature_indices": feature_indices,
            "clip": clip,
            "estimator": estimator,
        }
    raise RuntimeError(f"unknown scalar model: {kind}")


def _predict_scalar_model(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    indices = model["feature_indices"]
    selected_X = X[:, indices]
    if model["kind"] == "ridge":
        selected_X = model["scaler"].transform(selected_X)
    predictions = np.asarray(model["estimator"].predict(selected_X), dtype=np.float64)
    lower, upper = model["clip"]
    return np.clip(predictions, lower, upper)


def _training_rows(
    records: list[dict[str, Any]], head: int, support_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    selected = [record for record in records if record["head"] == head]
    X = torch.cat(
        [record["feature_rows"][support_index] for record in selected], dim=0
    ).numpy()
    y = torch.cat(
        [record["coordinates"][support_index] for record in selected], dim=0
    ).numpy()
    queries = np.repeat(
        np.asarray([record["query_position"] for record in selected], dtype=np.int64), TOP_K
    )
    ranks = np.tile(np.arange(TOP_K, dtype=np.int64), len(selected))
    expected = FIT_BLOCKS * len(QUERY_POSITIONS) * TOP_K
    if X.shape != (expected, len(FEATURE_NAMES)) or y.shape != (expected,):
        raise ArtifactValidityFailure("per-head/support training row count changed")
    return X, y, queries, ranks


def _fit_all_models(
    fit_records: list[dict[str, Any]],
) -> tuple[
    dict[tuple[int, str, str], dict[str, Any]],
    dict[tuple[int, str], dict[str, Any]],
    list[dict[str, Any]],
]:
    models: dict[tuple[int, str, str], dict[str, Any]] = {}
    static: dict[tuple[int, str], dict[str, Any]] = {}
    clip_rows: list[dict[str, Any]] = []
    full_indices = tuple(range(len(FEATURE_NAMES)))
    for head in range(N_HEADS):
        for support_index, support in enumerate(SUPPORTS):
            X, y, queries, ranks = _training_rows(fit_records, head, support_index)
            lower, upper = (float(value) for value in np.quantile(y, CLIP_QUANTILES))
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise ArtifactValidityFailure("invalid train-only clipping interval")
            clip = (lower, upper)
            models[(head, support, "ridge")] = _fit_scalar_model(
                X, y, kind="ridge", feature_indices=full_indices, clip=clip
            )
            models[(head, support, "tree")] = _fit_scalar_model(
                X, y, kind="tree", feature_indices=full_indices, clip=clip
            )
            models[(head, support, "position_only_ridge")] = _fit_scalar_model(
                X,
                y,
                kind="ridge",
                feature_indices=POSITION_FEATURE_INDICES,
                clip=clip,
            )
            clipped_y = np.clip(y, lower, upper)
            means: dict[str, list[float]] = {}
            for query in QUERY_POSITIONS:
                values: list[float] = []
                for rank in range(TOP_K):
                    mask = (queries == query) & (ranks == rank)
                    if int(mask.sum()) != FIT_BLOCKS:
                        raise ArtifactValidityFailure("static baseline group count changed")
                    values.append(float(clipped_y[mask].mean()))
                means[str(query)] = values
            static[(head, support)] = {"clip": clip, "means": means}
            clip_rows.append(
                {
                    "head": head,
                    "support": support,
                    "training_rows": len(y),
                    "lower_quantile": CLIP_QUANTILES[0],
                    "upper_quantile": CLIP_QUANTILES[1],
                    "lower_value": lower,
                    "upper_value": upper,
                    "fraction_clipped_low": float((y < lower).mean()),
                    "fraction_clipped_high": float((y > upper).mean()),
                }
            )
    return models, static, clip_rows


def _target_only_lift(*, basis: torch.Tensor, target_coordinates: torch.Tensor) -> torch.Tensor:
    """Minimum-norm residual matching coordinates; no natural-vector argument."""
    try:
        result, _ = lift_sparse_targets(
            basis=basis, targets=target_coordinates
        )
    except ValueError as error:
        raise ArtifactValidityFailure(str(error)) from error
    return result


def _basis_for_record(
    record: dict[str, Any], support_index: int, unembedding_cpu: torch.Tensor
) -> torch.Tensor:
    token_ids = record["support_token_ids"][support_index]
    return unembedding_cpu[token_ids]


def _recovery(error_energy: float, target_energy: float) -> float:
    if not math.isfinite(error_energy) or not math.isfinite(target_energy) or target_energy <= 0:
        raise ArtifactValidityFailure("invalid residual-L2 recovery energies")
    return 1.0 - error_energy / target_energy


def _evaluate_candidates(
    *,
    selection_records: list[dict[str, Any]],
    models: dict[tuple[int, str, str], dict[str, Any]],
    unembedding_cpu: torch.Tensor,
) -> tuple[list[dict[str, Any]], dict[tuple[int, str, str], dict[str, float]]]:
    energies: dict[tuple[int, str, str, str], list[float]] = defaultdict(
        lambda: [0.0, 0.0]
    )
    for record in selection_records:
        head = record["head"]
        block_id = record["block_id"]
        unit_write = record["unit_write"]
        target_energy = float(unit_write @ unit_write)
        for support_index, support in enumerate(SUPPORTS):
            basis = _basis_for_record(record, support_index, unembedding_cpu)
            X = record["feature_rows"][support_index].numpy()
            for kind in ("ridge", "tree"):
                predicted = torch.from_numpy(
                    _predict_scalar_model(models[(head, support, kind)], X)
                ).double()
                reconstructed = _target_only_lift(
                    basis=basis, target_coordinates=predicted
                )
                error = reconstructed - unit_write
                key = (head, support, kind, block_id)
                energies[key][0] += float(error @ error)
                energies[key][1] += target_energy
    rows: list[dict[str, Any]] = []
    aggregate: dict[tuple[int, str, str], dict[str, float]] = {}
    for head in range(N_HEADS):
        for support in SUPPORTS:
            for kind in ("ridge", "tree"):
                block_values: list[float] = []
                for block_id in sorted({record["block_id"] for record in selection_records}):
                    error_energy, target_energy = energies[(head, support, kind, block_id)]
                    block_values.append(_recovery(error_energy, target_energy))
                metrics = {
                    "mean_block_recovery": statistics.fmean(block_values),
                    "median_block_recovery": statistics.median(block_values),
                    "minimum_block_recovery": min(block_values),
                    "maximum_block_recovery": max(block_values),
                }
                aggregate[(head, support, kind)] = metrics
                rows.append(
                    {
                        "head": head,
                        "support": support,
                        "model_kind": kind,
                        "selection_blocks": len(block_values),
                        **metrics,
                    }
                )
    return rows, aggregate


def _select_models(
    metrics: dict[tuple[int, str, str], dict[str, float]]
) -> tuple[dict[int, tuple[str, str]], list[dict[str, Any]]]:
    selected: dict[int, tuple[str, str]] = {}
    rows: list[dict[str, Any]] = []
    support_order = {name: index for index, name in enumerate(SUPPORTS)}
    for head in range(N_HEADS):
        candidates = [
            (metrics[(head, support, kind)]["mean_block_recovery"], support, kind)
            for support in SUPPORTS
            for kind in ("ridge", "tree")
        ]
        best_any = max(
            candidates,
            key=lambda row: (row[0], -support_order[row[1]], row[2] == "ridge"),
        )
        best_ridge = max(
            (row for row in candidates if row[2] == "ridge"),
            key=lambda row: (row[0], -support_order[row[1]]),
        )
        chosen = (
            best_ridge
            if best_ridge[0] >= best_any[0] - RIDGE_PREFERENCE_TOLERANCE
            else best_any
        )
        selected[head] = (chosen[1], chosen[2])
        rows.append(
            {
                "head": head,
                "selected_support": chosen[1],
                "selected_model_kind": chosen[2],
                "selected_mean_block_recovery": chosen[0],
                "unconstrained_best_support": best_any[1],
                "unconstrained_best_model_kind": best_any[2],
                "unconstrained_best_mean_block_recovery": best_any[0],
                "best_ridge_mean_block_recovery": best_ridge[0],
                "ridge_preference_applied": chosen[2] == "ridge" and best_any[2] != "ridge",
                "ridge_preference_tolerance": RIDGE_PREFERENCE_TOLERANCE,
            }
        )
    return selected, rows


def _selection_detail(
    *,
    records: list[dict[str, Any]],
    models: dict[tuple[int, str, str], dict[str, Any]],
    static: dict[tuple[int, str], dict[str, Any]],
    selected: dict[int, tuple[str, str]],
    unembedding_cpu: torch.Tensor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, float]]]:
    case_rows: list[dict[str, Any]] = []
    for record in records:
        head = record["head"]
        query = record["query_position"]
        unit_write = record["unit_write"]
        target_energy = float(unit_write @ unit_write)
        selected_support, selected_kind = selected[head]
        support_index = SUPPORT_INDEX[selected_support]
        basis = _basis_for_record(record, support_index, unembedding_cpu)
        X = record["feature_rows"][support_index].numpy()
        predictions: dict[str, torch.Tensor] = {
            "selected_program": torch.from_numpy(
                _predict_scalar_model(models[(head, selected_support, selected_kind)], X)
            ).double(),
            "static_head_query_rank_mean": torch.tensor(
                static[(head, selected_support)]["means"][str(query)], dtype=torch.float64
            ),
            "position_only_ridge": torch.from_numpy(
                _predict_scalar_model(
                    models[(head, selected_support, "position_only_ridge")], X
                )
            ).double(),
            "exact_support_ceiling": record["coordinates"][support_index],
        }
        wrong_head = (head + 1) % N_HEADS
        wrong_support, wrong_kind = selected[wrong_head]
        wrong_index = SUPPORT_INDEX[wrong_support]
        wrong_basis = _basis_for_record(record, wrong_index, unembedding_cpu)
        wrong_X = record["feature_rows"][wrong_index].numpy()
        wrong_prediction = torch.from_numpy(
            _predict_scalar_model(models[(wrong_head, wrong_support, wrong_kind)], wrong_X)
        ).double()
        for arm, predicted in predictions.items():
            reconstructed = _target_only_lift(basis=basis, target_coordinates=predicted)
            error = reconstructed - unit_write
            error_energy = float(error @ error)
            case_rows.append(
                {
                    "block_id": record["block_id"],
                    "query_position": query,
                    "head": head,
                    "source_position": record["source_position"],
                    "arm": arm,
                    "support": selected_support,
                    "model_kind": (
                        selected_kind if arm == "selected_program" else arm
                    ),
                    "target_unit_write_l2_energy": target_energy,
                    "residual_error_l2_energy": error_energy,
                    "residual_l2_energy_recovery": _recovery(error_energy, target_energy),
                }
            )
        wrong_reconstructed = _target_only_lift(
            basis=wrong_basis, target_coordinates=wrong_prediction
        )
        wrong_error = wrong_reconstructed - unit_write
        wrong_error_energy = float(wrong_error @ wrong_error)
        case_rows.append(
            {
                "block_id": record["block_id"],
                "query_position": query,
                "head": head,
                "source_position": record["source_position"],
                "arm": "cyclic_wrong_head",
                "support": wrong_support,
                "model_kind": f"head_{wrong_head}_{wrong_kind}",
                "target_unit_write_l2_energy": target_energy,
                "residual_error_l2_energy": wrong_error_energy,
                "residual_l2_energy_recovery": _recovery(wrong_error_energy, target_energy),
            }
        )
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in case_rows:
        grouped[(row["block_id"], row["head"], row["arm"])].append(row)
    block_rows: list[dict[str, Any]] = []
    for (block_id, head, arm), values in sorted(grouped.items()):
        error_energy = sum(float(row["residual_error_l2_energy"]) for row in values)
        target_energy = sum(float(row["target_unit_write_l2_energy"]) for row in values)
        block_rows.append(
            {
                "block_id": block_id,
                "head": head,
                "arm": arm,
                "queries": len(values),
                "target_unit_write_l2_energy": target_energy,
                "residual_error_l2_energy": error_energy,
                "residual_l2_energy_recovery": _recovery(error_energy, target_energy),
            }
        )
    arm_values: dict[str, list[float]] = defaultdict(list)
    for row in block_rows:
        arm_values[row["arm"]].append(float(row["residual_l2_energy_recovery"]))
    aggregates = {
        arm: {
            "mean_equal_block_head_recovery": statistics.fmean(values),
            "median_block_head_recovery": statistics.median(values),
            "minimum_block_head_recovery": min(values),
            "maximum_block_head_recovery": max(values),
            "block_head_rows": len(values),
        }
        for arm, values in sorted(arm_values.items())
    }
    return case_rows, block_rows, aggregates


def _export_model(model: dict[str, Any]) -> dict[str, Any]:
    lower, upper = model["clip"]
    result: dict[str, Any] = {
        "kind": model["kind"],
        "feature_indices": [int(value) for value in model["feature_indices"]],
        "clip": [float(lower), float(upper)],
    }
    estimator = model["estimator"]
    if model["kind"] == "ridge":
        scaler = model["scaler"]
        result.update(
            {
                "mean": [float(value) for value in scaler.mean_],
                "scale": [float(value) for value in scaler.scale_],
                "coef": [float(value) for value in estimator.coef_],
                "intercept": float(estimator.intercept_),
                "alpha": RIDGE_ALPHA,
            }
        )
    else:
        tree = estimator.tree_
        result.update(
            {
                "children_left": [int(value) for value in tree.children_left],
                "children_right": [int(value) for value in tree.children_right],
                "feature": [int(value) for value in tree.feature],
                "threshold": [float(value) for value in tree.threshold],
                "value": [float(value) for value in tree.value[:, 0, 0]],
                "max_depth": TREE_MAX_DEPTH,
                "min_samples_leaf": TREE_MIN_SAMPLES_LEAF,
            }
        )
    return result


def _program_source(
    *,
    selected: dict[int, tuple[str, str]],
    models: dict[tuple[int, str, str], dict[str, Any]],
    static: dict[tuple[int, str], dict[str, Any]],
    analysis_fingerprint: str,
) -> str:
    selected_models = {
        head: {
            "support": selected[head][0],
            "model": _export_model(models[(head, *selected[head])]),
        }
        for head in range(N_HEADS)
    }
    static_models = {
        head: {
            "support": selected[head][0],
            "means": static[(head, selected[head][0])]["means"],
        }
        for head in range(N_HEADS)
    }
    position_models = {
        head: {
            "support": selected[head][0],
            "model": _export_model(
                models[(head, selected[head][0], "position_only_ridge")]
            ),
        }
        for head in range(N_HEADS)
    }
    literal = lambda value: pprint.pformat(value, width=100, sort_dicts=True)
    return f'''"""Pure-Python GPT-2 L10 OV sparse-coordinate program.

Generated by {ANALYSIS_NAME}.  Its twenty signed coordinates describe a unit
source write before multiplication by the QK attention probability.  Feature rows are constructed by
``ovprobe.gpt2_l10_context_program`` using only input tokens, pre-OV query/source
logit-lens probabilities, and the QK argmax source/probability.  This module
never reads V, a natural OV write, or final model outputs.
"""

from collections.abc import Mapping, Sequence
import struct

TOP_K = {TOP_K}
TARGET_LAYER = {TARGET_LAYER}
PROGRAM_FINGERPRINT = {analysis_fingerprint!r}
FEATURE_NAMES = {literal(FEATURE_NAMES)}
SUPPORT_MODE = {literal({head: selected[head][0] for head in range(N_HEADS)})}
MIXED_SUPPORT_RULE = "maximum_query_or_source_probability"
BASIS = {BASIS_NAME!r}
SELECTED_MODELS = {literal(selected_models)}
STATIC_BASELINES = {literal(static_models)}
POSITION_BASELINES = {literal(position_models)}


def _validate_head(head: int) -> int:
    if not isinstance(head, int) or isinstance(head, bool) or head not in SUPPORT_MODE:
        raise ValueError("head must be an integer in [0, 11]")
    return head


def _binary32(value: float) -> float:
    """Match sklearn.tree's float32 feature coercion using only stdlib."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _predict_model_row(model, row: Mapping[str, float]) -> float:
    values = [float(row[name]) for name in FEATURE_NAMES]
    lower, upper = model["clip"]
    selected_values = [values[index] for index in model["feature_indices"]]
    if model["kind"] == "ridge":
        prediction = model["intercept"] + sum(
            coefficient * ((value - mean) / scale)
            for coefficient, value, mean, scale in zip(
                model["coef"], selected_values, model["mean"], model["scale"]
            )
        )
    else:
        # sklearn's tree traversal converts the feature matrix to float32
        # before comparing it with the stored binary64 thresholds.
        selected_values = [_binary32(value) for value in selected_values]
        node = 0
        while model["children_left"][node] != model["children_right"][node]:
            feature = model["feature"][node]
            node = (
                model["children_left"][node]
                if selected_values[feature] <= model["threshold"][node]
                else model["children_right"][node]
            )
        prediction = model["value"][node]
    return min(upper, max(lower, prediction))


def selected_support(head: int) -> str:
    return SUPPORT_MODE[_validate_head(head)]


def predict_row(head: int, row: Mapping[str, float]) -> float:
    """Predict one selected-program coordinate, including frozen clipping."""
    return _predict_model_row(SELECTED_MODELS[_validate_head(head)]["model"], row)


def predict_feature_rows(head: int, rows: Sequence[Mapping[str, float]]) -> tuple[float, ...]:
    return tuple(predict_row(head, row) for row in rows)


def predict_static_row(head: int, row: Mapping[str, float]) -> float:
    """Predict the fitted head/query/support-rank mean baseline."""
    specification = STATIC_BASELINES[_validate_head(head)]
    query = str(int(float(row["query_position"])))
    rank = int(float(row["support_rank"]))
    if query not in specification["means"] or not 0 <= rank < TOP_K:
        raise ValueError("invalid query position or support rank")
    return float(specification["means"][query][rank])


def predict_static_coordinates(head: int, query_position: int) -> tuple[float, ...]:
    specification = STATIC_BASELINES[_validate_head(head)]
    try:
        return tuple(float(value) for value in specification["means"][str(query_position)])
    except KeyError as error:
        raise ValueError("query position was not fitted") from error


def predict_position_row(head: int, row: Mapping[str, float]) -> float:
    """Predict one coordinate with the position-only Ridge baseline."""
    model = POSITION_BASELINES[_validate_head(head)]["model"]
    return _predict_model_row(model, row)


def predict_position_feature_rows(
    head: int, rows: Sequence[Mapping[str, float]]
) -> tuple[float, ...]:
    return tuple(predict_position_row(head, row) for row in rows)


def synthesize(
    head: int,
    support_ids: Sequence[int],
    rows: Sequence[Mapping[str, float]],
) -> tuple[tuple[int, float], ...]:
    """Return 20 (token ID, attention-normalized signed coordinate) pairs.

    The downstream decoder lifts these coordinates into residual space and
    then multiplies that unit source write by the QK attention probability.
    """
    if len(support_ids) != TOP_K or len(rows) != TOP_K:
        raise ValueError("synthesize expects exactly twenty support IDs and rows")
    return tuple(
        (int(token_id), coordinate)
        for token_id, coordinate in zip(
            support_ids, predict_feature_rows(head, rows), strict=True
        )
    )
'''


def _load_exported_program(
    *, path: Path, analysis_fingerprint: str, selected: dict[int, tuple[str, str]]
) -> Any:
    module = types.ModuleType("_gpt2_l10_context_program_export_replay")
    module.__file__ = str(path)
    source = path.read_text(encoding="utf-8")
    exec(compile(source, str(path), "exec"), module.__dict__)
    expected_support = {head: selected[head][0] for head in range(N_HEADS)}
    required_functions = (
        "predict_row",
        "predict_static_row",
        "predict_position_row",
        "predict_feature_rows",
        "predict_position_feature_rows",
    )
    if (
        getattr(module, "PROGRAM_FINGERPRINT", None) != analysis_fingerprint
        or tuple(getattr(module, "FEATURE_NAMES", ())) != FEATURE_NAMES
        or getattr(module, "SUPPORT_MODE", None) != expected_support
        or getattr(module, "BASIS", None) != BASIS_NAME
        or any(not callable(getattr(module, name, None)) for name in required_functions)
    ):
        raise ArtifactValidityFailure("generated-program identity/API replay check failed")
    return module


def _export_replay_audit(
    *,
    program_path: Path,
    analysis_fingerprint: str,
    selection_records: list[dict[str, Any]],
    selected: dict[int, tuple[str, str]],
    models: dict[tuple[int, str, str], dict[str, Any]],
    static: dict[tuple[int, str], dict[str, Any]],
) -> dict[str, Any]:
    """Replay every exported predictor against its fitted selection output."""
    started = time.monotonic()
    program = _load_exported_program(
        path=program_path,
        analysis_fingerprint=analysis_fingerprint,
        selected=selected,
    )
    arms = ("selected_program", "static_baseline", "position_baseline")
    maximum_error = {arm: 0.0 for arm in arms}
    exact_matches = {arm: 0 for arm in arms}
    comparisons = {arm: 0 for arm in arms}

    def compare(arm: str, expected: np.ndarray, observed: Any) -> None:
        expected_values = np.asarray(expected, dtype=np.float64).reshape(-1)
        observed_values = np.asarray(tuple(observed), dtype=np.float64).reshape(-1)
        if (
            expected_values.shape != (TOP_K,)
            or observed_values.shape != (TOP_K,)
            or not np.isfinite(expected_values).all()
            or not np.isfinite(observed_values).all()
        ):
            raise ArtifactValidityFailure(f"invalid generated replay values: {arm}")
        differences = np.abs(expected_values - observed_values)
        maximum_error[arm] = max(maximum_error[arm], float(differences.max()))
        exact_matches[arm] += int((differences == 0.0).sum())
        comparisons[arm] += TOP_K

    for record in selection_records:
        head = int(record["head"])
        query = int(record["query_position"])
        support, kind = selected[head]
        support_index = SUPPORT_INDEX[support]
        X = record["feature_rows"][support_index].numpy()
        named_rows = tuple(
            {
                name: float(value)
                for name, value in zip(FEATURE_NAMES, row, strict=True)
            }
            for row in X
        )
        expected_selected = _predict_scalar_model(
            models[(head, support, kind)], X
        )
        expected_static = np.asarray(
            static[(head, support)]["means"][str(query)], dtype=np.float64
        )
        expected_position = _predict_scalar_model(
            models[(head, support, "position_only_ridge")], X
        )
        compare(
            "selected_program",
            expected_selected,
            program.predict_feature_rows(head, named_rows),
        )
        compare(
            "static_baseline",
            expected_static,
            (program.predict_static_row(head, row) for row in named_rows),
        )
        compare(
            "position_baseline",
            expected_position,
            program.predict_position_feature_rows(head, named_rows),
        )
    expected_comparisons = len(selection_records) * TOP_K
    if any(comparisons[arm] != expected_comparisons for arm in arms):
        raise ArtifactValidityFailure("generated replay comparison count changed")
    passed = all(
        maximum_error[arm] <= EXPORT_REPLAY_ABSOLUTE_TOLERANCE for arm in arms
    )
    audit = {
        "passed": passed,
        "absolute_tolerance": EXPORT_REPLAY_ABSOLUTE_TOLERANCE,
        "selection_cases_replayed": len(selection_records),
        "comparisons_per_arm": comparisons,
        "exact_matches_per_arm": exact_matches,
        "maximum_absolute_error": maximum_error,
        "program_sha256": _sha256(program_path),
        "seconds": time.monotonic() - started,
    }
    if not passed:
        raise ArtifactValidityFailure(f"generated-program replay mismatch: {audit}")
    return audit


def run(
    *,
    protocol_path: Path,
    corpus_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if output_dir.exists():
        raise RuntimeError(f"fresh-only fit refuses existing output: {output_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("this experiment is CUDA-only; no CPU fallback is permitted")
    _validate_commit(analysis_source_commit)
    started = time.monotonic()
    source_hashes = _executed_source_hashes(analysis_source_commit)
    protocol, _, block_map, fit_ids, selection_ids = _validate_protocol_and_corpus(
        protocol_path=protocol_path,
        corpus_path=corpus_path,
        source_hashes=source_hashes,
    )
    model_assets = _validate_model_assets(cache_dir, protocol)
    protocol_sha = _sha256(protocol_path)
    corpus_sha = _sha256(corpus_path)
    input_hashes = {
        "protocol": protocol_sha,
        "corpus": corpus_sha,
        **source_hashes,
        **{f"model_asset/{name}": value for name, value in model_assets.items()},
    }
    analysis_fingerprint = _fingerprint(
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
            "opened_outcome_roles": list(ALLOWED_ROLES),
            "unopened_outcome_roles": list(FORBIDDEN_ROLES),
        },
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(TREE_RANDOM_STATE)
    np.random.seed(TREE_RANDOM_STATE)
    model = _load_model(cache_dir, local_files_only, torch.float32)
    unembedding = model.lm_head.weight.detach().double()
    allowed_hashes, target_hashes, acquisition_rows = _materialize_artifacts(
        model=model,
        unembedding=unembedding,
        corpus_sha256=corpus_sha,
        block_map=block_map,
        fit_ids=fit_ids,
        selection_ids=selection_ids,
        output_dir=output_dir,
    )
    # Fitting begins only after the two immutable, disjoint artifact inventories
    # have been fully written and hashed.
    fit_records = _joined_records(
        output_dir=output_dir,
        allowed_hashes=allowed_hashes,
        target_hashes=target_hashes,
        block_ids=fit_ids,
    )
    selection_records = _joined_records(
        output_dir=output_dir,
        allowed_hashes=allowed_hashes,
        target_hashes=target_hashes,
        block_ids=selection_ids,
    )
    expected_fit_cases = FIT_BLOCKS * len(QUERY_POSITIONS) * N_HEADS
    expected_selection_cases = SELECTION_BLOCKS * len(QUERY_POSITIONS) * N_HEADS
    if len(fit_records) != expected_fit_cases or len(selection_records) != expected_selection_cases:
        raise ArtifactValidityFailure("joined fit/selection case count changed")
    models, static, clip_rows = _fit_all_models(fit_records)
    unembedding_cpu = unembedding.cpu()
    candidate_rows, candidate_metrics = _evaluate_candidates(
        selection_records=selection_records,
        models=models,
        unembedding_cpu=unembedding_cpu,
    )
    selected, selected_rows = _select_models(candidate_metrics)
    case_rows, block_rows, arm_aggregates = _selection_detail(
        records=selection_records,
        models=models,
        static=static,
        selected=selected,
        unembedding_cpu=unembedding_cpu,
    )
    program_path = output_dir / "synthesized_program.py"
    _atomic_text(
        program_path,
        _program_source(
            selected=selected,
            models=models,
            static=static,
            analysis_fingerprint=analysis_fingerprint,
        ),
    )
    export_replay_audit = _export_replay_audit(
        program_path=program_path,
        analysis_fingerprint=analysis_fingerprint,
        selection_records=selection_records,
        selected=selected,
        models=models,
        static=static,
    )
    _atomic_json(
        output_dir / "program_export_replay_audit.json", export_replay_audit
    )
    _atomic_csv(output_dir / "training_clipping.csv", clip_rows)
    _atomic_csv(output_dir / "candidate_model_metrics.csv", candidate_rows)
    _atomic_csv(output_dir / "selected_models.csv", selected_rows)
    _atomic_csv(output_dir / "selection_case_rows.csv", case_rows)
    _atomic_csv(output_dir / "selection_block_rows.csv", block_rows)
    _atomic_csv(output_dir / "acquisition.csv", acquisition_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "development_fit_selection",
        "scientific_endpoint": "DEVELOPMENT_PROGRAM_SELECTED",
        "selected_models": {str(head): {"support": value[0], "kind": value[1]} for head, value in selected.items()},
        "selection_aggregates": arm_aggregates,
        "program_export_replay_audit": export_replay_audit,
        "counts": {
            "fit_blocks": FIT_BLOCKS,
            "selection_blocks": SELECTION_BLOCKS,
            "fit_cases": len(fit_records),
            "selection_cases": len(selection_records),
            "fit_coordinate_rows": len(fit_records) * len(SUPPORTS) * TOP_K,
            "selection_case_arm_rows": len(case_rows),
            "forbidden_role_blocks_opened": 0,
        },
        "information_boundary": {
            "program_inputs": [
                "input token IDs and positions",
                "layer-10 QK argmax source and attention probability",
                "query/source pre-OV logit-lens probabilities from resid_pre",
            ],
            "target_only": [
                "V[source, head] @ W_O[head]",
                "selected unembedding-row coordinates",
            ],
            "final_output_probabilities_read": False,
            "max_edge_norm_source_read": False,
        },
        "selection_policy": {
            "metric": "equal-block-mean residual-L2 energy recovery",
            "ridge_preference_tolerance": RIDGE_PREFERENCE_TOLERANCE,
            "selection_is_development_only": True,
        },
        "claim_boundary": (
            "This development result selects a context-to-coordinate program on GPT-2 layer 10. "
            "It is not a finite causal result and does not open the causal-development or untouched-final roles."
        ),
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device_name": torch.cuda.get_device_name(0),
            "maximum_peak_allocated_bytes": max(
                int(row["cuda_peak_allocated_bytes"]) for row in acquisition_rows
            ),
        },
        "software": {
            package: importlib.metadata.version(package)
            for package in EXPECTED_SOFTWARE
        },
    }
    _atomic_json(output_dir / "summary.json", summary)
    output_names = (
        "config.json",
        "acquisition_progress.json",
        "allowed_artifact_manifest.json",
        "target_artifact_manifest.json",
        "training_clipping.csv",
        "candidate_model_metrics.csv",
        "selected_models.csv",
        "selection_case_rows.csv",
        "selection_block_rows.csv",
        "acquisition.csv",
        "synthesized_program.py",
        "program_export_replay_audit.json",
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
            "allowed_artifact_sha256": allowed_hashes,
            "target_artifact_sha256": target_hashes,
            "program_export_replay_audit": export_replay_audit,
            "forbidden_roles_opened": [],
        },
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("data/gpt2_l10_context_program_fit_protocol.json"),
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/gpt2_l10_context_program_wikitext_blocks.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    args = parser.parse_args()
    result = run(
        protocol_path=args.protocol,
        corpus_path=args.corpus,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
