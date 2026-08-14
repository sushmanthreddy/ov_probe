"""Causal sparse token-basis compression of GPT-2 layer-10 OV edges.

The frozen readout chooses vocabulary support from natural probabilities and
direct OV logits.  This experiment lifts that support back into residual space
with an FP64 token-row-basis projection, replaces one natural edge at the
actual attention ``c_proj`` output, and measures finite propagated fidelity.

This is activation-conditional compression: the lift still reads the natural
edge vector.  It is not a standalone program that predicts an OV write from
text alone.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

from ovprobe.gpt2_jacobian_gpu_experiment import MODEL_ID, MODEL_REVISION
from ovprobe.gpt2_l10_edge_support_sign_pareto_gpu_experiment import (
    D_MODEL,
    MAX_SEQ_LEN,
    N_HEADS,
    QUERY_POSITIONS,
    TAU,
    _capture_layer10_components,
    _validate_component_records,
)
from ovprobe.gpt2_ov_symbolic_readout_gpu_experiment import _load_model


SCHEMA_VERSION = 1
TARGET_LAYER = 10
EDGE_KINDS = ("max_attention_edge", "max_edge_norm_edge")
FROZEN_BETAS = {"max_attention_edge": 0.5, "max_edge_norm_edge": 1.0}
TOP_K = 20
ARMS = (
    "natural",
    "ablation",
    "candidate",
    "probability_reference",
    "sign_only_control",
    "wrong_sign_control",
    "adjacent_support_control",
)
PROGRAM_ARMS = ARMS[2:]
CASES_PER_CHUNK = 8
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 2_026_081_401
EXPECTED_CONFIRMATORY_PROTOCOL_SHA256 = (
    "da39dda5c982e63b1f4da102a046679f65b9ab62baa0e4a3a31046f45eb14b05"
)
CONTROL_SPEC = {
    "sign_only_control": (
        "candidate support; deterministic candidate signs (zero maps to +1); "
        "uniform absolute selected amplitudes; FP64 lift; positive rescale to "
        "the candidate reconstruction residual-L2 norm"
    ),
    "wrong_sign_control": (
        "candidate support; deterministic adjacent-head signs (zero maps to +1); "
        "candidate relative absolute selected-amplitude profile; FP64 lift; "
        "positive rescale to the candidate reconstruction residual-L2 norm"
    ),
}
PRIMARY_GATE_NAMES = {
    "adjacent_support_advantage",
    "direct_fisher_absolute",
    "direct_kl_absolute",
    "probability_support_advantage",
    "relative_magnitude_advantage",
    "suffix_fisher_absolute",
    "wrong_sign_advantage",
}
ENDPOINT_PRECEDENCE = [
    "VALIDITY_FAILURE",
    "SPARSE_TOKEN_BASIS_REJECTED",
    "LOCAL_ONLY_NO_PROPAGATION",
    "NO_SUPPORT_ADVANTAGE",
    "ADJACENT_SUPPORT_CONTROL_FAIL",
    "DIRECTIONAL_CONTROL_FAIL",
    "MAGNITUDE_UNRESOLVED",
    "L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS",
]
RANK_RELATIVE_TOLERANCE = 1e-12
MAX_BASIS_CONDITION = 1e8
MAX_Q_ORTHOGONALITY_ERROR = 1e-10
MAX_SELECTED_VALUE_RELATIVE_ERROR = 1e-10
MAX_PROJECTION_IDEMPOTENCE_RELATIVE_ERROR = 1e-10
MAX_PROJECTION_NORM_INFLATION = 1e-10
MAX_CONTROL_NORM_RELATIVE_ERROR = 1e-12
MAX_REALIZED_SHIFT_ABSOLUTE_ERROR = 1e-3
MAX_REALIZED_SHIFT_RELATIVE_L2_ERROR = 5e-7
MAX_SAME_BATCH_NATURAL_ABSOLUTE_ERROR = 1e-7
MAX_SAME_BATCH_NATURAL_RELATIVE_L2_ERROR = 1e-8
MAX_NATURAL_HIDDEN_ABSOLUTE_ERROR = 1e-2
MAX_NATURAL_HIDDEN_RELATIVE_L2_ERROR = 1e-5
MIN_NATURAL_HIDDEN_COSINE = 0.999999
MIN_FINITE_ENERGY = 1e-24
MIN_KL_DENOMINATOR = 1e-15


class BasisValidityFailure(RuntimeError):
    """The frozen sparse lift is mathematically invalid for an observed case."""


class TechnicalGpuFailure(RuntimeError):
    """A narrowly classified CUDA runtime failure."""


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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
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


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _executed_source_hashes(analysis_source_commit: str) -> dict[str, str]:
    source_root = Path(__file__).resolve().parent.parent
    if source_root != Path.cwd().resolve() or source_root.name != analysis_source_commit:
        raise RuntimeError(
            "executed source tree is not the commit-named immutable snapshot"
        )
    names = (
        "gpt2_l10_causal_sparse_replacement_gpu_experiment.py",
        "gpt2_jacobian_gpu_experiment.py",
        "gpt2_l10_edge_support_sign_pareto_gpu_experiment.py",
        "gpt2_ov_symbolic_readout_gpu_experiment.py",
    )
    hashes = {
        f"source/ovprobe/{name}": _sha256(source_root / "ovprobe" / name)
        for name in names
    }
    builder = "prepare_gpt2_l10_causal_replacement_corpus.py"
    hashes[f"source/code/{builder}"] = _sha256(source_root / "code" / builder)
    return hashes


def _validate_model_assets(
    cache_dir: Path, protocol: dict[str, Any]
) -> dict[str, str]:
    snapshot = (
        cache_dir
        / "models--openai-community--gpt2"
        / "snapshots"
        / MODEL_REVISION
    )
    expected = protocol.get("model", {}).get("asset_sha256")
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("protocol has no model asset hash map")
    observed: dict[str, str] = {}
    for name, expected_hash in expected.items():
        path = snapshot / str(name)
        if not path.is_file():
            raise RuntimeError(f"missing pinned model asset: {path}")
        observed_hash = _sha256(path)
        if observed_hash != expected_hash:
            raise RuntimeError(f"model asset hash mismatch: {path}")
        observed[str(name)] = observed_hash
    return observed


def _classify_cuda(error: RuntimeError) -> None:
    markers = (
        "cuda error",
        "cuda out of memory",
        "cublas",
        "cudnn",
        "cusolver",
        "cusparse",
        "nccl",
    )
    message = str(error).lower()
    if isinstance(error, torch.cuda.OutOfMemoryError) or any(
        marker in message for marker in markers
    ):
        raise TechnicalGpuFailure(str(error)) from error
    raise error


def _validate_corpus(corpus: dict[str, Any]) -> dict[str, dict[str, Any]]:
    expected = corpus.get("selection_fingerprint")
    payload = {key: value for key, value in corpus.items() if key != "selection_fingerprint"}
    if expected != _fingerprint(payload):
        raise RuntimeError("corpus selection fingerprint changed")
    blocks = corpus.get("blocks")
    if not isinstance(blocks, list):
        raise RuntimeError("corpus blocks must be a list")
    result: dict[str, dict[str, Any]] = {}
    token_hashes: set[str] = set()
    for block in blocks:
        block_id = str(block.get("block_id"))
        token_ids = [int(value) for value in block.get("token_ids", [])]
        if (
            block_id in result
            or len(token_ids) != MAX_SEQ_LEN
            or block.get("token_ids_sha256") != _token_ids_sha256(token_ids)
        ):
            raise RuntimeError(f"invalid corpus block: {block_id}")
        result[block_id] = block
        token_hashes.add(str(block["token_ids_sha256"]))
    if len(token_hashes) != len(result):
        raise RuntimeError("duplicate token windows in corpus")
    return result


def _validate_protocol(
    protocol_path: Path,
    corpus_path: Path,
    prior_result_dir: Path,
    raw_corpus_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]], dict[str, str]]:
    protocol_sha = _sha256(protocol_path)
    protocol = _read_json(protocol_path)
    corpus = _read_json(corpus_path)
    blocks = _validate_corpus(corpus)
    phase = str(protocol.get("phase"))
    if phase not in {"development", "fresh_confirmatory_evaluation"}:
        raise RuntimeError("unknown experiment phase")
    if (
        protocol.get("schema_version") != SCHEMA_VERSION
        or protocol.get("model", {}).get("id") != MODEL_ID
        or protocol.get("model", {}).get("revision") != MODEL_REVISION
        or int(protocol.get("model", {}).get("layer", -1)) != TARGET_LAYER
        or tuple(protocol.get("model", {}).get("queries", ())) != QUERY_POSITIONS
        or protocol.get("program", {}).get("betas") != FROZEN_BETAS
        or int(protocol.get("program", {}).get("top_k", -1)) != TOP_K
        or protocol.get("intervention", {}).get("arms") != list(ARMS)
        or int(protocol.get("intervention", {}).get("cases_per_chunk", -1))
        != CASES_PER_CHUNK
        or int(protocol.get("bootstrap", {}).get("draws", -1))
        != BOOTSTRAP_DRAWS
        or int(protocol.get("bootstrap", {}).get("seed", -1))
        != BOOTSTRAP_SEED
    ):
        raise RuntimeError("protocol core changed")
    if phase == "fresh_confirmatory_evaluation":
        if EXPECTED_CONFIRMATORY_PROTOCOL_SHA256 == "UNFROZEN":
            raise RuntimeError("confirmatory protocol is not hash-frozen in source")
        if protocol_sha != EXPECTED_CONFIRMATORY_PROTOCOL_SHA256:
            raise RuntimeError("confirmatory protocol hash changed")
        expected_numerical = {
            "basis_full_rank": TOP_K,
            "all_tensors_logits_and_metrics_finite": True,
            "maximum_basis_condition": MAX_BASIS_CONDITION,
            "maximum_control_norm_relative_error": MAX_CONTROL_NORM_RELATIVE_ERROR,
            "maximum_control_profile_error": MAX_SELECTED_VALUE_RELATIVE_ERROR,
            "maximum_natural_hidden_absolute_error": MAX_NATURAL_HIDDEN_ABSOLUTE_ERROR,
            "maximum_natural_hidden_relative_l2_error": MAX_NATURAL_HIDDEN_RELATIVE_L2_ERROR,
            "maximum_projection_norm_inflation": MAX_PROJECTION_NORM_INFLATION,
            "maximum_projection_idempotence_relative_error": MAX_PROJECTION_IDEMPOTENCE_RELATIVE_ERROR,
            "maximum_q_orthogonality_error": MAX_Q_ORTHOGONALITY_ERROR,
            "maximum_realized_shift_absolute_error": MAX_REALIZED_SHIFT_ABSOLUTE_ERROR,
            "maximum_realized_shift_relative_l2_error": MAX_REALIZED_SHIFT_RELATIVE_L2_ERROR,
            "maximum_same_batch_natural_absolute_error": MAX_SAME_BATCH_NATURAL_ABSOLUTE_ERROR,
            "maximum_same_batch_natural_relative_l2_error": MAX_SAME_BATCH_NATURAL_RELATIVE_L2_ERROR,
            "maximum_selected_value_relative_error": MAX_SELECTED_VALUE_RELATIVE_ERROR,
            "minimum_control_selected_sign_agreement": 1.0,
            "minimum_fisher_energy": MIN_FINITE_ENERGY,
            "minimum_kl_denominator": MIN_KL_DENOMINATOR,
            "minimum_natural_hidden_cosine": MIN_NATURAL_HIDDEN_COSINE,
            "rank_relative_tolerance": RANK_RELATIVE_TOLERANCE,
        }
        if (
            protocol.get("source_mode") != "acquire"
            or protocol.get("numerical_gates") != expected_numerical
            or set(protocol.get("primary_gates", {})) != PRIMARY_GATE_NAMES
            or protocol.get("endpoint_precedence") != ENDPOINT_PRECEDENCE
        ):
            raise RuntimeError("confirmatory gates or source mode changed")
    if protocol.get("program", {}).get("controls") != CONTROL_SPEC:
        raise RuntimeError("norm-matched control construction changed")
    if _sha256(corpus_path) != protocol["corpus"]["manifest_sha256"]:
        raise RuntimeError("protocol/corpus hash mismatch")
    if corpus.get("protocol_name") != protocol["corpus"]["protocol_name"]:
        raise RuntimeError("protocol/corpus name mismatch")
    builder_path = (
        Path(__file__).resolve().parent.parent
        / "code"
        / "prepare_gpt2_l10_causal_replacement_corpus.py"
    )
    if _sha256(builder_path) != protocol["corpus"].get(
        "selection_builder_sha256"
    ):
        raise RuntimeError("protocol/corpus selection builder hash mismatch")
    if _sha256(raw_corpus_path) != corpus.get("dataset", {}).get(
        "source_file_sha256"
    ):
        raise RuntimeError("raw corpus hash changed")
    requested = tuple(str(value) for value in protocol["corpus"]["analysis_blocks"])
    if len(requested) != len(set(requested)) or any(value not in blocks for value in requested):
        raise RuntimeError("invalid requested block list")
    if phase == "fresh_confirmatory_evaluation":
        reserves = tuple(
            str(value)
            for value in protocol["corpus"].get("technical_reserve_blocks", ())
        )
        if (
            len(requested) != 32
            or len(reserves) != 8
            or any(blocks[value].get("role") != "primary" for value in requested)
            or any(
                value not in blocks
                or blocks[value].get("role") != "technical_reserve"
                for value in reserves
            )
        ):
            raise RuntimeError("fresh primary/reserve roles changed")

    prior_hashes: dict[str, str] = {}
    for name, expected_hash in protocol.get("frozen_prior_inputs", {}).items():
        path = prior_result_dir / name
        observed = _sha256(path)
        if observed != expected_hash:
            raise RuntimeError(f"prior input hash mismatch: {path}")
        prior_hashes[name] = observed
    return protocol, corpus, blocks, prior_hashes


def _baseline_and_components(
    *,
    model: nn.Module,
    input_ids: torch.Tensor,
    token_ids: list[int],
    block_id: str,
    source_mode: str,
    prior_checkpoint_dir: Path,
    expected_checkpoint_hashes: dict[str, str] | None,
    checkpoint_path: Path,
) -> tuple[torch.Tensor, dict[int, list[dict[str, Any]]], dict[str, Any]]:
    started = time.monotonic()
    if source_mode == "archived":
        baseline_path = prior_checkpoint_dir / "baselines" / f"{block_id}.pt"
        component_path = prior_checkpoint_dir / "components" / f"{block_id}.pt"
        if expected_checkpoint_hashes is None:
            raise RuntimeError("archived source requires checkpoint hash manifest")
        expected_paths = {
            baseline_path: f"checkpoints/baselines/{block_id}.pt",
            component_path: f"checkpoints/components/{block_id}.pt",
        }
        for path, relative in expected_paths.items():
            expected_hash = expected_checkpoint_hashes.get(relative)
            if expected_hash is None or _sha256(path) != expected_hash:
                raise RuntimeError(f"archived checkpoint hash mismatch: {path}")
        baseline_payload = torch.load(baseline_path, map_location="cpu", weights_only=True)
        component_payload = torch.load(component_path, map_location="cpu", weights_only=True)
        expected_input_hash = _token_ids_sha256(token_ids)
        if (
            baseline_payload.get("input_ids_sha256") != expected_input_hash
            or component_payload.get("input_ids_sha256") != expected_input_hash
            or baseline_payload.get("call_id") != f"l10_edge_baseline_{block_id}"
            or component_payload.get("call_id") != f"l10_edge_components_{block_id}"
        ):
            raise RuntimeError(f"archived checkpoint identity mismatch: {block_id}")
        baseline = baseline_payload["sequence"]
        components = component_payload["components"]
        source_hashes = {
            "baseline_checkpoint_sha256": _sha256(baseline_path),
            "component_checkpoint_sha256": _sha256(component_path),
        }
    elif source_mode == "acquire":
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                baseline = (
                    model.transformer(
                        input_ids=input_ids,
                        use_cache=False,
                        output_attentions=False,
                        return_dict=True,
                    )
                    .last_hidden_state.squeeze(0)
                    .detach()
                    .cpu()
                )
            components = _capture_layer10_components(model, input_ids, block_id)
            torch.cuda.synchronize()
        except RuntimeError as error:
            _classify_cuda(error)
        source_hashes = {}
    else:
        raise RuntimeError(f"unknown source mode: {source_mode}")
    if (
        baseline.shape != (MAX_SEQ_LEN, D_MODEL)
        or baseline.dtype != torch.float32
        or not bool(torch.isfinite(baseline).all())
    ):
        raise RuntimeError(f"invalid baseline for {block_id}")
    for query in QUERY_POSITIONS:
        _validate_component_records(
            components[query], block_id=block_id, query=query, token_ids=token_ids
        )
    if source_mode == "acquire":
        _atomic_torch(
            checkpoint_path,
            {
                "schema_version": SCHEMA_VERSION,
                "block_id": block_id,
                "input_ids_sha256": _token_ids_sha256(token_ids),
                "baseline": baseline,
                "components": components,
            },
        )
        source_hashes["acquisition_checkpoint_sha256"] = _sha256(checkpoint_path)
    return baseline, components, {
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        **source_hashes,
    }


def _score(probabilities: torch.Tensor, dla: torch.Tensor, beta: float) -> torch.Tensor:
    tiny = torch.finfo(torch.float64).tiny
    return torch.log(probabilities.clamp_min(tiny)) + beta * torch.log(
        dla.abs() + TAU
    )


def _lift(
    *, basis: torch.Tensor, vector: torch.Tensor, target: torch.Tensor | None = None
) -> tuple[torch.Tensor, dict[str, float]]:
    if basis.shape != (TOP_K, D_MODEL) or vector.shape != (D_MODEL,):
        raise BasisValidityFailure("basis/vector shape changed")
    if target is not None and target.shape != (TOP_K,):
        raise BasisValidityFailure("custom target shape changed")
    if not bool(torch.isfinite(basis).all()) or not bool(torch.isfinite(vector).all()):
        raise BasisValidityFailure("nonfinite basis/vector")
    if target is not None and not bool(torch.isfinite(target).all()):
        raise BasisValidityFailure("nonfinite custom target")
    singular = torch.linalg.svdvals(basis)
    threshold = float(singular[0]) * RANK_RELATIVE_TOLERANCE
    rank = int((singular > threshold).sum())
    condition = float(singular[0] / singular[-1])
    if rank != TOP_K or not math.isfinite(condition) or condition >= MAX_BASIS_CONDITION:
        raise BasisValidityFailure(
            f"token basis rank/condition failure: rank={rank}, condition={condition}"
        )
    q_matrix, r_matrix = torch.linalg.qr(basis.T, mode="reduced")
    natural_target = basis @ vector
    target_values = natural_target if target is None else target
    coefficients = torch.linalg.solve_triangular(
        r_matrix.T, target_values[:, None], upper=False
    ).squeeze(1)
    reconstructed = q_matrix @ coefficients
    projection = q_matrix @ (q_matrix.T @ vector)
    tiny = torch.finfo(torch.float64).tiny
    orthogonality = torch.linalg.matrix_norm(
        q_matrix.T @ q_matrix
        - torch.eye(TOP_K, device=q_matrix.device, dtype=q_matrix.dtype)
    )
    selected_error = torch.linalg.vector_norm(basis @ reconstructed - target_values)
    selected_relative = selected_error / torch.linalg.vector_norm(target_values).clamp_min(
        tiny
    )
    idempotence = torch.linalg.vector_norm(
        q_matrix @ (q_matrix.T @ reconstructed) - reconstructed
    ) / torch.linalg.vector_norm(reconstructed).clamp_min(tiny)
    norm_ratio = torch.linalg.vector_norm(reconstructed) / torch.linalg.vector_norm(
        vector
    ).clamp_min(tiny)
    projection_match = torch.linalg.vector_norm(
        reconstructed - projection
    ) / torch.linalg.vector_norm(projection).clamp_min(tiny)
    audits = {
        "basis_rank": float(rank),
        "basis_condition": condition,
        "q_orthogonality_error": float(orthogonality),
        "selected_value_relative_error": float(selected_relative),
        "projection_idempotence_relative_error": float(idempotence),
        "reconstruction_to_projection_relative_error": float(projection_match),
        "reconstruction_norm_ratio": float(norm_ratio),
    }
    if (
        audits["q_orthogonality_error"] > MAX_Q_ORTHOGONALITY_ERROR
        or audits["selected_value_relative_error"]
        > MAX_SELECTED_VALUE_RELATIVE_ERROR
        or audits["projection_idempotence_relative_error"]
        > MAX_PROJECTION_IDEMPOTENCE_RELATIVE_ERROR
        or (target is None and norm_ratio > 1.0 + MAX_PROJECTION_NORM_INFLATION)
        or (target is None and projection_match > MAX_SELECTED_VALUE_RELATIVE_ERROR)
    ):
        raise BasisValidityFailure(f"sparse lift numerical audit failed: {audits}")
    return reconstructed, audits


def _deterministic_sign(values: torch.Tensor) -> torch.Tensor:
    return torch.where(values >= 0, torch.ones_like(values), -torch.ones_like(values))


def _norm_match(
    value: torch.Tensor, reference: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    value_norm = torch.linalg.vector_norm(value)
    reference_norm = torch.linalg.vector_norm(reference)
    minimum_norm = math.sqrt(MIN_FINITE_ENERGY)
    if (
        not bool(torch.isfinite(value_norm))
        or not bool(torch.isfinite(reference_norm))
        or float(value_norm) <= minimum_norm
        or float(reference_norm) <= minimum_norm
    ):
        raise BasisValidityFailure("cannot norm-match a zero or nonfinite reconstruction")
    matched = value * (reference_norm / value_norm)
    matched_norm = torch.linalg.vector_norm(matched)
    relative_error = torch.abs(matched_norm - reference_norm) / reference_norm
    audit = {
        "raw_to_candidate_norm_ratio": float(value_norm / reference_norm),
        "matched_to_candidate_norm_ratio": float(matched_norm / reference_norm),
        "control_norm_relative_error": float(relative_error),
    }
    if (
        not bool(torch.isfinite(matched).all())
        or audit["control_norm_relative_error"] > MAX_CONTROL_NORM_RELATIVE_ERROR
    ):
        raise BasisValidityFailure(f"control norm-match failed: {audit}")
    return matched, audit


def _profile_error(observed: torch.Tensor, expected: torch.Tensor) -> float:
    tiny = torch.finfo(torch.float64).tiny
    observed_profile = observed.abs() / torch.linalg.vector_norm(observed).clamp_min(tiny)
    expected_profile = expected.abs() / torch.linalg.vector_norm(expected).clamp_min(tiny)
    return float(torch.linalg.vector_norm(observed_profile - expected_profile))


def _prepare_query_cases(
    *,
    baseline: torch.Tensor,
    records: list[dict[str, Any]],
    query: int,
    unembedding: torch.Tensor,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    vectors_all = torch.stack([record["tensor"] for record in records]).to(
        device="cuda", dtype=torch.float64
    )
    baseline_logits = baseline[query].to(device="cuda", dtype=torch.float64) @ unembedding.T
    probabilities = torch.softmax(baseline_logits, dim=0)
    mean_unembedding = probabilities @ unembedding
    centered_basis_all = unembedding - mean_unembedding
    dla_all = vectors_all @ centered_basis_all.T
    probability_support = torch.topk(probabilities, TOP_K).indices
    cases: list[dict[str, Any]] = []
    audits: list[dict[str, float]] = []
    control_audits: list[dict[str, float]] = []
    record_lookup = {
        (int(record["head"]), str(record["component_kind"])): index
        for index, record in enumerate(records)
    }
    for index, record in enumerate(records):
        kind = str(record["component_kind"])
        if kind not in EDGE_KINDS:
            continue
        head = int(record["head"])
        vector = vectors_all[index]
        beta = FROZEN_BETAS[kind]
        candidate_support = torch.topk(
            _score(probabilities, dla_all[index], beta), TOP_K
        ).indices
        adjacent_index = record_lookup[((head + 1) % N_HEADS, kind)]
        adjacent_dla = dla_all[adjacent_index]
        adjacent_support = torch.topk(
            _score(probabilities, adjacent_dla, beta), TOP_K
        ).indices

        basis_candidate = centered_basis_all[candidate_support]
        basis_probability = centered_basis_all[probability_support]
        basis_adjacent = centered_basis_all[adjacent_support]
        candidate, candidate_audit = _lift(
            basis=basis_candidate, vector=vector
        )
        probability, probability_audit = _lift(
            basis=basis_probability, vector=vector
        )
        adjacent, adjacent_audit = _lift(
            basis=basis_adjacent, vector=vector
        )
        candidate_values = basis_candidate @ vector
        adjacent_signs = _deterministic_sign(adjacent_dla[candidate_support])
        wrong_target = candidate_values.abs() * adjacent_signs
        wrong_sign_raw, wrong_sign_audit = _lift(
            basis=basis_candidate, vector=vector, target=wrong_target
        )
        wrong_sign, wrong_norm_audit = _norm_match(wrong_sign_raw, candidate)
        candidate_signs = _deterministic_sign(candidate_values)
        uniform_target = candidate_signs / math.sqrt(TOP_K)
        sign_only_raw, sign_only_audit = _lift(
            basis=basis_candidate, vector=vector, target=uniform_target
        )
        sign_only, uniform_norm_audit = _norm_match(sign_only_raw, candidate)
        achieved_wrong = basis_candidate @ wrong_sign
        achieved_uniform = basis_candidate @ sign_only
        wrong_sign_agreement = float(
            (_deterministic_sign(achieved_wrong) == adjacent_signs).double().mean()
        )
        uniform_sign_agreement = float(
            (_deterministic_sign(achieved_uniform) == candidate_signs).double().mean()
        )
        case_control_audit = {
            "wrong_sign_raw_to_candidate_norm_ratio": wrong_norm_audit[
                "raw_to_candidate_norm_ratio"
            ],
            "wrong_sign_control_norm_relative_error": wrong_norm_audit[
                "control_norm_relative_error"
            ],
            "wrong_sign_selected_sign_agreement": wrong_sign_agreement,
            "wrong_sign_absolute_profile_error": _profile_error(
                achieved_wrong, wrong_target
            ),
            "sign_only_raw_to_candidate_norm_ratio": uniform_norm_audit[
                "raw_to_candidate_norm_ratio"
            ],
            "sign_only_control_norm_relative_error": uniform_norm_audit[
                "control_norm_relative_error"
            ],
            "sign_only_selected_sign_agreement": uniform_sign_agreement,
            "sign_only_uniform_profile_error": _profile_error(
                achieved_uniform, uniform_target
            ),
        }
        if (
            wrong_sign_agreement != 1.0
            or uniform_sign_agreement != 1.0
            or case_control_audit["wrong_sign_absolute_profile_error"]
            > MAX_SELECTED_VALUE_RELATIVE_ERROR
            or case_control_audit["sign_only_uniform_profile_error"]
            > MAX_SELECTED_VALUE_RELATIVE_ERROR
        ):
            raise BasisValidityFailure(
                f"norm-matched control construction failed: {case_control_audit}"
            )
        control_audits.append(case_control_audit)
        audits.extend(
            (
                candidate_audit,
                probability_audit,
                adjacent_audit,
                sign_only_audit,
                wrong_sign_audit,
            )
        )
        cases.append(
            {
                "query_position": query,
                "head": head,
                "component_kind": kind,
                "source_position": int(record["source_position"]),
                "source_token_id": int(record["source_token_id"]),
                "attention_probability": float(record["attention_probability"]),
                "vector": vector,
                "dla": dla_all[index],
                "adjacent_dla": adjacent_dla,
                "supports": {
                    "candidate": candidate_support,
                    "probability_reference": probability_support,
                    "sign_only_control": candidate_support,
                    "wrong_sign_control": candidate_support,
                    "adjacent_support_control": adjacent_support,
                },
                "reconstructions": {
                    "candidate": candidate,
                    "probability_reference": probability,
                    "sign_only_control": sign_only,
                    "wrong_sign_control": wrong_sign,
                    "adjacent_support_control": adjacent,
                },
                "control_audit": case_control_audit,
                "candidate_probability_support_overlap": float(
                    torch.isin(candidate_support, probability_support).double().mean()
                ),
                "candidate_adjacent_support_overlap": float(
                    torch.isin(candidate_support, adjacent_support).double().mean()
                ),
                "candidate_adjacent_sign_agreement": float(
                    (candidate_signs == adjacent_signs).double().mean()
                ),
            }
        )
    if len(cases) != N_HEADS * len(EDGE_KINDS):
        raise RuntimeError("edge case count changed")
    return cases, {
        "maximum_basis_condition": max(row["basis_condition"] for row in audits),
        "maximum_q_orthogonality_error": max(
            row["q_orthogonality_error"] for row in audits
        ),
        "maximum_selected_value_relative_error": max(
            row["selected_value_relative_error"] for row in audits
        ),
        "maximum_projection_idempotence_relative_error": max(
            row["projection_idempotence_relative_error"] for row in audits
        ),
        "maximum_control_norm_relative_error": max(
            max(
                row["wrong_sign_control_norm_relative_error"],
                row["sign_only_control_norm_relative_error"],
            )
            for row in control_audits
        ),
        "maximum_control_profile_error": max(
            max(
                row["wrong_sign_absolute_profile_error"],
                row["sign_only_uniform_profile_error"],
            )
            for row in control_audits
        ),
        "minimum_control_selected_sign_agreement": min(
            min(
                row["wrong_sign_selected_sign_agreement"],
                row["sign_only_selected_sign_agreement"],
            )
            for row in control_audits
        ),
        "maximum_wrong_sign_raw_to_candidate_norm_ratio": max(
            row["wrong_sign_raw_to_candidate_norm_ratio"] for row in control_audits
        ),
        "maximum_sign_only_raw_to_candidate_norm_ratio": max(
            row["sign_only_raw_to_candidate_norm_ratio"] for row in control_audits
        ),
    }


def _weighted_terms(
    full_effect: torch.Tensor,
    reconstructed_effect: torch.Tensor,
    probabilities: torch.Tensor,
) -> dict[str, float]:
    full_energy = (probabilities * full_effect.square()).sum()
    reconstructed_energy = (probabilities * reconstructed_effect.square()).sum()
    error_energy = (
        probabilities * (reconstructed_effect - full_effect).square()
    ).sum()
    dot = (probabilities * full_effect * reconstructed_effect).sum()
    result = {
        "full_energy": float(full_energy),
        "reconstructed_energy": float(reconstructed_energy),
        "error_energy": float(error_energy),
        "dot": float(dot),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise BasisValidityFailure("nonfinite finite-effect energy")
    return result


def _kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits_p, dim=-1)
    value = (
        torch.logsumexp(logits_q, dim=-1)
        - torch.logsumexp(logits_p, dim=-1)
        - (probabilities * (logits_q - logits_p)).sum(dim=-1)
    )
    return value.clamp_min(0.0)


def _run_query_interventions(
    *,
    model: nn.Module,
    input_ids: torch.Tensor,
    token_ids: list[int],
    block_id: str,
    baseline: torch.Tensor,
    query: int,
    cases: list[dict[str, Any]],
    unembedding: torch.Tensor,
    checkpoint_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any]]:
    source_module = model.transformer.h[TARGET_LAYER].attn.c_proj
    all_rows: list[dict[str, Any]] = []
    maximum_shift_error = 0.0
    maximum_shift_relative_l2_error = 0.0
    maximum_natural_error = 0.0
    maximum_natural_relative_l2 = 0.0
    minimum_natural_cosine = 1.0
    maximum_same_batch_natural_error = 0.0
    maximum_same_batch_natural_relative_l2 = 0.0
    peak_allocated = 0
    started = time.monotonic()
    checkpoint_chunks: list[dict[str, Any]] = []

    for start in range(0, len(cases), CASES_PER_CHUNK):
        chunk = cases[start : start + CASES_PER_CHUNK]
        shifts: list[torch.Tensor] = []
        for case in chunk:
            vector = case["vector"]
            for arm in ARMS:
                if arm == "natural":
                    shift = torch.zeros_like(vector)
                elif arm == "ablation":
                    shift = -vector
                else:
                    shift = case["reconstructions"][arm] - vector
                shifts.append(shift.to(dtype=torch.float32))
        shift_batch = torch.stack(shifts).to("cuda")
        batch_ids = input_ids.expand(len(shift_batch), -1)
        observed: dict[str, float] = {}

        def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
            del module, inputs
            changed = output.clone()
            before = output[:, query, :]
            changed[:, query, :] += shift_batch.to(output)
            intended = shift_batch.to(output)
            realized_error = changed[:, query, :] - before - intended
            observed["maximum_shift_error"] = float(realized_error.abs().max())
            error_norms = torch.linalg.vector_norm(realized_error.double(), dim=1)
            intended_norms = torch.linalg.vector_norm(intended.double(), dim=1)
            before_norms = torch.linalg.vector_norm(before.double(), dim=1)
            arithmetic_scales = torch.maximum(intended_norms, before_norms)
            nonzero = arithmetic_scales > math.sqrt(MIN_FINITE_ENERGY)
            observed["maximum_shift_relative_l2_error"] = (
                float((error_norms[nonzero] / arithmetic_scales[nonzero]).max())
                if bool(nonzero.any())
                else 0.0
            )
            return changed

        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            handle = source_module.register_forward_hook(perturb)
            try:
                with torch.no_grad():
                    suffix_hidden = model.transformer(
                        input_ids=batch_ids,
                        use_cache=False,
                        output_attentions=False,
                        return_dict=True,
                    ).last_hidden_state[:, query:, :]
            finally:
                handle.remove()
            torch.cuda.synchronize()
        except RuntimeError as error:
            _classify_cuda(error)
        peak_allocated = max(peak_allocated, int(torch.cuda.max_memory_allocated()))
        maximum_shift_error = max(
            maximum_shift_error, observed.get("maximum_shift_error", math.inf)
        )
        maximum_shift_relative_l2_error = max(
            maximum_shift_relative_l2_error,
            observed.get("maximum_shift_relative_l2_error", math.inf),
        )
        natural_hidden = suffix_hidden[0::len(ARMS)]
        same_batch_reference = natural_hidden[:1]
        same_batch_difference = natural_hidden - same_batch_reference
        maximum_same_batch_natural_error = max(
            maximum_same_batch_natural_error,
            float(same_batch_difference.abs().max()),
        )
        same_batch_flat = same_batch_difference.double().reshape(len(chunk), -1)
        same_batch_reference_flat = same_batch_reference.double().expand_as(
            natural_hidden
        ).reshape(len(chunk), -1)
        same_batch_relative = torch.linalg.vector_norm(
            same_batch_flat, dim=1
        ) / torch.linalg.vector_norm(same_batch_reference_flat, dim=1).clamp_min(
            torch.finfo(torch.float64).tiny
        )
        maximum_same_batch_natural_relative_l2 = max(
            maximum_same_batch_natural_relative_l2,
            float(same_batch_relative.max()),
        )
        expected_hidden = baseline[query:].to(natural_hidden)[None, :, :]
        differences = natural_hidden - expected_hidden
        maximum_natural_error = max(maximum_natural_error, float(differences.abs().max()))
        natural_flat = natural_hidden.double().reshape(len(chunk), -1)
        expected_flat = expected_hidden.double().expand_as(natural_hidden).reshape(
            len(chunk), -1
        )
        relative_l2 = torch.linalg.vector_norm(
            natural_flat - expected_flat, dim=1
        ) / torch.linalg.vector_norm(expected_flat, dim=1).clamp_min(
            torch.finfo(torch.float64).tiny
        )
        maximum_natural_relative_l2 = max(
            maximum_natural_relative_l2, float(relative_l2.max())
        )
        cosines = torch.nn.functional.cosine_similarity(natural_flat, expected_flat)
        minimum_natural_cosine = min(minimum_natural_cosine, float(cosines.min()))

        shape = (len(chunk), len(ARMS), suffix_hidden.shape[1], D_MODEL)
        hidden = suffix_hidden.reshape(shape).double()
        logits = torch.matmul(hidden, unembedding.T)
        if not bool(torch.isfinite(hidden).all()) or not bool(torch.isfinite(logits).all()):
            raise BasisValidityFailure("nonfinite finite-intervention activation/logit")
        checkpoint_chunks.append(
            {
                "case_indices": list(range(start, start + len(chunk))),
                "case_keys": [
                    {
                        "head": int(case["head"]),
                        "component_kind": str(case["component_kind"]),
                    }
                    for case in chunk
                ],
                "shift_batch": shift_batch.detach().cpu(),
                "suffix_hidden": suffix_hidden.detach().cpu(),
            }
        )
        for local_index, case in enumerate(chunk):
            arm_logits = {
                arm: logits[local_index, arm_index]
                for arm_index, arm in enumerate(ARMS)
            }
            natural_logits = arm_logits["natural"]
            ablated_logits = arm_logits["ablation"]
            probabilities = torch.softmax(natural_logits, dim=-1)
            full_raw = natural_logits - ablated_logits
            full_effect = full_raw - (
                probabilities * full_raw
            ).sum(dim=-1, keepdim=True)
            kl_ablation_positions = _kl(natural_logits, ablated_logits)
            tv_ablation_positions = 0.5 * (
                probabilities - torch.softmax(ablated_logits, dim=-1)
            ).abs().sum(dim=-1)
            for arm in PROGRAM_ARMS:
                replacement_logits = arm_logits[arm]
                reconstructed_raw = replacement_logits - ablated_logits
                reconstructed_effect = reconstructed_raw - (
                    probabilities * reconstructed_raw
                ).sum(dim=-1, keepdim=True)
                direct_terms = _weighted_terms(
                    full_effect[0], reconstructed_effect[0], probabilities[0]
                )
                suffix_terms = _weighted_terms(
                    full_effect.reshape(-1),
                    reconstructed_effect.reshape(-1),
                    probabilities.reshape(-1),
                )
                kl_replacement_positions = _kl(natural_logits, replacement_logits)
                tv_replacement_positions = 0.5 * (
                    probabilities - torch.softmax(replacement_logits, dim=-1)
                ).abs().sum(dim=-1)
                support = case["supports"][arm]
                direct_contribution = probabilities[0] * full_effect[0].square()
                selected_energy = direct_contribution[support].sum()
                predictor = (
                    case["adjacent_dla"]
                    if arm == "wrong_sign_control"
                    else case["dla"]
                )
                sign_correct = torch.sign(predictor[support]) == torch.sign(
                    full_effect[0, support]
                )
                correct_sign_energy = direct_contribution[support][sign_correct].sum()
                reconstruction = case["reconstructions"][arm]
                row = {
                        "query_position": query,
                        "head": case["head"],
                        "component_kind": case["component_kind"],
                        "source_position": case["source_position"],
                        "source_token_id": case["source_token_id"],
                        "attention_probability": case["attention_probability"],
                        "program": arm,
                        "support_token_ids": " ".join(
                            str(int(value)) for value in support.detach().cpu()
                        ),
                        "support_sha256": _tensor_sha256(support),
                        "edge_vector_sha256": _tensor_sha256(case["vector"]),
                        "reconstruction_sha256": _tensor_sha256(reconstruction),
                        "candidate_probability_support_overlap": case[
                            "candidate_probability_support_overlap"
                        ],
                        "candidate_adjacent_support_overlap": case[
                            "candidate_adjacent_support_overlap"
                        ],
                        "candidate_adjacent_sign_agreement": case[
                            "candidate_adjacent_sign_agreement"
                        ],
                        **case["control_audit"],
                        "direct_full_energy": direct_terms["full_energy"],
                        "direct_reconstructed_energy": direct_terms[
                            "reconstructed_energy"
                        ],
                        "direct_error_energy": direct_terms["error_energy"],
                        "direct_dot": direct_terms["dot"],
                        "suffix_full_energy": suffix_terms["full_energy"],
                        "suffix_reconstructed_energy": suffix_terms[
                            "reconstructed_energy"
                        ],
                        "suffix_error_energy": suffix_terms["error_energy"],
                        "suffix_dot": suffix_terms["dot"],
                        "direct_selected_energy": float(selected_energy),
                        "direct_selected_correct_sign_energy": float(
                            correct_sign_energy
                        ),
                        "kl_ablation": float(kl_ablation_positions.sum()),
                        "kl_replacement": float(kl_replacement_positions.sum()),
                        "direct_kl_ablation": float(kl_ablation_positions[0]),
                        "direct_kl_replacement": float(kl_replacement_positions[0]),
                        "tv_ablation": float(tv_ablation_positions.sum()),
                        "tv_replacement": float(tv_replacement_positions.sum()),
                        "direct_tv_ablation": float(tv_ablation_positions[0]),
                        "direct_tv_replacement": float(tv_replacement_positions[0]),
                        "edge_residual_l2_energy": float(case["vector"].square().sum()),
                        "reconstruction_residual_l2_energy": float(
                            reconstruction.square().sum()
                        ),
                        "observed_next_token_log_probability_change": float(
                            torch.log_softmax(replacement_logits[0], dim=-1)[
                                int(input_ids[0, query + 1])
                            ]
                            - torch.log_softmax(natural_logits[0], dim=-1)[
                                int(input_ids[0, query + 1])
                            ]
                        ),
                    }
                if any(
                    isinstance(value, float) and not math.isfinite(value)
                    for value in row.values()
                ):
                    raise BasisValidityFailure("nonfinite finite-intervention metric")
                all_rows.append(row)
        del suffix_hidden, hidden, logits

    _atomic_torch(
        checkpoint_path,
        {
            "schema_version": SCHEMA_VERSION,
            "block_id": block_id,
            "query_position": query,
            "input_ids_sha256": _token_ids_sha256(token_ids),
            "arms": list(ARMS),
            "case_order": [
                {
                    "head": int(case["head"]),
                    "component_kind": str(case["component_kind"]),
                    "edge_vector_sha256": _tensor_sha256(case["vector"]),
                    "reconstruction_sha256": {
                        arm: _tensor_sha256(case["reconstructions"][arm])
                        for arm in PROGRAM_ARMS
                    },
                    "support_sha256": {
                        arm: _tensor_sha256(case["supports"][arm])
                        for arm in PROGRAM_ARMS
                    },
                }
                for case in cases
            ],
            "chunks": checkpoint_chunks,
        },
    )
    validity = {
        "maximum_realized_shift_absolute_error": maximum_shift_error,
        "maximum_realized_shift_relative_l2_error": maximum_shift_relative_l2_error,
        "maximum_same_batch_natural_absolute_error": maximum_same_batch_natural_error,
        "maximum_same_batch_natural_relative_l2_error": (
            maximum_same_batch_natural_relative_l2
        ),
        "maximum_natural_hidden_absolute_error": maximum_natural_error,
        "maximum_natural_hidden_relative_l2_error": maximum_natural_relative_l2,
        "minimum_natural_hidden_cosine": minimum_natural_cosine,
    }
    if (
        maximum_shift_error > MAX_REALIZED_SHIFT_ABSOLUTE_ERROR
        or maximum_shift_relative_l2_error > MAX_REALIZED_SHIFT_RELATIVE_L2_ERROR
        or maximum_same_batch_natural_error
        > MAX_SAME_BATCH_NATURAL_ABSOLUTE_ERROR
        or maximum_same_batch_natural_relative_l2
        > MAX_SAME_BATCH_NATURAL_RELATIVE_L2_ERROR
        or maximum_natural_error > MAX_NATURAL_HIDDEN_ABSOLUTE_ERROR
        or maximum_natural_relative_l2 > MAX_NATURAL_HIDDEN_RELATIVE_L2_ERROR
        or minimum_natural_cosine < MIN_NATURAL_HIDDEN_COSINE
    ):
        raise BasisValidityFailure(f"intervention identity gate failed: {validity}")
    return all_rows, validity, {
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": peak_allocated,
        "chunks": math.ceil(len(cases) / CASES_PER_CHUNK),
        "intervention_checkpoint_sha256": _sha256(checkpoint_path),
    }


def _ratio(numerator: float, denominator: float, label: str) -> float:
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise RuntimeError(f"nonfinite pooled term for {label}")
    if denominator <= MIN_FINITE_ENERGY:
        raise BasisValidityFailure(f"degenerate pooled denominator for {label}")
    return numerator / denominator


def _block_metrics(
    rows: list[dict[str, Any]], block_ids: tuple[str, ...]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for block_id in block_ids:
        for program in PROGRAM_ARMS:
            kind_metrics: list[dict[str, float]] = []
            for kind in EDGE_KINDS:
                selected = [
                    row
                    for row in rows
                    if row["block_id"] == block_id
                    and row["program"] == program
                    and row["component_kind"] == kind
                ]
                if len(selected) != len(QUERY_POSITIONS) * N_HEADS:
                    raise RuntimeError(
                        f"case count changed for {block_id}/{program}/{kind}"
                    )
                sums = {
                    field: math.fsum(float(row[field]) for row in selected)
                    for field in (
                        "direct_full_energy",
                        "direct_reconstructed_energy",
                        "direct_error_energy",
                        "direct_dot",
                        "suffix_full_energy",
                        "suffix_reconstructed_energy",
                        "suffix_error_energy",
                        "suffix_dot",
                        "direct_selected_energy",
                        "direct_selected_correct_sign_energy",
                        "kl_ablation",
                        "kl_replacement",
                        "direct_kl_ablation",
                        "direct_kl_replacement",
                        "tv_ablation",
                        "tv_replacement",
                        "edge_residual_l2_energy",
                        "reconstruction_residual_l2_energy",
                    )
                }
                direct_full = sums["direct_full_energy"]
                suffix_full = sums["suffix_full_energy"]
                direct_reconstructed = sums["direct_reconstructed_energy"]
                suffix_reconstructed = sums["suffix_reconstructed_energy"]
                direct_kl = sums["direct_kl_ablation"]
                suffix_kl = sums["kl_ablation"]
                if direct_kl <= MIN_KL_DENOMINATOR or suffix_kl <= MIN_KL_DENOMINATOR:
                    raise BasisValidityFailure(
                        f"degenerate KL denominator for {block_id}/{program}/{kind}"
                    )
                if (
                    direct_full <= MIN_FINITE_ENERGY
                    or suffix_full <= MIN_FINITE_ENERGY
                    or direct_reconstructed <= MIN_FINITE_ENERGY
                    or suffix_reconstructed <= MIN_FINITE_ENERGY
                ):
                    raise BasisValidityFailure(
                        f"zero reconstructed Fisher energy for {block_id}/{program}/{kind}"
                    )
                kind_metrics.append(
                    {
                        "direct_fisher_recovery": 1.0
                        - _ratio(sums["direct_error_energy"], direct_full, "direct"),
                        "suffix_fisher_recovery": 1.0
                        - _ratio(sums["suffix_error_energy"], suffix_full, "suffix"),
                        "direct_fisher_cosine": sums["direct_dot"]
                        / math.sqrt(direct_full * direct_reconstructed),
                        "suffix_fisher_cosine": sums["suffix_dot"]
                        / math.sqrt(suffix_full * suffix_reconstructed),
                        "direct_support_capture": _ratio(
                            sums["direct_selected_energy"], direct_full, "support"
                        ),
                        "direct_selected_sign_correctness": _ratio(
                            sums["direct_selected_correct_sign_energy"],
                            sums["direct_selected_energy"],
                            "sign",
                        ),
                        "direct_kl_recovery": 1.0
                        - sums["direct_kl_replacement"] / direct_kl,
                        "suffix_kl_recovery": 1.0
                        - sums["kl_replacement"] / suffix_kl,
                        "suffix_tv_recovery": 1.0
                        - _ratio(sums["tv_replacement"], sums["tv_ablation"], "tv"),
                        "residual_l2_energy_fraction": _ratio(
                            sums["reconstruction_residual_l2_energy"],
                            sums["edge_residual_l2_energy"],
                            "residual",
                        ),
                    }
                )
            record: dict[str, Any] = {"block_id": block_id, "program": program}
            for field in kind_metrics[0]:
                values = [entry[field] for entry in kind_metrics]
                record[field] = (
                    statistics.fmean(values)
                    if all(math.isfinite(value) for value in values)
                    else None
                )
            output.append(record)
    return output


def _bootstrap_indices(block_count: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(
        0, block_count, size=(BOOTSTRAP_DRAWS, block_count), endpoint=False
    )


def _bootstrap(values: list[float], indices: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise RuntimeError("bootstrap requires finite block values")
    draws = array[indices].mean(axis=1)
    return {
        "estimate": float(array.mean()),
        "one_sided_lower_95": float(np.quantile(draws, 0.05)),
        "two_sided_ci_95": [
            float(np.quantile(draws, 0.025)),
            float(np.quantile(draws, 0.975)),
        ],
        "block_values": values,
    }


def _aggregate(
    block_rows: list[dict[str, Any]], block_ids: tuple[str, ...]
) -> tuple[dict[str, Any], dict[str, Any]]:
    indices = _bootstrap_indices(len(block_ids))
    fields = [
        field
        for field in block_rows[0]
        if field not in {"block_id", "program"}
    ]
    aggregates: dict[str, Any] = {}
    for program in PROGRAM_ARMS:
        program_rows = [row for row in block_rows if row["program"] == program]
        if [row["block_id"] for row in program_rows] != list(block_ids):
            raise RuntimeError(f"block order changed for {program}")
        aggregates[program] = {}
        for field in fields:
            values = [row[field] for row in program_rows]
            if all(value is not None for value in values):
                aggregates[program][field] = _bootstrap(
                    [float(value) for value in values], indices
                )
            else:
                finite = [float(value) for value in values if value is not None]
                aggregates[program][field] = {
                    "estimate": statistics.fmean(finite) if finite else None,
                    "one_sided_lower_95": None,
                    "two_sided_ci_95": None,
                    "defined_blocks": len(finite),
                }

    paired: dict[str, Any] = {}
    candidate_rows = {
        row["block_id"]: row
        for row in block_rows
        if row["program"] == "candidate"
    }
    for comparator in (
        "probability_reference",
        "sign_only_control",
        "wrong_sign_control",
        "adjacent_support_control",
    ):
        comparator_rows = {
            row["block_id"]: row
            for row in block_rows
            if row["program"] == comparator
        }
        paired[comparator] = {}
        for field in fields:
            values = [
                candidate_rows[block][field] - comparator_rows[block][field]
                for block in block_ids
                if candidate_rows[block][field] is not None
                and comparator_rows[block][field] is not None
            ]
            if len(values) == len(block_ids):
                paired[comparator][field] = _bootstrap(values, indices)
                paired[comparator][field]["positive_blocks"] = sum(
                    value > 0 for value in values
                )
            else:
                paired[comparator][field] = {
                    "estimate": statistics.fmean(values) if values else None,
                    "one_sided_lower_95": None,
                    "two_sided_ci_95": None,
                    "defined_blocks": len(values),
                }
    return aggregates, paired


def _scientific_endpoint(
    protocol: dict[str, Any], aggregates: dict[str, Any], paired: dict[str, Any]
) -> tuple[str, dict[str, bool]]:
    if protocol["phase"] == "development":
        return "DEVELOPMENT_COMPLETE", {}
    gates = protocol["primary_gates"]
    candidate = aggregates["candidate"]

    def absolute(field: str, gate: dict[str, float]) -> bool:
        result = candidate[field]
        return (
            result["estimate"] >= gate["minimum_point_estimate"]
            and result["one_sided_lower_95"] > gate["minimum_one_sided_lower"]
        )

    def contrast(comparator: str, field: str, gate: dict[str, float]) -> bool:
        result = paired[comparator][field]
        return (
            result["estimate"] >= gate["minimum_point_improvement"]
            and result["one_sided_lower_95"] > gate["minimum_one_sided_lower"]
        )

    passed = {
        "direct_fisher_absolute": absolute(
            "direct_fisher_recovery", gates["direct_fisher_absolute"]
        ),
        "direct_kl_absolute": absolute(
            "direct_kl_recovery", gates["direct_kl_absolute"]
        ),
        "suffix_fisher_absolute": absolute(
            "suffix_fisher_recovery", gates["suffix_fisher_absolute"]
        ),
        "probability_support_advantage": contrast(
            "probability_reference",
            "direct_fisher_recovery",
            gates["probability_support_advantage"],
        ),
        "wrong_sign_advantage": contrast(
            "wrong_sign_control",
            "direct_fisher_recovery",
            gates["wrong_sign_advantage"],
        ),
        "relative_magnitude_advantage": contrast(
            "sign_only_control",
            "direct_fisher_recovery",
            gates["relative_magnitude_advantage"],
        ),
        "adjacent_support_advantage": contrast(
            "adjacent_support_control",
            "direct_fisher_recovery",
            gates["adjacent_support_advantage"],
        ),
    }
    if all(passed.values()):
        endpoint = "L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS"
    elif not passed["direct_fisher_absolute"] or not passed["direct_kl_absolute"]:
        endpoint = "SPARSE_TOKEN_BASIS_REJECTED"
    elif not passed["suffix_fisher_absolute"]:
        endpoint = "LOCAL_ONLY_NO_PROPAGATION"
    elif not passed["probability_support_advantage"]:
        endpoint = "NO_SUPPORT_ADVANTAGE"
    elif not passed["adjacent_support_advantage"]:
        endpoint = "ADJACENT_SUPPORT_CONTROL_FAIL"
    elif not passed["wrong_sign_advantage"]:
        endpoint = "DIRECTIONAL_CONTROL_FAIL"
    elif not passed["relative_magnitude_advantage"]:
        endpoint = "MAGNITUDE_UNRESOLVED"
    else:
        endpoint = "L10_SPARSE_EDGE_CAUSAL_COMPRESSION_PASS"
    return endpoint, passed


def run(
    *,
    protocol_path: Path,
    corpus_path: Path,
    prior_result_dir: Path,
    prior_checkpoint_dir: Path,
    raw_corpus_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if output_dir.exists():
        raise RuntimeError(f"fresh-only run refuses existing output: {output_dir}")
    started = time.monotonic()
    _validate_commit(analysis_source_commit)
    source_hashes = _executed_source_hashes(analysis_source_commit)
    protocol, corpus, corpus_blocks, prior_hashes = _validate_protocol(
        protocol_path, corpus_path, prior_result_dir, raw_corpus_path
    )
    model_asset_hashes = _validate_model_assets(cache_dir, protocol)
    output_dir.mkdir(parents=True)
    input_hashes = {
        "protocol": _sha256(protocol_path),
        "corpus": _sha256(corpus_path),
        "raw_corpus": _sha256(raw_corpus_path),
        **source_hashes,
        **{
            f"model_asset/{name}": value
            for name, value in model_asset_hashes.items()
        },
        **{f"prior/{name}": value for name, value in prior_hashes.items()},
    }
    analysis_fingerprint = _fingerprint(
        {
            "analysis_name": protocol["analysis_name"],
            "analysis_source_commit": analysis_source_commit,
            "input_hashes": input_hashes,
        }
    )
    _atomic_json(
        output_dir / "config.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": protocol["analysis_name"],
            "analysis_fingerprint": analysis_fingerprint,
            "analysis_source_commit": analysis_source_commit,
            "input_sha256": input_hashes,
            "protocol": protocol,
        },
    )

    model = _load_model(cache_dir, local_files_only, torch.float32)
    unembedding = model.lm_head.weight.detach().double()
    requested = tuple(str(value) for value in protocol["corpus"]["analysis_blocks"])
    source_mode = str(protocol["source_mode"])
    expected_checkpoint_hashes: dict[str, str] | None = None
    if source_mode == "archived":
        prior_manifest = _read_json(prior_result_dir / "fresh_evaluation/manifest.json")
        expected_checkpoint_hashes = prior_manifest.get("checkpoint_sha256")
        if not isinstance(expected_checkpoint_hashes, dict) or not expected_checkpoint_hashes:
            raise RuntimeError("prior manifest has no checkpoint hash map")
    acquisition_rows: list[dict[str, Any]] = []
    prepared: dict[str, tuple[torch.Tensor, dict[int, list[dict[str, Any]]]]] = {}
    for block_id in requested:
        token_ids = [int(value) for value in corpus_blocks[block_id]["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        baseline, components, runtime = _baseline_and_components(
            model=model,
            input_ids=input_ids,
            token_ids=token_ids,
            block_id=block_id,
            source_mode=source_mode,
            prior_checkpoint_dir=prior_checkpoint_dir,
            expected_checkpoint_hashes=expected_checkpoint_hashes,
            checkpoint_path=output_dir
            / "checkpoints"
            / "acquisition"
            / f"{block_id}.pt",
        )
        prepared[block_id] = (baseline, components)
        acquisition_rows.append(
            {"call_type": "baseline_and_components", "block_id": block_id, **runtime}
        )
    analysis_blocks = requested
    _atomic_json(
        output_dir / "analysis_block_selection.json",
        {
            "analysis_blocks": list(analysis_blocks),
            "source_mode": source_mode,
            "scientific_metrics_seen_during_selection": False,
        },
    )

    case_rows: list[dict[str, Any]] = []
    basis_audits: list[dict[str, Any]] = []
    identity_audits: list[dict[str, Any]] = []
    for block_index, block_id in enumerate(analysis_blocks):
        token_ids = [int(value) for value in corpus_blocks[block_id]["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        baseline, components = prepared[block_id]
        for query in QUERY_POSITIONS:
            records = components[query]
            cases, basis_audit = _prepare_query_cases(
                baseline=baseline,
                records=records,
                query=query,
                unembedding=unembedding,
            )
            basis_audits.append(
                {"block_id": block_id, "query_position": query, **basis_audit}
            )
            rows, identity, runtime = _run_query_interventions(
                model=model,
                input_ids=input_ids,
                token_ids=token_ids,
                block_id=block_id,
                baseline=baseline,
                query=query,
                cases=cases,
                unembedding=unembedding,
                checkpoint_path=output_dir
                / "checkpoints"
                / "interventions"
                / f"{block_id}_q{query}.pt",
            )
            for row in rows:
                row["block_id"] = block_id
                row["layer"] = TARGET_LAYER
            case_rows.extend(rows)
            identity_audits.append(
                {"block_id": block_id, "query_position": query, **identity}
            )
            acquisition_rows.append(
                {
                    "call_type": "finite_replacement",
                    "block_id": block_id,
                    "query_position": query,
                    **runtime,
                }
            )
        _atomic_json(
            output_dir / "evaluation_progress.json",
            {
                "completed_blocks": block_index + 1,
                "case_rows": len(case_rows),
            },
        )
    expected_rows = len(analysis_blocks) * len(QUERY_POSITIONS) * N_HEADS * len(
        EDGE_KINDS
    ) * len(PROGRAM_ARMS)
    if len(case_rows) != expected_rows:
        raise RuntimeError(f"case row count changed: {len(case_rows)} != {expected_rows}")
    block_rows = _block_metrics(case_rows, analysis_blocks)
    aggregates, paired = _aggregate(block_rows, analysis_blocks)
    endpoint, gate_results = _scientific_endpoint(protocol, aggregates, paired)

    validity = {
        "maximum_basis_condition": max(
            row["maximum_basis_condition"] for row in basis_audits
        ),
        "maximum_q_orthogonality_error": max(
            row["maximum_q_orthogonality_error"] for row in basis_audits
        ),
        "maximum_selected_value_relative_error": max(
            row["maximum_selected_value_relative_error"] for row in basis_audits
        ),
        "maximum_projection_idempotence_relative_error": max(
            row["maximum_projection_idempotence_relative_error"]
            for row in basis_audits
        ),
        "maximum_control_norm_relative_error": max(
            row["maximum_control_norm_relative_error"] for row in basis_audits
        ),
        "maximum_control_profile_error": max(
            row["maximum_control_profile_error"] for row in basis_audits
        ),
        "minimum_control_selected_sign_agreement": min(
            row["minimum_control_selected_sign_agreement"] for row in basis_audits
        ),
        "maximum_realized_shift_absolute_error": max(
            row["maximum_realized_shift_absolute_error"] for row in identity_audits
        ),
        "maximum_realized_shift_relative_l2_error": max(
            row["maximum_realized_shift_relative_l2_error"]
            for row in identity_audits
        ),
        "maximum_same_batch_natural_absolute_error": max(
            row["maximum_same_batch_natural_absolute_error"]
            for row in identity_audits
        ),
        "maximum_same_batch_natural_relative_l2_error": max(
            row["maximum_same_batch_natural_relative_l2_error"]
            for row in identity_audits
        ),
        "maximum_natural_hidden_absolute_error": max(
            row["maximum_natural_hidden_absolute_error"] for row in identity_audits
        ),
        "maximum_natural_hidden_relative_l2_error": max(
            row["maximum_natural_hidden_relative_l2_error"]
            for row in identity_audits
        ),
        "minimum_natural_hidden_cosine": min(
            row["minimum_natural_hidden_cosine"] for row in identity_audits
        ),
    }
    primary_acceptance = (
        {"passed": None, "status": "not_evaluated_development"}
        if protocol["phase"] == "development"
        else {"passed": all(gate_results.values()), **gate_results}
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": protocol["analysis_name"],
        "analysis_fingerprint": analysis_fingerprint,
        "phase": protocol["phase"],
        "validity_passed": True,
        "scientific_endpoint": endpoint,
        "primary_acceptance": primary_acceptance,
        "aggregates": aggregates,
        "paired_contrasts": paired,
        "numerical_validity": validity,
        "counts": {
            "independent_blocks": len(analysis_blocks),
            "tokens": len(analysis_blocks) * MAX_SEQ_LEN,
            "edge_cases": len(analysis_blocks)
            * len(QUERY_POSITIONS)
            * N_HEADS
            * len(EDGE_KINDS),
            "program_case_rows": len(case_rows),
            "finite_forward_chunks": sum(
                int(row.get("chunks", 0))
                for row in acquisition_rows
                if row["call_type"] == "finite_replacement"
            ),
        },
        "claim_boundary": protocol["claim_boundary"],
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device_name": torch.cuda.get_device_name(0),
            "maximum_peak_allocated_bytes": max(
                int(row["cuda_peak_allocated_bytes"]) for row in acquisition_rows
            ),
        },
        "software": {
            package: importlib.metadata.version(package)
            for package in ("torch", "transformers", "numpy")
        },
    }
    _atomic_csv(output_dir / "case_metrics.csv", case_rows)
    _atomic_csv(output_dir / "block_metrics.csv", block_rows)
    _atomic_csv(output_dir / "basis_audit.csv", basis_audits)
    _atomic_csv(output_dir / "intervention_identity_audit.csv", identity_audits)
    _atomic_csv(output_dir / "acquisition.csv", acquisition_rows)
    _atomic_json(output_dir / "summary.json", summary)
    output_names = (
        "config.json",
        "analysis_block_selection.json",
        "evaluation_progress.json",
        "case_metrics.csv",
        "block_metrics.csv",
        "basis_audit.csv",
        "intervention_identity_audit.csv",
        "acquisition.csv",
        "summary.json",
    )
    checkpoints = sorted((output_dir / "checkpoints").rglob("*.pt"))
    expected_checkpoint_paths = {
        f"checkpoints/interventions/{block_id}_q{query}.pt"
        for block_id in analysis_blocks
        for query in QUERY_POSITIONS
    }
    if source_mode == "acquire":
        expected_checkpoint_paths.update(
            f"checkpoints/acquisition/{block_id}.pt" for block_id in analysis_blocks
        )
    observed_checkpoint_paths = {
        str(path.relative_to(output_dir)) for path in checkpoints
    }
    if observed_checkpoint_paths != expected_checkpoint_paths:
        raise RuntimeError(
            "raw checkpoint inventory changed: "
            f"missing={sorted(expected_checkpoint_paths - observed_checkpoint_paths)}, "
            f"extra={sorted(observed_checkpoint_paths - expected_checkpoint_paths)}"
        )
    _atomic_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": protocol["analysis_name"],
            "analysis_fingerprint": analysis_fingerprint,
            "scientific_endpoint": endpoint,
            "input_sha256": input_hashes,
            "outputs_sha256": {
                name: _sha256(output_dir / name) for name in output_names
            },
            "checkpoint_sha256": {
                str(path.relative_to(output_dir)): _sha256(path)
                for path in checkpoints
            },
            "raw_activation_outputs_written": len(checkpoints),
        },
    )
    return summary


def _write_failure_artifact(
    *,
    output_dir: Path,
    endpoint: str,
    error: RuntimeError,
    analysis_source_commit: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_path = output_dir / "failure.json"
    _atomic_json(
        failure_path,
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_source_commit": analysis_source_commit,
            "validity_passed": False if endpoint == "VALIDITY_FAILURE" else None,
            "scientific_endpoint": endpoint,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "scientific_metrics_written": False,
        },
    )
    checkpoints = sorted((output_dir / "checkpoints").rglob("*.pt"))
    top_level_outputs = sorted(
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "partial_manifest.json"
    )
    _atomic_json(
        output_dir / "partial_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_source_commit": analysis_source_commit,
            "scientific_endpoint": endpoint,
            "outputs_sha256": {
                path.name: _sha256(path) for path in top_level_outputs
            },
            "checkpoint_sha256": {
                str(path.relative_to(output_dir)): _sha256(path)
                for path in checkpoints
            },
            "raw_activation_outputs_written": len(checkpoints),
            "complete": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--prior-result-dir", type=Path, required=True)
    parser.add_argument("--prior-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--raw-corpus", type=Path, required=True)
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
            prior_result_dir=args.prior_result_dir,
            prior_checkpoint_dir=args.prior_checkpoint_dir,
            raw_corpus_path=args.raw_corpus,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            analysis_source_commit=args.analysis_source_commit,
        )
    except BasisValidityFailure as error:
        if not output_preexisted:
            _write_failure_artifact(
                output_dir=args.output_dir,
                endpoint="VALIDITY_FAILURE",
                error=error,
                analysis_source_commit=args.analysis_source_commit,
            )
        raise
    except (TechnicalGpuFailure, RuntimeError) as error:
        if not output_preexisted:
            _write_failure_artifact(
                output_dir=args.output_dir,
                endpoint="TECHNICALLY_INCOMPLETE",
                error=error,
                analysis_source_commit=args.analysis_source_commit,
            )
        raise
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
