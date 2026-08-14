"""Fresh GPT-2 layer-10 edge support/sign Pareto experiment.

The program, corpus, aggregation, and gates are committed before this module
acquires any target derivative.  It evaluates two validation-selected scalar
DLA weights on 32 fresh WikiText blocks and writes one terminal endpoint for
this scalar-readout branch.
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

from ovprobe.gpt2_jacobian_gpu_experiment import (
    MODEL_ID,
    MODEL_REVISION,
    _capture_components,
    _require_identity,
    _tensor_identity_metrics,
)
from ovprobe.gpt2_ov import edge_writes_for_head, head_results_from_c_proj_input
from ovprobe.gpt2_ov_symbolic_readout_gpu_experiment import (
    _centered_dla,
    _load_model,
    _probability_and_centered,
    _run_direct_jvp,
    _tensor_metrics,
)


ANALYSIS_NAME = "gpt2-l10-edge-support-sign-pareto-v1"
SCHEMA_VERSION = 1
PROTOCOL_SHA256 = "21789d3f1f0b2d8753466afca1d27ae9abcdf501c73fef5861dd4e9280d60553"
TARGET_LAYER = 10
QUERY_POSITIONS = (31, 47)
MAX_SEQ_LEN = 64
D_MODEL = 768
N_HEADS = 12
COMPONENT_KINDS = (
    "whole_head",
    "max_attention_edge",
    "max_edge_norm_edge",
)
EDGE_KINDS = ("max_attention_edge", "max_edge_norm_edge")
N_COMPONENTS_PER_SITE = N_HEADS * len(COMPONENT_KINDS)
PRIMARY_BLOCKS = tuple(f"fresh_{index:02d}" for index in range(32))
RESERVE_BLOCKS = tuple(f"fresh_{index:02d}" for index in range(32, 40))
FROZEN_BETAS = {
    "whole_head": 0.0,
    "max_attention_edge": 0.5,
    "max_edge_norm_edge": 1.0,
}
PROBABILITY_BETA = 0.0
DLA_WEIGHTED_BETA = 2.0
TAU = 1e-12
TOP_K = 20
TOP_K_LARGE = 100
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 20_260_814
PROGRAMS = (
    "candidate",
    "probability_reference",
    "wrong_head_sign_control",
    "dla_weighted_beta2",
    "whole_head_beta0",
)
OPTIONAL_DESCRIPTIVE_FIELDS = {
    "positive_sign_correct_fisher_fraction",
    "negative_sign_correct_fisher_fraction",
}


class _NonRetryableValidityFailure(RuntimeError):
    """An artifact or mathematical invariant failed; never replace the block."""


class _RetryableGpuAcquisitionFailure(RuntimeError):
    """A narrowly classified CUDA-runtime failure eligible for an identical retry."""


def _raise_classified_gpu_runtime(error: RuntimeError) -> None:
    message = str(error).lower()
    markers = (
        "cuda error",
        "cuda out of memory",
        "cublas",
        "cudnn",
        "cusolver",
        "cusparse",
        "nccl",
    )
    if isinstance(error, torch.cuda.OutOfMemoryError) or any(
        marker in message for marker in markers
    ):
        raise _RetryableGpuAcquisitionFailure(str(error)) from error
    raise error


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
        raise RuntimeError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    seen = set(fieldnames)
    for row in rows[1:]:
        for field in row:
            if field not in seen:
                fieldnames.append(field)
                seen.add(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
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
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _input_ids_hash(input_ids: torch.Tensor) -> str:
    return hashlib.sha256(input_ids.detach().cpu().numpy().tobytes()).hexdigest()


def _token_ids_hash(token_ids: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(token_ids)}q", *token_ids)).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(struct.pack(f"<{value.ndim}q", *value.shape))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _require_component_identity(label: str, metrics: dict[str, float]) -> None:
    try:
        _require_identity(label, metrics)
    except RuntimeError as error:
        raise _NonRetryableValidityFailure(str(error)) from error


def _validate_selection_fingerprint(corpus: dict[str, Any]) -> None:
    expected = corpus.get("selection_fingerprint")
    payload = {key: value for key, value in corpus.items() if key != "selection_fingerprint"}
    if expected != _fingerprint(payload):
        raise RuntimeError("fresh corpus selection fingerprint changed")


def _validate_frozen_inputs(
    *,
    protocol_path: Path,
    corpus_path: Path,
    archived_prior_dir: Path,
    raw_corpus_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any]]:
    if _sha256(protocol_path) != PROTOCOL_SHA256:
        raise RuntimeError("machine-readable preregistration hash changed")
    protocol = _read_json(protocol_path)
    corpus = _read_json(corpus_path)
    if (
        protocol.get("schema_version") != SCHEMA_VERSION
        or protocol.get("analysis_name") != ANALYSIS_NAME
        or protocol.get("model", {}).get("id") != MODEL_ID
        or protocol.get("model", {}).get("revision") != MODEL_REVISION
        or int(protocol.get("model", {}).get("layer", -1)) != TARGET_LAYER
        or tuple(protocol.get("model", {}).get("queries", ())) != QUERY_POSITIONS
        or protocol.get("components", {}).get("candidate")
        != {kind: FROZEN_BETAS[kind] for kind in EDGE_KINDS}
        or float(
            protocol.get("components", {}).get(
                "descriptive_dla_weighted_beta", -1.0
            )
        )
        != DLA_WEIGHTED_BETA
        or float(protocol.get("program", {}).get("tau", -1.0)) != TAU
        or int(protocol.get("bootstrap", {}).get("draws", -1)) != BOOTSTRAP_DRAWS
        or int(protocol.get("bootstrap", {}).get("seed", -1)) != BOOTSTRAP_SEED
        or int(
            protocol.get("technical_policy", {}).get(
                "maximum_identical_attempts_per_gpu_call", -1
            )
        )
        != 3
        or protocol.get("wrong_head_control", {}).get("direction_source")
        != "centered DLA of head (h+1) mod 12"
    ):
        raise RuntimeError("machine-readable preregistration changed")
    if _sha256(corpus_path) != protocol["corpus"]["manifest_sha256"]:
        raise RuntimeError("fresh corpus manifest hash changed")
    _validate_selection_fingerprint(corpus)
    if (
        corpus.get("protocol_name") != ANALYSIS_NAME
        or corpus.get("model_id") != MODEL_ID
        or corpus.get("model_revision") != MODEL_REVISION
        or corpus.get("dataset", {}).get("source_file_sha256")
        != _sha256(raw_corpus_path)
    ):
        raise RuntimeError("fresh corpus source join changed")
    blocks = corpus.get("blocks", [])
    primary = [block for block in blocks if block.get("role") == "primary"]
    reserves = [
        block for block in blocks if block.get("role") == "technical_reserve"
    ]
    if (
        tuple(block.get("block_id") for block in primary) != PRIMARY_BLOCKS
        or tuple(block.get("block_id") for block in reserves) != RESERVE_BLOCKS
    ):
        raise RuntimeError("fresh block roles or order changed")
    token_hashes: set[str] = set()
    document_hashes: set[str] = set()
    for block in blocks:
        token_ids = [int(token) for token in block.get("token_ids", [])]
        if (
            len(token_ids) != MAX_SEQ_LEN
            or any(token < 0 or token >= 50_257 for token in token_ids)
            or block.get("token_ids_sha256") != _token_ids_hash(token_ids)
        ):
            raise RuntimeError(f"invalid fresh token window: {block.get('block_id')}")
        token_hashes.add(str(block["token_ids_sha256"]))
        document_hashes.add(str(block["document_heading_sha256"]))
    if len(token_hashes) != 40 or len(document_hashes) != 40:
        raise RuntimeError("fresh block uniqueness gate failed")

    validation_hashes: dict[str, str] = {}
    for name, expected in protocol["frozen_prior_inputs"].items():
        path = archived_prior_dir / name
        observed = _sha256(path)
        if observed != expected:
            raise RuntimeError(f"archived validation input changed: {path}")
        validation_hashes[name] = observed
    validation_audit = _audit_frozen_validation(
        archived_prior_dir / "synthesis" / "formula_validation_cases.csv"
    )
    return protocol, corpus, validation_hashes, validation_audit


def _audit_frozen_validation(path: Path) -> dict[str, Any]:
    grouped: dict[tuple[str, float, str], list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["layer"]) != TARGET_LAYER or float(row["gamma"]) != 0.0:
                continue
            key = (str(row["component_kind"]), float(row["beta"]), str(row["block_id"]))
            grouped[key].append(float(row["top20_fisher_capture"]))
    scores: dict[str, dict[str, float]] = {}
    for kind in COMPONENT_KINDS:
        beta_scores: dict[str, float] = {}
        betas = sorted({key[1] for key in grouped if key[0] == kind})
        for beta in betas:
            block_medians = [
                statistics.median(values)
                for (candidate_kind, candidate_beta, _), values in grouped.items()
                if candidate_kind == kind and candidate_beta == beta
            ]
            if len(block_medians) != 4:
                raise RuntimeError("archived validation block count changed")
            beta_scores[str(beta)] = statistics.fmean(block_medians)
        scores[kind] = beta_scores
        selected = max(beta_scores, key=beta_scores.get)
        if float(selected) != FROZEN_BETAS[kind]:
            raise RuntimeError(f"frozen beta no longer matches validation for {kind}")
    return {
        "aggregation": "median cases within each of four validation blocks, then equal block mean",
        "layer": TARGET_LAYER,
        "gamma": 0.0,
        "scores": scores,
        "selected_betas": FROZEN_BETAS,
    }


def _capture_layer10_components(
    model: nn.Module, input_ids: torch.Tensor, block_id: str
) -> dict[int, list[dict[str, Any]]]:
    captured, patterns = _capture_components(model, input_ids, (TARGET_LAYER,))
    block = model.transformer.h[TARGET_LAYER]
    tensors = captured[TARGET_LAYER]
    _require_component_identity(
        f"{block_id} layer {TARGET_LAYER} resid_mid",
        _tensor_identity_metrics(
            tensors["resid_mid"], tensors["resid_pre"] + tensors["c_proj_output"]
        ),
    )
    head_results = head_results_from_c_proj_input(
        tensors["c_proj_input"], block.attn.c_proj.weight.detach(), N_HEADS
    )
    _require_component_identity(
        f"{block_id} layer {TARGET_LAYER} head sum",
        _tensor_identity_metrics(
            tensors["c_proj_output"],
            head_results.sum(dim=2) + block.attn.c_proj.bias.detach(),
        ),
    )
    _, _, value_projection = tensors["qkv"].split(D_MODEL, dim=-1)
    head_dim = D_MODEL // N_HEADS
    values = value_projection.reshape(1, MAX_SEQ_LEN, N_HEADS, head_dim)
    output_weights = block.attn.c_proj.weight.detach().reshape(
        N_HEADS, head_dim, D_MODEL
    )
    result: dict[int, list[dict[str, Any]]] = {}
    for query in QUERY_POSITIONS:
        records: list[dict[str, Any]] = []
        for head in range(N_HEADS):
            edges = edge_writes_for_head(
                patterns[TARGET_LAYER][:, head],
                values[:, :, head],
                output_weights[head],
            )
            _require_component_identity(
                f"{block_id} layer {TARGET_LAYER} head {head} edges",
                _tensor_identity_metrics(edges.sum(dim=2), head_results[:, :, head]),
            )
            attention = patterns[TARGET_LAYER][0, head, query, : query + 1]
            query_edges = edges[0, query, : query + 1]
            max_attention_source = int(torch.argmax(attention))
            max_norm_source = int(
                torch.argmax(torch.linalg.vector_norm(query_edges, dim=1))
            )
            specifications = (
                ("whole_head", None, head_results[0, query, head], None),
                (
                    "max_attention_edge",
                    max_attention_source,
                    query_edges[max_attention_source],
                    float(attention[max_attention_source]),
                ),
                (
                    "max_edge_norm_edge",
                    max_norm_source,
                    query_edges[max_norm_source],
                    float(attention[max_norm_source]),
                ),
            )
            for kind, source_position, vector, attention_probability in specifications:
                vector = vector.detach().float().cpu()
                norm = torch.linalg.vector_norm(vector)
                if not bool(torch.isfinite(norm)) or float(norm) == 0.0:
                    raise _NonRetryableValidityFailure(
                        f"zero/nonfinite component {block_id}/{query}/{head}/{kind}"
                    )
                records.append(
                    {
                        "block_id": block_id,
                        "layer": TARGET_LAYER,
                        "query_position": query,
                        "head": head,
                        "component_kind": kind,
                        "source_position": source_position,
                        "source_token_id": (
                            None
                            if source_position is None
                            else int(input_ids[0, source_position])
                        ),
                        "attention_probability": attention_probability,
                        "component_l2_norm": float(norm),
                        "tensor": vector,
                    }
                )
        expected = [
            (head, kind) for head in range(N_HEADS) for kind in COMPONENT_KINDS
        ]
        observed = [
            (int(record["head"]), str(record["component_kind"]))
            for record in records
        ]
        if observed != expected:
            raise _NonRetryableValidityFailure(
                f"component order changed for {block_id}/q{query}"
            )
        result[query] = records
    return result


def _validate_component_records(
    records: list[dict[str, Any]], *, block_id: str, query: int, token_ids: list[int]
) -> torch.Tensor:
    expected = [(head, kind) for head in range(N_HEADS) for kind in COMPONENT_KINDS]
    observed = [
        (int(record.get("head", -1)), str(record.get("component_kind")))
        for record in records
    ]
    if observed != expected:
        raise _NonRetryableValidityFailure(
            f"invalid component order for {block_id}/q{query}"
        )
    for record in records:
        vector = record.get("tensor")
        source = record.get("source_position")
        if (
            record.get("block_id") != block_id
            or int(record.get("layer", -1)) != TARGET_LAYER
            or int(record.get("query_position", -1)) != query
            or not torch.is_tensor(vector)
            or vector.shape != (D_MODEL,)
            or vector.dtype != torch.float32
            or not bool(torch.isfinite(vector).all())
        ):
            raise _NonRetryableValidityFailure(
                f"invalid component record for {block_id}/q{query}"
            )
        if record["component_kind"] == "whole_head":
            if source is not None or record.get("source_token_id") is not None:
                raise _NonRetryableValidityFailure(
                    "whole-head record has a source token"
                )
        elif (
            not isinstance(source, int)
            or not 0 <= source <= query
            or int(record.get("source_token_id", -1)) != token_ids[source]
        ):
            raise _NonRetryableValidityFailure(
                "edge source-token identity changed"
            )
    vectors = torch.stack([record["tensor"] for record in records])
    if vectors.shape != (N_COMPONENTS_PER_SITE, D_MODEL):
        raise _NonRetryableValidityFailure("component matrix shape changed")
    return vectors


def _baseline_path(output_dir: Path, block_id: str) -> Path:
    return output_dir / "checkpoints" / "baselines" / f"{block_id}.pt"


def _component_path(output_dir: Path, block_id: str) -> Path:
    return output_dir / "checkpoints" / "components" / f"{block_id}.pt"


def _jvp_path(output_dir: Path, block_id: str, query: int) -> Path:
    return output_dir / "checkpoints" / "jvp" / f"jvp_{block_id}_q{query}.pt"


def _acquire_baseline(
    *,
    path: Path,
    model: nn.Module,
    input_ids: torch.Tensor,
    block_id: str,
    analysis_fingerprint: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    call_id = f"l10_edge_baseline_{block_id}"
    ids_hash = _input_ids_hash(input_ids)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("input_ids_sha256") != ids_hash
        ):
            raise _NonRetryableValidityFailure(
                f"baseline checkpoint identity mismatch: {path}"
            )
        sequence = payload["sequence"]
        runtime = {**payload["runtime"], "reused": True}
    else:
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            with torch.no_grad():
                sequence = (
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
            torch.cuda.synchronize()
        except RuntimeError as error:
            _raise_classified_gpu_runtime(error)
        runtime = {
            "seconds": time.monotonic() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "reused": False,
        }
        _atomic_torch(
            path,
            {
                "schema_version": SCHEMA_VERSION,
                "call_id": call_id,
                "analysis_fingerprint": analysis_fingerprint,
                "input_ids_sha256": ids_hash,
                "sequence": sequence,
                "runtime": {key: value for key, value in runtime.items() if key != "reused"},
            },
        )
    if (
        sequence.shape != (MAX_SEQ_LEN, D_MODEL)
        or sequence.dtype != torch.float32
        or not bool(torch.isfinite(sequence).all())
    ):
        raise _NonRetryableValidityFailure(f"invalid baseline checkpoint: {path}")
    return sequence, runtime


def _acquire_components(
    *,
    path: Path,
    model: nn.Module,
    input_ids: torch.Tensor,
    token_ids: list[int],
    block_id: str,
    analysis_fingerprint: str,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    call_id = f"l10_edge_components_{block_id}"
    ids_hash = _input_ids_hash(input_ids)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("input_ids_sha256") != ids_hash
        ):
            raise _NonRetryableValidityFailure(
                f"component checkpoint identity mismatch: {path}"
            )
        records = payload["components"]
        runtime = {**payload["runtime"], "reused": True}
    else:
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            records = _capture_layer10_components(model, input_ids, block_id)
            torch.cuda.synchronize()
        except _NonRetryableValidityFailure:
            raise
        except RuntimeError as error:
            _raise_classified_gpu_runtime(error)
        runtime = {
            "seconds": time.monotonic() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "reused": False,
        }
        _atomic_torch(
            path,
            {
                "schema_version": SCHEMA_VERSION,
                "call_id": call_id,
                "analysis_fingerprint": analysis_fingerprint,
                "input_ids_sha256": ids_hash,
                "components": records,
                "runtime": {key: value for key, value in runtime.items() if key != "reused"},
            },
        )
    for query in QUERY_POSITIONS:
        _validate_component_records(
            records[query], block_id=block_id, query=query, token_ids=token_ids
        )
    return records, runtime


def _acquire_jvp(
    *,
    path: Path,
    model: nn.Module,
    input_ids: torch.Tensor,
    vectors: torch.Tensor,
    block_id: str,
    query: int,
    analysis_fingerprint: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    call_id = f"l10_edge_exact_jvp_float64_{block_id}_q{query}"
    ids_hash = _input_ids_hash(input_ids)
    vectors_hash = _tensor_sha256(vectors)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("input_ids_sha256") != ids_hash
            or payload.get("component_indices")
            != list(range(N_COMPONENTS_PER_SITE))
            or payload.get("component_vectors_sha256") != vectors_hash
        ):
            raise _NonRetryableValidityFailure(
                f"JVP checkpoint identity mismatch: {path}"
            )
        central = payload["central_direct"]
        runtime = {**payload["runtime"], "reused": True}
    else:
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            primal, central, positive, corrected_negative = _run_direct_jvp(
                model,
                input_ids,
                layer=TARGET_LAYER,
                query=query,
                vectors=vectors,
            )
            torch.cuda.synchronize()
        except RuntimeError as error:
            _raise_classified_gpu_runtime(error)
        primal_rows = [_tensor_metrics(row, primal[0]) for row in primal]
        sign_rows = [
            _tensor_metrics(left, right)
            for left, right in zip(positive, corrected_negative, strict=True)
        ]
        runtime = {
            "seconds": time.monotonic() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "minimum_primal_cosine": min(row["cosine"] for row in primal_rows),
            "maximum_primal_relative_l2_error": max(
                row["relative_l2_error"] for row in primal_rows
            ),
            "minimum_sign_cosine": min(row["cosine"] for row in sign_rows),
            "maximum_sign_relative_l2_error": max(
                row["relative_l2_error"] for row in sign_rows
            ),
            "reused": False,
        }
        _atomic_torch(
            path,
            {
                "schema_version": SCHEMA_VERSION,
                "call_id": call_id,
                "analysis_fingerprint": analysis_fingerprint,
                "input_ids_sha256": ids_hash,
                "component_indices": list(range(N_COMPONENTS_PER_SITE)),
                "component_vectors_sha256": vectors_hash,
                "precision": "float64",
                "target": "final_ln_f_hidden_at_direct_query_position",
                "central_direct": central,
                "runtime": {key: value for key, value in runtime.items() if key != "reused"},
            },
        )
    if (
        central.shape != (N_COMPONENTS_PER_SITE, D_MODEL)
        or central.dtype != torch.float64
        or not bool(torch.isfinite(central).all())
    ):
        raise _NonRetryableValidityFailure(f"invalid exact JVP checkpoint: {path}")
    return central, runtime


def _score(probabilities: torch.Tensor, dla: torch.Tensor, beta: float) -> torch.Tensor:
    tiny = torch.finfo(torch.float64).tiny
    return torch.log(probabilities.clamp_min(tiny)) + beta * torch.log(
        dla.abs() + TAU
    )


def _case_metrics(
    *,
    contribution: torch.Tensor,
    true_centered: torch.Tensor,
    probabilities: torch.Tensor,
    predicted_centered: torch.Tensor,
    selected: torch.Tensor,
    probability_top20: torch.Tensor,
) -> dict[str, float | None]:
    total = contribution.sum().clamp_min(torch.finfo(torch.float64).tiny)
    top20 = selected[:TOP_K]
    top100 = selected[:TOP_K_LARGE]
    selected_energy = contribution[top20].sum().clamp_min(1e-30)
    true_signs = torch.sign(true_centered[top20])
    predicted_signs = torch.sign(predicted_centered[top20])
    correct = predicted_signs == true_signs
    correct_capture = contribution[top20][correct].sum() / total
    wrong_capture = contribution[top20][~correct].sum() / total
    oracle = torch.topk(contribution, TOP_K_LARGE).values
    oracle20 = oracle[:TOP_K].sum() / total
    sparse = torch.zeros_like(true_centered)
    sparse[top20] = predicted_centered[top20]
    dot = (probabilities * sparse * true_centered).sum()
    left = torch.sqrt((probabilities * sparse.square()).sum())
    right = torch.sqrt((probabilities * true_centered.square()).sum())
    fisher_cosine = dot / (left * right).clamp_min(1e-30)

    def sign_stratum(sign: int) -> float | None:
        mask = true_signs == sign
        energy = contribution[top20][mask].sum()
        if float(energy) == 0.0:
            return None
        return float(contribution[top20][mask & correct].sum() / energy)

    overlap = len(set(top20.tolist()) & set(probability_top20.tolist())) / TOP_K
    return {
        "top20_fisher_capture": float(contribution[top20].sum() / total),
        "top100_fisher_capture": float(contribution[top100].sum() / total),
        "oracle_top20_fisher_capture": float(oracle20),
        "oracle_top20_ratio": float(
            contribution[top20].sum() / total / oracle20.clamp_min(1e-30)
        ),
        "selected_sign_correct_fisher_fraction": float(
            contribution[top20][correct].sum() / selected_energy
        ),
        "correct_sign_absolute_capture": float(correct_capture),
        "wrong_sign_absolute_capture": float(wrong_capture),
        "net_signed_capture": float(correct_capture - wrong_capture),
        "sparse_fisher_cosine": float(fisher_cosine),
        "positive_sign_correct_fisher_fraction": sign_stratum(1),
        "negative_sign_correct_fisher_fraction": sign_stratum(-1),
        "probability_top20_overlap": float(overlap),
    }


def _bootstrap_indices(block_count: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(
        0,
        block_count,
        size=(BOOTSTRAP_DRAWS, block_count),
        endpoint=False,
    )


def _bootstrap(
    values: list[float],
    block_ids: tuple[str, ...],
    indices: np.ndarray,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if (
        len(block_ids) != len(PRIMARY_BLOCKS)
        or array.shape != (len(block_ids),)
        or not np.isfinite(array).all()
        or indices.shape != (BOOTSTRAP_DRAWS, len(block_ids))
    ):
        raise RuntimeError("block bootstrap requires 32 finite block estimates")
    estimates = array[indices].mean(axis=1)
    return {
        "estimate": float(array.mean()),
        "two_sided_ci_95": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
        "one_sided_lower_95": float(np.quantile(estimates, 0.05)),
        "block_values": dict(zip(block_ids, values, strict=True)),
    }


def _finite_median(
    rows: Iterable[dict[str, Any]], field: str
) -> float | None:
    values = [
        float(row[field])
        for row in rows
        if row.get(field) is not None and math.isfinite(float(row[field]))
    ]
    if not values:
        if field in OPTIONAL_DESCRIPTIVE_FIELDS:
            return None
        raise RuntimeError(f"no finite values for {field}")
    return statistics.median(values)


def _block_program_metrics(
    rows: list[dict[str, Any]], program: str, block_ids: tuple[str, ...]
) -> dict[str, dict[str, float | None]]:
    fields = (
        "top20_fisher_capture",
        "top100_fisher_capture",
        "oracle_top20_ratio",
        "selected_sign_correct_fisher_fraction",
        "correct_sign_absolute_capture",
        "wrong_sign_absolute_capture",
        "net_signed_capture",
        "sparse_fisher_cosine",
        "positive_sign_correct_fisher_fraction",
        "negative_sign_correct_fisher_fraction",
        "probability_top20_overlap",
    )
    result: dict[str, dict[str, float]] = {}
    expected_kinds = ("whole_head",) if program == "whole_head_beta0" else EDGE_KINDS
    for block_id in block_ids:
        block_rows = [
            row
            for row in rows
            if row["program"] == program and row["block_id"] == block_id
        ]
        expected_rows = len(expected_kinds) * len(QUERY_POSITIONS) * N_HEADS
        if len(block_rows) != expected_rows:
            raise RuntimeError(
                f"case count changed for {program}/{block_id}: {len(block_rows)}"
            )
        result[block_id] = {}
        for field in fields:
            kind_medians = [
                _finite_median(
                    [row for row in block_rows if row["component_kind"] == kind],
                    field,
                )
                for kind in expected_kinds
            ]
            finite_kind_medians = [
                value for value in kind_medians if value is not None
            ]
            if not finite_kind_medians:
                if field not in OPTIONAL_DESCRIPTIVE_FIELDS:
                    raise RuntimeError(f"no finite block value for {field}")
                result[block_id][field] = None
            else:
                result[block_id][field] = statistics.fmean(finite_kind_medians)
    return result


def _aggregate_program(
    block_metrics: dict[str, dict[str, float | None]],
    block_ids: tuple[str, ...],
    indices: np.ndarray,
) -> dict[str, Any]:
    fields = tuple(next(iter(block_metrics.values())))
    result: dict[str, Any] = {}
    for field in fields:
        values = [block_metrics[block][field] for block in block_ids]
        if all(value is not None for value in values):
            result[field] = _bootstrap(
                [float(value) for value in values if value is not None],
                block_ids,
                indices,
            )
            result[field]["defined_blocks"] = len(block_ids)
            continue
        if field not in OPTIONAL_DESCRIPTIVE_FIELDS:
            raise RuntimeError(f"required aggregate has missing values: {field}")
        defined = [float(value) for value in values if value is not None]
        result[field] = {
            "estimate": statistics.fmean(defined) if defined else None,
            "two_sided_ci_95": None,
            "one_sided_lower_95": None,
            "block_values": dict(zip(block_ids, values, strict=True)),
            "defined_blocks": len(defined),
            "inference": "descriptive only; undefined strata excluded without bootstrap",
        }
    return result


def _paired(
    left: dict[str, dict[str, float | None]],
    right: dict[str, dict[str, float | None]],
    field: str,
    block_ids: tuple[str, ...],
    indices: np.ndarray,
) -> dict[str, Any]:
    values = [
        float(left[block][field]) - float(right[block][field])
        for block in block_ids
    ]
    result = _bootstrap(values, block_ids, indices)
    result["positive_blocks"] = sum(value > 0 for value in values)
    return result


class _TechnicalCallFailure(RuntimeError):
    """A declared GPU call failed on all identical attempts."""


def _retry_call(
    *,
    call_type: str,
    block_id: str,
    query: int | None,
    attempts: list[dict[str, Any]],
    compute: Any,
) -> Any:
    maximum_attempts = 3
    for attempt in range(1, maximum_attempts + 1):
        try:
            value = compute()
        except _NonRetryableValidityFailure as error:
            attempts.append(
                {
                    "call_type": call_type,
                    "block_id": block_id,
                    "query_position": query,
                    "attempt": attempt,
                    "status": "nonretryable_validity_failure",
                    "error_type": type(error).__name__,
                    "error": str(error)[:1000],
                }
            )
            raise
        except _RetryableGpuAcquisitionFailure as error:
            attempts.append(
                {
                    "call_type": call_type,
                    "block_id": block_id,
                    "query_position": query,
                    "attempt": attempt,
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error)[:1000],
                }
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if attempt == maximum_attempts:
                raise _TechnicalCallFailure(
                    f"{call_type} failed three times for {block_id}/q{query}"
                ) from error
        else:
            attempts.append(
                {
                    "call_type": call_type,
                    "block_id": block_id,
                    "query_position": query,
                    "attempt": attempt,
                    "status": "passed",
                    "error_type": None,
                    "error": None,
                }
            )
            return value
    raise AssertionError("unreachable retry state")


def _jvp_call_passes(
    runtime: dict[str, Any], thresholds: dict[str, float]
) -> bool:
    return bool(
        float(runtime["minimum_primal_cosine"])
        >= float(thresholds["minimum_primal_cosine"])
        and float(runtime["maximum_primal_relative_l2_error"])
        <= float(thresholds["maximum_primal_relative_l2_error"])
        and float(runtime["minimum_sign_cosine"])
        >= float(thresholds["minimum_sign_cosine"])
        and float(runtime["maximum_sign_relative_l2_error"])
        <= float(thresholds["maximum_sign_relative_l2_error"])
    )


def _endpoint(
    *,
    validity_passed: bool,
    support_passed: bool,
    sign_passed: bool,
    net_passed: bool,
    control_passed: bool,
) -> str:
    if not validity_passed:
        return "NONINTERPRETABLE_VALIDITY_FAILURE"
    if support_passed and sign_passed and net_passed and control_passed:
        return "L10_EDGE_PARETO_PASS"
    if support_passed and sign_passed and net_passed and not control_passed:
        return "DIRECTIONAL_CONTROL_FAIL"
    if support_passed and sign_passed:
        return "DIRECTIONAL_SIGNAL_NO_USEFUL_GAIN"
    if sign_passed and not support_passed:
        return "SIGN_ONLY_SUPPORT_COST"
    if support_passed and not sign_passed:
        return "SUPPORT_ONLY_SIGN_FAIL"
    return "SCALAR_DLA_FAMILY_REJECTED"


def run(
    *,
    protocol_path: Path,
    corpus_path: Path,
    archived_prior_dir: Path,
    raw_corpus_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    _validate_commit(analysis_source_commit)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            "fresh-only experiment refuses an existing artifact; interrupted runs "
            "cannot be resumed or granted additional attempts"
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()
    protocol, corpus, validation_hashes, validation_audit = _validate_frozen_inputs(
        protocol_path=protocol_path,
        corpus_path=corpus_path,
        archived_prior_dir=archived_prior_dir,
        raw_corpus_path=raw_corpus_path,
    )
    corpus_blocks = {block["block_id"]: block for block in corpus["blocks"]}
    input_hashes = {
        "protocol.json": _sha256(protocol_path),
        "corpus_manifest.json": _sha256(corpus_path),
        "raw_corpus.parquet": _sha256(raw_corpus_path),
        **{f"archived_prior/{name}": value for name, value in validation_hashes.items()},
    }
    config_payload = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_source_commit": analysis_source_commit,
        "phase": "fresh_confirmatory_evaluation",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "layer": TARGET_LAYER,
        "queries": list(QUERY_POSITIONS),
        "primary_blocks": list(PRIMARY_BLOCKS),
        "technical_reserves": list(RESERVE_BLOCKS),
        "frozen_betas": FROZEN_BETAS,
        "probability_reference_beta": PROBABILITY_BETA,
        "descriptive_dla_weighted_beta": DLA_WEIGHTED_BETA,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "protocol": protocol,
        "validation_audit": validation_audit,
        "input_sha256": input_hashes,
        "leakage_firewall": (
            "Program coefficients, corpus token IDs, aggregation, and gates are bound "
            "by the committed source before any fresh target JVP is acquired."
        ),
    }
    analysis_fingerprint = _fingerprint(config_payload)
    config = {**config_payload, "analysis_fingerprint": analysis_fingerprint}
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    if config_path.exists():
        if _read_json(config_path) != config:
            raise RuntimeError("existing output config does not match frozen protocol")
    else:
        unexpected = [path for path in output_dir.iterdir() if path.name != "config.json"]
        if unexpected:
            raise RuntimeError("refusing to mix a fresh run with an existing artifact")
        _atomic_json(config_path, config)

    acquisition_rows: list[dict[str, Any]] = []
    technical_attempts: list[dict[str, Any]] = []
    technical_rejections: list[dict[str, Any]] = []
    reserve_cursor = 0

    def save_acquisition_progress() -> None:
        _atomic_json(output_dir / "acquisition_progress.json", acquisition_rows)
        _atomic_json(output_dir / "technical_attempts.json", technical_attempts)

    def prepare_one(model: nn.Module, block_id: str) -> bool:
        token_ids = [int(token) for token in corpus_blocks[block_id]["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        try:
            _, baseline_runtime = _retry_call(
                call_type="baseline",
                block_id=block_id,
                query=None,
                attempts=technical_attempts,
                compute=lambda: _acquire_baseline(
                    path=_baseline_path(output_dir, block_id),
                    model=model,
                    input_ids=input_ids,
                    block_id=block_id,
                    analysis_fingerprint=analysis_fingerprint,
                ),
            )
            acquisition_rows.append(
                {"call_type": "baseline", "block_id": block_id, **baseline_runtime}
            )
            _, component_runtime = _retry_call(
                call_type="components",
                block_id=block_id,
                query=None,
                attempts=technical_attempts,
                compute=lambda: _acquire_components(
                    path=_component_path(output_dir, block_id),
                    model=model,
                    input_ids=input_ids,
                    token_ids=token_ids,
                    block_id=block_id,
                    analysis_fingerprint=analysis_fingerprint,
                ),
            )
            acquisition_rows.append(
                {"call_type": "components", "block_id": block_id, **component_runtime}
            )
        except _TechnicalCallFailure as error:
            technical_rejections.append(
                {
                    "block_id": block_id,
                    "stage": "baseline_or_components",
                    "reason": str(error),
                }
            )
            save_acquisition_progress()
            return False
        save_acquisition_progress()
        return True

    def acquire_jvps(model: nn.Module, block_id: str) -> bool:
        token_ids = [int(token) for token in corpus_blocks[block_id]["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        component_payload = torch.load(
            _component_path(output_dir, block_id), map_location="cpu", weights_only=True
        )
        block_runtimes: list[dict[str, Any]] = []
        for query in QUERY_POSITIONS:
            records = component_payload["components"][query]
            vectors = _validate_component_records(
                records, block_id=block_id, query=query, token_ids=token_ids
            )
            try:
                _, runtime = _retry_call(
                    call_type="exact_direct_jvp_float64",
                    block_id=block_id,
                    query=query,
                    attempts=technical_attempts,
                    compute=lambda q=query, v=vectors: _acquire_jvp(
                        path=_jvp_path(output_dir, block_id, q),
                        model=model,
                        input_ids=input_ids,
                        vectors=v,
                        block_id=block_id,
                        query=q,
                        analysis_fingerprint=analysis_fingerprint,
                    ),
                )
            except _TechnicalCallFailure as error:
                technical_rejections.append(
                    {
                        "block_id": block_id,
                        "stage": "exact_direct_jvp_float64",
                        "query_position": query,
                        "reason": str(error),
                    }
                )
                save_acquisition_progress()
                return False
            acquisition_rows.append(
                {
                    "call_type": "exact_direct_jvp_float64",
                    "block_id": block_id,
                    "query_position": query,
                    **runtime,
                }
            )
            block_runtimes.append(runtime)
            if not _jvp_call_passes(runtime, protocol["numerical_gates"]):
                technical_rejections.append(
                    {
                        "block_id": block_id,
                        "stage": "exact_direct_jvp_numerical_gate",
                        "query_position": query,
                        "reason": "block-specific primal/sign numerical gate failed",
                        "runtime": runtime,
                    }
                )
                save_acquisition_progress()
                return False
        save_acquisition_progress()
        return len(block_runtimes) == len(QUERY_POSITIONS)

    prepared: list[str] = []
    model32 = _load_model(cache_dir, local_files_only, torch.float32)
    for block_id in PRIMARY_BLOCKS:
        if prepare_one(model32, block_id):
            prepared.append(block_id)
    while len(prepared) < len(PRIMARY_BLOCKS) and reserve_cursor < len(RESERVE_BLOCKS):
        reserve = RESERVE_BLOCKS[reserve_cursor]
        reserve_cursor += 1
        if prepare_one(model32, reserve):
            prepared.append(reserve)
    del model32
    torch.cuda.empty_cache()

    analysis_block_list: list[str] = []
    pending = list(prepared)
    device_name = ""
    while pending and len(analysis_block_list) < len(PRIMARY_BLOCKS):
        model64_acquisition = _load_model(
            cache_dir, local_files_only, torch.float64
        )
        device_name = torch.cuda.get_device_name(0)
        for block_id in pending:
            if acquire_jvps(model64_acquisition, block_id):
                analysis_block_list.append(block_id)
        del model64_acquisition
        torch.cuda.empty_cache()
        needed = len(PRIMARY_BLOCKS) - len(analysis_block_list)
        if needed <= 0:
            break
        pending = []
        model32_reserve = _load_model(cache_dir, local_files_only, torch.float32)
        while len(pending) < needed and reserve_cursor < len(RESERVE_BLOCKS):
            reserve = RESERVE_BLOCKS[reserve_cursor]
            reserve_cursor += 1
            if prepare_one(model32_reserve, reserve):
                pending.append(reserve)
        del model32_reserve
        torch.cuda.empty_cache()

    analysis_blocks = tuple(analysis_block_list[: len(PRIMARY_BLOCKS)])
    selection = {
        "analysis_blocks": list(analysis_blocks),
        "replaced_primary_blocks": [
            block for block in PRIMARY_BLOCKS if block not in analysis_blocks
        ],
        "technical_reserves_used": [
            block for block in analysis_blocks if block in RESERVE_BLOCKS
        ],
        "technical_rejections": technical_rejections,
        "scientific_metrics_seen_during_selection": False,
    }
    selection_path = output_dir / "analysis_block_selection.json"
    if selection_path.exists() and _read_json(selection_path) != selection:
        raise RuntimeError("completed technical block selection changed on resume")
    _atomic_json(selection_path, selection)
    _atomic_json(output_dir / "technical_attempts.json", technical_attempts)

    if len(analysis_blocks) != len(PRIMARY_BLOCKS):
        if acquisition_rows:
            _atomic_csv(output_dir / "acquisition.csv", acquisition_rows)
        summary = {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "analysis_fingerprint": analysis_fingerprint,
            "phase": "fresh_confirmatory_evaluation",
            "validity_passed": False,
            "scientific_endpoint": "TECHNICALLY_INCOMPLETE",
            "analysis_blocks_obtained": len(analysis_blocks),
            "technical_rejections": technical_rejections,
            "claim_boundary": protocol["claim_boundary"],
            "runtime_seconds": time.monotonic() - started,
            "cuda": {"device_name": device_name},
        }
        _atomic_json(output_dir / "summary.json", summary)
        output_names = [
            "config.json",
            "summary.json",
            "analysis_block_selection.json",
            "technical_attempts.json",
            "acquisition_progress.json",
        ]
        if (output_dir / "acquisition.csv").exists():
            output_names.append("acquisition.csv")
        checkpoints = sorted((output_dir / "checkpoints").rglob("*.pt"))
        _atomic_json(
            output_dir / "manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "analysis_name": ANALYSIS_NAME,
                "analysis_fingerprint": analysis_fingerprint,
                "scientific_endpoint": "TECHNICALLY_INCOMPLETE",
                "input_sha256": input_hashes,
                "outputs_sha256": {
                    name: _sha256(output_dir / name) for name in output_names
                },
                "checkpoint_sha256": {
                    str(path.relative_to(output_dir)): _sha256(path)
                    for path in checkpoints
                },
            },
        )
        return summary

    model64 = _load_model(cache_dir, local_files_only, torch.float64)
    unembedding = model64.lm_head.weight.detach()
    rows: list[dict[str, Any]] = []
    probability_rows: list[dict[str, Any]] = []
    coincident_edges = 0
    edge_pairs = 0
    for block_index, block_id in enumerate(analysis_blocks):
        token_ids = [int(token) for token in corpus_blocks[block_id]["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        baseline_payload = torch.load(
            _baseline_path(output_dir, block_id), map_location="cpu", weights_only=True
        )
        component_payload = torch.load(
            _component_path(output_dir, block_id), map_location="cpu", weights_only=True
        )
        baseline = baseline_payload["sequence"]
        for query in QUERY_POSITIONS:
            records = component_payload["components"][query]
            vectors = _validate_component_records(
                records, block_id=block_id, query=query, token_ids=token_ids
            )
            derivatives, _ = _acquire_jvp(
                path=_jvp_path(output_dir, block_id, query),
                model=model64,
                input_ids=input_ids,
                vectors=vectors,
                block_id=block_id,
                query=query,
                analysis_fingerprint=analysis_fingerprint,
            )
            probabilities, true_centered, contribution = _probability_and_centered(
                baseline[query].to("cuda"), derivatives.to("cuda"), unembedding
            )
            dla = _centered_dla(vectors.to("cuda"), probabilities, unembedding)
            probability_sum_error = float(abs(probabilities.sum() - 1.0))
            probability_flow = probabilities[None, :] * true_centered
            flow_relative_error = float(
                (
                    probability_flow.sum(dim=1).abs()
                    / probability_flow.abs().sum(dim=1).clamp_min(
                        torch.finfo(torch.float64).tiny
                    )
                ).max()
            )
            probability_rows.append(
                {
                    "block_id": block_id,
                    "query_position": query,
                    "probability_sum_error": probability_sum_error,
                    "probability_flow_relative_error": flow_relative_error,
                }
            )
            probability_selected = torch.topk(
                probabilities, TOP_K_LARGE
            ).indices
            probability_top20 = probability_selected[:TOP_K]
            for index, record in enumerate(records):
                head = int(record["head"])
                kind = str(record["component_kind"])
                metadata = {
                    "block_id": block_id,
                    "layer": TARGET_LAYER,
                    "query_position": query,
                    "head": head,
                    "component_kind": kind,
                    "source_position": record.get("source_position"),
                    "source_token_id": record.get("source_token_id"),
                    "attention_probability": record.get("attention_probability"),
                    "component_l2_norm": record["component_l2_norm"],
                }
                if kind == "whole_head":
                    rows.append(
                        {
                            **metadata,
                            "program": "whole_head_beta0",
                            "beta": 0.0,
                            **_case_metrics(
                                contribution=contribution[index],
                                true_centered=true_centered[index],
                                probabilities=probabilities,
                                predicted_centered=dla[index],
                                selected=probability_selected,
                                probability_top20=probability_top20,
                            ),
                        }
                    )
                    continue

                beta = FROZEN_BETAS[kind]
                candidate_selected = torch.topk(
                    _score(probabilities, dla[index], beta), TOP_K_LARGE
                ).indices
                candidate_metrics = _case_metrics(
                    contribution=contribution[index],
                    true_centered=true_centered[index],
                    probabilities=probabilities,
                    predicted_centered=dla[index],
                    selected=candidate_selected,
                    probability_top20=probability_top20,
                )
                rows.append(
                    {
                        **metadata,
                        "program": "candidate",
                        "beta": beta,
                        **candidate_metrics,
                    }
                )
                rows.append(
                    {
                        **metadata,
                        "program": "probability_reference",
                        "beta": 0.0,
                        **_case_metrics(
                            contribution=contribution[index],
                            true_centered=true_centered[index],
                            probabilities=probabilities,
                            predicted_centered=dla[index],
                            selected=probability_selected,
                            probability_top20=probability_top20,
                        ),
                    }
                )
                kind_offset = COMPONENT_KINDS.index(kind)
                wrong_index = ((head + 1) % N_HEADS) * len(COMPONENT_KINDS) + kind_offset
                rows.append(
                    {
                        **metadata,
                        "program": "wrong_head_sign_control",
                        "beta": beta,
                        **_case_metrics(
                            contribution=contribution[index],
                            true_centered=true_centered[index],
                            probabilities=probabilities,
                            predicted_centered=dla[wrong_index],
                            selected=candidate_selected,
                            probability_top20=probability_top20,
                        ),
                    }
                )
                pure_selected = torch.topk(
                    _score(probabilities, dla[index], DLA_WEIGHTED_BETA),
                    TOP_K_LARGE,
                ).indices
                rows.append(
                    {
                        **metadata,
                        "program": "dla_weighted_beta2",
                        "beta": DLA_WEIGHTED_BETA,
                        **_case_metrics(
                            contribution=contribution[index],
                            true_centered=true_centered[index],
                            probabilities=probabilities,
                            predicted_centered=dla[index],
                            selected=pure_selected,
                            probability_top20=probability_top20,
                        ),
                    }
                )

            for head in range(N_HEADS):
                first = records[head * len(COMPONENT_KINDS) + 1]
                second = records[head * len(COMPONENT_KINDS) + 2]
                coincident_edges += int(
                    first["source_position"] == second["source_position"]
                )
                edge_pairs += 1
            del derivatives, true_centered, contribution, dla
        _atomic_json(
            output_dir / "evaluation_progress.json",
            {
                "completed_blocks": block_index + 1,
                "case_metric_rows": len(rows),
                "probability_audits": len(probability_rows),
            },
        )
    device_name = torch.cuda.get_device_name(0)
    del model64
    torch.cuda.empty_cache()

    expected_rows = 4 * (32 * 2 * 24) + (32 * 2 * 12)
    if len(rows) != expected_rows or len(probability_rows) != 32 * 2:
        raise RuntimeError("final metric row count changed")
    case_path = output_dir / "case_metrics.csv"
    probability_path = output_dir / "probability_identity_audit.csv"
    acquisition_path = output_dir / "acquisition.csv"
    _atomic_csv(case_path, rows)
    _atomic_csv(probability_path, probability_rows)
    _atomic_csv(acquisition_path, acquisition_rows)

    block_metrics = {
        program: _block_program_metrics(rows, program, analysis_blocks)
        for program in PROGRAMS
    }
    block_rows: list[dict[str, Any]] = []
    for program in PROGRAMS:
        for block_id in analysis_blocks:
            block_rows.append(
                {
                    "block_id": block_id,
                    "program": program,
                    **block_metrics[program][block_id],
                }
            )
    _atomic_csv(output_dir / "block_metrics.csv", block_rows)
    bootstrap_indices = _bootstrap_indices(len(analysis_blocks))
    bootstrap_indices_sha256 = hashlib.sha256(
        bootstrap_indices.tobytes()
    ).hexdigest()
    aggregates = {
        program: _aggregate_program(
            block_metrics[program], analysis_blocks, bootstrap_indices
        )
        for program in PROGRAMS
    }
    support_delta = _paired(
        block_metrics["candidate"],
        block_metrics["probability_reference"],
        "top20_fisher_capture",
        analysis_blocks,
        bootstrap_indices,
    )
    net_delta = _paired(
        block_metrics["candidate"],
        block_metrics["probability_reference"],
        "net_signed_capture",
        analysis_blocks,
        bootstrap_indices,
    )
    wrong_head_lift = _paired(
        block_metrics["candidate"],
        block_metrics["wrong_head_sign_control"],
        "selected_sign_correct_fisher_fraction",
        analysis_blocks,
        bootstrap_indices,
    )

    numerical_thresholds = protocol["numerical_gates"]
    jvp_rows = [
        row
        for row in acquisition_rows
        if row["call_type"] == "exact_direct_jvp_float64"
        and row["block_id"] in analysis_blocks
    ]
    if len(jvp_rows) != len(analysis_blocks) * len(QUERY_POSITIONS):
        raise RuntimeError("analysis-block exact JVP call count changed")
    numerical_observed = {
        "minimum_primal_cosine": min(row["minimum_primal_cosine"] for row in jvp_rows),
        "maximum_primal_relative_l2_error": max(
            row["maximum_primal_relative_l2_error"] for row in jvp_rows
        ),
        "minimum_sign_cosine": min(row["minimum_sign_cosine"] for row in jvp_rows),
        "maximum_sign_relative_l2_error": max(
            row["maximum_sign_relative_l2_error"] for row in jvp_rows
        ),
        "maximum_probability_sum_error": max(
            row["probability_sum_error"] for row in probability_rows
        ),
        "maximum_probability_flow_relative_error": max(
            row["probability_flow_relative_error"] for row in probability_rows
        ),
    }
    numerical_checks = {
        "primal_cosine": numerical_observed["minimum_primal_cosine"]
        >= numerical_thresholds["minimum_primal_cosine"],
        "primal_relative_l2": numerical_observed[
            "maximum_primal_relative_l2_error"
        ]
        <= numerical_thresholds["maximum_primal_relative_l2_error"],
        "sign_cosine": numerical_observed["minimum_sign_cosine"]
        >= numerical_thresholds["minimum_sign_cosine"],
        "sign_relative_l2": numerical_observed["maximum_sign_relative_l2_error"]
        <= numerical_thresholds["maximum_sign_relative_l2_error"],
        "probability_sum": numerical_observed["maximum_probability_sum_error"]
        <= numerical_thresholds["maximum_probability_sum_error"],
        "probability_flow": numerical_observed[
            "maximum_probability_flow_relative_error"
        ]
        <= numerical_thresholds["maximum_probability_flow_relative_error"],
    }
    validity_passed = all(numerical_checks.values())

    gates = protocol["primary_gates"]
    candidate_sign = aggregates["candidate"][
        "selected_sign_correct_fisher_fraction"
    ]
    support_passed = support_delta["one_sided_lower_95"] > gates[
        "support_noninferiority"
    ]["minimum_one_sided_ci_lower"]
    sign_passed = (
        candidate_sign["estimate"]
        >= gates["candidate_sign_correctness"]["minimum_point_estimate"]
        and candidate_sign["one_sided_lower_95"]
        > gates["candidate_sign_correctness"]["minimum_one_sided_ci_lower"]
    )
    net_passed = (
        net_delta["estimate"]
        >= gates["net_signed_capture_improvement"]["minimum_point_improvement"]
        and net_delta["one_sided_lower_95"]
        > gates["net_signed_capture_improvement"][
            "minimum_one_sided_ci_lower"
        ]
    )
    control_passed = wrong_head_lift["one_sided_lower_95"] > gates[
        "wrong_head_sign_control"
    ]["minimum_one_sided_lift_ci_lower"]
    endpoint = _endpoint(
        validity_passed=validity_passed,
        support_passed=support_passed,
        sign_passed=sign_passed,
        net_passed=net_passed,
        control_passed=control_passed,
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "fresh_confirmatory_evaluation",
        "validity_passed": validity_passed,
        "scientific_endpoint": endpoint,
        "primary_acceptance": {
            "passed": endpoint == "L10_EDGE_PARETO_PASS",
            "checks": {
                "support_noninferiority": support_passed,
                "candidate_sign_correctness": sign_passed,
                "net_signed_capture_improvement": net_passed,
                "wrong_head_sign_control": control_passed,
            },
            "support_candidate_minus_probability": support_delta,
            "candidate_sign_correctness": candidate_sign,
            "net_signed_candidate_minus_probability": net_delta,
            "candidate_minus_wrong_head_sign": wrong_head_lift,
        },
        "numerical_validity": {
            "passed": validity_passed,
            "thresholds": numerical_thresholds,
            "observed": numerical_observed,
            "checks": numerical_checks,
        },
        "program_aggregates": aggregates,
        "validation_selection_audit": validation_audit,
        "bootstrap_resample_indices_sha256": bootstrap_indices_sha256,
        "edge_source_coincidence": {
            "coincident_pairs": coincident_edges,
            "total_pairs": edge_pairs,
            "fraction": coincident_edges / edge_pairs,
        },
        "counts": {
            "independent_analysis_blocks": len(analysis_blocks),
            "analysis_blocks": list(analysis_blocks),
            "technical_reserves_used": len(selection["technical_reserves_used"]),
            "tokens": len(analysis_blocks) * MAX_SEQ_LEN,
            "baseline_calls_for_analysis": len(analysis_blocks),
            "component_capture_calls_for_analysis": len(analysis_blocks),
            "exact_direct_jvp_float64_calls": len(jvp_rows),
            "all_successful_acquisition_rows": len(acquisition_rows),
            "primary_edge_component_cases": 32 * 2 * 24,
            "all_exact_component_cases": 32 * 2 * 36,
            "case_metric_rows": len(rows),
        },
        "claim_boundary": protocol["claim_boundary"],
        "stopping_decision": (
            "This endpoint terminates the frozen scalar-DLA beta branch. The 32 "
            "fresh blocks must not be used to retune coefficients."
        ),
        "technical_selection": selection,
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device_name": device_name,
            "maximum_peak_allocated_bytes": max(
                int(row["cuda_peak_allocated_bytes"]) for row in acquisition_rows
            ),
        },
        "software": {
            package: importlib.metadata.version(package)
            for package in ("torch", "transformers", "numpy")
        },
    }
    summary_path = output_dir / "summary.json"
    _atomic_json(summary_path, summary)
    output_names = (
        "config.json",
        "summary.json",
        "case_metrics.csv",
        "block_metrics.csv",
        "probability_identity_audit.csv",
        "acquisition.csv",
        "acquisition_progress.json",
        "evaluation_progress.json",
        "analysis_block_selection.json",
        "technical_attempts.json",
    )
    checkpoints = sorted((output_dir / "checkpoints").rglob("*.pt"))
    _atomic_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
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
        },
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--archived-prior-dir", type=Path, required=True)
    parser.add_argument("--raw-corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analysis-source-commit", required=True)
    args = parser.parse_args()
    summary = run(
        protocol_path=args.protocol,
        corpus_path=args.corpus,
        archived_prior_dir=args.archived_prior_dir,
        raw_corpus_path=args.raw_corpus,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        analysis_source_commit=args.analysis_source_commit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
