"""Synthesize and evaluate non-oracle programs for GPT-2 OV token effects.

The synthesis phase acquires exact direct-position FP64 JVP targets for the
pre-existing train and validation blocks.  It uses those targets to freeze two
small executable programs without opening any test derivative artifact:

* a Tier-A readout formula combining baseline probability, the direct OV
  logit projection, and discrete context relations; and
* a Tier-B static signed token dictionary addressed only by symbolic component
  metadata.

The evaluation phase verifies the frozen program hash, then opens the sealed
test JVP and probability artifacts and evaluates both programs.  The adaptive
top-k target is used only as an evaluation ceiling.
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
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ovprobe.gpt2_jacobian_gpu_experiment import MODEL_ID, MODEL_REVISION
from ovprobe.gpt2_layer10_jvp_precision_gpu_experiment import (
    COMPONENT_KINDS,
    D_MODEL,
    MAX_SEQ_LEN,
    N_COMPONENTS_PER_SITE,
    QUERY_POSITIONS,
    SOURCE_LAYERS,
    _component_records,
)


ANALYSIS_NAME = "gpt2-ov-symbolic-readout-v1"
SCHEMA_VERSION = 1
TOP_K_SMALL = 20
TOP_K_LARGE = 100
BOOTSTRAP_DRAWS = 5_000
BOOTSTRAP_SEED = 20_260_813
FORMULA_BETAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
FORMULA_GAMMAS = (-1.0, 0.0, 0.5, 1.0, 2.0)
FORMULA_TAU = 1e-12
STRICT_GROUPINGS = (
    "global",
    "layer",
    "layer_head",
    "layer_head_kind",
)
TEST_BLOCKS = tuple(f"test_{index:02d}" for index in range(8))
TRAIN_BLOCKS = tuple(f"train_{index:02d}" for index in range(12))
VALIDATION_BLOCKS = tuple(f"validation_{index:02d}" for index in range(4))
PRIMARY_THRESHOLDS = {
    "minimum_top20_fisher_capture": 0.50,
    "minimum_paired_improvement_over_probability": 0.03,
    "minimum_oracle_top20_ratio": 0.88,
    "minimum_selected_sign_correct_fraction": 0.80,
    "require_positive_paired_bootstrap_lower_bound": True,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fieldnames = list(rows[0])
    seen = set(fieldnames)
    for row in rows[1:]:
        for field in row:
            if field not in seen:
                fieldnames.append(field)
                seen.add(field)
    with temporary.open("w", newline="") as handle:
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
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(ch not in "0123456789abcdef" for ch in value):
        raise RuntimeError(f"invalid full lowercase Git commit: {value!r}")


def _input_ids_hash(input_ids: torch.Tensor) -> str:
    return hashlib.sha256(input_ids.detach().cpu().numpy().tobytes()).hexdigest()


def _validate_model(model: nn.Module, dtype: torch.dtype) -> None:
    if (
        type(model).__name__ != "GPT2LMHeadModel"
        or model.config.n_layer != 12
        or model.config.n_head != 12
        or model.config.n_embd != D_MODEL
        or model.lm_head.bias is not None
        or model.lm_head.weight.data_ptr()
        != model.transformer.wte.weight.data_ptr()
        or model.lm_head.weight.dtype != dtype
    ):
        raise RuntimeError("experiment requires pinned tied-unembedding GPT-2-small")


def _load_model(cache_dir: Path, local_files_only: bool, dtype: torch.dtype) -> nn.Module:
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
    return model


def _block_ids(config: dict[str, Any], split: str) -> tuple[str, ...]:
    return tuple(
        key for key, block in config["blocks"].items() if block["split"] == split
    )


def _source_inputs(
    source_artifact_dir: Path,
) -> tuple[dict[str, Any], str, dict[str, Path]]:
    config_path = source_artifact_dir / "config.json"
    summary_path = source_artifact_dir / "summary.json"
    config = _read_json(config_path)
    summary = _read_json(summary_path)
    fingerprint = str(config["protocol_fingerprint"])
    if (
        summary.get("protocol_fingerprint") != fingerprint
        or config.get("model_id") != MODEL_ID
        or config.get("model_revision") != MODEL_REVISION
        or tuple(config.get("source_layers", ())) != SOURCE_LAYERS
        or tuple(config.get("query_positions", ())) != QUERY_POSITIONS
        or tuple(config.get("component_kinds", ())) != COMPONENT_KINDS
        or _block_ids(config, "train") != TRAIN_BLOCKS
        or _block_ids(config, "validation") != VALIDATION_BLOCKS
        or _block_ids(config, "test") != TEST_BLOCKS
    ):
        raise RuntimeError("canonical source protocol changed")
    paths = {
        "source_config.json": config_path,
        "source_summary.json": summary_path,
    }
    return config, fingerprint, paths


def _component_payload(
    source_artifact_dir: Path,
    block_id: str,
) -> tuple[dict[str, Any], Path]:
    path = source_artifact_dir / "checkpoints" / "components" / f"{block_id}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload, path


def _baseline_path(output_dir: Path, block_id: str) -> Path:
    return output_dir / "checkpoints" / "baselines" / f"{block_id}.pt"


def _direct_jvp_path(output_dir: Path, block_id: str, layer: int, query: int) -> Path:
    return (
        output_dir
        / "checkpoints"
        / "direct_jvp"
        / f"jvp_{block_id}_layer{layer}_q{query}.pt"
    )


def _acquire_baseline(
    *,
    path: Path,
    block_id: str,
    input_ids: torch.Tensor,
    model: nn.Module,
    analysis_fingerprint: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    call_id = f"symbolic_readout_baseline_{block_id}"
    ids_hash = _input_ids_hash(input_ids)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("input_ids_sha256") != ids_hash
        ):
            raise RuntimeError(f"baseline identity mismatch: {path}")
        sequence = payload["sequence"]
        runtime = {**payload["runtime"], "reused": True}
    else:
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
        raise RuntimeError(f"invalid baseline sequence: {path}")
    return sequence, runtime


def _tensor_metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    left = left.detach().double().reshape(-1).cpu()
    right = right.detach().double().reshape(-1).cpu()
    difference = left - right
    tiny = torch.finfo(torch.float64).tiny
    left_norm = torch.linalg.vector_norm(left)
    right_norm = torch.linalg.vector_norm(right)
    return {
        "max_abs_error": float(difference.abs().max()),
        "relative_l2_error": float(
            torch.linalg.vector_norm(difference) / right_norm.clamp_min(tiny)
        ),
        "cosine": float(
            (left @ right) / (left_norm * right_norm).clamp_min(tiny)
        ),
    }


def _run_direct_jvp(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vectors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    signed = torch.cat((vectors, -vectors), dim=0).to(
        device="cuda", dtype=torch.float64
    )
    batch_ids = input_ids.expand(len(signed), -1)
    mask = torch.nn.functional.one_hot(
        torch.tensor(query, device="cuda"), num_classes=MAX_SEQ_LEN
    ).to(dtype=torch.float64)[None, :, None]
    source_module = model.transformer.h[layer].attn.c_proj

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
    return (
        primal.detach().cpu(),
        central.detach().cpu(),
        positive.detach().cpu(),
        corrected_negative.detach().cpu(),
    )


def _acquire_direct_jvp(
    *,
    path: Path,
    block_id: str,
    layer: int,
    query: int,
    input_ids: torch.Tensor,
    vectors: torch.Tensor,
    model: nn.Module,
    analysis_fingerprint: str,
    source_fingerprint: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    call_id = f"symbolic_readout_jvp_{block_id}_layer{layer}_q{query}"
    ids_hash = _input_ids_hash(input_ids)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("call_id") != call_id
            or payload.get("analysis_fingerprint") != analysis_fingerprint
            or payload.get("source_protocol_fingerprint") != source_fingerprint
            or payload.get("input_ids_sha256") != ids_hash
        ):
            raise RuntimeError(f"JVP identity mismatch: {path}")
        central = payload["central_direct"]
        runtime = {**payload["runtime"], "reused": True}
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        primal, central, positive, corrected_negative = _run_direct_jvp(
            model,
            input_ids,
            layer=layer,
            query=query,
            vectors=vectors,
        )
        torch.cuda.synchronize()
        baseline = primal[0]
        primal_rows = [_tensor_metrics(row, baseline) for row in primal]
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
                "source_protocol_fingerprint": source_fingerprint,
                "input_ids_sha256": ids_hash,
                "component_indices": list(range(N_COMPONENTS_PER_SITE)),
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
        raise RuntimeError(f"invalid direct JVP: {path}")
    return central, runtime


def _relation_feature(
    token_ids: list[int], query: int, record: dict[str, Any], vocab_size: int
) -> torch.Tensor:
    # Build this sparse categorical feature on CPU.  Reading individual CUDA
    # scalars here would force one device synchronization per context token.
    strengths: dict[int, float] = {}

    def assign(token: int, value: float) -> None:
        strengths[token] = max(strengths.get(token, 0.0), value)

    prefix = token_ids[: query + 1]
    for token in set(prefix):
        assign(token, 1.0)
    assign(token_ids[query], 2.0)
    source = record.get("source_position")
    if source is not None:
        source = int(source)
        assign(token_ids[source], 2.0)
        if source > 0:
            assign(token_ids[source - 1], 1.5)
        if source + 1 <= query:
            assign(token_ids[source + 1], 2.5)
    query_token = token_ids[query]
    for position in range(query):
        if token_ids[position] == query_token and position + 1 <= query:
            assign(token_ids[position + 1], 3.0)
    relation = torch.zeros(vocab_size, dtype=torch.float64)
    if strengths:
        indices = torch.tensor(list(strengths), dtype=torch.long)
        values = torch.tensor(list(strengths.values()), dtype=torch.float64)
        relation[indices] = values
    return relation.to("cuda")


def _probability_and_centered(
    baseline_hidden: torch.Tensor,
    derivatives: torch.Tensor,
    unembedding: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probabilities = torch.softmax(baseline_hidden.double() @ unembedding.T, dim=0)
    scores = derivatives.double() @ unembedding.T
    means = torch.einsum("cv,v->c", scores, probabilities)
    centered = scores - means[:, None]
    contribution = probabilities[None, :] * centered.square()
    return probabilities, centered, contribution


def _centered_dla(
    vectors: torch.Tensor, probabilities: torch.Tensor, unembedding: torch.Tensor
) -> torch.Tensor:
    scores = vectors.double() @ unembedding.T
    means = torch.einsum("cv,v->c", scores, probabilities)
    return scores - means[:, None]


def _strict_key(grouping: str, record: dict[str, Any]) -> str:
    layer = int(record["layer"])
    head = int(record["head"])
    kind = str(record["component_kind"])
    if grouping == "global":
        return "global"
    if grouping == "layer":
        return f"layer={layer}"
    if grouping == "layer_head":
        return f"layer={layer}|head={head}"
    if grouping == "layer_head_kind":
        return f"layer={layer}|head={head}|kind={kind}"
    raise ValueError(grouping)


def _block_mean_of_medians(rows: Iterable[dict[str, Any]], field: str) -> float:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["block_id"])].append(float(row[field]))
    return statistics.fmean(statistics.median(values) for values in grouped.values())


def _case_metrics(
    contribution: torch.Tensor,
    true_centered: torch.Tensor,
    selected: torch.Tensor,
    *,
    predicted_centered: torch.Tensor | None,
    predicted_signs: torch.Tensor | None,
    tail_prediction: float | None,
) -> dict[str, float | None]:
    total = contribution.sum().clamp_min(torch.finfo(torch.float64).tiny)
    top20 = selected[:TOP_K_SMALL]
    top100 = selected[:TOP_K_LARGE]
    capture20 = contribution[top20].sum() / total
    capture100 = contribution[top100].sum() / total
    oracle_values = torch.topk(contribution, TOP_K_LARGE).values
    oracle20 = oracle_values[:TOP_K_SMALL].sum() / total
    oracle100 = oracle_values.sum() / total
    result = {
        "top20_fisher_capture": float(capture20),
        "top100_fisher_capture": float(capture100),
        "oracle_top20_fisher_capture": float(oracle20),
        "oracle_top100_fisher_capture": float(oracle100),
        "oracle_top20_ratio": float(capture20 / oracle20.clamp_min(1e-30)),
        "true_tail_fraction": float(1.0 - capture20),
        "tail_prediction": None if tail_prediction is None else tail_prediction,
        "tail_absolute_error": (
            None
            if tail_prediction is None
            else abs(tail_prediction - float(1.0 - capture20))
        ),
    }
    if predicted_signs is not None:
        true_sign = torch.sign(true_centered[top20])
        correct = predicted_signs[:TOP_K_SMALL] == true_sign
        selected_energy = contribution[top20].sum().clamp_min(1e-30)
        result["selected_sign_correct_fisher_fraction"] = float(
            contribution[top20][correct].sum() / selected_energy
        )
    else:
        result["selected_sign_correct_fisher_fraction"] = None
    if predicted_centered is not None:
        sparse = torch.zeros_like(true_centered)
        sparse[top20] = predicted_centered[top20]
        # Categorical-Fisher cosine uses p-weighting, recovered as e/z^2.
        probability = torch.where(
            true_centered.square() > 0,
            contribution / true_centered.square(),
            torch.zeros_like(contribution),
        )
        dot = (probability * sparse * true_centered).sum()
        left = torch.sqrt((probability * sparse.square()).sum())
        right = torch.sqrt((probability * true_centered.square()).sum())
        cosine = float(dot / (left * right).clamp_min(1e-30))
        result["sparse_fisher_cosine"] = cosine if math.isfinite(cosine) else None
    else:
        result["sparse_fisher_cosine"] = None
    return result


def _site_records(
    *,
    source_artifact_dir: Path,
    source_config: dict[str, Any],
    source_fingerprint: str,
    block_id: str,
    layer: int,
    query: int,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    payload, _ = _component_payload(source_artifact_dir, block_id)
    return _component_records(
        payload,
        block_id=block_id,
        query=query,
        source_fingerprint=source_fingerprint,
        layer=layer,
    )


def _synthesis_direct(
    output_dir: Path, block_id: str, layer: int, query: int
) -> torch.Tensor:
    payload = torch.load(
        _direct_jvp_path(output_dir, block_id, layer, query),
        map_location="cpu",
        weights_only=True,
    )
    return payload["central_direct"]


def _formula_score(
    probabilities: torch.Tensor,
    dla: torch.Tensor,
    relation: torch.Tensor,
    *,
    beta: float,
    gamma: float,
) -> torch.Tensor:
    return (
        probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()
        + beta * dla.abs().clamp_min(FORMULA_TAU).log()
        + gamma * relation
    )


def _build_strict_dictionaries(
    *,
    source_artifact_dir: Path,
    source_config: dict[str, Any],
    source_fingerprint: str,
    output_dir: Path,
    unembedding: torch.Tensor,
) -> dict[str, dict[str, dict[str, Any]]]:
    accumulators: dict[str, dict[str, dict[str, torch.Tensor | int]]] = {
        grouping: {} for grouping in STRICT_GROUPINGS
    }
    baselines = {
        block_id: torch.load(
            _baseline_path(output_dir, block_id), map_location="cpu", weights_only=True
        )["sequence"]
        for block_id in TRAIN_BLOCKS
    }
    for block_id in TRAIN_BLOCKS:
        token_ids = source_config["blocks"][block_id]["token_ids"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records, _ = _site_records(
                    source_artifact_dir=source_artifact_dir,
                    source_config=source_config,
                    source_fingerprint=source_fingerprint,
                    block_id=block_id,
                    layer=layer,
                    query=query,
                )
                derivatives = _synthesis_direct(output_dir, block_id, layer, query).to(
                    "cuda"
                )
                probabilities, centered, contribution = _probability_and_centered(
                    baselines[block_id][query].to("cuda"), derivatives, unembedding
                )
                del probabilities
                normalized = contribution / contribution.sum(dim=1, keepdim=True).clamp_min(
                    1e-30
                )
                normalized_cpu = normalized.float().cpu()
                signed_cpu = (normalized * torch.sign(centered)).float().cpu()
                for index, record in enumerate(records):
                    for grouping in STRICT_GROUPINGS:
                        key = _strict_key(grouping, record)
                        state = accumulators[grouping].get(key)
                        if state is None:
                            state = {
                                "importance": torch.zeros(
                                    unembedding.shape[0], dtype=torch.float32
                                ),
                                "signed_vote": torch.zeros(
                                    unembedding.shape[0], dtype=torch.float32
                                ),
                                "count": 0,
                            }
                            accumulators[grouping][key] = state
                        state["importance"].add_(normalized_cpu[index])
                        state["signed_vote"].add_(signed_cpu[index])
                        state["count"] = int(state["count"]) + 1
                del derivatives, centered, contribution, normalized, normalized_cpu, signed_cpu
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for grouping, groups in accumulators.items():
        result[grouping] = {}
        for key, state in groups.items():
            importance = state["importance"] / int(state["count"])
            selected = torch.topk(importance, TOP_K_LARGE).indices
            vote = state["signed_vote"][selected]
            signs = torch.where(vote >= 0, 1, -1)
            result[grouping][key] = {
                "token_ids": [int(value) for value in selected],
                "signs": [int(value) for value in signs],
                "importance": [float(value) for value in importance[selected]],
                "training_examples": int(state["count"]),
            }
    return result


def _evaluate_validation_candidates(
    *,
    source_artifact_dir: Path,
    source_config: dict[str, Any],
    source_fingerprint: str,
    output_dir: Path,
    unembedding: torch.Tensor,
    strict_dictionaries: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    formula_rows: list[dict[str, Any]] = []
    strict_rows: list[dict[str, Any]] = []
    for block_id in VALIDATION_BLOCKS:
        baseline = torch.load(
            _baseline_path(output_dir, block_id), map_location="cpu", weights_only=True
        )["sequence"]
        token_ids = source_config["blocks"][block_id]["token_ids"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records, vectors = _site_records(
                    source_artifact_dir=source_artifact_dir,
                    source_config=source_config,
                    source_fingerprint=source_fingerprint,
                    block_id=block_id,
                    layer=layer,
                    query=query,
                )
                derivatives = _synthesis_direct(output_dir, block_id, layer, query).to(
                    "cuda"
                )
                probabilities, true_centered, contribution = _probability_and_centered(
                    baseline[query].to("cuda"), derivatives, unembedding
                )
                dla = _centered_dla(vectors.to("cuda"), probabilities, unembedding)
                total = contribution.sum(dim=1).clamp_min(1e-30)
                oracle20 = torch.topk(contribution, TOP_K_SMALL, dim=1).values.sum(
                    dim=1
                ) / total
                relations = [
                    _relation_feature(token_ids, query, record, len(probabilities))
                    for record in records
                ]
                for beta in FORMULA_BETAS:
                    for gamma in FORMULA_GAMMAS:
                        for index, record in enumerate(records):
                            score = _formula_score(
                                probabilities,
                                dla[index],
                                relations[index],
                                beta=beta,
                                gamma=gamma,
                            )
                            selected = torch.topk(score, TOP_K_SMALL).indices
                            capture = contribution[index, selected].sum() / total[index]
                            formula_rows.append(
                                {
                                    "block_id": block_id,
                                    "layer": layer,
                                    "query_position": query,
                                    "head": record["head"],
                                    "component_kind": record["component_kind"],
                                    "beta": beta,
                                    "gamma": gamma,
                                    "top20_fisher_capture": float(capture),
                                    "oracle_top20_ratio": float(
                                        capture / oracle20[index].clamp_min(1e-30)
                                    ),
                                }
                            )
                for grouping in STRICT_GROUPINGS:
                    for index, record in enumerate(records):
                        dictionary = strict_dictionaries[grouping][
                            _strict_key(grouping, record)
                        ]
                        selected = torch.tensor(
                            dictionary["token_ids"][:TOP_K_SMALL],
                            dtype=torch.long,
                            device="cuda",
                        )
                        capture = contribution[index, selected].sum() / total[index]
                        strict_rows.append(
                            {
                                "block_id": block_id,
                                "layer": layer,
                                "query_position": query,
                                "head": record["head"],
                                "component_kind": record["component_kind"],
                                "grouping": grouping,
                                "top20_fisher_capture": float(capture),
                                "oracle_top20_ratio": float(
                                    capture / oracle20[index].clamp_min(1e-30)
                                ),
                            }
                        )
                del derivatives, true_centered, contribution, dla, relations
    return formula_rows, strict_rows


def _select_programs(
    formula_rows: list[dict[str, Any]], strict_rows: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    formula_candidates: list[dict[str, Any]] = []
    for beta in FORMULA_BETAS:
        for gamma in FORMULA_GAMMAS:
            rows = [
                row
                for row in formula_rows
                if float(row["beta"]) == beta and float(row["gamma"]) == gamma
            ]
            formula_candidates.append(
                {
                    "beta": beta,
                    "gamma": gamma,
                    "validation_mean_of_block_median_top20_fisher_capture": (
                        _block_mean_of_medians(rows, "top20_fisher_capture")
                    ),
                    "validation_mean_of_block_median_oracle_ratio": (
                        _block_mean_of_medians(rows, "oracle_top20_ratio")
                    ),
                }
            )
    formula_candidates.sort(
        key=lambda row: (
            -row["validation_mean_of_block_median_top20_fisher_capture"],
            int(row["gamma"] != 0.0),
            abs(float(row["beta"]) - 2.0),
            abs(float(row["gamma"])),
        )
    )
    strict_candidates: list[dict[str, Any]] = []
    for grouping in STRICT_GROUPINGS:
        rows = [row for row in strict_rows if row["grouping"] == grouping]
        strict_candidates.append(
            {
                "grouping": grouping,
                "validation_mean_of_block_median_top20_fisher_capture": (
                    _block_mean_of_medians(rows, "top20_fisher_capture")
                ),
                "validation_mean_of_block_median_oracle_ratio": (
                    _block_mean_of_medians(rows, "oracle_top20_ratio")
                ),
            }
        )
    strict_candidates.sort(
        key=lambda row: (
            -row["validation_mean_of_block_median_top20_fisher_capture"],
            STRICT_GROUPINGS.index(str(row["grouping"])),
        )
    )
    return (
        formula_candidates[0],
        strict_candidates[0],
        formula_candidates,
        strict_candidates,
    )


def _fit_tail_fractions(
    *,
    source_artifact_dir: Path,
    source_config: dict[str, Any],
    source_fingerprint: str,
    output_dir: Path,
    unembedding: torch.Tensor,
    tier_a: dict[str, Any],
    strict: dict[str, Any],
    strict_dictionaries: dict[str, dict[str, dict[str, Any]]],
) -> tuple[dict[str, float], dict[str, float]]:
    tier_values: dict[int, list[float]] = defaultdict(list)
    strict_values: dict[int, list[float]] = defaultdict(list)
    grouping = str(strict["grouping"])
    for block_id in TRAIN_BLOCKS:
        baseline = torch.load(
            _baseline_path(output_dir, block_id), map_location="cpu", weights_only=True
        )["sequence"]
        token_ids = source_config["blocks"][block_id]["token_ids"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records, vectors = _site_records(
                    source_artifact_dir=source_artifact_dir,
                    source_config=source_config,
                    source_fingerprint=source_fingerprint,
                    block_id=block_id,
                    layer=layer,
                    query=query,
                )
                derivatives = _synthesis_direct(output_dir, block_id, layer, query).to(
                    "cuda"
                )
                probabilities, _, contribution = _probability_and_centered(
                    baseline[query].to("cuda"), derivatives, unembedding
                )
                dla = _centered_dla(vectors.to("cuda"), probabilities, unembedding)
                totals = contribution.sum(dim=1).clamp_min(1e-30)
                for index, record in enumerate(records):
                    relation = _relation_feature(
                        token_ids, query, record, len(probabilities)
                    )
                    score = _formula_score(
                        probabilities,
                        dla[index],
                        relation,
                        beta=float(tier_a["beta"]),
                        gamma=float(tier_a["gamma"]),
                    )
                    selected = torch.topk(score, TOP_K_SMALL).indices
                    tier_values[layer].append(
                        1.0
                        - float(contribution[index, selected].sum() / totals[index])
                    )
                    dictionary = strict_dictionaries[grouping][
                        _strict_key(grouping, record)
                    ]
                    strict_selected = torch.tensor(
                        dictionary["token_ids"][:TOP_K_SMALL],
                        device="cuda",
                        dtype=torch.long,
                    )
                    strict_values[layer].append(
                        1.0
                        - float(
                            contribution[index, strict_selected].sum() / totals[index]
                        )
                    )
                del derivatives, contribution, dla
    return (
        {str(layer): statistics.median(tier_values[layer]) for layer in SOURCE_LAYERS},
        {
            str(layer): statistics.median(strict_values[layer])
            for layer in SOURCE_LAYERS
        },
    )


def _program_source(programs: dict[str, Any]) -> str:
    compact = json.dumps(programs, sort_keys=True)
    return f'''"""Frozen executable OV token-effect programs; generated artifact."""

import json
import math

PROGRAMS = json.loads({compact!r})


def tier_a_score(probability, centered_direct_ov_logit, relation_strength):
    cfg = PROGRAMS["tier_a"]
    return (
        math.log(max(probability, cfg["minimum_probability"]))
        + cfg["beta"] * math.log(max(abs(centered_direct_ov_logit), cfg["tau"]))
        + cfg["gamma"] * relation_strength
    )


def strict_dictionary(layer, head, component_kind, top_k=20):
    cfg = PROGRAMS["tier_b"]
    grouping = cfg["grouping"]
    if grouping == "global":
        key = "global"
    elif grouping == "layer":
        key = f"layer={{layer}}"
    elif grouping == "layer_head":
        key = f"layer={{layer}}|head={{head}}"
    else:
        key = f"layer={{layer}}|head={{head}}|kind={{component_kind}}"
    row = cfg["dictionaries"][key]
    return list(zip(row["token_ids"][:top_k], row["signs"][:top_k]))
'''


def synthesize(
    *,
    source_artifact_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
    source_experiment_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    _validate_commit(analysis_source_commit)
    _validate_commit(source_experiment_commit)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()
    source_config, source_fingerprint, input_paths = _source_inputs(
        source_artifact_dir
    )
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": "synthesis",
        "analysis_source_commit": analysis_source_commit,
        "source_experiment_commit": source_experiment_commit,
        "source_protocol_fingerprint": source_fingerprint,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "train_blocks": list(TRAIN_BLOCKS),
        "validation_blocks": list(VALIDATION_BLOCKS),
        "sealed_test_blocks": list(TEST_BLOCKS),
        "layers": list(SOURCE_LAYERS),
        "queries": list(QUERY_POSITIONS),
        "target": "exact direct-position FP64 JVP causal derivative",
        "formula_betas": list(FORMULA_BETAS),
        "formula_gammas": list(FORMULA_GAMMAS),
        "formula_tau": FORMULA_TAU,
        "strict_groupings": list(STRICT_GROUPINGS),
        "primary_thresholds": PRIMARY_THRESHOLDS,
        "leakage_firewall": (
            "This phase does not accept, enumerate, hash, or open a test-JVP or "
            "test-probability artifact path."
        ),
        "input_sha256": {name: _sha256(path) for name, path in input_paths.items()},
    }
    analysis_fingerprint = _fingerprint(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        output_dir / "config.json",
        {**protocol, "analysis_fingerprint": analysis_fingerprint},
    )

    acquisition_rows: list[dict[str, Any]] = []
    model32 = _load_model(cache_dir, local_files_only, torch.float32)
    for block_id in (*TRAIN_BLOCKS, *VALIDATION_BLOCKS):
        input_ids = torch.tensor(
            source_config["blocks"][block_id]["token_ids"],
            device="cuda",
            dtype=torch.long,
        )[None, :]
        _, runtime = _acquire_baseline(
            path=_baseline_path(output_dir, block_id),
            block_id=block_id,
            input_ids=input_ids,
            model=model32,
            analysis_fingerprint=analysis_fingerprint,
        )
        acquisition_rows.append(
            {"call_type": "baseline", "block_id": block_id, **runtime}
        )
    del model32
    torch.cuda.empty_cache()

    model64 = _load_model(cache_dir, local_files_only, torch.float64)
    unembedding = model64.lm_head.weight.detach()
    component_hashes: dict[str, str] = {}
    for block_id in (*TRAIN_BLOCKS, *VALIDATION_BLOCKS):
        payload, component_path = _component_payload(source_artifact_dir, block_id)
        component_hashes[component_path.name] = _sha256(component_path)
        input_ids = torch.tensor(
            source_config["blocks"][block_id]["token_ids"],
            device="cuda",
            dtype=torch.long,
        )[None, :]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                _, vectors = _component_records(
                    payload,
                    block_id=block_id,
                    query=query,
                    source_fingerprint=source_fingerprint,
                    layer=layer,
                )
                _, runtime = _acquire_direct_jvp(
                    path=_direct_jvp_path(output_dir, block_id, layer, query),
                    block_id=block_id,
                    layer=layer,
                    query=query,
                    input_ids=input_ids,
                    vectors=vectors,
                    model=model64,
                    analysis_fingerprint=analysis_fingerprint,
                    source_fingerprint=source_fingerprint,
                )
                acquisition_rows.append(
                    {
                        "call_type": "exact_direct_jvp",
                        "block_id": block_id,
                        "layer": layer,
                        "query_position": query,
                        **runtime,
                    }
                )
                _atomic_json(output_dir / "acquisition_progress.json", acquisition_rows)

    strict_dictionaries = _build_strict_dictionaries(
        source_artifact_dir=source_artifact_dir,
        source_config=source_config,
        source_fingerprint=source_fingerprint,
        output_dir=output_dir,
        unembedding=unembedding,
    )
    formula_rows, strict_rows = _evaluate_validation_candidates(
        source_artifact_dir=source_artifact_dir,
        source_config=source_config,
        source_fingerprint=source_fingerprint,
        output_dir=output_dir,
        unembedding=unembedding,
        strict_dictionaries=strict_dictionaries,
    )
    tier_a, tier_b, formula_candidates, strict_candidates = _select_programs(
        formula_rows, strict_rows
    )
    tier_tail, strict_tail = _fit_tail_fractions(
        source_artifact_dir=source_artifact_dir,
        source_config=source_config,
        source_fingerprint=source_fingerprint,
        output_dir=output_dir,
        unembedding=unembedding,
        tier_a=tier_a,
        strict=tier_b,
        strict_dictionaries=strict_dictionaries,
    )
    selected_grouping = str(tier_b["grouping"])
    programs = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "selection_split": "validation",
        "test_artifacts_seen_during_selection": False,
        "tier_a": {
            "claim": "interpretable readout program, not an OV replacement",
            "formula": "log(p) + beta*log(abs(centered_DLA)+tau) + gamma*relation",
            "beta": float(tier_a["beta"]),
            "gamma": float(tier_a["gamma"]),
            "tau": FORMULA_TAU,
            "minimum_probability": float(torch.finfo(torch.float64).tiny),
            "sign_rule": "sign(centered_direct_OV_logit)",
            "tail_fraction_by_layer": tier_tail,
            "validation": tier_a,
        },
        "tier_b": {
            "claim": "strict static symbolic dictionary",
            "grouping": selected_grouping,
            "inference_inputs": ["layer", "head", "component_kind"],
            "tail_fraction_by_layer": strict_tail,
            "validation": tier_b,
            "dictionaries": strict_dictionaries[selected_grouping],
        },
    }
    programs_path = output_dir / "programs.json"
    _atomic_json(programs_path, programs)
    program_source_path = output_dir / "programs.py"
    program_source_path.write_text(_program_source(programs))
    _atomic_csv(output_dir / "formula_validation_cases.csv", formula_rows)
    _atomic_csv(output_dir / "strict_validation_cases.csv", strict_rows)
    _atomic_csv(output_dir / "formula_candidates.csv", formula_candidates)
    _atomic_csv(output_dir / "strict_candidates.csv", strict_candidates)
    _atomic_csv(output_dir / "acquisition.csv", acquisition_rows)

    integrity = {
        "passed": bool(
            min(
                float(row.get("minimum_primal_cosine", 1.0))
                for row in acquisition_rows
                if row["call_type"] == "exact_direct_jvp"
            )
            >= 0.999999
            and max(
                float(row.get("maximum_primal_relative_l2_error", 0.0))
                for row in acquisition_rows
                if row["call_type"] == "exact_direct_jvp"
            )
            <= 1e-5
            and min(
                float(row.get("minimum_sign_cosine", 1.0))
                for row in acquisition_rows
                if row["call_type"] == "exact_direct_jvp"
            )
            >= 0.999999
            and max(
                float(row.get("maximum_sign_relative_l2_error", 0.0))
                for row in acquisition_rows
                if row["call_type"] == "exact_direct_jvp"
            )
            <= 1e-5
        ),
        "thresholds": {"minimum_cosine": 0.999999, "maximum_relative_l2": 1e-5},
    }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "synthesis",
        "validity_passed": integrity["passed"],
        "interpretation_status": (
            "FROZEN_PROGRAM_READY_FOR_SEALED_TEST"
            if integrity["passed"]
            else "INVALID_ACQUISITION"
        ),
        "test_artifacts_seen": False,
        "exact_jvp_integrity_gate": integrity,
        "selected_tier_a": programs["tier_a"],
        "selected_tier_b": {
            key: value
            for key, value in programs["tier_b"].items()
            if key != "dictionaries"
        },
        "counts": {
            "train_blocks": len(TRAIN_BLOCKS),
            "validation_blocks": len(VALIDATION_BLOCKS),
            "sealed_test_blocks": len(TEST_BLOCKS),
            "exact_direct_jvp_calls": sum(
                row["call_type"] == "exact_direct_jvp" for row in acquisition_rows
            ),
            "training_component_cases": len(TRAIN_BLOCKS)
            * len(SOURCE_LAYERS)
            * len(QUERY_POSITIONS)
            * N_COMPONENTS_PER_SITE,
            "validation_component_cases": len(VALIDATION_BLOCKS)
            * len(SOURCE_LAYERS)
            * len(QUERY_POSITIONS)
            * N_COMPONENTS_PER_SITE,
            "formula_candidates": len(formula_candidates),
            "strict_grouping_candidates": len(strict_candidates),
        },
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device_name": torch.cuda.get_device_name(0),
            "maximum_peak_allocated_bytes": max(
                int(row["cuda_peak_allocated_bytes"]) for row in acquisition_rows
            ),
        },
        "programs_sha256": _sha256(programs_path),
        "program_source_sha256": _sha256(program_source_path),
    }
    summary_path = output_dir / "summary.json"
    _atomic_json(summary_path, summary)
    output_names = (
        "config.json",
        "summary.json",
        "programs.json",
        "programs.py",
        "formula_validation_cases.csv",
        "strict_validation_cases.csv",
        "formula_candidates.csv",
        "strict_candidates.csv",
        "acquisition.csv",
        "acquisition_progress.json",
    )
    generated_checkpoints = sorted((output_dir / "checkpoints").rglob("*.pt"))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "synthesis",
        "test_artifacts_seen": False,
        "source_component_sha256": component_hashes,
        "outputs_sha256": {
            name: _sha256(output_dir / name) for name in output_names
        },
        "generated_checkpoint_sha256": {
            str(path.relative_to(output_dir)): _sha256(path)
            for path in generated_checkpoints
        },
    }
    _atomic_json(output_dir / "manifest.json", manifest)
    return summary


def _load_test_derivative(
    *,
    all_layer_artifact_dir: Path,
    layer10_artifact_dir: Path,
    block_id: str,
    layer: int,
    query: int,
    source_fingerprint: str,
    input_token_ids: list[int],
    analysis_fingerprint: str,
    expected_sha256: str,
) -> torch.Tensor:
    root = layer10_artifact_dir if layer == 10 else all_layer_artifact_dir
    path = (
        root
        / "checkpoints"
        / "jvp"
        / "float64"
        / f"jvp_{block_id}_layer{layer}_q{query}.pt"
    )
    if _sha256(path) != expected_sha256:
        raise RuntimeError(f"sealed test derivative hash changed: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    sequence = payload["central_sequence"]
    if (
        payload.get("call_id")
        != f"exact_jvp_float64_{block_id}_layer{layer}_q{query}"
        or payload.get("analysis_fingerprint") != analysis_fingerprint
        or payload.get("source_protocol_fingerprint") != source_fingerprint
        or payload.get("input_ids_sha256")
        != _input_ids_hash(torch.tensor(input_token_ids, dtype=torch.long)[None, :])
        or payload.get("component_indices") != list(range(N_COMPONENTS_PER_SITE))
        or payload.get("precision") != "float64"
        or sequence.shape != (N_COMPONENTS_PER_SITE, MAX_SEQ_LEN - query, D_MODEL)
        or sequence.dtype != torch.float64
        or not bool(torch.isfinite(sequence).all())
    ):
        raise RuntimeError(f"invalid sealed test derivative: {path}")
    return sequence[:, 0, :]


def _validate_sealed_artifact_join(
    *,
    source_fingerprint: str,
    reference_artifact_dir: Path,
    probability_artifact_dir: Path,
    all_layer_artifact_dir: Path,
    layer10_artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    reference_summary = _read_json(reference_artifact_dir / "summary.json")
    reference_manifest = _read_json(reference_artifact_dir / "manifest.json")
    probability_manifest = _read_json(probability_artifact_dir / "manifest.json")
    all_layer_manifest = _read_json(all_layer_artifact_dir / "manifest.json")
    layer10_manifest = _read_json(layer10_artifact_dir / "manifest.json")
    if (
        reference_summary.get("analysis_name")
        != "gpt2-exact-jvp-probability-weighted-causal-logits-v1"
        or reference_summary.get("analysis_fingerprint")
        != reference_manifest.get("analysis_fingerprint")
        or reference_summary.get("validity_passed") is not True
        or reference_summary.get("artifact_join_gate", {}).get("passed") is not True
        or reference_summary.get("exact_jvp_input_gate", {}).get("passed") is not True
        or reference_summary.get("canonical_baseline_gate", {}).get("passed") is not True
        or reference_manifest.get("source_protocol_fingerprint") != source_fingerprint
    ):
        raise RuntimeError("canonical exact-readout adjudication is not valid")
    for name, expected in reference_manifest.get("outputs_sha256", {}).items():
        if _sha256(reference_artifact_dir / name) != expected:
            raise RuntimeError(f"canonical exact-readout output hash changed: {name}")
    artifact_inputs = reference_manifest["input_artifact_sha256"]
    joined = {
        "probability_config.json": probability_artifact_dir / "config.json",
        "probability_summary.json": probability_artifact_dir / "summary.json",
        "probability_manifest.json": probability_artifact_dir / "manifest.json",
        "all_layer_config.json": all_layer_artifact_dir / "config.json",
        "all_layer_summary.json": all_layer_artifact_dir / "summary.json",
        "all_layer_manifest.json": all_layer_artifact_dir / "manifest.json",
        "layer10_config.json": layer10_artifact_dir / "config.json",
        "layer10_summary.json": layer10_artifact_dir / "summary.json",
        "layer10_manifest.json": layer10_artifact_dir / "manifest.json",
    }
    for name, path in joined.items():
        if _sha256(path) != artifact_inputs[name]:
            raise RuntimeError(f"canonical input artifact hash changed: {path}")
    if (
        probability_manifest.get("analysis_fingerprint")
        != reference_manifest.get("probability_analysis_fingerprint")
        or all_layer_manifest.get("analysis_fingerprint")
        != reference_manifest.get("all_layer_analysis_fingerprint")
        or layer10_manifest.get("analysis_fingerprint")
        != reference_manifest.get("layer10_analysis_fingerprint")
    ):
        raise RuntimeError("canonical input artifact fingerprint join changed")
    return (
        reference_summary,
        reference_manifest,
        probability_manifest,
        {
            "all_layer": all_layer_manifest,
            "layer10": layer10_manifest,
        },
    )


def _bootstrap_mean(values: list[float], seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    draws = rng.integers(0, len(array), size=(BOOTSTRAP_DRAWS, len(array)))
    estimates = array[draws].mean(axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def _aggregate_program(rows: list[dict[str, Any]], program: str) -> dict[str, Any]:
    selected = [row for row in rows if row["program"] == program]
    block_metrics: dict[str, dict[str, float | None]] = {}
    fields = (
        "top20_fisher_capture",
        "top100_fisher_capture",
        "oracle_top20_ratio",
        "selected_sign_correct_fisher_fraction",
        "sparse_fisher_cosine",
        "tail_absolute_error",
    )
    for block_id in TEST_BLOCKS:
        block_rows = [row for row in selected if row["block_id"] == block_id]
        block_metrics[block_id] = {}
        for field in fields:
            values = [row[field] for row in block_rows]
            finite = [
                float(value)
                for value in values
                if value is not None and math.isfinite(float(value))
            ]
            block_metrics[block_id][field] = (
                None if not finite else statistics.median(finite)
            )
    metrics: dict[str, Any] = {}
    for field in fields:
        values = [block_metrics[block][field] for block in TEST_BLOCKS]
        finite = [
            float(value)
            for value in values
            if value is not None and math.isfinite(float(value))
        ]
        metrics[field] = {
            "equal_block_mean_of_medians": (
                None if not finite else statistics.fmean(finite)
            ),
            "block_medians": {
                block: block_metrics[block][field] for block in TEST_BLOCKS
            },
            "block_bootstrap_ci_95": (
                None if not finite else _bootstrap_mean(finite, BOOTSTRAP_SEED)
            ),
        }
    return {"cases": len(selected), "metrics": metrics}


def _layer_aggregate(rows: list[dict[str, Any]], program: str, layer: int) -> dict[str, Any]:
    selected = [
        row for row in rows if row["program"] == program and int(row["layer"]) == layer
    ]
    return {
        "top20_fisher_capture": _block_mean_of_medians(
            selected, "top20_fisher_capture"
        ),
        "top100_fisher_capture": _block_mean_of_medians(
            selected, "top100_fisher_capture"
        ),
        "oracle_top20_ratio": _block_mean_of_medians(selected, "oracle_top20_ratio"),
    }


def evaluate(
    *,
    source_artifact_dir: Path,
    synthesis_artifact_dir: Path,
    reference_artifact_dir: Path,
    probability_artifact_dir: Path,
    all_layer_artifact_dir: Path,
    layer10_artifact_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    _validate_commit(analysis_source_commit)
    started = time.monotonic()
    source_config, source_fingerprint, source_paths = _source_inputs(
        source_artifact_dir
    )
    synthesis_summary = _read_json(synthesis_artifact_dir / "summary.json")
    synthesis_manifest = _read_json(synthesis_artifact_dir / "manifest.json")
    programs_path = synthesis_artifact_dir / "programs.json"
    programs_sha = _sha256(programs_path)
    if (
        synthesis_summary.get("validity_passed") is not True
        or synthesis_summary.get("test_artifacts_seen") is not False
        or synthesis_summary.get("programs_sha256") != programs_sha
        or synthesis_manifest.get("test_artifacts_seen") is not False
        or synthesis_manifest.get("outputs_sha256", {}).get("programs.json")
        != programs_sha
    ):
        raise RuntimeError("frozen synthesis artifact failed its firewall/hash gate")
    for name, expected in synthesis_manifest["outputs_sha256"].items():
        if _sha256(synthesis_artifact_dir / name) != expected:
            raise RuntimeError(f"synthesis output hash changed: {name}")
    programs = _read_json(programs_path)
    tier_a = programs["tier_a"]
    tier_b = programs["tier_b"]
    grouping = str(tier_b["grouping"])
    (
        reference_summary,
        reference_manifest,
        probability_manifest,
        _,
    ) = _validate_sealed_artifact_join(
        source_fingerprint=source_fingerprint,
        reference_artifact_dir=reference_artifact_dir,
        probability_artifact_dir=probability_artifact_dir,
        all_layer_artifact_dir=all_layer_artifact_dir,
        layer10_artifact_dir=layer10_artifact_dir,
    )
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": "retrospective_heldout_evaluation",
        "analysis_source_commit": analysis_source_commit,
        "source_protocol_fingerprint": source_fingerprint,
        "synthesis_analysis_fingerprint": synthesis_summary["analysis_fingerprint"],
        "frozen_programs_sha256": programs_sha,
        "test_blocks": list(TEST_BLOCKS),
        "generalization_status": (
            "The synthesis job could not access test artifacts, but these same test "
            "blocks had been summarized in earlier project experiments. This is a "
            "retrospective held-out evaluation, not a fresh blind replication."
        ),
        "layers": list(SOURCE_LAYERS),
        "queries": list(QUERY_POSITIONS),
        "primary_thresholds": PRIMARY_THRESHOLDS,
        "aggregation": "median cases within each of eight blocks, then equal block mean",
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "input_sha256": {
            **{name: _sha256(path) for name, path in source_paths.items()},
            "synthesis_summary.json": _sha256(synthesis_artifact_dir / "summary.json"),
            "synthesis_manifest.json": _sha256(synthesis_artifact_dir / "manifest.json"),
            "programs.json": programs_sha,
            "reference_summary.json": _sha256(reference_artifact_dir / "summary.json"),
            "reference_manifest.json": _sha256(reference_artifact_dir / "manifest.json"),
            "probability_manifest.json": _sha256(
                probability_artifact_dir / "manifest.json"
            ),
            "all_layer_manifest.json": _sha256(all_layer_artifact_dir / "manifest.json"),
            "layer10_manifest.json": _sha256(layer10_artifact_dir / "manifest.json"),
        },
    }
    analysis_fingerprint = _fingerprint(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        output_dir / "config.json",
        {**protocol, "analysis_fingerprint": analysis_fingerprint},
    )
    model = _load_model(cache_dir, local_files_only, torch.float32)
    unembedding = model.lm_head.weight.detach().double()
    del model
    torch.cuda.empty_cache()
    rows: list[dict[str, Any]] = []
    for block_index, block_id in enumerate(TEST_BLOCKS):
        _, component_path = _component_payload(source_artifact_dir, block_id)
        expected_component_sha = reference_manifest["input_checkpoint_sha256"][
            "source_components"
        ][f"{block_id}.pt"]
        if _sha256(component_path) != expected_component_sha:
            raise RuntimeError(f"sealed source component hash changed: {component_path}")
        baseline_path = (
            probability_artifact_dir
            / "checkpoints"
            / "baselines"
            / f"{block_id}.pt"
        )
        token_ids = source_config["blocks"][block_id]["token_ids"]
        expected_baseline_sha = reference_manifest["input_checkpoint_sha256"][
            "canonical_probability_baselines"
        ][f"{block_id}.pt"]
        if (
            probability_manifest["baseline_checkpoint_sha256"][f"{block_id}.pt"]
            != expected_baseline_sha
            or _sha256(baseline_path) != expected_baseline_sha
        ):
            raise RuntimeError(f"sealed probability baseline hash changed: {baseline_path}")
        baseline_payload = torch.load(
            baseline_path, map_location="cpu", weights_only=True
        )
        baseline = baseline_payload["sequence"]
        probability_fingerprint = reference_manifest[
            "probability_analysis_fingerprint"
        ]
        if (
            baseline_payload.get("call_id") != f"probability_baseline_{block_id}"
            or baseline_payload.get("analysis_fingerprint") != probability_fingerprint
            or baseline_payload.get("input_ids_sha256")
            != _input_ids_hash(torch.tensor(token_ids, dtype=torch.long)[None, :])
            or baseline.shape != (MAX_SEQ_LEN, D_MODEL)
            or baseline.dtype != torch.float32
            or not bool(torch.isfinite(baseline).all())
        ):
            raise RuntimeError(f"invalid sealed probability baseline: {baseline_path}")
        wrong_token_ids = source_config["blocks"][
            TEST_BLOCKS[(block_index + 1) % len(TEST_BLOCKS)]
        ]["token_ids"]
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records, vectors = _site_records(
                    source_artifact_dir=source_artifact_dir,
                    source_config=source_config,
                    source_fingerprint=source_fingerprint,
                    block_id=block_id,
                    layer=layer,
                    query=query,
                )
                derivatives = _load_test_derivative(
                    all_layer_artifact_dir=all_layer_artifact_dir,
                    layer10_artifact_dir=layer10_artifact_dir,
                    block_id=block_id,
                    layer=layer,
                    query=query,
                    source_fingerprint=source_fingerprint,
                    input_token_ids=token_ids,
                    analysis_fingerprint=(
                        reference_manifest["layer10_analysis_fingerprint"]
                        if layer == 10
                        else reference_manifest["all_layer_analysis_fingerprint"]
                    ),
                    expected_sha256=reference_manifest[
                        "input_checkpoint_sha256"
                    ]["exact_jvp_float64"][
                        (
                            "layer10"
                            if layer == 10
                            else "all_layer"
                        )
                        + f"/checkpoints/jvp/float64/jvp_{block_id}_layer{layer}_q{query}.pt"
                    ],
                ).to("cuda")
                probabilities, true_centered, contribution = _probability_and_centered(
                    baseline[query].to("cuda"), derivatives, unembedding
                )
                dla = _centered_dla(vectors.to("cuda"), probabilities, unembedding)
                for index, record in enumerate(records):
                    metadata = {
                        "block_id": block_id,
                        "layer": layer,
                        "query_position": query,
                        "head": int(record["head"]),
                        "component_kind": str(record["component_kind"]),
                        "source_position": record.get("source_position"),
                        "source_token_id": record.get("source_token_id"),
                    }
                    relation = _relation_feature(
                        token_ids, query, record, len(probabilities)
                    )
                    tier_score = _formula_score(
                        probabilities,
                        dla[index],
                        relation,
                        beta=float(tier_a["beta"]),
                        gamma=float(tier_a["gamma"]),
                    )
                    tier_selected = torch.topk(tier_score, TOP_K_LARGE).indices
                    tier_metrics = _case_metrics(
                        contribution[index],
                        true_centered[index],
                        tier_selected,
                        predicted_centered=dla[index],
                        predicted_signs=torch.sign(dla[index, tier_selected]),
                        tail_prediction=float(tier_a["tail_fraction_by_layer"][str(layer)]),
                    )
                    rows.append({**metadata, "program": "tier_a_selected", **tier_metrics})

                    probability_selected = torch.topk(
                        probabilities, TOP_K_LARGE
                    ).indices
                    rows.append(
                        {
                            **metadata,
                            "program": "probability_only",
                            **_case_metrics(
                                contribution[index],
                                true_centered[index],
                                probability_selected,
                                predicted_centered=None,
                                predicted_signs=None,
                                tail_prediction=None,
                            ),
                        }
                    )
                    dla_score = _formula_score(
                        probabilities,
                        dla[index],
                        torch.zeros_like(relation),
                        beta=2.0,
                        gamma=0.0,
                    )
                    dla_selected = torch.topk(dla_score, TOP_K_LARGE).indices
                    rows.append(
                        {
                            **metadata,
                            "program": "direct_dla_theory",
                            **_case_metrics(
                                contribution[index],
                                true_centered[index],
                                dla_selected,
                                predicted_centered=dla[index],
                                predicted_signs=torch.sign(dla[index, dla_selected]),
                                tail_prediction=None,
                            ),
                        }
                    )
                    wrong_index = (index + len(COMPONENT_KINDS)) % N_COMPONENTS_PER_SITE
                    wrong_relation = _relation_feature(
                        wrong_token_ids, query, record, len(probabilities)
                    )
                    wrong_score = _formula_score(
                        probabilities,
                        dla[wrong_index],
                        wrong_relation,
                        beta=float(tier_a["beta"]),
                        gamma=float(tier_a["gamma"]),
                    )
                    wrong_selected = torch.topk(wrong_score, TOP_K_LARGE).indices
                    rows.append(
                        {
                            **metadata,
                            "program": "scrambled_head_context_control",
                            **_case_metrics(
                                contribution[index],
                                true_centered[index],
                                wrong_selected,
                                predicted_centered=dla[wrong_index],
                                predicted_signs=torch.sign(
                                    dla[wrong_index, wrong_selected]
                                ),
                                tail_prediction=None,
                            ),
                        }
                    )
                    dictionary = tier_b["dictionaries"][_strict_key(grouping, record)]
                    strict_selected = torch.tensor(
                        dictionary["token_ids"][:TOP_K_LARGE],
                        dtype=torch.long,
                        device="cuda",
                    )
                    strict_signs = torch.tensor(
                        dictionary["signs"][:TOP_K_LARGE],
                        dtype=torch.float64,
                        device="cuda",
                    )
                    rows.append(
                        {
                            **metadata,
                            "program": "tier_b_strict_dictionary",
                            **_case_metrics(
                                contribution[index],
                                true_centered[index],
                                strict_selected,
                                predicted_centered=None,
                                predicted_signs=strict_signs,
                                tail_prediction=float(
                                    tier_b["tail_fraction_by_layer"][str(layer)]
                                ),
                            ),
                        }
                    )
                del derivatives, true_centered, contribution, dla
        _atomic_json(
            output_dir / "evaluation_progress.json",
            {"completed_blocks": block_index + 1, "metric_rows": len(rows)},
        )
    metrics_path = output_dir / "test_case_metrics.csv"
    _atomic_csv(metrics_path, rows)
    programs_evaluated = (
        "tier_a_selected",
        "probability_only",
        "direct_dla_theory",
        "scrambled_head_context_control",
        "tier_b_strict_dictionary",
    )
    aggregates = {
        program: _aggregate_program(rows, program) for program in programs_evaluated
    }
    layer_strata = {
        program: {
            f"layer_{layer}": _layer_aggregate(rows, program, layer)
            for layer in SOURCE_LAYERS
        }
        for program in programs_evaluated
    }
    tier_blocks = [
        aggregates["tier_a_selected"]["metrics"]["top20_fisher_capture"][
            "block_medians"
        ][block]
        for block in TEST_BLOCKS
    ]
    probability_blocks = [
        aggregates["probability_only"]["metrics"]["top20_fisher_capture"][
            "block_medians"
        ][block]
        for block in TEST_BLOCKS
    ]
    deltas = [left - right for left, right in zip(tier_blocks, probability_blocks)]
    improvement = {
        "equal_block_mean_paired_difference": statistics.fmean(deltas),
        "paired_block_bootstrap_ci_95": _bootstrap_mean(deltas, BOOTSTRAP_SEED + 1),
        "block_differences": dict(zip(TEST_BLOCKS, deltas, strict=True)),
    }
    primary = aggregates["tier_a_selected"]["metrics"]
    observed = {
        "top20_fisher_capture": primary["top20_fisher_capture"][
            "equal_block_mean_of_medians"
        ],
        "paired_improvement_over_probability": improvement[
            "equal_block_mean_paired_difference"
        ],
        "paired_improvement_ci_lower": improvement["paired_block_bootstrap_ci_95"][0],
        "oracle_top20_ratio": primary["oracle_top20_ratio"][
            "equal_block_mean_of_medians"
        ],
        "selected_sign_correct_fisher_fraction": primary[
            "selected_sign_correct_fisher_fraction"
        ]["equal_block_mean_of_medians"],
    }
    checks = {
        "top20_capture": observed["top20_fisher_capture"]
        >= PRIMARY_THRESHOLDS["minimum_top20_fisher_capture"],
        "absolute_improvement": observed["paired_improvement_over_probability"]
        >= PRIMARY_THRESHOLDS["minimum_paired_improvement_over_probability"],
        "positive_bootstrap_lower_bound": observed["paired_improvement_ci_lower"] > 0,
        "oracle_ratio": observed["oracle_top20_ratio"]
        >= PRIMARY_THRESHOLDS["minimum_oracle_top20_ratio"],
        "sign_correctness": observed["selected_sign_correct_fisher_fraction"]
        >= PRIMARY_THRESHOLDS["minimum_selected_sign_correct_fraction"],
    }
    success = all(checks.values())
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "phase": "retrospective_heldout_evaluation",
        "validity_passed": True,
        "interpretation_status": (
            "TIER_A_NON_ORACLE_READOUT_SUCCEEDED"
            if success
            else "TIER_A_NON_ORACLE_READOUT_DID_NOT_MEET_ALL_THRESHOLDS"
        ),
        "claim_boundary": {
            "tier_a": "readout/basis program; uses model probability and direct OV projection",
            "tier_b": "static token-only symbolic program; does not use hidden activations",
            "not_claimed": [
                "full OV circuit replacement",
                "combined QK+OV program faithfulness",
            "fresh-corpus generalization",
                "cross-model characterization",
            ],
        },
        "frozen_programs_sha256": programs_sha,
        "canonical_reference": {
            "analysis_fingerprint": reference_summary["analysis_fingerprint"],
            "validity_passed": reference_summary["validity_passed"],
            "artifact_join_passed": reference_summary["artifact_join_gate"]["passed"],
            "exact_jvp_input_passed": reference_summary["exact_jvp_input_gate"]["passed"],
        },
        "selected_program": {
            "tier_a": {key: tier_a[key] for key in ("formula", "beta", "gamma", "tau")},
            "tier_b": {"grouping": grouping},
        },
        "primary_acceptance": {
            "passed": success,
            "thresholds": PRIMARY_THRESHOLDS,
            "observed": observed,
            "checks": checks,
        },
        "paired_tier_a_minus_probability": improvement,
        "program_aggregates": aggregates,
        "layer_strata": layer_strata,
        "counts": {
            "independent_test_blocks": len(TEST_BLOCKS),
            "test_sentences": 32,
            "test_component_cases": len(TEST_BLOCKS)
            * len(SOURCE_LAYERS)
            * len(QUERY_POSITIONS)
            * N_COMPONENTS_PER_SITE,
            "program_metric_rows": len(rows),
        },
        "runtime_seconds": time.monotonic() - started,
        "cuda": {"device_name": torch.cuda.get_device_name(0)},
    }
    summary_path = output_dir / "summary.json"
    _atomic_json(summary_path, summary)
    output_names = (
        "config.json",
        "summary.json",
        "test_case_metrics.csv",
        "evaluation_progress.json",
    )
    _atomic_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": ANALYSIS_NAME,
            "analysis_fingerprint": analysis_fingerprint,
            "phase": "retrospective_heldout_evaluation",
            "frozen_programs_sha256": programs_sha,
            "outputs_sha256": {
                name: _sha256(output_dir / name) for name in output_names
            },
        },
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="phase", required=True)
    synthesis = subparsers.add_parser("synthesize")
    synthesis.add_argument("--source-artifact-dir", type=Path, required=True)
    synthesis.add_argument("--output-dir", type=Path, required=True)
    synthesis.add_argument("--cache-dir", type=Path, required=True)
    synthesis.add_argument("--local-files-only", action="store_true")
    synthesis.add_argument("--analysis-source-commit", required=True)
    synthesis.add_argument("--source-experiment-commit", required=True)
    evaluation = subparsers.add_parser("evaluate")
    evaluation.add_argument("--source-artifact-dir", type=Path, required=True)
    evaluation.add_argument("--synthesis-artifact-dir", type=Path, required=True)
    evaluation.add_argument("--reference-artifact-dir", type=Path, required=True)
    evaluation.add_argument("--probability-artifact-dir", type=Path, required=True)
    evaluation.add_argument("--all-layer-artifact-dir", type=Path, required=True)
    evaluation.add_argument("--layer10-artifact-dir", type=Path, required=True)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.add_argument("--cache-dir", type=Path, required=True)
    evaluation.add_argument("--local-files-only", action="store_true")
    evaluation.add_argument("--analysis-source-commit", required=True)
    args = parser.parse_args()
    if args.phase == "synthesize":
        summary = synthesize(
            source_artifact_dir=args.source_artifact_dir,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            analysis_source_commit=args.analysis_source_commit,
            source_experiment_commit=args.source_experiment_commit,
        )
    else:
        summary = evaluate(
            source_artifact_dir=args.source_artifact_dir,
            synthesis_artifact_dir=args.synthesis_artifact_dir,
            reference_artifact_dir=args.reference_artifact_dir,
            probability_artifact_dir=args.probability_artifact_dir,
            all_layer_artifact_dir=args.all_layer_artifact_dir,
            layer10_artifact_dir=args.layer10_artifact_dir,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            analysis_source_commit=args.analysis_source_commit,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
