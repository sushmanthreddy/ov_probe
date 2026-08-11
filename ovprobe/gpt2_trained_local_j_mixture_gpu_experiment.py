"""Held-out causal evaluation of a context-routed local-Jacobian readout.

The experiment builds a training library of prompt-local exact-site Jacobians
and routes a new prompt to a convex mixture of those matrices.  Routing uses
only the unperturbed same-layer ``resid_mid`` context and produces one set of
weights per prompt/layer/query, shared by every tested attention write.  The
temperature and context representation are selected on validation prompts;
test Jacobians are used only as an oracle baseline.

Every expensive prompt Jacobian and test intervention batch is atomically
checkpointed.  Re-running with the same output directory resumes completed
work after verifying the complete protocol fingerprint.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from jlens.hf import from_hf
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    _atomic_csv,
    _atomic_json,
    _atomic_torch_save,
)
from ovprobe.gpt2_jacobian_gpu_experiment import (
    MODEL_ID,
    MODEL_REVISION,
    SEED,
    _capture_components,
    _prediction_metrics,
    _require_identity,
    _tensor_identity_metrics,
)
from ovprobe.gpt2_ov import edge_writes_for_head, head_results_from_c_proj_input
from ovprobe.source_site import SourceActivationRecorder, transport_residual


PROTOCOL_NAME = "gpt2-trained-local-j-mixture-v1"
SOURCE_LAYERS = (2, 6, 10)
QUERY_POSITIONS = (31, 47)
MAX_SEQ_LEN = 64
DIM_BATCH = 64
N_HEADS = 12
CORPUS_SENTENCES = 100
TRAIN_SENTENCES = 48
VALIDATION_SENTENCES = 16
TEST_SENTENCES = 32
UNUSED_SENTENCES = CORPUS_SENTENCES - (
    TRAIN_SENTENCES + VALIDATION_SENTENCES + TEST_SENTENCES
)
SENTENCES_PER_BLOCK = 4
CONTEXT_MODES = ("query", "query_suffix")
TEMPERATURES = (0.03, 0.1, 0.3, 1.0)
INTERVENTION_EPSILONS = (0.05, 0.02)
INTERVENTION_BATCH = 72
COMPONENT_KINDS = ("whole_head", "max_attention_edge", "max_edge_norm_edge")
ORACLE_MIN_MEDIAN_COSINE = 0.99
ORACLE_MAX_MEDIAN_RELATIVE_L2 = 0.05


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _protocol_fingerprint(payload: dict[str, Any]) -> str:
    return _hash_bytes(json.dumps(payload, sort_keys=True).encode())


def _split_blocks(
    sentences: list[str], tokenizer: Any
) -> dict[str, dict[str, Any]]:
    """Hash-sort all 100 sentences, split 48/16/32, then pack by fours."""
    used = TRAIN_SENTENCES + VALIDATION_SENTENCES + TEST_SENTENCES
    if len(sentences) != CORPUS_SENTENCES:
        raise ValueError(
            f"protocol requires exactly {CORPUS_SENTENCES} sentences"
        )
    ranked = sorted(
        (
            _hash_bytes(f"ov-readout-v1|{text}".encode()),
            index,
            text,
        )
        for index, text in enumerate(sentences)
    )
    split_specs = (
        ("train", 0, TRAIN_SENTENCES),
        (
            "validation",
            TRAIN_SENTENCES,
            TRAIN_SENTENCES + VALIDATION_SENTENCES,
        ),
        (
            "test",
            TRAIN_SENTENCES + VALIDATION_SENTENCES,
            used,
        ),
    )
    blocks: dict[str, dict[str, Any]] = {}
    for split, start, stop in split_specs:
        split_rows = ranked[start:stop]
        if len(split_rows) % SENTENCES_PER_BLOCK:
            raise RuntimeError(f"{split} sentence count is not divisible by four")
        for slot, offset in enumerate(range(0, len(split_rows), SENTENCES_PER_BLOCK)):
            rows = split_rows[offset : offset + SENTENCES_PER_BLOCK]
            text = " ".join(row[2] for row in rows)
            encoded = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_SEQ_LEN,
            ).input_ids
            if tuple(encoded.shape) != (1, MAX_SEQ_LEN):
                raise ValueError(
                    f"{split}_{slot:02d} must reach {MAX_SEQ_LEN} tokens; "
                    f"got {tuple(encoded.shape)}"
                )
            block_id = f"{split}_{slot:02d}"
            blocks[block_id] = {
                "split": split,
                "sentence_indices": [row[1] for row in rows],
                "sentence_hashes": [row[0] for row in rows],
                "text": text,
                "text_sha256": _hash_bytes(text.encode()),
                "token_ids": [int(token) for token in encoded[0]],
            }
    expected_blocks = {"train": 12, "validation": 4, "test": 8}
    observed = {
        split: sum(block["split"] == split for block in blocks.values())
        for split in expected_blocks
    }
    if observed != expected_blocks:
        raise RuntimeError(f"block split changed: {observed} != {expected_blocks}")
    if len(ranked[used:]) != UNUSED_SENTENCES:
        raise RuntimeError("unused hash-tail sentence count changed")
    return blocks


def _standardize_vector(vector: torch.Tensor) -> torch.Tensor:
    vector = vector.detach().float().cpu()
    return F.layer_norm(vector, vector.shape)


def _joint_suffix_local_jacobians(
    lens_model: Any,
    input_ids: torch.Tensor,
    source_modules: dict[int, nn.Module],
    target_module: nn.Module,
) -> tuple[
    dict[int, dict[int, torch.Tensor]],
    dict[int, dict[int, dict[str, torch.Tensor]]],
    int,
]:
    """Differentiate each suffix-summed ln_f output from resid_mid[layer,q]."""
    if tuple(input_ids.shape) != (1, MAX_SEQ_LEN):
        raise ValueError(f"unexpected input shape {tuple(input_ids.shape)}")
    d_model = int(lens_model.d_model)
    jacobians = {
        layer: {
            query: torch.zeros(d_model, d_model, dtype=torch.float32)
            for query in QUERY_POSITIONS
        }
        for layer in SOURCE_LAYERS
    }
    captured_target: dict[str, torch.Tensor] = {}

    def capture_target(module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        tensor = output if torch.is_tensor(output) else output[0]
        captured_target["activation"] = tensor

    with ExitStack() as stack:
        source_recorders = {
            layer: stack.enter_context(
                SourceActivationRecorder(source_modules[layer], source_at="input")
            )
            for layer in SOURCE_LAYERS
        }
        target_handle = target_module.register_forward_hook(capture_target)
        stack.callback(target_handle.remove)
        stack.enter_context(torch.enable_grad())
        lens_model.forward(input_ids.expand(DIM_BATCH, -1))
        sources = {
            layer: source_recorders[layer].activation for layer in SOURCE_LAYERS
        }
        if "activation" not in captured_target:
            raise RuntimeError("final ln_f target did not fire")
        target = captured_target["activation"]
        expected_shape = (DIM_BATCH, MAX_SEQ_LEN, d_model)
        if tuple(target.shape) != expected_shape:
            raise RuntimeError(
                f"target shape {tuple(target.shape)} != {expected_shape}"
            )
        for layer, source in sources.items():
            if tuple(source.shape) != expected_shape:
                raise RuntimeError(
                    f"layer {layer} source shape {tuple(source.shape)} "
                    f"!= {expected_shape}"
                )

        contexts: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
        for layer, source in sources.items():
            unperturbed = source[0].detach().float().cpu()
            standardized = F.layer_norm(
                unperturbed, (unperturbed.shape[-1],)
            )
            contexts[layer] = {}
            for query in QUERY_POSITIONS:
                contexts[layer][query] = {
                    "query": standardized[query].clone(),
                    "suffix": standardized[query:].mean(dim=0),
                }

        batch = torch.arange(DIM_BATCH, device=target.device)
        cotangent = torch.zeros_like(target)
        passes_per_query = math.ceil(d_model / DIM_BATCH)
        total_passes = len(QUERY_POSITIONS) * passes_per_query
        pass_index = 0
        for query in QUERY_POSITIONS:
            target_positions = torch.arange(
                query, MAX_SEQ_LEN, device=target.device
            )
            for dim_start in range(0, d_model, DIM_BATCH):
                n_dims = min(DIM_BATCH, d_model - dim_start)
                cotangent.zero_()
                cotangent[
                    batch[:n_dims, None],
                    target_positions[None, :],
                    dim_start + batch[:n_dims, None],
                ] = 1.0
                gradients = torch.autograd.grad(
                    outputs=target,
                    inputs=list(sources.values()),
                    grad_outputs=cotangent,
                    retain_graph=(pass_index < total_passes - 1),
                )
                for layer, gradient in zip(
                    SOURCE_LAYERS, gradients, strict=True
                ):
                    jacobians[layer][query][
                        dim_start : dim_start + n_dims
                    ] = gradient[:n_dims, query, :].float().cpu()
                pass_index += 1
                del gradients

    return jacobians, contexts, MAX_SEQ_LEN


def _checkpointed_prompt_jacobian(
    *,
    path: Path,
    block_id: str,
    protocol_fingerprint: str,
    compute: Callable[
        [],
        tuple[
            dict[int, dict[int, torch.Tensor]],
            dict[int, dict[int, dict[str, torch.Tensor]]],
            int,
        ],
    ],
) -> tuple[
    dict[int, dict[int, torch.Tensor]],
    dict[int, dict[int, dict[str, torch.Tensor]]],
    dict[str, Any],
]:
    call_id = f"suffix_local_jacobian_{block_id}"
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("call_id") != call_id:
            raise RuntimeError(f"checkpoint call mismatch at {path}")
        if payload.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError(f"checkpoint protocol mismatch at {path}")
        return (
            payload["jacobians"],
            payload["contexts"],
            {**payload["runtime"], "reused": True, "call_id": call_id},
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    jacobians, contexts, seq_len = compute()
    torch.cuda.synchronize()
    runtime = {
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    payload = {
        "schema_version": 1,
        "call_id": call_id,
        "protocol_fingerprint": protocol_fingerprint,
        "seq_len": seq_len,
        "target": "sum(transformer.ln_f output[:, q:, :])",
        "source": "transformer.h[layer].ln_2 input at q",
        "jacobians": jacobians,
        "contexts": contexts,
        "runtime": runtime,
    }
    _atomic_torch_save(path, payload)
    return jacobians, contexts, {**runtime, "reused": False, "call_id": call_id}


def _components_for_block(
    hf_model: nn.Module,
    input_ids: torch.Tensor,
    block_id: str,
) -> dict[int, dict[int, list[dict[str, Any]]]]:
    """Capture all-head natural whole-head and two source-edge writes."""
    captured, patterns = _capture_components(
        hf_model, input_ids, SOURCE_LAYERS
    )
    d_model = int(hf_model.config.n_embd)
    head_dim = d_model // N_HEADS
    result: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for layer in SOURCE_LAYERS:
        block = hf_model.transformer.h[layer]
        tensors = captured[layer]
        resid_identity = _tensor_identity_metrics(
            tensors["resid_mid"],
            tensors["resid_pre"] + tensors["c_proj_output"],
        )
        _require_identity(f"{block_id} layer {layer} resid_mid", resid_identity)
        head_results = head_results_from_c_proj_input(
            tensors["c_proj_input"], block.attn.c_proj.weight.detach(), N_HEADS
        )
        head_identity = _tensor_identity_metrics(
            tensors["c_proj_output"],
            head_results.sum(dim=2) + block.attn.c_proj.bias.detach(),
        )
        _require_identity(f"{block_id} layer {layer} head sum", head_identity)
        _, _, value_projection = tensors["qkv"].split(d_model, dim=-1)
        values = value_projection.reshape(1, MAX_SEQ_LEN, N_HEADS, head_dim)
        output_weights = block.attn.c_proj.weight.detach().reshape(
            N_HEADS, head_dim, d_model
        )
        result[layer] = {}
        for query in QUERY_POSITIONS:
            records: list[dict[str, Any]] = []
            for head in range(N_HEADS):
                edges = edge_writes_for_head(
                    patterns[layer][:, head],
                    values[:, :, head],
                    output_weights[head],
                )
                edge_identity = _tensor_identity_metrics(
                    edges.sum(dim=2), head_results[:, :, head]
                )
                _require_identity(
                    f"{block_id} layer {layer} head {head} edges",
                    edge_identity,
                )
                attention = patterns[layer][0, head, query, : query + 1]
                query_edges = edges[0, query, : query + 1]
                max_attention_source = int(torch.argmax(attention))
                max_edge_source = int(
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
                        max_edge_source,
                        query_edges[max_edge_source],
                        float(attention[max_edge_source]),
                    ),
                )
                for (
                    kind,
                    source_position,
                    vector,
                    attention_probability,
                ) in specifications:
                    vector = vector.detach().float().cpu()
                    norm = torch.linalg.vector_norm(vector)
                    if not torch.isfinite(norm) or float(norm) == 0.0:
                        raise RuntimeError(
                            f"zero/nonfinite {block_id}/{layer}/{query}/{head}/{kind}"
                        )
                    records.append(
                        {
                            "block_id": block_id,
                            "layer": layer,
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
            if len(records) != N_HEADS * len(COMPONENT_KINDS):
                raise RuntimeError("natural component count changed")
            result[layer][query] = records
    return result


def _checkpointed_components(
    *,
    path: Path,
    block_id: str,
    protocol_fingerprint: str,
    compute: Callable[[], dict[int, dict[int, list[dict[str, Any]]]]],
) -> dict[int, dict[int, list[dict[str, Any]]]]:
    call_id = f"natural_components_{block_id}"
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("call_id") != call_id:
            raise RuntimeError(f"component checkpoint mismatch at {path}")
        if payload.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError(f"component protocol mismatch at {path}")
        return payload["components"]
    components = compute()
    _atomic_torch_save(
        path,
        {
            "schema_version": 1,
            "call_id": call_id,
            "protocol_fingerprint": protocol_fingerprint,
            "components": components,
        },
    )
    return components


def _context_feature(
    context: dict[str, torch.Tensor], mode: str
) -> torch.Tensor:
    if mode == "query":
        return F.normalize(context["query"].float(), dim=0)
    if mode == "query_suffix":
        return F.normalize(
            torch.cat((context["query"].float(), context["suffix"].float())),
            dim=0,
        )
    raise ValueError(f"unknown context mode {mode}")


def _router_weights(
    target_context: dict[str, torch.Tensor],
    expert_contexts: list[dict[str, torch.Tensor]],
    *,
    mode: str,
    temperature: float,
    excluded_expert: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = _context_feature(target_context, mode)
    experts = torch.stack(
        [_context_feature(context, mode) for context in expert_contexts]
    )
    similarities = experts @ target
    logits = similarities / temperature
    if excluded_expert is not None:
        logits[excluded_expert] = -torch.inf
    weights = torch.softmax(logits, dim=0)
    if not bool(torch.isfinite(weights).all()):
        raise RuntimeError("router produced nonfinite weights")
    return weights, similarities


def _mixture_matrix(
    weights: torch.Tensor, matrices: list[torch.Tensor]
) -> torch.Tensor:
    # Matrix mixing dominates validation selection.  Keep checkpoints on CPU,
    # but perform this bounded 12-expert contraction on the experiment GPU.
    stacked = torch.stack(matrices).float()
    if torch.cuda.is_available():
        return torch.einsum(
            "e,ets->ts", weights.to("cuda"), stacked.to("cuda")
        ).cpu()
    return torch.einsum("e,ets->ts", weights.float(), stacked)


def _normalized_group_error(
    prediction: torch.Tensor, target: torch.Tensor
) -> float:
    denominator = torch.sum(target.float().square()).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    squared_error = torch.sum((prediction.float() - target.float()).square())
    return float((squared_error / denominator).item())


def _score_router_split(
    *,
    target_ids: list[str],
    train_ids: list[str],
    jacobians: dict[str, dict[int, dict[int, torch.Tensor]]],
    contexts: dict[
        str, dict[int, dict[int, dict[str, torch.Tensor]]]
    ],
    components: dict[
        str, dict[int, dict[int, list[dict[str, Any]]]]
    ],
    mode: str,
    temperature: float,
    leave_one_out: bool,
) -> dict[str, Any]:
    group_errors: list[float] = []
    component_cosines: list[float] = []
    entropies: list[float] = []
    for target_id in target_ids:
        excluded = train_ids.index(target_id) if leave_one_out else None
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                weights, _ = _router_weights(
                    contexts[target_id][layer][query],
                    [contexts[key][layer][query] for key in train_ids],
                    mode=mode,
                    temperature=temperature,
                    excluded_expert=excluded,
                )
                mixture = _mixture_matrix(
                    weights,
                    [jacobians[key][layer][query] for key in train_ids],
                )
                vectors = torch.stack(
                    [
                        record["tensor"]
                        for record in components[target_id][layer][query]
                    ]
                )
                prediction = transport_residual(vectors, mixture)
                target = transport_residual(
                    vectors, jacobians[target_id][layer][query]
                )
                group_errors.append(_normalized_group_error(prediction, target))
                component_cosines.extend(
                    _prediction_metrics(left, right)["cosine"]
                    for left, right in zip(prediction, target, strict=True)
                )
                positive = weights[weights > 0]
                entropies.append(float(-(positive * positive.log()).sum()))
    return {
        "groups": len(group_errors),
        "components": len(component_cosines),
        "mean_normalized_squared_error": statistics.fmean(group_errors),
        "median_normalized_squared_error": statistics.median(group_errors),
        "median_component_cosine": statistics.median(component_cosines),
        "mean_router_entropy": statistics.fmean(entropies),
    }


def _suffix_target(
    hf_model: nn.Module,
    input_ids: torch.Tensor,
    *,
    query: int,
    source_module: nn.Module | None = None,
    directions: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a batch and return the suffix sum at transformer.ln_f output."""
    if (directions is None) != (scales is None):
        raise ValueError("directions and scales must be supplied together")
    batch_size = 1 if directions is None else int(directions.shape[0])
    captured: dict[str, torch.Tensor] = {}

    def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        del module, inputs
        if directions is None or scales is None:
            return output
        changed = output.clone()
        changed[:, query, :] += scales.to(output)[:, None] * directions.to(output)
        return changed

    def capture(module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        tensor = output if torch.is_tensor(output) else output[0]
        captured["target"] = tensor[:, query:, :].sum(dim=1).detach().float().cpu()

    handles = [hf_model.transformer.ln_f.register_forward_hook(capture)]
    if source_module is not None:
        handles.append(source_module.register_forward_hook(perturb))
    try:
        with torch.no_grad():
            hf_model.transformer(
                input_ids=input_ids.expand(batch_size, -1),
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )
    finally:
        for handle in handles:
            handle.remove()
    if "target" not in captured:
        raise RuntimeError("final ln_f target did not fire")
    return captured["target"]


def _checkpointed_intervention_batch(
    *,
    path: Path,
    call_id: str,
    protocol_fingerprint: str,
    compute: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("call_id") != call_id:
            raise RuntimeError(f"intervention checkpoint mismatch at {path}")
        if payload.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError(f"intervention protocol mismatch at {path}")
        return (
            payload["baseline"],
            payload["plus"],
            payload["minus"],
            {**payload["runtime"], "reused": True, "call_id": call_id},
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    baseline, plus, minus = compute()
    torch.cuda.synchronize()
    runtime = {
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    _atomic_torch_save(
        path,
        {
            "schema_version": 1,
            "call_id": call_id,
            "protocol_fingerprint": protocol_fingerprint,
            "baseline": baseline,
            "plus": plus,
            "minus": minus,
            "runtime": runtime,
        },
    )
    return baseline, plus, minus, {**runtime, "reused": False, "call_id": call_id}


def _run_empirical_batch(
    hf_model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layer: int,
    query: int,
    vectors: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    baseline = _suffix_target(hf_model, input_ids, query=query).squeeze(0)
    outputs: list[torch.Tensor] = []
    directions = torch.cat((vectors, vectors), dim=0)
    scales = torch.cat(
        (
            torch.full((len(vectors),), epsilon),
            torch.full((len(vectors),), -epsilon),
        )
    )
    for start in range(0, len(directions), INTERVENTION_BATCH):
        stop = start + INTERVENTION_BATCH
        outputs.append(
            _suffix_target(
                hf_model,
                input_ids,
                query=query,
                source_module=hf_model.transformer.h[layer].attn.c_proj,
                directions=directions[start:stop],
                scales=scales[start:stop],
            )
        )
    joined = torch.cat(outputs)
    n_vectors = len(vectors)
    return baseline, joined[:n_vectors], joined[n_vectors:]


def _metric_row(
    prediction: torch.Tensor,
    empirical: torch.Tensor,
    plus_prediction: torch.Tensor,
    plus_empirical: torch.Tensor,
    minus_prediction: torch.Tensor,
    minus_empirical: torch.Tensor,
) -> dict[str, float]:
    central = _prediction_metrics(prediction, empirical)
    plus = _prediction_metrics(plus_prediction, plus_empirical)
    minus = _prediction_metrics(minus_prediction, minus_empirical)
    denominator = max(
        central["empirical_l2_norm"], torch.finfo(torch.float32).tiny
    )
    return {
        "relative_l2_error": central["relative_l2_error"],
        "cosine": central["cosine"],
        "max_abs_error": central["max_abs_error"],
        "prediction_l2_norm": central["prediction_l2_norm"],
        "empirical_l2_norm": central["empirical_l2_norm"],
        "prediction_to_empirical_norm_ratio": (
            central["prediction_l2_norm"] / denominator
        ),
        "plus_effect_relative_l2_error": plus["relative_l2_error"],
        "plus_effect_cosine": plus["cosine"],
        "minus_effect_relative_l2_error": minus["relative_l2_error"],
        "minus_effect_cosine": minus["cosine"],
    }


def _aggregate_heldout(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    predictors = sorted({str(row["predictor"]) for row in rows})

    def aggregate(selected: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "cases": len(selected),
            "median_cosine": statistics.median(row["cosine"] for row in selected),
            "median_relative_l2_error": statistics.median(
                row["relative_l2_error"] for row in selected
            ),
            "median_plus_effect_cosine": statistics.median(
                row["plus_effect_cosine"] for row in selected
            ),
            "median_minus_effect_cosine": statistics.median(
                row["minus_effect_cosine"] for row in selected
            ),
        }

    for predictor in predictors:
        selected = [row for row in rows if row["predictor"] == predictor]
        result[predictor] = {
            **aggregate(selected),
            "by_layer": {
                str(layer): aggregate(
                    [row for row in selected if row["layer"] == layer]
                )
                for layer in SOURCE_LAYERS
            },
            "by_epsilon": {
                str(epsilon): aggregate(
                    [row for row in selected if row["epsilon"] == epsilon]
                )
                for epsilon in INTERVENTION_EPSILONS
            },
        }
    return result


def run_experiment(
    *,
    sentences_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = output_dir / "checkpoints"

    raw_sentences = sentences_path.read_bytes()
    sentences = json.loads(raw_sentences)
    if not isinstance(sentences, list) or not all(
        isinstance(sentence, str) for sentence in sentences
    ):
        raise ValueError("sentence corpus must be a JSON list of strings")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    blocks = _split_blocks(sentences, tokenizer)
    ranked_sentences = sorted(
        (
            _hash_bytes(f"ov-readout-v1|{text}".encode()),
            index,
        )
        for index, text in enumerate(sentences)
    )
    used_sentence_count = (
        TRAIN_SENTENCES + VALIDATION_SENTENCES + TEST_SENTENCES
    )
    protocol = {
        "schema_version": 1,
        "protocol_name": PROTOCOL_NAME,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "corpus_sha256": _hash_bytes(raw_sentences),
        "sentence_hash_rule": "sha256('ov-readout-v1|' + sentence)",
        "split_rule": (
            "hash sort; first 48 train, next 16 validation, next 32 test; "
            "pack four; final four are an unused hash-tail reserve"
        ),
        "unused_hash_tail": [
            {"sentence_sha256": digest, "sentence_index": index}
            for digest, index in ranked_sentences[used_sentence_count:]
        ],
        "source_layers": list(SOURCE_LAYERS),
        "source_site": "transformer.h[layer].ln_2 input at query q",
        "target_site": "sum of transformer.ln_f output over positions t >= q",
        "query_positions": list(QUERY_POSITIONS),
        "max_seq_len": MAX_SEQ_LEN,
        "dim_batch": DIM_BATCH,
        "all_heads": list(range(N_HEADS)),
        "component_kinds": list(COMPONENT_KINDS),
        "context_modes": list(CONTEXT_MODES),
        "temperatures": list(TEMPERATURES),
        "router_controls": [
            "same-prompt wrong-query context with the correct-query expert bank",
            "next test prompt context with the correct-query expert bank",
        ],
        "intervention_epsilons": list(INTERVENTION_EPSILONS),
        "intervention_batch": INTERVENTION_BATCH,
        "seed": SEED,
        "blocks": {
            block_id: {
                key: value for key, value in block.items() if key != "text"
            }
            for block_id, block in blocks.items()
        },
    }
    fingerprint = _protocol_fingerprint(protocol)
    config = {**protocol, "protocol_fingerprint": fingerprint}
    config_path = output_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        if existing.get("protocol_fingerprint") != fingerprint:
            raise RuntimeError("existing output uses a different protocol")
    _atomic_json(config_path, config)

    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cuda")
    hf_model.eval()
    hf_model.requires_grad_(False)
    if (
        type(hf_model).__name__ != "GPT2LMHeadModel"
        or hf_model.config.n_layer != 12
        or hf_model.config.n_head != N_HEADS
        or hf_model.config.n_embd != 768
    ):
        raise ValueError("experiment is fixed to GPT-2-small")
    lens_model = from_hf(hf_model, tokenizer, compile=False, force_bos=False)

    jacobians: dict[str, dict[int, dict[int, torch.Tensor]]] = {}
    contexts: dict[
        str, dict[int, dict[int, dict[str, torch.Tensor]]]
    ] = {}
    components: dict[
        str, dict[int, dict[int, list[dict[str, Any]]]]
    ] = {}
    jacobian_progress: list[dict[str, Any]] = []
    for block_id, block in blocks.items():
        input_ids = lens_model.encode(block["text"], max_length=MAX_SEQ_LEN)
        expected_ids = torch.tensor(block["token_ids"], device=input_ids.device)[None]
        if not torch.equal(input_ids, expected_ids):
            raise RuntimeError(f"token IDs changed for {block_id}")
        source_modules = {
            layer: hf_model.transformer.h[layer].ln_2 for layer in SOURCE_LAYERS
        }
        matrices, block_contexts, runtime = _checkpointed_prompt_jacobian(
            path=checkpoints / "jacobians" / f"{block_id}.pt",
            block_id=block_id,
            protocol_fingerprint=fingerprint,
            compute=lambda ids=input_ids, modules=source_modules: (
                _joint_suffix_local_jacobians(
                    lens_model,
                    ids,
                    modules,
                    hf_model.transformer.ln_f,
                )
            ),
        )
        jacobians[block_id] = matrices
        contexts[block_id] = block_contexts
        jacobian_progress.append(
            {**runtime, "block_id": block_id, "split": block["split"]}
        )
        _atomic_json(output_dir / "jacobian_progress.json", jacobian_progress)
        components[block_id] = _checkpointed_components(
            path=checkpoints / "components" / f"{block_id}.pt",
            block_id=block_id,
            protocol_fingerprint=fingerprint,
            compute=lambda ids=input_ids, key=block_id: _components_for_block(
                hf_model, ids, key
            ),
        )
        torch.cuda.empty_cache()

    split_ids = {
        split: [
            block_id
            for block_id, block in blocks.items()
            if block["split"] == split
        ]
        for split in ("train", "validation", "test")
    }
    candidate_rows: list[dict[str, Any]] = []
    training_history_path = output_dir / "training_history.json"
    for mode in CONTEXT_MODES:
        for temperature in TEMPERATURES:
            train_metrics = _score_router_split(
                target_ids=split_ids["train"],
                train_ids=split_ids["train"],
                jacobians=jacobians,
                contexts=contexts,
                components=components,
                mode=mode,
                temperature=temperature,
                leave_one_out=True,
            )
            validation_metrics = _score_router_split(
                target_ids=split_ids["validation"],
                train_ids=split_ids["train"],
                jacobians=jacobians,
                contexts=contexts,
                components=components,
                mode=mode,
                temperature=temperature,
                leave_one_out=False,
            )
            candidate_rows.append(
                {
                    "context_mode": mode,
                    "temperature": temperature,
                    "train_leave_one_prompt_out": train_metrics,
                    "validation": validation_metrics,
                }
            )
            _atomic_json(
                training_history_path,
                {
                    "schema_version": 1,
                    "protocol_fingerprint": fingerprint,
                    "selection_metric": "validation.mean_normalized_squared_error",
                    "leakage_control": (
                        "Each train prompt excludes its own J from the expert bank; "
                        "validation selects context mode and temperature; "
                        "test is untouched."
                    ),
                    "candidates": candidate_rows,
                },
            )
    selected = min(
        candidate_rows,
        key=lambda row: row["validation"]["mean_normalized_squared_error"],
    )
    training_history = {
        "schema_version": 1,
        "protocol_fingerprint": fingerprint,
        "selection_metric": "validation.mean_normalized_squared_error",
        "leakage_control": (
            "Each train prompt excludes its own J from the expert bank; validation "
            "selects context mode and temperature; test contexts never select settings."
        ),
        "weight_granularity": (
            "one convex weight vector per prompt/layer/query, shared across all heads "
            "and component kinds"
        ),
        "candidates": candidate_rows,
        "selected": selected,
    }
    _atomic_json(training_history_path, training_history)
    selected_mode = str(selected["context_mode"])
    selected_temperature = float(selected["temperature"])

    heldout_rows: list[dict[str, Any]] = []
    intervention_progress: list[dict[str, Any]] = []
    for test_index, block_id in enumerate(split_ids["test"]):
        block = blocks[block_id]
        shuffled_context_block = split_ids["test"][
            (test_index + 1) % len(split_ids["test"])
        ]
        input_ids = lens_model.encode(block["text"], max_length=MAX_SEQ_LEN)
        for layer in SOURCE_LAYERS:
            for query in QUERY_POSITIONS:
                records = components[block_id][layer][query]
                vectors = torch.stack([record["tensor"] for record in records])
                weights, similarities = _router_weights(
                    contexts[block_id][layer][query],
                    [contexts[key][layer][query] for key in split_ids["train"]],
                    mode=selected_mode,
                    temperature=selected_temperature,
                )
                router_matrix = _mixture_matrix(
                    weights,
                    [
                        jacobians[key][layer][query]
                        for key in split_ids["train"]
                    ],
                )
                uniform_matrix = torch.stack(
                    [
                        jacobians[key][layer][query]
                        for key in split_ids["train"]
                    ]
                ).mean(dim=0)
                wrong_query = QUERY_POSITIONS[1 - QUERY_POSITIONS.index(query)]
                wrong_query_matrix = torch.stack(
                    [
                        jacobians[key][layer][wrong_query]
                        for key in split_ids["train"]
                    ]
                ).mean(dim=0)
                wrong_context_weights, _ = _router_weights(
                    contexts[block_id][layer][wrong_query],
                    [contexts[key][layer][query] for key in split_ids["train"]],
                    mode=selected_mode,
                    temperature=selected_temperature,
                )
                wrong_context_matrix = _mixture_matrix(
                    wrong_context_weights,
                    [jacobians[key][layer][query] for key in split_ids["train"]],
                )
                shuffled_context_weights, _ = _router_weights(
                    contexts[shuffled_context_block][layer][query],
                    [contexts[key][layer][query] for key in split_ids["train"]],
                    mode=selected_mode,
                    temperature=selected_temperature,
                )
                shuffled_context_matrix = _mixture_matrix(
                    shuffled_context_weights,
                    [jacobians[key][layer][query] for key in split_ids["train"]],
                )
                nearest_index = int(torch.argmax(similarities))
                nearest_matrix = jacobians[
                    split_ids["train"][nearest_index]
                ][layer][query]
                oracle_matrix = jacobians[block_id][layer][query]
                predictors = {
                    "context_softmax_router": transport_residual(
                        vectors, router_matrix
                    ),
                    "train_q_average_uniform": transport_residual(
                        vectors, uniform_matrix
                    ),
                    "nearest_context_expert": transport_residual(
                        vectors, nearest_matrix
                    ),
                    "wrong_q_train_average": transport_residual(
                        vectors, wrong_query_matrix
                    ),
                    "wrong_q_context_router": transport_residual(
                        vectors, wrong_context_matrix
                    ),
                    "shuffled_prompt_context_router": transport_residual(
                        vectors, shuffled_context_matrix
                    ),
                    "raw_identity_j_eq_i": vectors,
                    "test_local_j_oracle": transport_residual(vectors, oracle_matrix),
                }
                positive_weights = weights[weights > 0]
                router_entropy = float(
                    -(positive_weights * positive_weights.log()).sum()
                )
                for epsilon in INTERVENTION_EPSILONS:
                    call_id = (
                        f"test_intervention_{block_id}_layer{layer}_q{query}_"
                        f"eps{epsilon:g}"
                    )

                    def compute_interventions(
                        ids: torch.Tensor = input_ids,
                        layer_index: int = layer,
                        query_index: int = query,
                        component_vectors: torch.Tensor = vectors,
                        intervention_epsilon: float = epsilon,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        return _run_empirical_batch(
                            hf_model,
                            ids,
                            layer=layer_index,
                            query=query_index,
                            vectors=component_vectors,
                            epsilon=intervention_epsilon,
                        )

                    baseline, plus, minus, runtime = _checkpointed_intervention_batch(
                        path=checkpoints / "interventions" / f"{call_id}.pt",
                        call_id=call_id,
                        protocol_fingerprint=fingerprint,
                        compute=compute_interventions,
                    )
                    intervention_progress.append(
                        {
                            **runtime,
                            "block_id": block_id,
                            "layer": layer,
                            "query_position": query,
                            "epsilon": epsilon,
                            "components": len(records),
                        }
                    )
                    _atomic_json(
                        output_dir / "intervention_progress.json",
                        intervention_progress,
                    )
                    plus_effect = plus - baseline
                    minus_effect = minus - baseline
                    empirical = (plus - minus) / (2.0 * epsilon)
                    even_nonlinearity = torch.linalg.vector_norm(
                        plus_effect + minus_effect, dim=1
                    ) / torch.linalg.vector_norm(
                        plus_effect - minus_effect, dim=1
                    ).clamp_min(torch.finfo(torch.float32).tiny)
                    for component_index, record in enumerate(records):
                        metadata = {
                            key: value
                            for key, value in record.items()
                            if key != "tensor"
                        }
                        for predictor, prediction_batch in predictors.items():
                            prediction = prediction_batch[component_index]
                            row = {
                                **metadata,
                                "split": "test",
                                "epsilon": epsilon,
                                "predictor": predictor,
                                "router_context_mode": selected_mode,
                                "router_temperature": selected_temperature,
                                "router_entropy": router_entropy,
                                "router_max_weight": float(weights.max()),
                                "router_nearest_train_block": split_ids[
                                    "train"
                                ][nearest_index],
                                "shuffled_context_block": shuffled_context_block,
                                "even_nonlinearity_ratio": float(
                                    even_nonlinearity[component_index]
                                ),
                                **_metric_row(
                                    prediction,
                                    empirical[component_index],
                                    epsilon * prediction,
                                    plus_effect[component_index],
                                    -epsilon * prediction,
                                    minus_effect[component_index],
                                ),
                            }
                            heldout_rows.append(row)
                    _atomic_csv(output_dir / "heldout_metrics.csv", heldout_rows)

    aggregate = _aggregate_heldout(heldout_rows)
    oracle = aggregate["test_local_j_oracle"]
    oracle_layer_passes = {
        str(layer): bool(
            oracle["by_layer"][str(layer)]["median_cosine"]
            >= ORACLE_MIN_MEDIAN_COSINE
            and oracle["by_layer"][str(layer)]["median_relative_l2_error"]
            <= ORACLE_MAX_MEDIAN_RELATIVE_L2
        )
        for layer in SOURCE_LAYERS
    }
    oracle_gate = {
        "passed": bool(
            oracle["median_cosine"] >= ORACLE_MIN_MEDIAN_COSINE
            and oracle["median_relative_l2_error"]
            <= ORACLE_MAX_MEDIAN_RELATIVE_L2
            and all(oracle_layer_passes.values())
        ),
        "thresholds": {
            "min_median_cosine": ORACLE_MIN_MEDIAN_COSINE,
            "max_median_relative_l2_error": ORACLE_MAX_MEDIAN_RELATIVE_L2,
        },
        "layer_passes": oracle_layer_passes,
        "metrics": oracle,
    }
    summary = {
        "schema_version": 1,
        "protocol_fingerprint": fingerprint,
        "selected_router": {
            "context_mode": selected_mode,
            "temperature": selected_temperature,
            "validation": selected["validation"],
            "train_leave_one_prompt_out": selected[
                "train_leave_one_prompt_out"
            ],
        },
        "oracle_gate": oracle_gate,
        "heldout": aggregate,
        "counts": {
            "train_blocks": len(split_ids["train"]),
            "validation_blocks": len(split_ids["validation"]),
            "test_blocks": len(split_ids["test"]),
            "jacobian_calls": len(jacobian_progress),
            "router_candidates": len(candidate_rows),
            "intervention_batches": len(intervention_progress),
            "heldout_metric_rows": len(heldout_rows),
        },
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "max_jacobian_peak_allocated_bytes": max(
                row["cuda_peak_allocated_bytes"] for row in jacobian_progress
            ),
            "max_intervention_peak_allocated_bytes": max(
                row["cuda_peak_allocated_bytes"] for row in intervention_progress
            ),
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "jlens": importlib.metadata.version("jlens"),
        },
        "runtime_seconds": time.monotonic() - started,
        "artifacts": {
            "config": str(config_path),
            "jacobian_progress": str(output_dir / "jacobian_progress.json"),
            "training_history": str(training_history_path),
            "intervention_progress": str(
                output_dir / "intervention_progress.json"
            ),
            "heldout_metrics": str(output_dir / "heldout_metrics.csv"),
            "checkpoints": str(checkpoints),
        },
    }
    _atomic_json(output_dir / "summary.json", summary)
    if not oracle_gate["passed"]:
        raise RuntimeError("test local-J oracle gate failed")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sentences", type=Path, default=Path("data/generic_sentences.json")
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    cache_value = os.environ.get("HF_HUB_CACHE")
    data_root = os.environ.get("OV_PROBE_DATA_ROOT")
    artifact_value = os.environ.get("OV_PROBE_ARTIFACTS")
    if not cache_value or not data_root or not artifact_value:
        raise SystemExit("source scripts/session_env.sh before running this experiment")
    cache_dir = Path(cache_value).resolve()
    if not cache_dir.is_relative_to(Path(data_root).resolve()):
        raise SystemExit("HF_HUB_CACHE must be below OV_PROBE_DATA_ROOT")
    output_dir = args.output_dir or (
        Path(artifact_value) / "gpt2_trained_local_j_mixture_gpu_20260811_001"
    )
    summary = run_experiment(
        sentences_path=args.sentences,
        output_dir=output_dir,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
