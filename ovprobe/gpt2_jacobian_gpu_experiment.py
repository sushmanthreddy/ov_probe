"""Run a bounded exact-site Jacobian pilot on pretrained GPT-2-small.

The experiment fits the Jacobian-Lens estimator at GPT-2's exact pre-MLP
``resid_mid`` site (the input to ``ln_2``) and at the usual post-block site,
then compares their predictions against small central-difference interventions
at ``attn.c_proj`` output.  Only compact JSON/CSV measurements are retained;
the fitted matrices and captured activations never leave process memory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from jlens.fitting import jacobian_for_prompt, valid_position_mask
from jlens.hf import from_hf
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ovprobe.gpt2_ov import edge_writes_for_head, head_results_from_c_proj_input
from ovprobe.source_site import jacobian_for_prompt_at_module, transport_residual

MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SEED = 20260810

# Fixed pilot protocol.  All source layers precede the final target block, as
# required by jlens.fitting.jacobian_for_prompt.
PROMPT_INDICES = (0, 2)
SOURCE_LAYERS = (0, 5, 10)
SELECTED_HEADS = {0: 0, 5: 5, 10: 10}
TARGET_LAYER = 11
TOP_SOURCE_EDGES = 3
MAX_SEQ_LEN = 64
SKIP_FIRST = 8
CENTRAL_DIFFERENCE_EPSILONS = (3e-2, 1e-2)
IDENTITY_MAX_ABS_TOLERANCE = 5e-5
IDENTITY_RELATIVE_L2_TOLERANCE = 5e-5


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left_flat = left.float().reshape(1, -1)
    right_flat = right.float().reshape(1, -1)
    return float(
        torch.nn.functional.cosine_similarity(
            left_flat, right_flat, dim=1, eps=1e-12
        ).item()
    )


def _prediction_metrics(
    prediction: torch.Tensor, empirical: torch.Tensor
) -> dict[str, float]:
    prediction = prediction.float().cpu()
    empirical = empirical.float().cpu()
    difference = prediction - empirical
    empirical_norm = torch.linalg.vector_norm(empirical)
    denominator = empirical_norm.clamp_min(torch.finfo(empirical.dtype).tiny)
    return {
        "max_abs_error": float(difference.abs().max().item()),
        "relative_l2_error": float(
            (torch.linalg.vector_norm(difference) / denominator).item()
        ),
        "cosine": _cosine(prediction, empirical),
        "prediction_l2_norm": float(torch.linalg.vector_norm(prediction).item()),
        "empirical_l2_norm": float(empirical_norm.item()),
    }


def _tensor_identity_metrics(
    actual: torch.Tensor, expected: torch.Tensor
) -> dict[str, float]:
    difference = actual.float() - expected.float()
    denominator = torch.linalg.vector_norm(expected.float()).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    return {
        "max_abs_error": float(difference.abs().max().item()),
        "relative_l2_error": float(
            (torch.linalg.vector_norm(difference) / denominator).item()
        ),
    }


def _require_identity(name: str, metrics: dict[str, float]) -> None:
    if (
        metrics["max_abs_error"] > IDENTITY_MAX_ABS_TOLERANCE
        or metrics["relative_l2_error"] > IDENTITY_RELATIVE_L2_TOLERANCE
    ):
        raise RuntimeError(
            f"{name} identity failed: max_abs={metrics['max_abs_error']:.6g}, "
            f"relative_l2={metrics['relative_l2_error']:.6g}"
        )


def _matrix_comparison(
    resid_mid_jacobian: torch.Tensor, post_block_jacobian: torch.Tensor
) -> dict[str, float]:
    mid = resid_mid_jacobian.float()
    post = post_block_jacobian.float()
    difference = mid - post
    mid_norm = torch.linalg.matrix_norm(mid)
    return {
        "resid_mid_frobenius_norm": float(mid_norm.item()),
        "post_block_frobenius_norm": float(
            torch.linalg.matrix_norm(post).item()
        ),
        "difference_frobenius_norm": float(
            torch.linalg.matrix_norm(difference).item()
        ),
        "relative_frobenius_difference_to_resid_mid": float(
            (
                torch.linalg.matrix_norm(difference)
                / mid_norm.clamp_min(torch.finfo(mid.dtype).tiny)
            ).item()
        ),
        "matrix_cosine": _cosine(mid, post),
        "max_abs_difference": float(difference.abs().max().item()),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _register_component_hooks(
    hf_model: nn.Module, layers: tuple[int, ...]
) -> tuple[dict[int, dict[str, torch.Tensor]], list[Any]]:
    captured: dict[int, dict[str, torch.Tensor]] = {
        layer: {} for layer in layers
    }
    handles = []

    for layer in layers:
        block = hf_model.transformer.h[layer]

        def capture_block_input(
            module: nn.Module,
            inputs: tuple[Any, ...],
            *,
            layer_index: int = layer,
        ) -> None:
            del module
            captured[layer_index]["resid_pre"] = inputs[0].detach()

        def capture_qkv(
            module: nn.Module,
            inputs: tuple[Any, ...],
            output: torch.Tensor,
            *,
            layer_index: int = layer,
        ) -> None:
            del module, inputs
            captured[layer_index]["qkv"] = output.detach()

        def capture_projection_input(
            module: nn.Module,
            inputs: tuple[Any, ...],
            *,
            layer_index: int = layer,
        ) -> None:
            del module
            captured[layer_index]["c_proj_input"] = inputs[0].detach()

        def capture_projection_output(
            module: nn.Module,
            inputs: tuple[Any, ...],
            output: torch.Tensor,
            *,
            layer_index: int = layer,
        ) -> None:
            del module, inputs
            captured[layer_index]["c_proj_output"] = output.detach()

        def capture_resid_mid(
            module: nn.Module,
            inputs: tuple[Any, ...],
            *,
            layer_index: int = layer,
        ) -> None:
            del module
            captured[layer_index]["resid_mid"] = inputs[0].detach()

        handles.extend(
            [
                block.register_forward_pre_hook(capture_block_input),
                block.attn.c_attn.register_forward_hook(capture_qkv),
                block.attn.c_proj.register_forward_pre_hook(
                    capture_projection_input
                ),
                block.attn.c_proj.register_forward_hook(
                    capture_projection_output
                ),
                block.ln_2.register_forward_pre_hook(capture_resid_mid),
            ]
        )
    return captured, handles


def _capture_components(
    hf_model: nn.Module,
    input_ids: torch.Tensor,
    layers: tuple[int, ...],
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, torch.Tensor]]:
    captured, handles = _register_component_hooks(hf_model, layers)
    try:
        with torch.no_grad():
            outputs = hf_model.transformer(
                input_ids=input_ids,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
        if outputs.attentions is None:
            raise RuntimeError("GPT-2 did not return attention patterns")
        patterns = {
            layer: outputs.attentions[layer].detach() for layer in layers
        }
    finally:
        for handle in handles:
            handle.remove()

    required = {
        "resid_pre",
        "qkv",
        "c_proj_input",
        "c_proj_output",
        "resid_mid",
    }
    for layer in layers:
        if set(captured[layer]) != required:
            raise RuntimeError(
                f"layer {layer} captured {sorted(captured[layer])}, "
                f"expected {sorted(required)}"
            )
    return captured, patterns


def _mean_target_with_c_proj_intervention(
    lens_model: Any,
    input_ids: torch.Tensor,
    *,
    source_module: nn.Module,
    target_module: nn.Module,
    position_mask: torch.Tensor,
    direction: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    captured: dict[str, torch.Tensor] = {}

    def perturb(
        module: nn.Module,
        inputs: tuple[Any, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        del module, inputs
        shift = torch.zeros_like(output)
        device_mask = position_mask.to(output.device)
        shift[:, device_mask, :] = scale * direction.to(output)
        return output + shift

    def capture_target(module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        tensor = output if torch.is_tensor(output) else output[0]
        device_mask = position_mask.to(tensor.device)
        captured["target_mean"] = (
            tensor[:, device_mask, :].mean(dim=1).detach().float().cpu()
        )

    handles = [
        source_module.register_forward_hook(perturb),
        target_module.register_forward_hook(capture_target),
    ]
    try:
        with torch.no_grad():
            lens_model.forward(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    if "target_mean" not in captured:
        raise RuntimeError("target block did not fire during intervention")
    return captured["target_mean"].squeeze(0)


def _central_difference(
    lens_model: Any,
    input_ids: torch.Tensor,
    *,
    source_module: nn.Module,
    target_module: nn.Module,
    position_mask: torch.Tensor,
    direction: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    plus = _mean_target_with_c_proj_intervention(
        lens_model,
        input_ids,
        source_module=source_module,
        target_module=target_module,
        position_mask=position_mask,
        direction=direction,
        scale=epsilon,
    )
    minus = _mean_target_with_c_proj_intervention(
        lens_model,
        input_ids,
        source_module=source_module,
        target_module=target_module,
        position_mask=position_mask,
        direction=direction,
        scale=-epsilon,
    )
    return (plus - minus) / (2.0 * epsilon)


def _component_measurements(
    *,
    hf_model: nn.Module,
    input_ids: torch.Tensor,
    position_mask: torch.Tensor,
    prompt_index: int,
    captured: dict[int, dict[str, torch.Tensor]],
    patterns: dict[int, torch.Tensor],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Validate live decompositions and return normalized intervention vectors."""
    d_model = hf_model.config.n_embd
    n_heads = hf_model.config.n_head
    head_dim = d_model // n_heads
    valid_positions = position_mask.nonzero(as_tuple=True)[0]
    query_position = int(valid_positions[-1])
    identity_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    directions: list[dict[str, Any]] = []

    for layer in SOURCE_LAYERS:
        block = hf_model.transformer.h[layer]
        tensors = captured[layer]
        resid_mid_expected = tensors["resid_pre"] + tensors["c_proj_output"]
        resid_metrics = _tensor_identity_metrics(
            tensors["resid_mid"], resid_mid_expected
        )
        _require_identity(f"layer {layer} resid_mid", resid_metrics)

        head_results = head_results_from_c_proj_input(
            tensors["c_proj_input"],
            block.attn.c_proj.weight.detach(),
            n_heads,
        )
        projection_expected = (
            head_results.sum(dim=2) + block.attn.c_proj.bias.detach()
        )
        projection_metrics = _tensor_identity_metrics(
            tensors["c_proj_output"], projection_expected
        )
        _require_identity(
            f"layer {layer} head sum plus shared bias", projection_metrics
        )

        head = SELECTED_HEADS[layer]
        _, _, value_projection = tensors["qkv"].split(d_model, dim=-1)
        values = value_projection.reshape(
            value_projection.shape[0],
            value_projection.shape[1],
            n_heads,
            head_dim,
        )
        output_weights = block.attn.c_proj.weight.detach().reshape(
            n_heads, head_dim, d_model
        )
        edges = edge_writes_for_head(
            patterns[layer][:, head],
            values[:, :, head],
            output_weights[head],
        )
        edge_sum_metrics = _tensor_identity_metrics(
            edges.sum(dim=2), head_results[:, :, head]
        )
        _require_identity(
            f"layer {layer} head {head} source-edge sum", edge_sum_metrics
        )
        identity_rows.append(
            {
                "prompt_index": prompt_index,
                "layer": layer,
                "head": head,
                "resid_mid_max_abs_error": resid_metrics["max_abs_error"],
                "resid_mid_relative_l2_error": resid_metrics[
                    "relative_l2_error"
                ],
                "head_sum_plus_bias_max_abs_error": projection_metrics[
                    "max_abs_error"
                ],
                "head_sum_plus_bias_relative_l2_error": projection_metrics[
                    "relative_l2_error"
                ],
                "source_edge_sum_max_abs_error": edge_sum_metrics[
                    "max_abs_error"
                ],
                "source_edge_sum_relative_l2_error": edge_sum_metrics[
                    "relative_l2_error"
                ],
            }
        )

        head_vector = head_results[0, position_mask.to(head_results.device), head].mean(
            dim=0
        )
        head_norm = torch.linalg.vector_norm(head_vector)
        if not torch.isfinite(head_norm) or float(head_norm) == 0.0:
            raise RuntimeError(
                f"non-finite or zero selected-head direction at layer {layer}"
            )
        directions.append(
            {
                "layer": layer,
                "head": head,
                "kind": "mean_head_result_over_valid_positions",
                "query_position": None,
                "source_position": None,
                "raw_l2_norm": float(head_norm.item()),
                "tensor": head_vector / head_norm,
            }
        )

        query_edges = edges[0, query_position, : query_position + 1]
        edge_norms = torch.linalg.vector_norm(query_edges, dim=1)
        n_edges = min(TOP_SOURCE_EDGES, query_position + 1)
        top_values, top_indices = torch.topk(edge_norms, n_edges)
        total_edge_norm = edge_norms.sum().clamp_min(
            torch.finfo(edge_norms.dtype).tiny
        )
        for edge_rank, (edge_norm, source_tensor) in enumerate(
            zip(top_values, top_indices, strict=True), start=1
        ):
            source_position = int(source_tensor)
            edge_vector = query_edges[source_position]
            edge_rows.append(
                {
                    "prompt_index": prompt_index,
                    "layer": layer,
                    "head": head,
                    "query_position": query_position,
                    "source_rank_by_edge_l2": edge_rank,
                    "source_position": source_position,
                    "source_token_id": int(input_ids[0, source_position]),
                    "attention_probability": float(
                        patterns[layer][
                            0, head, query_position, source_position
                        ].item()
                    ),
                    "edge_l2_norm": float(edge_norm.item()),
                    "edge_norm_fraction": float(
                        (edge_norm / total_edge_norm).item()
                    ),
                    "source_edge_sum_max_abs_error": edge_sum_metrics[
                        "max_abs_error"
                    ],
                    "source_edge_sum_relative_l2_error": edge_sum_metrics[
                        "relative_l2_error"
                    ],
                }
            )
            if edge_rank == 1:
                if not torch.isfinite(edge_norm) or float(edge_norm) == 0.0:
                    raise RuntimeError(
                        f"non-finite or zero top-edge direction at layer {layer}"
                    )
                directions.append(
                    {
                        "layer": layer,
                        "head": head,
                        "kind": "largest_edge_at_last_valid_query",
                        "query_position": query_position,
                        "source_position": source_position,
                        "raw_l2_norm": float(edge_norm.item()),
                        "tensor": edge_vector / edge_norm,
                    }
                )
    return identity_rows, edge_rows, directions


def run_gpu_jacobian_pilot(
    *,
    sentences_path: Path,
    output_dir: Path,
    cache_dir: Path,
    dim_batch: int,
    local_files_only: bool,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the pretrained Jacobian pilot")
    if dim_batch <= 0:
        raise ValueError("dim_batch must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output_dir}")

    start_time = time.monotonic()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    raw_sentences = sentences_path.read_bytes()
    sentences = json.loads(raw_sentences)
    if not isinstance(sentences, list) or not all(
        isinstance(sentence, str) for sentence in sentences
    ):
        raise ValueError("sentence corpus must be a JSON list of strings")
    if max(PROMPT_INDICES) >= len(sentences):
        raise ValueError("preregistered prompt index exceeds the sentence corpus")
    prompts = [sentences[index] for index in PROMPT_INDICES]

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cuda")
    hf_model.eval()
    if type(hf_model).__name__ != "GPT2LMHeadModel":
        raise TypeError(f"expected GPT2LMHeadModel, got {type(hf_model).__name__}")
    if hf_model.config.n_layer != 12 or hf_model.config.n_head != 12:
        raise ValueError(
            "pilot is preregistered for 12-layer, 12-head GPT-2-small"
        )
    if hf_model.config.n_embd != 768 or hf_model.config.vocab_size != 50257:
        raise ValueError("unexpected GPT-2-small width or vocabulary size")
    if TARGET_LAYER >= hf_model.config.n_layer:
        raise ValueError("target layer is outside the loaded model")
    if any(layer >= TARGET_LAYER for layer in SOURCE_LAYERS):
        raise ValueError("all source layers must precede the target layer")

    lens_model = from_hf(
        hf_model,
        tokenizer,
        compile=False,
        force_bos=False,
    )
    matrix_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    intervention_rows: list[dict[str, Any]] = []
    prompt_records: list[dict[str, Any]] = []
    mid_sums = {
        layer: torch.zeros(768, 768, dtype=torch.float32)
        for layer in SOURCE_LAYERS
    }
    post_sums = {
        layer: torch.zeros(768, 768, dtype=torch.float32)
        for layer in SOURCE_LAYERS
    }

    for prompt_slot, (corpus_index, prompt) in enumerate(
        zip(PROMPT_INDICES, prompts, strict=True)
    ):
        input_ids = lens_model.encode(prompt, max_length=MAX_SEQ_LEN)
        seq_len = input_ids.shape[1]
        position_mask = valid_position_mask(seq_len, skip_first=SKIP_FIRST)
        n_valid = int(position_mask.sum())
        prompt_records.append(
            {
                "prompt_slot": prompt_slot,
                "corpus_index": corpus_index,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "seq_len": seq_len,
                "n_valid_positions": n_valid,
            }
        )

        post_jacobians, post_seq_len, post_n_valid = jacobian_for_prompt(
            lens_model,
            prompt,
            source_layers=SOURCE_LAYERS,
            target_layer=TARGET_LAYER,
            dim_batch=dim_batch,
            max_seq_len=MAX_SEQ_LEN,
            skip_first=SKIP_FIRST,
        )
        if (post_seq_len, post_n_valid) != (seq_len, n_valid):
            raise RuntimeError("post-block Jacobian token accounting changed")

        mid_jacobians = {}
        for layer in SOURCE_LAYERS:
            mid, mid_seq_len, mid_n_valid = jacobian_for_prompt_at_module(
                lens_model,
                prompt,
                hf_model.transformer.h[layer].ln_2,
                source_at="input",
                target_layer=TARGET_LAYER,
                dim_batch=dim_batch,
                max_seq_len=MAX_SEQ_LEN,
                skip_first=SKIP_FIRST,
            )
            if (mid_seq_len, mid_n_valid) != (seq_len, n_valid):
                raise RuntimeError(
                    f"resid_mid Jacobian token accounting changed at layer {layer}"
                )
            mid_jacobians[layer] = mid
            mid_sums[layer].add_(mid)
            post_sums[layer].add_(post_jacobians[layer])
            comparison = _matrix_comparison(mid, post_jacobians[layer])
            matrix_rows.append(
                {
                    "scope": "per_prompt",
                    "prompt_slot": prompt_slot,
                    "corpus_index": corpus_index,
                    "layer": layer,
                    "seq_len": seq_len,
                    "n_valid_positions": n_valid,
                    **comparison,
                }
            )
            torch.cuda.empty_cache()

        captured, patterns = _capture_components(
            hf_model, input_ids, SOURCE_LAYERS
        )
        prompt_identity_rows, prompt_edge_rows, directions = (
            _component_measurements(
                hf_model=hf_model,
                input_ids=input_ids,
                position_mask=position_mask,
                prompt_index=prompt_slot,
                captured=captured,
                patterns=patterns,
            )
        )
        identity_rows.extend(prompt_identity_rows)
        edge_rows.extend(prompt_edge_rows)

        target_module = hf_model.transformer.h[TARGET_LAYER]
        for direction_record in directions:
            layer = direction_record["layer"]
            direction = direction_record["tensor"]
            predicted_mid = transport_residual(
                direction.float().cpu(), mid_jacobians[layer]
            )
            predicted_post = transport_residual(
                direction.float().cpu(), post_jacobians[layer]
            )
            for epsilon in CENTRAL_DIFFERENCE_EPSILONS:
                empirical = _central_difference(
                    lens_model,
                    input_ids,
                    source_module=hf_model.transformer.h[layer].attn.c_proj,
                    target_module=target_module,
                    position_mask=position_mask,
                    direction=direction,
                    epsilon=epsilon,
                )
                mid_metrics = _prediction_metrics(predicted_mid, empirical)
                post_metrics = _prediction_metrics(predicted_post, empirical)
                intervention_rows.append(
                    {
                        "prompt_slot": prompt_slot,
                        "corpus_index": corpus_index,
                        "layer": layer,
                        "head": direction_record["head"],
                        "direction_kind": direction_record["kind"],
                        "query_position": direction_record["query_position"],
                        "source_position": direction_record[
                            "source_position"
                        ],
                        "raw_direction_l2_norm": direction_record[
                            "raw_l2_norm"
                        ],
                        "intervened_direction_l2_norm": 1.0,
                        "epsilon": epsilon,
                        "resid_mid_max_abs_error": mid_metrics[
                            "max_abs_error"
                        ],
                        "resid_mid_relative_l2_error": mid_metrics[
                            "relative_l2_error"
                        ],
                        "resid_mid_cosine": mid_metrics["cosine"],
                        "resid_mid_prediction_l2_norm": mid_metrics[
                            "prediction_l2_norm"
                        ],
                        "post_block_max_abs_error": post_metrics[
                            "max_abs_error"
                        ],
                        "post_block_relative_l2_error": post_metrics[
                            "relative_l2_error"
                        ],
                        "post_block_cosine": post_metrics["cosine"],
                        "post_block_prediction_l2_norm": post_metrics[
                            "prediction_l2_norm"
                        ],
                        "empirical_l2_norm": mid_metrics["empirical_l2_norm"],
                    }
                )

        del captured, directions, mid_jacobians, patterns, post_jacobians
        torch.cuda.empty_cache()

    for layer in SOURCE_LAYERS:
        mean_mid = mid_sums[layer] / len(prompts)
        mean_post = post_sums[layer] / len(prompts)
        matrix_rows.append(
            {
                "scope": "mean_over_prompts",
                "prompt_slot": "",
                "corpus_index": "",
                "layer": layer,
                "seq_len": "",
                "n_valid_positions": "",
                **_matrix_comparison(mean_mid, mean_post),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = output_dir / "jacobian_site_comparisons.csv"
    identity_path = output_dir / "reconstruction_identities.csv"
    edge_path = output_dir / "selected_source_edges.csv"
    intervention_path = output_dir / "intervention_validation.csv"
    _write_csv(matrix_path, matrix_rows)
    _write_csv(identity_path, identity_rows)
    _write_csv(edge_path, edge_rows)
    _write_csv(intervention_path, intervention_rows)

    smallest_epsilon = min(CENTRAL_DIFFERENCE_EPSILONS)
    finest_rows = [
        row for row in intervention_rows if row["epsilon"] == smallest_epsilon
    ]
    mean_matrix_rows = [
        row for row in matrix_rows if row["scope"] == "mean_over_prompts"
    ]
    summary = {
        "schema_version": 1,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Bounded pretrained GPT-2-small exact-causal-site Jacobian pilot. "
            "The head and source-edge vectors supply probe directions; the "
            "intervention is uniform over valid positions to match jlens' "
            "position-averaged estimator and is not an edge ablation."
        ),
        "seed": SEED,
        "environment": {
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "jlens_version": importlib.metadata.version("jlens"),
            "cuda_device": torch.cuda.get_device_name(),
            "cuda_device_count": torch.cuda.device_count(),
            "dtype": str(next(hf_model.parameters()).dtype),
            "tf32_enabled": False,
        },
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "class": type(hf_model).__name__,
            "n_layers": hf_model.config.n_layer,
            "n_heads": hf_model.config.n_head,
            "d_model": hf_model.config.n_embd,
            "vocab_size": hf_model.config.vocab_size,
            "attention_implementation": "eager",
            "eval_mode": not hf_model.training,
        },
        "corpus": {
            "path": str(sentences_path),
            "sha256": hashlib.sha256(raw_sentences).hexdigest(),
            "prompts": prompt_records,
        },
        "protocol": {
            "source_layers": list(SOURCE_LAYERS),
            "selected_heads": {
                str(layer): head for layer, head in SELECTED_HEADS.items()
            },
            "target_layer": TARGET_LAYER,
            "exact_source_site": "transformer.h[layer].ln_2 input (resid_mid)",
            "baseline_source_site": "transformer.h[layer] output (resid_post)",
            "intervention_site": "transformer.h[layer].attn.c_proj output",
            "max_seq_len": MAX_SEQ_LEN,
            "skip_first": SKIP_FIRST,
            "dim_batch": dim_batch,
            "central_difference_epsilons": list(
                CENTRAL_DIFFERENCE_EPSILONS
            ),
            "central_difference_target": (
                "mean target-block output over the same valid positions"
            ),
            "intervention_support": (
                "the unit-normalized component direction is added at every "
                "valid source position"
            ),
            "top_source_edges_retained_per_selected_head": TOP_SOURCE_EDGES,
            "raw_tensor_retention": False,
            "identity_max_abs_tolerance": IDENTITY_MAX_ABS_TOLERANCE,
            "identity_relative_l2_tolerance": (
                IDENTITY_RELATIVE_L2_TOLERANCE
            ),
        },
        "counts": {
            "prompt_jacobian_pairs": len(prompts) * len(SOURCE_LAYERS),
            "matrix_comparison_rows": len(matrix_rows),
            "reconstruction_identity_rows": len(identity_rows),
            "selected_source_edge_rows": len(edge_rows),
            "central_difference_rows": len(intervention_rows),
        },
        "result_summary": {
            "mean_over_prompt_mid_vs_post": mean_matrix_rows,
            "worst_resid_mid_identity_max_abs_error": max(
                row["resid_mid_max_abs_error"] for row in identity_rows
            ),
            "worst_head_sum_plus_bias_max_abs_error": max(
                row["head_sum_plus_bias_max_abs_error"] for row in identity_rows
            ),
            "worst_source_edge_sum_max_abs_error": max(
                row["source_edge_sum_max_abs_error"] for row in identity_rows
            ),
            "smallest_epsilon": smallest_epsilon,
            "smallest_epsilon_mean_resid_mid_relative_l2_error": sum(
                row["resid_mid_relative_l2_error"] for row in finest_rows
            )
            / len(finest_rows),
            "smallest_epsilon_mean_post_block_relative_l2_error": sum(
                row["post_block_relative_l2_error"] for row in finest_rows
            )
            / len(finest_rows),
            "smallest_epsilon_mean_resid_mid_cosine": sum(
                row["resid_mid_cosine"] for row in finest_rows
            )
            / len(finest_rows),
            "smallest_epsilon_mean_post_block_cosine": sum(
                row["post_block_cosine"] for row in finest_rows
            )
            / len(finest_rows),
            "fraction_smallest_epsilon_resid_mid_lower_error_than_post": sum(
                row["resid_mid_relative_l2_error"]
                < row["post_block_relative_l2_error"]
                for row in finest_rows
            )
            / len(finest_rows),
        },
        "artifacts": {
            "jacobian_site_comparisons": str(matrix_path),
            "reconstruction_identities": str(identity_path),
            "selected_source_edges": str(edge_path),
            "intervention_validation": str(intervention_path),
        },
        "runtime_seconds": time.monotonic() - start_time,
    }
    summary_path = output_dir / "summary.json"
    summary["artifacts"]["summary"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sentences",
        type=Path,
        default=Path("data/generic_sentences.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/experiments/gpt2_jacobian_gpu_pilot"),
    )
    parser.add_argument(
        "--dim-batch",
        type=int,
        default=8,
        help="Jacobian rows evaluated per backward pass (default: %(default)s)",
    )
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    cache_value = os.environ.get("HF_HUB_CACHE")
    data_root = os.environ.get("OV_PROBE_DATA_ROOT")
    if not cache_value or not data_root:
        raise SystemExit("source scripts/session_env.sh before running this experiment")
    cache_dir = Path(cache_value).resolve()
    if not cache_dir.is_relative_to(Path(data_root).resolve()):
        raise SystemExit(f"HF_HUB_CACHE must be below OV_PROBE_DATA_ROOT: {cache_dir}")

    summary = run_gpu_jacobian_pilot(
        sentences_path=args.sentences,
        output_dir=args.output_dir,
        cache_dir=cache_dir,
        dim_batch=args.dim_batch,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
