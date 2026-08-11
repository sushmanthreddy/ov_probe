"""GPU generalization experiment for exact-site GPT-2 Jacobian lenses.

Fits train and validation ``resid_mid`` Jacobians on four fixed 64-token
blocks, fits the post-block train baseline jointly across source layers, gates
the run with an eval-mode ``c_proj``/``resid_mid`` calibration, and evaluates
single-query head and edge interventions.  Every Jacobian call is atomically
checkpointed and resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import torch
from jlens.fitting import jacobian_for_prompt, valid_position_mask
from jlens.hf import from_hf
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ovprobe.gpt2_jacobian_gpu_experiment import (
    IDENTITY_MAX_ABS_TOLERANCE,
    IDENTITY_RELATIVE_L2_TOLERANCE,
    MODEL_ID,
    MODEL_REVISION,
    SEED,
    _capture_components,
    _central_difference,
    _matrix_comparison,
    _prediction_metrics,
    _require_identity,
    _tensor_identity_metrics,
    _write_csv,
)
from ovprobe.gpt2_ov import edge_writes_for_head, head_results_from_c_proj_input
from ovprobe.source_site import jacobian_for_prompt_at_module, transport_residual

BLOCK_SPECS = {
    "fit_a": ("train", (0, 1, 2, 3)),
    "fit_b": ("train", (25, 26, 27, 28)),
    "validation_a": ("validation", (50, 51, 52, 53)),
    "validation_b": ("validation", (75, 76, 77, 78)),
}
SOURCE_LAYERS = (2, 6, 10)
TARGET_LAYER = 11
HEADS = {2: (11, 1), 6: (9, 4), 10: (8, 0)}  # (high, low)
MAX_SEQ_LEN = 64
SKIP_FIRST = 16
DIM_BATCH = 64
CENTRAL_EPSILON = 0.05
UNIFORM_CALIBRATION_EPSILONS = (0.01, 0.05)
REMOVAL_SCALES = (-0.25, -1.0)
CALIBRATION_LAYER = 6
CALIBRATION_MIN_COSINE = 0.99999
CALIBRATION_MAX_RELATIVE_FROBENIUS = 1e-4
CALIBRATION_MAX_ABS = 5e-4
UNIFORM_CALIBRATION_MIN_COSINE = 0.99
UNIFORM_CALIBRATION_MAX_RELATIVE_L2 = 0.05


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    _write_csv(temporary, rows)
    os.replace(temporary, path)


def _build_blocks(
    sentences: list[str], tokenizer: Any
) -> dict[str, dict[str, Any]]:
    blocks = {}
    for block_id, (split, indices) in BLOCK_SPECS.items():
        text = " ".join(sentences[index] for index in indices)
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).input_ids
        if encoded.shape != (1, MAX_SEQ_LEN):
            raise ValueError(
                f"{block_id} must tokenize to exactly {MAX_SEQ_LEN} tokens; "
                f"got {tuple(encoded.shape)}"
            )
        blocks[block_id] = {
            "split": split,
            "sentence_indices": list(indices),
            "text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "token_ids": [int(token) for token in encoded[0]],
        }
    return blocks


def _fingerprint(blocks: dict[str, dict[str, Any]], corpus_hash: str) -> str:
    protocol = {
        "model": [MODEL_ID, MODEL_REVISION],
        "corpus_sha256": corpus_hash,
        "blocks": {
            key: {
                "split": value["split"],
                "sentence_indices": value["sentence_indices"],
                "text_sha256": value["text_sha256"],
                "token_ids": value["token_ids"],
            }
            for key, value in blocks.items()
        },
        "layers": SOURCE_LAYERS,
        "target": TARGET_LAYER,
        "heads": HEADS,
        "max_seq_len": MAX_SEQ_LEN,
        "skip_first": SKIP_FIRST,
        "dim_batch": DIM_BATCH,
    }
    return hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()


def _checkpointed_jacobian(
    *,
    path: Path,
    call_id: str,
    protocol_fingerprint: str,
    compute: Callable[[], tuple[dict[int, torch.Tensor], int, int]],
) -> tuple[dict[int, torch.Tensor], int, int, dict[str, Any]]:
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("call_id") != call_id:
            raise RuntimeError(f"checkpoint call mismatch at {path}")
        if payload.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError(f"checkpoint protocol mismatch at {path}")
        return (
            payload["jacobians"],
            int(payload["seq_len"]),
            int(payload["n_valid_positions"]),
            {**payload["runtime"], "call_id": call_id, "reused": True},
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    started = time.monotonic()
    jacobians, seq_len, n_valid = compute()
    torch.cuda.synchronize()
    runtime = {
        "seconds": time.monotonic() - started,
        "cuda_allocated_before_bytes": allocated_before,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    payload = {
        "schema_version": 1,
        "call_id": call_id,
        "protocol_fingerprint": protocol_fingerprint,
        "seq_len": seq_len,
        "n_valid_positions": n_valid,
        "runtime": runtime,
        "jacobians": {layer: matrix.float().cpu() for layer, matrix in jacobians.items()},
    }
    _atomic_torch_save(path, payload)
    return payload["jacobians"], seq_len, n_valid, {
        **runtime,
        "call_id": call_id,
        "reused": False,
    }


def _query_positions(position_mask: torch.Tensor) -> tuple[int, int]:
    valid = position_mask.nonzero(as_tuple=True)[0]
    return int(valid[len(valid) // 3]), int(valid[2 * len(valid) // 3])


def _target_sum_for_query_intervention(
    lens_model: Any,
    input_ids: torch.Tensor,
    *,
    target_module: nn.Module,
    position_mask: torch.Tensor,
    query_position: int,
    source_module: nn.Module | None = None,
    component: torch.Tensor | None = None,
    scale: float = 0.0,
) -> torch.Tensor:
    captured: dict[str, torch.Tensor] = {}

    def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        del module, inputs
        if component is None:
            return output
        shift = torch.zeros_like(output)
        shift[:, query_position, :] = scale * component.to(output)
        return output + shift

    def capture(module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        tensor = output if torch.is_tensor(output) else output[0]
        device_mask = position_mask.to(tensor.device)
        captured["target"] = (
            tensor[:, device_mask, :].sum(dim=1).detach().float().cpu()
        )

    handles = [target_module.register_forward_hook(capture)]
    if source_module is not None:
        handles.append(source_module.register_forward_hook(perturb))
    try:
        with torch.no_grad():
            lens_model.forward(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    if "target" not in captured:
        raise RuntimeError("target block did not fire")
    return captured["target"].squeeze(0)


def _centered_unembedding_metrics(
    prediction: torch.Tensor,
    empirical: torch.Tensor,
    unembedding: torch.Tensor,
) -> dict[str, float]:
    with torch.no_grad():
        predicted_scores = prediction.to(unembedding) @ unembedding.T
        empirical_scores = empirical.to(unembedding) @ unembedding.T
        predicted_scores -= predicted_scores.mean()
        empirical_scores -= empirical_scores.mean()
        metrics = _prediction_metrics(predicted_scores, empirical_scores)
    return {
        "centered_unembedding_relative_l2_error": metrics["relative_l2_error"],
        "centered_unembedding_cosine": metrics["cosine"],
        "centered_unembedding_prediction_l2_norm": metrics[
            "prediction_l2_norm"
        ],
        "centered_unembedding_empirical_l2_norm": metrics["empirical_l2_norm"],
    }


def _components_for_block(
    *,
    hf_model: nn.Module,
    input_ids: torch.Tensor,
    position_mask: torch.Tensor,
    block_id: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    captured, patterns = _capture_components(hf_model, input_ids, SOURCE_LAYERS)
    d_model = hf_model.config.n_embd
    n_heads = hf_model.config.n_head
    head_dim = d_model // n_heads
    queries = _query_positions(position_mask)
    identities: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    uniform_directions: list[dict[str, Any]] = []

    for layer in SOURCE_LAYERS:
        block = hf_model.transformer.h[layer]
        tensors = captured[layer]
        resid_metrics = _tensor_identity_metrics(
            tensors["resid_mid"],
            tensors["resid_pre"] + tensors["c_proj_output"],
        )
        _require_identity(f"{block_id} layer {layer} resid_mid", resid_metrics)
        head_results = head_results_from_c_proj_input(
            tensors["c_proj_input"], block.attn.c_proj.weight.detach(), n_heads
        )
        projection_metrics = _tensor_identity_metrics(
            tensors["c_proj_output"],
            head_results.sum(dim=2) + block.attn.c_proj.bias.detach(),
        )
        _require_identity(
            f"{block_id} layer {layer} head sum", projection_metrics
        )
        _, _, value_projection = tensors["qkv"].split(d_model, dim=-1)
        values = value_projection.reshape(1, MAX_SEQ_LEN, n_heads, head_dim)
        output_weights = block.attn.c_proj.weight.detach().reshape(
            n_heads, head_dim, d_model
        )

        high_head = HEADS[layer][0]
        device_mask = position_mask.to(head_results.device)
        high_direction = head_results[0, device_mask, high_head].mean(dim=0)
        high_norm = torch.linalg.vector_norm(high_direction)
        if not torch.isfinite(high_norm) or float(high_norm) == 0.0:
            raise RuntimeError(
                f"zero/nonfinite uniform direction {block_id}/{layer}/{high_head}"
            )
        generator = torch.Generator(device="cpu")
        block_offset = list(BLOCK_SPECS).index(block_id)
        generator.manual_seed(SEED + 1000 * block_offset + layer)
        gaussian = torch.randn(d_model, generator=generator).to(high_direction)
        gaussian.mul_(high_norm / torch.linalg.vector_norm(gaussian))
        uniform_directions.extend(
            [
                {
                    "block_id": block_id,
                    "layer": layer,
                    "direction_kind": "mean_high_head",
                    "head": high_head,
                    "l2_norm": float(high_norm.item()),
                    "tensor": high_direction,
                },
                {
                    "block_id": block_id,
                    "layer": layer,
                    "direction_kind": "seeded_norm_matched_gaussian",
                    "head": None,
                    "l2_norm": float(torch.linalg.vector_norm(gaussian).item()),
                    "tensor": gaussian,
                },
            ]
        )

        for head_rank, head in enumerate(HEADS[layer]):
            head_label = "high" if head_rank == 0 else "low"
            edges = edge_writes_for_head(
                patterns[layer][:, head], values[:, :, head], output_weights[head]
            )
            edge_metrics = _tensor_identity_metrics(
                edges.sum(dim=2), head_results[:, :, head]
            )
            _require_identity(
                f"{block_id} layer {layer} head {head} edges", edge_metrics
            )
            identities.append(
                {
                    "block_id": block_id,
                    "layer": layer,
                    "head": head,
                    "head_label": head_label,
                    "resid_mid_max_abs_error": resid_metrics["max_abs_error"],
                    "head_sum_max_abs_error": projection_metrics["max_abs_error"],
                    "edge_sum_max_abs_error": edge_metrics["max_abs_error"],
                }
            )
            for query_slot, query in enumerate(queries, start=1):
                causal_pattern = patterns[layer][0, head, query, : query + 1]
                query_edges = edges[0, query, : query + 1]
                max_attention_source = int(torch.argmax(causal_pattern))
                max_edge_source = int(
                    torch.argmax(torch.linalg.vector_norm(query_edges, dim=1))
                )
                specifications = [
                    ("whole_head", None, head_results[0, query, head])
                ]
                if max_attention_source == max_edge_source:
                    specifications.append(
                        (
                            "max_attention_and_edge_norm_edge",
                            max_attention_source,
                            query_edges[max_attention_source],
                        )
                    )
                else:
                    specifications.extend(
                        [
                            (
                                "max_attention_edge",
                                max_attention_source,
                                query_edges[max_attention_source],
                            ),
                            (
                                "max_edge_norm_edge",
                                max_edge_source,
                                query_edges[max_edge_source],
                            ),
                        ]
                    )
                for kind, source, vector in specifications:
                    norm = torch.linalg.vector_norm(vector)
                    if not torch.isfinite(norm) or float(norm) == 0.0:
                        raise RuntimeError(
                            f"zero/nonfinite component {block_id}/{layer}/{head}/{query}/{kind}"
                        )
                    components.append(
                        {
                            "block_id": block_id,
                            "layer": layer,
                            "head": head,
                            "head_label": head_label,
                            "query_slot": query_slot,
                            "query_position": query,
                            "query_token_id": int(input_ids[0, query]),
                            "component_kind": kind,
                            "source_position": source,
                            "source_token_id": (
                                None if source is None else int(input_ids[0, source])
                            ),
                            "attention_probability": (
                                None
                                if source is None
                                else float(causal_pattern[source].item())
                            ),
                            "component_l2_norm": float(norm.item()),
                            "tensor": vector,
                        }
                    )
    return identities, components, uniform_directions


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

    raw_sentences = sentences_path.read_bytes()
    sentences = json.loads(raw_sentences)
    if not isinstance(sentences, list) or not all(isinstance(x, str) for x in sentences):
        raise ValueError("sentence corpus must be a JSON list of strings")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    blocks = _build_blocks(sentences, tokenizer)
    corpus_hash = hashlib.sha256(raw_sentences).hexdigest()
    protocol_fingerprint = _fingerprint(blocks, corpus_hash)

    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to("cuda")
    hf_model.eval()
    if (
        type(hf_model).__name__ != "GPT2LMHeadModel"
        or hf_model.config.n_layer != 12
        or hf_model.config.n_head != 12
        or hf_model.config.n_embd != 768
    ):
        raise ValueError("experiment is fixed to GPT-2-small")
    lens_model = from_hf(hf_model, tokenizer, compile=False, force_bos=False)

    config = {
        "schema_version": 1,
        "protocol_fingerprint": protocol_fingerprint,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "corpus_path": str(sentences_path),
        "corpus_sha256": corpus_hash,
        "source_layers": list(SOURCE_LAYERS),
        "target_layer": TARGET_LAYER,
        "heads": {str(layer): list(heads) for layer, heads in HEADS.items()},
        "dim_batch": DIM_BATCH,
        "skip_first": SKIP_FIRST,
        "max_seq_len": MAX_SEQ_LEN,
        "q_rule": ["valid[len(valid)//3]", "valid[2*len(valid)//3]"],
        "central_epsilon": CENTRAL_EPSILON,
        "uniform_calibration_epsilons": list(UNIFORM_CALIBRATION_EPSILONS),
        "removal_scales": list(REMOVAL_SCALES),
        "blocks": {
            key: {field: value for field, value in block.items() if field != "text"}
            for key, block in blocks.items()
        },
    }
    config_path = output_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        if existing.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError("existing output directory has a different protocol")
    _atomic_json(config_path, config)

    checkpoints = output_dir / "checkpoints"
    progress: list[dict[str, Any]] = []
    train_mid_by_block: dict[str, dict[int, torch.Tensor]] = {}
    validation_mid: dict[str, dict[int, torch.Tensor]] = {}
    train_post_by_block: dict[str, dict[int, torch.Tensor]] = {}

    for block_id, block in blocks.items():
        prompt = block["text"]
        expected_ids = torch.tensor(block["token_ids"], device="cuda")[None, :]
        actual_ids = lens_model.encode(prompt, max_length=MAX_SEQ_LEN)
        if not torch.equal(actual_ids, expected_ids):
            raise RuntimeError(f"token IDs changed for {block_id}")
        split = block["split"]
        if split == "train":
            call_id = f"post_train_{block_id}"
            matrices, seq_len, n_valid, runtime = _checkpointed_jacobian(
                path=checkpoints / f"{call_id}.pt",
                call_id=call_id,
                protocol_fingerprint=protocol_fingerprint,
                compute=lambda p=prompt: jacobian_for_prompt(
                    lens_model,
                    p,
                    source_layers=SOURCE_LAYERS,
                    target_layer=TARGET_LAYER,
                    dim_batch=DIM_BATCH,
                    max_seq_len=MAX_SEQ_LEN,
                    skip_first=SKIP_FIRST,
                ),
            )
            train_post_by_block[block_id] = matrices
            progress.append({**runtime, "seq_len": seq_len, "n_valid": n_valid})
            _atomic_json(output_dir / "jacobian_progress.json", progress)

        destination = train_mid_by_block if split == "train" else validation_mid
        destination[block_id] = {}
        for layer in SOURCE_LAYERS:
            call_id = f"mid_{split}_{block_id}_layer{layer}"

            def compute_mid(
                p: str = prompt, layer_index: int = layer
            ) -> tuple[dict[int, torch.Tensor], int, int]:
                matrix, seq_len, n_valid = jacobian_for_prompt_at_module(
                    lens_model,
                    p,
                    hf_model.transformer.h[layer_index].ln_2,
                    source_at="input",
                    target_layer=TARGET_LAYER,
                    dim_batch=DIM_BATCH,
                    max_seq_len=MAX_SEQ_LEN,
                    skip_first=SKIP_FIRST,
                )
                return {layer_index: matrix}, seq_len, n_valid

            matrices, seq_len, n_valid, runtime = _checkpointed_jacobian(
                path=checkpoints / f"{call_id}.pt",
                call_id=call_id,
                protocol_fingerprint=protocol_fingerprint,
                compute=compute_mid,
            )
            destination[block_id][layer] = matrices[layer]
            progress.append({**runtime, "seq_len": seq_len, "n_valid": n_valid})
            _atomic_json(output_dir / "jacobian_progress.json", progress)
            torch.cuda.empty_cache()

    fit_ids = [key for key, block in blocks.items() if block["split"] == "train"]
    train_mid = {
        layer: torch.stack([train_mid_by_block[key][layer] for key in fit_ids]).mean(0)
        for layer in SOURCE_LAYERS
    }
    train_post = {
        layer: torch.stack([train_post_by_block[key][layer] for key in fit_ids]).mean(0)
        for layer in SOURCE_LAYERS
    }
    _atomic_torch_save(
        output_dir / "train_mid_matrices.pt",
        {"protocol_fingerprint": protocol_fingerprint, "jacobians": train_mid},
    )
    _atomic_torch_save(
        output_dir / "validation_mid_matrices.pt",
        {"protocol_fingerprint": protocol_fingerprint, "jacobians": validation_mid},
    )
    _atomic_torch_save(
        output_dir / "train_post_matrices.pt",
        {"protocol_fingerprint": protocol_fingerprint, "jacobians": train_post},
    )

    matrix_rows: list[dict[str, Any]] = []
    matrix_pairs = [
        ("fit_a_vs_fit_b", train_mid_by_block["fit_a"], train_mid_by_block["fit_b"]),
        ("validation_a_vs_validation_b", validation_mid["validation_a"], validation_mid["validation_b"]),
        ("train_vs_validation_a", train_mid, validation_mid["validation_a"]),
        ("train_vs_validation_b", train_mid, validation_mid["validation_b"]),
        ("train_mid_vs_train_post", train_mid, train_post),
    ]
    for comparison_name, left_map, right_map in matrix_pairs:
        for layer in SOURCE_LAYERS:
            matrix_rows.append(
                {
                    "comparison": comparison_name,
                    "layer": layer,
                    **_matrix_comparison(left_map[layer], right_map[layer]),
                }
            )
    _atomic_csv(output_dir / "jacobian_matrix_metrics.csv", matrix_rows)

    calibration_prompt = blocks["fit_a"]["text"]
    calibration_id = "cproj_fit_a_layer6"

    def compute_calibration() -> tuple[dict[int, torch.Tensor], int, int]:
        matrix, seq_len, n_valid = jacobian_for_prompt_at_module(
            lens_model,
            calibration_prompt,
            hf_model.transformer.h[CALIBRATION_LAYER].attn.c_proj,
            source_at="output",
            target_layer=TARGET_LAYER,
            dim_batch=DIM_BATCH,
            max_seq_len=MAX_SEQ_LEN,
            skip_first=SKIP_FIRST,
        )
        return {CALIBRATION_LAYER: matrix}, seq_len, n_valid

    calibration_map, seq_len, n_valid, runtime = _checkpointed_jacobian(
        path=checkpoints / f"{calibration_id}.pt",
        call_id=calibration_id,
        protocol_fingerprint=protocol_fingerprint,
        compute=compute_calibration,
    )
    progress.append({**runtime, "seq_len": seq_len, "n_valid": n_valid})
    _atomic_json(output_dir / "jacobian_progress.json", progress)
    calibration_metrics = _matrix_comparison(
        train_mid_by_block["fit_a"][CALIBRATION_LAYER],
        calibration_map[CALIBRATION_LAYER],
    )
    gate_passed = bool(
        calibration_metrics["matrix_cosine"] >= CALIBRATION_MIN_COSINE
        and calibration_metrics["relative_frobenius_difference_to_resid_mid"]
        <= CALIBRATION_MAX_RELATIVE_FROBENIUS
        and calibration_metrics["max_abs_difference"] <= CALIBRATION_MAX_ABS
    )
    gate = {
        "passed": gate_passed,
        "comparison": "fit_a layer-6 resid_mid versus eval c_proj output",
        "metrics": calibration_metrics,
        "thresholds": {
            "min_matrix_cosine": CALIBRATION_MIN_COSINE,
            "max_relative_frobenius": CALIBRATION_MAX_RELATIVE_FROBENIUS,
            "max_abs_difference": CALIBRATION_MAX_ABS,
        },
    }
    _atomic_json(output_dir / "calibration_gate.json", gate)
    if not gate_passed:
        raise RuntimeError("c_proj/resid_mid calibration gate failed; cases withheld")

    identity_rows: list[dict[str, Any]] = []
    uniform_rows: list[dict[str, Any]] = []
    intervention_rows: list[dict[str, Any]] = []
    intervention_vectors: list[dict[str, Any]] = []
    unembedding = hf_model.lm_head.weight.detach()
    validation_ids = [
        key for key, block in blocks.items() if block["split"] == "validation"
    ]
    prepared: dict[str, dict[str, Any]] = {}
    validation_peak = 0

    # Calibrate the estimator's exact position reduction before producing any
    # single-position head/edge comparisons.  A uniform c_proj-output shift is
    # the eval-mode equivalent of a uniform ln_2-input shift, and target means
    # exactly match the fitted Jacobian's source/target reduction.
    for block_id in validation_ids:
        torch.cuda.reset_peak_memory_stats()
        input_ids = lens_model.encode(blocks[block_id]["text"], max_length=MAX_SEQ_LEN)
        position_mask = valid_position_mask(MAX_SEQ_LEN, skip_first=SKIP_FIRST)
        identities, components, uniform_directions = _components_for_block(
            hf_model=hf_model,
            input_ids=input_ids,
            position_mask=position_mask,
            block_id=block_id,
        )
        identity_rows.extend(identities)
        target_module = hf_model.transformer.h[TARGET_LAYER]
        for direction_record in uniform_directions:
            layer = direction_record["layer"]
            direction = direction_record["tensor"]
            prediction = transport_residual(
                direction.float().cpu(), validation_mid[block_id][layer]
            )
            empirical_by_epsilon: dict[float, torch.Tensor] = {}
            metadata = {
                key: value
                for key, value in direction_record.items()
                if key != "tensor"
            }
            for epsilon in UNIFORM_CALIBRATION_EPSILONS:
                empirical = _central_difference(
                    lens_model,
                    input_ids,
                    source_module=hf_model.transformer.h[layer].attn.c_proj,
                    target_module=target_module,
                    position_mask=position_mask,
                    direction=direction,
                    epsilon=epsilon,
                )
                empirical_by_epsilon[epsilon] = empirical
                metrics = _prediction_metrics(prediction, empirical)
                row_passed = bool(
                    metrics["cosine"] >= UNIFORM_CALIBRATION_MIN_COSINE
                    and metrics["relative_l2_error"]
                    <= UNIFORM_CALIBRATION_MAX_RELATIVE_L2
                )
                uniform_rows.append(
                    {
                        **metadata,
                        "comparison": "prompt_mid_prediction",
                        "epsilon": epsilon,
                        "relative_l2_error": metrics["relative_l2_error"],
                        "cosine": metrics["cosine"],
                        "prediction_l2_norm": metrics["prediction_l2_norm"],
                        "empirical_l2_norm": metrics["empirical_l2_norm"],
                        "passed": row_passed,
                    }
                )
            epsilon_metrics = _prediction_metrics(
                empirical_by_epsilon[UNIFORM_CALIBRATION_EPSILONS[0]],
                empirical_by_epsilon[UNIFORM_CALIBRATION_EPSILONS[1]],
            )
            epsilon_passed = bool(
                epsilon_metrics["cosine"] >= UNIFORM_CALIBRATION_MIN_COSINE
                and epsilon_metrics["relative_l2_error"]
                <= UNIFORM_CALIBRATION_MAX_RELATIVE_L2
            )
            uniform_rows.append(
                {
                    **metadata,
                    "comparison": "epsilon_consistency_0.01_vs_0.05",
                    "epsilon": None,
                    "relative_l2_error": epsilon_metrics["relative_l2_error"],
                    "cosine": epsilon_metrics["cosine"],
                    "prediction_l2_norm": epsilon_metrics["prediction_l2_norm"],
                    "empirical_l2_norm": epsilon_metrics["empirical_l2_norm"],
                    "passed": epsilon_passed,
                }
            )
        prepared[block_id] = {
            "input_ids": input_ids,
            "position_mask": position_mask,
            "components": components,
        }
        validation_peak = max(validation_peak, torch.cuda.max_memory_allocated())
        _atomic_csv(output_dir / "reconstruction_identities.csv", identity_rows)
        _atomic_csv(output_dir / "uniform_calibration.csv", uniform_rows)

    uniform_gate_passed = bool(uniform_rows) and all(
        bool(row["passed"]) for row in uniform_rows
    )
    gate = {
        "passed": bool(gate_passed and uniform_gate_passed),
        "site_equivalence": gate,
        "uniform_position": {
            "passed": uniform_gate_passed,
            "rows": len(uniform_rows),
            "thresholds": {
                "min_cosine": UNIFORM_CALIBRATION_MIN_COSINE,
                "max_relative_l2": UNIFORM_CALIBRATION_MAX_RELATIVE_L2,
            },
        },
    }
    _atomic_json(output_dir / "calibration_gate.json", gate)
    if not gate["passed"]:
        raise RuntimeError("uniform-position Jacobian calibration failed; cases withheld")

    # The fitted matrix averages single-source derivatives over valid positions.
    # For each particular q, therefore, compare it with the empirical change in
    # the sum of all valid target residuals (never only target position q).
    for block_id in validation_ids:
        input_ids = prepared[block_id]["input_ids"]
        position_mask = prepared[block_id]["position_mask"]
        components = prepared[block_id]["components"]
        target_module = hf_model.transformer.h[TARGET_LAYER]
        baselines = {
            query: _target_sum_for_query_intervention(
                lens_model,
                input_ids,
                target_module=target_module,
                position_mask=position_mask,
                query_position=query,
            )
            for query in _query_positions(position_mask)
        }
        for component_record in components:
            layer = component_record["layer"]
            query = component_record["query_position"]
            vector = component_record["tensor"]
            source_module = hf_model.transformer.h[layer].attn.c_proj
            plus = _target_sum_for_query_intervention(
                lens_model,
                input_ids,
                source_module=source_module,
                target_module=target_module,
                position_mask=position_mask,
                query_position=query,
                component=vector,
                scale=CENTRAL_EPSILON,
            )
            minus = _target_sum_for_query_intervention(
                lens_model,
                input_ids,
                source_module=source_module,
                target_module=target_module,
                position_mask=position_mask,
                query_position=query,
                component=vector,
                scale=-CENTRAL_EPSILON,
            )
            actuals = [
                ("central_derivative", 1.0, (plus - minus) / (2 * CENTRAL_EPSILON))
            ]
            for scale in REMOVAL_SCALES:
                intervened = _target_sum_for_query_intervention(
                    lens_model,
                    input_ids,
                    source_module=source_module,
                    target_module=target_module,
                    position_mask=position_mask,
                    query_position=query,
                    component=vector,
                    scale=scale,
                )
                actuals.append(
                    (f"removal_{scale:g}", scale, intervened - baselines[query])
                )

            base_predictions = {
                "train_mid": transport_residual(vector.float().cpu(), train_mid[layer]),
                "prompt_mid": transport_residual(
                    vector.float().cpu(), validation_mid[block_id][layer]
                ),
                "train_post": transport_residual(vector.float().cpu(), train_post[layer]),
                "identity": vector.float().cpu(),
            }
            metadata = {
                key: value
                for key, value in component_record.items()
                if key != "tensor"
            }
            for intervention_kind, prediction_scale, empirical in actuals:
                for predictor, base_prediction in base_predictions.items():
                    prediction = prediction_scale * base_prediction
                    residual_metrics = _prediction_metrics(prediction, empirical)
                    lexical_metrics = _centered_unembedding_metrics(
                        prediction, empirical, unembedding
                    )
                    empirical_norm = max(
                        residual_metrics["empirical_l2_norm"],
                        torch.finfo(torch.float32).tiny,
                    )
                    sign_agreement = float(
                        (
                            torch.sign(prediction.float().cpu())
                            == torch.sign(empirical.float().cpu())
                        )
                        .float()
                        .mean()
                        .item()
                    )
                    row = {
                        **metadata,
                        "intervention_kind": intervention_kind,
                        "intervention_scale": (
                            CENTRAL_EPSILON
                            if intervention_kind == "central_derivative"
                            else prediction_scale
                        ),
                        "predictor": predictor,
                        "residual_relative_l2_error": residual_metrics[
                            "relative_l2_error"
                        ],
                        "residual_cosine": residual_metrics["cosine"],
                        "residual_prediction_l2_norm": residual_metrics[
                            "prediction_l2_norm"
                        ],
                        "residual_empirical_l2_norm": residual_metrics[
                            "empirical_l2_norm"
                        ],
                        "residual_prediction_to_empirical_norm_ratio": (
                            residual_metrics["prediction_l2_norm"] / empirical_norm
                        ),
                        "residual_coordinate_sign_agreement": sign_agreement,
                        **lexical_metrics,
                    }
                    intervention_rows.append(row)
                    intervention_vectors.append(
                        {
                            "identity": {
                                key: row[key]
                                for key in (
                                    "block_id",
                                    "layer",
                                    "head",
                                    "query_position",
                                    "component_kind",
                                    "source_position",
                                    "intervention_kind",
                                    "predictor",
                                )
                            },
                            "component": vector.detach().float().cpu(),
                            "prediction": prediction.detach().float().cpu(),
                            "empirical": empirical.detach().float().cpu(),
                        }
                    )
        validation_peak = max(validation_peak, torch.cuda.max_memory_allocated())
        _atomic_csv(output_dir / "intervention_metrics.csv", intervention_rows)
        _atomic_torch_save(
            output_dir / "intervention_vectors.pt",
            {
                "protocol_fingerprint": protocol_fingerprint,
                "vectors": intervention_vectors,
            },
        )
        del components
        torch.cuda.empty_cache()

    summary = {
        "schema_version": 1,
        "protocol_fingerprint": protocol_fingerprint,
        "calibration_gate": gate,
        "case_metrics_interpretable": True,
        "counts": {
            "jacobian_calls": len(progress),
            "jacobian_matrix_metric_rows": len(matrix_rows),
            "identity_rows": len(identity_rows),
            "uniform_calibration_rows": len(uniform_rows),
            "intervention_metric_rows": len(intervention_rows),
            "intervention_vector_rows": len(intervention_vectors),
        },
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "validation_peak_allocated_bytes": validation_peak,
            "max_jacobian_peak_allocated_bytes": max(
                row["cuda_peak_allocated_bytes"] for row in progress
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
            "calibration_gate": str(output_dir / "calibration_gate.json"),
            "jacobian_progress": str(output_dir / "jacobian_progress.json"),
            "jacobian_matrix_metrics": str(
                output_dir / "jacobian_matrix_metrics.csv"
            ),
            "train_mid_matrices": str(output_dir / "train_mid_matrices.pt"),
            "validation_mid_matrices": str(output_dir / "validation_mid_matrices.pt"),
            "train_post_matrices": str(output_dir / "train_post_matrices.pt"),
            "reconstruction_identities": str(output_dir / "reconstruction_identities.csv"),
            "uniform_calibration": str(output_dir / "uniform_calibration.csv"),
            "intervention_metrics": str(output_dir / "intervention_metrics.csv"),
            "intervention_vectors": str(output_dir / "intervention_vectors.pt"),
        },
    }
    _atomic_json(output_dir / "summary.json", summary)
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
        Path(artifact_value) / "gpt2_jacobian_generalization_gpu_20260811_001"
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
