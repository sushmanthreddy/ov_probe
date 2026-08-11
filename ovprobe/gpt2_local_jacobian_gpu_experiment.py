"""Position-local exact-site Jacobians for the GPT-2 OV intervention pilot.

This follow-up reuses the fixed validation prompts, central-difference vectors,
and average Jacobians from the generalization experiment.  It makes exactly one
joint multi-source autograd call per validation prompt, retaining both the
source-position-local Jacobians at q=31/47 and the original all-position mean.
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
from jlens.fitting import valid_position_mask
from jlens.hf import from_hf
from jlens.hooks import ActivationRecorder
from transformers import AutoModelForCausalLM, AutoTokenizer

from ovprobe.gpt2_jacobian_generalization_gpu_experiment import (
    BLOCK_SPECS,
    CALIBRATION_MAX_ABS,
    CALIBRATION_MAX_RELATIVE_FROBENIUS,
    CALIBRATION_MIN_COSINE,
    CENTRAL_EPSILON,
    DIM_BATCH,
    MAX_SEQ_LEN,
    SKIP_FIRST,
    SOURCE_LAYERS,
    TARGET_LAYER,
    _atomic_csv,
    _atomic_json,
    _atomic_torch_save,
    _build_blocks,
    _fingerprint,
)
from ovprobe.gpt2_jacobian_gpu_experiment import (
    MODEL_ID,
    MODEL_REVISION,
    SEED,
    _prediction_metrics,
)
from ovprobe.source_site import SourceActivationRecorder, transport_residual


PRIOR_PROTOCOL_FINGERPRINT = (
    "1fa5313a212e31a14c7309f4a2d9e4d522898527e01e5720ffc254b7fb107eb3"
)
VALIDATION_BLOCKS = ("validation_a", "validation_b")
QUERY_POSITIONS = (31, 47)
ORACLE_MIN_LAYER_MEDIAN_COSINE = 0.99
ORACLE_MAX_LAYER_MEDIAN_RELATIVE_L2 = 0.05
ORACLE_CASE_MIN_COSINE = 0.95
ORACLE_CASE_MAX_RELATIVE_L2 = 0.10
ORACLE_MIN_CASE_PASS_FRACTION = 0.90


def _local_protocol_fingerprint(
    blocks: dict[str, dict[str, Any]], corpus_hash: str
) -> str:
    payload = {
        "kind": "gpt2_local_jacobian_gpu",
        "prior_protocol_fingerprint": PRIOR_PROTOCOL_FINGERPRINT,
        "base_protocol_fingerprint": _fingerprint(blocks, corpus_hash),
        "validation_blocks": VALIDATION_BLOCKS,
        "source_layers": SOURCE_LAYERS,
        "target_layer": TARGET_LAYER,
        "query_positions": QUERY_POSITIONS,
        "dim_batch": DIM_BATCH,
        "max_seq_len": MAX_SEQ_LEN,
        "skip_first": SKIP_FIRST,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _joint_local_jacobians(
    lens_model: Any,
    prompt: str,
    source_modules: dict[int, torch.nn.Module],
) -> tuple[
    dict[int, dict[int, torch.Tensor]],
    dict[int, torch.Tensor],
    int,
    int,
]:
    """Fit q-local and mean Jacobians in one forward/backward graph."""
    input_ids = lens_model.encode(prompt, max_length=MAX_SEQ_LEN)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"unexpected encoded shape {tuple(input_ids.shape)}")
    seq_len = int(input_ids.shape[1])
    mask = valid_position_mask(seq_len, skip_first=SKIP_FIRST)
    valid = mask.nonzero(as_tuple=True)[0]
    expected_queries = (
        int(valid[len(valid) // 3]),
        int(valid[2 * len(valid) // 3]),
    )
    if expected_queries != QUERY_POSITIONS:
        raise RuntimeError(
            f"query positions changed: {expected_queries} != {QUERY_POSITIONS}"
        )

    d_model = int(lens_model.d_model)
    local = {
        layer: {
            query: torch.zeros(d_model, d_model, dtype=torch.float32)
            for query in QUERY_POSITIONS
        }
        for layer in SOURCE_LAYERS
    }
    means = {
        layer: torch.zeros(d_model, d_model, dtype=torch.float32)
        for layer in SOURCE_LAYERS
    }
    n_passes = math.ceil(d_model / DIM_BATCH)

    with ExitStack() as stack:
        recorders = {
            layer: stack.enter_context(
                SourceActivationRecorder(source_modules[layer], source_at="input")
            )
            for layer in SOURCE_LAYERS
        }
        target_recorder = stack.enter_context(
            ActivationRecorder(lens_model.layers, at=[TARGET_LAYER])
        )
        stack.enter_context(torch.enable_grad())
        lens_model.forward(input_ids.expand(DIM_BATCH, -1))
        sources = [recorders[layer].activation for layer in SOURCE_LAYERS]
        if TARGET_LAYER not in target_recorder.activations:
            raise RuntimeError("target layer did not fire")
        target = target_recorder.activations[TARGET_LAYER]
        expected_shape = (DIM_BATCH, seq_len, d_model)
        if tuple(target.shape) != expected_shape:
            raise RuntimeError(
                f"target shape {tuple(target.shape)} != {expected_shape}"
            )
        for layer, source in zip(SOURCE_LAYERS, sources, strict=True):
            if tuple(source.shape) != expected_shape:
                raise RuntimeError(
                    f"layer {layer} source shape {tuple(source.shape)} "
                    f"!= {expected_shape}"
                )

        target_valid = valid.to(target.device)
        batch = torch.arange(DIM_BATCH, device=target.device)
        cotangent = torch.zeros_like(target)
        for pass_index, dim_start in enumerate(range(0, d_model, DIM_BATCH)):
            n_dims = min(DIM_BATCH, d_model - dim_start)
            cotangent.zero_()
            cotangent[
                batch[:n_dims, None],
                target_valid[None, :],
                dim_start + batch[:n_dims, None],
            ] = 1.0
            grads = torch.autograd.grad(
                outputs=target,
                inputs=sources,
                grad_outputs=cotangent,
                retain_graph=(pass_index < n_passes - 1),
            )
            for layer, grad in zip(SOURCE_LAYERS, grads, strict=True):
                source_valid = valid.to(grad.device, non_blocking=True)
                means[layer][dim_start : dim_start + n_dims] = (
                    grad[:n_dims, source_valid, :].float().mean(dim=1).cpu()
                )
                for query in QUERY_POSITIONS:
                    local[layer][query][dim_start : dim_start + n_dims] = (
                        grad[:n_dims, query, :].float().cpu()
                    )
            del grads

    return local, means, seq_len, int(mask.sum())


def _checkpointed_local_call(
    *,
    path: Path,
    call_id: str,
    protocol_fingerprint: str,
    compute: Callable[
        [],
        tuple[
            dict[int, dict[int, torch.Tensor]],
            dict[int, torch.Tensor],
            int,
            int,
        ],
    ],
) -> tuple[
    dict[int, dict[int, torch.Tensor]],
    dict[int, torch.Tensor],
    int,
    int,
    dict[str, Any],
]:
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("call_id") != call_id:
            raise RuntimeError(f"checkpoint call mismatch at {path}")
        if payload.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError(f"checkpoint protocol mismatch at {path}")
        return (
            payload["local_jacobians"],
            payload["mean_jacobians"],
            int(payload["seq_len"]),
            int(payload["n_valid_positions"]),
            {**payload["runtime"], "call_id": call_id, "reused": True},
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    local, means, seq_len, n_valid = compute()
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
        "n_valid_positions": n_valid,
        "runtime": runtime,
        "local_jacobians": local,
        "mean_jacobians": means,
    }
    _atomic_torch_save(path, payload)
    return local, means, seq_len, n_valid, {
        **runtime,
        "call_id": call_id,
        "reused": False,
    }


def _matrix_metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    metrics = _prediction_metrics(left, right)
    return {
        "relative_frobenius_difference_to_right": metrics["relative_l2_error"],
        "matrix_cosine": metrics["cosine"],
        "max_abs_difference": metrics["max_abs_error"],
        "left_frobenius_norm": metrics["prediction_l2_norm"],
        "right_frobenius_norm": metrics["empirical_l2_norm"],
    }


def _load_prior(
    prior_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    config = json.loads((prior_dir / "config.json").read_text())
    if config.get("protocol_fingerprint") != PRIOR_PROTOCOL_FINGERPRINT:
        raise RuntimeError("prior config fingerprint mismatch")
    if float(config.get("central_epsilon")) != CENTRAL_EPSILON:
        raise RuntimeError("prior central epsilon mismatch")
    validation = torch.load(
        prior_dir / "validation_mid_matrices.pt", map_location="cpu", weights_only=True
    )
    train = torch.load(
        prior_dir / "train_mid_matrices.pt", map_location="cpu", weights_only=True
    )
    vectors = torch.load(
        prior_dir / "intervention_vectors.pt", map_location="cpu", weights_only=True
    )
    for name, payload in (
        ("validation matrices", validation),
        ("train matrices", train),
        ("intervention vectors", vectors),
    ):
        if payload.get("protocol_fingerprint") != PRIOR_PROTOCOL_FINGERPRINT:
            raise RuntimeError(f"prior {name} fingerprint mismatch")
    central = [
        record
        for record in vectors["vectors"]
        if record["identity"]["intervention_kind"] == "central_derivative"
        and record["identity"]["predictor"] == "prompt_mid"
    ]
    if not central:
        raise RuntimeError("prior artifact has no raw central-difference vectors")
    return config, validation["jacobians"], train["jacobians"], central


def _aggregate(rows: list[dict[str, Any]], predictor: str) -> dict[str, Any]:
    selected = [row for row in rows if row["predictor"] == predictor]
    return {
        "cases": len(selected),
        "median_cosine": statistics.median(row["cosine"] for row in selected),
        "median_relative_l2_error": statistics.median(
            row["relative_l2_error"] for row in selected
        ),
        "case_pass_fraction_at_cosine_0.95_relative_l2_0.10": sum(
            row["cosine"] >= ORACLE_CASE_MIN_COSINE
            and row["relative_l2_error"] <= ORACLE_CASE_MAX_RELATIVE_L2
            for row in selected
        )
        / len(selected),
    }


def run_experiment(
    *,
    sentences_path: Path,
    prior_dir: Path,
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

    prior_config, prompt_means, train_means, central_vectors = _load_prior(prior_dir)
    raw_sentences = sentences_path.read_bytes()
    sentences = json.loads(raw_sentences)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    blocks = _build_blocks(sentences, tokenizer)
    corpus_hash = hashlib.sha256(raw_sentences).hexdigest()
    if _fingerprint(blocks, corpus_hash) != PRIOR_PROTOCOL_FINGERPRINT:
        raise RuntimeError("rebuilt base protocol does not match prior artifact")
    for block_id in VALIDATION_BLOCKS:
        prior_block = prior_config["blocks"][block_id]
        if blocks[block_id]["token_ids"] != prior_block["token_ids"]:
            raise RuntimeError(f"prior token IDs changed for {block_id}")

    protocol_fingerprint = _local_protocol_fingerprint(blocks, corpus_hash)
    config = {
        "schema_version": 1,
        "protocol_fingerprint": protocol_fingerprint,
        "prior_protocol_fingerprint": PRIOR_PROTOCOL_FINGERPRINT,
        "prior_artifact": str(prior_dir.resolve()),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_layers": list(SOURCE_LAYERS),
        "target_layer": TARGET_LAYER,
        "validation_blocks": list(VALIDATION_BLOCKS),
        "query_positions": list(QUERY_POSITIONS),
        "q_rule": ["valid[len(valid)//3]", "valid[2*len(valid)//3]"],
        "dim_batch": DIM_BATCH,
        "max_seq_len": MAX_SEQ_LEN,
        "skip_first": SKIP_FIRST,
        "central_epsilon": CENTRAL_EPSILON,
    }
    config_path = output_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        if existing.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError("existing output directory has a different protocol")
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
    if (
        type(hf_model).__name__ != "GPT2LMHeadModel"
        or hf_model.config.n_layer != 12
        or hf_model.config.n_head != 12
        or hf_model.config.n_embd != 768
    ):
        raise ValueError("experiment is fixed to GPT-2-small")
    lens_model = from_hf(hf_model, tokenizer, compile=False, force_bos=False)

    local_by_block: dict[str, dict[int, dict[int, torch.Tensor]]] = {}
    mean_by_block: dict[str, dict[int, torch.Tensor]] = {}
    progress: list[dict[str, Any]] = []
    checkpoints = output_dir / "checkpoints"
    for block_id in VALIDATION_BLOCKS:
        source_modules = {
            layer: hf_model.transformer.h[layer].ln_2 for layer in SOURCE_LAYERS
        }
        call_id = f"local_{block_id}"
        local, means, seq_len, n_valid, runtime = _checkpointed_local_call(
            path=checkpoints / f"{call_id}.pt",
            call_id=call_id,
            protocol_fingerprint=protocol_fingerprint,
            compute=lambda block=block_id, modules=source_modules: _joint_local_jacobians(
                lens_model, blocks[block]["text"], modules
            ),
        )
        local_by_block[block_id] = local
        mean_by_block[block_id] = means
        progress.append({**runtime, "seq_len": seq_len, "n_valid_positions": n_valid})
        _atomic_json(output_dir / "jacobian_progress.json", progress)
        torch.cuda.empty_cache()

    _atomic_torch_save(
        output_dir / "local_jacobian_matrices.pt",
        {
            "protocol_fingerprint": protocol_fingerprint,
            "local_jacobians": local_by_block,
            "mean_jacobians": mean_by_block,
        },
    )

    matrix_rows: list[dict[str, Any]] = []
    for block_id in VALIDATION_BLOCKS:
        for layer in SOURCE_LAYERS:
            matrix_rows.append(
                {
                    "comparison": "computed_mean_vs_cached_prompt_average",
                    "left_block": block_id,
                    "right_block": block_id,
                    "layer": layer,
                    "left_query": "all_valid_mean",
                    "right_query": "cached_all_valid_mean",
                    **_matrix_metrics(mean_by_block[block_id][layer], prompt_means[block_id][layer]),
                }
            )
            matrix_rows.append(
                {
                    "comparison": "within_prompt_q31_vs_q47",
                    "left_block": block_id,
                    "right_block": block_id,
                    "layer": layer,
                    "left_query": 31,
                    "right_query": 47,
                    **_matrix_metrics(local_by_block[block_id][layer][31], local_by_block[block_id][layer][47]),
                }
            )
            for query in QUERY_POSITIONS:
                for comparison, right_name, right_matrix in (
                    ("local_q_vs_prompt_average", "prompt_average", prompt_means[block_id][layer]),
                    ("local_q_vs_train_average", "train_average", train_means[layer]),
                ):
                    matrix_rows.append(
                        {
                            "comparison": comparison,
                            "left_block": block_id,
                            "right_block": right_name,
                            "layer": layer,
                            "left_query": query,
                            "right_query": "all_valid_mean",
                            **_matrix_metrics(local_by_block[block_id][layer][query], right_matrix),
                        }
                    )
    for layer in SOURCE_LAYERS:
        for query in QUERY_POSITIONS:
            matrix_rows.append(
                {
                    "comparison": "across_prompt_same_q",
                    "left_block": "validation_a",
                    "right_block": "validation_b",
                    "layer": layer,
                    "left_query": query,
                    "right_query": query,
                    **_matrix_metrics(local_by_block["validation_a"][layer][query], local_by_block["validation_b"][layer][query]),
                }
            )
    _atomic_csv(output_dir / "local_jacobian_matrix_metrics.csv", matrix_rows)

    mean_gate_rows = [
        row
        for row in matrix_rows
        if row["comparison"] == "computed_mean_vs_cached_prompt_average"
    ]
    mean_gate_passed = all(
        row["matrix_cosine"] >= CALIBRATION_MIN_COSINE
        and row["relative_frobenius_difference_to_right"]
        <= CALIBRATION_MAX_RELATIVE_FROBENIUS
        and row["max_abs_difference"] <= CALIBRATION_MAX_ABS
        for row in mean_gate_rows
    )
    mean_gate = {
        "passed": mean_gate_passed,
        "rows": len(mean_gate_rows),
        "thresholds": {
            "min_cosine": CALIBRATION_MIN_COSINE,
            "max_relative_frobenius": CALIBRATION_MAX_RELATIVE_FROBENIUS,
            "max_abs_difference": CALIBRATION_MAX_ABS,
        },
    }
    _atomic_json(output_dir / "all_position_mean_gate.json", mean_gate)
    if not mean_gate_passed:
        raise RuntimeError("joint-call all-position mean reconstruction gate failed")

    prediction_rows: list[dict[str, Any]] = []
    prediction_vectors: list[dict[str, Any]] = []
    other_block = {"validation_a": "validation_b", "validation_b": "validation_a"}
    wrong_query = {31: 47, 47: 31}
    for case_index, record in enumerate(central_vectors):
        identity = record["identity"]
        block_id = str(identity["block_id"])
        layer = int(identity["layer"])
        query = int(identity["query_position"])
        if block_id not in VALIDATION_BLOCKS or layer not in SOURCE_LAYERS or query not in QUERY_POSITIONS:
            raise RuntimeError(f"unexpected prior central-vector identity: {identity}")
        component = record["component"].float().cpu()
        empirical = record["empirical"].float().cpu()
        alternate = other_block[block_id]
        wrong = wrong_query[query]
        predictor_matrices = {
            "own_prompt_exact_q": local_by_block[block_id][layer][query],
            "own_prompt_wrong_q": local_by_block[block_id][layer][wrong],
            "other_prompt_same_q": local_by_block[alternate][layer][query],
            "other_prompt_wrong_q": local_by_block[alternate][layer][wrong],
            "prompt_average": prompt_means[block_id][layer],
            "train_average": train_means[layer],
        }
        for predictor, matrix in predictor_matrices.items():
            prediction = transport_residual(component, matrix)
            metrics = _prediction_metrics(prediction, empirical)
            empirical_norm = max(metrics["empirical_l2_norm"], torch.finfo(torch.float32).tiny)
            row = {
                "case_index": case_index,
                "block_id": block_id,
                "layer": layer,
                "head": int(identity["head"]),
                "query_position": query,
                "component_kind": identity["component_kind"],
                "source_position": identity["source_position"],
                "epsilon": CENTRAL_EPSILON,
                "predictor": predictor,
                "relative_l2_error": metrics["relative_l2_error"],
                "cosine": metrics["cosine"],
                "max_abs_error": metrics["max_abs_error"],
                "prediction_l2_norm": metrics["prediction_l2_norm"],
                "empirical_l2_norm": metrics["empirical_l2_norm"],
                "prediction_to_empirical_norm_ratio": metrics["prediction_l2_norm"] / empirical_norm,
            }
            prediction_rows.append(row)
            prediction_vectors.append(
                {
                    "case_index": case_index,
                    "predictor": predictor,
                    "prediction": prediction,
                    "empirical": empirical,
                    "component": component,
                }
            )
    _atomic_csv(output_dir / "local_jacobian_prediction_metrics.csv", prediction_rows)
    _atomic_torch_save(
        output_dir / "local_jacobian_prediction_vectors.pt",
        {"protocol_fingerprint": protocol_fingerprint, "vectors": prediction_vectors},
    )

    predictor_summary = {
        predictor: _aggregate(prediction_rows, predictor)
        for predictor in (
            "own_prompt_exact_q",
            "own_prompt_wrong_q",
            "other_prompt_same_q",
            "other_prompt_wrong_q",
            "prompt_average",
            "train_average",
        )
    }
    oracle = [row for row in prediction_rows if row["predictor"] == "own_prompt_exact_q"]
    layer_gates: dict[str, Any] = {}
    for layer in SOURCE_LAYERS:
        rows = [row for row in oracle if row["layer"] == layer]
        median_cosine = statistics.median(row["cosine"] for row in rows)
        median_relative = statistics.median(row["relative_l2_error"] for row in rows)
        layer_gates[str(layer)] = {
            "cases": len(rows),
            "median_cosine": median_cosine,
            "median_relative_l2_error": median_relative,
            "passed": median_cosine >= ORACLE_MIN_LAYER_MEDIAN_COSINE
            and median_relative <= ORACLE_MAX_LAYER_MEDIAN_RELATIVE_L2,
        }
    case_pass_fraction = sum(
        row["cosine"] >= ORACLE_CASE_MIN_COSINE
        and row["relative_l2_error"] <= ORACLE_CASE_MAX_RELATIVE_L2
        for row in oracle
    ) / len(oracle)
    oracle_gate_passed = all(value["passed"] for value in layer_gates.values()) and (
        case_pass_fraction >= ORACLE_MIN_CASE_PASS_FRACTION
    )
    oracle_gate = {
        "passed": oracle_gate_passed,
        "per_layer": layer_gates,
        "case_pass_fraction": case_pass_fraction,
        "thresholds": {
            "min_layer_median_cosine": ORACLE_MIN_LAYER_MEDIAN_COSINE,
            "max_layer_median_relative_l2": ORACLE_MAX_LAYER_MEDIAN_RELATIVE_L2,
            "case_min_cosine": ORACLE_CASE_MIN_COSINE,
            "case_max_relative_l2": ORACLE_CASE_MAX_RELATIVE_L2,
            "min_case_pass_fraction": ORACLE_MIN_CASE_PASS_FRACTION,
        },
    }
    _atomic_json(output_dir / "oracle_gate.json", oracle_gate)

    summary = {
        "schema_version": 1,
        "protocol_fingerprint": protocol_fingerprint,
        "prior_protocol_fingerprint": PRIOR_PROTOCOL_FINGERPRINT,
        "passed": bool(mean_gate_passed and oracle_gate_passed),
        "all_position_mean_gate": mean_gate,
        "oracle_gate": oracle_gate,
        "predictors": predictor_summary,
        "counts": {
            "joint_jacobian_calls": len(progress),
            "local_jacobian_matrices": len(VALIDATION_BLOCKS) * len(SOURCE_LAYERS) * len(QUERY_POSITIONS),
            "central_cases": len(central_vectors),
            "prediction_rows": len(prediction_rows),
            "matrix_metric_rows": len(matrix_rows),
        },
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "max_peak_allocated_bytes": max(row["cuda_peak_allocated_bytes"] for row in progress),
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
            "matrices": str(output_dir / "local_jacobian_matrices.pt"),
            "matrix_metrics": str(output_dir / "local_jacobian_matrix_metrics.csv"),
            "mean_gate": str(output_dir / "all_position_mean_gate.json"),
            "prediction_metrics": str(output_dir / "local_jacobian_prediction_metrics.csv"),
            "prediction_vectors": str(output_dir / "local_jacobian_prediction_vectors.pt"),
            "oracle_gate": str(output_dir / "oracle_gate.json"),
        },
    }
    _atomic_json(output_dir / "summary.json", summary)
    if not oracle_gate_passed:
        raise RuntimeError("position-local oracle gate failed")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentences", type=Path, default=Path("data/generic_sentences.json"))
    parser.add_argument("--prior-artifact", type=Path)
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
    artifact_root = Path(artifact_value)
    prior_dir = args.prior_artifact or (
        artifact_root / "gpt2_jacobian_generalization_20260811_001"
    )
    output_dir = args.output_dir or (
        artifact_root / "gpt2_local_jacobian_gpu_20260811_001"
    )
    summary = run_experiment(
        sentences_path=args.sentences,
        prior_dir=prior_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
