"""Causal development evaluation for a leakage-safe GPT-2 L10 OV program.

This runner is deliberately limited to the 64 corpus blocks whose role is
``causal_development``.  It rejects ``untouched_final`` and reserve blocks and
has no code path for substituting them.

The generated, SHA-pinned pure-Python artifact has this narrow API::

    SUPPORT_MODE = {0: "query", ..., 11: "mixed"}
    MIXED_SUPPORT_RULE = "maximum_query_or_source_probability"
    FEATURE_NAMES = (...)            # exactly gpt2_l10_context_program.FEATURE_NAMES
    PROGRAM_FINGERPRINT = "..."
    BASIS = "selected_unembedding_rows"

    def selected_support(head: int) -> str: ...
    def predict_row(head: int, row: Mapping[str, float]) -> float: ...
    def predict_static_row(head: int, row: Mapping[str, float]) -> float: ...
    def predict_position_row(head: int, row: Mapping[str, float]) -> float: ...
    def predict_feature_rows(head: int, rows: Sequence[Mapping[str, float]]): ...
    def predict_static_coordinates(head: int, query_position: int): ...
    def predict_position_feature_rows(head: int, rows): ...

Each return value is an attention-normalized signed coordinate: it predicts a
coordinate of ``V_source @ W_O_head`` rather than of the attention-scaled edge.
Each coordinate is a dot product with one raw selected unembedding row; there
is no query-dependent centering offset.  The runner multiplies it by the
observed QK attention probability.  The static and position functions are
train-derived baselines.  Batch functions are used
when present and their scalar counterparts are a checked fallback.  The cyclic
control uses the next head's selected support, feature rows, and predictor.
Artifact code chooses only among the three frozen selectors: ``mixed`` always
means the deterministic top 20 of the elementwise maximum of query/source
pre-L10 logit-lens probabilities.

The central leakage firewall is temporal as well as functional.  GPT-2 of
course computes V and OV internally during an ordinary forward pass.  Before
the global prediction freeze, however, no hook captures, stores, or passes V,
an OV target, or a final-model target to a predictor.  The runner captures only
L10 ``resid_pre`` and QK attention, evaluates all four non-oracle predictors,
writes their checkpoints, and writes a global hash manifest.  Only after that
freeze does a hook expose V or ``c_proj`` state to experiment code.  Final-layer
probabilities are constructed only inside scoring after replacements are fixed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import statistics
import struct
import time
import types
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ovprobe.gpt2_l10_context_program import (
    D_MODEL,
    FEATURE_NAMES,
    MAX_BASIS_CONDITION,
    MAX_Q_ORTHOGONALITY_ERROR,
    MAX_SELECTED_VALUE_RELATIVE_ERROR,
    MAX_SEQ_LEN,
    N_HEADS,
    RANK_RELATIVE_TOLERANCE,
    MIXED_SUPPORT_RULE,
    SUPPORT_MIXED,
    SUPPORT_MODES,
    TOP_K,
    ContextProgramValidityError,
    build_allowed_feature_rows,
    lift_sparse_targets,
    select_support_ids,
)
from ovprobe.gpt2_ov import edge_writes_for_head, head_results_from_c_proj_input


SCHEMA_VERSION = 1
MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
ANALYSIS_NAME = "gpt2-l10-context-sparse-program-causal-development-v1"
CORPUS_PROTOCOL_NAME = "gpt2-l10-context-sparse-program-development-v1"
TARGET_LAYER = 10
QUERY_POSITIONS = (31, 47)
EXPECTED_ROLE = "causal_development"
EXPECTED_BLOCKS = 64
BASIS_NAME = "selected_unembedding_rows"
HEAD_DIM = D_MODEL // N_HEADS
VOCAB_SIZE = 50_257
ARMS = (
    "natural",
    "ablation",
    "context_program",
    "static_baseline",
    "position_baseline",
    "cyclic_wrong_head",
    "exact_amplitude_same_support_oracle",
)
REPLACEMENT_ARMS = ARMS[2:]
PREDICTED_ARMS = ARMS[2:6]
CASES_PER_CHUNK = 8
DEFAULT_BOOTSTRAP_DRAWS = 20_000
DEFAULT_BOOTSTRAP_SEED = 2_026_081_414

MAX_ABSOLUTE_PREDICTION = 1e6
MAX_REALIZED_SHIFT_ABSOLUTE_ERROR = 1e-3
MAX_REALIZED_SHIFT_RELATIVE_L2_ERROR = 5e-7
MAX_SAME_BATCH_NATURAL_ABSOLUTE_ERROR = 1e-7
MAX_SAME_BATCH_NATURAL_RELATIVE_L2_ERROR = 1e-8
MAX_NATURAL_HIDDEN_ABSOLUTE_ERROR = 1e-2
MAX_NATURAL_HIDDEN_RELATIVE_L2_ERROR = 1e-5
MIN_NATURAL_HIDDEN_COSINE = 0.999999
MAX_ALLOWED_TARGET_RESID_PRE_ABSOLUTE_ERROR = 0.0
MAX_ALLOWED_TARGET_ATTENTION_ABSOLUTE_ERROR = 0.0
MIN_FINITE_ENERGY = 1e-24
MIN_KL_DENOMINATOR = 1e-15
IDENTITY_MAX_ABS_TOLERANCE = 5e-5
IDENTITY_RELATIVE_L2_TOLERANCE = 5e-5

EXPECTED_SOFTWARE = {
    "torch": "2.5.1+cu124",
    "transformers": "5.9.0",
    "numpy": "2.2.6",
    "scikit-learn": "1.6.1",
}
EXPECTED_MODEL_ASSETS = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
}
EXPECTED_ROLE_COUNTS = {
    "fit": 512,
    "selection": 64,
    "causal_development": 64,
    "untouched_final": 64,
    "technical_reserve": 8,
}
EXPECTED_ORDERED_TOKEN_WINDOW_HASH = (
    "edaa7b6743817bed61110b0384f4284a5202a8a8df1ff32301d7fd8456d764d6"
)
EXPECTED_PARTITION_HASHES = {
    "fit": "e17197c5db94afb7f82ff726229a57188023a33c651053488ad4f64d1e5b64d5",
    "selection": "6cb2b10dbf919a7bd875fcae73daaba70d329ab2246ab255c5a37f82e3acad98",
    "causal_development": "55b01c15ac152dc34916ffe82eab55f309cb89722efa1c8b5e535f129d824fe8",
    "untouched_final": "6c526b6ab37fb3c51b4caadbe734b86c3f3b4180cfb71a845886ea4f6bfee44b",
    "technical_reserve": "d0632bdbbb266f5e7b63d4c9d72ceb11a590033d290cfc46142977c5a56e0e91",
}
EXPECTED_SELECTION_FINGERPRINT = (
    "87c14fcbd173b3e8a589a7ab6823452511cc2e478255239646e825a97aa51ccf"
)
FIT_ANALYSIS_NAME = "gpt2-l10-context-sparse-program-fit-v2"
FIT_PHASE = "development_fit_selection"
FIT_ENDPOINT = "DEVELOPMENT_PROGRAM_SELECTED"
FIT_BLOCKS = 512
FIT_SELECTION_BLOCKS = 64
FIT_CASES = FIT_BLOCKS * len(QUERY_POSITIONS) * N_HEADS
FIT_SELECTION_CASES = FIT_SELECTION_BLOCKS * len(QUERY_POSITIONS) * N_HEADS
FIT_REPLAY_COMPARISONS = FIT_SELECTION_CASES * TOP_K
FIT_REPLAY_TOLERANCE = 1e-12
LOWER_IS_BETTER_METRICS = {
    "selected_coordinate_rmse",
    "selected_coordinate_mae",
    "selected_coordinate_predicted_zero_rate",
}
CROSS_BASIS_COORDINATE_METRICS = {
    "selected_coordinate_rmse",
    "selected_coordinate_mae",
    "selected_coordinate_nonzero_sign_accuracy",
    "selected_coordinate_predicted_zero_rate",
    "selected_coordinate_exact_zero_rate",
    "selected_coordinate_cosine",
}
DESCRIPTIVE_METRICS = {
    "residual_l2_energy_fraction",
    "selected_coordinate_exact_zero_rate",
}

PROGRAM_FUNCTIONS = {
    "context_program": "predict_row",
    "static_baseline": "predict_static_row",
    "position_baseline": "predict_position_row",
}


class CausalProgramValidityFailure(RuntimeError):
    """A frozen input, target firewall, identity, or numerical gate failed."""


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


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CausalProgramValidityFailure(f"expected JSON object: {path}")
    return value


def _validate_commit(value: str) -> None:
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise CausalProgramValidityFailure(
            f"analysis source commit must be a full lowercase SHA: {value!r}"
        )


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


def _tensor_identity_metrics(
    actual: torch.Tensor, expected: torch.Tensor
) -> dict[str, float]:
    difference = actual.float() - expected.float()
    denominator = torch.linalg.vector_norm(expected.float()).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    return {
        "max_abs_error": float(difference.abs().max()),
        "relative_l2_error": float(
            torch.linalg.vector_norm(difference) / denominator
        ),
    }


def _require_frozen_identity(name: str, metrics: dict[str, float]) -> None:
    if (
        metrics["max_abs_error"] > IDENTITY_MAX_ABS_TOLERANCE
        or metrics["relative_l2_error"] > IDENTITY_RELATIVE_L2_TOLERANCE
    ):
        raise CausalProgramValidityFailure(f"{name} identity failed: {metrics}")


def _register_component_hooks(
    model: nn.Module, layers: tuple[int, ...]
) -> tuple[dict[int, dict[str, torch.Tensor]], list[Any]]:
    captured: dict[int, dict[str, torch.Tensor]] = {layer: {} for layer in layers}
    handles: list[Any] = []
    for layer in layers:
        block = model.transformer.h[layer]

        def capture_resid_pre(
            module: nn.Module, inputs: tuple[Any, ...], *, layer_index: int = layer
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

        def capture_c_proj_input(
            module: nn.Module, inputs: tuple[Any, ...], *, layer_index: int = layer
        ) -> None:
            del module
            captured[layer_index]["c_proj_input"] = inputs[0].detach()

        def capture_c_proj_output(
            module: nn.Module,
            inputs: tuple[Any, ...],
            output: torch.Tensor,
            *,
            layer_index: int = layer,
        ) -> None:
            del module, inputs
            captured[layer_index]["c_proj_output"] = output.detach()

        def capture_resid_mid(
            module: nn.Module, inputs: tuple[Any, ...], *, layer_index: int = layer
        ) -> None:
            del module
            captured[layer_index]["resid_mid"] = inputs[0].detach()

        handles.extend(
            (
                block.register_forward_pre_hook(capture_resid_pre),
                block.attn.c_attn.register_forward_hook(capture_qkv),
                block.attn.c_proj.register_forward_pre_hook(capture_c_proj_input),
                block.attn.c_proj.register_forward_hook(capture_c_proj_output),
                block.ln_2.register_forward_pre_hook(capture_resid_mid),
            )
        )
    return captured, handles


def _capture_components(
    model: nn.Module, input_ids: torch.Tensor, layers: tuple[int, ...]
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, torch.Tensor]]:
    captured, handles = _register_component_hooks(model, layers)
    try:
        with torch.no_grad():
            outputs = model.transformer(
                input_ids=input_ids,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
        if outputs.attentions is None:
            raise CausalProgramValidityFailure("GPT-2 returned no attention patterns")
        patterns = {layer: outputs.attentions[layer].detach() for layer in layers}
    finally:
        for handle in handles:
            handle.remove()
    required = {"resid_pre", "qkv", "c_proj_input", "c_proj_output", "resid_mid"}
    for layer in layers:
        if set(captured[layer]) != required:
            raise CausalProgramValidityFailure(
                f"layer {layer} captured {sorted(captured[layer])}, expected {sorted(required)}"
            )
    return captured, patterns


def _load_model(
    cache_dir: Path, local_files_only: bool, dtype: torch.dtype
) -> nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=dtype,
        attn_implementation="eager",
    ).to("cuda").eval()
    model.requires_grad_(False)
    config = model.config
    if (
        dtype != torch.float32
        or int(config.n_layer) != 12
        or int(config.n_head) != N_HEADS
        or int(config.n_embd) != D_MODEL
        or int(config.vocab_size) != VOCAB_SIZE
    ):
        raise CausalProgramValidityFailure("loaded GPT-2 architecture changed")
    return model


def _executed_source_hashes(analysis_source_commit: str) -> dict[str, str]:
    source_root = Path(__file__).resolve().parent.parent
    if source_root != Path.cwd().resolve() or source_root.name != analysis_source_commit:
        raise CausalProgramValidityFailure(
            "executed source tree is not the commit-named immutable snapshot"
        )
    relative_paths = (
        "ovprobe/gpt2_l10_context_program_causal_gpu_experiment.py",
        "ovprobe/gpt2_l10_context_program.py",
        "ovprobe/gpt2_ov.py",
        "code/prepare_gpt2_l10_context_program_corpus.py",
    )
    result: dict[str, str] = {}
    for relative in relative_paths:
        path = source_root / relative
        if not path.is_file():
            raise CausalProgramValidityFailure(f"missing executed source input: {path}")
        result[f"source/{relative}"] = _sha256(path)
    return result


def _resolve_artifact_path(protocol_path: Path, value: str) -> Path:
    supplied = Path(value)
    if supplied.is_absolute():
        path = supplied.resolve()
    else:
        source_root = Path(__file__).resolve().parent.parent
        root_candidate = (source_root / supplied).resolve()
        protocol_candidate = (protocol_path.parent / supplied).resolve()
        path = root_candidate if root_candidate.is_file() else protocol_candidate
    if not path.is_file() or path.suffix != ".py":
        raise CausalProgramValidityFailure(
            f"program artifact must be an existing Python file: {path}"
        )
    return path


def _program_spec(protocol: dict[str, Any]) -> dict[str, str]:
    raw = protocol.get("program_artifact")
    if raw is None:
        raw = protocol.get("program")
    if not isinstance(raw, dict):
        raise CausalProgramValidityFailure("protocol has no program artifact object")
    if isinstance(raw.get("artifact"), dict):
        raw = raw["artifact"]
    path = raw.get(
        "path",
        raw.get(
            "artifact_path", raw.get("artifact_relative_path", raw.get("source_path"))
        ),
    )
    sha = raw.get("sha256", raw.get("artifact_sha256", raw.get("source_sha256")))
    fingerprint = raw.get(
        "program_fingerprint", raw.get("fingerprint", raw.get("analysis_fingerprint"))
    )
    if (
        not isinstance(path, str)
        or not path
        or not isinstance(sha, str)
        or len(sha) != 64
        or not isinstance(fingerprint, str)
        or not fingerprint
    ):
        raise CausalProgramValidityFailure(
            "protocol must pin program artifact path, SHA-256, and fingerprint"
        )
    return {
        "path": path,
        "sha256": sha,
        "program_fingerprint": fingerprint,
    }


def _load_program_artifact(
    protocol_path: Path, protocol: dict[str, Any]
) -> tuple[Path, types.ModuleType, dict[str, Any]]:
    spec = _program_spec(protocol)
    path = _resolve_artifact_path(protocol_path, spec["path"])
    observed_sha = _sha256(path)
    if observed_sha != spec["sha256"]:
        raise CausalProgramValidityFailure("program artifact SHA-256 changed")

    # Compile and execute directly so loading the immutable artifact cannot
    # create a __pycache__ entry in the source snapshot.
    module = types.ModuleType(f"_ov_context_program_{observed_sha[:16]}")
    module.__file__ = str(path)
    try:
        source = path.read_text(encoding="utf-8")
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception as error:
        raise CausalProgramValidityFailure(
            f"program artifact could not be loaded: {type(error).__name__}: {error}"
        ) from error

    raw_support_modes = getattr(module, "SUPPORT_MODE", None)
    if not isinstance(raw_support_modes, dict):
        raise CausalProgramValidityFailure(
            "artifact SUPPORT_MODE must map every head to a frozen selector"
        )
    support_modes: dict[int, str] = {}
    for head in range(N_HEADS):
        mode = raw_support_modes.get(head, raw_support_modes.get(str(head)))
        if mode not in SUPPORT_MODES:
            raise CausalProgramValidityFailure(
                f"artifact has invalid support mode for head {head}: {mode!r}"
            )
        support_modes[head] = str(mode)
    if len(raw_support_modes) != N_HEADS:
        raise CausalProgramValidityFailure(
            "artifact must expose exactly one support mode per head"
        )
    if (
        SUPPORT_MIXED in support_modes.values()
        and getattr(module, "MIXED_SUPPORT_RULE", None) != MIXED_SUPPORT_RULE
    ):
        raise CausalProgramValidityFailure("artifact mixed-support rule changed")
    if tuple(getattr(module, "FEATURE_NAMES", ())) != FEATURE_NAMES:
        raise CausalProgramValidityFailure("artifact feature order changed")
    if getattr(module, "BASIS", None) != BASIS_NAME:
        raise CausalProgramValidityFailure(
            f"artifact BASIS must be exactly {BASIS_NAME!r}"
        )
    fingerprint = getattr(module, "PROGRAM_FINGERPRINT", None)
    if not isinstance(fingerprint, str) or not fingerprint:
        raise CausalProgramValidityFailure("artifact has no PROGRAM_FINGERPRINT")
    if (
        "program_fingerprint" in spec
        and fingerprint != spec["program_fingerprint"]
    ):
        raise CausalProgramValidityFailure("program fingerprint changed")
    scalar_functions = (*PROGRAM_FUNCTIONS.values(),)
    required_functions = (
        "selected_support",
        *scalar_functions,
        "predict_feature_rows",
        "predict_static_coordinates",
        "predict_position_feature_rows",
        "synthesize",
    )
    if any(not callable(getattr(module, name, None)) for name in required_functions):
        raise CausalProgramValidityFailure(
            f"artifact must expose callable functions {required_functions}"
        )
    for head, expected_mode in support_modes.items():
        if module.selected_support(head) != expected_mode:
            raise CausalProgramValidityFailure(
                f"selected_support disagrees with SUPPORT_MODE for head {head}"
            )
    if getattr(module, "TARGET_LAYER", TARGET_LAYER) != TARGET_LAYER:
        raise CausalProgramValidityFailure("artifact target layer changed")
    return path, module, {
        "artifact_sha256": observed_sha,
        "program_fingerprint": fingerprint,
        "basis": BASIS_NAME,
        "support_mode_by_head": support_modes,
        "mixed_support_rule": MIXED_SUPPORT_RULE,
        "feature_names": list(FEATURE_NAMES),
        "functions": [
            name for name in required_functions
        ],
    }


def _resolve_provenance_path(protocol_path: Path, value: str) -> Path:
    supplied = Path(value)
    if supplied.is_absolute():
        path = supplied.resolve()
    else:
        source_root = Path(__file__).resolve().parent.parent
        root_candidate = (source_root / supplied).resolve()
        protocol_candidate = (protocol_path.parent / supplied).resolve()
        path = root_candidate if root_candidate.is_file() else protocol_candidate
    if not path.is_file():
        raise CausalProgramValidityFailure(f"missing pinned fit provenance: {path}")
    return path


def _pinned_fit_path(
    *,
    protocol_path: Path,
    fit_spec: dict[str, Any],
    key: str,
    cli_path: Path,
) -> tuple[Path, str]:
    entry = fit_spec.get(key)
    if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
        raise CausalProgramValidityFailure(
            f"fit provenance {key} must pin exactly path and SHA-256"
        )
    path_value = entry["path"]
    expected_sha = entry["sha256"]
    if (
        not isinstance(path_value, str)
        or not isinstance(expected_sha, str)
        or len(expected_sha) != 64
    ):
        raise CausalProgramValidityFailure(f"invalid fit provenance entry: {key}")
    resolved = _resolve_provenance_path(protocol_path, path_value)
    if cli_path.resolve() != resolved:
        raise CausalProgramValidityFailure(
            f"CLI {key} path differs from protocol-pinned path"
        )
    observed_sha = _sha256(resolved)
    if observed_sha != expected_sha:
        raise CausalProgramValidityFailure(f"fit provenance SHA changed: {key}")
    return resolved, observed_sha


def _validate_fit_provenance(
    *,
    protocol_path: Path,
    protocol: dict[str, Any],
    fit_manifest_path: Path,
    fit_summary_path: Path,
    fit_replay_audit_path: Path,
    program_path: Path,
    program_metadata: dict[str, Any],
) -> tuple[dict[str, Path], dict[str, str], dict[str, Any]]:
    fit_spec = protocol.get("fit_provenance")
    if not isinstance(fit_spec, dict):
        raise CausalProgramValidityFailure("protocol has no fit provenance object")
    expected_keys = {
        "analysis_name",
        "analysis_fingerprint",
        "fit_blocks",
        "selection_blocks",
        "input_sha256",
        "manifest",
        "summary",
        "program_export_replay_audit",
    }
    if set(fit_spec) != expected_keys:
        raise CausalProgramValidityFailure("fit provenance schema changed")
    fingerprint = fit_spec.get("analysis_fingerprint")
    if (
        fit_spec.get("analysis_name") != FIT_ANALYSIS_NAME
        or not isinstance(fingerprint, str)
        or fingerprint != program_metadata["program_fingerprint"]
        or fit_spec.get("fit_blocks") != FIT_BLOCKS
        or fit_spec.get("selection_blocks") != FIT_SELECTION_BLOCKS
    ):
        raise CausalProgramValidityFailure("fit provenance identity changed")
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for key, cli_path in (
        ("manifest", fit_manifest_path),
        ("summary", fit_summary_path),
        ("program_export_replay_audit", fit_replay_audit_path),
    ):
        paths[key], hashes[key] = _pinned_fit_path(
            protocol_path=protocol_path,
            fit_spec=fit_spec,
            key=key,
            cli_path=cli_path,
        )
    manifest = _read_json(paths["manifest"])
    summary = _read_json(paths["summary"])
    replay = _read_json(paths["program_export_replay_audit"])
    program_sha = _sha256(program_path)
    fit_input_hashes = fit_spec.get("input_sha256")
    expected_fit_input_keys = {
        "corpus",
        "protocol",
        *(f"model_asset/{name}" for name in EXPECTED_MODEL_ASSETS),
        "source/code/prepare_gpt2_l10_context_program_corpus.py",
        "source/ovprobe/gpt2_jacobian_gpu_experiment.py",
        "source/ovprobe/gpt2_l10_context_program.py",
        "source/ovprobe/gpt2_l10_context_program_fit_gpu_experiment.py",
        "source/ovprobe/gpt2_ov_symbolic_readout_gpu_experiment.py",
    }
    causal_sources = protocol.get("executed_source_sha256", {})
    fit_model_assets = {
        name.removeprefix("model_asset/"): sha
        for name, sha in fit_input_hashes.items()
        if isinstance(name, str) and name.startswith("model_asset/")
    } if isinstance(fit_input_hashes, dict) else {}
    if (
        not isinstance(fit_input_hashes, dict)
        or set(fit_input_hashes) != expected_fit_input_keys
        or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in fit_input_hashes.values()
        )
        or fit_input_hashes.get("corpus")
        != protocol.get("corpus", {}).get("manifest_sha256")
        or fit_model_assets != EXPECTED_MODEL_ASSETS
        or fit_input_hashes.get(
            "source/code/prepare_gpt2_l10_context_program_corpus.py"
        )
        != causal_sources.get(
            "source/code/prepare_gpt2_l10_context_program_corpus.py"
        )
        or fit_input_hashes.get("source/ovprobe/gpt2_l10_context_program.py")
        != causal_sources.get("source/ovprobe/gpt2_l10_context_program.py")
        or manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("analysis_name") != FIT_ANALYSIS_NAME
        or manifest.get("analysis_fingerprint") != fingerprint
        or manifest.get("scientific_endpoint") != FIT_ENDPOINT
        or manifest.get("forbidden_roles_opened") != []
        or manifest.get("outputs_sha256", {}).get("summary.json")
        != hashes["summary"]
        or manifest.get("outputs_sha256", {}).get(
            "program_export_replay_audit.json"
        )
        != hashes["program_export_replay_audit"]
        or manifest.get("outputs_sha256", {}).get("synthesized_program.py")
        != program_sha
        or manifest.get("program_export_replay_audit") != replay
        or manifest.get("input_sha256") != fit_input_hashes
    ):
        raise CausalProgramValidityFailure("fit manifest provenance changed")
    counts = summary.get("counts", {})
    information = summary.get("information_boundary", {})
    selected_models = summary.get("selected_models", {})
    expected_support_modes = program_metadata["support_mode_by_head"]
    if (
        summary.get("schema_version") != SCHEMA_VERSION
        or summary.get("analysis_name") != FIT_ANALYSIS_NAME
        or summary.get("analysis_fingerprint") != fingerprint
        or summary.get("phase") != FIT_PHASE
        or summary.get("scientific_endpoint") != FIT_ENDPOINT
        or summary.get("program_export_replay_audit") != replay
        or summary.get("software") != EXPECTED_SOFTWARE
        or counts.get("fit_blocks") != FIT_BLOCKS
        or counts.get("selection_blocks") != FIT_SELECTION_BLOCKS
        or counts.get("fit_cases") != FIT_CASES
        or counts.get("selection_cases") != FIT_SELECTION_CASES
        or counts.get("forbidden_role_blocks_opened") != 0
        or information.get("final_output_probabilities_read") is not False
        or information.get("max_edge_norm_source_read") is not False
        or set(selected_models) != {str(head) for head in range(N_HEADS)}
        or any(
            selected_models[str(head)].get("support") != expected_support_modes[head]
            or selected_models[str(head)].get("kind") not in {"ridge", "tree"}
            for head in range(N_HEADS)
        )
    ):
        raise CausalProgramValidityFailure("fit summary provenance changed")
    arms = ("selected_program", "static_baseline", "position_baseline")
    comparisons = replay.get("comparisons_per_arm", {})
    exact_matches = replay.get("exact_matches_per_arm", {})
    maximum_error = replay.get("maximum_absolute_error", {})
    if (
        replay.get("passed") is not True
        or replay.get("absolute_tolerance") != FIT_REPLAY_TOLERANCE
        or replay.get("selection_cases_replayed") != FIT_SELECTION_CASES
        or set(comparisons) != set(arms)
        or any(comparisons.get(arm) != FIT_REPLAY_COMPARISONS for arm in arms)
        or set(exact_matches) != set(arms)
        or any(
            not isinstance(exact_matches[arm], int)
            or not 0 <= exact_matches[arm] <= FIT_REPLAY_COMPARISONS
            for arm in arms
        )
        or set(maximum_error) != set(arms)
        or any(
            not math.isfinite(float(maximum_error[arm]))
            or float(maximum_error[arm]) > FIT_REPLAY_TOLERANCE
            for arm in arms
        )
        or replay.get("program_sha256") != program_sha
    ):
        raise CausalProgramValidityFailure("fit program replay did not pass")
    return paths, hashes, {
        "analysis_name": FIT_ANALYSIS_NAME,
        "analysis_fingerprint": fingerprint,
        "fit_blocks": FIT_BLOCKS,
        "selection_blocks": FIT_SELECTION_BLOCKS,
        "forbidden_role_blocks_opened": 0,
        "forbidden_roles_opened": [],
        "program_sha256": program_sha,
        "fit_input_sha256": fit_input_hashes,
        "replay_passed": True,
        "replay_selection_cases": FIT_SELECTION_CASES,
        "input_sha256": hashes,
    }


def _copy_fit_provenance(
    *,
    output_dir: Path,
    fit_paths: dict[str, Path],
    fit_hashes: dict[str, str],
    program_path: Path,
    program_sha: str,
) -> dict[str, str]:
    destinations = {
        "fit_provenance/manifest.json": (
            fit_paths["manifest"],
            fit_hashes["manifest"],
        ),
        "fit_provenance/summary.json": (
            fit_paths["summary"],
            fit_hashes["summary"],
        ),
        "fit_provenance/program_export_replay_audit.json": (
            fit_paths["program_export_replay_audit"],
            fit_hashes["program_export_replay_audit"],
        ),
        "fit_provenance/synthesized_program.py": (program_path, program_sha),
    }
    hashes: dict[str, str] = {}
    for relative, (source, expected_sha) in destinations.items():
        destination = output_dir / relative
        _atomic_copy(source, destination)
        copied_sha = _sha256(destination)
        if copied_sha != expected_sha:
            raise CausalProgramValidityFailure(
                f"fit provenance copy hash mismatch: {relative}"
            )
        hashes[relative] = copied_sha
    return hashes


def _validate_selection_fingerprint(corpus: dict[str, Any]) -> None:
    expected = corpus.get("selection_fingerprint")
    if expected is None:
        return
    payload = {key: value for key, value in corpus.items() if key != "selection_fingerprint"}
    if expected != _fingerprint(payload):
        raise CausalProgramValidityFailure("corpus selection fingerprint changed")


def _validate_protocol_and_corpus(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    source_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], tuple[str, ...], int, int]:
    protocol = _read_json(protocol_path)
    corpus = _read_json(corpus_path)
    _validate_selection_fingerprint(corpus)
    expected_core = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "phase": EXPECTED_ROLE,
    }
    if any(protocol.get(key) != value for key, value in expected_core.items()):
        raise CausalProgramValidityFailure("causal protocol identity changed")
    observed_software = {
        package: importlib.metadata.version(package) for package in EXPECTED_SOFTWARE
    }
    if (
        protocol.get("software") != EXPECTED_SOFTWARE
        or observed_software != EXPECTED_SOFTWARE
    ):
        raise CausalProgramValidityFailure(
            f"causal software environment changed: {observed_software}"
        )
    if protocol.get("executed_source_sha256") != source_hashes:
        raise CausalProgramValidityFailure(
            "protocol does not pin the exact full causal source hash map"
        )
    model_spec = protocol.get("model", {})
    if (
        model_spec.get("id") != MODEL_ID
        or model_spec.get("revision") != MODEL_REVISION
        or int(model_spec.get("layer", -1)) != TARGET_LAYER
        or tuple(model_spec.get("queries", ())) != QUERY_POSITIONS
        or model_spec.get("asset_sha256") != EXPECTED_MODEL_ASSETS
    ):
        raise CausalProgramValidityFailure("protocol model core changed")
    program_protocol = protocol.get("program", {})
    if not isinstance(program_protocol, dict):
        raise CausalProgramValidityFailure("protocol program spec must be an object")
    expected_semantics = {
        "basis": BASIS_NAME,
        "decoder": "fp64_thin_qr_minimum_norm",
        "maximum_basis_condition": MAX_BASIS_CONDITION,
        "mixed_support_rule": MIXED_SUPPORT_RULE,
        "rank_relative_tolerance": RANK_RELATIVE_TOLERANCE,
        "reads_final_output_probabilities": False,
        "reads_natural_ov_as_input": False,
        "source_rule": "qk_argmax_attention",
        "supports": list(SUPPORT_MODES),
        "top_k": TOP_K,
        "unit_target": "V_source_head @ W_O_head",
    }
    semantics = program_protocol.get("semantics")
    if semantics is None:
        semantics = {key: program_protocol.get(key) for key in expected_semantics}
    if semantics != expected_semantics:
        raise CausalProgramValidityFailure("mandatory program semantics changed")
    intervention = protocol.get("intervention")
    if not isinstance(intervention, dict) or (
        intervention.get("arms") != list(ARMS)
        or int(intervention.get("cases_per_chunk", -1)) != CASES_PER_CHUNK
    ):
        raise CausalProgramValidityFailure("mandatory intervention arms changed")
    corpus_spec = protocol.get("corpus", {})
    if not isinstance(corpus_spec, dict):
        raise CausalProgramValidityFailure("protocol corpus spec must be an object")
    if (
        corpus_spec.get("manifest_sha256") != _sha256(corpus_path)
        or corpus_spec.get("schema_version") != SCHEMA_VERSION
        or corpus_spec.get("protocol_name") != CORPUS_PROTOCOL_NAME
        or corpus_spec.get("analysis_role") != EXPECTED_ROLE
        or corpus_spec.get("authorized_roles") != [EXPECTED_ROLE]
        or corpus_spec.get("forbidden_roles")
        != ["fit", "selection", "untouched_final", "technical_reserve"]
        or corpus_spec.get("role_counts") != EXPECTED_ROLE_COUNTS
        or corpus_spec.get("ordered_token_window_hash_sha256")
        != EXPECTED_ORDERED_TOKEN_WINDOW_HASH
        or corpus_spec.get("partition_ordered_token_window_hash_sha256")
        != EXPECTED_PARTITION_HASHES
        or corpus_spec.get("selection_fingerprint")
        != EXPECTED_SELECTION_FINGERPRINT
    ):
        raise CausalProgramValidityFailure("protocol/corpus full binding changed")
    if (
        corpus.get("schema_version") != SCHEMA_VERSION
        or corpus.get("protocol_name") != CORPUS_PROTOCOL_NAME
        or corpus.get("ordered_token_window_hash_sha256")
        != EXPECTED_ORDERED_TOKEN_WINDOW_HASH
        or corpus.get("partition_ordered_token_window_hash_sha256")
        != EXPECTED_PARTITION_HASHES
        or corpus.get("selection_fingerprint") != EXPECTED_SELECTION_FINGERPRINT
    ):
        raise CausalProgramValidityFailure("development corpus identity changed")

    blocks = corpus.get("blocks")
    if not isinstance(blocks, list):
        raise CausalProgramValidityFailure("corpus blocks must be a list")
    role_counts: dict[str, int] = defaultdict(int)
    all_block_ids: set[str] = set()
    selected: dict[str, dict[str, Any]] = {}
    selected_order: list[str] = []
    selected_token_hashes: set[str] = set()
    for raw_block in blocks:
        if not isinstance(raw_block, dict):
            raise CausalProgramValidityFailure("corpus block must be an object")
        block_id = str(raw_block.get("block_id"))
        role = str(raw_block.get("role"))
        if (
            role not in EXPECTED_ROLE_COUNTS
            or block_id in all_block_ids
            or not block_id.startswith(role + "_")
        ):
            raise CausalProgramValidityFailure("duplicate, unknown, or misnamed corpus block")
        all_block_ids.add(block_id)
        role_counts[role] += 1
        if role != EXPECTED_ROLE:
            continue
        token_ids = [int(value) for value in raw_block.get("token_ids", ())]
        token_hash = _token_ids_sha256(token_ids)
        if (
            block_id in selected
            or len(token_ids) != MAX_SEQ_LEN
            or raw_block.get("token_ids_sha256") != token_hash
            or token_hash in selected_token_hashes
        ):
            raise CausalProgramValidityFailure(
                f"invalid or duplicate causal-development block: {block_id}"
            )
        selected[block_id] = raw_block
        selected_order.append(block_id)
        selected_token_hashes.add(token_hash)
    if dict(role_counts) != EXPECTED_ROLE_COUNTS or len(selected_order) != EXPECTED_BLOCKS:
        raise CausalProgramValidityFailure(
            f"full corpus role counts changed: {dict(role_counts)}"
        )
    requested = corpus_spec.get("analysis_blocks")
    if requested is not None and tuple(str(value) for value in requested) != tuple(selected_order):
        raise CausalProgramValidityFailure(
            "protocol analysis block order differs from all causal-development blocks"
        )
    raw_expected = corpus.get("dataset", {}).get("source_file_sha256")
    if (
        not isinstance(raw_expected, str)
        or corpus_spec.get("raw_corpus_sha256") != raw_expected
        or _sha256(raw_corpus_path) != raw_expected
    ):
        raise CausalProgramValidityFailure("raw corpus SHA-256 changed")

    bootstrap = protocol.get("bootstrap")
    if not isinstance(bootstrap, dict) or set(bootstrap) != {"draws", "seed"}:
        raise CausalProgramValidityFailure("bootstrap protocol must be fully pinned")
    draws = int(bootstrap["draws"])
    seed = int(bootstrap["seed"])
    if not 1_000 <= draws <= 100_000 or seed < 0:
        raise CausalProgramValidityFailure("invalid block-bootstrap configuration")
    return protocol, selected, tuple(selected_order), draws, seed


def _validate_model_assets(cache_dir: Path, protocol: dict[str, Any]) -> dict[str, str]:
    expected = protocol.get("model", {}).get("asset_sha256")
    if expected != EXPECTED_MODEL_ASSETS:
        raise CausalProgramValidityFailure("protocol model asset map is not exact")
    snapshot = (
        cache_dir
        / "models--openai-community--gpt2"
        / "snapshots"
        / MODEL_REVISION
    )
    observed: dict[str, str] = {}
    for raw_name, expected_hash in EXPECTED_MODEL_ASSETS.items():
        name = str(raw_name)
        path = snapshot / name
        if not path.is_file() or _sha256(path) != expected_hash:
            raise CausalProgramValidityFailure(f"pinned model asset changed: {path}")
        observed[name] = str(expected_hash)
    return observed


def _capture_allowed_forward(
    *, model: nn.Module, input_ids: torch.Tensor, block_id: str
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    captured: dict[str, torch.Tensor] = {}
    block = model.transformer.h[TARGET_LAYER]

    def capture_resid_pre(module: nn.Module, inputs: tuple[Any, ...]) -> None:
        del module
        captured["resid_pre"] = inputs[0].detach()

    handle = block.register_forward_pre_hook(capture_resid_pre)
    started = time.monotonic()
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            outputs = model.transformer(
                input_ids=input_ids,
                use_cache=False,
                output_attentions=True,
                return_dict=True,
            )
        torch.cuda.synchronize()
    except RuntimeError as error:
        _classify_cuda(error)
    finally:
        handle.remove()
    if set(captured) != {"resid_pre"} or outputs.attentions is None:
        raise CausalProgramValidityFailure(
            f"allowed capture failed for {block_id}"
        )
    resid_pre = captured["resid_pre"].detach()
    attention = outputs.attentions[TARGET_LAYER].detach()
    if (
        resid_pre.shape != (1, MAX_SEQ_LEN, D_MODEL)
        or attention.shape != (1, N_HEADS, MAX_SEQ_LEN, MAX_SEQ_LEN)
        or not bool(torch.isfinite(resid_pre).all())
        or not bool(torch.isfinite(attention).all())
    ):
        raise CausalProgramValidityFailure(f"malformed allowed capture for {block_id}")
    return resid_pre, attention, {
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def _pre_l10_probabilities(
    *,
    model: nn.Module,
    resid_pre: torch.Tensor,
    positions: set[int],
) -> dict[int, torch.Tensor]:
    if not positions or any(not 0 <= position < MAX_SEQ_LEN for position in positions):
        raise CausalProgramValidityFailure("invalid pre-lens positions")
    with torch.no_grad():
        normalized = model.transformer.ln_f(resid_pre)
        # Match the fit acquisition exactly: lm_head matmul in model FP32,
        # followed by an FP64 softmax.  Performing the matmul itself in FP64
        # can perturb boundary ranks and would evaluate a different program.
        logits = model.lm_head(normalized)
        full_probabilities = torch.softmax(logits.double(), dim=-1)[0]
        probabilities = full_probabilities[sorted(positions)].detach().cpu()
        del logits, full_probabilities
    if probabilities.shape != (len(positions), VOCAB_SIZE) or not bool(
        torch.isfinite(probabilities).all()
    ):
        raise CausalProgramValidityFailure("invalid pre-L10 logit-lens probabilities")
    return {
        position: probabilities[index]
        for index, position in enumerate(sorted(positions))
    }


def _call_predictor(
    function: Callable[[int, Mapping[str, float]], float],
    *,
    head: int,
    rows: tuple[dict[str, float], ...],
    name: str,
) -> torch.Tensor:
    values: list[float] = []
    for row in rows:
        value = float(function(head, MappingProxyType(dict(row))))
        if not math.isfinite(value) or abs(value) > MAX_ABSOLUTE_PREDICTION:
            raise CausalProgramValidityFailure(
                f"{name} returned invalid value for head {head}: {value!r}"
            )
        values.append(value)
    result = torch.tensor(values, dtype=torch.float64)
    if result.shape != (TOP_K,):
        raise CausalProgramValidityFailure(f"{name} prediction shape changed")
    return result


def _validated_prediction_vector(value: Any, *, name: str, head: int) -> torch.Tensor:
    if torch.is_tensor(value):
        raw = value.detach().cpu().reshape(-1).tolist()
    elif hasattr(value, "reshape") and hasattr(value, "tolist"):
        raw = value.reshape(-1).tolist()
    else:
        raw = list(value)
    values = [float(item) for item in raw]
    if (
        len(values) != TOP_K
        or not all(math.isfinite(item) for item in values)
        or any(abs(item) > MAX_ABSOLUTE_PREDICTION for item in values)
    ):
        raise CausalProgramValidityFailure(
            f"{name} returned invalid prediction vector for head {head}"
        )
    return torch.tensor(values, dtype=torch.float64)


def _predict_context_rows(
    program: types.ModuleType,
    *,
    head: int,
    rows: tuple[dict[str, float], ...],
) -> torch.Tensor:
    scalar = _call_predictor(
        program.predict_row, head=head, rows=rows, name="predict_row"
    )
    batch = getattr(program, "predict_feature_rows", None)
    if callable(batch):
        frozen_rows = tuple(MappingProxyType(dict(row)) for row in rows)
        observed = _validated_prediction_vector(
            batch(head, frozen_rows), name="predict_feature_rows", head=head
        )
        if not torch.equal(observed, scalar):
            raise CausalProgramValidityFailure(
                f"batch/scalar selected predictions disagree for head {head}"
            )
        return observed
    return scalar


def _predict_static(
    program: types.ModuleType,
    *,
    head: int,
    query_position: int,
    rows: tuple[dict[str, float], ...],
) -> torch.Tensor:
    scalar = _call_predictor(
        program.predict_static_row,
        head=head,
        rows=rows,
        name="predict_static_row",
    )
    batch = getattr(program, "predict_static_coordinates", None)
    if callable(batch):
        observed = _validated_prediction_vector(
            batch(head, query_position),
            name="predict_static_coordinates",
            head=head,
        )
        if not torch.equal(observed, scalar):
            raise CausalProgramValidityFailure(
                f"batch/scalar static predictions disagree for head {head}"
            )
        return observed
    return scalar


def _predict_position_rows(
    program: types.ModuleType,
    *,
    head: int,
    rows: tuple[dict[str, float], ...],
) -> torch.Tensor:
    scalar = _call_predictor(
        program.predict_position_row,
        head=head,
        rows=rows,
        name="predict_position_row",
    )
    batch = getattr(program, "predict_position_feature_rows", None)
    if callable(batch):
        frozen_rows = tuple(MappingProxyType(dict(row)) for row in rows)
        observed = _validated_prediction_vector(
            batch(head, frozen_rows),
            name="predict_position_feature_rows",
            head=head,
        )
        if not torch.equal(observed, scalar):
            raise CausalProgramValidityFailure(
                f"batch/scalar position predictions disagree for head {head}"
            )
        return observed
    return scalar


def _audit_synthesized_pairs(
    program: types.ModuleType,
    *,
    head: int,
    support: torch.Tensor,
    rows: tuple[dict[str, float], ...],
    expected_coordinates: torch.Tensor,
) -> str | None:
    synthesize = getattr(program, "synthesize", None)
    if not callable(synthesize):
        return None
    support_ids = tuple(int(value) for value in support)
    frozen_rows = tuple(MappingProxyType(dict(row)) for row in rows)
    pairs = tuple(synthesize(head, support_ids, frozen_rows))
    if len(pairs) != TOP_K:
        raise CausalProgramValidityFailure("synthesize did not emit twenty pairs")
    observed_ids: list[int] = []
    observed_coordinates: list[float] = []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise CausalProgramValidityFailure("synthesize emitted a malformed pair")
        observed_ids.append(int(pair[0]))
        observed_coordinates.append(float(pair[1]))
    observed = torch.tensor(observed_coordinates, dtype=torch.float64)
    if tuple(observed_ids) != support_ids or not torch.equal(
        observed, expected_coordinates
    ):
        raise CausalProgramValidityFailure(
            "synthesize disagrees with selected support or batch prediction"
        )
    return _fingerprint(
        [[token_id, coordinate] for token_id, coordinate in zip(
            observed_ids, observed_coordinates, strict=True
        )]
    )


def _materialize_block_predictions(
    *,
    model: nn.Module,
    program: types.ModuleType,
    program_metadata: dict[str, Any],
    token_ids: list[int],
    input_ids: torch.Tensor,
    block_id: str,
    unembedding: torch.Tensor,
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    resid_pre, attention, runtime = _capture_allowed_forward(
        model=model, input_ids=input_ids, block_id=block_id
    )
    source_metadata: dict[tuple[int, int], tuple[int, float]] = {}
    positions = set(QUERY_POSITIONS)
    qk_slice_hashes: dict[str, str] = {}
    for query in QUERY_POSITIONS:
        for head in range(N_HEADS):
            causal_attention = attention[0, head, query, : query + 1]
            source = int(torch.argmax(causal_attention))
            probability = float(causal_attention[source])
            if not math.isfinite(probability) or not 0.0 < probability <= 1.0:
                raise CausalProgramValidityFailure("invalid QK source probability")
            source_metadata[(query, head)] = (source, probability)
            positions.add(source)
        qk_slice_hashes[str(query)] = _tensor_sha256(
            attention[0, :, query, : query + 1]
        )
    probabilities = _pre_l10_probabilities(
        model=model,
        resid_pre=resid_pre,
        positions=positions,
    )
    query_means = {
        query: (probabilities[query].to("cuda") @ unembedding).detach().cpu()
        for query in QUERY_POSITIONS
    }
    # Query means remain allowed acquisition provenance.  They do not define
    # the decoder origin: this frozen program uses raw rows U[support_ids].
    basis_offsets = {
        query: torch.zeros(D_MODEL, dtype=torch.float64)
        for query in QUERY_POSITIONS
    }
    cases: list[dict[str, Any]] = []
    checkpoint_cases: list[dict[str, Any]] = []
    feature_fingerprints: list[str] = []
    for query in QUERY_POSITIONS:
        query_probabilities = probabilities[query]
        for head in range(N_HEADS):
            source, attention_probability = source_metadata[(query, head)]
            source_probabilities = probabilities[source]
            bundle_cache: dict[
                str, tuple[torch.Tensor, tuple[dict[str, float], ...], str]
            ] = {}

            def support_bundle(
                mode: str,
            ) -> tuple[torch.Tensor, tuple[dict[str, float], ...], str]:
                if mode not in bundle_cache:
                    support_ids = select_support_ids(
                        query_probabilities, source_probabilities, mode
                    )
                    rows = build_allowed_feature_rows(
                        token_ids=token_ids,
                        query_probabilities=query_probabilities,
                        source_probabilities=source_probabilities,
                        query_position=query,
                        source_position=source,
                        attention_probability=attention_probability,
                        support_mode=mode,
                        support_ids=support_ids,
                        require_frozen_support=False,
                    )
                    feature_sha = _fingerprint([dict(row) for row in rows])
                    bundle_cache[mode] = (
                        torch.tensor(support_ids, dtype=torch.int64),
                        rows,
                        feature_sha,
                    )
                return bundle_cache[mode]

            current_mode = str(program.selected_support(head))
            wrong_head = (head + 1) % N_HEADS
            wrong_mode = str(program.selected_support(wrong_head))
            frozen_modes = program_metadata["support_mode_by_head"]
            if (
                current_mode != frozen_modes[head]
                or wrong_mode != frozen_modes[wrong_head]
            ):
                raise CausalProgramValidityFailure(
                    "selected_support changed after artifact metadata freeze"
                )
            current_support, current_rows, current_feature_sha = support_bundle(
                current_mode
            )
            wrong_support, wrong_rows, wrong_feature_sha = support_bundle(wrong_mode)
            feature_fingerprints.extend((current_feature_sha, wrong_feature_sha))
            predictions = {
                "context_program": _predict_context_rows(
                    program, head=head, rows=current_rows
                ),
                "static_baseline": _predict_static(
                    program,
                    head=head,
                    query_position=query,
                    rows=current_rows,
                ),
                "position_baseline": _predict_position_rows(
                    program, head=head, rows=current_rows
                ),
                "cyclic_wrong_head": _predict_context_rows(
                    program, head=wrong_head, rows=wrong_rows
                ),
            }
            synthesized_pairs_sha = _audit_synthesized_pairs(
                program,
                head=head,
                support=current_support,
                rows=current_rows,
                expected_coordinates=predictions["context_program"],
            )
            supports = {
                "context_program": current_support,
                "static_baseline": current_support,
                "position_baseline": current_support,
                "cyclic_wrong_head": wrong_support,
                "exact_amplitude_same_support_oracle": current_support,
            }
            feature_hashes = {
                "context_program": current_feature_sha,
                "static_baseline": current_feature_sha,
                "position_baseline": current_feature_sha,
                "cyclic_wrong_head": wrong_feature_sha,
                "exact_amplitude_same_support_oracle": current_feature_sha,
            }
            feature_rows_by_arm = {
                "context_program": [dict(row) for row in current_rows],
                "static_baseline": [dict(row) for row in current_rows],
                "position_baseline": [dict(row) for row in current_rows],
                "cyclic_wrong_head": [dict(row) for row in wrong_rows],
                "exact_amplitude_same_support_oracle": [
                    dict(row) for row in current_rows
                ],
            }
            support_hashes = {
                arm: _tensor_sha256(value) for arm, value in supports.items()
            }
            prediction_hashes = {
                arm: _tensor_sha256(value) for arm, value in predictions.items()
            }
            case = {
                "query_position": query,
                "head": head,
                "source_position": source,
                "source_token_id": token_ids[source],
                "attention_probability": attention_probability,
                "support_mode": current_mode,
                "cyclic_support_mode": wrong_mode,
                "supports": supports,
                "support_sha256": support_hashes,
                "feature_rows_sha256": feature_hashes,
                "feature_rows": feature_rows_by_arm,
                "unit_predictions": predictions,
                "unit_prediction_sha256": prediction_hashes,
                "synthesized_pairs_sha256": synthesized_pairs_sha,
                "basis": BASIS_NAME,
                "basis_offset": basis_offsets[query],
                "basis_offset_sha256": _tensor_sha256(basis_offsets[query]),
            }
            cases.append(case)
            checkpoint_cases.append(
                {
                    "query_position": query,
                    "head": head,
                    "source_position": source,
                    "source_token_id": token_ids[source],
                    "attention_probability": attention_probability,
                    "support_mode": current_mode,
                    "cyclic_wrong_head": wrong_head,
                    "cyclic_support_mode": wrong_mode,
                    "supports": supports,
                    "support_sha256": support_hashes,
                    "feature_rows_sha256": feature_hashes,
                    "feature_rows": feature_rows_by_arm,
                    "unit_predictions": predictions,
                    "synthesized_pairs_sha256": synthesized_pairs_sha,
                    "unit_prediction_sha256": prediction_hashes,
                    "batch_scalar_predictions_agree": True,
                }
            )
    expected_keys = [
        (query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)
    ]
    if [
        (int(case["query_position"]), int(case["head"])) for case in cases
    ] != expected_keys:
        raise CausalProgramValidityFailure("prediction case order changed")

    resid_pre_cpu = resid_pre.detach().cpu()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": "pre_target_prediction_freeze",
        "block_id": block_id,
        "input_ids_sha256": _token_ids_sha256(token_ids),
        "program_artifact_sha256": program_metadata["artifact_sha256"],
        "program_fingerprint": program_metadata["program_fingerprint"],
        "basis": BASIS_NAME,
        "resid_pre_sha256": _tensor_sha256(resid_pre_cpu),
        "qk_slice_sha256": qk_slice_hashes,
        "query_mean_unembedding": query_means,
        "query_mean_unembedding_sha256": {
            str(query): _tensor_sha256(value) for query, value in query_means.items()
        },
        "basis_offset": basis_offsets,
        "basis_offset_sha256": {
            str(query): _tensor_sha256(value)
            for query, value in basis_offsets.items()
        },
        "cases": checkpoint_cases,
    }
    _atomic_torch(checkpoint_path, payload)
    checkpoint_hash = _sha256(checkpoint_path)
    prepared = {
        "resid_pre": resid_pre_cpu,
        "resid_pre_sha256": payload["resid_pre_sha256"],
        "qk_slice_sha256": qk_slice_hashes,
        "cases": cases,
    }
    audit = {
        "block_id": block_id,
        "prediction_checkpoint_sha256": checkpoint_hash,
        "prediction_cases": len(cases),
        "feature_rows": len(cases) * TOP_K,
        "selected_support_metadata_checks": len(cases) * 2,
        "batch_scalar_prediction_vector_checks": len(cases) * len(PREDICTED_ARMS),
        "synthesized_pair_replay_checks": len(cases),
        "feature_payload_sha256": _fingerprint(feature_fingerprints),
        "resid_pre_sha256": payload["resid_pre_sha256"],
        "basis": BASIS_NAME,
        "maximum_basis_offset_absolute_value": 0.0,
        **runtime,
    }
    return prepared, audit, {"path": checkpoint_path, "sha256": checkpoint_hash}


def _reload_block_predictions(
    *,
    checkpoint_path: Path,
    expected_checkpoint_sha256: str,
    token_ids: list[int],
    block_id: str,
    program_metadata: dict[str, Any],
) -> dict[str, Any]:
    if _sha256(checkpoint_path) != expected_checkpoint_sha256:
        raise CausalProgramValidityFailure(
            f"prediction checkpoint changed before Phase 2: {block_id}"
        )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("phase") != "pre_target_prediction_freeze"
        or payload.get("block_id") != block_id
        or payload.get("input_ids_sha256") != _token_ids_sha256(token_ids)
        or payload.get("program_artifact_sha256")
        != program_metadata["artifact_sha256"]
        or payload.get("program_fingerprint")
        != program_metadata["program_fingerprint"]
        or payload.get("basis") != BASIS_NAME
        or program_metadata.get("basis") != BASIS_NAME
    ):
        raise CausalProgramValidityFailure(
            f"prediction checkpoint identity changed: {block_id}"
        )
    resid_hash = payload.get("resid_pre_sha256")
    qk_hashes = payload.get("qk_slice_sha256")
    query_means = payload.get("query_mean_unembedding")
    query_mean_hashes = payload.get("query_mean_unembedding_sha256")
    basis_offsets = payload.get("basis_offset")
    basis_offset_hashes = payload.get("basis_offset_sha256")
    if (
        not isinstance(resid_hash, str)
        or len(resid_hash) != 64
        or not isinstance(qk_hashes, dict)
        or set(qk_hashes) != {str(query) for query in QUERY_POSITIONS}
        or any(not isinstance(value, str) or len(value) != 64 for value in qk_hashes.values())
        or not isinstance(query_means, dict)
        or set(query_means) != set(QUERY_POSITIONS)
        or not isinstance(query_mean_hashes, dict)
        or set(query_mean_hashes) != {str(query) for query in QUERY_POSITIONS}
        or not isinstance(basis_offsets, dict)
        or set(basis_offsets) != set(QUERY_POSITIONS)
        or not isinstance(basis_offset_hashes, dict)
        or set(basis_offset_hashes) != {str(query) for query in QUERY_POSITIONS}
    ):
        raise CausalProgramValidityFailure(
            f"prediction checkpoint allowed-state hashes changed: {block_id}"
        )
    for query in QUERY_POSITIONS:
        mean = query_means[query]
        basis_offset = basis_offsets[query]
        if (
            not torch.is_tensor(mean)
            or mean.shape != (D_MODEL,)
            or mean.dtype != torch.float64
            or not bool(torch.isfinite(mean).all())
            or _tensor_sha256(mean) != query_mean_hashes[str(query)]
        ):
            raise CausalProgramValidityFailure(
                f"query mean changed in prediction checkpoint: {block_id}/q{query}"
            )
        if (
            not torch.is_tensor(basis_offset)
            or basis_offset.shape != (D_MODEL,)
            or basis_offset.dtype != torch.float64
            or not bool(torch.isfinite(basis_offset).all())
            or bool(torch.count_nonzero(basis_offset))
            or _tensor_sha256(basis_offset) != basis_offset_hashes[str(query)]
        ):
            raise CausalProgramValidityFailure(
                f"decoder basis offset is not frozen exact zero: {block_id}/q{query}"
            )
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or len(raw_cases) != len(QUERY_POSITIONS) * N_HEADS:
        raise CausalProgramValidityFailure(
            f"prediction case inventory changed: {block_id}"
        )
    expected_case_order = [
        (query, head) for query in QUERY_POSITIONS for head in range(N_HEADS)
    ]
    observed_case_order = [
        (int(case.get("query_position", -1)), int(case.get("head", -1)))
        for case in raw_cases
        if isinstance(case, dict)
    ]
    if observed_case_order != expected_case_order:
        raise CausalProgramValidityFailure(
            f"prediction case order changed: {block_id}"
        )
    prepared_cases: list[dict[str, Any]] = []
    frozen_modes = program_metadata["support_mode_by_head"]
    for case in raw_cases:
        query = int(case["query_position"])
        head = int(case["head"])
        source = int(case.get("source_position", -1))
        wrong_head = (head + 1) % N_HEADS
        attention = float(case.get("attention_probability", math.nan))
        current_mode = case.get("support_mode")
        wrong_mode = case.get("cyclic_support_mode")
        if (
            not 0 <= source <= query
            or int(case.get("source_token_id", -1)) != token_ids[source]
            or not math.isfinite(attention)
            or not 0.0 < attention <= 1.0
            or case.get("cyclic_wrong_head") != wrong_head
            or current_mode != frozen_modes[head]
            or wrong_mode != frozen_modes[wrong_head]
            or case.get("batch_scalar_predictions_agree") is not True
        ):
            raise CausalProgramValidityFailure(
                f"prediction source/mode metadata changed: {block_id}/q{query}/h{head}"
            )
        supports = case.get("supports")
        support_hashes = case.get("support_sha256")
        feature_rows = case.get("feature_rows")
        feature_hashes = case.get("feature_rows_sha256")
        predictions = case.get("unit_predictions")
        prediction_hashes = case.get("unit_prediction_sha256")
        if (
            not isinstance(supports, dict)
            or set(supports) != set(REPLACEMENT_ARMS)
            or not isinstance(support_hashes, dict)
            or set(support_hashes) != set(REPLACEMENT_ARMS)
            or not isinstance(feature_rows, dict)
            or set(feature_rows) != set(REPLACEMENT_ARMS)
            or not isinstance(feature_hashes, dict)
            or set(feature_hashes) != set(REPLACEMENT_ARMS)
            or not isinstance(predictions, dict)
            or set(predictions) != set(PREDICTED_ARMS)
            or not isinstance(prediction_hashes, dict)
            or set(prediction_hashes) != set(PREDICTED_ARMS)
        ):
            raise CausalProgramValidityFailure(
                f"prediction case field inventory changed: {block_id}/q{query}/h{head}"
            )
        for arm in REPLACEMENT_ARMS:
            support = supports[arm]
            rows = feature_rows[arm]
            expected_mode = wrong_mode if arm == "cyclic_wrong_head" else current_mode
            mode_flags = {
                "query": (1.0, 0.0, 0.0),
                "source": (0.0, 1.0, 0.0),
                "mixed": (0.0, 0.0, 1.0),
            }[expected_mode]
            if (
                not torch.is_tensor(support)
                or support.shape != (TOP_K,)
                or support.dtype != torch.int64
                or len(set(int(value) for value in support)) != TOP_K
                or any(not 0 <= int(value) < VOCAB_SIZE for value in support)
                or _tensor_sha256(support) != support_hashes[arm]
                or not isinstance(rows, list)
                or len(rows) != TOP_K
                or _fingerprint(rows) != feature_hashes[arm]
            ):
                raise CausalProgramValidityFailure(
                    f"frozen support/features changed: {block_id}/q{query}/h{head}/{arm}"
                )
            for rank, row in enumerate(rows):
                if (
                    not isinstance(row, dict)
                    or tuple(row) != FEATURE_NAMES
                    or not all(math.isfinite(float(value)) for value in row.values())
                    or row["query_position"] != float(query)
                    or row["source_position"] != float(source)
                    or row["attention_probability"] != attention
                    or row["support_rank"] != float(rank)
                    or (
                        row["support_is_query"],
                        row["support_is_source"],
                        row["support_is_mixed"],
                    )
                    != mode_flags
                ):
                    raise CausalProgramValidityFailure(
                        f"frozen feature row changed: {block_id}/q{query}/h{head}/{arm}/{rank}"
                    )
        for arm in PREDICTED_ARMS:
            prediction = predictions[arm]
            if (
                not torch.is_tensor(prediction)
                or prediction.shape != (TOP_K,)
                or prediction.dtype != torch.float64
                or not bool(torch.isfinite(prediction).all())
                or bool((prediction.abs() > MAX_ABSOLUTE_PREDICTION).any())
                or _tensor_sha256(prediction) != prediction_hashes[arm]
            ):
                raise CausalProgramValidityFailure(
                    f"frozen prediction changed: {block_id}/q{query}/h{head}/{arm}"
                )
        expected_synthesis_hash = _fingerprint(
            [
                [int(token_id), float(coordinate)]
                for token_id, coordinate in zip(
                    supports["context_program"],
                    predictions["context_program"],
                    strict=True,
                )
            ]
        )
        if case.get("synthesized_pairs_sha256") != expected_synthesis_hash:
            raise CausalProgramValidityFailure(
                f"frozen synthesized pairs changed: {block_id}/q{query}/h{head}"
            )
        prepared_cases.append(
            {
                "query_position": query,
                "head": head,
                "source_position": source,
                "source_token_id": token_ids[source],
                "attention_probability": attention,
                "support_mode": current_mode,
                "cyclic_support_mode": wrong_mode,
                "supports": supports,
                "support_sha256": support_hashes,
                "feature_rows_sha256": feature_hashes,
                "unit_predictions": predictions,
                "unit_prediction_sha256": prediction_hashes,
                "basis": BASIS_NAME,
                "basis_offset": basis_offsets[query],
                "basis_offset_sha256": basis_offset_hashes[str(query)],
            }
        )
    return {
        "resid_pre_sha256": resid_hash,
        "qk_slice_sha256": qk_hashes,
        "query_mean_unembedding_sha256": query_mean_hashes,
        "basis": BASIS_NAME,
        "basis_offset_sha256": basis_offset_hashes,
        "cases": prepared_cases,
        "checkpoint_sha256": expected_checkpoint_sha256,
    }


def _acquire_natural_targets(
    *,
    model: nn.Module,
    input_ids: torch.Tensor,
    token_ids: list[int],
    block_id: str,
    prepared: dict[str, Any],
    prediction_freeze_path: Path,
    prediction_freeze_sha256: str,
    checkpoint_path: Path,
) -> tuple[
    dict[tuple[int, int], dict[str, Any]], torch.Tensor, dict[str, Any]
]:
    # This is the first function in the run that captures V or an OV target.
    # It refuses to proceed unless every block's global prediction freeze is
    # already materialized with the hash retained by the caller.
    if (
        not prediction_freeze_path.is_file()
        or _sha256(prediction_freeze_path) != prediction_freeze_sha256
    ):
        raise CausalProgramValidityFailure(
            "V capture attempted before the global prediction freeze"
        )
    started = time.monotonic()
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        captured, patterns = _capture_components(model, input_ids, (TARGET_LAYER,))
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
        torch.cuda.synchronize()
    except RuntimeError as error:
        _classify_cuda(error)
    tensors = captured[TARGET_LAYER]
    if baseline.shape != (MAX_SEQ_LEN, D_MODEL) or not bool(
        torch.isfinite(baseline).all()
    ):
        raise CausalProgramValidityFailure(f"invalid scoring baseline for {block_id}")
    pattern = patterns[TARGET_LAYER]
    observed_resid_hash = _tensor_sha256(tensors["resid_pre"])
    if observed_resid_hash != prepared["resid_pre_sha256"]:
        raise CausalProgramValidityFailure(
            f"allowed/target resid_pre changed for {block_id}"
        )
    resid_metrics = {"max_abs_error": 0.0, "relative_l2_error": 0.0}
    resid_mid_metrics = _tensor_identity_metrics(
        tensors["resid_mid"], tensors["resid_pre"] + tensors["c_proj_output"]
    )
    _require_frozen_identity(f"{block_id} L10 resid_mid", resid_mid_metrics)
    block = model.transformer.h[TARGET_LAYER]
    head_results = head_results_from_c_proj_input(
        tensors["c_proj_input"], block.attn.c_proj.weight.detach(), N_HEADS
    )
    head_sum_metrics = _tensor_identity_metrics(
        tensors["c_proj_output"],
        head_results.sum(dim=2) + block.attn.c_proj.bias.detach(),
    )
    _require_frozen_identity(f"{block_id} L10 head sum", head_sum_metrics)
    _, _, value_projection = tensors["qkv"].split(D_MODEL, dim=-1)
    values = value_projection.reshape(1, MAX_SEQ_LEN, N_HEADS, HEAD_DIM)
    output_weights = block.attn.c_proj.weight.detach().reshape(
        N_HEADS, HEAD_DIM, D_MODEL
    )
    prepared_lookup = {
        (int(case["query_position"]), int(case["head"])): case
        for case in prepared["cases"]
    }
    targets: dict[tuple[int, int], dict[str, Any]] = {}
    checkpoint_targets: list[dict[str, Any]] = []
    maximum_attention_error = 0.0
    maximum_unit_edge_error = 0.0
    maximum_unit_edge_relative = 0.0
    maximum_edge_sum_error = 0.0
    maximum_edge_sum_relative = 0.0
    for query in QUERY_POSITIONS:
        qk_slice = pattern[0, :, query, : query + 1]
        if _tensor_sha256(qk_slice) != prepared["qk_slice_sha256"][str(query)]:
            raise CausalProgramValidityFailure(
                f"allowed/target QK slice changed for {block_id}/q{query}"
            )
        for head in range(N_HEADS):
            case = prepared_lookup[(query, head)]
            attention = qk_slice[head]
            source = int(torch.argmax(attention))
            probability = float(attention[source])
            attention_error = abs(probability - float(case["attention_probability"]))
            maximum_attention_error = max(maximum_attention_error, attention_error)
            if (
                source != int(case["source_position"])
                or token_ids[source] != int(case["source_token_id"])
                or attention_error > MAX_ALLOWED_TARGET_ATTENTION_ABSOLUTE_ERROR
            ):
                raise CausalProgramValidityFailure(
                    f"QK source changed for {block_id}/q{query}/h{head}"
                )
            edges = edge_writes_for_head(
                pattern[:, head], values[:, :, head], output_weights[head]
            )
            edge_sum_metrics = _tensor_identity_metrics(
                edges.sum(dim=2), head_results[:, :, head]
            )
            maximum_edge_sum_error = max(
                maximum_edge_sum_error, edge_sum_metrics["max_abs_error"]
            )
            maximum_edge_sum_relative = max(
                maximum_edge_sum_relative, edge_sum_metrics["relative_l2_error"]
            )
            _require_frozen_identity(
                f"{block_id} q{query} h{head} edge sum", edge_sum_metrics
            )
            unit_write = (
                values[0, source, head].double()
                @ output_weights[head].double()
            )
            edge = edges[0, query, source].double()
            unit_edge_metrics = _tensor_identity_metrics(
                edge, unit_write * probability
            )
            maximum_unit_edge_error = max(
                maximum_unit_edge_error, unit_edge_metrics["max_abs_error"]
            )
            maximum_unit_edge_relative = max(
                maximum_unit_edge_relative, unit_edge_metrics["relative_l2_error"]
            )
            _require_frozen_identity(
                f"{block_id} q{query} h{head} unit-write scaling",
                unit_edge_metrics,
            )
            if not bool(torch.isfinite(unit_write).all()) or not bool(
                torch.isfinite(edge).all()
            ):
                raise CausalProgramValidityFailure("nonfinite natural source write")
            targets[(query, head)] = {
                "unit_write": unit_write,
                "edge": edge,
            }
            checkpoint_targets.append(
                {
                    "query_position": query,
                    "head": head,
                    "source_position": source,
                    "attention_probability": probability,
                    "unit_write": unit_write.detach().cpu(),
                    "edge": edge.detach().cpu(),
                    "unit_write_sha256": _tensor_sha256(unit_write),
                    "edge_sha256": _tensor_sha256(edge),
                }
            )
    _atomic_torch(
        checkpoint_path,
        {
            "schema_version": SCHEMA_VERSION,
            "phase": "post_prediction_target_acquisition",
            "block_id": block_id,
            "input_ids_sha256": _token_ids_sha256(token_ids),
            "prediction_freeze_sha256": prediction_freeze_sha256,
            "scoring_baseline": baseline,
            "scoring_baseline_sha256": _tensor_sha256(baseline),
            "targets": checkpoint_targets,
        },
    )
    return targets, baseline, {
        "block_id": block_id,
        "maximum_allowed_target_resid_pre_absolute_error": resid_metrics[
            "max_abs_error"
        ],
        "resid_mid_identity_maximum_absolute_error": resid_mid_metrics[
            "max_abs_error"
        ],
        "resid_mid_identity_relative_l2_error": resid_mid_metrics[
            "relative_l2_error"
        ],
        "head_sum_identity_maximum_absolute_error": head_sum_metrics[
            "max_abs_error"
        ],
        "head_sum_identity_relative_l2_error": head_sum_metrics[
            "relative_l2_error"
        ],
        "maximum_edge_sum_absolute_error": maximum_edge_sum_error,
        "maximum_edge_sum_relative_l2_error": maximum_edge_sum_relative,
        "maximum_allowed_target_attention_absolute_error": maximum_attention_error,
        "maximum_unit_edge_absolute_error": maximum_unit_edge_error,
        "maximum_unit_edge_relative_l2_error": maximum_unit_edge_relative,
        "target_checkpoint_sha256": _sha256(checkpoint_path),
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def _prepare_reconstructions(
    *,
    cases: list[dict[str, Any]],
    targets: dict[tuple[int, int], dict[str, Any]],
    unembedding: torch.Tensor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prepared_cases: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for prediction_case in cases:
        if any(
            _tensor_sha256(prediction_case["supports"][arm])
            != prediction_case["support_sha256"][arm]
            for arm in REPLACEMENT_ARMS
        ) or any(
            _tensor_sha256(prediction_case["unit_predictions"][arm])
            != prediction_case["unit_prediction_sha256"][arm]
            for arm in PREDICTED_ARMS
        ):
            raise CausalProgramValidityFailure(
                "in-memory support or prediction changed after global freeze"
            )
        basis_offset = prediction_case.get("basis_offset")
        if (
            prediction_case.get("basis") != BASIS_NAME
            or not torch.is_tensor(basis_offset)
            or basis_offset.shape != (D_MODEL,)
            or basis_offset.dtype != torch.float64
            or bool(torch.count_nonzero(basis_offset))
            or _tensor_sha256(basis_offset)
            != prediction_case.get("basis_offset_sha256")
        ):
            raise CausalProgramValidityFailure(
                "Phase-2 decoder basis is not frozen raw selected unembedding rows"
            )
        query = int(prediction_case["query_position"])
        head = int(prediction_case["head"])
        target = targets[(query, head)]
        natural_edge = target["edge"].to(device="cuda", dtype=torch.float64)
        natural_unit = target["unit_write"].to(device="cuda", dtype=torch.float64)
        attention_probability = float(prediction_case["attention_probability"])
        reconstructions: dict[str, torch.Tensor] = {}
        predicted_targets: dict[str, torch.Tensor] = {}
        bases: dict[str, torch.Tensor] = {}
        exact_edge_coordinates: dict[str, torch.Tensor] = {}
        exact_unit_coordinates: dict[str, torch.Tensor] = {}
        for arm in PREDICTED_ARMS:
            support = prediction_case["supports"][arm].to(device="cuda")
            # This is deliberately direct rather than subtracting an offset:
            # the causal decoder must be exactly U[support_ids].
            basis = unembedding[support]
            bases[arm] = basis
            exact_unit_coordinates[arm] = basis @ natural_unit
            exact_edge_coordinates[arm] = (
                exact_unit_coordinates[arm] * attention_probability
            )
            unit_prediction = prediction_case["unit_predictions"][arm].to(
                device="cuda", dtype=torch.float64
            )
            edge_prediction = unit_prediction * attention_probability
            try:
                unit_reconstruction, audit = lift_sparse_targets(
                    basis=basis, targets=unit_prediction
                )
            except ContextProgramValidityError as error:
                raise CausalProgramValidityFailure(str(error)) from error
            reconstruction = unit_reconstruction * attention_probability
            achieved = basis @ reconstruction
            achieved_relative_error = float(
                torch.linalg.vector_norm(achieved - edge_prediction)
                / torch.linalg.vector_norm(edge_prediction).clamp_min(
                    torch.finfo(torch.float64).tiny
                )
            )
            if achieved_relative_error > MAX_SELECTED_VALUE_RELATIVE_ERROR:
                raise CausalProgramValidityFailure(
                    "attention-scaled target-only lift audit failed"
                )
            reconstructions[arm] = reconstruction
            predicted_targets[arm] = edge_prediction
            audits.append(
                {
                    "query_position": query,
                    "head": head,
                    "program": arm,
                    "basis": BASIS_NAME,
                    "basis_offset_maximum_absolute_value": 0.0,
                    "achieved_edge_selected_value_relative_error": (
                        achieved_relative_error
                    ),
                    **audit,
                }
            )
        oracle_arm = "exact_amplitude_same_support_oracle"
        oracle_support = prediction_case["supports"][oracle_arm].to(device="cuda")
        oracle_basis = unembedding[oracle_support]
        bases[oracle_arm] = oracle_basis
        exact_unit_coordinates[oracle_arm] = oracle_basis @ natural_unit
        oracle_exact_edge = (
            exact_unit_coordinates[oracle_arm] * attention_probability
        )
        exact_edge_coordinates[oracle_arm] = oracle_exact_edge
        try:
            oracle_unit_reconstruction, oracle_audit = lift_sparse_targets(
                basis=oracle_basis,
                targets=exact_unit_coordinates[oracle_arm],
            )
        except ContextProgramValidityError as error:
            raise CausalProgramValidityFailure(str(error)) from error
        oracle_reconstruction = oracle_unit_reconstruction * attention_probability
        oracle_achieved = oracle_basis @ oracle_reconstruction
        oracle_achieved_relative_error = float(
            torch.linalg.vector_norm(oracle_achieved - oracle_exact_edge)
            / torch.linalg.vector_norm(oracle_exact_edge).clamp_min(
                torch.finfo(torch.float64).tiny
            )
        )
        if oracle_achieved_relative_error > MAX_SELECTED_VALUE_RELATIVE_ERROR:
            raise CausalProgramValidityFailure(
                "oracle attention-scaled target-only lift audit failed"
            )
        reconstructions[oracle_arm] = oracle_reconstruction
        predicted_targets[oracle_arm] = oracle_exact_edge
        audits.append(
            {
                "query_position": query,
                "head": head,
                "program": oracle_arm,
                "basis": BASIS_NAME,
                "basis_offset_maximum_absolute_value": 0.0,
                "achieved_edge_selected_value_relative_error": (
                    oracle_achieved_relative_error
                ),
                **oracle_audit,
            }
        )
        prepared_cases.append(
            {
                **{
                    key: prediction_case[key]
                    for key in (
                        "query_position",
                        "head",
                        "source_position",
                        "source_token_id",
                        "attention_probability",
                        "support_mode",
                        "cyclic_support_mode",
                        "basis",
                        "supports",
                        "feature_rows_sha256",
                    )
                },
                "vector": natural_edge,
                "unit_write": natural_unit,
                "bases": bases,
                "exact_edge_coordinates": exact_edge_coordinates,
                "exact_unit_coordinates": exact_unit_coordinates,
                "predicted_targets": predicted_targets,
                "reconstructions": reconstructions,
            }
        )
    return prepared_cases, audits


def _weighted_terms(
    full_effect: torch.Tensor,
    reconstructed_effect: torch.Tensor,
    probabilities: torch.Tensor,
) -> dict[str, float]:
    result = {
        "full_energy": float((probabilities * full_effect.square()).sum()),
        "reconstructed_energy": float(
            (probabilities * reconstructed_effect.square()).sum()
        ),
        "error_energy": float(
            (probabilities * (reconstructed_effect - full_effect).square()).sum()
        ),
        "dot": float((probabilities * full_effect * reconstructed_effect).sum()),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise CausalProgramValidityFailure("nonfinite Fisher-weighted term")
    return result


def _kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits_p, dim=-1)
    value = (
        torch.logsumexp(logits_q, dim=-1)
        - torch.logsumexp(logits_p, dim=-1)
        - (probabilities * (logits_q - logits_p)).sum(dim=-1)
    )
    return value.clamp_min(0.0)


def _cosine_terms(left: torch.Tensor, right: torch.Tensor) -> tuple[float, float, float]:
    return (
        float((left * right).sum()),
        float(left.square().sum()),
        float(right.square().sum()),
    )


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
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if [int(case["head"]) for case in cases] != list(range(N_HEADS)):
        raise CausalProgramValidityFailure("query intervention head order changed")
    source_module = model.transformer.h[TARGET_LAYER].attn.c_proj
    rows: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    maximum_shift_error = 0.0
    maximum_shift_relative = 0.0
    maximum_same_batch_error = 0.0
    maximum_same_batch_relative = 0.0
    maximum_natural_error = 0.0
    maximum_natural_relative = 0.0
    minimum_natural_cosine = 1.0
    peak_allocated = 0
    started = time.monotonic()
    no_op_nonzero_count = 0

    for start in range(0, len(cases), CASES_PER_CHUNK):
        chunk = cases[start : start + CASES_PER_CHUNK]
        shifts: list[torch.Tensor] = []
        for case in chunk:
            vector = case["vector"]
            for arm in ARMS:
                if arm == "natural":
                    shift = torch.zeros_like(vector)
                    no_op_nonzero_count += int(torch.count_nonzero(shift))
                elif arm == "ablation":
                    shift = -vector
                else:
                    shift = case["reconstructions"][arm] - vector
                shifts.append(shift.float())
        shift_batch = torch.stack(shifts).to("cuda")
        batch_ids = input_ids.expand(len(shift_batch), -1)
        observed: dict[str, float] = {}

        def perturb(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
            del module, inputs
            changed = output.clone()
            before = output[:, query, :]
            intended = shift_batch.to(output)
            changed[:, query, :] += intended
            realized_error = changed[:, query, :] - before - intended
            observed["maximum_shift_error"] = float(realized_error.abs().max())
            errors = torch.linalg.vector_norm(realized_error.double(), dim=1)
            scales = torch.maximum(
                torch.linalg.vector_norm(intended.double(), dim=1),
                torch.linalg.vector_norm(before.double(), dim=1),
            )
            valid = scales > math.sqrt(MIN_FINITE_ENERGY)
            observed["maximum_shift_relative"] = (
                float((errors[valid] / scales[valid]).max())
                if bool(valid.any())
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
        maximum_shift_relative = max(
            maximum_shift_relative, observed.get("maximum_shift_relative", math.inf)
        )

        natural_hidden = suffix_hidden[0::len(ARMS)]
        same_reference = natural_hidden[:1]
        same_difference = natural_hidden - same_reference
        maximum_same_batch_error = max(
            maximum_same_batch_error, float(same_difference.abs().max())
        )
        same_flat = same_difference.double().reshape(len(chunk), -1)
        same_scale = same_reference.double().expand_as(natural_hidden).reshape(
            len(chunk), -1
        )
        same_relative = torch.linalg.vector_norm(same_flat, dim=1) / torch.linalg.vector_norm(
            same_scale, dim=1
        ).clamp_min(torch.finfo(torch.float64).tiny)
        maximum_same_batch_relative = max(
            maximum_same_batch_relative, float(same_relative.max())
        )
        expected = baseline[query:].to(natural_hidden)[None, :, :]
        difference = natural_hidden - expected
        maximum_natural_error = max(maximum_natural_error, float(difference.abs().max()))
        natural_flat = natural_hidden.double().reshape(len(chunk), -1)
        expected_flat = expected.double().expand_as(natural_hidden).reshape(len(chunk), -1)
        natural_relative = torch.linalg.vector_norm(
            natural_flat - expected_flat, dim=1
        ) / torch.linalg.vector_norm(expected_flat, dim=1).clamp_min(
            torch.finfo(torch.float64).tiny
        )
        maximum_natural_relative = max(
            maximum_natural_relative, float(natural_relative.max())
        )
        natural_cosines = torch.nn.functional.cosine_similarity(
            natural_flat, expected_flat
        )
        minimum_natural_cosine = min(
            minimum_natural_cosine, float(natural_cosines.min())
        )

        hidden = suffix_hidden.reshape(
            len(chunk), len(ARMS), suffix_hidden.shape[1], D_MODEL
        ).double()
        logits = hidden @ unembedding.T
        if not bool(torch.isfinite(hidden).all()) or not bool(torch.isfinite(logits).all()):
            raise CausalProgramValidityFailure("nonfinite finite-intervention output")
        chunks.append(
            {
                "case_indices": list(range(start, start + len(chunk))),
                "case_heads": [int(case["head"]) for case in chunk],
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
            scoring_probabilities = torch.softmax(natural_logits, dim=-1)
            full_raw = natural_logits - ablated_logits
            full_effect = full_raw - (
                scoring_probabilities * full_raw
            ).sum(dim=-1, keepdim=True)
            kl_ablation = _kl(natural_logits, ablated_logits)
            tv_ablation = 0.5 * (
                scoring_probabilities - torch.softmax(ablated_logits, dim=-1)
            ).abs().sum(dim=-1)
            direct_contribution = scoring_probabilities[0] * full_effect[0].square()
            for arm in REPLACEMENT_ARMS:
                support = case["supports"][arm].to("cuda")
                selected_energy = direct_contribution[support].sum()
                exact_coordinates = case["exact_edge_coordinates"][arm]
                replacement_logits = arm_logits[arm]
                reconstructed_raw = replacement_logits - ablated_logits
                reconstructed_effect = reconstructed_raw - (
                    scoring_probabilities * reconstructed_raw
                ).sum(dim=-1, keepdim=True)
                direct_terms = _weighted_terms(
                    full_effect[0], reconstructed_effect[0], scoring_probabilities[0]
                )
                suffix_terms = _weighted_terms(
                    full_effect.reshape(-1),
                    reconstructed_effect.reshape(-1),
                    scoring_probabilities.reshape(-1),
                )
                kl_replacement = _kl(natural_logits, replacement_logits)
                tv_replacement = 0.5 * (
                    scoring_probabilities - torch.softmax(replacement_logits, dim=-1)
                ).abs().sum(dim=-1)
                reconstruction = case["reconstructions"][arm]
                residual_error = reconstruction - case["vector"]
                predicted_coordinates = case["predicted_targets"][arm]
                coordinate_error = predicted_coordinates - exact_coordinates
                coordinate_dot, coordinate_full, coordinate_predicted = _cosine_terms(
                    exact_coordinates, predicted_coordinates
                )
                residual_dot, residual_full, residual_reconstructed = _cosine_terms(
                    case["vector"], reconstruction
                )
                predicted_zero = predicted_coordinates == 0
                exact_zero = exact_coordinates == 0
                nonzero_comparable = ~predicted_zero & ~exact_zero
                nonzero_sign_correct = nonzero_comparable & (
                    torch.sign(predicted_coordinates)
                    == torch.sign(exact_coordinates)
                )
                row = {
                    "block_id": block_id,
                    "layer": TARGET_LAYER,
                    "query_position": query,
                    "head": int(case["head"]),
                    "source_position": int(case["source_position"]),
                    "source_token_id": int(case["source_token_id"]),
                    "attention_probability": float(case["attention_probability"]),
                    "program": arm,
                    "support_token_ids": " ".join(
                        str(int(value)) for value in case["supports"][arm]
                    ),
                    "support_sha256": _tensor_sha256(case["supports"][arm]),
                    "support_mode": (
                        case["cyclic_support_mode"]
                        if arm == "cyclic_wrong_head"
                        else case["support_mode"]
                    ),
                    "feature_rows_sha256": case["feature_rows_sha256"][arm],
                    "edge_vector_sha256": _tensor_sha256(case["vector"]),
                    "reconstruction_sha256": _tensor_sha256(reconstruction),
                    "predicted_coordinate_sha256": _tensor_sha256(
                        predicted_coordinates
                    ),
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
                    "kl_ablation": float(kl_ablation.sum()),
                    "kl_replacement": float(kl_replacement.sum()),
                    "direct_kl_ablation": float(kl_ablation[0]),
                    "direct_kl_replacement": float(kl_replacement[0]),
                    "tv_ablation": float(tv_ablation.sum()),
                    "tv_replacement": float(tv_replacement.sum()),
                    "direct_tv_ablation": float(tv_ablation[0]),
                    "direct_tv_replacement": float(tv_replacement[0]),
                    "edge_residual_l2_energy": residual_full,
                    "reconstruction_residual_l2_energy": residual_reconstructed,
                    "residual_error_l2_energy": float(residual_error.square().sum()),
                    "residual_dot": residual_dot,
                    "coordinate_full_energy": coordinate_full,
                    "coordinate_predicted_energy": coordinate_predicted,
                    "coordinate_error_energy": float(coordinate_error.square().sum()),
                    "coordinate_absolute_error": float(coordinate_error.abs().sum()),
                    "coordinate_dot": coordinate_dot,
                    "coordinate_nonzero_sign_correct": float(
                        nonzero_sign_correct.double().sum()
                    ),
                    "coordinate_nonzero_comparable": float(
                        nonzero_comparable.double().sum()
                    ),
                    "coordinate_predicted_zero": float(
                        predicted_zero.double().sum()
                    ),
                    "coordinate_exact_zero": float(exact_zero.double().sum()),
                    "coordinate_count": TOP_K,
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
                    raise CausalProgramValidityFailure("nonfinite case metric")
                rows.append(row)
        del suffix_hidden, hidden, logits

    validity = {
        "maximum_realized_shift_absolute_error": maximum_shift_error,
        "maximum_realized_shift_relative_l2_error": maximum_shift_relative,
        "maximum_same_batch_natural_absolute_error": maximum_same_batch_error,
        "maximum_same_batch_natural_relative_l2_error": maximum_same_batch_relative,
        "maximum_natural_hidden_absolute_error": maximum_natural_error,
        "maximum_natural_hidden_relative_l2_error": maximum_natural_relative,
        "minimum_natural_hidden_cosine": minimum_natural_cosine,
        "natural_no_op_nonzero_elements": no_op_nonzero_count,
    }
    if (
        maximum_shift_error > MAX_REALIZED_SHIFT_ABSOLUTE_ERROR
        or maximum_shift_relative > MAX_REALIZED_SHIFT_RELATIVE_L2_ERROR
        or maximum_same_batch_error > MAX_SAME_BATCH_NATURAL_ABSOLUTE_ERROR
        or maximum_same_batch_relative > MAX_SAME_BATCH_NATURAL_RELATIVE_L2_ERROR
        or maximum_natural_error > MAX_NATURAL_HIDDEN_ABSOLUTE_ERROR
        or maximum_natural_relative > MAX_NATURAL_HIDDEN_RELATIVE_L2_ERROR
        or minimum_natural_cosine < MIN_NATURAL_HIDDEN_COSINE
        or no_op_nonzero_count != 0
    ):
        raise CausalProgramValidityFailure(
            f"finite-intervention identity gate failed: {validity}"
        )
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
                    "edge_vector_sha256": _tensor_sha256(case["vector"]),
                    "support_sha256": {
                        arm: _tensor_sha256(case["supports"][arm])
                        for arm in REPLACEMENT_ARMS
                    },
                    "reconstruction_sha256": {
                        arm: _tensor_sha256(case["reconstructions"][arm])
                        for arm in REPLACEMENT_ARMS
                    },
                }
                for case in cases
            ],
            "chunks": chunks,
        },
    )
    return rows, validity, {
        "block_id": block_id,
        "query_position": query,
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": peak_allocated,
        "chunks": math.ceil(len(cases) / CASES_PER_CHUNK),
        "intervention_checkpoint_sha256": _sha256(checkpoint_path),
    }


def _pooled_metrics(
    selected: list[dict[str, Any]], *, require_natural_effect: bool
) -> dict[str, float | None]:
    fields = (
        "direct_full_energy",
        "direct_reconstructed_energy",
        "direct_error_energy",
        "direct_dot",
        "suffix_full_energy",
        "suffix_reconstructed_energy",
        "suffix_error_energy",
        "suffix_dot",
        "direct_selected_energy",
        "kl_ablation",
        "kl_replacement",
        "direct_kl_ablation",
        "direct_kl_replacement",
        "tv_ablation",
        "tv_replacement",
        "direct_tv_ablation",
        "direct_tv_replacement",
        "edge_residual_l2_energy",
        "reconstruction_residual_l2_energy",
        "residual_error_l2_energy",
        "residual_dot",
        "coordinate_full_energy",
        "coordinate_predicted_energy",
        "coordinate_error_energy",
        "coordinate_absolute_error",
        "coordinate_dot",
        "coordinate_nonzero_sign_correct",
        "coordinate_nonzero_comparable",
        "coordinate_predicted_zero",
        "coordinate_exact_zero",
        "coordinate_count",
    )
    sums = {
        field: math.fsum(float(row[field]) for row in selected) for field in fields
    }
    direct_full = sums["direct_full_energy"]
    suffix_full = sums["suffix_full_energy"]
    direct_kl = sums["direct_kl_ablation"]
    suffix_kl = sums["kl_ablation"]
    residual_full = sums["edge_residual_l2_energy"]
    coordinate_count = sums["coordinate_count"]
    degenerate_natural = (
        direct_full <= MIN_FINITE_ENERGY
        or suffix_full <= MIN_FINITE_ENERGY
        or direct_kl <= MIN_KL_DENOMINATOR
        or suffix_kl <= MIN_KL_DENOMINATOR
    )
    if require_natural_effect and degenerate_natural:
        raise CausalProgramValidityFailure("degenerate natural-effect denominator")
    if residual_full <= MIN_FINITE_ENERGY or coordinate_count <= 0.0:
        raise CausalProgramValidityFailure("degenerate residual/coordinate denominator")

    def cosine(dot: float, left: float, right: float) -> float | None:
        if left <= MIN_FINITE_ENERGY or right <= MIN_FINITE_ENERGY:
            return None
        return dot / math.sqrt(left * right)

    return {
        "direct_fisher_recovery": (
            None
            if direct_full <= MIN_FINITE_ENERGY
            else 1.0 - sums["direct_error_energy"] / direct_full
        ),
        "suffix_fisher_recovery": (
            None
            if suffix_full <= MIN_FINITE_ENERGY
            else 1.0 - sums["suffix_error_energy"] / suffix_full
        ),
        "direct_fisher_cosine": cosine(
            sums["direct_dot"], direct_full, sums["direct_reconstructed_energy"]
        ),
        "suffix_fisher_cosine": cosine(
            sums["suffix_dot"], suffix_full, sums["suffix_reconstructed_energy"]
        ),
        "direct_support_capture": (
            None
            if direct_full <= MIN_FINITE_ENERGY
            else sums["direct_selected_energy"] / direct_full
        ),
        "direct_kl_recovery": (
            None
            if direct_kl <= MIN_KL_DENOMINATOR
            else 1.0 - sums["direct_kl_replacement"] / direct_kl
        ),
        "suffix_kl_recovery": (
            None
            if suffix_kl <= MIN_KL_DENOMINATOR
            else 1.0 - sums["kl_replacement"] / suffix_kl
        ),
        "direct_tv_recovery": (
            None
            if sums["direct_tv_ablation"] <= MIN_FINITE_ENERGY
            else 1.0
            - sums["direct_tv_replacement"] / sums["direct_tv_ablation"]
        ),
        "suffix_tv_recovery": (
            None
            if sums["tv_ablation"] <= MIN_FINITE_ENERGY
            else 1.0 - sums["tv_replacement"] / sums["tv_ablation"]
        ),
        "residual_l2_recovery": 1.0
        - sums["residual_error_l2_energy"] / residual_full,
        "residual_l2_energy_fraction": sums["reconstruction_residual_l2_energy"]
        / residual_full,
        "residual_cosine": cosine(
            sums["residual_dot"],
            residual_full,
            sums["reconstruction_residual_l2_energy"],
        ),
        "selected_coordinate_rmse": math.sqrt(
            sums["coordinate_error_energy"] / coordinate_count
        ),
        "selected_coordinate_mae": sums["coordinate_absolute_error"]
        / coordinate_count,
        "selected_coordinate_nonzero_sign_accuracy": (
            None
            if sums["coordinate_nonzero_comparable"] <= 0.0
            else sums["coordinate_nonzero_sign_correct"]
            / sums["coordinate_nonzero_comparable"]
        ),
        "selected_coordinate_predicted_zero_rate": sums[
            "coordinate_predicted_zero"
        ]
        / coordinate_count,
        "selected_coordinate_exact_zero_rate": sums["coordinate_exact_zero"]
        / coordinate_count,
        "selected_coordinate_cosine": cosine(
            sums["coordinate_dot"],
            sums["coordinate_full_energy"],
            sums["coordinate_predicted_energy"],
        ),
    }


def _block_metrics(
    rows: list[dict[str, Any]], block_ids: tuple[str, ...]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for block_id in block_ids:
        for program in REPLACEMENT_ARMS:
            selected = [
                row
                for row in rows
                if row["block_id"] == block_id and row["program"] == program
            ]
            if len(selected) != len(QUERY_POSITIONS) * N_HEADS:
                raise CausalProgramValidityFailure(
                    f"case count changed for {block_id}/{program}"
                )
            output.append(
                {
                    "block_id": block_id,
                    "program": program,
                    **_pooled_metrics(selected, require_natural_effect=True),
                }
            )
    return output


def _per_head_block_metrics(
    rows: list[dict[str, Any]], block_ids: tuple[str, ...]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for block_id in block_ids:
        for program in REPLACEMENT_ARMS:
            for head in range(N_HEADS):
                selected = [
                    row
                    for row in rows
                    if row["block_id"] == block_id
                    and row["program"] == program
                    and int(row["head"]) == head
                ]
                if len(selected) != len(QUERY_POSITIONS):
                    raise CausalProgramValidityFailure(
                        f"per-head case count changed for {block_id}/{program}/h{head}"
                    )
                output.append(
                    {
                        "block_id": block_id,
                        "program": program,
                        "head": head,
                        **_pooled_metrics(selected, require_natural_effect=False),
                    }
                )
    return output


def _bootstrap(
    values: list[float], indices: np.ndarray, *, lower_is_better: bool = False
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise CausalProgramValidityFailure("bootstrap input is nonfinite")
    draws = array[indices].mean(axis=1)
    return {
        "estimate": float(array.mean()),
        "one_sided_lower_95": (
            None if lower_is_better else float(np.quantile(draws, 0.05))
        ),
        "one_sided_upper_95": (
            float(np.quantile(draws, 0.95)) if lower_is_better else None
        ),
        "two_sided_ci_95": [
            float(np.quantile(draws, 0.025)),
            float(np.quantile(draws, 0.975)),
        ],
        "block_values": values,
    }


def _optional_bootstrap(
    values: list[float | None],
    indices: np.ndarray,
    *,
    lower_is_better: bool = False,
) -> dict[str, Any]:
    if all(value is not None for value in values):
        return _bootstrap(
            [float(value) for value in values],
            indices,
            lower_is_better=lower_is_better,
        )
    finite = [float(value) for value in values if value is not None]
    return {
        "estimate": statistics.fmean(finite) if finite else None,
        "one_sided_lower_95": None,
        "one_sided_upper_95": None,
        "two_sided_ci_95": None,
        "defined_blocks": len(finite),
    }


def _aggregate(
    *,
    block_rows: list[dict[str, Any]],
    block_ids: tuple[str, ...],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(
        0, len(block_ids), size=(bootstrap_draws, len(block_ids)), endpoint=False
    )
    fields = [
        field for field in block_rows[0] if field not in {"block_id", "program"}
    ]
    aggregates: dict[str, Any] = {}
    lookup: dict[str, dict[str, dict[str, Any]]] = {}
    for program in REPLACEMENT_ARMS:
        selected = [row for row in block_rows if row["program"] == program]
        if [row["block_id"] for row in selected] != list(block_ids):
            raise CausalProgramValidityFailure(f"block order changed for {program}")
        lookup[program] = {str(row["block_id"]): row for row in selected}
        aggregates[program] = {
            field: _optional_bootstrap(
                [row[field] for row in selected],
                indices,
                lower_is_better=field in LOWER_IS_BETTER_METRICS,
            )
            for field in fields
        }
    paired: dict[str, Any] = {}
    for comparator in REPLACEMENT_ARMS[1:]:
        paired[comparator] = {}
        for field in fields:
            if (
                comparator == "cyclic_wrong_head"
                and field in CROSS_BASIS_COORDINATE_METRICS
            ):
                paired[comparator][field] = {
                    "estimate": None,
                    "one_sided_lower_95": None,
                    "one_sided_upper_95": None,
                    "two_sided_ci_95": None,
                    "defined_blocks": 0,
                    "contrast": "not_comparable_across_different_token_bases",
                    "metric_direction": "descriptive_no_cross_basis_contrast",
                    "positive_blocks": None,
                }
                continue
            lower_is_better = field in LOWER_IS_BETTER_METRICS
            values = [
                (
                    None
                    if lookup["context_program"][block_id][field] is None
                    or lookup[comparator][block_id][field] is None
                    else (
                        float(lookup[comparator][block_id][field])
                        - float(lookup["context_program"][block_id][field])
                        if lower_is_better
                        else float(lookup["context_program"][block_id][field])
                        - float(lookup[comparator][block_id][field])
                    )
                )
                for block_id in block_ids
            ]
            result = _optional_bootstrap(values, indices)
            result["contrast"] = (
                "comparator_minus_context_program"
                if lower_is_better
                else "context_program_minus_comparator"
            )
            result["metric_direction"] = (
                "lower_is_better"
                if lower_is_better
                else (
                    "descriptive_no_preference"
                    if field in DESCRIPTIVE_METRICS
                    else "higher_is_better"
                )
            )
            result["positive_blocks"] = sum(
                value is not None and value > 0 for value in values
            )
            paired[comparator][field] = result
    return aggregates, paired


def _aggregate_per_head(
    *,
    rows: list[dict[str, Any]],
    block_ids: tuple[str, ...],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    fields = [
        field
        for field in rows[0]
        if field not in {"block_id", "program", "head"}
    ]
    for head in range(N_HEADS):
        rng = np.random.default_rng(bootstrap_seed + head + 1)
        indices = rng.integers(
            0, len(block_ids), size=(bootstrap_draws, len(block_ids)), endpoint=False
        )
        result[str(head)] = {}
        for program in REPLACEMENT_ARMS:
            selected = [
                row
                for row in rows
                if int(row["head"]) == head and row["program"] == program
            ]
            if [row["block_id"] for row in selected] != list(block_ids):
                raise CausalProgramValidityFailure(
                    f"per-head block order changed for h{head}/{program}"
                )
            result[str(head)][program] = {
                field: _optional_bootstrap(
                    [row[field] for row in selected],
                    indices,
                    lower_is_better=field in LOWER_IS_BETTER_METRICS,
                )
                for field in fields
            }
    return result


def run(
    *,
    protocol_path: Path,
    corpus_path: Path,
    raw_corpus_path: Path,
    fit_manifest_path: Path,
    fit_summary_path: Path,
    fit_replay_audit_path: Path,
    output_dir: Path,
    cache_dir: Path,
    local_files_only: bool,
    analysis_source_commit: str,
) -> dict[str, Any]:
    if output_dir.exists():
        raise CausalProgramValidityFailure(
            f"fresh-only run refuses existing output: {output_dir}"
        )
    if not torch.cuda.is_available():
        raise TechnicalGpuFailure("this experiment is CUDA-only")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if (
        torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise CausalProgramValidityFailure("TF32 was not fully disabled")
    started = time.monotonic()
    _validate_commit(analysis_source_commit)
    source_hashes = _executed_source_hashes(analysis_source_commit)
    protocol, corpus_blocks, block_ids, bootstrap_draws, bootstrap_seed = (
        _validate_protocol_and_corpus(
            protocol_path=protocol_path,
            corpus_path=corpus_path,
            raw_corpus_path=raw_corpus_path,
            source_hashes=source_hashes,
        )
    )
    artifact_path, program, program_metadata = _load_program_artifact(
        protocol_path, protocol
    )
    fit_paths, fit_hashes, fit_metadata = _validate_fit_provenance(
        protocol_path=protocol_path,
        protocol=protocol,
        fit_manifest_path=fit_manifest_path,
        fit_summary_path=fit_summary_path,
        fit_replay_audit_path=fit_replay_audit_path,
        program_path=artifact_path,
        program_metadata=program_metadata,
    )
    model_assets = _validate_model_assets(cache_dir, protocol)
    output_dir.mkdir(parents=True)
    copied_fit_hashes = _copy_fit_provenance(
        output_dir=output_dir,
        fit_paths=fit_paths,
        fit_hashes=fit_hashes,
        program_path=artifact_path,
        program_sha=fit_metadata["program_sha256"],
    )
    input_hashes = {
        "protocol": _sha256(protocol_path),
        "corpus": _sha256(corpus_path),
        "program_artifact": _sha256(artifact_path),
        "raw_corpus": _sha256(raw_corpus_path),
        **source_hashes,
        **{f"fit_provenance/{name}": sha for name, sha in fit_hashes.items()},
        **{f"model_asset/{name}": sha for name, sha in model_assets.items()},
    }
    analysis_fingerprint = _fingerprint(
        {
            "analysis_name": protocol["analysis_name"],
            "analysis_source_commit": analysis_source_commit,
            "input_sha256": input_hashes,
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
            "copied_fit_provenance_sha256": copied_fit_hashes,
            "fit_provenance": fit_metadata,
            "program_api": program_metadata,
            "numerical_environment": {
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
            },
            "protocol": protocol,
        },
    )
    _atomic_json(
        output_dir / "analysis_block_selection.json",
        {
            "required_role": EXPECTED_ROLE,
            "analysis_blocks": list(block_ids),
            "independent_blocks": len(block_ids),
            "untouched_final_blocks_used": 0,
            "technical_reserve_blocks_used": 0,
            "selection_rule": "all and only manifest blocks with role causal_development",
        },
    )

    model = _load_model(cache_dir, local_files_only, torch.float32)
    unembedding = model.lm_head.weight.detach().double()
    if unembedding.shape != (VOCAB_SIZE, D_MODEL):
        raise CausalProgramValidityFailure("GPT-2 unembedding shape changed")

    # Phase 1: globally freeze every prediction before any V hook is installed.
    prediction_audits: list[dict[str, Any]] = []
    prediction_inventory: dict[str, str] = {}
    runtimes: list[dict[str, Any]] = []
    for block_index, block_id in enumerate(block_ids):
        token_ids = [int(value) for value in corpus_blocks[block_id]["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        checkpoint_path = (
            output_dir / "checkpoints" / "predictions" / f"{block_id}.pt"
        )
        _, audit, checkpoint = _materialize_block_predictions(
            model=model,
            program=program,
            program_metadata=program_metadata,
            token_ids=token_ids,
            input_ids=input_ids,
            block_id=block_id,
            unembedding=unembedding,
            checkpoint_path=checkpoint_path,
        )
        prediction_audits.append(audit)
        relative = str(checkpoint["path"].relative_to(output_dir))
        prediction_inventory[relative] = str(checkpoint["sha256"])
        runtimes.append(
            {
                "phase": "allowed_prediction",
                "block_id": block_id,
                "query_position": None,
                "seconds": audit["seconds"],
                "cuda_peak_allocated_bytes": audit["cuda_peak_allocated_bytes"],
            }
        )
        _atomic_json(
            output_dir / "prediction_progress.json",
            {"completed_blocks": block_index + 1, "target_captures": 0},
        )
    del _
    prediction_freeze_path = output_dir / "prediction_freeze.json"
    _atomic_json(
        prediction_freeze_path,
        {
            "schema_version": SCHEMA_VERSION,
            "phase": "all_predictions_materialized_before_any_V_or_OV_target_capture",
            "analysis_fingerprint": analysis_fingerprint,
            "program_artifact_sha256": program_metadata["artifact_sha256"],
            "block_order": list(block_ids),
            "prediction_checkpoint_sha256": prediction_inventory,
            "prediction_cases": len(block_ids) * len(QUERY_POSITIONS) * N_HEADS,
            "target_captures_before_freeze": 0,
        },
    )
    prediction_freeze_sha256 = _sha256(prediction_freeze_path)
    rehashed_prediction_inventory = {
        relative: _sha256(output_dir / relative)
        for relative in prediction_inventory
    }
    if rehashed_prediction_inventory != prediction_inventory:
        raise CausalProgramValidityFailure(
            "prediction checkpoint changed at the global target boundary"
        )
    del program

    # Phase 2: acquire natural source writes, lift the already-frozen outputs,
    # and perform finite interventions.  No artifact function is called here.
    case_rows: list[dict[str, Any]] = []
    target_audits: list[dict[str, Any]] = []
    lift_audits: list[dict[str, Any]] = []
    identity_audits: list[dict[str, Any]] = []
    target_inventory: dict[str, str] = {}
    intervention_inventory: dict[str, str] = {}
    for block_index, block_id in enumerate(block_ids):
        token_ids = [int(value) for value in corpus_blocks[block_id]["token_ids"]]
        input_ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)[None, :]
        prediction_relative = f"checkpoints/predictions/{block_id}.pt"
        prepared = _reload_block_predictions(
            checkpoint_path=output_dir / prediction_relative,
            expected_checkpoint_sha256=prediction_inventory[prediction_relative],
            token_ids=token_ids,
            block_id=block_id,
            program_metadata=program_metadata,
        )
        target_checkpoint = output_dir / "checkpoints" / "targets" / f"{block_id}.pt"
        targets, baseline, target_audit = _acquire_natural_targets(
            model=model,
            input_ids=input_ids,
            token_ids=token_ids,
            block_id=block_id,
            prepared=prepared,
            prediction_freeze_path=prediction_freeze_path,
            prediction_freeze_sha256=prediction_freeze_sha256,
            checkpoint_path=target_checkpoint,
        )
        target_audits.append(target_audit)
        target_relative = str(target_checkpoint.relative_to(output_dir))
        target_inventory[target_relative] = str(
            target_audit["target_checkpoint_sha256"]
        )
        runtimes.append(
            {
                "phase": "target_acquisition",
                "block_id": block_id,
                "query_position": None,
                "seconds": target_audit["seconds"],
                "cuda_peak_allocated_bytes": target_audit[
                    "cuda_peak_allocated_bytes"
                ],
            }
        )
        causal_cases, block_lift_audits = _prepare_reconstructions(
            cases=prepared["cases"], targets=targets, unembedding=unembedding
        )
        for row in block_lift_audits:
            row["block_id"] = block_id
        lift_audits.extend(block_lift_audits)
        for query in QUERY_POSITIONS:
            query_cases = [
                case
                for case in causal_cases
                if int(case["query_position"]) == query
            ]
            checkpoint_path = (
                output_dir
                / "checkpoints"
                / "interventions"
                / f"{block_id}_q{query}.pt"
            )
            rows, identity, runtime = _run_query_interventions(
                model=model,
                input_ids=input_ids,
                token_ids=token_ids,
                block_id=block_id,
                baseline=baseline,
                query=query,
                cases=query_cases,
                unembedding=unembedding,
                checkpoint_path=checkpoint_path,
            )
            case_rows.extend(rows)
            identity_audits.append(
                {"block_id": block_id, "query_position": query, **identity}
            )
            runtimes.append({"phase": "finite_intervention", **runtime})
            intervention_relative = str(checkpoint_path.relative_to(output_dir))
            intervention_inventory[intervention_relative] = str(
                runtime["intervention_checkpoint_sha256"]
            )
        # Natural targets are never needed by a later block.
        del targets, causal_cases
        _atomic_json(
            output_dir / "evaluation_progress.json",
            {
                "completed_blocks": block_index + 1,
                "case_rows": len(case_rows),
                "prediction_freeze_sha256": prediction_freeze_sha256,
            },
        )
    expected_rows = (
        len(block_ids) * len(QUERY_POSITIONS) * N_HEADS * len(REPLACEMENT_ARMS)
    )
    if len(case_rows) != expected_rows:
        raise CausalProgramValidityFailure(
            f"case row count changed: {len(case_rows)} != {expected_rows}"
        )

    # All raw/checkpoint integrity gates precede every scientific/success
    # output.  A failure here leaves only configuration/progress artifacts.
    checkpoints = sorted((output_dir / "checkpoints").rglob("*.pt"))
    expected_checkpoints = {
        *(f"checkpoints/predictions/{block_id}.pt" for block_id in block_ids),
        *(f"checkpoints/targets/{block_id}.pt" for block_id in block_ids),
        *(
            f"checkpoints/interventions/{block_id}_q{query}.pt"
            for block_id in block_ids
            for query in QUERY_POSITIONS
        ),
    }
    observed_checkpoints = {
        str(path.relative_to(output_dir)) for path in checkpoints
    }
    if observed_checkpoints != expected_checkpoints:
        raise CausalProgramValidityFailure(
            "checkpoint inventory changed: "
            f"missing={sorted(expected_checkpoints - observed_checkpoints)}, "
            f"extra={sorted(observed_checkpoints - expected_checkpoints)}"
        )
    creation_time_checkpoint_hashes = {
        **prediction_inventory,
        **target_inventory,
        **intervention_inventory,
    }
    if set(creation_time_checkpoint_hashes) != expected_checkpoints:
        raise CausalProgramValidityFailure(
            "creation-time checkpoint hash inventory changed"
        )
    if any(
        _sha256(output_dir / relative) != expected_hash
        for relative, expected_hash in creation_time_checkpoint_hashes.items()
    ):
        raise CausalProgramValidityFailure(
            "a checkpoint changed after its creation-time hash was recorded"
        )
    if _sha256(prediction_freeze_path) != prediction_freeze_sha256:
        raise CausalProgramValidityFailure("prediction freeze manifest changed")
    if any(
        _sha256(output_dir / relative) != expected_hash
        for relative, expected_hash in copied_fit_hashes.items()
    ):
        raise CausalProgramValidityFailure(
            "a copied fit-provenance input changed during causal evaluation"
        )
    checkpoint_hashes = dict(sorted(creation_time_checkpoint_hashes.items()))

    block_rows = _block_metrics(case_rows, block_ids)
    per_head_rows = _per_head_block_metrics(case_rows, block_ids)
    aggregates, paired = _aggregate(
        block_rows=block_rows,
        block_ids=block_ids,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
    )
    per_head_summary = _aggregate_per_head(
        rows=per_head_rows,
        block_ids=block_ids,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
    )
    numerical_validity = {
        "predictions_globally_frozen_before_any_target": True,
        "phase2_predictions_reloaded_from_hash_frozen_checkpoints": True,
        "prediction_freeze_sha256": prediction_freeze_sha256,
        "target_captures_before_prediction_freeze": 0,
        "v_computed_internally_by_model_during_allowed_forward": True,
        "v_or_ov_target_captured_stored_or_passed_to_predictor_before_freeze": False,
        "final_output_probabilities_entered_predictors": False,
        "program_lift_natural_vector_argument_exists": False,
        "query_mean_unembedding_passed_to_phase2_decoder": False,
        "query_mean_unembedding_retained_as_allowed_checkpoint_provenance": True,
        "decoder_basis": BASIS_NAME,
        "maximum_basis_offset_absolute_value": max(
            float(row["basis_offset_maximum_absolute_value"])
            for row in lift_audits
        ),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "maximum_basis_condition": max(
            float(row["basis_condition"]) for row in lift_audits
        ),
        "maximum_q_orthogonality_error": max(
            float(row["q_orthogonality_error"]) for row in lift_audits
        ),
        "maximum_selected_value_relative_error": max(
            float(row["selected_value_relative_error"]) for row in lift_audits
        ),
        "maximum_achieved_edge_selected_value_relative_error": max(
            float(row["achieved_edge_selected_value_relative_error"])
            for row in lift_audits
        ),
        "maximum_allowed_target_resid_pre_absolute_error": max(
            float(row["maximum_allowed_target_resid_pre_absolute_error"])
            for row in target_audits
        ),
        "maximum_allowed_target_attention_absolute_error": max(
            float(row["maximum_allowed_target_attention_absolute_error"])
            for row in target_audits
        ),
        "maximum_unit_edge_absolute_error": max(
            float(row["maximum_unit_edge_absolute_error"])
            for row in target_audits
        ),
        "maximum_unit_edge_relative_l2_error": max(
            float(row["maximum_unit_edge_relative_l2_error"])
            for row in target_audits
        ),
        "maximum_resid_mid_identity_absolute_error": max(
            float(row["resid_mid_identity_maximum_absolute_error"])
            for row in target_audits
        ),
        "maximum_head_sum_identity_absolute_error": max(
            float(row["head_sum_identity_maximum_absolute_error"])
            for row in target_audits
        ),
        "maximum_edge_sum_absolute_error": max(
            float(row["maximum_edge_sum_absolute_error"])
            for row in target_audits
        ),
        "maximum_realized_shift_absolute_error": max(
            float(row["maximum_realized_shift_absolute_error"])
            for row in identity_audits
        ),
        "maximum_realized_shift_relative_l2_error": max(
            float(row["maximum_realized_shift_relative_l2_error"])
            for row in identity_audits
        ),
        "maximum_same_batch_natural_absolute_error": max(
            float(row["maximum_same_batch_natural_absolute_error"])
            for row in identity_audits
        ),
        "maximum_same_batch_natural_relative_l2_error": max(
            float(row["maximum_same_batch_natural_relative_l2_error"])
            for row in identity_audits
        ),
        "maximum_natural_hidden_absolute_error": max(
            float(row["maximum_natural_hidden_absolute_error"])
            for row in identity_audits
        ),
        "maximum_natural_hidden_relative_l2_error": max(
            float(row["maximum_natural_hidden_relative_l2_error"])
            for row in identity_audits
        ),
        "minimum_natural_hidden_cosine": min(
            float(row["minimum_natural_hidden_cosine"])
            for row in identity_audits
        ),
        "natural_no_op_nonzero_elements": sum(
            int(row["natural_no_op_nonzero_elements"]) for row in identity_audits
        ),
    }
    if (
        numerical_validity["decoder_basis"] != BASIS_NAME
        or numerical_validity["maximum_basis_offset_absolute_value"] != 0.0
        or numerical_validity["maximum_basis_condition"] >= MAX_BASIS_CONDITION
        or numerical_validity["maximum_q_orthogonality_error"]
        > MAX_Q_ORTHOGONALITY_ERROR
        or numerical_validity["maximum_selected_value_relative_error"]
        > MAX_SELECTED_VALUE_RELATIVE_ERROR
        or numerical_validity[
            "maximum_achieved_edge_selected_value_relative_error"
        ]
        > MAX_SELECTED_VALUE_RELATIVE_ERROR
    ):
        raise CausalProgramValidityFailure("pooled sparse-lift gate failed")

    _atomic_csv(output_dir / "case_metrics.csv", case_rows)
    _atomic_csv(output_dir / "block_metrics.csv", block_rows)
    _atomic_csv(output_dir / "per_head_block_metrics.csv", per_head_rows)
    _atomic_csv(output_dir / "prediction_audit.csv", prediction_audits)
    _atomic_csv(output_dir / "target_acquisition_audit.csv", target_audits)
    _atomic_csv(output_dir / "sparse_lift_audit.csv", lift_audits)
    _atomic_csv(output_dir / "intervention_identity_audit.csv", identity_audits)
    _atomic_csv(output_dir / "runtime.csv", runtimes)
    _atomic_json(
        output_dir / "aggregate.json",
        {"aggregates": aggregates, "paired_contrasts": paired},
    )
    _atomic_json(output_dir / "per_head_summary.json", per_head_summary)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis_name": protocol["analysis_name"],
        "analysis_fingerprint": analysis_fingerprint,
        "phase": EXPECTED_ROLE,
        "validity_passed": True,
        "scientific_endpoint": "CAUSAL_DEVELOPMENT_COMPLETE",
        "completion_marker": "manifest.json",
        "primary_acceptance": {
            "passed": None,
            "status": "development_only_no_final_gate",
        },
        "aggregates": aggregates,
        "paired_contrasts": paired,
        "metric_directions": {
            "lower_is_better": sorted(LOWER_IS_BETTER_METRICS),
            "descriptive_no_preference": sorted(DESCRIPTIVE_METRICS),
            "all_other_reported_contrasts": "higher_is_better",
        },
        "numerical_validity": numerical_validity,
        "counts": {
            "independent_blocks": len(block_ids),
            "tokens": len(block_ids) * MAX_SEQ_LEN,
            "qk_selected_edge_cases": len(block_ids)
            * len(QUERY_POSITIONS)
            * N_HEADS,
            "program_case_rows": len(case_rows),
            "finite_forward_chunks": sum(
                int(row.get("chunks", 0))
                for row in runtimes
                if row["phase"] == "finite_intervention"
            ),
            "prediction_rows_frozen_before_targets": len(block_ids)
            * len(QUERY_POSITIONS)
            * N_HEADS
            * TOP_K
            * len(PREDICTED_ARMS),
            "untouched_final_blocks_used": 0,
            "technical_reserve_blocks_used": 0,
        },
        "program": program_metadata,
        "fit_provenance": fit_metadata,
        "copied_fit_provenance_sha256": copied_fit_hashes,
        "bootstrap": {"draws": bootstrap_draws, "seed": bootstrap_seed},
        "claim_boundary": protocol.get(
            "claim_boundary",
            "development-only GPT-2 L10 QK-argmax edges; no untouched-final claim",
        ),
        "runtime_seconds": time.monotonic() - started,
        "cuda": {
            "device_name": torch.cuda.get_device_name(0),
            "maximum_peak_allocated_bytes": max(
                int(row["cuda_peak_allocated_bytes"]) for row in runtimes
            ),
        },
        "software": EXPECTED_SOFTWARE,
    }
    _atomic_json(output_dir / "summary.json", summary)

    output_names = (
        "config.json",
        "analysis_block_selection.json",
        "prediction_progress.json",
        "prediction_freeze.json",
        "evaluation_progress.json",
        "case_metrics.csv",
        "block_metrics.csv",
        "per_head_block_metrics.csv",
        "prediction_audit.csv",
        "target_acquisition_audit.csv",
        "sparse_lift_audit.csv",
        "intervention_identity_audit.csv",
        "runtime.csv",
        "aggregate.json",
        "per_head_summary.json",
        "summary.json",
    )
    _atomic_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": protocol["analysis_name"],
            "analysis_fingerprint": analysis_fingerprint,
            "scientific_endpoint": summary["scientific_endpoint"],
            "input_sha256": input_hashes,
            "outputs_sha256": {
                name: _sha256(output_dir / name) for name in output_names
            },
            "checkpoint_sha256": checkpoint_hashes,
            "copied_fit_provenance_sha256": copied_fit_hashes,
            "prediction_freeze_sha256": prediction_freeze_sha256,
            "raw_activation_outputs_written": len(checkpoints),
            "complete": True,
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
    summary_path = output_dir / "summary.json"
    success_manifest_path = output_dir / "manifest.json"
    if summary_path.is_file() and not success_manifest_path.is_file():
        os.replace(summary_path, output_dir / "incomplete_summary.json")
    scientific_names = {
        "case_metrics.csv",
        "block_metrics.csv",
        "per_head_block_metrics.csv",
        "prediction_audit.csv",
        "target_acquisition_audit.csv",
        "sparse_lift_audit.csv",
        "intervention_identity_audit.csv",
        "runtime.csv",
        "aggregate.json",
        "per_head_summary.json",
        "summary.json",
        "incomplete_summary.json",
        "manifest.json",
    }
    scientific_written = sorted(
        name for name in scientific_names if (output_dir / name).is_file()
    )
    _atomic_json(
        output_dir / "failure.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_source_commit": analysis_source_commit,
            "validity_passed": False if endpoint == "VALIDITY_FAILURE" else None,
            "scientific_endpoint": endpoint,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "scientific_metrics_written": bool(scientific_written),
            "scientific_outputs_written": scientific_written,
        },
    )
    checkpoints = sorted((output_dir / "checkpoints").rglob("*.pt"))
    outputs = sorted(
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
            "scientific_metrics_written": bool(scientific_written),
            "scientific_outputs_written": scientific_written,
            "outputs_sha256": {path.name: _sha256(path) for path in outputs},
            "checkpoint_sha256": {
                str(path.relative_to(output_dir)): _sha256(path)
                for path in checkpoints
            },
            "complete": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--raw-corpus", type=Path, required=True)
    parser.add_argument("--fit-manifest", type=Path, required=True)
    parser.add_argument("--fit-summary", type=Path, required=True)
    parser.add_argument("--fit-replay-audit", type=Path, required=True)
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
            raw_corpus_path=args.raw_corpus,
            fit_manifest_path=args.fit_manifest,
            fit_summary_path=args.fit_summary,
            fit_replay_audit_path=args.fit_replay_audit,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            analysis_source_commit=args.analysis_source_commit,
        )
    except (
        CausalProgramValidityFailure,
        ContextProgramValidityError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        if not output_preexisted:
            _write_failure_artifact(
                output_dir=args.output_dir,
                endpoint="VALIDITY_FAILURE",
                error=error,
                analysis_source_commit=args.analysis_source_commit,
            )
        raise
    except (TechnicalGpuFailure, RuntimeError, OSError) as error:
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
