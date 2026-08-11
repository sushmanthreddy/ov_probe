"""Run the source-site OV experiment on an actual tiny Hugging Face GPT-2.

The model is randomly initialized and intentionally too small for semantic
claims.  Its purpose is to establish the exact GPT-2 causal site, validate
head/source-edge reconstruction against live module tensors, and compare the
pre-MLP and post-block Jacobians under a measured intervention.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from jlens.fitting import jacobian_for_prompt, valid_position_mask
from jlens.hf import from_hf
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from ovprobe.gpt2_ov import edge_writes_for_head, head_results_from_c_proj_input
from ovprobe.source_site import jacobian_for_prompt_at_module, transport_residual

SEED = 20260810
TOKEN_IDS = (0, 5, 11, 7, 3, 19, 2, 13)


class _FixedTokenizer:
    bos_token_id = 0
    add_bos_token = False

    def __call__(
        self,
        text: str,
        *,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 128,
    ) -> SimpleNamespace:
        del text, return_tensors, truncation
        return SimpleNamespace(
            input_ids=torch.tensor([TOKEN_IDS[:max_length]], dtype=torch.long)
        )

    def decode(self, token_ids: Any, **kwargs: Any) -> str:
        del kwargs
        return " ".join(str(int(token_id)) for token_id in token_ids)


def _error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    difference = actual - expected
    expected_norm = torch.linalg.vector_norm(expected)
    return {
        "max_abs_error": float(difference.abs().max().item()),
        "relative_l2_error": float(
            (torch.linalg.vector_norm(difference) / expected_norm).item()
        ),
    }


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            left.reshape(1, -1), right.reshape(1, -1), dim=1
        ).item()
    )


def _matrix_comparison(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    metrics = _error_metrics(left, right)
    metrics["cosine"] = _cosine(left, right)
    return metrics


def _capture_live_attention(
    hf_model: GPT2LMHeadModel, input_ids: torch.Tensor
) -> dict[str, torch.Tensor]:
    block = hf_model.transformer.h[0]
    captured: dict[str, torch.Tensor] = {}

    def capture_block_input(module: nn.Module, inputs: tuple[Any, ...]) -> None:
        del module
        captured["resid_pre"] = inputs[0].detach().clone()

    def capture_qkv(
        module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor
    ) -> None:
        del module, inputs
        captured["qkv"] = output.detach().clone()

    def capture_projection_input(
        module: nn.Module, inputs: tuple[Any, ...]
    ) -> None:
        del module
        captured["c_proj_input"] = inputs[0].detach().clone()

    def capture_projection_output(
        module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor
    ) -> None:
        del module, inputs
        captured["c_proj_output"] = output.detach().clone()

    def capture_resid_mid(module: nn.Module, inputs: tuple[Any, ...]) -> None:
        del module
        captured["resid_mid"] = inputs[0].detach().clone()

    handles = [
        block.register_forward_pre_hook(capture_block_input),
        block.attn.c_attn.register_forward_hook(capture_qkv),
        block.attn.c_proj.register_forward_pre_hook(capture_projection_input),
        block.attn.c_proj.register_forward_hook(capture_projection_output),
        block.ln_2.register_forward_pre_hook(capture_resid_mid),
    ]
    try:
        with torch.no_grad():
            outputs = hf_model(
                input_ids=input_ids,
                output_attentions=True,
                use_cache=False,
            )
        captured["attention_pattern"] = outputs.attentions[0].detach().clone()
    finally:
        for handle in handles:
            handle.remove()
    return captured


def _target_with_c_proj_perturbation(
    lens_model: Any,
    input_ids: torch.Tensor,
    *,
    source_module: nn.Module,
    target_module: nn.Module,
    position_mask: torch.Tensor,
    delta: torch.Tensor | None,
    scale: float = 0.0,
) -> torch.Tensor:
    captured: dict[str, torch.Tensor] = {}

    def perturb(
        module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor
    ) -> torch.Tensor:
        del module, inputs
        if delta is None:
            return output
        shift = torch.zeros_like(output)
        shift[:, position_mask.to(output.device), :] = scale * delta.to(output)
        return output + shift

    def capture_target(module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        tensor = output if torch.is_tensor(output) else output[0]
        captured["target"] = tensor.detach().clone()

    handles = [target_module.register_forward_hook(capture_target)]
    if delta is not None:
        handles.append(source_module.register_forward_hook(perturb))
    try:
        with torch.no_grad():
            lens_model.forward(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return captured["target"]


def collect_tiny_gpt2_experiment() -> dict[str, Any]:
    """Execute the experiment and return its compact, JSON-safe measurements."""
    torch.manual_seed(SEED)
    config = GPT2Config(
        vocab_size=64,
        n_positions=16,
        n_ctx=16,
        n_embd=16,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=1,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    config._attn_implementation = "eager"
    hf_model = GPT2LMHeadModel(config).double()
    lens_model = from_hf(hf_model, _FixedTokenizer(), force_bos=False)
    prompt = "fixed-token-prompt"
    input_ids = lens_model.encode(prompt, max_length=16)
    seq_len = input_ids.shape[1]
    position_mask = valid_position_mask(seq_len, skip_first=0)
    n_valid = int(position_mask.sum())
    block = hf_model.transformer.h[0]

    j_mid, _, _ = jacobian_for_prompt_at_module(
        lens_model,
        prompt,
        block.ln_2,
        source_at="input",
        target_layer=1,
        dim_batch=8,
        max_seq_len=16,
        skip_first=0,
    )
    j_c_proj, _, _ = jacobian_for_prompt_at_module(
        lens_model,
        prompt,
        block.attn.c_proj,
        source_at="output",
        target_layer=1,
        dim_batch=8,
        max_seq_len=16,
        skip_first=0,
    )
    j_post_map, _, _ = jacobian_for_prompt(
        lens_model,
        prompt,
        source_layers=[0],
        target_layer=1,
        dim_batch=8,
        max_seq_len=16,
        skip_first=0,
    )
    j_post = j_post_map[0]

    captured = _capture_live_attention(hf_model, input_ids)
    resid_mid_expected = captured["resid_pre"] + captured["c_proj_output"]
    head_results = head_results_from_c_proj_input(
        captured["c_proj_input"], block.attn.c_proj.weight.detach(), config.n_head
    )
    projection_expected = head_results.sum(dim=2) + block.attn.c_proj.bias.detach()

    _, _, value_projection = captured["qkv"].split(config.n_embd, dim=-1)
    values = value_projection.reshape(
        value_projection.shape[0], seq_len, config.n_head, config.n_embd // config.n_head
    )
    output_weights = block.attn.c_proj.weight.detach().reshape(
        config.n_head, config.n_embd // config.n_head, config.n_embd
    )
    edge_errors = []
    for head in range(config.n_head):
        edges = edge_writes_for_head(
            captured["attention_pattern"][:, head],
            values[:, :, head],
            output_weights[head],
        )
        edge_errors.append(
            _error_metrics(edges.sum(dim=2), head_results[:, :, head])
        )

    delta_generator = torch.Generator().manual_seed(SEED + 1)
    delta = torch.randn(config.n_embd, generator=delta_generator, dtype=torch.float64)
    delta = delta / torch.linalg.vector_norm(delta)
    predicted_mid = transport_residual(delta.float(), j_mid).double()
    predicted_c_proj = transport_residual(delta.float(), j_c_proj).double()
    predicted_post_mismatch = transport_residual(delta.float(), j_post).double()
    target_module = hf_model.transformer.h[1]
    intervention_results: dict[str, Any] = {}
    for epsilon in (1e-2, 1e-3, 1e-4):
        target_plus = _target_with_c_proj_perturbation(
            lens_model,
            input_ids,
            source_module=block.attn.c_proj,
            target_module=target_module,
            position_mask=position_mask,
            delta=delta,
            scale=epsilon,
        )
        target_minus = _target_with_c_proj_perturbation(
            lens_model,
            input_ids,
            source_module=block.attn.c_proj,
            target_module=target_module,
            position_mask=position_mask,
            delta=delta,
            scale=-epsilon,
        )
        empirical = (
            target_plus[:, position_mask].sum(dim=1)
            - target_minus[:, position_mask].sum(dim=1)
        ).squeeze(0) / (2 * epsilon * n_valid)
        intervention_results[f"{epsilon:.0e}"] = {
            "j_mid": {
                **_error_metrics(predicted_mid, empirical),
                "cosine": _cosine(predicted_mid, empirical),
            },
            "j_c_proj": {
                **_error_metrics(predicted_c_proj, empirical),
                "cosine": _cosine(predicted_c_proj, empirical),
            },
            "j_post_site_mismatch": {
                **_error_metrics(predicted_post_mismatch, empirical),
                "cosine": _cosine(predicted_post_mismatch, empirical),
            },
        }

    return {
        "schema_version": 1,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "scope": (
            "Random tiny GPT-2 plumbing experiment only; no lexical, head-quality, "
            "or pretrained-model claim."
        ),
        "environment": {
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "jlens_version": importlib.metadata.version("jlens"),
            "device": str(next(hf_model.parameters()).device),
            "dtype": str(next(hf_model.parameters()).dtype),
            "cuda_available": torch.cuda.is_available(),
        },
        "config": {
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "d_model": config.n_embd,
            "vocab_size": config.vocab_size,
            "token_ids": list(TOKEN_IDS),
            "seq_len": seq_len,
            "n_valid_positions": n_valid,
            "attention_implementation": config._attn_implementation,
            "dropout": 0.0,
        },
        "live_tensor_identities": {
            "resid_mid_equals_resid_pre_plus_c_proj": _error_metrics(
                captured["resid_mid"], resid_mid_expected
            ),
            "head_sum_plus_shared_bias_equals_c_proj": _error_metrics(
                projection_expected, captured["c_proj_output"]
            ),
            "per_head_source_edge_sum": edge_errors,
        },
        "jacobian_site_comparisons": {
            "j_mid_vs_eval_c_proj_output": _matrix_comparison(j_mid, j_c_proj),
            "j_mid_vs_post_block": _matrix_comparison(j_mid, j_post),
            "j_mid_frobenius_norm": float(torch.linalg.matrix_norm(j_mid).item()),
            "j_post_frobenius_norm": float(torch.linalg.matrix_norm(j_post).item()),
        },
        "uniform_valid_position_central_difference": intervention_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/experiments/tiny_gpt2_ov_source_site.json"),
        help="JSON output path (default: %(default)s)",
    )
    args = parser.parse_args()
    result = collect_tiny_gpt2_experiment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
