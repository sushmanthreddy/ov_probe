"""Deterministic CPU audit for the OV probe's algebraic validation gates."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from jlens.fitting import jacobian_for_prompt
from torch import nn

from ovprobe.gpt2_ov import (
    canonical_signed_topk,
    edge_writes_for_head,
    full_context_readout_jvp,
    head_results_from_c_proj_input,
)
from ovprobe.source_site import jacobian_for_prompt_at_module

SEED = 20260810


class _AuditBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attention = nn.Linear(d_model, d_model, bias=False)
        self.mid_tap = nn.Identity()
        self.mlp = nn.Linear(d_model, d_model, bias=False)
        self.post_tap = nn.Identity()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        mid = self.mid_tap(hidden + self.attention(hidden))
        return self.post_tap(mid + self.mlp(mid))


class _AuditModel(nn.Module):
    def __init__(self, d_model: int = 6, n_layers: int = 2) -> None:
        super().__init__()
        torch.manual_seed(SEED)
        self.d_model = d_model
        self.n_layers = n_layers
        self.embedding = nn.Embedding(64, d_model)
        self.layers = nn.ModuleList(
            [_AuditBlock(d_model) for _ in range(n_layers)]
        )
        self.tokenizer = None
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def encode(self, text: str, *, max_length: int = 128) -> torch.Tensor:
        token_ids = [ord(character) % 64 for character in text[:max_length]]
        return torch.tensor([token_ids], dtype=torch.long)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden

    def unembed(self, residual: torch.Tensor) -> torch.Tensor:
        return residual


def _error_gate(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_abs_tolerance: float,
    relative_l2_tolerance: float,
) -> dict[str, Any]:
    difference = actual - expected
    max_abs_error = float(difference.abs().max().item())
    expected_norm = torch.linalg.vector_norm(expected)
    relative_l2_error = float(
        (torch.linalg.vector_norm(difference) / expected_norm).item()
    )
    return {
        "max_abs_error": max_abs_error,
        "max_abs_tolerance": max_abs_tolerance,
        "relative_l2_error": relative_l2_error,
        "relative_l2_tolerance": relative_l2_tolerance,
        "passed": (
            max_abs_error <= max_abs_tolerance
            and relative_l2_error <= relative_l2_tolerance
        ),
    }


def _minimum_gate(value: float, minimum: float) -> dict[str, Any]:
    return {"value": value, "minimum": minimum, "passed": value >= minimum}


def collect_cpu_audit() -> dict[str, Any]:
    """Run every deterministic gate and return a JSON-serializable record."""
    model = _AuditModel()
    block = model.layers[0]
    prompt = "source-site"
    mid_jacobian, seq_len, n_valid = jacobian_for_prompt_at_module(
        model,
        prompt,
        block.mid_tap,
        target_layer=0,
        dim_batch=4,
        skip_first=0,
    )
    post_jacobian, _, _ = jacobian_for_prompt_at_module(
        model,
        prompt,
        block.post_tap,
        target_layer=0,
        dim_batch=4,
        skip_first=0,
    )
    identity = torch.eye(model.d_model)
    expected_mid = identity + block.mlp.weight.detach()
    upstream_jacobians, _, _ = jacobian_for_prompt(
        model,
        prompt,
        source_layers=[0],
        target_layer=1,
        dim_batch=4,
        skip_first=0,
    )
    adapted_block_jacobian, _, _ = jacobian_for_prompt_at_module(
        model,
        prompt,
        model.layers[0],
        target_layer=1,
        dim_batch=4,
        skip_first=0,
    )

    generator = torch.Generator().manual_seed(SEED)
    projection_input = torch.randn(
        2, 5, 12, generator=generator, dtype=torch.float64
    )
    projection_weight = torch.randn(
        12, 12, generator=generator, dtype=torch.float64
    )
    projection_bias = torch.randn(12, generator=generator, dtype=torch.float64)
    head_results = head_results_from_c_proj_input(
        projection_input, projection_weight, num_heads=3
    )
    reconstructed_projection = head_results.sum(dim=-2) + projection_bias
    direct_projection = projection_input @ projection_weight + projection_bias

    raw_pattern = torch.rand(2, 4, 4, generator=generator, dtype=torch.float64)
    pattern = raw_pattern / raw_pattern.sum(dim=-1, keepdim=True)
    values = torch.randn(2, 4, 3, generator=generator, dtype=torch.float64)
    output_weight = torch.randn(3, 7, generator=generator, dtype=torch.float64)
    edge_writes = edge_writes_for_head(pattern, values, output_weight)
    direct_head_result = (pattern @ values) @ output_weight

    signed = canonical_signed_topk(
        torch.tensor([3.0, 3.0, -2.0, -2.0, 3.0, -2.0, 1.0, 0.0]),
        k=3,
    )

    final_norm = nn.LayerNorm(4, elementwise_affine=True, dtype=torch.float64)
    unembed = nn.Linear(4, 7, bias=False, dtype=torch.float64)
    with torch.no_grad():
        final_norm.weight.copy_(torch.tensor([0.7, 1.1, 1.4, 0.8]))
        final_norm.bias.copy_(torch.tensor([0.2, -0.1, 0.3, 0.05]))
        unembed.weight.copy_(
            torch.tensor(
                [
                    [0.2, -0.4, 0.1, 0.3],
                    [0.7, 0.2, -0.5, 0.4],
                    [-0.1, 0.6, 0.8, -0.2],
                    [0.5, -0.3, 0.2, 0.9],
                    [-0.8, 0.4, 0.3, 0.1],
                    [0.6, 0.5, -0.7, 0.2],
                    [0.3, -0.9, 0.4, 0.7],
                ],
                dtype=torch.float64,
            )
        )
    base = torch.tensor([[1.2, -0.7, 0.4, 2.1]], dtype=torch.float64)
    delta = torch.tensor([[0.3, -0.2, 0.5, -0.1]], dtype=torch.float64)
    tangent = full_context_readout_jvp(final_norm, unembed, base, delta)
    epsilon = 1e-6
    finite_difference = (
        unembed(final_norm(base + epsilon * delta)) - unembed(final_norm(base))
    ) / epsilon
    isolated_readout = unembed(final_norm(delta))

    gates = {
        "mid_source_jacobian": _error_gate(
            mid_jacobian,
            expected_mid,
            max_abs_tolerance=1e-6,
            relative_l2_tolerance=1e-6,
        ),
        "post_source_jacobian": _error_gate(
            post_jacobian,
            identity,
            max_abs_tolerance=1e-6,
            relative_l2_tolerance=1e-6,
        ),
        "upstream_block_estimator_equivalence": _error_gate(
            adapted_block_jacobian,
            upstream_jacobians[0],
            max_abs_tolerance=1e-6,
            relative_l2_tolerance=1e-6,
        ),
        "c_proj_head_sum": _error_gate(
            reconstructed_projection,
            direct_projection,
            max_abs_tolerance=1e-12,
            relative_l2_tolerance=1e-12,
        ),
        "source_edge_sum": _error_gate(
            edge_writes.sum(dim=2),
            direct_head_result,
            max_abs_tolerance=1e-12,
            relative_l2_tolerance=1e-12,
        ),
        "full_context_jvp": _error_gate(
            tangent,
            finite_difference,
            max_abs_tolerance=1e-6,
            relative_l2_tolerance=1e-6,
        ),
        "isolated_norm_nonadditivity": _minimum_gate(
            float(torch.linalg.vector_norm(tangent - isolated_readout).item()),
            0.5,
        ),
    }
    all_gates_passed = all(gate["passed"] for gate in gates.values())
    return {
        "schema_version": 1,
        "audit_date_utc": datetime.now(timezone.utc).date().isoformat(),
        "seed": SEED,
        "environment": {
            "torch_version": torch.__version__,
            "jlens_version": importlib.metadata.version("jlens"),
            "cuda_available": torch.cuda.is_available(),
            "device": "cpu",
        },
        "source_site": {
            "d_model": model.d_model,
            "seq_len": seq_len,
            "n_valid_positions": n_valid,
            "mid_post_frobenius_distance": float(
                torch.linalg.matrix_norm(mid_jacobian - post_jacobian).item()
            ),
        },
        "signed_topk_tie_case": {
            "promote_token_ids": list(signed.promote_token_ids),
            "suppress_token_ids": list(signed.suppress_token_ids),
        },
        "finite_difference_epsilon": epsilon,
        "gates": gates,
        "all_gates_passed": all_gates_passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/audit/ov_source_site_cpu.json"),
        help="JSON output path (default: %(default)s)",
    )
    args = parser.parse_args()
    result = collect_cpu_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
