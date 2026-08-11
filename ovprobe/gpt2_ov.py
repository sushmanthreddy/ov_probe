"""Pure-tensor identities used by the GPT-2 OV probe."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SignedTokenSelection:
    """Canonical promote/suppress token IDs for one lexical score vector."""

    promote_token_ids: tuple[int, ...]
    suppress_token_ids: tuple[int, ...]


def head_results_from_c_proj_input(
    c_proj_input: torch.Tensor,
    c_proj_weight: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Decompose a Hugging Face GPT-2 ``c_proj`` output into head writes.

    Hugging Face's ``Conv1D`` stores its weight as ``[input_dim, output_dim]``.
    The concatenated input is split into contiguous head slices, and each slice
    is multiplied by the matching weight rows.  The returned tensor has shape
    ``[..., num_heads, output_dim]``.  Its head sum excludes the one shared
    ``c_proj`` bias by design.
    """
    if c_proj_input.ndim < 1:
        raise ValueError("c_proj_input must have at least one dimension")
    if c_proj_weight.ndim != 2:
        raise ValueError(
            f"c_proj_weight must be rank two; got {tuple(c_proj_weight.shape)}"
        )
    if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
        raise ValueError(f"num_heads must be a positive integer, got {num_heads!r}")
    input_dim, output_dim = c_proj_weight.shape
    if c_proj_input.shape[-1] != input_dim:
        raise ValueError(
            f"input width {c_proj_input.shape[-1]} does not match c_proj weight "
            f"input width {input_dim}"
        )
    if input_dim % num_heads:
        raise ValueError(
            f"input width {input_dim} is not divisible by {num_heads} heads"
        )
    head_dim = input_dim // num_heads
    head_inputs = c_proj_input.reshape(*c_proj_input.shape[:-1], num_heads, head_dim)
    head_weights = c_proj_weight.reshape(num_heads, head_dim, output_dim)
    return torch.einsum("...hd,hdo->...ho", head_inputs, head_weights)


def edge_writes_for_head(
    attention_pattern: torch.Tensor,
    values: torch.Tensor,
    output_weight: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct each source edge's post-``W_O`` write for one head.

    Args:
        attention_pattern: Attention probabilities ``[batch, query, source]``.
        values: Per-source head values ``[batch, source, head_dim]``.
        output_weight: This head's output matrix ``[head_dim, d_model]``.

    Returns:
        Edge writes with shape ``[batch, query, source, d_model]``.  Summing
        over ``source`` reconstructs the selected head's aggregate result.
    """
    if attention_pattern.ndim != 3:
        raise ValueError(
            "attention_pattern must have shape [batch, query, source]; "
            f"got {tuple(attention_pattern.shape)}"
        )
    if values.ndim != 3:
        raise ValueError(
            "values must have shape [batch, source, head_dim]; "
            f"got {tuple(values.shape)}"
        )
    if output_weight.ndim != 2:
        raise ValueError(
            "output_weight must have shape [head_dim, d_model]; "
            f"got {tuple(output_weight.shape)}"
        )
    batch, _, source = attention_pattern.shape
    if values.shape[:2] != (batch, source):
        raise ValueError(
            "attention/value batch or source dimensions disagree: "
            f"{tuple(attention_pattern.shape)} versus {tuple(values.shape)}"
        )
    if values.shape[2] != output_weight.shape[0]:
        raise ValueError(
            f"value width {values.shape[2]} does not match output weight input "
            f"width {output_weight.shape[0]}"
        )
    return torch.einsum(
        "bqs,bsd,do->bqso", attention_pattern, values, output_weight
    )


def canonical_signed_topk(scores: torch.Tensor, k: int) -> SignedTokenSelection:
    """Select deterministic, disjoint high- and low-score token IDs.

    Scores are ordered by value and then ascending token ID.  Promotion is
    selected first; suppression uses the remaining IDs.  This explicit rule
    resolves an all-tied boundary without returning the same token in both
    signed sets.  Requiring ``2*k <= vocab_size`` guarantees enough IDs.
    """
    if scores.ndim != 1:
        raise ValueError(f"scores must be rank one; got shape {tuple(scores.shape)}")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    vocab_size = scores.numel()
    if 2 * k > vocab_size:
        raise ValueError(
            f"need 2*k <= vocab_size for disjoint signed sets; got k={k}, "
            f"vocab_size={vocab_size}"
        )
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must all be finite")
    values = scores.detach().to(device="cpu", dtype=torch.float64).tolist()
    token_ids = range(vocab_size)
    promote = tuple(sorted(token_ids, key=lambda token: (-values[token], token))[:k])
    promoted = set(promote)
    suppress = tuple(
        sorted(
            (token for token in token_ids if token not in promoted),
            key=lambda token: (values[token], token),
        )[:k]
    )
    return SignedTokenSelection(promote, suppress)


def full_context_readout_jvp(
    final_norm: Callable[[torch.Tensor], torch.Tensor],
    unembed: Callable[[torch.Tensor], torch.Tensor],
    base_residual: torch.Tensor,
    delta: torch.Tensor,
    *,
    create_graph: bool = False,
) -> torch.Tensor:
    """Differentiate final-norm-plus-unembedding at the full residual.

    This is the additive first-order readout for ``delta``.  It deliberately
    does not normalize ``delta`` in isolation.
    """
    if base_residual.shape != delta.shape:
        raise ValueError(
            f"base_residual and delta must share a shape; got "
            f"{tuple(base_residual.shape)} and {tuple(delta.shape)}"
        )
    if not base_residual.is_floating_point() or not delta.is_floating_point():
        raise TypeError("base_residual and delta must have floating dtypes")

    def readout(residual: torch.Tensor) -> torch.Tensor:
        return unembed(final_norm(residual))

    _, tangent = torch.autograd.functional.jvp(
        readout,
        (base_residual,),
        (delta,),
        create_graph=create_graph,
        strict=True,
    )
    return tangent
