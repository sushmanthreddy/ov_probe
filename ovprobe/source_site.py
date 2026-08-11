"""Fit the pinned Jacobian-Lens estimator at an arbitrary residual site.

The public :mod:`jlens` fitter records residual-block outputs.  Attention-head
writes enter GPT-2 before the same block's MLP, so they instead require a
Jacobian rooted at that pre-MLP residual.  This module preserves the upstream
estimator and changes only the source hook.
"""

from __future__ import annotations

import math
from types import TracebackType
from typing import Any, Literal

import torch
from jlens.fitting import SKIP_FIRST_N_POSITIONS, valid_position_mask
from jlens.hooks import ActivationRecorder
from jlens.protocol import LensModel
from torch import nn


SourceSite = Literal["input", "output"]


class SourceActivationRecorder:
    """Record and autograd-root one module input or output invocation.

    The selected site must be a residual tensor directly, or tuple element zero.
    Reusing a module more than once in one model forward is rejected because a
    silently overwritten activation would define an ambiguous causal site.
    """

    def __init__(self, module: nn.Module, *, source_at: SourceSite) -> None:
        if source_at not in ("input", "output"):
            raise ValueError(
                f"source_at must be 'input' or 'output'; got {source_at!r}"
            )
        self._module = module
        self._source_at = source_at
        self._handle: torch.utils.hooks.RemovableHandle | None = None
        self._activation: torch.Tensor | None = None
        self._calls = 0

    def _record(self, candidate: Any) -> None:
        self._calls += 1
        if self._calls != 1:
            raise RuntimeError(
                "source module fired more than once in a single model forward"
            )
        if torch.is_tensor(candidate):
            tensor = candidate
        elif isinstance(candidate, (tuple, list)) and candidate:
            tensor = candidate[0]
        else:
            raise TypeError(
                f"source module {self._source_at} (or tuple element zero) "
                "is not a tensor"
            )
        if not torch.is_tensor(tensor):
            raise TypeError(
                f"source module {self._source_at} (or tuple element zero) "
                "is not a tensor"
            )
        if not (tensor.is_floating_point() or tensor.is_complex()):
            raise TypeError("source activation must have a differentiable dtype")
        # With frozen model parameters this makes the source activation the leaf
        # that roots the retained downstream graph, matching ActivationRecorder.
        tensor.requires_grad_(True)
        self._activation = tensor

    def _input_hook(self, module: nn.Module, inputs: Any) -> None:
        del module
        self._record(inputs)

    def _output_hook(self, module: nn.Module, inputs: Any, output: Any) -> None:
        del module, inputs
        self._record(output)

    @property
    def activation(self) -> torch.Tensor:
        """Return the sole recorded activation, failing if the hook never fired."""
        if self._calls != 1 or self._activation is None:
            raise RuntimeError(
                f"source module must fire exactly once; observed {self._calls} calls"
            )
        return self._activation

    @property
    def calls(self) -> int:
        """Number of source-module invocations observed in this context."""
        return self._calls

    def __enter__(self) -> SourceActivationRecorder:
        self._activation = None
        self._calls = 0
        if self._source_at == "input":
            self._handle = self._module.register_forward_pre_hook(self._input_hook)
        else:
            self._handle = self._module.register_forward_hook(self._output_hook)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class SourceInputRecorder(SourceActivationRecorder):
    """Record and autograd-root an arbitrary module's first input tensor."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__(module, source_at="input")


class SourceOutputRecorder(SourceActivationRecorder):
    """Record and autograd-root an arbitrary module's output tensor."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__(module, source_at="output")


def _resolve_target_layer(target_layer: int | None, n_layers: int) -> int:
    target = n_layers - 1 if target_layer is None else target_layer
    if target < 0:
        target += n_layers
    if not 0 <= target < n_layers:
        raise ValueError(
            f"target_layer={target_layer} out of range for {n_layers} layers"
        )
    return target


def _validate_activation_shape(
    name: str,
    activation: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    d_model: int,
) -> None:
    expected = (batch_size, seq_len, d_model)
    if tuple(activation.shape) != expected:
        raise ValueError(
            f"{name} activation must have shape {expected}; "
            f"got {tuple(activation.shape)}"
        )


def jacobian_for_prompt_at_module(
    model: LensModel,
    prompt: str,
    source_module: nn.Module,
    *,
    source_at: SourceSite = "output",
    target_layer: int | None = None,
    dim_batch: int = 8,
    max_seq_len: int = 128,
    skip_first: int = SKIP_FIRST_N_POSITIONS,
) -> tuple[torch.Tensor, int, int]:
    """Compute the upstream estimator from a module input or output site.

    This follows :func:`jlens.fitting.jacobian_for_prompt`: replicate the
    prompt across a dimension batch, place a one-hot cotangent at every valid
    target position, and mean each resulting gradient row over valid source
    positions.  Unlike the public block-index API, the source may be inside the
    target block.  For Hugging Face GPT-2, ``source_module=block.ln_2`` with
    ``source_at="input"`` records the exact residual immediately before that
    block's MLP; ``block.attn.c_proj`` output is equivalent only in eval mode
    when residual dropout is the identity.

    Returns:
        ``(jacobian, seq_len, n_valid_positions)`` where ``jacobian`` is a
        float32 CPU tensor with target dimensions in rows and source dimensions
        in columns.
    """
    if not isinstance(dim_batch, int) or isinstance(dim_batch, bool) or dim_batch <= 0:
        raise ValueError(f"dim_batch must be a positive integer, got {dim_batch!r}")
    if not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise ValueError(
            f"max_seq_len must be a positive integer, got {max_seq_len!r}"
        )

    n_layers = model.n_layers
    d_model = model.d_model
    target = _resolve_target_layer(target_layer, n_layers)
    input_ids = model.encode(prompt, max_length=max_seq_len)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            "model.encode must return input IDs with shape [1, seq_len]; "
            f"got {tuple(input_ids.shape)}"
        )
    seq_len = input_ids.shape[1]
    position_mask = valid_position_mask(seq_len, skip_first=skip_first)
    n_valid_positions = int(position_mask.sum())
    jacobian = torch.zeros(d_model, d_model, dtype=torch.float32)
    n_passes = math.ceil(d_model / dim_batch)

    with (
        SourceActivationRecorder(
            source_module, source_at=source_at
        ) as source_recorder,
        ActivationRecorder(model.layers, at=[target]) as target_recorder,
        torch.enable_grad(),
    ):
        model.forward(input_ids.expand(dim_batch, -1))
        source_activation = source_recorder.activation
        if target not in target_recorder.activations:
            raise RuntimeError(f"target layer {target} did not fire")
        target_activation = target_recorder.activations[target]
        _validate_activation_shape(
            "source",
            source_activation,
            batch_size=dim_batch,
            seq_len=seq_len,
            d_model=d_model,
        )
        _validate_activation_shape(
            "target",
            target_activation,
            batch_size=dim_batch,
            seq_len=seq_len,
            d_model=d_model,
        )

        valid_positions = position_mask.nonzero(as_tuple=True)[0].to(
            target_activation.device
        )
        batch_indices = torch.arange(dim_batch, device=target_activation.device)
        cotangent = torch.zeros_like(target_activation)

        for pass_idx, dim_start in enumerate(range(0, d_model, dim_batch)):
            n_dims = min(dim_batch, d_model - dim_start)
            cotangent.zero_()
            cotangent[
                batch_indices[:n_dims, None],
                valid_positions[None, :],
                dim_start + batch_indices[:n_dims, None],
            ] = 1.0
            (grad,) = torch.autograd.grad(
                outputs=target_activation,
                inputs=source_activation,
                grad_outputs=cotangent,
                retain_graph=(pass_idx < n_passes - 1),
            )
            source_positions = valid_positions.to(grad.device, non_blocking=True)
            rows = grad[:n_dims, source_positions, :].float().mean(dim=1)
            jacobian[dim_start : dim_start + n_dims, :] = rows.cpu()

    return jacobian, seq_len, n_valid_positions


def transport_residual(delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
    """Apply a row-oriented Jacobian to one or more source residual vectors."""
    if jacobian.ndim != 2:
        raise ValueError(
            f"jacobian must be rank two; got shape {tuple(jacobian.shape)}"
        )
    if delta.ndim < 1:
        raise ValueError("delta must have at least one dimension")
    if delta.shape[-1] != jacobian.shape[1]:
        raise ValueError(
            f"delta width {delta.shape[-1]} does not match Jacobian source "
            f"width {jacobian.shape[1]}"
        )
    return delta @ jacobian.transpose(0, 1)
