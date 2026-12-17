# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Olala MLP activation module (relu^2 for Olala 1.0, PowLU for 1.1); kernels and the process-wide spec live in
``vllm/model_executor/layers/fused_moe/olala_act.py`` (importable from the MoE code without the Olala package)."""

from __future__ import annotations

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.olala_act import (  # noqa: F401
    POWLU,
    RELU2,
    OlalaActivationSpec,
    act_constexprs,
    activation_torch,
    apply_activation,
    get_activation,
    olala_act,
    set_activation,
    spec_from_config,
)


class OlalaActivation(nn.Module):
    """MLP activation module: vLLM's fused relu^2 op for Olala 1.0, the PowLU kernel for 1.1."""

    def __init__(self) -> None:
        super().__init__()
        self.spec = get_activation()
        if self.spec.is_relu2:
            from vllm.model_executor.layers.activation import ReLUSquaredActivation

            self.relu2 = ReLUSquaredActivation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.is_relu2:
            return self.relu2(x)
        return torch.ops.vllm.olala_activation(x)


def _olala_activation(x: torch.Tensor) -> torch.Tensor:
    return apply_activation(x.contiguous())


def _olala_activation_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _register() -> None:
    from vllm.utils.torch_utils import direct_register_custom_op

    # opaque to torch.compile (the kernel reads the process-wide activation spec)
    direct_register_custom_op(
        op_name="olala_activation",
        op_func=_olala_activation,
        mutates_args=[],
        fake_impl=_olala_activation_fake,
    )


_register()
