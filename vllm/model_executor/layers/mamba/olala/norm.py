# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Olala's RMS norm, kept bit-compatible with the reference checkpoint.

Olala stores every norm as ``<name>.norm.weight``: a ``OlalaNorm`` wrapper
around a ``OlalaRMSNorm``. vLLM's own ``RMSNorm`` cannot be substituted
because it would change the parameter path and does not implement the
zero-centered (``weight + 1``) variant Olala trains with.
"""

import torch
from torch import nn

from vllm.triton_utils import tl, triton


class OlalaRMSNorm(nn.Module):
    """RMS norm with an optionally zero-centered gain."""

    def __init__(self, hidden_size: int, eps: float, zero_centered: bool):
        super().__init__()
        self.rms = nn.RMSNorm(hidden_size, eps=eps, elementwise_affine=False)
        init = torch.zeros(hidden_size) if zero_centered else torch.ones(hidden_size)
        self.weight = nn.Parameter(init)
        self.zero_centered = zero_centered

    @property
    def eps(self) -> float:
        return self.rms.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.rms(x)
        if self.zero_centered:
            return y * (1.0 + self.weight)
        return y * self.weight


class OlalaNorm(nn.Module):
    """Checkpoint-shaped wrapper: exposes the gain at ``<name>.norm.weight``."""

    def __init__(self, hidden_size: int, *, eps: float, zero_centered: bool):
        super().__init__()
        self.norm = OlalaRMSNorm(hidden_size, eps=eps, zero_centered=zero_centered)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


@triton.jit
def _plain_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, D, stride_x, stride_o, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    x = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(out_ptr + row * stride_o + offs, (x * inv * w).to(out_ptr.dtype.element_ty), mask=m)


class OlalaPlainRMSNorm(nn.Module):
    """Plain-gain RMSNorm in fp32 (``y = x / rms(x) * w``, TE's RMSNorm), checkpoint tensor ``<name>.weight``:
    the Olala 1.1 (actfix) Mamba-3 output norm (``modeling_olala.OlalaPlainRMSNorm``). One Triton program per row
    on CUDA (the eager form is ~7 kernels), optionally straight into ``out``."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return y.to(x.dtype)

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        D = x.shape[-1]
        if not (x.is_cuda and x.dim() == 2 and x.stride(-1) == 1 and (out is None or out.stride(-1) == 1)):
            y = self.forward_native(x)
            return y if out is None else out.copy_(y)
        if out is None:
            out = torch.empty_like(x)
        if x.shape[0]:
            _plain_rmsnorm_kernel[(x.shape[0],)](
                x, self.weight, out, D, x.stride(0), out.stride(0), self.eps,
                BLOCK=triton.next_power_of_2(D), num_warps=8,
            )
        return out
