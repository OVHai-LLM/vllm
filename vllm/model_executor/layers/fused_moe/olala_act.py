# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Olala MLP / expert activation (kernel side; the module is olala/activation.py): squared ReLU (Olala 1.0) or PowLU (Olala 1.1).

PowLU (Megatron-LM-actfix ``megatron/core/activations.py``), with ``c`` = ``powlu_scale`` and ``m`` = ``powlu_m``::

    act(x) = PowLU_m(c * x) / c**2
    PowLU_m(u) = u * u**(m / (sqrt(u) + 1)) * sigmoid(u)   for u > 0
               = u**2 * sigmoid(u)  (0 with powlu_positive_only)   for u <= 0

It replaces relu^2 everywhere relu^2 was: dense MLP, shared expert, routed experts and the actfix ``dense_extra``
MLP. The rounding points follow the reference (``modeling_olala.make_activation``): the bf16 input times c rounded
to bf16, the fp32 core rounded to bf16, then divided by c**2 (exact when c**2 is a power of two).

One activation per process: the model sets it from its config at construction (:func:`set_activation`), and the
Olala kernels read it through :func:`act_constexprs` (Triton constexprs of :func:`olala_act`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton

RELU2, POWLU = 0, 1


@dataclass(frozen=True)
class OlalaActivationSpec:
    kind: int = RELU2
    m: float = 0.0
    c: float = 1.0
    positive_only: bool = False

    @property
    def is_relu2(self) -> bool:
        return self.kind == RELU2

    def constexprs(self) -> dict:
        """Keyword constexprs of the kernels that call :func:`olala_act`."""
        return dict(ACT=self.kind, PM=float(self.m), PC=float(self.c), PPOS=bool(self.positive_only))


_SPEC = OlalaActivationSpec()


def spec_from_config(config) -> OlalaActivationSpec:
    m = float(getattr(config, "powlu_m", 0.0) or 0.0)
    if m <= 0:
        return OlalaActivationSpec()
    return OlalaActivationSpec(
        kind=POWLU,
        m=m,
        c=float(getattr(config, "powlu_scale", 1.0) or 1.0),
        positive_only=bool(getattr(config, "powlu_positive_only", False)),
    )


def set_activation(config) -> OlalaActivationSpec:
    global _SPEC
    _SPEC = spec_from_config(config)
    return _SPEC


def get_activation() -> OlalaActivationSpec:
    return _SPEC


def act_constexprs() -> dict:
    return _SPEC.constexprs()


@triton.jit
def olala_act(x, ACT: tl.constexpr, PM: tl.constexpr, PC: tl.constexpr, PPOS: tl.constexpr):
    """Activation of an fp32 tile (relu^2 when ACT == 0, PowLU_PM(PC x) / PC^2 when ACT == 1).

    PowLU with hardware exp2 / log2 and one fast division (both branches share the sigmoid denominator):
    PowLU(u) = u^(1 + m / (sqrt(u) + 1)) * sigmoid(u) = 2^(e * log2 u) / (1 + 2^(-u log2 e)), u > 0."""
    if ACT == 0:
        x = tl.maximum(x, 0.0)
        return x * x
    else:
        u = (x.to(tl.bfloat16).to(tl.float32) * PC).to(tl.bfloat16).to(tl.float32)
        up = tl.maximum(u, 1e-12)
        e = 1.0 + tl.fdiv(tl.zeros_like(up) + PM, tl.sqrt(up) + 1.0)
        num = tl.exp2(e * tl.log2(up))
        if PPOS:
            num = tl.where(u > 0, num, 0.0)
        else:
            num = tl.where(u > 0, num, u * u)
        y = tl.fdiv(num, 1.0 + tl.exp2(u * -1.4426950408889634))
        return y.to(tl.bfloat16).to(tl.float32) * (1.0 / (PC * PC))


@triton.jit
def _act_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr,
                ACT: tl.constexpr, PM: tl.constexpr, PC: tl.constexpr, PPOS: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, olala_act(x, ACT, PM, PC, PPOS).to(y_ptr.dtype.element_ty), mask=mask)


def apply_activation(x: torch.Tensor, out: torch.Tensor | None = None,
                     spec: OlalaActivationSpec | None = None) -> torch.Tensor:
    """Elementwise activation (``out`` may be ``x``: in place). Contiguous CUDA tensors use the Triton kernel."""
    spec = spec or _SPEC
    if out is None:
        out = torch.empty_like(x)
    if x.numel() == 0:
        return out
    if not (x.is_cuda and x.is_contiguous() and out.is_contiguous()):
        return out.copy_(activation_torch(x, spec))
    BLOCK = 1024
    _act_kernel[(triton.cdiv(x.numel(), BLOCK),)](x, out, x.numel(), BLOCK=BLOCK, **spec.constexprs())
    return out


def activation_torch(x: torch.Tensor, spec: OlalaActivationSpec | None = None) -> torch.Tensor:
    """Eager reference, same rounding points as ``modeling_olala.make_activation``."""
    spec = spec or _SPEC
    if spec.is_relu2:
        return torch.relu(x).square()
    c, m = spec.c, spec.m
    u = (x * c).float()
    s = torch.sigmoid(u)
    up = u.clamp_min(1e-12)
    pos = torch.exp((1.0 + m / (up.sqrt() + 1.0)) * torch.log(up)) * s
    neg = torch.zeros_like(u) if spec.positive_only else u * u * s
    y = torch.where(u > 0, pos, neg).to(x.dtype)
    return y if c == 1.0 else (y / (c * c)).to(x.dtype)
