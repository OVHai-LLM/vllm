# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Olala 1.1 PowLU activation in every Olala MLP / MoE kernel, against an eager reference that follows
modeling_olala.make_activation (PowLU_m(c x) / c^2, m = 3, c = 16, positive branch only as in the 1.1 config)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.olala_act import (
    activation_torch,
    apply_activation,
    get_activation,
    set_activation,
    spec_from_config,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
V11 = SimpleNamespace(powlu_m=3.0, powlu_scale=16.0, powlu_positive_only=True)
V10 = SimpleNamespace()


@pytest.fixture
def powlu():
    prev = get_activation()
    spec = set_activation(V11)
    yield spec
    import vllm.model_executor.layers.fused_moe.olala_act as oa

    oa._SPEC = prev


def _ulp_close(a: torch.Tensor, b: torch.Tensor, ulps: int = 1):
    """bf16 tensors within `ulps` bf16 ulps of each other (exp/log/pow differ in the last bit across libraries)."""
    a, b = a.float(), b.float()
    ulp = torch.where(b == 0, torch.full_like(b, 2.0**-133), b.abs() * 2.0**-7)
    bad = (a - b).abs() > ulps * ulp + 1e-30
    assert not bad.any(), f"{int(bad.sum())} mismatches, e.g. {a[bad][:4].tolist()} vs {b[bad][:4].tolist()}"


def _moe_reference(hidden, logits, bias, w_in, w_out, w13, w2, top_k, scale, spec):
    """Latent MoE of one Olala block, token by token: shared(x) + fc2(scale * sum_k w_k E_k(fc1(x)))."""
    D1 = w13.shape[2]
    x_in = (hidden.float() @ w_in.float().T).bfloat16()
    latent, s = x_in[:, :D1], x_in[:, D1:]
    sc = torch.sigmoid(logits.float())
    idx = torch.topk(sc + bias, top_k, dim=-1).indices
    w = torch.gather(sc, 1, idx)
    w = w / w.sum(-1, keepdim=True)
    routed = torch.zeros(hidden.shape[0], w2.shape[1], device=hidden.device)
    for m in range(hidden.shape[0]):
        for k in range(top_k):
            e = idx[m, k]
            h = activation_torch((latent[m].float() @ w13[e].float().T).bfloat16(), spec)
            routed[m] += w[m, k] * (h.float() @ w2[e].float().T)
    cat = torch.cat([(routed * scale).bfloat16(), activation_torch(s, spec)], 1)
    return (cat.float() @ w_out.float().T).bfloat16()


def _moe_inputs(m, seed, dev="cuda"):
    torch.manual_seed(seed)
    E, H, D1, N1, S = 256, 1536, 384, 768, 1536
    return dict(
        hidden=torch.randn(m, H, device=dev).bfloat16(),
        logits=torch.randn(m, E, device=dev),
        bias=torch.randn(E, device=dev) * 0.1,
        w_in=(torch.randn(D1 + S, H, device=dev) * H**-0.5).bfloat16(),
        w_out=(torch.randn(H, D1 + S, device=dev) * (D1 + S) ** -0.5).bfloat16(),
        w13=(torch.randn(E, N1, D1, device=dev) * 2 * D1**-0.5).bfloat16(),
        w2=(torch.randn(E, D1, N1, device=dev) * N1**-0.5).bfloat16(),
    )


def test_spec_from_config():
    assert spec_from_config(V10).is_relu2
    s = spec_from_config(V11)
    assert (s.kind, s.m, s.c, s.positive_only) == (1, 3.0, 16.0, True)


@CUDA
@pytest.mark.parametrize("positive_only", [True, False])
def test_activation_kernel_matches_reference(positive_only):
    spec = spec_from_config(SimpleNamespace(powlu_m=3.0, powlu_scale=16.0, powlu_positive_only=positive_only))
    torch.manual_seed(0)
    x = torch.cat([torch.randn(1 << 16) * s for s in (0.01, 0.1, 1.0, 4.0)]).cuda().bfloat16()
    _ulp_close(apply_activation(x, spec=spec), activation_torch(x, spec))
    y = x.clone()
    apply_activation(y, y, spec=spec)  # in place
    _ulp_close(y, activation_torch(x, spec))
    relu2 = spec_from_config(V10)
    torch.testing.assert_close(apply_activation(x, spec=relu2), torch.relu(x).square())


@CUDA
@pytest.mark.parametrize("m", [1, 3, 8, 32])
def test_small_path_powlu(powlu, m):
    from vllm.model_executor.layers.mamba.olala.latent_moe_decode import olala_moe_small

    a = _moe_inputs(m, seed=m)
    out = olala_moe_small(a["hidden"], a["logits"], a["bias"], a["w_in"], a["w_out"], a["w13"], a["w2"], 6, 2.45)
    ref = _moe_reference(**a, top_k=6, scale=2.45, spec=powlu)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@CUDA
@pytest.mark.parametrize("m", [9, 64, 200])
def test_medium_path_powlu(powlu, m):
    from vllm.model_executor.layers.mamba.olala.latent_moe_medium import olala_moe_medium

    a = _moe_inputs(m, seed=100 + m)
    out = olala_moe_medium(a["hidden"], a["logits"], a["bias"], a["w_in"], a["w_out"], a["w13"], a["w2"], 6, 2.45)
    ref = _moe_reference(**a, top_k=6, scale=2.45, spec=powlu)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@CUDA
def test_cat_shared_powlu(powlu):
    from vllm.model_executor.layers.mamba.olala.latent_moe_decode import moe_cat_shared

    torch.manual_seed(1)
    routed = torch.randn(40, 384, device="cuda").bfloat16()
    s = torch.randn(40, 1536, device="cuda").bfloat16()
    cat = moe_cat_shared(routed, s)
    torch.testing.assert_close(cat[:, :384], routed)
    _ulp_close(cat[:, 384:], activation_torch(s, powlu))


@CUDA
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("m", [16, 300])
def test_fused_moe_kernel_epilogue_powlu(powlu, fused, m):
    """The w13 GEMM of vLLM's Triton experts with the activation in its epilogue (prefill path of the latent MoE),
    and the separate activation op (apply_moe_activation)."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation, apply_moe_activation
    from vllm.model_executor.layers.fused_moe.fused_moe import invoke_fused_moe_triton_kernel
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.triton_utils import tl

    torch.manual_seed(m)
    E, K, N, top_k = 256, 384, 768, 6
    x = torch.randn(m, K, device="cuda").bfloat16()
    w1 = (torch.randn(E, N, K, device="cuda") * 2 * K**-0.5).bfloat16()
    topk_ids = torch.stack([torch.randperm(E, device="cuda")[:top_k] for _ in range(m)]).to(torch.int32)
    cfg = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1,
           "num_warps": 4, "num_stages": 2}
    sorted_ids, expert_ids, n_post = moe_align_block_size(topk_ids, cfg["BLOCK_SIZE_M"], E)
    c = torch.empty(m, top_k, N, device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_triton_kernel(
        x, w1, c, None, None, None, sorted_ids, expert_ids, n_post, False, top_k, cfg,
        compute_type=tl.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=False,
        fuse_relu2=fused, fuse_act=powlu.constexprs() if fused else None,
    )
    if not fused:
        pre = c.view(-1, N)
        c = torch.empty_like(pre)
        apply_moe_activation(MoEActivation.POWLU_NO_MUL, c, pre)
        c = c.view(m, top_k, N)
    pre_ref = torch.einsum("mk,mtnk->mtn", x.float(), w1[topk_ids.long()].float()).bfloat16()
    ref = activation_torch(pre_ref, powlu)
    # GEMM accumulation order differs from the reference: the bf16 pre-activation may move by one ulp, which
    # PowLU (local exponent up to ~4) can turn into a few ulps of output
    torch.testing.assert_close(c.float(), ref.float(), rtol=3e-2, atol=1e-4)


def _quant_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = w.float().abs().amax(dim=-1) / 127.0
    q = (w.float() / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, scale


@CUDA
@pytest.mark.parametrize("m", [1, 5, 32])
def test_int8_small_path_powlu(powlu, m):
    """CUDA small path (csrc/moe_small_int8.cu) with int8 experts against the reference over dequantized weights."""
    from vllm.model_executor.layers.mamba.olala.latent_moe_decode import olala_moe_small

    a = _moe_inputs(m, seed=200 + m)
    q13, s13 = _quant_rows(a["w13"])
    q2, s2 = _quant_rows(a["w2"])
    x_in = (a["hidden"].float() @ a["w_in"].float().T).bfloat16()  # bf16 x_in: the CUDA kernel's input format
    out = olala_moe_small(a["hidden"], a["logits"], a["bias"], a["w_in"], a["w_out"], q13, q2, 6, 2.45,
                          w13_scale=s13, w2_scale=s2, x_in=x_in)
    dq = dict(a, w13=(q13.float() * s13[..., None]).bfloat16(), w2=(q2.float() * s2[..., None]).bfloat16())
    ref = _moe_reference(**dq, top_k=6, scale=2.45, spec=powlu)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@CUDA
@pytest.mark.parametrize("m", [130, 600])
def test_int8_prefill_cuda_powlu(powlu, m):
    """Prefill CUDA kernel of the int8 Triton experts (csrc/moe_relu2_int8_sm80.cu, sm8x only)."""
    if torch.cuda.get_device_capability()[0] != 8:
        pytest.skip("moe_relu2_int8_sm80 is sm8x only")
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import _moe_cuda_ext
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    torch.manual_seed(m)
    E, KIN, N, top_k = 256, 384, 768, 6
    x = torch.randn(m, KIN, device="cuda").bfloat16()
    q1, s1 = _quant_rows(torch.randn(E, N, KIN, device="cuda") * 2 * KIN**-0.5)
    q2, s2 = _quant_rows(torch.randn(E, KIN, N, device="cuda") * N**-0.5)
    ids = torch.stack([torch.randperm(E, device="cuda")[:top_k] for _ in range(m)]).to(torch.int32)
    tw = torch.rand(m, top_k, device="cuda")
    sorted_ids, block_experts, n_padded = moe_align_block_size(ids, 32, E)
    out = torch.empty(m * top_k, KIN, device="cuda", dtype=torch.bfloat16)
    _moe_cuda_ext(x.device).moe_relu2_int8(x, q1, s1, q2, s2, tw, sorted_ids, block_experts, n_padded, out, top_k,
                                           True, powlu.kind, powlu.m, powlu.c, powlu.positive_only)
    w1 = q1.float() * s1[..., None]
    w2 = q2.float() * s2[..., None]
    e = ids.long()
    pre = torch.einsum("mk,mtnk->mtn", x.float(), w1[e]).bfloat16()
    h = activation_torch(pre, powlu).float()
    ref = torch.einsum("mtn,mtkn->mtk", h, w2[e]) * tw[..., None]
    torch.testing.assert_close(out.view(m, top_k, KIN).float(), ref, atol=2e-2, rtol=3e-2)


@CUDA
@pytest.mark.parametrize("path", ["updown", "fused"])
@pytest.mark.parametrize("m", [16, 120])
def test_optional_medium_paths_powlu(powlu, path, m):
    if path == "updown":
        from vllm.model_executor.layers.mamba.olala.latent_moe_updown import olala_moe_updown as fn
    else:
        from vllm.model_executor.layers.mamba.olala.latent_moe_fused import olala_moe_fused as fn
    a = _moe_inputs(m, seed=300 + m)
    try:
        out = fn(a["hidden"], a["logits"], a["bias"], a["w_in"], a["w_out"], a["w13"], a["w2"], 6, 2.45)
    except Exception as e:  # noqa: BLE001  the persistent fused kernel (B300-tuned) exceeds sm86 shared memory
        if "out of resource" in str(e).lower() or "does not fit" in str(e):
            pytest.skip(f"{path}: {str(e)[:120]}")
        raise
    ref = _moe_reference(**a, top_k=6, scale=2.45, spec=powlu)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@CUDA
@pytest.mark.parametrize("rows", [1, 7, 300])
def test_plain_rmsnorm_kernel(rows):
    from vllm.model_executor.layers.mamba.olala.norm import OlalaPlainRMSNorm

    torch.manual_seed(rows)
    n = OlalaPlainRMSNorm(3072, eps=1e-6).cuda()
    with torch.no_grad():
        n.weight.copy_(torch.rand(3072) * 2)
    x = (torch.randn(rows, 3072, device="cuda") * 3).bfloat16()
    ref = n.forward_native(x)
    _ulp_close(n(x), ref)
    big = torch.zeros(rows, 4000, device="cuda", dtype=torch.bfloat16)
    n(x, out=big[:, :3072])  # strided rows
    _ulp_close(big[:, :3072], ref)


@CUDA
@pytest.mark.parametrize("soft", [False, True])
def test_geodesic_soft_clamp(soft):
    """Fused geodesic kernel and geo_linear (OLALA_GEO_FUSE) against the eager reference, both clamp forms."""
    from vllm.model_executor.layers.mamba.olala.geo_linear import geo_linear
    from vllm.model_executor.models.olala import OlalaGeodesicNorm

    torch.manual_seed(5)
    geo = OlalaGeodesicNorm(3, soft_clamp=soft).cuda()
    with torch.no_grad():
        geo.scale.fill_(1.7)
        geo.bias.fill_(0.05)
    x = torch.randn(9, 1536, device="cuda") * 4
    # large updates: the clamp matters
    g = torch.randn(9, 1536, device="cuda") * torch.linspace(0.1, 30, 9, device="cuda")[:, None]
    ref = geo.forward_native(x, g)
    out = torch.empty_like(x)
    geo(x, g, out=out)
    torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
    xb, gb = x.bfloat16(), g.bfloat16()
    w = (torch.randn(512, 1536, device="cuda") * 1536**-0.5).bfloat16()
    h = torch.empty_like(xb)
    y = geo_linear(xb, gb, geo, w, h, torch.float32)
    href = geo.forward_native(xb.float(), gb.float()).bfloat16()
    torch.testing.assert_close(h.float(), href.float(), atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(y, h.float() @ w.float().T, atol=3e-2, rtol=2e-2)
