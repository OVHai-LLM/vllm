# SPDX-License-Identifier: Apache-2.0
"""Short-query attention over a dense paged KV cache on sm_8x (csrc/dense_verify_attn_sm80.cu): the attention of
DFlash / EAGLE draft layers (and any FlashAttention-2 call with a few query tokens per request).

FlashAttention-2 has no KV split for q_len > 1: one CTA per (request, query head) streams the whole context (12 CTAs
on 56 SMs for one request of a 12-head draft layer, 8x the memory floor at 2k tokens, linear in the context). This
kernel packs the GQ query heads of the q_len tokens into one tile per kv head and splits the context over the SMs.

``dense_verify_attention`` returns False when it does not apply (the caller runs FlashAttention): not sm_8x, not bf16,
head size != 128, q_len * GQ > 64, sliding window / ALiBi / softcap / sinks (checked by the caller).
OLALA_DENSE_VERIFY_ATTN=0 disables it.
"""
import os
from functools import lru_cache

import torch

_ENABLED = os.environ.get("OLALA_DENSE_VERIFY_ATTN", "1") != "0"
_NST = int(os.environ.get("OLALA_DENSE_VERIFY_NST", "2"))   # 2 stages: 3 CTAs per SM (A4500: 0-5 % faster than 3)
# keys per split below which a multi-wave grid gives a request fewer splits (512 keys = 16 tiles of 32)
_MIN_SPLIT_KEYS = int(os.environ.get("OLALA_DENSE_VERIFY_MIN_SPLIT_KEYS", "512"))


@lru_cache(maxsize=1)
def _load_cuda():
    from vllm.model_executor.layers.mamba.olala.jit import load_extension

    major, minor = torch.cuda.get_device_capability()
    sm = f"{major}{minor}"
    return load_extension(f"olala_dense_verify_attn_sm{sm}", "dense_verify_attn_sm80.cu",
                          ["-O3", "-std=c++20", f"-gencode=arch=compute_{sm},code=sm_{sm}"])


@lru_cache(maxsize=8)
def _applies_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 8


@lru_cache(maxsize=16)
def _ctas_per_sm(nw: int, nst: int) -> int:
    return max(1, int(_load_cuda().ctas_per_sm(nw, nst)))


def supported(q: torch.Tensor, key_cache: torch.Tensor, max_query_len: int) -> bool:
    if not _ENABLED or not q.is_cuda or max_query_len < 2:
        return False
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    if not _applies_device(dev):
        return False
    if q.dtype != torch.bfloat16 or key_cache.dtype != torch.bfloat16 or q.dim() != 3 or key_cache.dim() != 4:
        return False
    hq, d = q.shape[1], q.shape[2]
    hkv = key_cache.shape[2]
    if d != 128 or key_cache.shape[3] != 128 or hq % hkv != 0:
        return False
    return (hq // hkv) * max_query_len <= 64


def dense_verify_attention(q, key_cache, value_cache, block_table, seq_lens, query_start_loc, max_query_len: int,
                           scale: float, causal: bool, out, nsplit: int | None = None) -> bool:
    """out[n, h] = softmax(scale q[n, h] K^T) V over the request's cached keys (bottom-right causal mask if causal).
    q / out: (tokens, HQ, 128); key_cache / value_cache: (blocks, block_size, HKV, 128) bf16 (FlashAttention layout,
    any block / token strides); block_table (requests, max blocks), seq_lens (requests,), query_start_loc
    (requests + 1,). Returns False (nothing written) when the kernel does not apply."""
    if not supported(q, key_cache, max_query_len) or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
        return False
    if out.stride(1) != out.shape[2] or q.stride(-1) != 1:
        return False
    from vllm.model_executor.layers.mamba.olala import tpa_factor_spec as ts

    ext = _load_cuda()
    nd = query_start_loc.shape[0] - 1
    if nd <= 0:
        return True
    hkv, hq, d = key_cache.shape[2], q.shape[1], q.shape[2]
    gq = hq // hkv
    rph = (gq * max_query_len + 15) // 16 * 16
    nw = rph // 16
    slots = ts._num_sms(ts._dev_index(q)) * _ctas_per_sm(nw, _NST)
    nsplit, act_max = ts._split_grid(nd * hkv, slots, nsplit)
    multi_wave = nd * hkv * (act_max or nsplit) > slots
    min_tiles = max(1, _MIN_SPLIT_KEYS // 32) if multi_wave else 0
    qs = ts._i32(query_start_loc)
    if nsplit > 1:
        po, pm, pl = ts._partials(nd, hkv, nsplit, rph, d, q.device)
    else:
        po = pm = pl = torch.empty(0, dtype=torch.float32, device=q.device)
    ext.verify(q, key_cache, value_cache, ts._i32(block_table), ts._i32(seq_lens), qs, out, po, pm, pl,
               int(max_query_len), int(nsplit), float(scale), bool(causal), int(min_tiles), int(act_max), _NST)
    if nsplit > 1:
        ts._combine(po, pm, pl, qs, out.view(out.shape[0], hq * d), nd, hkv, gq, d, rph, nsplit, int(max_query_len),
                    None)
    return True
