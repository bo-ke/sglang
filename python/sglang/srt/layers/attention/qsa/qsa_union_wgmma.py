"""Query-tiled SM90 WGMMA sparse GQA prefill kernel for Qwen4-Exp QSA.

Groups 8 consecutive query tokens x 8 Q-heads into a 64-row Hopper WGMMA tile
(BLOCK_M=64, BLOCK_N=32) over the exact sorted union of their selected 4-token
QSA KV blocks, masked by an 8-bit per-block query membership bitmask plus exact
causal visibility.

Mathematically equivalent (bit-exact BF16 up to FP32 reduction order) to
per-query `_sparse_gqa_prefill` / `_sparse_gqa_chunk_prefill`, while:
  1. Eliminating the 50% M=16 zero-padding and 252-reg/thread 1-warp occupancy
     bottleneck of `_sparse_gqa_prefill`.
  2. Activating Hopper SM90 `wgmma.mma_async.m64nNk16` Tensor Cores.
  3. Sharing K/V loads across 8 consecutive queries (cutting L2/HBM KV traffic
     by 2x-4x on overlapping local/sink/global QSA selections).
  4. Splitting the ascending-sorted union into an unmasked causal-free main
     loop (blocks < num_u_blks - 3) and a masked 3-block tail, and eliminating
     the intermediate 256MB slot-resolution buffer on paged prefill.
  5. Packing query-tile groups flat into 1D O(total_q / 8 + bs) scratch buffers
     (zero D2H sync, CUDA-Graph safe) with a strict VRAM budget cap to prevent
     OOM on skewed continuous-batching varlen inputs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_Q_TILE = 8
_BLOCK_BLK = 8  # BLOCK_N = 8 * 4 = 32 KV tokens per WGMMA K/V step
_MAX_BITMAP_KV_LEN = 524288  # 128 KB SMEM bitmap (fits inside SM90 228 KB SMEM)
_MIN_TOTAL_Q = 64
_MAX_SCRATCH_BYTES = 256 * 1024 * 1024  # 256 MiB cap -> fall back cleanly above cap
_CUH_PATH = str((Path(__file__).resolve().parent / "qsa_union_builder.cuh"))
_WARMED_UP: set[tuple[int, int, int, int]] = set()


@cache_once
def _jit_qsa_union_module():
    return load_jit(
        "qsa_union_builder_v2",
        cuda_files=[_CUH_PATH],
        cuda_wrappers=[
            ("build_contiguous", "QsaUnionBuilderKernel::run_contiguous"),
            ("build_paged", "QsaUnionBuilderKernel::run_paged"),
        ],
    )


@triton.jit(
    do_not_specialize=[
        "su_g",
        "slot_rows",
        "st_m",
        "scale_log2",
    ]
)
def _sparse_gqa_union_wgmma_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    group_entry_ptr,
    group_local_g_ptr,
    union_blocks_ptr,
    union_masks_ptr,
    union_counts_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    slot_table_ptr,
    slot_rows,
    scale_log2,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    su_g,
    st_m,
    GROUP_SIZE: tl.constexpr,
    Q_TILE: tl.constexpr,
    BLOCK_BLK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGED: tl.constexpr,
):
    flat_g = tl.program_id(0)
    kv_head = tl.program_id(1)

    entry = tl.load(group_entry_ptr + flat_g)
    if entry < 0:
        return
    g = tl.load(group_local_g_ptr + flat_g)

    q_start = tl.load(cu_q_ptr + entry)
    q_end = tl.load(cu_q_ptr + entry + 1)
    q_len = q_end - q_start
    q_rel_base = g * Q_TILE
    if q_rel_base >= q_len:
        return

    num_u_blks = tl.load(union_counts_ptr + flat_g)
    if num_u_blks <= 0:
        offs_m = tl.arange(0, Q_TILE * GROUP_SIZE)
        q_local = offs_m // GROUP_SIZE
        h_local = offs_m % GROUP_SIZE
        q_rel = q_rel_base + q_local
        q_valid = q_rel < q_len
        offs_d = tl.arange(0, HEAD_DIM)
        head_start = kv_head * GROUP_SIZE
        tl.store(
            out_ptr
            + (q_start.to(tl.int64) + q_rel[:, None]) * so_m
            + (head_start + h_local[:, None]) * so_h
            + offs_d[None, :] * so_d,
            tl.zeros([Q_TILE * GROUP_SIZE, HEAD_DIM], tl.float32).to(
                out_ptr.dtype.element_ty
            ),
            mask=q_valid[:, None],
        )
        return

    if PAGED:
        kv_len = tl.load(kv_lens_ptr + entry)
        prefix_len = kv_len - q_len
        slot_row = slot_table_ptr + (entry % slot_rows).to(tl.int64) * st_m
        k_base = k_ptr + kv_head * sk_h
        v_base = v_ptr + kv_head * sv_h
    else:
        kv_len = q_len
        prefix_len = 0
        slot_row = slot_table_ptr
        k_base = k_ptr + q_start.to(tl.int64) * sk_n + kv_head * sk_h
        v_base = v_ptr + q_start.to(tl.int64) * sv_n + kv_head * sv_h

    # 64 rows: (q_local in 0..7) x (h_local in 0..7) -> Hopper WGMMA M=64
    offs_m = tl.arange(0, Q_TILE * GROUP_SIZE)
    q_local = offs_m // GROUP_SIZE
    h_local = offs_m % GROUP_SIZE
    q_rel = q_rel_base + q_local
    q_valid = q_rel < q_len
    q_pos = prefix_len + q_rel
    q_bit = (1 << q_local).to(tl.uint8)

    offs_d = tl.arange(0, HEAD_DIM)
    head_start = kv_head * GROUP_SIZE
    q_vals = tl.load(
        q_ptr
        + (q_start.to(tl.int64) + q_rel[:, None]) * sq_m
        + (head_start + h_local[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=q_valid[:, None],
        other=0.0,
    )
    q_vals = (q_vals * scale_log2).to(q_vals.dtype)

    ub_base = union_blocks_ptr + flat_g.to(tl.int64) * su_g
    um_base = union_masks_ptr + flat_g.to(tl.int64) * su_g

    m_i = tl.full([Q_TILE * GROUP_SIZE], -float("inf"), tl.float32)
    l_i = tl.zeros([Q_TILE * GROUP_SIZE], tl.float32)
    acc = tl.zeros([Q_TILE * GROUP_SIZE, HEAD_DIM], tl.float32)

    BLOCK_N: tl.constexpr = BLOCK_BLK * 4
    offs_b = tl.arange(0, BLOCK_BLK)
    offs_4 = tl.arange(0, 4)

    # Because union_blocks is strictly ascending and all 8 queries span at most
    # 3 distinct 4-token blocks at the causal boundary [b0, b0 + 2], every block
    # with index < num_u_blks - 3 is guaranteed to satisfy tok < prefix_len + q_rel_base <= q_pos
    # and tok < kv_len unconditionally, enabling a branch-free/unmasked main loop.
    fast_limit = ((num_u_blks - 3) // BLOCK_BLK) * BLOCK_BLK
    if fast_limit < 0:
        fast_limit = 0

    for start_blk in range(0, fast_limit, BLOCK_BLK):
        b_id_b = tl.load(ub_base + start_blk + offs_b)
        b_msk_b = tl.load(um_base + start_blk + offs_b)
        tok = tl.reshape(b_id_b[:, None] * 4 + offs_4[None, :], [BLOCK_N])
        b_msk = tl.reshape(
            tl.broadcast_to(b_msk_b[:, None], [BLOCK_BLK, 4]), [BLOCK_N]
        )

        if PAGED:
            kv_row = tl.load(slot_row + tok).to(tl.int64)
        else:
            kv_row = tok.to(tl.int64)

        k_tile = tl.load(
            k_base + kv_row[:, None] * sk_n + offs_d[None, :] * sk_d
        )
        scores = tl.dot(q_vals, tl.trans(k_tile))
        attn_mask = (b_msk[None, :] & q_bit[:, None]) != 0
        scores = tl.where(attn_mask, scores, -float("inf"))

        row_max = tl.max(scores, 1)
        next_m = tl.maximum(m_i, row_max)
        safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - safe_m))
        p = tl.math.exp2(scores - safe_m[:, None])

        v_tile = tl.load(
            v_base + kv_row[:, None] * sv_n + offs_d[None, :] * sv_d
        )
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = next_m

    for start_blk in range(fast_limit, num_u_blks, BLOCK_BLK):
        blk_idx = start_blk + offs_b
        blk_valid = blk_idx < num_u_blks
        b_id_b = tl.load(ub_base + blk_idx, mask=blk_valid, other=0)
        b_msk_b = tl.load(um_base + blk_idx, mask=blk_valid, other=0)
        tok = tl.reshape(b_id_b[:, None] * 4 + offs_4[None, :], [BLOCK_N])
        b_msk = tl.reshape(
            tl.broadcast_to(b_msk_b[:, None], [BLOCK_BLK, 4]), [BLOCK_N]
        )
        bv_n = tl.reshape(
            tl.broadcast_to(blk_valid[:, None], [BLOCK_BLK, 4]), [BLOCK_N]
        )
        kv_valid = bv_n & (tok < kv_len)

        if PAGED:
            kv_row = tl.load(slot_row + tok, mask=kv_valid, other=0).to(tl.int64)
        else:
            kv_row = tok.to(tl.int64)

        k_tile = tl.load(
            k_base + kv_row[:, None] * sk_n + offs_d[None, :] * sk_d,
            mask=kv_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q_vals, tl.trans(k_tile))
        attn_mask = (
            ((b_msk[None, :] & q_bit[:, None]) != 0)
            & (tok[None, :] <= q_pos[:, None])
            & kv_valid[None, :]
        )
        scores = tl.where(attn_mask, scores, -float("inf"))

        row_max = tl.max(scores, 1)
        next_m = tl.maximum(m_i, row_max)
        safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - safe_m))
        p = tl.math.exp2(scores - safe_m[:, None])

        v_tile = tl.load(
            v_base + kv_row[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=kv_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = next_m

    denom = tl.where(l_i > 0.0, l_i, 1.0)
    out_vals = acc / denom[:, None]
    tl.store(
        out_ptr
        + (q_start.to(tl.int64) + q_rel[:, None]) * so_m
        + (head_start + h_local[:, None]) * so_h
        + offs_d[None, :] * so_d,
        out_vals.to(out_ptr.dtype.element_ty),
        mask=q_valid[:, None],
    )


def _is_union_wgmma_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    max_kv_len: int,
    *,
    block_compress_ratio: Optional[int],
    is_causal: bool,
) -> bool:
    if not envs.SGLANG_QSA_UNION_WGMMA.get():
        return False
    # Explicit contract guard: only activate when caller guarantees indices come
    # from causal expand_qsa_block_indices(..., compress_ratio=4).
    if block_compress_ratio != 4 or not is_causal:
        return False
    if is_batch_invariant_mode_enabled():
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda and indices.is_cuda):
        return False
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        return False
    if torch.cuda.get_device_capability(q.device)[0] < 9:
        return False
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    if total_q < _MIN_TOTAL_Q or head_dim != 256 or num_kv_heads <= 0:
        return False
    if num_q_heads % num_kv_heads != 0 or (num_q_heads // num_kv_heads) != 8:
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    if indices.ndim != 2 or indices.dtype != torch.int32 or indices.stride(-1) != 1:
        return False
    topk = indices.shape[-1]
    # expand_qsa_block_indices with compress_ratio=4 emits token_topk + 3 columns
    if topk < 64 or (topk % 4) != 3:
        return False
    if max_kv_len <= 0 or max_kv_len > _MAX_BITMAP_KV_LEN:
        return False
    return True


def _alloc_union_buffers(
    total_q: int,
    num_entries: int,
    max_kv_len: int,
    topk: int,
    device: torch.device,
) -> Optional[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    # Tight sync-free upper bound on sum_e ceil(q_len_e / 8) for any partition of total_q:
    #   sum_e floor((q_e + 7) / 8) <= floor((total_q + 7 * num_entries) / 8).
    max_total_groups = max(1, (total_q + (_Q_TILE - 1) * num_entries) // _Q_TILE)
    max_blk_total = (max_kv_len + 3) // 4
    per_q_blks = (topk + 3) // 4
    max_u_blocks = min(max_blk_total, per_q_blks * _Q_TILE)
    max_u_blocks = max(16, ((max_u_blocks + 15) // 16) * 16)

    est_bytes = max_total_groups * (max_u_blocks * 5 + 12) + (num_entries + 1) * 4
    if est_bytes > _MAX_SCRATCH_BYTES:
        return None

    union_blocks = torch.empty(
        (max_total_groups, max_u_blocks), dtype=torch.int32, device=device
    )
    union_masks = torch.empty(
        (max_total_groups, max_u_blocks), dtype=torch.uint8, device=device
    )
    union_counts = torch.empty(
        (max_total_groups,), dtype=torch.int32, device=device
    )
    group_entry = torch.empty(
        (max_total_groups,), dtype=torch.int32, device=device
    )
    group_local_g = torch.empty(
        (max_total_groups,), dtype=torch.int32, device=device
    )
    cu_groups = torch.empty(
        (num_entries + 1,), dtype=torch.int32, device=device
    )
    return (
        cu_groups,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
    )


def try_sparse_gqa_union_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    *,
    block_compress_ratio: Optional[int] = None,
    is_causal: bool = True,
) -> Optional[torch.Tensor]:
    """Accelerated drop-in for `sparse_gqa_fwd_interface_triton`; returns None if ineligible."""
    if not _is_union_wgmma_eligible(
        q,
        k,
        v,
        indices,
        max_seqlen_k,
        block_compress_ratio=block_compress_ratio,
        is_causal=is_causal,
    ):
        return None
    if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
        cu_seqlens = cu_seqlens.to(torch.int32).contiguous()

    num_entries = cu_seqlens.shape[0] - 1
    if num_entries <= 0:
        return torch.empty_like(q)

    bufs = _alloc_union_buffers(
        total_q=q.shape[0],
        num_entries=num_entries,
        max_kv_len=max_seqlen_k,
        topk=indices.shape[-1],
        device=q.device,
    )
    if bufs is None:
        return None
    (
        cu_groups,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
    ) = bufs

    _jit_qsa_union_module().build_contiguous(
        indices,
        cu_seqlens,
        cu_groups,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
        int(max_seqlen_k),
    )

    out = torch.empty_like(q)
    num_kv_heads = k.shape[1]
    max_total_groups = union_blocks.shape[0]
    _sparse_gqa_union_wgmma_kernel[(max_total_groups, num_kv_heads)](
        q,
        k,
        v,
        out,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
        cu_seqlens,
        cu_seqlens,  # unused when PAGED=False
        cu_seqlens,  # unused when PAGED=False
        1,
        scale * 1.4426950408,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        union_blocks.stride(0),
        1,
        GROUP_SIZE=8,
        Q_TILE=_Q_TILE,
        BLOCK_BLK=_BLOCK_BLK,
        HEAD_DIM=256,
        PAGED=False,
        num_warps=4,
        num_stages=4,
    )
    return out


def try_sparse_gqa_union_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_table: torch.Tensor,
    indices: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    max_q: int,
    *,
    block_compress_ratio: Optional[int] = None,
    is_causal: bool = True,
) -> Optional[torch.Tensor]:
    """Accelerated drop-in for `sparse_gqa_paged_prefill_triton`; returns None if ineligible."""
    total_q = q.shape[0]
    indices = indices[:total_q]
    max_kv_len = int(slot_table.shape[1])
    if max_q <= 0 or not _is_union_wgmma_eligible(
        q,
        k_cache,
        v_cache,
        indices,
        max_kv_len,
        block_compress_ratio=block_compress_ratio,
        is_causal=is_causal,
    ):
        return None
    if slot_table.dtype != torch.int32 or slot_table.stride(-1) != 1:
        return None
    if cu_q.dtype != torch.int32 or not cu_q.is_contiguous():
        cu_q = cu_q.to(torch.int32).contiguous()
    if kv_lens.dtype != torch.int32 or not kv_lens.is_contiguous():
        kv_lens = kv_lens.to(torch.int32).contiguous()

    num_entries = cu_q.shape[0] - 1
    if num_entries <= 0:
        return torch.empty_like(q)

    bufs = _alloc_union_buffers(
        total_q=total_q,
        num_entries=num_entries,
        max_kv_len=max_kv_len,
        topk=indices.shape[-1],
        device=q.device,
    )
    if bufs is None:
        return None
    (
        cu_groups,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
    ) = bufs

    _jit_qsa_union_module().build_paged(
        indices,
        cu_q,
        kv_lens,
        cu_groups,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
        max_kv_len,
    )

    out = torch.empty_like(q)
    num_kv_heads = k_cache.shape[1]
    max_total_groups = union_blocks.shape[0]
    _sparse_gqa_union_wgmma_kernel[(max_total_groups, num_kv_heads)](
        q,
        k_cache,
        v_cache,
        out,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
        cu_q,
        kv_lens,
        slot_table,
        slot_table.shape[0],
        scale * 1.4426950408,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        union_blocks.stride(0),
        slot_table.stride(0),
        GROUP_SIZE=8,
        Q_TILE=_Q_TILE,
        BLOCK_BLK=_BLOCK_BLK,
        HEAD_DIM=256,
        PAGED=True,
        num_warps=4,
        num_stages=4,
    )
    return out


def warmup_qsa_union_wgmma(
    device: torch.device,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int = 256,
) -> None:
    """Pre-compile CUDA builder and both PAGED=False/True Triton specializations at engine init."""
    if not envs.SGLANG_QSA_UNION_WGMMA.get() or is_batch_invariant_mode_enabled():
        return
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    if torch.cuda.get_device_capability(device)[0] < 9:
        return
    if head_dim != 256 or num_kv_heads <= 0 or num_q_heads != num_kv_heads * 8:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, num_q_heads, num_kv_heads, head_dim)
    if key in _WARMED_UP:
        return
    try:
        seq = _MIN_TOTAL_Q
        q = torch.zeros((seq, num_q_heads, head_dim), dtype=torch.bfloat16, device=device)
        k = torch.zeros((seq, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        v = torch.zeros((seq, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        indices = torch.full((seq, 67), -1, dtype=torch.int32, device=device)
        indices[:, :4] = torch.arange(4, dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, seq], dtype=torch.int32, device=device)
        kv_lens = torch.tensor([seq], dtype=torch.int32, device=device)
        slot_table = torch.arange(seq, dtype=torch.int32, device=device).unsqueeze(0)
        scale = head_dim**-0.5
        try_sparse_gqa_union_prefill(
            q,
            k,
            v,
            seq,
            indices,
            cu_q,
            scale,
            block_compress_ratio=4,
            is_causal=True,
        )
        try_sparse_gqa_union_paged_prefill(
            q,
            k,
            v,
            slot_table,
            indices,
            cu_q,
            kv_lens,
            scale,
            max_q=seq,
            block_compress_ratio=4,
            is_causal=True,
        )
        _WARMED_UP.add(key)
    except Exception as exc:  # pragma: no cover
        logger.warning("QSA union WGMMA warmup skipped: %s", exc)
