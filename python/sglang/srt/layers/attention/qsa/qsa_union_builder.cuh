#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct QsaUnionParams {
  const int32_t* __restrict__ indices;       // [total_q, topk]
  const int32_t* __restrict__ cu_q;          // [num_entries + 1]
  const int32_t* __restrict__ kv_lens;       // [num_entries] (nullptr if contiguous)
  const int32_t* __restrict__ cu_groups;     // [num_entries + 1]
  int32_t* __restrict__ group_entry;         // [max_total_groups]
  int32_t* __restrict__ group_local_g;       // [max_total_groups]
  int32_t* __restrict__ union_blocks;        // [max_total_groups, max_u_blocks]
  uint8_t* __restrict__ union_masks;         // [max_total_groups, max_u_blocks]
  int32_t* __restrict__ union_counts;        // [max_total_groups]
  int32_t num_entries;
  int32_t topk;
  int64_t si_m;
  int32_t max_u_blocks;
  int32_t max_blk_total;
};

/**
 * \brief Compute exclusive/inclusive cumulative group counts cu_groups[0..num_entries]
 *        where entry e uses ceil(q_len_e / 8) query-tile groups.
 *
 * Runs entirely on GPU (zero D2H sync, CUDA-Graph safe), eliminating rectangular
 * [num_entries, max_groups, max_u_blocks] scratch allocation on skewed varlen batches.
 */
__global__ void __launch_bounds__(256) build_qsa_cu_groups_kernel(
    const int32_t* __restrict__ cu_q,
    int32_t* __restrict__ cu_groups,
    int32_t num_entries) {
  __shared__ int s_warp_totals[8];
  __shared__ int s_chunk_base;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  if (tid == 0) {
    cu_groups[0] = 0;
    s_chunk_base = 0;
  }
  __syncthreads();

  for (int chunk = 0; chunk < num_entries; chunk += 256) {
    const int e = chunk + tid;
    int cnt = 0;
    if (e < num_entries) {
      const int q_len = cu_q[e + 1] - cu_q[e];
      cnt = (q_len > 0) ? ((q_len + 7) >> 3) : 0;
    }

    int scan = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane_id >= off) scan += n;
    }
    if (lane_id == 31) s_warp_totals[warp_id] = scan;
    __syncthreads();

    if (warp_id == 0 && lane_id < 8) {
      int wt = s_warp_totals[lane_id];
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int n = __shfl_up_sync(0xffu, wt, off);
        if (lane_id >= off) wt += n;
      }
      s_warp_totals[lane_id] = wt;
    }
    __syncthreads();

    const int warp_off = (warp_id == 0) ? 0 : s_warp_totals[warp_id - 1];
    if (e < num_entries) {
      cu_groups[e + 1] = s_chunk_base + warp_off + scan;
    }
    __syncthreads();
    if (tid == 0) s_chunk_base += s_warp_totals[7];
    __syncthreads();
  }
}

/**
 * \brief Build sorted per-query-group (Q_TILE=8) union of 4-token QSA KV blocks
 *        and 8-bit per-query membership masks using an on-chip SMEM bitmap.
 *
 * Uses flat 1D group indexing over [0, max_total_groups) mapped via cu_groups so
 * skewed mixed-length continuous-batching inputs only allocate O(total_q / 8 + bs)
 * scratch instead of O(bs * max_q / 8).
 *
 * Precondition (enforced by caller): indices were produced by
 * expand_qsa_block_indices(..., compress_ratio=4) with causal visibility, so
 * every full 4-token block and optional trailing partial block begins at a
 * column divisible by 4 (cols 0, 4, 8, ...).
 */
template <bool kPaged>
__global__ void __launch_bounds__(256) build_qsa_union_sorted_kernel(
    const __grid_constant__ QsaUnionParams params) {
  constexpr int kQTile = 8;
  const int flat_g = blockIdx.x;

  __shared__ int s_entry;
  __shared__ int s_local_g;
  if (threadIdx.x == 0) {
    const int total_groups = params.cu_groups[params.num_entries];
    if (flat_g >= total_groups) {
      s_entry = -1;
      s_local_g = 0;
      params.group_entry[flat_g] = -1;
      params.group_local_g[flat_g] = 0;
      params.union_counts[flat_g] = 0;
    } else {
      // Binary search for the unique entry e with cu_groups[e] <= flat_g < cu_groups[e + 1].
      int lo = 0;
      int hi = params.num_entries;
      while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (params.cu_groups[mid + 1] <= flat_g) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      const int local_g = flat_g - params.cu_groups[lo];
      s_entry = lo;
      s_local_g = local_g;
      params.group_entry[flat_g] = lo;
      params.group_local_g[flat_g] = local_g;
    }
  }
  __syncthreads();

  const int e = s_entry;
  if (e < 0) return;
  const int g = s_local_g;

  const int q_start = params.cu_q[e];
  const int q_end = params.cu_q[e + 1];
  const int q_len = q_end - q_start;
  const int q_base = g * kQTile;
  if (q_base >= q_len) {
    if (threadIdx.x == 0) {
      params.union_counts[flat_g] = 0;
    }
    return;
  }

  const int n_q = (q_len - q_base < kQTile) ? (q_len - q_base) : kQTile;
  const int kv_len = kPaged ? params.kv_lens[e] : q_len;
  const int prefix_len = kPaged ? (kv_len - q_len) : 0;
  const int max_pos = prefix_len + q_base + n_q - 1;
  int group_max_blk = (max_pos >= 0) ? ((max_pos >> 2) + 1) : 0;
  if (group_max_blk > params.max_blk_total) {
    group_max_blk = params.max_blk_total;
  }
  const int words = (group_max_blk + 3) >> 2;
  if (words <= 0) {
    if (threadIdx.x == 0) {
      params.union_counts[flat_g] = 0;
    }
    return;
  }

  extern __shared__ uint32_t smem_words[];
  for (int i = threadIdx.x; i < words; i += blockDim.x) {
    smem_words[i] = 0u;
  }
  __syncthreads();

  // 8 warps (256 threads): warp w handles query q = q_base + w.
  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & 31;
  if (warp_id < n_q) {
    const int64_t q_global = static_cast<int64_t>(q_start) + q_base + warp_id;
    const int32_t* row = params.indices + q_global * params.si_m;
    const uint32_t q_bit = 1u << warp_id;
    // Include the trailing partial block slot at index (topk & ~3) when topk % 4 != 0.
    const int block_slots = (params.topk + 3) >> 2;
    for (int j = lane_id; j < block_slots; j += 32) {
      const int col = j << 2;
      if (col < params.topk) {
        const int32_t tok = row[col];
        if (tok >= 0 && tok < kv_len) {
          const int blk = tok >> 2;
          if (blk < group_max_blk) {
            atomicOr(&smem_words[blk >> 2], q_bit << ((blk & 3) * 8));
          }
        }
      }
    }
  }
  __syncthreads();

  // Ordered compaction in chunks of 256 words (1024 blocks) via warp+block scan.
  __shared__ int s_warp_totals[8];
  __shared__ int s_chunk_base;
  if (threadIdx.x == 0) s_chunk_base = 0;
  __syncthreads();

  const int64_t out_base = static_cast<int64_t>(flat_g) * params.max_u_blocks;
  int32_t* out_blk = params.union_blocks + out_base;
  uint8_t* out_msk = params.union_masks + out_base;

  for (int chunk = 0; chunk < words; chunk += 256) {
    const int w = chunk + threadIdx.x;
    const uint32_t val = (w < words) ? smem_words[w] : 0u;
    const int c0 = (val & 0x000000ffu) != 0u;
    const int c1 = (val & 0x0000ff00u) != 0u;
    const int c2 = (val & 0x00ff0000u) != 0u;
    const int c3 = (val & 0xff000000u) != 0u;
    const int cnt = c0 + c1 + c2 + c3;

    int scan = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane_id >= off) scan += n;
    }
    if (lane_id == 31) s_warp_totals[warp_id] = scan;
    __syncthreads();

    if (warp_id == 0 && lane_id < 8) {
      int wt = s_warp_totals[lane_id];
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int n = __shfl_up_sync(0xffu, wt, off);
        if (lane_id >= off) wt += n;
      }
      s_warp_totals[lane_id] = wt;
    }
    __syncthreads();

    const int warp_off = (warp_id == 0) ? 0 : s_warp_totals[warp_id - 1];
    int pos = s_chunk_base + warp_off + (scan - cnt);
    if (val != 0u) {
      const int base_blk = w << 2;
      if (c0 && pos < params.max_u_blocks) {
        out_blk[pos] = base_blk + 0;
        out_msk[pos] = static_cast<uint8_t>(val & 0xffu);
        ++pos;
      }
      if (c1 && pos < params.max_u_blocks) {
        out_blk[pos] = base_blk + 1;
        out_msk[pos] = static_cast<uint8_t>((val >> 8) & 0xffu);
        ++pos;
      }
      if (c2 && pos < params.max_u_blocks) {
        out_blk[pos] = base_blk + 2;
        out_msk[pos] = static_cast<uint8_t>((val >> 16) & 0xffu);
        ++pos;
      }
      if (c3 && pos < params.max_u_blocks) {
        out_blk[pos] = base_blk + 3;
        out_msk[pos] = static_cast<uint8_t>((val >> 24) & 0xffu);
        ++pos;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) s_chunk_base += s_warp_totals[7];
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const int final_cnt =
        (s_chunk_base < params.max_u_blocks) ? s_chunk_base : params.max_u_blocks;
    params.union_counts[flat_g] = final_cnt;
  }
}

struct QsaUnionBuilderKernel {
  static void run_contiguous(
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView cu_q,
      const tvm::ffi::TensorView cu_groups,
      const tvm::ffi::TensorView group_entry,
      const tvm::ffi::TensorView group_local_g,
      const tvm::ffi::TensorView union_blocks,
      const tvm::ffi::TensorView union_masks,
      const tvm::ffi::TensorView union_counts,
      int64_t max_kv_len) {
    launch<false>(
        indices,
        cu_q,
        nullptr,
        cu_groups,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
        max_kv_len);
  }

  static void run_paged(
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView cu_q,
      const tvm::ffi::TensorView kv_lens,
      const tvm::ffi::TensorView cu_groups,
      const tvm::ffi::TensorView group_entry,
      const tvm::ffi::TensorView group_local_g,
      const tvm::ffi::TensorView union_blocks,
      const tvm::ffi::TensorView union_masks,
      const tvm::ffi::TensorView union_counts,
      int64_t max_kv_len) {
    using namespace host;
    RuntimeCheck(is_type<int32_t>(kv_lens.dtype()), "kv_lens must be int32");
    launch<true>(
        indices,
        cu_q,
        static_cast<const int32_t*>(kv_lens.data_ptr()),
        cu_groups,
        group_entry,
        group_local_g,
        union_blocks,
        union_masks,
        union_counts,
        max_kv_len);
  }

 private:
  template <bool kPaged>
  static void launch(
      const tvm::ffi::TensorView& indices,
      const tvm::ffi::TensorView& cu_q,
      const int32_t* kv_lens_ptr,
      const tvm::ffi::TensorView& cu_groups,
      const tvm::ffi::TensorView& group_entry,
      const tvm::ffi::TensorView& group_local_g,
      const tvm::ffi::TensorView& union_blocks,
      const tvm::ffi::TensorView& union_masks,
      const tvm::ffi::TensorView& union_counts,
      int64_t max_kv_len) {
    using namespace host;
    const auto device = indices.device();
    const int num_entries = static_cast<int>(cu_q.size(0) - 1);
    const int max_total_groups = static_cast<int>(union_blocks.size(0));
    const int max_u_blocks = static_cast<int>(union_blocks.size(1));
    const int topk = static_cast<int>(indices.size(1));
    if (num_entries <= 0 || max_total_groups <= 0 || max_kv_len <= 0) return;

    const int max_blk_total = static_cast<int>((max_kv_len + 3) / 4);
    const int words = (max_blk_total + 3) / 4;
    const std::size_t smem_bytes = static_cast<std::size_t>(words) * sizeof(uint32_t);
    // Reserve the maximum supported dynamic SMEM (128 KB -> 512K KV tokens) once per device,
    // since set_max_dynamic_smem_per_device caches the first call's value per kernel/device.
    constexpr std::size_t kMaxBitmapSmemBytes = 128 * 1024;
    RuntimeCheck(smem_bytes <= kMaxBitmapSmemBytes, "max_kv_len exceeds 512K bitmap limit");

    const auto* cu_q_ptr = static_cast<const int32_t*>(cu_q.data_ptr());
    auto* cu_groups_ptr = static_cast<int32_t*>(cu_groups.data_ptr());
    LaunchKernel(dim3(1, 1, 1), 256, device)(
        build_qsa_cu_groups_kernel, cu_q_ptr, cu_groups_ptr, num_entries);

    constexpr auto kernel = build_qsa_union_sorted_kernel<kPaged>;
    runtime::set_max_dynamic_smem_per_device<kernel>(device, kMaxBitmapSmemBytes);

    const auto params = QsaUnionParams{
        .indices = static_cast<const int32_t*>(indices.data_ptr()),
        .cu_q = cu_q_ptr,
        .kv_lens = kv_lens_ptr,
        .cu_groups = cu_groups_ptr,
        .group_entry = static_cast<int32_t*>(group_entry.data_ptr()),
        .group_local_g = static_cast<int32_t*>(group_local_g.data_ptr()),
        .union_blocks = static_cast<int32_t*>(union_blocks.data_ptr()),
        .union_masks = static_cast<uint8_t*>(union_masks.data_ptr()),
        .union_counts = static_cast<int32_t*>(union_counts.data_ptr()),
        .num_entries = num_entries,
        .topk = topk,
        .si_m = indices.stride(0),
        .max_u_blocks = max_u_blocks,
        .max_blk_total = max_blk_total,
    };

    LaunchKernel(dim3(max_total_groups, 1, 1), 256, device, smem_bytes)(kernel, params);
  }
};

}  // namespace sglang
