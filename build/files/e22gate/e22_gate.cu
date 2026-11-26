// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Platform Q AI
// CUDA extension used by vLLM models/inkling2/nvidia/ops/e22_gate.py (vLLM: Apache-2.0, Copyright the vLLM project).
// Idea from Ingine (satellitedown, Apache-2.0); no code copied.
// E22 phase 4: the loop message-controller chain in ONE kernel (one 16-CTA cluster per stream), for decode rows.
//
// Replaces vLLM's Inkling2LoopDecoderLayer.blend chain (pair_rms_norm -> split-K down partial/reduce -> cuBLAS bmm
// [gain; forget] -> blend_rms_norm: 5 launches, ~11 us raw, 0.61 ms/step exclusive) for T <= 8 rows:
//   pair   = bf16([dest * rsqrt(mean(dest^2) + 1e-6), message * rsqrt(mean(message^2) + 1e-6)])   (S, T, 2D)
//   hidden = bf16(pair @ down[s]^T)                         fp32 accumulate, bf16 rounding point as the reference
//   g, f   = hidden @ [gain; forget][s]^T                   fp32
//   x      = (1 - tanh(f)) * dest + tanh(g) * message       fp32, unfused (no FMA), as the reference
//   y      = bf16(x * rsqrt(sum(x^2) / D + eps) * norm_w[s])
// Same math and rounding points as the reference; the fp32 summation orders differ (row sums of squares and the
// two small GEMMs), so outputs match to fp32-summation noise, not bit for bit (host/test_gate.py measures it).
//
// Layout: cluster (s, g) = (blockIdx.y, blockIdx.z) handles stream s, rows [g * TC, g * TC + TC) (TC rows per
// cluster: G = 2 row groups split 4/6/8-row calls, so a call costs about what a TC-row call does); CTA c owns
// D/C = 144 columns of D (the matching dest/msg columns of `pair`, its K slice of `down`, and its gain/forget rows).
// Row reductions (sums of squares, the K-split partial hidden) are exchanged through an L2 scratch buffer behind
// the cluster barrier, summed in a fixed rank order (sm_120 DSMEM measured ~20 ns per remote access). All weights (down slice,
// gain/forget rows, norm weight) are copied to shared memory BEFORE griddepcontrol.wait, so with PDL they stream
// in while the previous kernel runs.
// Idea credit: Ingine's message_gates cluster kernel (native/src/kernels/dense/gates.cu, Apache-2.0); this code
// is written fresh from the vLLM reference math, no Ingine code is copied.
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace cg = cooperative_groups;

namespace {

constexpr int C = 16;       // CTAs per cluster (non-portable cluster size)
constexpr int D = 2304;     // hidden size
constexpr int DC = D / C;   // 144 columns per CTA
constexpr int R = 64;       // controller rank
constexpr int TMAX = 8;     // decode rows handled by this kernel
constexpr long long SMAX = 4;  // streams per call (scratch sizing)
constexpr long long GMAX = 2;  // row groups per stream
constexpr int NT = 288;     // threads per CTA: one per gain/forget row of the slice (9 warps)
constexpr int WD_LD = 2 * DC;      // down slice row (bf16); lanes walk along it (conflict-free)
constexpr int WG_LD = R + 8;       // gain/forget row (bf16) padded to 144 B: 16-byte row loads are conflict-free

static_assert(D % C == 0 && DC % 8 == 0, "column slice must be whole 16-byte chunks");
// scratch (fp32), per cluster q = s * G + g: hidden partials [q][C][TMAX][R], row sums of squares [q][C][TMAX][2],
// x sums [q][C][TMAX]
constexpr long long QMAX = SMAX * GMAX;
constexpr long long SS_OFF = QMAX * C * TMAX * R;
constexpr long long SSX_OFF = SS_OFF + QMAX * C * TMAX * 2;
constexpr long long SCRATCH = SSX_OFF + QMAX * C * TMAX;

struct Smem {
  union {
    __nv_bfloat16 wd[R][WD_LD];     // down[s][k][dest cols | msg cols] of this CTA (until hidden is done)
    float gfv[2 * DC][TMAX];        // then: gain (rows < DC) / forget (rows >= DC) values per owned column
  };
  __nv_bfloat16 wg[2 * DC][WG_LD];  // [gain rows | forget rows][k] of this CTA
  float normw[DC];
  alignas(16) float dest[TMAX][DC]; // fp32 dest slice; later x
  alignas(16) float msg[TMAX][DC];
  __nv_bfloat16 pair[TMAX][2 * DC]; // normalized pair (the reference's bf16 rounding point)
  alignas(16) float part[TMAX][R];  // this CTA's K-slice partial of hidden (read by peers)
  alignas(16) float hid[TMAX][R];   // bf16-rounded hidden, as float
  float ss[TMAX][2];                // partial sums of squares (dest, msg), read by peers
  float ssx[TMAX];                  // partial sum of squares of x, read by peers
  float rstd[TMAX][2];
};

static_assert(sizeof(Smem) <= 101376, "sm_120 shared memory per block");

__device__ __forceinline__ float rsqrt_approx(float x) {
  // Non-FTZ rsqrt.approx.f32, as vLLM's ops/norm.py::rsqrt.
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <bool PDL, int T>
__global__ void __launch_bounds__(NT, 1) e22_gate_kernel(
    const float* __restrict__ dest, long long dest_stride_s, const float* __restrict__ msg,
    const __nv_bfloat16* __restrict__ down, long long down_stride_s,
    const __nv_bfloat16* __restrict__ gf, long long gf_stride_s,
    const __nv_bfloat16* __restrict__ normw, long long normw_stride_s,
    __nv_bfloat16* __restrict__ out, float* __restrict__ scratch, int rows, float norm_eps, int stop) {
  // T = rows handled by this cluster; `rows` = rows of the call (T * gridDim.z)
  static_assert(T >= 1 && T <= TMAX);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  cg::cluster_group cluster = cg::this_cluster();
  const int c = static_cast<int>(cluster.block_rank());
  const int s = blockIdx.y, q_id = blockIdx.y * gridDim.z + blockIdx.z, t0 = blockIdx.z * T;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int j0 = c * DC;

  // ---- static weights -> shared memory, before the PDL wait ----
  {
    const __nv_bfloat16* dn = down + s * down_stride_s;
    // down rows: 64 x (18 dest chunks + 18 msg chunks) of 16 B
    for (int q = tid; q < R * 2 * (DC / 8); q += NT) {
      int k = q / (2 * (DC / 8)), w = q % (2 * (DC / 8));
      int half = w / (DC / 8), ch = w % (DC / 8);
      const __nv_bfloat16* g = dn + (long long)k * (2 * D) + half * D + j0 + ch * 8;
      cp_async16(&sm.wd[k][half * DC + ch * 8], g);
    }
    const __nv_bfloat16* gw = gf + s * gf_stride_s;
    // gain rows j0.. and forget rows D + j0..: 2 x 144 rows of 64 bf16 (8 chunks)
    for (int q = tid; q < 2 * DC * (R / 8); q += NT) {
      int row = q / (R / 8), ch = q % (R / 8);
      int src = row < DC ? j0 + row : D + j0 + (row - DC);
      cp_async16(&sm.wg[row][ch * 8], gw + (long long)src * R + ch * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int i = tid; i < DC; i += NT) sm.normw[i] = __bfloat162float(normw[s * normw_stride_s + j0 + i]);
  }
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Our dependents (PDL GEMVs) only touch static weights before their own wait.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  if (stop == 1) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    return;
  }
  // ---- activations: dest / message slices, partial sums of squares ----
  // float4 loads: T x 36 per tensor (one or two per thread), all issued before any use
  for (int q = tid; q < T * (DC / 4); q += NT) {
    int t = q / (DC / 4), i = (q % (DC / 4)) * 4;
    const float4 a = *reinterpret_cast<const float4*>(dest + s * dest_stride_s + (long long)(t0 + t) * D + j0 + i);
    const float4 b = *reinterpret_cast<const float4*>(msg + ((long long)s * rows + t0 + t) * D + j0 + i);
    *reinterpret_cast<float4*>(&sm.dest[t][i]) = a;
    *reinterpret_cast<float4*>(&sm.msg[t][i]) = b;
  }
  __syncthreads();
  if (warp < T) {
    float a = 0.f, b = 0.f;
    for (int i = lane; i < DC; i += 32) {
      a += sm.dest[warp][i] * sm.dest[warp][i];
      b += sm.msg[warp][i] * sm.msg[warp][i];
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (lane == 0) {
      float* slot = scratch + SS_OFF + (((long long)q_id * C + c) * TMAX + warp) * 2;
      slot[0] = a;
      slot[1] = b;
    }
  }
  cluster.sync();
  if (warp < T && lane < 2) {
    float v[C];
#pragma unroll
    for (int r = 0; r < C; ++r) v[r] = __ldcg(scratch + SS_OFF + (((long long)q_id * C + r) * TMAX + warp) * 2 + lane);
    float tot = 0.f;
#pragma unroll
    for (int r = 0; r < C; ++r) tot += v[r];
    sm.rstd[warp][lane] = rsqrt_approx(__fdiv_rn(tot, (float)D) + 1e-6f);
  }
  __syncthreads();
  for (int q = tid; q < T * DC; q += NT) {
    int t = q / DC, i = q % DC;
    sm.pair[t][i] = __float2bfloat16_rn(__fmul_rn(sm.dest[t][i], sm.rstd[t][0]));
    sm.pair[t][DC + i] = __float2bfloat16_rn(__fmul_rn(sm.msg[t][i], sm.rstd[t][1]));
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();

  if (stop == 2) {
    cluster.sync();
    return;
  }
  // ---- hidden: K-slice partials, cluster reduce in rank order, bf16 rounding point ----
  // warps 0..7 own 8 outputs k each; lanes walk the 288-long K slice once (8 x T accumulators), then warp sums
  if (warp < R / 8) {
    float acc[8][T];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[kk][t] = 0.f;
    for (int i = lane; i < 2 * DC; i += 32) {
      float p[T];
#pragma unroll
      for (int t = 0; t < T; ++t) p[t] = __bfloat162float(sm.pair[t][i]);
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        float w = __bfloat162float(sm.wd[warp * 8 + kk][i]);
#pragma unroll
        for (int t = 0; t < T; ++t) acc[kk][t] = fmaf(p[t], w, acc[kk][t]);
      }
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[kk][t] = warp_sum(acc[kk][t]);
    if (lane == 0) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
#pragma unroll
        for (int t = 0; t < T; ++t) sm.part[t][warp * 8 + kk] = acc[kk][t];
    }
  }
  if (stop == 25) {
    cluster.sync();
    return;
  }
  cluster.sync();
  // reduce-scatter + broadcast: CTA c sums outputs k in [4c, 4c + 4) over the 16 partials (rank order), rounds to
  // bf16 and stores the result into every CTA's `hid` (remote stores; 16x fewer remote loads than every CTA
  // pulling all 64 x T partials)
  static_assert(R % C == 0, "outputs per CTA");
  // exchange through L2 instead of DSMEM (sm_120 DSMEM measured ~20 ns per remote access): every CTA writes its
  // partial to the scratch slot of its rank, the cluster barrier (release/acquire at cluster scope) publishes it,
  // and every CTA sums the 16 slots in rank order (float4, coalesced)
  {
    float* mine = scratch + ((long long)q_id * C + c) * (TMAX * R);
    for (int q = tid; q < T * (R / 4); q += NT)
      reinterpret_cast<float4*>(mine)[q] = reinterpret_cast<const float4*>(&sm.part[0][0])[q];
  }
  cluster.sync();
  for (int q = tid; q < T * (R / 4); q += NT) {
    const float4* base = reinterpret_cast<const float4*>(scratch + (long long)q_id * C * (TMAX * R)) + q;
    float4 v[C];
#pragma unroll
    for (int r = 0; r < C; ++r) v[r] = __ldcg(base + r * (TMAX * R / 4));
    float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < C; ++r) {
      tot.x += v[r].x;
      tot.y += v[r].y;
      tot.z += v[r].z;
      tot.w += v[r].w;
    }
    float* h = &sm.hid[0][0] + q * 4;
    h[0] = __bfloat162float(__float2bfloat16_rn(tot.x));
    h[1] = __bfloat162float(__float2bfloat16_rn(tot.y));
    h[2] = __bfloat162float(__float2bfloat16_rn(tot.z));
    h[3] = __bfloat162float(__float2bfloat16_rn(tot.w));
  }
  __syncthreads();
  if (stop == 3) {
    cluster.sync();
    return;
  }
  // ---- gain / forget for the owned columns (288 rows over all threads), blend (unfused), sum of squares ----
  for (int u = tid; u < 2 * DC; u += NT) {
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 2
    for (int ch = 0; ch < R / 8; ++ch) {
      uint4 uw = *reinterpret_cast<const uint4*>(&sm.wg[u][ch * 8]);
      const __nv_bfloat16* bw = reinterpret_cast<const __nv_bfloat16*>(&uw);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const float4 h0 = *reinterpret_cast<const float4*>(&sm.hid[t][ch * 8]);
        const float4 h1 = *reinterpret_cast<const float4*>(&sm.hid[t][ch * 8 + 4]);
        const float h[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t] = fmaf(h[e], __bfloat162float(bw[e]), acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) sm.gfv[u][t] = tanhf(acc[t]);
  }
  __syncthreads();
  for (int q = tid; q < T * DC; q += NT) {
    int t = q / DC, i = q % DC;
    sm.dest[t][i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, sm.gfv[DC + i][t]), sm.dest[t][i]),
                              __fmul_rn(sm.gfv[i][t], sm.msg[t][i]));
  }
  __syncthreads();
  if (warp < T) {
    float a = 0.f;
    for (int i = lane; i < DC; i += 32) a += sm.dest[warp][i] * sm.dest[warp][i];
    a = warp_sum(a);
    if (lane == 0) scratch[SSX_OFF + ((long long)q_id * C + c) * TMAX + warp] = a;
  }
  cluster.sync();
  if (warp < T && lane == 0) {
    float v[C];
#pragma unroll
    for (int r = 0; r < C; ++r) v[r] = __ldcg(scratch + SSX_OFF + ((long long)q_id * C + r) * TMAX + warp);
    float tot = 0.f;
#pragma unroll
    for (int r = 0; r < C; ++r) tot += v[r];
    sm.rstd[warp][0] = rsqrt_approx(__fdiv_rn(tot, (float)D) + norm_eps);
  }
  __syncthreads();
  for (int q = tid; q < T * DC; q += NT) {
    int t = q / DC, i = q % DC;
    float y = __fmul_rn(__fmul_rn(sm.dest[t][i], sm.rstd[t][0]), sm.normw[i]);
    out[((long long)s * rows + t0 + t) * D + j0 + i] = __float2bfloat16_rn(y);
  }
  // Peers may still read this cluster's scratch slots: nobody leaves (and a later call reuses them) early.
  cluster.sync();
}

template <bool PDL, int T>
void launch_t(const at::Tensor& dest, const at::Tensor& msg, const at::Tensor& down, const at::Tensor& gfw,
            const at::Tensor& normw, at::Tensor& out, at::Tensor& scratch, int S, int G, int rows, float eps, int stop,
            cudaStream_t stream) {
  TORCH_CHECK(T * G == rows && G >= 1 && G <= GMAX, "e22_gate: row groups");
  auto kern = e22_gate_kernel<PDL, T>;
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem)) == cudaSuccess,
                "e22_gate: shared memory attribute");
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
                "e22_gate: cluster attribute");
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C, S, G);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = sizeof(Smem);
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = C;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = PDL ? 2 : 1;
  cudaError_t err = cudaLaunchKernelEx(
      &cfg, kern, dest.data_ptr<float>(), (long long)dest.stride(0), msg.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(down.data_ptr<at::BFloat16>()), (long long)down.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(gfw.data_ptr<at::BFloat16>()), (long long)gfw.stride(0),
      reinterpret_cast<const __nv_bfloat16*>(normw.data_ptr<at::BFloat16>()), (long long)normw.stride(0),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), scratch.data_ptr<float>(), rows, eps, stop);
  TORCH_CHECK(err == cudaSuccess, "e22_gate launch: ", cudaGetErrorString(err));
}

template <bool PDL>
void launch(const at::Tensor& dest, const at::Tensor& msg, const at::Tensor& down, const at::Tensor& gfw,
            const at::Tensor& normw, at::Tensor& out, at::Tensor& scratch, int S, int T, int G, float eps, int stop,
            cudaStream_t stream) {
  TORCH_CHECK(G >= 1 && G <= GMAX && T % G == 0, "e22_gate: row groups must split the rows evenly");
  switch (T / G) {
#define E22_T(n) \
  case n:        \
    return launch_t<PDL, n>(dest, msg, down, gfw, normw, out, scratch, S, G, T, eps, stop, stream);
    E22_T(1) E22_T(2) E22_T(3) E22_T(4) E22_T(5) E22_T(6) E22_T(7) E22_T(8)
#undef E22_T
    default:
      TORCH_CHECK(false, "e22_gate: T out of range");
  }
}

}  // namespace

// Max clusters of this kernel that can be co-resident (0 => the 16-CTA cluster is not supported here).
int64_t max_active_clusters() {
  auto kern = e22_gate_kernel<false, 8>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem));
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = sizeof(Smem);
  cudaLaunchAttribute a;
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = C;
  a.val.clusterDim.y = 1;
  a.val.clusterDim.z = 1;
  cfg.attrs = &a;
  cfg.numAttrs = 1;
  int n = 0;
  cudaError_t err = cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return -static_cast<int64_t>(err);
  }
  return n;
}

// dest fp32 (S, T, D) (stride(1) == D, stride(2) == 1; stride(0) may be 0), message fp32 (S, T, D) contiguous,
// down bf16 (S, R, 2D) rows contiguous, gain_forget bf16 (S, 2D, R) rows contiguous, norm_weight bf16 (S, D)
// (stride(0) may be 0). Returns bf16 (S, T, D). The Python caller checks the allowlist (shapes, strides, alignment).
at::Tensor gate_chain(const at::Tensor& dest, const at::Tensor& msg, const at::Tensor& down, const at::Tensor& gfw,
                      const at::Tensor& normw, double eps, bool pdl, int64_t stop, int64_t groups) {
  const int S = static_cast<int>(msg.size(0)), T = static_cast<int>(msg.size(1));
  TORCH_CHECK(T >= 1 && T <= TMAX && msg.size(2) == D, "e22_gate: shape");
  TORCH_CHECK(dest.scalar_type() == at::kFloat && msg.scalar_type() == at::kFloat, "e22_gate: fp32 dest/message");
  TORCH_CHECK(down.scalar_type() == at::kBFloat16 && gfw.scalar_type() == at::kBFloat16 &&
                  normw.scalar_type() == at::kBFloat16, "e22_gate: bf16 weights");
  TORCH_CHECK(dest.stride(1) == D && dest.stride(2) == 1 && msg.is_contiguous() && dest.stride(0) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(dest.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(msg.data_ptr()) % 16 == 0,
              "e22_gate: activation strides / alignment");
  TORCH_CHECK(down.size(1) == R && down.size(2) == 2 * D && down.stride(1) == 2 * D && down.stride(2) == 1,
              "e22_gate: down layout");
  TORCH_CHECK(gfw.size(1) == 2 * D && gfw.size(2) == R && gfw.stride(1) == R && gfw.stride(2) == 1,
              "e22_gate: gain_forget layout");
  TORCH_CHECK(normw.size(1) == D && normw.stride(1) == 1, "e22_gate: norm weight layout");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(down.data_ptr()) % 16 == 0 && down.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(gfw.data_ptr()) % 16 == 0 && gfw.stride(0) % 8 == 0,
              "e22_gate: 16-byte weight alignment");
  const c10::cuda::CUDAGuard guard(msg.device());
  auto out = at::empty({S, T, D}, msg.options().dtype(at::kBFloat16));
  TORCH_CHECK(S >= 1 && S <= SMAX, "e22_gate: streams");
  auto scratch = at::empty({SCRATCH}, msg.options());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  // groups == 0: automatic: two row groups for an even call of 4, 6 or 8 rows, else one (measured, test_gate.py:
  // S=3 T=4 7.8 vs 8.1 us, T=8 9.6 vs 11.6 us)
  const int G = groups > 0 ? static_cast<int>(groups) : ((T == 4 || T == 6 || T == 8) ? 2 : 1);
  if (pdl)
    launch<true>(dest, msg, down, gfw, normw, out, scratch, S, T, G, static_cast<float>(eps), static_cast<int>(stop), stream);
  else
    launch<false>(dest, msg, down, gfw, normw, out, scratch, S, T, G, static_cast<float>(eps), static_cast<int>(stop), stream);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gate_chain", &gate_chain, "E22 loop message-controller chain (one cluster kernel per stream)",
        py::arg("dest"), py::arg("message"), py::arg("down"), py::arg("gain_forget"), py::arg("norm_weight"),
        py::arg("eps"), py::arg("pdl"), py::arg("stop") = 0, py::arg("groups") = 0);
  m.def("max_active_clusters", &max_active_clusters, "co-resident 16-CTA clusters of the gate kernel");
}
