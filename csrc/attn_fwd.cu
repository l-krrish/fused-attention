// Fused attention forward pass in CUDA C++ (same algorithm as the Triton kernel).
//
// One thread block handles BR query rows of one (batch, head). Each query row is
// owned by a group of TPR threads that split the head dimension between them:
// thread `lane` of a group holds dims lane, lane + TPR, lane + 2*TPR, ... so that
// neighbouring threads read neighbouring shared-memory words (no bank conflicts).
//
//   load Q row slice into registers (pre-scaled by softmax_scale * log2(e))
//   for each K/V tile of BC keys:
//       stage K tile and V tile in shared memory
//       s_j = q . k_j          partial dot per thread, summed across the group with shuffles
//       online softmax:        m_new = max(m, max_j s_j); rescale l and acc by 2^(m - m_new)
//       acc += 2^(s_j - m_new) * v_j
//   out = acc / l
//
// The N x N score matrix never leaves registers. Unlike the Triton kernel this one
// does not use tensor cores: dot products run on CUDA cores in fp32.
//
// Built as a plain shared library with no PyTorch headers and a static CUDA runtime,
// and called from Python through ctypes (src/fattn/cuda_ext.py). That way any nvcc
// that supports the GPU works, whatever CUDA version PyTorch itself was built with.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int TPR = 8;   // threads per query row
constexpr int BR = 32;   // query rows per block  -> BR * TPR = 256 threads
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ float from_f<float>(float x) { return x; }
template <> __device__ __forceinline__ __half from_f<__half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}

struct Strides {
  int64_t b, h, n, d;
};

// BC: keys per tile, chosen so the K and V tiles fit in 32 KiB of static shared
// memory (2 * BC * D * sizeof(scalar_t) <= 32 KiB).
template <typename scalar_t, int D, int BC>
__global__ void __launch_bounds__(BR * TPR)
attn_fwd_kernel(const scalar_t* __restrict__ Q, const scalar_t* __restrict__ K,
                const scalar_t* __restrict__ V, scalar_t* __restrict__ O,
                Strides sq, Strides sk, Strides sv, Strides so,
                int H, int N, float qk_scale, bool causal) {
  static_assert(D % TPR == 0, "head dim must be a multiple of TPR");
  constexpr int DPT = D / TPR;  // dims per thread

  __shared__ scalar_t Ks[BC][D];
  __shared__ scalar_t Vs[BC][D];

  const int tid = threadIdx.x;
  const int lane = tid % TPR;                 // position inside the row group
  const int row = blockIdx.x * BR + tid / TPR;
  const int b = blockIdx.y / H;
  const int h = blockIdx.y % H;
  const bool row_ok = row < N;

  const scalar_t* q_base = Q + b * sq.b + h * sq.h;
  const scalar_t* k_base = K + b * sk.b + h * sk.h;
  const scalar_t* v_base = V + b * sv.b + h * sv.h;

  float q[DPT], acc[DPT];
#pragma unroll
  for (int i = 0; i < DPT; ++i) {
    const int d = i * TPR + lane;
    q[i] = row_ok ? to_f(q_base[row * sq.n + d * sq.d]) * qk_scale : 0.f;
    acc[i] = 0.f;
  }
  float m = -INFINITY, l = 0.f;

  // Causal: tiles that start after this block's last row are fully masked.
  const int hi = causal ? min(N, (blockIdx.x + 1) * BR) : N;

  for (int start = 0; start < hi; start += BC) {
    __syncthreads();  // previous tile fully consumed
    for (int idx = tid; idx < BC * D; idx += BR * TPR) {
      const int r = idx / D, d = idx % D, n = start + r;
      const bool ok = n < N;
      Ks[r][d] = ok ? k_base[n * sk.n + d * sk.d] : from_f<scalar_t>(0.f);
      Vs[r][d] = ok ? v_base[n * sv.n + d * sv.d] : from_f<scalar_t>(0.f);
    }
    __syncthreads();

    float s[BC];
    float tile_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < BC; ++j) {
      float part = 0.f;
#pragma unroll
      for (int i = 0; i < DPT; ++i) part += q[i] * to_f(Ks[j][i * TPR + lane]);
      // Sum the TPR partial dots of this row group (stays inside the 8-lane segment).
#pragma unroll
      for (int off = TPR / 2; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, part, off, TPR);
      const int n = start + j;
      const bool keep = n < N && (!causal || n <= row);
      s[j] = keep ? part : -INFINITY;
      tile_max = fmaxf(tile_max, s[j]);
    }

    const float m_new = fmaxf(m, tile_max);
    if (m_new == -INFINITY) continue;  // nothing visible yet for this row
    const float alpha = exp2f(m - m_new);  // 0 on the first visible tile
    l *= alpha;
#pragma unroll
    for (int i = 0; i < DPT; ++i) acc[i] *= alpha;

#pragma unroll
    for (int j = 0; j < BC; ++j) {
      const float p = exp2f(s[j] - m_new);
      l += p;
#pragma unroll
      for (int i = 0; i < DPT; ++i) acc[i] += p * to_f(Vs[j][i * TPR + lane]);
    }
    m = m_new;
  }

  if (row_ok) {
    scalar_t* o = O + b * so.b + h * so.h + row * so.n;
    const float inv_l = 1.f / l;
#pragma unroll
    for (int i = 0; i < DPT; ++i) o[(i * TPR + lane) * so.d] = from_f<scalar_t>(acc[i] * inv_l);
  }
}

template <typename scalar_t, int D>
cudaError_t launch(const void* q, const void* k, const void* v, void* o, int B, int H, int N,
                   const Strides* st, float qk_scale, bool causal, cudaStream_t stream) {
  constexpr int BC = (sizeof(scalar_t) == 4 && D > 64) ? 32 : 64;
  const dim3 grid((N + BR - 1) / BR, B * H);
  attn_fwd_kernel<scalar_t, D, BC><<<grid, BR * TPR, 0, stream>>>(
      static_cast<const scalar_t*>(q), static_cast<const scalar_t*>(k),
      static_cast<const scalar_t*>(v), static_cast<scalar_t*>(o),
      st[0], st[1], st[2], st[3], H, N, qk_scale, causal);
  return cudaGetLastError();
}

template <typename scalar_t>
cudaError_t by_dim(int D, const void* q, const void* k, const void* v, void* o, int B, int H,
                   int N, const Strides* st, float qk_scale, bool causal, cudaStream_t s) {
  switch (D) {
    case 32: return launch<scalar_t, 32>(q, k, v, o, B, H, N, st, qk_scale, causal, s);
    case 64: return launch<scalar_t, 64>(q, k, v, o, B, H, N, st, qk_scale, causal, s);
    case 128: return launch<scalar_t, 128>(q, k, v, o, B, H, N, st, qk_scale, causal, s);
    default: return cudaErrorInvalidValue;
  }
}

}  // namespace

// C entry point for ctypes.
//   dtype: 0 = float32, 1 = float16, 2 = bfloat16
//   strides: 16 element strides, (batch, head, seq, dim) for q, k, v, o in that order
//   stream: a cudaStream_t (PyTorch's current stream)
// Returns a cudaError_t (0 on success).
extern "C" int fattn_fwd(const void* q, const void* k, const void* v, void* o, int dtype,
                         int B, int H, int N, int D, const int64_t* strides, float sm_scale,
                         int causal, void* stream) {
  if (N == 0 || B == 0 || H == 0) return 0;
  Strides st[4];
  for (int t = 0; t < 4; ++t)
    st[t] = {strides[4 * t], strides[4 * t + 1], strides[4 * t + 2], strides[4 * t + 3]};
  const float qk_scale = sm_scale * LOG2E;
  auto s = static_cast<cudaStream_t>(stream);
  switch (dtype) {
    case 0: return by_dim<float>(D, q, k, v, o, B, H, N, st, qk_scale, causal, s);
    case 1: return by_dim<__half>(D, q, k, v, o, B, H, N, st, qk_scale, causal, s);
    case 2: return by_dim<__nv_bfloat16>(D, q, k, v, o, B, H, N, st, qk_scale, causal, s);
    default: return cudaErrorInvalidValue;
  }
}

extern "C" const char* fattn_error_string(int err) {
  return cudaGetErrorString(static_cast<cudaError_t>(err));
}
