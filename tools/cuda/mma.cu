// LandrixAI - CUDA: the products of many token rows on the tensor cores
// (backlog B31 P3) - gemmmma, the CUDA form of tools/vk/gemm8.comp -DCOOPMAT:
// the activations and the dequantized weights rounded to half floats, their
// products summed in float by mma.sync, the bias added after; the parameters
// of gemm8 (tools/cuda/linear.cu), another arithmetic (half-float inputs: a
// tolerance against the CPU, as on Vulkan)
// - built twice by build-kernels.sh: PTX_MMA for compute_75 (mma.sync
//   m16n8k8, the shape Turing has) and PTX_MMA80 for compute_80 (m16n8k16:
//   half the mma instructions per input, the same fragment loads), which
//   TInferCudaBackend loads on a device of compute capability 8 or newer -
//   both sum the same half-float products in float, in another order
// - gemmmmah: the same on activations already in half floats, converted once
//   per input by tohalf (as tohalf.comp on Vulkan, backlog B31 P2) - the
//   products on one input (queries, keys and values; gate and up) then read
//   half the bytes and convert nothing; the sums are bit for bit those of
//   gemmmma (the same rounding, done once)
// - gemmmmag: gemmmmah of two or three products on the same input in one
//   launch, never split (backlog B31 P3 step 5)
// - dtype as in linear.cu; the dequantization of tools/cuda/dequant.cuh

#include "dequant.cuh"

// - a block of 256 = 8 warps computes a tile of MM_ROWS rows (grid y) x
//   MM_FEAT features (grid x): warp w the rows 32 (w & 3) .. + 31 of it and
//   the features 32 (w >> 2) .. + 31, as 2 x 4 products of 16 x 8 - 32
//   floats of sums per thread
// - per step of MM_K inputs: the activations (thread t: 16 of row t / 2) and
//   the weights (thread t: 8 of feature t / 4, weights8) staged in shared
//   memory as half-float pairs, MM_STRIDE words per row: 20 words put the
//   eight rows a fragment load reads in different banks
// - nin a multiple of 32 (Q8_0 and the 32-value blocks) / 256 (K-quants);
//   x 16-byte aligned
#define MM_ROWS 128
#define MM_FEAT 64
#define MM_K 32
#define MM_STRIDE 20

// two floats as a half-float pair: a in the low half (the lower index)
__device__ __forceinline__ unsigned int halfPair(float a, float b)
{
  unsigned int r;
  asm("{\n .reg .f16 lo, hi;\n cvt.rn.f16.f32 lo, %1;\n cvt.rn.f16.f32 hi, %2;\n"
      " mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

#if __CUDA_ARCH__ >= 800
// c += a (16 x 16, row-major) * b (16 x 8, column-major), one warp
// (compute_80 and newer): lane g * 4 + q holds a0 = row g, a1 = row g + 8
// (inputs 2q, 2q + 1 each), a2 a3 the same rows for inputs 8 + 2q, 9 + 2q;
// b0 = column g (inputs 2q, 2q + 1), b1 the same for inputs 8 + 2q, 9 + 2q;
// c0 c1 = row g, c2 c3 = row g + 8 (columns 2q, 2q + 1)
__device__ __forceinline__ void mma16x8x16(float* c, unsigned int a0,
  unsigned int a1, unsigned int a2, unsigned int a3, unsigned int b0,
  unsigned int b1)
{
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
// c += a (16 x 8, row-major) * b (8 x 8, column-major), one warp: lane
// g * 4 + q holds a0 = row g, a1 = row g + 8 (inputs 2q, 2q + 1 each),
// b0 = column g (inputs 2q, 2q + 1), c0 c1 = row g, c2 c3 = row g + 8
// (columns 2q, 2q + 1)
__device__ __forceinline__ void mma16x8x8(float* c, unsigned int a0,
  unsigned int a1, unsigned int b0)
{
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(b0));
}
#endif

// the inputs of one step of gemmmma: 16 activations of row r as half-float
// pairs (XH: x holds them so, 8 per 16 bytes; else floats, converted here),
// 8 dequantized weights of feature o as half-float pairs - zero beyond the
// last row or feature
template <bool XH>
__device__ __forceinline__ void mmaLoad(const void* x, const unsigned int* w,
  unsigned int dtype, unsigned long long rowBytes, unsigned int rows,
  unsigned int nin, unsigned int nout, unsigned int r, unsigned int o,
  unsigned int k0, unsigned int xk, unsigned int lk, unsigned int* xw,
  unsigned int* ww)
{
  if (r >= rows)
  {
#pragma unroll
    for (unsigned int i = 0u; i < 8u; i++)
      xw[i] = 0u;
  }
  else if (XH)
  {
    const uint4* xh = reinterpret_cast<const uint4*>(x);
    unsigned long long xi = ((unsigned long long)r * nin + k0 + xk) >> 3;
    uint4 v0 = xh[xi];
    uint4 v1 = xh[xi + 1u];
    xw[0] = v0.x;
    xw[1] = v0.y;
    xw[2] = v0.z;
    xw[3] = v0.w;
    xw[4] = v1.x;
    xw[5] = v1.y;
    xw[6] = v1.z;
    xw[7] = v1.w;
  }
  else
  {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    unsigned long long xi = ((unsigned long long)r * nin + k0 + xk) >> 2;
#pragma unroll
    for (unsigned int i = 0u; i < 4u; i++)
    {
      float4 v = x4[xi + i];
      xw[2u * i] = halfPair(v.x, v.y);
      xw[2u * i + 1u] = halfPair(v.z, v.w);
    }
  }
  if (o < nout)
  {
    float wv[8];
    weights8(w, dtype, o * rowBytes, k0 + lk, wv);
#pragma unroll
    for (unsigned int i = 0u; i < 4u; i++)
      ww[i] = halfPair(wv[2u * i], wv[2u * i + 1u]);
  }
  else
#pragma unroll
    for (unsigned int i = 0u; i < 4u; i++)
      ww[i] = 0u;
}

template <bool XH>
__device__ __forceinline__ void gemmmmaBody(const unsigned int* w,
  const void* x, const float* bias, float* y, unsigned int rows,
  unsigned int nin, unsigned int nout, unsigned int dtype, unsigned int hasBias,
  unsigned int ksplit, unsigned int bx)
{
  __shared__ unsigned int xs[MM_ROWS * MM_STRIDE];
  __shared__ unsigned int ws[MM_FEAT * MM_STRIDE];
  unsigned int t = threadIdx.x;
  unsigned int lane = t & 31u;
  unsigned int warp = t >> 5;
  unsigned int g = lane >> 2;
  unsigned int q = lane & 3u;
  unsigned int r0 = blockIdx.y * MM_ROWS;
  unsigned int o0 = bx * MM_FEAT; // bx: the tile of features (grid x)
  unsigned int wr = (warp & 3u) * 32u;
  unsigned int wc = (warp >> 2) * 32u;
  unsigned long long rowBytes = rowBytesOf(dtype, nin);
  // split-K: the inputs kb0 .. ke - 1 for block z, its sums to the z-th
  // [rows, nout] of y (partial sums without the bias: splitsum adds them)
  unsigned int kb0 = 0u;
  unsigned int ke = nin;
  if (ksplit)
  {
    kb0 = blockIdx.z * ksplit;
    ke = min(nin, kb0 + ksplit);
    y += (unsigned long long)blockIdx.z * rows * nout;
  }
  // staging: activations of row t / 2, inputs 16 (t & 1) .. + 15; weights of
  // feature t / 4, inputs 8 (t & 3) .. + 7
  unsigned int xr = t >> 1;
  unsigned int xk = (t & 1u) * 16u;
  unsigned int ls = t >> 2;
  unsigned int lk = (t & 3u) * 8u;
  float acc[2][4][4];
#pragma unroll
  for (unsigned int i = 0u; i < 2u; i++)
#pragma unroll
    for (unsigned int j = 0u; j < 4u; j++)
#pragma unroll
      for (unsigned int k = 0u; k < 4u; k++)
        acc[i][j][k] = 0.0f;
  // the inputs of the first step; then those of the next one loaded while
  // the tensor cores add the current one (the loads of a step take about as
  // long as its products: without, each step waited for its own)
  unsigned int xw[8], ww[4];
  unsigned int r = r0 + xr;
  unsigned int o = o0 + ls;
  mmaLoad<XH>(x, w, dtype, rowBytes, rows, nin, nout, r, o, kb0, xk, lk, xw, ww);
  for (unsigned int k0 = kb0; k0 < ke; k0 += MM_K)
  {
    __syncthreads(); // the previous step has read xs / ws
#pragma unroll
    for (unsigned int i = 0u; i < 8u; i++)
      xs[xr * MM_STRIDE + (xk >> 1) + i] = xw[i];
#pragma unroll
    for (unsigned int i = 0u; i < 4u; i++)
      ws[ls * MM_STRIDE + (lk >> 1) + i] = ww[i];
    __syncthreads();
    if (k0 + MM_K < ke)
      mmaLoad<XH>(x, w, dtype, rowBytes, rows, nin, nout, r, o, k0 + MM_K, xk,
        lk, xw, ww);
#if __CUDA_ARCH__ >= 800
#pragma unroll
    for (unsigned int kb = 0u; kb < MM_K / 2u; kb += 8u) // 16 inputs a step
    {
      unsigned int a[2][4], b[4][2];
#pragma unroll
      for (unsigned int i = 0u; i < 2u; i++)
      {
        unsigned int ra = wr + 16u * i + g;
        a[i][0] = xs[ra * MM_STRIDE + kb + q];
        a[i][1] = xs[(ra + 8u) * MM_STRIDE + kb + q];
        a[i][2] = xs[ra * MM_STRIDE + kb + 4u + q];
        a[i][3] = xs[(ra + 8u) * MM_STRIDE + kb + 4u + q];
      }
#pragma unroll
      for (unsigned int j = 0u; j < 4u; j++)
      {
        b[j][0] = ws[(wc + 8u * j + g) * MM_STRIDE + kb + q];
        b[j][1] = ws[(wc + 8u * j + g) * MM_STRIDE + kb + 4u + q];
      }
#pragma unroll
      for (unsigned int i = 0u; i < 2u; i++)
#pragma unroll
        for (unsigned int j = 0u; j < 4u; j++)
          mma16x8x16(acc[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[j][0],
            b[j][1]);
    }
#else
#pragma unroll
    for (unsigned int kb = 0u; kb < MM_K / 2u; kb += 4u) // 8 inputs a step
    {
      unsigned int a[2][2], b[4];
#pragma unroll
      for (unsigned int i = 0u; i < 2u; i++)
      {
        unsigned int ra = wr + 16u * i + g;
        a[i][0] = xs[ra * MM_STRIDE + kb + q];
        a[i][1] = xs[(ra + 8u) * MM_STRIDE + kb + q];
      }
#pragma unroll
      for (unsigned int j = 0u; j < 4u; j++)
        b[j] = ws[(wc + 8u * j + g) * MM_STRIDE + kb + q];
#pragma unroll
      for (unsigned int i = 0u; i < 2u; i++)
#pragma unroll
        for (unsigned int j = 0u; j < 4u; j++)
          mma16x8x8(acc[i][j], a[i][0], a[i][1], b[j]);
    }
#endif
  }
#pragma unroll
  for (unsigned int i = 0u; i < 2u; i++)
#pragma unroll
    for (unsigned int h = 0u; h < 2u; h++)
    {
      unsigned int r = r0 + wr + 16u * i + 8u * h + g;
      if (r < rows)
#pragma unroll
        for (unsigned int j = 0u; j < 4u; j++)
#pragma unroll
          for (unsigned int c = 0u; c < 2u; c++)
          {
            unsigned int o = o0 + wc + 8u * j + 2u * q + c;
            if (o < nout)
            {
              float b = 0.0f;
              if (hasBias)
                b = bias[o];
              y[(unsigned long long)r * nout + o] = acc[i][j][2u * h + c] + b;
            }
          }
    }
}

// on activations in floats
extern "C" __global__ void __launch_bounds__(256) gemmmma(const unsigned int* w,
  const float* x, const float* bias, float* y, unsigned int rows,
  unsigned int nin, unsigned int nout, unsigned int dtype, unsigned int hasBias,
  unsigned int ksplit)
{
  gemmmmaBody<false>(w, x, bias, y, rows, nin, nout, dtype, hasBias, ksplit,
    blockIdx.x);
}

// on activations in half floats (tohalf): xh holds rows * nin of them
extern "C" __global__ void __launch_bounds__(256) gemmmmah(const unsigned int* w,
  const unsigned int* xh, const float* bias, float* y, unsigned int rows,
  unsigned int nin, unsigned int nout, unsigned int dtype, unsigned int hasBias,
  unsigned int ksplit)
{
  gemmmmaBody<true>(w, xh, bias, y, rows, nin, nout, dtype, hasBias, ksplit,
    blockIdx.x);
}

// gemmmmah of two or three products on the same activations in half floats
// side by side in one launch (queries, keys and values; gate and up): the
// tiles of features (grid x) of product 0 first, from cut1 on those of
// product 1, from cut2 on those of product 2 (cut2 past the grid: two
// products) - each block computes the tile of one product, its sums the
// same bits as gemmmmah of that product alone, never split (as the matrix
// products recorded side by side on Vulkan, backlog B31 P2 step 7: together
// they fill the GPU without split-K and without its sums)
extern "C" __global__ void __launch_bounds__(256) gemmmmag(
  const unsigned int* xh, unsigned int rows, unsigned int nin,
  const unsigned int* w0, const float* b0, float* y0, unsigned int nout0,
  unsigned int dtype0, unsigned int hasBias0,
  const unsigned int* w1, const float* b1, float* y1, unsigned int nout1,
  unsigned int dtype1, unsigned int hasBias1,
  const unsigned int* w2, const float* b2, float* y2, unsigned int nout2,
  unsigned int dtype2, unsigned int hasBias2,
  unsigned int cut1, unsigned int cut2)
{
  unsigned int bx = blockIdx.x;
  const unsigned int* w = w0;
  const float* b = b0;
  float* y = y0;
  unsigned int nout = nout0;
  unsigned int dtype = dtype0;
  unsigned int hasBias = hasBias0;
  if (bx >= cut2)
  {
    w = w2;
    b = b2;
    y = y2;
    nout = nout2;
    dtype = dtype2;
    hasBias = hasBias2;
    bx -= cut2;
  }
  else if (bx >= cut1)
  {
    w = w1;
    b = b1;
    y = y1;
    nout = nout1;
    dtype = dtype1;
    hasBias = hasBias1;
    bx -= cut1;
  }
  gemmmmaBody<true>(w, xh, b, y, rows, nin, nout, dtype, hasBias, 0u, bx);
}

// xh = x in half floats, rounded to nearest even as gemmmma rounds them: n8
// groups of 8 values (two 16-byte loads, one 16-byte store); the blocks loop
// over the groups - x and xh 16-byte aligned
extern "C" __global__ void tohalf(const float4* x, uint4* xh, unsigned int n8)
{
  unsigned int stride = gridDim.x * blockDim.x;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride)
  {
    float4 a = x[2ull * i];
    float4 b = x[2ull * i + 1u];
    xh[i] = make_uint4(halfPair(a.x, a.y), halfPair(a.z, a.w),
      halfPair(b.x, b.y), halfPair(b.z, b.w));
  }
}

// y[i] = part[i] + part[n + i] + ... + bias[i % nout]: the partial sums of a
// split-K gemmmma in a fixed order (the result does not depend on the
// blocks; tools/vk/splitsum.comp) - n = rows * nout values, splits partial
// sums one after another in part; the blocks loop over the values
extern "C" __global__ void splitsum(const float* part, const float* bias,
  float* y, unsigned int n, unsigned int nout, unsigned int splits,
  unsigned int hasBias)
{
  unsigned int stride = gridDim.x * blockDim.x;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
  {
    float s = part[i];
    for (unsigned int k = 1u; k < splits; k++)
      s += part[(unsigned long long)k * n + i];
    if (hasBias)
      s += bias[i % nout];
    y[i] = s;
  }
}
