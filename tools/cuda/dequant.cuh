// LandrixAI - CUDA: the dequantization the fast products share - included
// by linear.cu (linear, linear8, gemm8) and mma.cu (gemmmma): the weights
// of a row dequantized as InferRowToF32 (mormot.ai.infer.tensor), 8 at a
// time (weights8, the weights8 of tools/vk/linear8.comp)
// - dtype: 1 = F32, 2 = Q8_0, 3 = Q4_K, 4 = Q6_K, 5 = Q5_0, 6 = MXFP4,
//   7 = Q4_0, 8 = Q5_1 (TInferCudaBackend)
// - the weights read as 32-bit words: a weight buffer starts 4-aligned
// - every module that includes it has its own copy of KV_MXFP4

#ifndef LANDRIX_DEQUANT_CUH
#define LANDRIX_DEQUANT_CUH

// MXFP4 (slice D5d): 17 bytes per 32 values - e (E8M0), qs[16]; value j is
// kvalues[q] * 2^(e - 128) with q the low nibble of qs[j] below 16, the high
// one from 16: ggml's block_mxfp4 (kvalues_mxfp4, the E2M1 values doubled,
// and E8M0_TO_FP32_HALF) - every product exact in float
__constant__ float KV_MXFP4[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f,
  12.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

__device__ __forceinline__ float e8m0Half(unsigned int e)
{
  // 2^(e - 128): a subnormal for e 0 and 1
  return __int_as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23);
}

__device__ __forceinline__ uint2 bytes8(const unsigned int* w, unsigned long long a)
{
  unsigned int s = (unsigned int)(a & 3u) * 8u;
  unsigned long long i = a >> 2;
  unsigned int w0 = w[i];
  unsigned int w1 = w[i + 1u];
  if (s == 0u)
    return make_uint2(w0, w1);
  unsigned int w2 = w[i + 2u];
  return make_uint2((w0 >> s) | (w1 << (32u - s)), (w1 >> s) | (w2 << (32u - s)));
}

__device__ __forceinline__ unsigned int byteAt(const unsigned int* w, unsigned long long a)
{
  return (w[a >> 2] >> ((unsigned int)(a & 3u) * 8u)) & 255u;
}

__device__ __forceinline__ float halfBits(unsigned int h)
{
  float f;
  unsigned short hs = (unsigned short)h;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(hs));
  return f;
}

__device__ __forceinline__ float halfWord(const unsigned int* w, unsigned long long a)
{
  return halfBits(byteAt(w, a) | (byteAt(w, a + 1u) << 8));
}

// signed byte k (0..3) of v
__device__ __forceinline__ float s8(unsigned int v, unsigned int k)
{
  return float((int)(v << (24u - 8u * k)) >> 24);
}

// unsigned byte k (0..3) of v
__device__ __forceinline__ unsigned int u8(unsigned int v, unsigned int k)
{
  return (v >> (k * 8u)) & 255u;
}

// the bytes of one weight row
__device__ __forceinline__ unsigned long long rowBytesOf(unsigned int dtype,
  unsigned int nin)
{
  if (dtype == 1u)
    return nin * 4ull;
  if (dtype == 2u)
    return (nin >> 5) * 34ull;
  if (dtype == 3u)
    return (nin >> 8) * 144ull;
  if (dtype == 5u)
    return (nin >> 5) * 22ull;
  if (dtype == 6u)
    return (nin >> 5) * 17ull;
  if (dtype == 7u)
    return (nin >> 5) * 18ull;
  if (dtype == 8u)
    return (nin >> 5) * 24ull;
  return (nin >> 8) * 210ull;
}

// the 8 weights e .. e + 7 of the row that starts at byte rowBase (weights8
// of linear8.comp)
__device__ __forceinline__ void weights8(const unsigned int* w, unsigned int dtype,
  unsigned long long rowBase, unsigned int e, float* wv)
{
  if (dtype == 1u)
  {
    const float* f = reinterpret_cast<const float*>(w) + (rowBase >> 2) + e;
#pragma unroll
    for (unsigned int k = 0u; k < 8u; k++)
      wv[k] = f[k];
  }
  else if (dtype == 2u)
  {
    // Q8_0: 34 bytes per 32 values, value = d * qs[j]; 8 values in one block
    unsigned long long base = rowBase + (e >> 5) * 34ull;
    float d = halfWord(w, base);
    uint2 q = bytes8(w, base + 2u + (e & 31u));
#pragma unroll
    for (unsigned int k = 0u; k < 4u; k++)
    {
      wv[k] = d * s8(q.x, k);
      wv[k + 4u] = d * s8(q.y, k);
    }
  }
  else if (dtype == 3u)
  {
    // Q4_K: 144 bytes per 256 values (InferScaleMinK4, DequantQ4K); the 8
    // values lie in sub-block j
    // - a row is a whole number of 144-byte blocks and starts 4-aligned (as
    //   an expert at ids * stride, stride a multiple of 4), so the block is
    //   read as words: d and dmin in word 0, the 12 scale bytes in words 1..3,
    //   the nibbles from word 4 - one 64-bit address per block (backlog B19)
    const unsigned int* blk = w + ((rowBase + (e >> 8) * 144ull) >> 2);
    unsigned int k8 = e & 255u;
    unsigned int j = k8 >> 5;
    unsigned int h0 = blk[0];
    // byte j & 3 of the scale words: bytes 4 + (j & 3), 8 + (j & 3) and
    // 12 + (j & 3) of the block
    unsigned int s1 = u8(blk[1], j & 3u);
    unsigned int s2 = u8(blk[2], j & 3u);
    unsigned int sc, m;
    if (j < 4u)
    {
      sc = s1 & 63u;
      m = s2 & 63u;
    }
    else
    {
      unsigned int s3 = u8(blk[3], j & 3u);
      sc = (s3 & 15u) | ((s1 >> 6) << 4);
      m = (s3 >> 4) | ((s2 >> 6) << 4);
    }
    float d1 = halfBits(h0 & 65535u) * float(sc);
    float m1 = halfBits(h0 >> 16) * float(m);
    // (16 + 32 * (j / 2) + (k8 & 31)) / 4: k8 & 31 a multiple of 8
    const unsigned int* qw = blk + 4u + 8u * (j >> 1) + ((k8 & 31u) >> 2);
    unsigned int q0 = qw[0];
    unsigned int q1 = qw[1];
    unsigned int sh = (j & 1u) * 4u;
#pragma unroll
    for (unsigned int k = 0u; k < 4u; k++)
    {
      wv[k] = d1 * float((u8(q0, k) >> sh) & 15u) - m1;
      wv[k + 4u] = d1 * float((u8(q1, k) >> sh) & 15u) - m1;
    }
  }
  else if (dtype == 6u)
  {
    // MXFP4: 17 bytes per 32 values, 8 values in one block: 8 bytes of qs
    unsigned long long base = rowBase + (e >> 5) * 17ull;
    unsigned int j = e & 31u;
    float d = e8m0Half(byteAt(w, base));
    uint2 q = bytes8(w, base + 1u + (j & 15u));
    unsigned int sh = j >= 16u ? 4u : 0u;
#pragma unroll
    for (unsigned int k = 0u; k < 4u; k++)
    {
      wv[k] = d * KV_MXFP4[(u8(q.x, k) >> sh) & 15u];
      wv[k + 4u] = d * KV_MXFP4[(u8(q.y, k) >> sh) & 15u];
    }
  }
  else if (dtype == 5u)
  {
    // Q5_0: 22 bytes per 32 values - d, qh[4], qs[16]; value = d * (q - 16)
    // with the low 4 bits of value j in qs[j & 15] (low nibble below 16,
    // high from 16) and its fifth bit bit j of qh; 8 values in one block -
    // the 8 fifth bits are one byte of qh (as linear8.comp, where the
    // Adreno X1-85 driver got the whole qh word shifted by j wrong)
    unsigned long long base = rowBase + (e >> 5) * 22ull;
    unsigned int j = e & 31u;
    float d = halfWord(w, base);
    unsigned int hb = byteAt(w, base + 2u + (j >> 3));
    uint2 q = bytes8(w, base + 6u + (j & 15u));
    unsigned int sh = j >= 16u ? 4u : 0u;
#pragma unroll
    for (unsigned int k = 0u; k < 4u; k++)
    {
      wv[k] = d * float(int(((u8(q.x, k) >> sh) & 15u) | (((hb >> k) & 1u) << 4)) - 16);
      wv[k + 4u] = d * float(int(((u8(q.y, k) >> sh) & 15u) |
        (((hb >> (k + 4u)) & 1u) << 4)) - 16);
    }
  }
  else if (dtype == 7u)
  {
    // Q4_0: 18 bytes per 32 values - d, qs[16]; value = d * (q - 8), the low
    // nibble of qs[j & 15] below 16, the high one from 16; a block starts at
    // an even byte (bytes8 takes any alignment)
    unsigned long long base = rowBase + (e >> 5) * 18ull;
    unsigned int j = e & 31u;
    float d = halfWord(w, base);
    uint2 q = bytes8(w, base + 2u + (j & 15u));
    unsigned int sh = j >= 16u ? 4u : 0u;
#pragma unroll
    for (unsigned int k = 0u; k < 4u; k++)
    {
      wv[k] = d * float(int((u8(q.x, k) >> sh) & 15u) - 8);
      wv[k + 4u] = d * float(int((u8(q.y, k) >> sh) & 15u) - 8);
    }
  }
  else if (dtype == 8u)
  {
    // Q5_1: 24 bytes per 32 values - d, m, qh[4], qs[16]; value = d * q + m,
    // q packed as in Q5_0 (the 8 fifth bits one byte of qh)
    unsigned long long base = rowBase + (e >> 5) * 24ull;
    unsigned int j = e & 31u;
    float d = halfWord(w, base);
    float m = halfWord(w, base + 2u);
    unsigned int hb = byteAt(w, base + 4u + (j >> 3));
    uint2 q = bytes8(w, base + 8u + (j & 15u));
    unsigned int sh = j >= 16u ? 4u : 0u;
#pragma unroll
    for (unsigned int k = 0u; k < 4u; k++)
    {
      wv[k] = d * float(((u8(q.x, k) >> sh) & 15u) | (((hb >> k) & 1u) << 4)) + m;
      wv[k + 4u] = d * float(((u8(q.y, k) >> sh) & 15u) |
        (((hb >> (k + 4u)) & 1u) << 4)) + m;
    }
  }
  else
  {
    // Q6_K: 210 bytes per 256 values - ql[128], qh[64], scales[16], d
    // (Q6KValue); the 8 values share one scale (a group of 16)
    unsigned long long base = rowBase + (e >> 8) * 210ull;
    unsigned int k8 = e & 255u;
    unsigned int n = k8 >> 7;
    unsigned int ii = k8 & 127u;
    unsigned int l = ii & 31u;
    unsigned int quarter = ii >> 5;
    uint2 ql = bytes8(w, base + 64u * n + l + ((quarter & 1u) != 0u ? 32u : 0u));
    uint2 qh = bytes8(w, base + 128u + 32u * n + l);
    unsigned int lsh = quarter >= 2u ? 4u : 0u;
    unsigned int hsh = 2u * quarter;
    float t = halfWord(w, base + 208u) *
      float((int)(byteAt(w, base + 192u + (k8 >> 4)) << 24) >> 24);
#pragma unroll
    for (unsigned int k = 0u; k < 4u; k++)
    {
      int a = int(((u8(ql.x, k) >> lsh) & 15u) | (((u8(qh.x, k) >> hsh) & 3u) << 4)) - 32;
      int b = int(((u8(ql.y, k) >> lsh) & 15u) | (((u8(qh.y, k) >> hsh) & 3u) << 4)) - 32;
      wv[k] = t * float(a);
      wv[k + 4u] = t * float(b);
    }
  }
}

#endif
