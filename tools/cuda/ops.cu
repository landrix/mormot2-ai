// LandrixAI - CUDA: the operations of a Qwen3 layer besides Linear (backlog B3,
// slice C3) - the CUDA forms of tools/vk/rmsnorm.comp, addnorm.comp,
// qkrope.comp, swiglu.comp, attention.comp and attnmerge.comp (slice C5)
// - float arithmetic as the Vulkan shaders: the logits match the CPU within a
//   tolerance, not in bits
// - every block reducing over a row has 128 threads (four warps), but rmsnorm
//   and addnorm: any multiple of 32, TQwen3Cuda starts 1024 (backlog B20)
// - fill0, gatherrows and scatteradd: a mixture of experts (phase D, D3)
// - qkrope16 and attention16: the same with the KV cache in half floats
//   (TQwen3Cuda.KvF16), converted by cvt (no cuda_fp16.h needed)
// - attnmma (backlog B31 P3): attention16 for a prompt on the tensor cores,
//   the CUDA form of tools/vk/flashcm.comp
// - Gemma 4 (phase D, slice D6e1): heads of up to 512 values (qkrope, and
//   attention512 / attention512_16), the value norm (qkrope with vnorm), a
//   scale of the attention scores of its own, geglu, scale (the layer
//   scalar) and the expert scales in route

#define BLOCK 128u

// a half float (its 16 bits) from a float, rounded to nearest even, and back
__device__ __forceinline__ unsigned short toHalf(float f)
{
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}

__device__ __forceinline__ float fromHalf(unsigned short h)
{
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

// the cache entries of either type: float or half float (unsigned short)
__device__ __forceinline__ void store(float* c, unsigned long long i, float v)
{
  c[i] = v;
}

__device__ __forceinline__ void store(unsigned short* c, unsigned long long i,
  float v)
{
  c[i] = toHalf(v);
}

__device__ __forceinline__ float load(const float* c, unsigned long long i)
{
  return c[i];
}

__device__ __forceinline__ float load(const unsigned short* c,
  unsigned long long i)
{
  return fromHalf(c[i]);
}

// the 4 keys from index 4 i on, i.e. key slot i (16 bytes, or 8 for half
// floats)
__device__ __forceinline__ float4 load4(const float* c, unsigned long long i)
{
  return reinterpret_cast<const float4*>(c)[i];
}

__device__ __forceinline__ float4 load4(const unsigned short* c,
  unsigned long long i)
{
  uint2 u = reinterpret_cast<const uint2*>(c)[i];
  return make_float4(fromHalf((unsigned short)(u.x & 0xffffu)),
    fromHalf((unsigned short)(u.x >> 16)), fromHalf((unsigned short)(u.y & 0xffffu)),
    fromHalf((unsigned short)(u.y >> 16)));
}

// the sum of v over the block (all 128 threads call it; the result in all)
__device__ float blockSum(float v, float* shared4)
{
  for (unsigned int off = 16u; off > 0u; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  __syncthreads(); // shared4 may still be read from a previous call
  if ((threadIdx.x & 31u) == 0u)
    shared4[threadIdx.x >> 5] = v;
  __syncthreads();
  return shared4[0] + shared4[1] + shared4[2] + shared4[3];
}

// the sum of v over a block of any multiple of 32 threads up to 1024 (the row
// norms, backlog B20); with 128 the very sums of blockSum
__device__ float blockSumN(float v, float* shared32)
{
  for (unsigned int off = 16u; off > 0u; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  __syncthreads(); // shared32 may still be read from a previous call
  if ((threadIdx.x & 31u) == 0u)
    shared32[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = shared32[0];
  for (unsigned int i = 1u; i < (blockDim.x >> 5); i++)
    s += shared32[i];
  return s;
}

// the maximum of v over the block
__device__ float blockMax(float v, float* shared4)
{
  for (unsigned int off = 16u; off > 0u; off >>= 1)
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
  __syncthreads();
  if ((threadIdx.x & 31u) == 0u)
    shared4[threadIdx.x >> 5] = v;
  __syncthreads();
  return fmaxf(fmaxf(shared4[0], shared4[1]), fmaxf(shared4[2], shared4[3]));
}

// y[r] = w * x[r] / sqrt(mean(x[r]^2) + eps), one block per row; y may be x
// - any block of a multiple of 32 threads: TQwen3Cuda starts 1024 (backlog
//   B20: a decode step norms one row, so one block waits out the latency of
//   its loads - the more threads, the fewer loads each one makes in turn)
extern "C" __global__ void rmsnorm(const float* x, const float* w, float* y,
  unsigned int cols, float eps)
{
  __shared__ float part[32];
  unsigned long long base = (unsigned long long)blockIdx.x * cols;
  float s = 0.0f;
  for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x)
  {
    float a = x[base + c];
    s += a * a;
  }
  float inv = rsqrtf(blockSumN(s, part) / float(cols) + eps);
  for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x)
    y[base + c] = w[c] * (x[base + c] * inv);
}

// x[r] += t[r], then y[r] = w * x[r] / rms(x[r]): the residual and the next
// norm in one launch, one block per row (any multiple of 32 threads, as
// rmsnorm); the four buffers never overlap (__restrict__)
extern "C" __global__ void addnorm(float* __restrict__ x, const float* __restrict__ t,
  const float* __restrict__ w, float* __restrict__ y, unsigned int cols, float eps)
{
  __shared__ float part[32];
  unsigned long long base = (unsigned long long)blockIdx.x * cols;
  float s = 0.0f;
  for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x)
  {
    float a = x[base + c] + t[base + c];
    x[base + c] = a;
    s += a * a;
  }
  float inv = rsqrtf(blockSumN(s, part) / float(cols) + eps);
  for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x)
    y[base + c] = w[c] * (x[base + c] * inv);
}

// g = silu(g) * u over n values; with limit > 0 the clamped SwiGLU of gpt-oss
// (slice D5d): (clamp(u, -limit, limit) + 1) * g * sigmoid(alpha * g), g
// clamped from above - the steps of TInferCpuBackend.SwiGlu
extern "C" __global__ void swiglu(float* g, const float* u, unsigned int n,
  float alpha, float limit)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    float a = g[i];
    if (limit > 0.0f)
    {
      float b = u[i];
      // by comparison, as the CPU: a NaN stays a NaN (fminf would drop it)
      if (a > limit)
        a = limit;
      if (b > limit)
        b = limit;
      else if (b < -limit)
        b = -limit;
      float sg = 1.0f / (1.0f + expf(-(a * alpha)));
      g[i] = (b + 1.0f) * (a * sg);
    }
    else
      g[i] = (a / (1.0f + expf(-a))) * u[i];
  }
}

// g = gelu_tanh(g) * u over n values (GeGLU of Gemma, slice D6e1): the
// steps of TInferCpuBackend.GeluTanhGlu in float
extern "C" __global__ void geglu(float* g, const float* u, unsigned int n)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    float a = g[i];
    float t = tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a));
    g[i] = (0.5f * a * (1.0f + t)) * u[i];
  }
}

// the per-layer inputs of Gemma 4 E2B/E4B (slice 8b; TDecoderModel.
// PerLayerInputs of every layer in one launch): per layer l (grid x) and
// token r (grid y), a block of 128 over P values:
//   a = proj[r, l * P + c] * pscale
//   ple[l, r, c] = (w[c] * (a / sqrt(mean(a^2) + eps)) + ple[l, r, c]) * iscale
// ple holds the table rows (times sqrt(P)) layer by layer on entry, the
// inputs on exit; each value is read and written by its own thread
extern "C" __global__ void pleinputs(const float* proj, const float* w,
  float* ple, unsigned int rows, unsigned int layers, unsigned int p, float eps,
  float pscale, float iscale)
{
  __shared__ float part[4];
  unsigned int l = blockIdx.x;
  unsigned int r = blockIdx.y;
  unsigned long long src = ((unsigned long long)r * layers + l) * p;
  unsigned long long dst = ((unsigned long long)l * rows + r) * p;
  float s = 0.0f;
  for (unsigned int c = threadIdx.x; c < p; c += BLOCK)
  {
    float a = proj[src + c] * pscale;
    s += a * a;
  }
  float inv = rsqrtf(blockSum(s, part) / float(p) + eps);
  for (unsigned int c = threadIdx.x; c < p; c += BLOCK)
  {
    float a = proj[src + c] * pscale;
    ple[dst + c] = (w[c] * (a * inv) + ple[dst + c]) * iscale;
  }
}

// x[i] *= s over n values (the layer scalar of Gemma 4, slice D6e1)
extern "C" __global__ void scale(float* x, unsigned int n, float s)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] = x[i] * s;
}

// per token row (grid y) and head (grid x: the heads, then the KV heads):
// RMSNorm of q (qn) or k (kn) when norm is set (Qwen3; Qwen2 has none: qn
// and kn are not read), rotary positions unless rope is 0 (a NoPE layer,
// backlog D4b) (cs: the cos of every row, then the
// sin), q in place, k and v stored into the cache at past + row
// - rot: the first rot values of a head rotate (rotate_half within them, cs
//   holds rot / 2 per row), the others pass (Qwen3.5, slice D7e1); 0: all
// - vnorm (Gemma 4, slice D6e1): v stored as an RMSNorm without weight of
//   each KV head; v may be k (K=V: the raw keys, which are only read)
// - headDim <= 512, even; T: the type of the cache (float or half float)
template <typename T>
__device__ __forceinline__ void qkropeT(float* q, const float* k,
  const float* v, const float* qn, const float* kn, const float* cs, T* kc,
  T* vc, unsigned int rows, unsigned int heads, unsigned int kvHeads,
  unsigned int headDim, unsigned int past, float eps, unsigned int norm,
  unsigned int rope, unsigned int rot, unsigned int vnorm)
{
  __shared__ float part[4];
  __shared__ float normed[512];
  unsigned int t = threadIdx.x;
  unsigned int r = blockIdx.y;
  unsigned int hh = blockIdx.x;
  unsigned int d = headDim;
  unsigned int half = (rot == 0u ? d : rot) >> 1;
  bool isQ = hh < heads;
  unsigned int h = isQ ? hh : hh - heads;
  unsigned long long src = isQ ? ((unsigned long long)r * heads + h) * d
                               : ((unsigned long long)r * kvHeads + h) * d;
  float s = 0.0f;
  for (unsigned int c = t; c < d; c += BLOCK)
  {
    float a = isQ ? q[src + c] : k[src + c];
    s += a * a;
  }
  float inv = rsqrtf(blockSum(s, part) / float(d) + eps);
  for (unsigned int c = t; c < d; c += BLOCK)
  {
    float a = isQ ? q[src + c] : k[src + c];
    normed[c] = norm ? (isQ ? qn[c] : kn[c]) * (a * inv) : a;
  }
  __syncthreads();
  unsigned long long cbase = (unsigned long long)r * half;
  unsigned long long sbase = (unsigned long long)rows * half + cbase;
  unsigned long long kvw = (unsigned long long)kvHeads * d;
  unsigned long long dst = (past + (unsigned long long)r) * kvw + (unsigned long long)h * d;
  for (unsigned int i = t; i < half; i += BLOCK)
  {
    float a = normed[i];
    float b = normed[i + half];
    float x0 = a;
    float x1 = b;
    if (rope)
    {
      float c = cs[cbase + i];
      float sn = cs[sbase + i];
      x0 = a * c - b * sn;
      x1 = b * c + a * sn;
    }
    if (isQ)
    {
      q[src + i] = x0;
      q[src + i + half] = x1;
    }
    else
    {
      store(kc, dst + i, x0);
      store(kc, dst + i + half, x1);
    }
  }
  // beyond the rotated share: as normed
  for (unsigned int c = 2u * half + t; c < d; c += BLOCK)
    if (isQ)
      q[src + c] = normed[c];
    else
      store(kc, dst + c, normed[c]);
  if (!isQ)
  {
    // the value norm: the sum of squares of the head of v (a block of a KV
    // head: every thread of it takes part in blockSum)
    float vinv = 1.0f;
    if (vnorm)
    {
      float sv = 0.0f;
      for (unsigned int c = t; c < d; c += BLOCK)
      {
        float a = v[src + c];
        sv += a * a;
      }
      vinv = rsqrtf(blockSum(sv, part) / float(d) + eps);
    }
    for (unsigned int c = t; c < d; c += BLOCK)
      store(vc, dst + c, vnorm ? v[src + c] * vinv : v[src + c]);
  }
}

extern "C" __global__ void qkrope(float* q, const float* k, const float* v,
  const float* qn, const float* kn, const float* cs, float* kc, float* vc,
  unsigned int rows, unsigned int heads, unsigned int kvHeads,
  unsigned int headDim, unsigned int past, float eps, unsigned int norm,
  unsigned int rope, unsigned int rot, unsigned int vnorm)
{
  qkropeT(q, k, v, qn, kn, cs, kc, vc, rows, heads, kvHeads, headDim, past,
    eps, norm, rope, rot, vnorm);
}

extern "C" __global__ void qkrope16(float* q, const float* k, const float* v,
  const float* qn, const float* kn, const float* cs, unsigned short* kc,
  unsigned short* vc, unsigned int rows, unsigned int heads,
  unsigned int kvHeads, unsigned int headDim, unsigned int past, float eps,
  unsigned int norm, unsigned int rope, unsigned int rot, unsigned int vnorm)
{
  qkropeT(q, k, v, qn, kn, cs, kc, vc, rows, heads, kvHeads, headDim, past,
    eps, norm, rope, rot, vnorm);
}

// causal attention with grouped-query heads - the CUDA form of
// tools/vk/attention.comp (slice C5)
// - y[r, h] = softmax(q[r, h] . keys[0 .. past + r] / sqrt(d)) . values, the
//   keys and values of the KV head h / (heads / kvHeads), rows at kvWidth
// - one block of 128 per (head block: grid x, row block: grid y, split: grid
//   z); a block holds up to MAXQ queries - headBlock heads of one KV head times
//   rowBlock rows - so every key and value read serves all of them; the keys
//   go by in tiles of 128, their scores stay in shared memory and the softmax
//   is kept online (running maximum, sums rescaled)
// - the keys of a row are cut into splits ranges (flash-decoding), so a single
//   decoded token still fills the device; splits = 1: y is written normalized;
//   splits > 1: each range writes its unnormalized sums, its maximum and its
//   sum of exponentials to part[] ([heads, rows, splits, headDim + 2]), and
//   attnmerge combines them into y
// - headDim a multiple of 4 and at most 128 * NV (the queries kept as float4,
//   each thread owns the output dimensions t, t + 128 .. t + 128 (NV - 1)):
//   attention and attention16 up to 256, attention512 and attention512_16 up
//   to 512 (Gemma 4, slice D6e1); keys 16-byte aligned (8 for half floats);
//   T: the type of the cache
// - scale: the factor of the scores, 0 for 1 / sqrt(headDim) (Gemma 4: 1)
// - window > 0 (backlog D4b): row r sees only the keys past + r - window + 1 ..
//   past + r; the cache holds every row, the ranges start at the window
// - a block sums the values of all keys lo .. hi of its queries, those
//   outside a query's range with a weight of 0 - and 0 times a NaN or infinite
//   value is NaN: a layer with a window therefore runs one row per block
//   (TQwen3Cuda), where every query shares one range; at the causal edge of
//   a prompt chunk the earlier rows of a group still sum the later rows'
//   values with a weight of 0, as since slice C5
// - sinks (gpt-oss, slice D5d): [heads] logits that join the denominator of
//   the softmax without a value - added once, here when splits is 1, else
//   by attnmerge, and part of the maximum as on the CPU; 0 for none - a
//   sink more than about 103 above every score leaves the keys a share below
//   the smallest float: 0, as the weights of the fast CPU backend (single)
#define MAXQ 8
#define NEG -3.402823466e38f

template <typename T, unsigned int NV>
__device__ __forceinline__ void attentionT(const float* q, const T* keys,
  const T* vals, float* y, float* part, unsigned int rows,
  unsigned int heads, unsigned int headDim, unsigned int kvHeads,
  unsigned int past, unsigned int splits, unsigned int headBlock,
  unsigned int rowBlock, unsigned int window, const float* sinks, float scale)
{
  __shared__ float4 qs[MAXQ * 32 * NV]; // the queries
  __shared__ float ps[MAXQ * 128];   // the scores, then the weights of a tile
  __shared__ float red[MAXQ * 128];  // the maximum of a tile
  unsigned int t = threadIdx.x;
  unsigned int hb = headBlock;
  unsigned int h0 = blockIdx.x * hb;
  unsigned int r0 = blockIdx.y * rowBlock;
  unsigned int s = blockIdx.z;
  unsigned int d = headDim;
  unsigned int d4 = d >> 2;
  unsigned long long kvw = (unsigned long long)kvHeads * d;
  unsigned long long qw = (unsigned long long)heads * d;
  unsigned int g = h0 / (heads / kvHeads);
  // query i: head h0 + i % hb, row r0 + i / hb
  unsigned int nq = hb * min(rowBlock, rows - r0);
  if (scale == 0.0f)
    scale = rsqrtf(float(d));
  for (unsigned int i = t; i < nq * d4; i += BLOCK)
  {
    unsigned int qi = i / d4;
    unsigned int k = i - qi * d4;
    unsigned long long qb = (r0 + qi / hb) * qw + (h0 + qi % hb) * d + 4u * k;
    qs[qi * 32u * NV + k] = make_float4(q[qb], q[qb + 1u], q[qb + 2u], q[qb + 3u]);
  }
  // the keys j0 .. j1 - 1 of each query in this split (empty for a late
  // split of an early row); both grow with the row, the block reads lo .. hi
  unsigned int j0[MAXQ], j1[MAXQ];
  unsigned int lo = 0xffffffffu;
  unsigned int hi = 0u;
#pragma unroll
  for (unsigned int i = 0u; i < MAXQ; i++)
  {
    j0[i] = 0u;
    j1[i] = 0u;
    if (i < nq)
    {
      unsigned int total = past + r0 + i / hb + 1u;
      // a sliding window: the keys before the last window ones are not read
      unsigned int first = (window != 0u) && (total > window) ? total - window : 0u;
      unsigned int chunk = (total - first + splits - 1u) / splits;
      j0[i] = min(total, first + s * chunk);
      j1[i] = min(total, j0[i] + chunk);
      lo = min(lo, j0[i]);
      hi = max(hi, j1[i]);
    }
  }
  __syncthreads();
  float m[MAXQ], l[MAXQ], acc[MAXQ][NV];
#pragma unroll
  for (unsigned int i = 0u; i < MAXQ; i++)
  {
    m[i] = NEG;
    l[i] = 0.0f;
#pragma unroll
    for (unsigned int c = 0u; c < NV; c++)
      acc[i][c] = 0.0f;
  }
  unsigned long long vk = (unsigned long long)g * d + t;
  for (unsigned int base = lo; base < hi; base += BLOCK)
  {
    // the scores of key base + t
    unsigned int j = base + t;
    float sv[MAXQ];
#pragma unroll
    for (unsigned int i = 0u; i < MAXQ; i++)
      sv[i] = 0.0f;
    if (j < hi)
    {
      unsigned long long kp = (j * kvw + (unsigned long long)g * d) >> 2;
#pragma unroll 8
      for (unsigned int k = 0u; k < d4; k++)
      {
        float4 kv = load4(keys, kp + k);
#pragma unroll
        for (unsigned int i = 0u; i < MAXQ; i++)
          if (i < nq)
          {
            float4 qv = qs[i * 32u * NV + k];
            sv[i] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
          }
      }
    }
#pragma unroll
    for (unsigned int i = 0u; i < MAXQ; i++)
    {
      float v = NEG;
      if ((i < nq) && (j >= j0[i]) && (j < j1[i]))
        v = sv[i] * scale;
      ps[i * 128u + t] = v;
      red[i * 128u + t] = v;
    }
    __syncthreads();
    for (unsigned int w = 64u; w > 0u; w >>= 1)
    {
      if (t < w)
#pragma unroll
        for (unsigned int i = 0u; i < MAXQ; i++)
          red[i * 128u + t] = fmaxf(red[i * 128u + t], red[i * 128u + t + w]);
      __syncthreads();
    }
    // the new maxima: the sums so far rescaled, the weights of this tile
#pragma unroll
    for (unsigned int i = 0u; i < MAXQ; i++)
    {
      float mn = fmaxf(m[i], red[i * 128u]);
      float f = expf(m[i] - mn);
#pragma unroll
      for (unsigned int c = 0u; c < NV; c++)
        acc[i][c] *= f;
      l[i] *= f;
      m[i] = mn;
      float e = 0.0f;
      if ((i < nq) && (j >= j0[i]) && (j < j1[i]))
        e = expf(ps[i * 128u + t] - mn);
      ps[i * 128u + t] = e;
    }
    __syncthreads();
    // the weighted values of this tile
    unsigned int n = min(BLOCK, hi - base);
#pragma unroll 8
    for (unsigned int jj = 0u; jj < n; jj++)
    {
      unsigned long long vb = (base + jj) * kvw + vk;
      float vv[NV];
#pragma unroll
      for (unsigned int c = 0u; c < NV; c++)
      {
        vv[c] = 0.0f;
        if (t + 128u * c < d)
          vv[c] = load(vals, vb + 128u * c);
      }
#pragma unroll
      for (unsigned int i = 0u; i < MAXQ; i++)
      {
        float w = ps[i * 128u + jj];
        l[i] += w;
#pragma unroll
        for (unsigned int c = 0u; c < NV; c++)
          acc[i][c] += w * vv[c];
      }
    }
    __syncthreads(); // ps and red are refilled by the next tile
  }
#pragma unroll
  for (unsigned int i = 0u; i < MAXQ; i++)
    if (i < nq)
    {
      unsigned int h = h0 + i % hb;
      unsigned int r = r0 + i / hb;
      if (splits == 1u)
      {
        unsigned long long yb = r * qw + (unsigned long long)h * d + t;
        // the sink joins the maximum, as on the CPU: a sink far above every
        // score would overflow exp(sink - m)
        float f = 1.0f;
        float den = l[i];
        if (sinks != 0)
        {
          float mm = fmaxf(m[i], sinks[h]);
          f = expf(m[i] - mm);
          den = l[i] * f + expf(sinks[h] - mm); // a share without a value
        }
#pragma unroll
        for (unsigned int c = 0u; c < NV; c++)
          if (t + 128u * c < d)
            y[yb + 128u * c] = acc[i][c] * f / den;
      }
      else
      {
        unsigned long long pb = (((unsigned long long)h * rows + r) * splits + s) * (d + 2u);
#pragma unroll
        for (unsigned int c = 0u; c < NV; c++)
          if (t + 128u * c < d)
            part[pb + t + 128u * c] = acc[i][c];
        if (t == 0u)
        {
          part[pb + d] = m[i];
          part[pb + d + 1u] = l[i];
        }
      }
    }
}

extern "C" __global__ void attention(const float* q, const float* keys,
  const float* vals, float* y, float* part, unsigned int rows,
  unsigned int heads, unsigned int headDim, unsigned int kvHeads,
  unsigned int past, unsigned int splits, unsigned int headBlock,
  unsigned int rowBlock, unsigned int window, const float* sinks, float scale)
{
  attentionT<float, 2u>(q, keys, vals, y, part, rows, heads, headDim, kvHeads,
    past, splits, headBlock, rowBlock, window, sinks, scale);
}

extern "C" __global__ void attention16(const float* q,
  const unsigned short* keys, const unsigned short* vals, float* y,
  float* part, unsigned int rows, unsigned int heads, unsigned int headDim,
  unsigned int kvHeads, unsigned int past, unsigned int splits,
  unsigned int headBlock, unsigned int rowBlock, unsigned int window,
  const float* sinks, float scale)
{
  attentionT<unsigned short, 2u>(q, keys, vals, y, part, rows, heads, headDim,
    kvHeads, past, splits, headBlock, rowBlock, window, sinks, scale);
}

extern "C" __global__ void attention512(const float* q, const float* keys,
  const float* vals, float* y, float* part, unsigned int rows,
  unsigned int heads, unsigned int headDim, unsigned int kvHeads,
  unsigned int past, unsigned int splits, unsigned int headBlock,
  unsigned int rowBlock, unsigned int window, const float* sinks, float scale)
{
  attentionT<float, 4u>(q, keys, vals, y, part, rows, heads, headDim, kvHeads,
    past, splits, headBlock, rowBlock, window, sinks, scale);
}

extern "C" __global__ void attention512_16(const float* q,
  const unsigned short* keys, const unsigned short* vals, float* y,
  float* part, unsigned int rows, unsigned int heads, unsigned int headDim,
  unsigned int kvHeads, unsigned int past, unsigned int splits,
  unsigned int headBlock, unsigned int rowBlock, unsigned int window,
  const float* sinks, float scale)
{
  attentionT<unsigned short, 4u>(q, keys, vals, y, part, rows, heads, headDim,
    kvHeads, past, splits, headBlock, rowBlock, window, sinks, scale);
}

// causal attention for many token rows (prefill) on the tensor cores - the
// CUDA form of tools/vk/flashcm.comp (backlog B31 P3), with the parameters and
// the output of attention16 (y, or the part[] ranges of attnmerge)
// - a block of AM_WARPS warps holds AM_QN = 16 AM_WARPS queries - headBlock
//   heads of one KV head times rowBlock rows; warp w the queries 16 w ..
//   16 w + 15, as the A fragments of mma.sync m16n8k8 (f16 x f16 -> f32:
//   the shape compute_75 has), scaled before the conversion to half floats
//   and clipped at the largest half float (65504, an infinite value too,
//   for which attention16 can give NaN; NaN stays NaN)
// - per tile of AM_KT keys: the keys (half-float pairs, a row per key) and the
//   values (transposed: a row per dimension) of the cache in shared memory;
//   the scores S = Q K^T on the tensor cores in registers, the online softmax
//   there too (the four lanes of a fragment row share it by shuffles), the
//   weights rounded to half floats and taken as the A fragments of P V (the
//   accumulator rows of S are the rows of P); their sum is taken over the
//   rounded weights, in floats
// - a warp skips the products of a tile none of its queries sees (the causal
//   rows of the first tiles): their weights would all be 0
// - the queries of a block share the tiles of values: a query multiplies the
//   values of later rows by a weight of 0, so a value infinite in the cache
//   (beyond 65504) makes NaN in more rows than with attention16's blocks of
//   8 queries (as flashcm.comp); the rows beyond the block's keys are staged
//   as zeros
// - headDim a multiple of 8 up to AM_DM; keys and values 16-byte aligned; a
//   cache of half floats; scale 0 for 1 / sqrt(headDim); no sliding window
//   (TQwen3Cuda runs those layers through attention16, one row per block);
//   splits and sinks as attention16
#define AM_WARPS 4u
#define AM_THREADS (32u * AM_WARPS)
#define AM_QN (16u * AM_WARPS)
#ifndef AM_KT
#define AM_KT 32u
#endif
#define AM_DM 128u
// words per key row (half-float pairs, 16-byte aligned rows), half floats per
// dimension row of the values: strides that put the eight rows a fragment
// load reads in different banks; the key columns of the values of
// dimensions 8 c .. 8 c + 7 are permuted by an exclusive or with 2 c (pairs
// stay pairs): the 16 blocks of dimensions a warp stores at once (headDim
// 128) would otherwise all fall into one bank (rows 8 AM_VS / 2 = 160 words
// apart), now into 16
#define AM_KS (AM_DM / 2u + 4u)
#define AM_VS (AM_KT + 8u)
// the permuted key column jj ^ 2 c (c < 16) stays below AM_KT
static_assert(AM_KT >= 32u && (AM_KT & (AM_KT - 1u)) == 0u,
  "attnmma: AM_KT a power of 2 of at least 32");

// two floats as a half-float pair, a in the low half; c += a * b on the
// tensor cores, one warp (m16n8k8): lane g * 4 + q holds a0 = row g, a1 = row
// g + 8 (inputs 2q, 2q + 1 each), b0 = column g (inputs 2q, 2q + 1), c0 c1 =
// row g, c2 c3 = row g + 8 (columns 2q, 2q + 1) - as in tools/cuda/linear.cu
__device__ __forceinline__ unsigned int halfPair(float a, float b)
{
  unsigned int r;
  asm("{\n .reg .f16 lo, hi;\n cvt.rn.f16.f32 lo, %1;\n cvt.rn.f16.f32 hi, %2;\n"
      " mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ void mma16x8x8(float* c, unsigned int a0,
  unsigned int a1, unsigned int b0)
{
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(b0));
}

// a float rounded to a half float and back: the weight P V takes
__device__ __forceinline__ float roundHalf(float f)
{
  return fromHalf(toHalf(f));
}

// a scaled query beyond the largest half float clipped to it (its score
// would be infinite and its softmax NaN; clipped, the scores saturate) -
// an infinite one as well, for which attention16 can give NaN; NaN stays
// NaN, as in attention16
__device__ __forceinline__ float clipHalf(float f)
{
  return isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
}

// the keys [x, y) of query i in split s, as attention16
__device__ __forceinline__ uint2 amRange(unsigned int i, unsigned int nq,
  unsigned int hb, unsigned int r0, unsigned int past, unsigned int splits,
  unsigned int window, unsigned int s)
{
  if (i >= nq)
    return make_uint2(0u, 0u);
  unsigned int total = past + r0 + i / hb + 1u;
  unsigned int first = (window != 0u) && (total > window) ? total - window : 0u;
  unsigned int chunk = (total - first + splits - 1u) / splits;
  unsigned int j0 = min(total, first + s * chunk);
  return make_uint2(j0, min(total, j0 + chunk));
}

extern "C" __global__ void __launch_bounds__(AM_THREADS) attnmma(const float* q,
  const unsigned short* keys, const unsigned short* vals, float* y,
  float* part, unsigned int rows, unsigned int heads, unsigned int headDim,
  unsigned int kvHeads, unsigned int past, unsigned int splits,
  unsigned int headBlock, unsigned int rowBlock, unsigned int window,
  const float* sinks, float scale)
{
  __shared__ __align__(16) unsigned int ks[AM_KT * AM_KS];
  __shared__ __align__(16) unsigned short vt[AM_DM * AM_VS];
  unsigned int t = threadIdx.x;
  unsigned int lane = t & 31u;
  unsigned int warp = t >> 5;
  unsigned int g = lane >> 2;
  unsigned int qd = lane & 3u;
  unsigned int hb = headBlock;
  unsigned int h0 = blockIdx.x * hb;
  unsigned int r0 = blockIdx.y * rowBlock;
  unsigned int s = blockIdx.z;
  unsigned int d = headDim;
  unsigned int d8 = d >> 3; // steps of 8 inputs (S) and blocks of 8 dimensions (P V)
  unsigned long long kvw = (unsigned long long)kvHeads * d;
  unsigned long long qw = (unsigned long long)heads * d;
  unsigned int grp = h0 / (heads / kvHeads);
  unsigned int nq = hb * min(rowBlock, rows - r0);
  if (scale == 0.0f)
    scale = rsqrtf(float(d));
  // the A fragments of the queries of this warp: rows q0 + g and q0 + g + 8
  unsigned int q0 = warp * 16u;
  unsigned int qa[AM_DM / 8u][2];
#pragma unroll
  for (unsigned int h = 0u; h < 2u; h++)
  {
    unsigned int qi = q0 + g + 8u * h;
    unsigned long long qb = 0u;
    if (qi < nq)
      qb = (r0 + qi / hb) * qw + (unsigned long long)(h0 + qi % hb) * d + 2u * qd;
#pragma unroll
    for (unsigned int k = 0u; k < AM_DM / 8u; k++)
    {
      qa[k][h] = 0u;
      if ((k < d8) && (qi < nq))
      {
        float2 v = *reinterpret_cast<const float2*>(q + qb + 8u * k);
        qa[k][h] = halfPair(clipHalf(v.x * scale), clipHalf(v.y * scale));
      }
    }
  }
  // the keys of the rows of this lane, of the warp's queries, of the block's
  uint2 rg[2];
  rg[0] = amRange(q0 + g, nq, hb, r0, past, splits, window, s);
  rg[1] = amRange(q0 + g + 8u, nq, hb, r0, past, splits, window, s);
  bool busy = q0 < nq; // uniform in the warp
  unsigned int wLo = amRange(q0, nq, hb, r0, past, splits, window, s).x;
  unsigned int wHi = amRange(min(q0 + 15u, nq - 1u), nq, hb, r0, past, splits,
    window, s).y;
  unsigned int lo = amRange(0u, nq, hb, r0, past, splits, window, s).x;
  unsigned int hi = amRange(nq - 1u, nq, hb, r0, past, splits, window, s).y;
  float m[2], l[2];
  // a score of a key the row sees came out NaN (a NaN query or key): the
  // softmax drops it, so the row's sum is made NaN at the end - its output
  // NaN as with attention16, also when a sink keeps the sum from being 0
  bool nanRow[2] = {false, false};
  float o[AM_DM / 8u][4];
#pragma unroll
  for (unsigned int h = 0u; h < 2u; h++)
  {
    m[h] = NEG;
    l[h] = 0.0f;
  }
#pragma unroll
  for (unsigned int b = 0u; b < AM_DM / 8u; b++)
#pragma unroll
    for (unsigned int c = 0u; c < 4u; c++)
      o[b][c] = 0.0f;
  const uint4* keys16 = reinterpret_cast<const uint4*>(keys);
  const uint4* vals16 = reinterpret_cast<const uint4*>(vals);
  unsigned long long kv0 = ((unsigned long long)grp * d) >> 3;
  for (unsigned int base = lo; base < hi; base += AM_KT)
  {
    // the tile: 8 half floats a load, keys as rows, values transposed
    for (unsigned int i = t; i < AM_KT * (AM_DM / 8u); i += AM_THREADS)
    {
      unsigned int jj = i / (AM_DM / 8u);
      unsigned int c = i - jj * (AM_DM / 8u);
      if (c < d8)
      {
        unsigned int j = base + jj;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (j < hi)
        {
          unsigned long long at = ((j * kvw) >> 3) + kv0 + c;
          kv = keys16[at];
          vv = vals16[at];
        }
        *reinterpret_cast<uint4*>(&ks[jj * AM_KS + 4u * c]) = kv;
        unsigned int w[4] = {vv.x, vv.y, vv.z, vv.w};
        unsigned int jx = jj ^ (2u * c);
#pragma unroll
        for (unsigned int e = 0u; e < 4u; e++)
        {
          vt[(8u * c + 2u * e) * AM_VS + jx] = (unsigned short)(w[e] & 0xffffu);
          vt[(8u * c + 2u * e + 1u) * AM_VS + jx] = (unsigned short)(w[e] >> 16);
        }
      }
    }
    __syncthreads();
    if (busy && (base < wHi) && (base + AM_KT > wLo))
    {
      // S = Q K^T: rows g and g + 8, keys 8 n + 2 qd and + 1 of each block n
      float sc[AM_KT / 8u][4];
#pragma unroll
      for (unsigned int n = 0u; n < AM_KT / 8u; n++)
#pragma unroll
        for (unsigned int c = 0u; c < 4u; c++)
          sc[n][c] = 0.0f;
#pragma unroll
      for (unsigned int k = 0u; k < AM_DM / 8u; k++)
        if (k < d8)
#pragma unroll
          for (unsigned int n = 0u; n < AM_KT / 8u; n++)
            mma16x8x8(sc[n], qa[k][0], qa[k][1],
              ks[(8u * n + g) * AM_KS + 4u * k + qd]);
      // the online softmax of both rows: the maximum of the four lanes of a
      // row, the sums rescaled, the weights as half floats
      unsigned int pa[AM_KT / 8u][2];
#pragma unroll
      for (unsigned int h = 0u; h < 2u; h++)
      {
        float mt = NEG;
#pragma unroll
        for (unsigned int n = 0u; n < AM_KT / 8u; n++)
#pragma unroll
          for (unsigned int c = 0u; c < 2u; c++)
          {
            unsigned int j = base + 8u * n + 2u * qd + c;
            float v = NEG;
            if ((j >= rg[h].x) && (j < rg[h].y))
              v = sc[n][2u * h + c];
            sc[n][2u * h + c] = v;
            if (isnan(v))
              nanRow[h] = true;
            mt = fmaxf(mt, v);
          }
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        float mn = fmaxf(m[h], mt);
        float f = expf(m[h] - mn);
        float sum = 0.0f;
#pragma unroll
        for (unsigned int n = 0u; n < AM_KT / 8u; n++)
        {
          float w0 = 0.0f;
          float w1 = 0.0f;
          if (sc[n][2u * h] > NEG)
            w0 = roundHalf(expf(sc[n][2u * h] - mn));
          if (sc[n][2u * h + 1u] > NEG)
            w1 = roundHalf(expf(sc[n][2u * h + 1u] - mn));
          sum += w0 + w1;
          pa[n][h] = halfPair(w0, w1);
        }
        // the sum of this lane: the lanes of a row add theirs at the end
        l[h] = l[h] * f + sum;
        m[h] = mn;
#pragma unroll
        for (unsigned int b = 0u; b < AM_DM / 8u; b++)
        {
          o[b][2u * h] *= f;
          o[b][2u * h + 1u] *= f;
        }
      }
      // P V: the weights of keys 8 n .. 8 n + 7 times the values of the
      // dimensions 8 b .. 8 b + 7
#pragma unroll
      for (unsigned int n = 0u; n < AM_KT / 8u; n++)
#pragma unroll
        for (unsigned int b = 0u; b < AM_DM / 8u; b++)
          if (b < d8)
            mma16x8x8(o[b], pa[n][0], pa[n][1], *reinterpret_cast<const unsigned int*>(
              &vt[(8u * b + g) * AM_VS + ((8u * n + 2u * qd) ^ (2u * b))]));
    }
    __syncthreads(); // the tile is read: the next one replaces it
  }
#pragma unroll
  for (unsigned int h = 0u; h < 2u; h++)
  {
    if (nanRow[h])
      l[h] = __int_as_float(0x7fc00000);
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    unsigned int qi = q0 + g + 8u * h;
    if (qi < nq)
    {
      unsigned int hh = h0 + qi % hb;
      unsigned int r = r0 + qi / hb;
      if (splits == 1u)
      {
        unsigned long long yb = r * qw + (unsigned long long)hh * d + 2u * qd;
        // the sink joins the maximum, as attention16
        float f = 1.0f;
        float den = l[h];
        if (sinks != 0)
        {
          float mm = fmaxf(m[h], sinks[hh]);
          f = expf(m[h] - mm);
          den = l[h] * f + expf(sinks[hh] - mm); // a share without a value
        }
        f /= den;
#pragma unroll
        for (unsigned int b = 0u; b < AM_DM / 8u; b++)
          if (b < d8)
            *reinterpret_cast<float2*>(y + yb + 8u * b) =
              make_float2(o[b][2u * h] * f, o[b][2u * h + 1u] * f);
      }
      else
      {
        unsigned long long pb = (((unsigned long long)hh * rows + r) * splits + s) *
          (d + 2u);
#pragma unroll
        for (unsigned int b = 0u; b < AM_DM / 8u; b++)
          if (b < d8)
          {
            part[pb + 8u * b + 2u * qd] = o[b][2u * h];
            part[pb + 8u * b + 2u * qd + 1u] = o[b][2u * h + 1u];
          }
        if (qd == 0u)
        {
          part[pb + d] = m[h];
          part[pb + d + 1u] = l[h];
        }
      }
    }
  }
}

// causal attention for a decoded token (one row) in one warp per block - the
// CUDA form of tools/vk/attndec.comp (backlog B22 2e): no shared memory, no
// barrier, the same parameters and output as attention (y, or the part[]
// ranges of attnmerge)
// - a block of 32 per (head block: grid x, row block: grid y, split: grid z);
//   lane l keeps float4 slot l of the DECQ queries (headBlock heads of one KV
//   head, pre-scaled) and reads slot l of each key and value row: one key row
//   of 128 half floats is 256 consecutive bytes over the warp, where
//   attention reads one row per thread, 2 KB apart (Qwen3-0.6B)
// - the score is the xor butterfly sum over the warp: every lane gets the
//   same bits, so the online softmax runs alike in all lanes; one exp per key
//   unless the maximum grows
// - DECU keys per pass, their loads issued first: a warp has DECU key and
//   value rows in flight instead of one (4: +6 to +12 % at 8,000-32,000 keys
//   on an RTX 5090 against 1; 8 was slower)
// - headDim a multiple of 4 up to 128 (lane l < headDim / 4 owns a slot, the
//   others load nothing but join every shuffle); headBlock * rowBlock queries
//   at most DECQ: TQwen3Cuda takes it for one row and a GQA group of up to 2
//   only - at 8 queries per warp (gpt-oss, Qwen3-30B-A3B) it lost 4-10 %
//   against attention
// - window > 0: the ranges cover the visible keys past + 1 - window .. past
//   only; splits = 1: y normalized, the sink in the maximum and the
//   denominator; splits > 1: part[] for attnmerge, an empty range writes
//   sums 0, m = -FLT_MAX and l = 0; scale 0 for 1 / sqrt(headDim)
// - part[] records are headDim + 2 floats: scalar stores, not float4
#define DECQ 2u
#define DECU 4u

template <typename T>
__device__ __forceinline__ void attndecT(const float* q, const T* keys,
  const T* vals, float* y, float* part, unsigned int rows,
  unsigned int heads, unsigned int headDim, unsigned int kvHeads,
  unsigned int past, unsigned int splits, unsigned int headBlock,
  unsigned int rowBlock, unsigned int window, const float* sinks, float scale)
{
  unsigned int lane = threadIdx.x;
  unsigned int hb = headBlock;
  unsigned int h0 = blockIdx.x * hb;
  unsigned int r0 = blockIdx.y * rowBlock;
  unsigned int s = blockIdx.z;
  unsigned int d = headDim;
  unsigned long long kw4 = ((unsigned long long)kvHeads * d) >> 2;
  unsigned long long qw = (unsigned long long)heads * d;
  unsigned int g = h0 / (heads / kvHeads);
  unsigned int nq = hb * min(rowBlock, rows - r0);
  bool own = lane < (d >> 2);
  if (scale == 0.0f)
    scale = rsqrtf(float(d));
  float4 qv[DECQ], acc[DECQ];
  float m[DECQ], l[DECQ];
  unsigned int j0[DECQ], j1[DECQ];
  unsigned int lo = 0xffffffffu;
  unsigned int hi = 0u;
#pragma unroll
  for (unsigned int i = 0u; i < DECQ; i++)
  {
    qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    acc[i] = qv[i];
    m[i] = NEG;
    l[i] = 0.0f;
    j0[i] = 0u;
    j1[i] = 0u;
    if (i < nq)
    {
      if (own)
      {
        unsigned long long qb = (r0 + i / hb) * qw + (h0 + i % hb) * d + 4u * lane;
        qv[i] = make_float4(q[qb] * scale, q[qb + 1u] * scale,
          q[qb + 2u] * scale, q[qb + 3u] * scale);
      }
      unsigned int total = past + r0 + i / hb + 1u;
      // a sliding window: the keys before the last window ones are not read
      unsigned int first = (window != 0u) && (total > window) ? total - window : 0u;
      unsigned int chunk = (total - first + splits - 1u) / splits;
      j0[i] = min(total, first + s * chunk);
      j1[i] = min(total, j0[i] + chunk);
      lo = min(lo, j0[i]);
      hi = max(hi, j1[i]);
    }
  }
  unsigned long long kb = (((unsigned long long)g * d) >> 2) + lane;
  for (unsigned int jb = lo; jb < hi; jb += DECU)
  {
    float4 kvs[DECU], vvs[DECU];
#pragma unroll
    for (unsigned int u = 0u; u < DECU; u++)
    {
      kvs[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      vvs[u] = kvs[u];
      if (own && (jb + u < hi))
      {
        kvs[u] = load4(keys, (jb + u) * kw4 + kb);
        vvs[u] = load4(vals, (jb + u) * kw4 + kb);
      }
    }
#pragma unroll
    for (unsigned int u = 0u; u < DECU; u++)
    {
      unsigned int j = jb + u;
#pragma unroll
      for (unsigned int i = 0u; i < DECQ; i++)
        if (i < nq)
        {
          float sc = qv[i].x * kvs[u].x + qv[i].y * kvs[u].y +
            qv[i].z * kvs[u].z + qv[i].w * kvs[u].w;
          sc += __shfl_xor_sync(0xffffffffu, sc, 16);
          sc += __shfl_xor_sync(0xffffffffu, sc, 8);
          sc += __shfl_xor_sync(0xffffffffu, sc, 4);
          sc += __shfl_xor_sync(0xffffffffu, sc, 2);
          sc += __shfl_xor_sync(0xffffffffu, sc, 1);
          // j1 <= hi: the keys of the last pass beyond hi are left out
          if ((j >= j0[i]) && (j < j1[i]))
          {
            if (sc > m[i])
            {
              float f = expf(m[i] - sc);
              acc[i].x *= f;
              acc[i].y *= f;
              acc[i].z *= f;
              acc[i].w *= f;
              l[i] *= f;
              m[i] = sc;
            }
            float w = expf(sc - m[i]);
            l[i] += w;
            acc[i].x += w * vvs[u].x;
            acc[i].y += w * vvs[u].y;
            acc[i].z += w * vvs[u].z;
            acc[i].w += w * vvs[u].w;
          }
        }
    }
  }
  if (own)
#pragma unroll
    for (unsigned int i = 0u; i < DECQ; i++)
      if (i < nq)
      {
        unsigned int h = h0 + i % hb;
        unsigned int r = r0 + i / hb;
        float4 a = acc[i];
        if (splits == 1u)
        {
          unsigned long long yb = r * qw + (unsigned long long)h * d + 4u * lane;
          // the sink joins the maximum, as in attention
          float f = 1.0f;
          float den = l[i];
          if (sinks != 0)
          {
            float mm = fmaxf(m[i], sinks[h]);
            f = expf(m[i] - mm);
            den = l[i] * f + expf(sinks[h] - mm); // a share without a value
          }
          y[yb] = a.x * f / den;
          y[yb + 1u] = a.y * f / den;
          y[yb + 2u] = a.z * f / den;
          y[yb + 3u] = a.w * f / den;
        }
        else
        {
          unsigned long long pb = (((unsigned long long)h * rows + r) * splits + s) * (d + 2u);
          part[pb + 4u * lane] = a.x;
          part[pb + 4u * lane + 1u] = a.y;
          part[pb + 4u * lane + 2u] = a.z;
          part[pb + 4u * lane + 3u] = a.w;
          if (lane == 0u)
          {
            part[pb + d] = m[i];
            part[pb + d + 1u] = l[i];
          }
        }
      }
}

extern "C" __global__ void attndec(const float* q, const float* keys,
  const float* vals, float* y, float* part, unsigned int rows,
  unsigned int heads, unsigned int headDim, unsigned int kvHeads,
  unsigned int past, unsigned int splits, unsigned int headBlock,
  unsigned int rowBlock, unsigned int window, const float* sinks, float scale)
{
  attndecT<float>(q, keys, vals, y, part, rows, heads, headDim, kvHeads,
    past, splits, headBlock, rowBlock, window, sinks, scale);
}

extern "C" __global__ void attndec16(const float* q,
  const unsigned short* keys, const unsigned short* vals, float* y,
  float* part, unsigned int rows, unsigned int heads, unsigned int headDim,
  unsigned int kvHeads, unsigned int past, unsigned int splits,
  unsigned int headBlock, unsigned int rowBlock, unsigned int window,
  const float* sinks, float scale)
{
  attndecT<unsigned short>(q, keys, vals, y, part, rows, heads, headDim,
    kvHeads, past, splits, headBlock, rowBlock, window, sinks, scale);
}

// combines the key ranges of attention and attndec (flash-decoding), the
// CUDA form of tools/vk/attnmerge.comp: per (head: grid x, row: grid y) M =
// max of the range maxima, y = sum_s exp(m_s - M) * acc_s / sum_s exp(m_s -
// M) * l_s
// - the block finds M and the denominator together (strided over the ranges,
//   then a tree in shared memory) and keeps the weights exp(m_s - M) of
//   MERGE_CHUNK ranges at a time in shared memory: one exp per range instead
//   of one per range and output dimension (B22 2e: +3 to +8 % decode at
//   4,000-32,000 keys with 125-256 ranges, Qwen3-0.6B and Qwen3-30B-A3B)
// - an empty range has m = -FLT_MAX and l = 0: its weight is 0
// - sinks: [heads] logits added to the denominator (gpt-oss), 0 for none -
//   part of the maximum, so exp(sink - M) cannot overflow
// - headDim up to 4 * BLOCK (512)
#define MERGE_CHUNK 1024u

extern "C" __global__ void attnmerge(const float* part, float* y,
  unsigned int rows, unsigned int heads, unsigned int headDim,
  unsigned int splits, const float* sinks)
{
  __shared__ float ws[MERGE_CHUNK];
  __shared__ float red[BLOCK];
  unsigned int t = threadIdx.x;
  unsigned int h = blockIdx.x;
  unsigned int r = blockIdx.y;
  unsigned int d = headDim;
  unsigned int stride = d + 2u;
  const float* b = part + ((unsigned long long)h * rows + r) * splits * stride;
  float mx = NEG;
  if (sinks != 0)
    mx = sinks[h];
  for (unsigned int s = t; s < splits; s += BLOCK)
    mx = fmaxf(mx, b[(unsigned long long)s * stride + d]);
  red[t] = mx;
  __syncthreads();
  for (unsigned int w = BLOCK >> 1; w > 0u; w >>= 1)
  {
    if (t < w)
      red[t] = fmaxf(red[t], red[t + w]);
    __syncthreads();
  }
  mx = red[0];
  __syncthreads(); // red is refilled by the denominator
  float den = 0.0f;
  for (unsigned int s = t; s < splits; s += BLOCK)
  {
    unsigned long long sb = (unsigned long long)s * stride + d;
    den += expf(b[sb] - mx) * b[sb + 1u];
  }
  red[t] = den;
  __syncthreads();
  for (unsigned int w = BLOCK >> 1; w > 0u; w >>= 1)
  {
    if (t < w)
      red[t] += red[t + w];
    __syncthreads();
  }
  den = red[0];
  if (sinks != 0)
    den += expf(sinks[h] - mx); // a share without a value
  // the weighted sums, MERGE_CHUNK ranges at a time; each thread keeps the
  // sums of its output dimensions t, t + BLOCK ..
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (unsigned int c0 = 0u; c0 < splits; c0 += MERGE_CHUNK)
  {
    unsigned int cn = min(MERGE_CHUNK, splits - c0);
    for (unsigned int s = t; s < cn; s += BLOCK)
      ws[s] = expf(b[(unsigned long long)(c0 + s) * stride + d] - mx);
    __syncthreads();
#pragma unroll
    for (unsigned int c = 0u; c < 4u; c++)
    {
      unsigned int k = t + c * BLOCK;
      if (k < d)
        for (unsigned int s = 0u; s < cn; s++)
          acc[c] += ws[s] * b[(unsigned long long)(c0 + s) * stride + k];
    }
    __syncthreads(); // ws is refilled by the next chunk
  }
#pragma unroll
  for (unsigned int c = 0u; c < 4u; c++)
  {
    unsigned int k = t + c * BLOCK;
    if (k < d)
      y[((unsigned long long)r * heads + h) * d + k] = acc[c] / den;
  }
}

// a mixture of experts (phase D, slice D3): the rows of the tokens of one
// expert gathered into a buffer of their own, its SwiGLU block computed by
// the Linear kernels over them, its output added back into the rows of its
// tokens with their router weights - one expert after the other, in id order,
// as the CPU (TDecoderModel.MoeBlock)

// y[i] = 0 for i < n
extern "C" __global__ void fill0(float* y, unsigned int n)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = 0.0f;
}

// dst[r] = src[idx[r]], rows of cols floats: one block per gathered row
extern "C" __global__ void gatherrows(const float* src, const int* idx, float* dst,
  unsigned int cols)
{
  const float* s = src + (unsigned long long)idx[blockIdx.x] * cols;
  float* d = dst + (unsigned long long)blockIdx.x * cols;
  for (unsigned int c = threadIdx.x; c < cols; c += BLOCK)
    d[c] = s[c];
}

// dst[idx[r]] += w[r] * src[r]: one block per row - the tokens of one expert
// are distinct, so no two blocks of a launch write the same row
extern "C" __global__ void scatteradd(const float* src, const int* idx,
  const float* w, float* dst, unsigned int cols)
{
  const float* s = src + (unsigned long long)blockIdx.x * cols;
  float* d = dst + (unsigned long long)idx[blockIdx.x] * cols;
  float f = w[blockIdx.x];
  for (unsigned int c = threadIdx.x; c < cols; c += BLOCK)
    d[c] = d[c] + f * s[c];
}

// ---- slice D3c: the choice of the experts on the device, for a decode step
// (one token row): no wait for the host, the step stays one CUDA graph

// the router of TDecoderModel.Route on one row of logits: softmax in double,
// the k highest logits (the lower id on a tie), each weight rounded to float,
// renormed to their sum when norm, then times the scale of its expert when
// scale is not 0 (Gemma 4, slice D6e1) - then sorted by expert id, so the
// experts are summed in id order as the CPU does; one thread (experts <=
// 4096, k <= 64, checked by the host)
extern "C" __global__ void route(const float* logits, int* ids, float* w,
  unsigned int experts, unsigned int k, unsigned int norm, const float* scale)
{
  if (threadIdx.x != 0u || blockIdx.x != 0u)
    return;
  unsigned int taken[128];
  int chosen[64];
  float wt[64];
  for (unsigned int i = 0u; i < 128u; i++)
    taken[i] = 0u;
  double m = logits[0];
  for (unsigned int i = 1u; i < experts; i++)
    if (logits[i] > m)
      m = logits[i];
  double sum = 0.0;
  for (unsigned int i = 0u; i < experts; i++)
    sum += exp((double)logits[i] - m);
  double picked = 0.0;
  for (unsigned int j = 0u; j < k; j++)
  {
    int best = -1;
    for (unsigned int i = 0u; i < experts; i++)
      if (((taken[i >> 5] >> (i & 31u)) & 1u) == 0u &&
          (best < 0 || logits[i] > logits[best]))
        best = (int)i;
    taken[best >> 5] |= 1u << (best & 31);
    chosen[j] = best;
    wt[j] = (float)(exp((double)logits[best] - m) / sum);
    picked += (double)wt[j];
  }
  if (norm)
    for (unsigned int j = 0u; j < k; j++)
      wt[j] = (float)((double)wt[j] / picked);
  if (scale != 0)
    for (unsigned int j = 0u; j < k; j++)
      wt[j] = wt[j] * scale[chosen[j]];
  // by id: an insertion sort of k entries
  for (unsigned int j = 1u; j < k; j++)
  {
    int id = chosen[j];
    float v = wt[j];
    unsigned int t = j;
    while (t > 0u && chosen[t - 1u] > id)
    {
      chosen[t] = chosen[t - 1u];
      wt[t] = wt[t - 1u];
      t--;
    }
    chosen[t] = id;
    wt[t] = v;
  }
  for (unsigned int j = 0u; j < k; j++)
  {
    ids[j] = chosen[j];
    w[j] = wt[j];
  }
}

// y[i] = sum over the k slots, in slot (= id) order, of w[s] * d[s, i] - the
// arithmetic of fill0 followed by one scatteradd per expert
extern "C" __global__ void moecombine(const float* d, const float* w, float* y,
  unsigned int k, unsigned int n)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float acc = 0.0f;
  for (unsigned int s = 0u; s < k; s++)
    acc = acc + w[s] * d[(unsigned long long)s * n + i];
  y[i] = acc;
}
