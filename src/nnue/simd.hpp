#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The kernels NNUE inference spends all its time in, in a scalar version
// that is always available and a vector version for AVX2 and NEON.
//
// The scalar versions are not dead code kept for exotic hardware: they are the
// definition of what the vector versions have to compute, and the tests check
// the two against each other. A SIMD bug in evaluation does not crash, it just
// makes the engine quietly play worse, which is the hardest kind of bug to
// find in a chess or shogi program.

#if defined(__AVX2__)
#define LUNA_NNUE_AVX2 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)
#define LUNA_NNUE_NEON 1
#include <arm_neon.h>
#endif

namespace luna::nnue {

// AVX2 wants 32; giving NEON the same costs nothing and keeps one number.
constexpr size_t kSimdAlignment = 32;

// Which implementation was compiled in. Reported by "isready" so a build that
// silently fell back to scalar is visible rather than merely slow.
inline constexpr const char* SimdName() {
#if defined(LUNA_NNUE_AVX2)
  return "avx2";
#elif defined(LUNA_NNUE_NEON)
  return "neon";
#else
  return "scalar";
#endif
}

namespace reference {

// acc += row
inline void AddRow(int16_t* acc, const int16_t* row, int dim) {
  for (int i = 0; i < dim; ++i) acc[i] = static_cast<int16_t>(acc[i] + row[i]);
}

// acc -= row
inline void SubRow(int16_t* acc, const int16_t* row, int dim) {
  for (int i = 0; i < dim; ++i) acc[i] = static_cast<int16_t>(acc[i] - row[i]);
}

// dst = src - sub0 + add0 (fused single-pass update for non-capture / drop)
inline void UpdateSubAdd(int16_t* dst,
                         const int16_t* src,
                         const int16_t* sub0,
                         const int16_t* add0,
                         int dim) {
  for (int i = 0; i < dim; ++i) {
    dst[i] = static_cast<int16_t>(src[i] - sub0[i] + add0[i]);
  }
}

// dst = src - sub0 - sub1 + add0 + add1 (fused single-pass update for capture)
inline void UpdateSub2Add2(int16_t* dst,
                           const int16_t* src,
                           const int16_t* sub0,
                           const int16_t* sub1,
                           const int16_t* add0,
                           const int16_t* add1,
                           int dim) {
  for (int i = 0; i < dim; ++i) {
    dst[i] = static_cast<int16_t>(src[i] - sub0[i] - sub1[i] + add0[i] + add1[i]);
  }
}

// The activation, clipped ReLU: clamp to [0, 127], which is the range the
// int8 layers below expect their inputs in.
inline void ClippedRelu(const int16_t* in, uint8_t* out, int dim) {
  for (int i = 0; i < dim; ++i) {
    const int v = in[i];
    out[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
  }
}

// Arithmetic right shift by `shift` and clamp to [0, 127] for int32 outputs.
inline void ClippedRelu32(const int32_t* in, uint8_t* out, int dim, int shift) {
  for (int i = 0; i < dim; ++i) {
    const int32_t v = in[i] >> shift;
    out[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
  }
}

// output[o] = bias[o] + sum_i weight[o][i] * input[i], with the weight rows
// laid out contiguously.
inline void Affine(const int8_t* weights,
                   const int32_t* biases,
                   const uint8_t* input,
                   int32_t* output,
                   int in_dim,
                   int out_dim) {
  for (int o = 0; o < out_dim; ++o) {
    const int8_t* row = weights + static_cast<size_t>(o) * in_dim;
    int32_t sum = biases[o];
    for (int i = 0; i < in_dim; ++i) sum += row[i] * input[i];
    output[o] = sum;
  }
}

// Sparse L1 affine with weights transposed into [in_dim / 4][out_dim][4].
inline void AffineSparse32(const int8_t* transposed_weights,
                           const int32_t* biases,
                           const uint8_t* input,
                           int32_t* output,
                           int in_dim) {
  constexpr int kOut = 32;
  for (int o = 0; o < kOut; ++o) output[o] = biases[o];
  const int chunks = in_dim / 4;
  for (int c = 0; c < chunks; ++c) {
    const uint8_t a0 = input[4 * c + 0];
    const uint8_t a1 = input[4 * c + 1];
    const uint8_t a2 = input[4 * c + 2];
    const uint8_t a3 = input[4 * c + 3];
    if ((a0 | a1 | a2 | a3) == 0) continue;
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * kOut * 4;
    for (int o = 0; o < kOut; ++o) {
      output[o] += a0 * col[4 * o + 0] + a1 * col[4 * o + 1] + a2 * col[4 * o + 2] +
                   a3 * col[4 * o + 3];
    }
  }
}

// Register-blocked refresh: half = bias + sum_k rows[k].
inline void RefreshRows(int16_t* half,
                        const int16_t* bias,
                        const int16_t* const* rows,
                        int count,
                        int dim) {
  std::memcpy(half, bias, static_cast<size_t>(dim) * sizeof(int16_t));
  for (int k = 0; k < count; ++k) AddRow(half, rows[k], dim);
}

}  // namespace reference

#if defined(LUNA_NNUE_AVX2)

inline int32_t HorizontalSum(__m256i v) {
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));
  return _mm_cvtsi128_si32(sum);
}

// Reduces four 8-lane int32 accumulators into four scalar sums packed in one
// __m128i: [sum(v0), sum(v1), sum(v2), sum(v3)].
inline __m128i HorizontalSum4(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
  __m256i h01 = _mm256_hadd_epi32(v0, v1);
  __m256i h23 = _mm256_hadd_epi32(v2, v3);
  __m256i h0123 = _mm256_hadd_epi32(h01, h23);
  return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

inline void AddRow(int16_t* acc, const int16_t* row, int dim) {
  int i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
  }
  for (; i < dim; ++i) acc[i] = static_cast<int16_t>(acc[i] + row[i]);
}

inline void SubRow(int16_t* acc, const int16_t* row, int dim) {
  int i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, b));
  }
  for (; i < dim; ++i) acc[i] = static_cast<int16_t>(acc[i] - row[i]);
}

inline void UpdateSubAdd(int16_t* dst,
                         const int16_t* src,
                         const int16_t* sub0,
                         const int16_t* add0,
                         int dim) {
  int i = 0;
  for (; i + 16 <= dim; i += 16) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
    v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
  }
  for (; i < dim; ++i) dst[i] = static_cast<int16_t>(src[i] - sub0[i] + add0[i]);
}

inline void UpdateSub2Add2(int16_t* dst,
                           const int16_t* src,
                           const int16_t* sub0,
                           const int16_t* sub1,
                           const int16_t* add0,
                           const int16_t* add1,
                           int dim) {
  int i = 0;
  for (; i + 16 <= dim; i += 16) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
    v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub1 + i)));
    v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add0 + i)));
    v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add1 + i)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
  }
  for (; i < dim; ++i) {
    dst[i] = static_cast<int16_t>(src[i] - sub0[i] - sub1[i] + add0[i] + add1[i]);
  }
}

inline void RefreshRows(int16_t* half,
                        const int16_t* bias,
                        const int16_t* const* rows,
                        int count,
                        int dim) {
  int i = 0;
  // Hold 8 YMM registers (128 int16 = 256 bytes) across all 38 feature rows so
  // the accumulator is written only once instead of 38 read-modify-write passes.
  for (; i + 128 <= dim; i += 128) {
    __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 0));
    __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 16));
    __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 32));
    __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 48));
    __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 64));
    __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 80));
    __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 96));
    __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i + 112));
    for (int k = 0; k < count; ++k) {
      const int16_t* row = rows[k] + i;
      r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 0)));
      r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 16)));
      r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 32)));
      r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 48)));
      r4 = _mm256_add_epi16(r4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 64)));
      r5 = _mm256_add_epi16(r5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 80)));
      r6 = _mm256_add_epi16(r6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 96)));
      r7 = _mm256_add_epi16(r7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 112)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 0), r0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 16), r1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 32), r2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 48), r3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 64), r4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 80), r5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 96), r6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(half + i + 112), r7);
  }
  for (; i < dim; ++i) {
    int16_t sum = bias[i];
    for (int k = 0; k < count; ++k) sum = static_cast<int16_t>(sum + rows[k][i]);
    half[i] = sum;
  }
}

inline void ClippedRelu(const int16_t* in, uint8_t* out, int dim) {
  const __m256i zero = _mm256_setzero_si256();
  int i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16));
    __m256i packed = _mm256_packs_epi16(lo, hi);
    packed = _mm256_permute4x64_epi64(packed, 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_max_epi8(packed, zero));
  }
  for (; i < dim; ++i) {
    const int v = in[i];
    out[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
  }
}

inline void ClippedRelu32(const int32_t* in, uint8_t* out, int dim, int shift) {
  const __m256i zero = _mm256_setzero_si256();
  int i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256i v0 =
        _mm256_srai_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 0)), shift);
    const __m256i v1 =
        _mm256_srai_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 8)), shift);
    const __m256i v2 =
        _mm256_srai_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16)), shift);
    const __m256i v3 =
        _mm256_srai_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 24)), shift);
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(v0, v1), 0xD8);
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(v2, v3), 0xD8);
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_max_epi8(packed, zero));
  }
  for (; i < dim; ++i) {
    const int32_t v = in[i] >> shift;
    out[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
  }
}

inline void Affine(const int8_t* weights,
                   const int32_t* biases,
                   const uint8_t* input,
                   int32_t* output,
                   int in_dim,
                   int out_dim) {
  const __m256i ones = _mm256_set1_epi16(1);
  int o = 0;

  // Fast 4-way blocked path when input dimension is a multiple of 32 (true for
  // L1, L2, and L3): reuses each loaded input vector across four output rows
  // and collapses four horizontal sums at once.
  if ((in_dim & 31) == 0) {
    for (; o + 4 <= out_dim; o += 4) {
      const int8_t* r0 = weights + static_cast<size_t>(o + 0) * in_dim;
      const int8_t* r1 = weights + static_cast<size_t>(o + 1) * in_dim;
      const int8_t* r2 = weights + static_cast<size_t>(o + 2) * in_dim;
      const int8_t* r3 = weights + static_cast<size_t>(o + 3) * in_dim;
      __m256i a0 = _mm256_setzero_si256();
      __m256i a1 = _mm256_setzero_si256();
      __m256i a2 = _mm256_setzero_si256();
      __m256i a3 = _mm256_setzero_si256();
      for (int i = 0; i < in_dim; i += 32) {
        const __m256i in_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
        a0 = _mm256_add_epi32(
            a0,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(
                    in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i))),
                ones));
        a1 = _mm256_add_epi32(
            a1,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(
                    in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i))),
                ones));
        a2 = _mm256_add_epi32(
            a2,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(
                    in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + i))),
                ones));
        a3 = _mm256_add_epi32(
            a3,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(
                    in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + i))),
                ones));
      }
      const __m128i sums = HorizontalSum4(a0, a1, a2, a3);
      const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(biases + o));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(output + o), _mm_add_epi32(sums, b));
    }
  }

  for (; o < out_dim; ++o) {
    const int8_t* row = weights + static_cast<size_t>(o) * in_dim;
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= in_dim; i += 32) {
      const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
      const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), ones));
    }
    int32_t sum = biases[o] + HorizontalSum(acc);
    for (; i < in_dim; ++i) sum += row[i] * input[i];
    output[o] = sum;
  }
}

// Sparse L1 affine for 32 outputs using weights laid out as [in_dim / 4][32][4].
// Exploits the high sparsity of ClippedReLU activations: 4-byte chunks that are
// all zero are skipped completely.
inline void AffineSparse32(const int8_t* transposed_weights,
                           const int32_t* biases,
                           const uint8_t* input,
                           int32_t* output,
                           int in_dim) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi16(1);

  __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 0));
  __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 8));
  __m256i acc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 16));
  __m256i acc3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 24));

  const auto* in32 = reinterpret_cast<const int32_t*>(input);
  const int num_chunks = in_dim / 4;

  // Scan 8 four-byte chunks (32 bytes) at a time and visit only non-zero ones.
  for (int base = 0; base < num_chunks; base += 8) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32 + base));
    unsigned mask =
        static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))));
    mask = (~mask) & 0xFFu;
    while (mask != 0) {
      const int bit = std::countr_zero(mask);
      mask &= mask - 1;
      const int chunk = base + bit;
      const __m256i in_val = _mm256_set1_epi32(in32[chunk]);
      const int8_t* col = transposed_weights + static_cast<size_t>(chunk) * 128;
      acc0 = _mm256_add_epi32(
          acc0,
          _mm256_madd_epi16(
              _mm256_maddubs_epi16(
                  in_val, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 0))),
              ones));
      acc1 = _mm256_add_epi32(
          acc1,
          _mm256_madd_epi16(
              _mm256_maddubs_epi16(
                  in_val, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 32))),
              ones));
      acc2 = _mm256_add_epi32(
          acc2,
          _mm256_madd_epi16(
              _mm256_maddubs_epi16(
                  in_val, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 64))),
              ones));
      acc3 = _mm256_add_epi32(
          acc3,
          _mm256_madd_epi16(
              _mm256_maddubs_epi16(
                  in_val, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 96))),
              ones));
    }
  }

  _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 0), acc0);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 8), acc1);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 16), acc2);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 24), acc3);
}

#elif defined(LUNA_NNUE_NEON)

inline void AddRow(int16_t* acc, const int16_t* row, int dim) {
  int i = 0;
  for (; i + 8 <= dim; i += 8) {
    vst1q_s16(acc + i, vaddq_s16(vld1q_s16(acc + i), vld1q_s16(row + i)));
  }
  for (; i < dim; ++i) acc[i] = static_cast<int16_t>(acc[i] + row[i]);
}

inline void SubRow(int16_t* acc, const int16_t* row, int dim) {
  int i = 0;
  for (; i + 8 <= dim; i += 8) {
    vst1q_s16(acc + i, vsubq_s16(vld1q_s16(acc + i), vld1q_s16(row + i)));
  }
  for (; i < dim; ++i) acc[i] = static_cast<int16_t>(acc[i] - row[i]);
}

inline void UpdateSubAdd(int16_t* dst,
                         const int16_t* src,
                         const int16_t* sub0,
                         const int16_t* add0,
                         int dim) {
  int i = 0;
  for (; i + 8 <= dim; i += 8) {
    int16x8_t v = vld1q_s16(src + i);
    v = vsubq_s16(v, vld1q_s16(sub0 + i));
    v = vaddq_s16(v, vld1q_s16(add0 + i));
    vst1q_s16(dst + i, v);
  }
  for (; i < dim; ++i) dst[i] = static_cast<int16_t>(src[i] - sub0[i] + add0[i]);
}

inline void UpdateSub2Add2(int16_t* dst,
                           const int16_t* src,
                           const int16_t* sub0,
                           const int16_t* sub1,
                           const int16_t* add0,
                           const int16_t* add1,
                           int dim) {
  int i = 0;
  for (; i + 8 <= dim; i += 8) {
    int16x8_t v = vld1q_s16(src + i);
    v = vsubq_s16(v, vld1q_s16(sub0 + i));
    v = vsubq_s16(v, vld1q_s16(sub1 + i));
    v = vaddq_s16(v, vld1q_s16(add0 + i));
    v = vaddq_s16(v, vld1q_s16(add1 + i));
    vst1q_s16(dst + i, v);
  }
  for (; i < dim; ++i) {
    dst[i] = static_cast<int16_t>(src[i] - sub0[i] - sub1[i] + add0[i] + add1[i]);
  }
}

inline void RefreshRows(int16_t* half,
                        const int16_t* bias,
                        const int16_t* const* rows,
                        int count,
                        int dim) {
  int i = 0;
  for (; i + 64 <= dim; i += 64) {
    int16x8_t r0 = vld1q_s16(bias + i + 0);
    int16x8_t r1 = vld1q_s16(bias + i + 8);
    int16x8_t r2 = vld1q_s16(bias + i + 16);
    int16x8_t r3 = vld1q_s16(bias + i + 24);
    int16x8_t r4 = vld1q_s16(bias + i + 32);
    int16x8_t r5 = vld1q_s16(bias + i + 40);
    int16x8_t r6 = vld1q_s16(bias + i + 48);
    int16x8_t r7 = vld1q_s16(bias + i + 56);
    for (int k = 0; k < count; ++k) {
      const int16_t* row = rows[k] + i;
      r0 = vaddq_s16(r0, vld1q_s16(row + 0));
      r1 = vaddq_s16(r1, vld1q_s16(row + 8));
      r2 = vaddq_s16(r2, vld1q_s16(row + 16));
      r3 = vaddq_s16(r3, vld1q_s16(row + 24));
      r4 = vaddq_s16(r4, vld1q_s16(row + 32));
      r5 = vaddq_s16(r5, vld1q_s16(row + 40));
      r6 = vaddq_s16(r6, vld1q_s16(row + 48));
      r7 = vaddq_s16(r7, vld1q_s16(row + 56));
    }
    vst1q_s16(half + i + 0, r0);
    vst1q_s16(half + i + 8, r1);
    vst1q_s16(half + i + 16, r2);
    vst1q_s16(half + i + 24, r3);
    vst1q_s16(half + i + 32, r4);
    vst1q_s16(half + i + 40, r5);
    vst1q_s16(half + i + 48, r6);
    vst1q_s16(half + i + 56, r7);
  }
  for (; i < dim; ++i) {
    int16_t sum = bias[i];
    for (int k = 0; k < count; ++k) sum = static_cast<int16_t>(sum + rows[k][i]);
    half[i] = sum;
  }
}

inline void ClippedRelu(const int16_t* in, uint8_t* out, int dim) {
  const int8x16_t zero = vdupq_n_s8(0);
  int i = 0;
  for (; i + 16 <= dim; i += 16) {
    const int8x16_t packed =
        vcombine_s8(vqmovn_s16(vld1q_s16(in + i)), vqmovn_s16(vld1q_s16(in + i + 8)));
    vst1q_u8(out + i, vreinterpretq_u8_s8(vmaxq_s8(packed, zero)));
  }
  for (; i < dim; ++i) {
    const int v = in[i];
    out[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
  }
}

inline void ClippedRelu32(const int32_t* in, uint8_t* out, int dim, int shift) {
  const int8x16_t zero = vdupq_n_s8(0);
  const int32x4_t neg_shift = vdupq_n_s32(-shift);
  int i = 0;
  for (; i + 16 <= dim; i += 16) {
    const int16x8_t p0 = vcombine_s16(vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 0), neg_shift)),
                                      vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 4), neg_shift)));
    const int16x8_t p1 = vcombine_s16(vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 8), neg_shift)),
                                      vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 12), neg_shift)));
    const int8x16_t packed = vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
    vst1q_u8(out + i, vreinterpretq_u8_s8(vmaxq_s8(packed, zero)));
  }
  for (; i < dim; ++i) {
    const int32_t v = in[i] >> shift;
    out[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
  }
}

inline void Affine(const int8_t* weights,
                   const int32_t* biases,
                   const uint8_t* input,
                   int32_t* output,
                   int in_dim,
                   int out_dim) {
  for (int o = 0; o < out_dim; ++o) {
    const int8_t* row = weights + static_cast<size_t>(o) * in_dim;
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= in_dim; i += 16) {
      const int8x16_t a = vld1q_s8(reinterpret_cast<const int8_t*>(input + i));
      const int8x16_t b = vld1q_s8(row + i);
#if defined(__ARM_FEATURE_DOTPROD)
      acc = vdotq_s32(acc, a, b);
#else
      acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
      acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
#endif
    }
    int32_t sum = biases[o] + vaddvq_s32(acc);
    for (; i < in_dim; ++i) sum += row[i] * input[i];
    output[o] = sum;
  }
}

inline void AffineSparse32(const int8_t* transposed_weights,
                           const int32_t* biases,
                           const uint8_t* input,
                           int32_t* output,
                           int in_dim) {
#if defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc[8];
  for (int k = 0; k < 8; ++k) acc[k] = vld1q_s32(biases + k * 4);
  const auto* in32 = reinterpret_cast<const uint32_t*>(input);
  const int num_chunks = in_dim / 4;
  for (int c = 0; c < num_chunks; ++c) {
    const uint32_t v = in32[c];
    if (v == 0) continue;
    const int8x16_t in_val = vreinterpretq_s8_u32(vdupq_n_u32(v));
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * 128;
    for (int k = 0; k < 8; ++k) {
      acc[k] = vdotq_s32(acc[k], in_val, vld1q_s8(col + k * 16));
    }
  }
  for (int k = 0; k < 8; ++k) vst1q_s32(output + k * 4, acc[k]);
#else
  reference::AffineSparse32(transposed_weights, biases, input, output, in_dim);
#endif
}

#else

using reference::AddRow;
using reference::Affine;
using reference::AffineSparse32;
using reference::ClippedRelu;
using reference::ClippedRelu32;
using reference::RefreshRows;
using reference::SubRow;
using reference::UpdateSub2Add2;
using reference::UpdateSubAdd;

#endif

}  // namespace luna::nnue
