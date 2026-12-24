#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The kernels NNUE inference spends all its time in, in a scalar version
// that is always available and vector versions for AVX-512 VNNI, AVX2, and NEON.
//
// The scalar versions are not dead code kept for exotic hardware: they are the
// definition of what the vector versions have to compute, and the tests check
// the two against each other. A SIMD bug in evaluation does not crash, it just
// makes the engine quietly play worse, which is the hardest kind of bug to
// find in a chess or shogi program.

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && \
    (defined(__AVX512VNNI__) || defined(LUNA_NNUE_AVX512_VNNI_ENABLED))
#define LUNA_NNUE_AVX512_VNNI 1
#define LUNA_NNUE_AVX2 1
#include <immintrin.h>
#elif defined(__AVX2__)
#define LUNA_NNUE_AVX2 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)
#define LUNA_NNUE_NEON 1
#include <arm_neon.h>
#endif

namespace luna::nnue {

// 64 bytes satisfies AVX-512, AVX2, NEON, and cache-line alignment alike.
constexpr size_t kSimdAlignment = 64;

// Which implementation was compiled in. Reported by "isready" so a build that
// silently fell back to scalar is visible rather than merely slow.
inline constexpr const char* SimdName() {
#if defined(LUNA_NNUE_AVX512_VNNI)
  return "avx512vnni";
#elif defined(LUNA_NNUE_AVX2)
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

// ClippedReLU over both accumulator halves while collecting the indices of
// non-zero 4-byte chunks into `nnz`. Returns the number of non-zero chunks.
inline int ClippedReluWithNnz(const int16_t* in0,
                              const int16_t* in1,
                              uint8_t* out,
                              uint16_t* nnz,
                              int half_dim) {
  ClippedRelu(in0, out, half_dim);
  ClippedRelu(in1, out + half_dim, half_dim);
  const int chunks = (2 * half_dim) / 4;
  int count = 0;
  for (int c = 0; c < chunks; ++c) {
    if ((out[4 * c + 0] | out[4 * c + 1] | out[4 * c + 2] | out[4 * c + 3]) != 0) {
      nnz[count++] = static_cast<uint16_t>(c);
    }
  }
  return count;
}

// Pairwise ClippedReLU multiplication: splits `in` of length `2 * pair_dim`
// into halves, clamps both to [0, 127], and stores `(a * b) >> 7`.
inline void PairwiseRelu(const int16_t* in, uint8_t* out, int pair_dim) {
  for (int i = 0; i < pair_dim; ++i) {
    const int a = in[i] < 0 ? 0 : (in[i] > 127 ? 127 : in[i]);
    const int b = in[pair_dim + i] < 0 ? 0 : (in[pair_dim + i] > 127 ? 127 : in[pair_dim + i]);
    out[i] = static_cast<uint8_t>((a * b) >> 7);
  }
}

inline int PairwiseReluWithNnz(const int16_t* in0,
                               const int16_t* in1,
                               uint8_t* out,
                               uint16_t* nnz,
                               int half_dim) {
  const int pair_dim = half_dim / 2;
  PairwiseRelu(in0, out, pair_dim);
  PairwiseRelu(in1, out + pair_dim, pair_dim);
  const int chunks = (2 * pair_dim) / 4;
  int count = 0;
  for (int c = 0; c < chunks; ++c) {
    if ((out[4 * c + 0] | out[4 * c + 1] | out[4 * c + 2] | out[4 * c + 3]) != 0) {
      nnz[count++] = static_cast<uint16_t>(c);
    }
  }
  return count;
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

// Sparse L1 affine with weights transposed into [in_dim / 4][32][4].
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

// Fused sparse L1 affine + ClippedRelu32 using pre-extracted non-zero chunk
// indices from ClippedReluWithNnz.
template <int kOut>
inline void AffineSparseReluRef(const int8_t* transposed_weights,
                                const int32_t* biases,
                                const uint8_t* input,
                                const uint16_t* nnz,
                                int nnz_count,
                                uint8_t* out_a1,
                                int shift) {
  int32_t acc[kOut];
  for (int o = 0; o < kOut; ++o) acc[o] = biases[o];
  for (int idx = 0; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const uint8_t a0 = input[4 * c + 0];
    const uint8_t a1 = input[4 * c + 1];
    const uint8_t a2 = input[4 * c + 2];
    const uint8_t a3 = input[4 * c + 3];
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * kOut * 4;
    for (int o = 0; o < kOut; ++o) {
      acc[o] += a0 * col[4 * o + 0] + a1 * col[4 * o + 1] + a2 * col[4 * o + 2] +
                a3 * col[4 * o + 3];
    }
  }
  ClippedRelu32(acc, out_a1, kOut, shift);
}

inline void AffineSparse32Relu(const int8_t* transposed_weights,
                               const int32_t* biases,
                               const uint8_t* input,
                               const uint16_t* nnz,
                               int nnz_count,
                               uint8_t* out_a1,
                               int shift) {
  AffineSparseReluRef<32>(transposed_weights, biases, input, nnz, nnz_count, out_a1, shift);
}

inline void AffineSparse64Relu(const int8_t* transposed_weights,
                               const int32_t* biases,
                               const uint8_t* input,
                               const uint16_t* nnz,
                               int nnz_count,
                               uint8_t* out_a1,
                               int shift) {
  AffineSparseReluRef<64>(transposed_weights, biases, input, nnz, nnz_count, out_a1, shift);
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

inline __m128i HorizontalSum4(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
  __m256i h01 = _mm256_hadd_epi32(v0, v1);
  __m256i h23 = _mm256_hadd_epi32(v2, v3);
  __m256i h0123 = _mm256_hadd_epi32(h01, h23);
  return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

inline __m256i MaddUbsAdd32(__m256i acc, __m256i u, __m256i s, __m256i ones) {
#if defined(LUNA_NNUE_AVX512_VNNI)
  (void)ones;
  return _mm256_dpbusd_epi32(acc, u, s);
#else
  return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones));
#endif
}

inline void AddRow(int16_t* acc, const int16_t* row, int dim) {
  int i = 0;
#if defined(LUNA_NNUE_AVX512_VNNI)
  for (; i + 32 <= dim; i += 32) {
    const __m512i a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc + i));
    const __m512i b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + i));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc + i), _mm512_add_epi16(a, b));
  }
#endif
  for (; i + 16 <= dim; i += 16) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
  }
  for (; i < dim; ++i) acc[i] = static_cast<int16_t>(acc[i] + row[i]);
}

inline void SubRow(int16_t* acc, const int16_t* row, int dim) {
  int i = 0;
#if defined(LUNA_NNUE_AVX512_VNNI)
  for (; i + 32 <= dim; i += 32) {
    const __m512i a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(acc + i));
    const __m512i b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + i));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(acc + i), _mm512_sub_epi16(a, b));
  }
#endif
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
#if defined(LUNA_NNUE_AVX512_VNNI)
  for (; i + 32 <= dim; i += 32) {
    __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
    v = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sub0 + i)));
    v = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(add0 + i)));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), v);
  }
#endif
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
#if defined(LUNA_NNUE_AVX512_VNNI)
  for (; i + 32 <= dim; i += 32) {
    __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
    v = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sub0 + i)));
    v = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(sub1 + i)));
    v = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(add0 + i)));
    v = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(add1 + i)));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), v);
  }
#endif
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
#if defined(LUNA_NNUE_AVX512_VNNI)
  // Hold all 256 int16 elements in 8 ZMM registers across all 38 rows.
  for (; i + 256 <= dim; i += 256) {
    __m512i r0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 0));
    __m512i r1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 32));
    __m512i r2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 64));
    __m512i r3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 96));
    __m512i r4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 128));
    __m512i r5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 160));
    __m512i r6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 192));
    __m512i r7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bias + i + 224));
    for (int k = 0; k < count; ++k) {
      const int16_t* row = rows[k] + i;
      r0 = _mm512_add_epi16(r0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 0)));
      r1 = _mm512_add_epi16(r1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 32)));
      r2 = _mm512_add_epi16(r2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 64)));
      r3 = _mm512_add_epi16(r3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 96)));
      r4 = _mm512_add_epi16(r4, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 128)));
      r5 = _mm512_add_epi16(r5, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 160)));
      r6 = _mm512_add_epi16(r6, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 192)));
      r7 = _mm512_add_epi16(r7, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 224)));
    }
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 0), r0);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 32), r1);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 64), r2);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 96), r3);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 128), r4);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 160), r5);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 192), r6);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(half + i + 224), r7);
  }
#endif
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

inline int ClippedReluHalfNnz(const int16_t* in,
                              uint8_t* out,
                              uint16_t* nnz,
                              int dim,
                              int chunk_offset,
                              int count) {
  const __m256i zero = _mm256_setzero_si256();
  for (int i = 0; i < dim; i += 32) {
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16));
    __m256i packed = _mm256_packs_epi16(lo, hi);
    packed = _mm256_permute4x64_epi64(packed, 0xD8);
    const __m256i clamped = _mm256_max_epi8(packed, zero);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), clamped);
    unsigned mask = static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(clamped, zero))));
    mask = (~mask) & 0xFFu;
    const int base = chunk_offset + (i >> 2);
    while (mask != 0) {
      const int bit = std::countr_zero(mask);
      mask &= mask - 1;
      nnz[count++] = static_cast<uint16_t>(base + bit);
    }
  }
  return count;
}

inline int ClippedReluWithNnz(const int16_t* in0,
                              const int16_t* in1,
                              uint8_t* out,
                              uint16_t* nnz,
                              int half_dim) {
  int count = ClippedReluHalfNnz(in0, out, nnz, half_dim, 0, 0);
  count = ClippedReluHalfNnz(in1, out + half_dim, nnz, half_dim, half_dim >> 2, count);
  return count;
}

inline void PairwiseRelu(const int16_t* in, uint8_t* out, int pair_dim) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i v127 = _mm256_set1_epi16(127);
  int i = 0;
  for (; i + 32 <= pair_dim; i += 32) {
    const __m256i a0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i)), zero),
        v127);
    const __m256i b0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + pair_dim + i)),
                         zero),
        v127);
    const __m256i a1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16)), zero),
        v127);
    const __m256i b1 = _mm256_min_epi16(
        _mm256_max_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + pair_dim + i + 16)), zero),
        v127);
    const __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 7);
    const __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 7);
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
  }
  for (; i < pair_dim; ++i) {
    const int a = in[i] < 0 ? 0 : (in[i] > 127 ? 127 : in[i]);
    const int b = in[pair_dim + i] < 0 ? 0 : (in[pair_dim + i] > 127 ? 127 : in[pair_dim + i]);
    out[i] = static_cast<uint8_t>((a * b) >> 7);
  }
}

inline int PairwiseReluHalfNnz(const int16_t* in,
                               uint8_t* out,
                               uint16_t* nnz,
                               int pair_dim,
                               int chunk_offset,
                               int count) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i v127 = _mm256_set1_epi16(127);
  for (int i = 0; i < pair_dim; i += 32) {
    const __m256i a0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i)), zero),
        v127);
    const __m256i b0 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + pair_dim + i)),
                         zero),
        v127);
    const __m256i a1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16)), zero),
        v127);
    const __m256i b1 = _mm256_min_epi16(
        _mm256_max_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + pair_dim + i + 16)), zero),
        v127);
    const __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 7);
    const __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 7);
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
    unsigned mask = static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero))));
    mask = (~mask) & 0xFFu;
    const int base = chunk_offset + (i >> 2);
    while (mask != 0) {
      const int bit = std::countr_zero(mask);
      mask &= mask - 1;
      nnz[count++] = static_cast<uint16_t>(base + bit);
    }
  }
  return count;
}

inline int PairwiseReluWithNnz(const int16_t* in0,
                               const int16_t* in1,
                               uint8_t* out,
                               uint16_t* nnz,
                               int half_dim) {
  const int pair_dim = half_dim / 2;
  int count = PairwiseReluHalfNnz(in0, out, nnz, pair_dim, 0, 0);
  count = PairwiseReluHalfNnz(in1, out + pair_dim, nnz, pair_dim, pair_dim >> 2, count);
  return count;
}

inline void StoreRelu32FromRegs(__m256i v0, __m256i v1, __m256i v2, __m256i v3, uint8_t* out,
                                int shift) {
  const __m256i zero = _mm256_setzero_si256();
  v0 = _mm256_srai_epi32(v0, shift);
  v1 = _mm256_srai_epi32(v1, shift);
  v2 = _mm256_srai_epi32(v2, shift);
  v3 = _mm256_srai_epi32(v3, shift);
  const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(v0, v1), 0xD8);
  const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(v2, v3), 0xD8);
  const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_max_epi8(packed, zero));
}

inline void ClippedRelu32(const int32_t* in, uint8_t* out, int dim, int shift) {
  int i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 0));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 8));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 24));
    StoreRelu32FromRegs(v0, v1, v2, v3, out + i, shift);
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
        a0 = MaddUbsAdd32(a0, in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i)),
                          ones);
        a1 = MaddUbsAdd32(a1, in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i)),
                          ones);
        a2 = MaddUbsAdd32(a2, in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + i)),
                          ones);
        a3 = MaddUbsAdd32(a3, in_v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + i)),
                          ones);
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
      acc = MaddUbsAdd32(acc, a, b, ones);
    }
    int32_t sum = biases[o] + HorizontalSum(acc);
    for (; i < in_dim; ++i) sum += row[i] * input[i];
    output[o] = sum;
  }
}

inline void AffineSparse32Relu(const int8_t* transposed_weights,
                               const int32_t* biases,
                               const uint8_t* input,
                               const uint16_t* nnz,
                               int nnz_count,
                               uint8_t* out_a1,
                               int shift) {
  const auto* in32 = reinterpret_cast<const int32_t*>(input);

#if defined(LUNA_NNUE_AVX512_VNNI)
  __m512i acc0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(biases + 0));
  __m512i acc1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(biases + 16));

  int idx = 0;
  for (; idx + 2 <= nnz_count; idx += 2) {
    const int c0 = nnz[idx + 0];
    const int c1 = nnz[idx + 1];
    const __m512i in0 = _mm512_set1_epi32(in32[c0]);
    const __m512i in1 = _mm512_set1_epi32(in32[c1]);
    const int8_t* col0 = transposed_weights + static_cast<size_t>(c0) * 128;
    const int8_t* col1 = transposed_weights + static_cast<size_t>(c1) * 128;
    acc0 = _mm512_dpbusd_epi32(acc0, in0, _mm512_loadu_si512(col0 + 0));
    acc1 = _mm512_dpbusd_epi32(acc1, in0, _mm512_loadu_si512(col0 + 64));
    acc0 = _mm512_dpbusd_epi32(acc0, in1, _mm512_loadu_si512(col1 + 0));
    acc1 = _mm512_dpbusd_epi32(acc1, in1, _mm512_loadu_si512(col1 + 64));
  }
  for (; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const __m512i in_val = _mm512_set1_epi32(in32[c]);
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * 128;
    acc0 = _mm512_dpbusd_epi32(acc0, in_val, _mm512_loadu_si512(col + 0));
    acc1 = _mm512_dpbusd_epi32(acc1, in_val, _mm512_loadu_si512(col + 64));
  }

  const __m256i v0 = _mm512_castsi512_si256(acc0);
  const __m256i v1 = _mm512_extracti64x4_epi64(acc0, 1);
  const __m256i v2 = _mm512_castsi512_si256(acc1);
  const __m256i v3 = _mm512_extracti64x4_epi64(acc1, 1);
  StoreRelu32FromRegs(v0, v1, v2, v3, out_a1, shift);
#else
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 0));
  __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 8));
  __m256i acc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 16));
  __m256i acc3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 24));

  int idx = 0;
  for (; idx + 2 <= nnz_count; idx += 2) {
    const int c0 = nnz[idx + 0];
    const int c1 = nnz[idx + 1];
    const __m256i in0 = _mm256_set1_epi32(in32[c0]);
    const __m256i in1 = _mm256_set1_epi32(in32[c1]);
    const int8_t* col0 = transposed_weights + static_cast<size_t>(c0) * 128;
    const int8_t* col1 = transposed_weights + static_cast<size_t>(c1) * 128;
    acc0 = MaddUbsAdd32(acc0, in0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col0 + 0)),
                        ones);
    acc1 = MaddUbsAdd32(acc1, in0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col0 + 32)),
                        ones);
    acc2 = MaddUbsAdd32(acc2, in0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col0 + 64)),
                        ones);
    acc3 = MaddUbsAdd32(acc3, in0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col0 + 96)),
                        ones);
    acc0 = MaddUbsAdd32(acc0, in1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col1 + 0)),
                        ones);
    acc1 = MaddUbsAdd32(acc1, in1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col1 + 32)),
                        ones);
    acc2 = MaddUbsAdd32(acc2, in1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col1 + 64)),
                        ones);
    acc3 = MaddUbsAdd32(acc3, in1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col1 + 96)),
                        ones);
  }
  for (; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const __m256i in_val = _mm256_set1_epi32(in32[c]);
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * 128;
    acc0 = MaddUbsAdd32(acc0, in_val, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 0)),
                        ones);
    acc1 = MaddUbsAdd32(acc1, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 32)), ones);
    acc2 = MaddUbsAdd32(acc2, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 64)), ones);
    acc3 = MaddUbsAdd32(acc3, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 96)), ones);
  }

  StoreRelu32FromRegs(acc0, acc1, acc2, acc3, out_a1, shift);
#endif
}

inline void AffineSparse64Relu(const int8_t* transposed_weights,
                               const int32_t* biases,
                               const uint8_t* input,
                               const uint16_t* nnz,
                               int nnz_count,
                               uint8_t* out_a1,
                               int shift) {
  const auto* in32 = reinterpret_cast<const int32_t*>(input);

#if defined(LUNA_NNUE_AVX512_VNNI)
  __m512i acc0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(biases + 0));
  __m512i acc1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(biases + 16));
  __m512i acc2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(biases + 32));
  __m512i acc3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(biases + 48));

  int idx = 0;
  for (; idx + 2 <= nnz_count; idx += 2) {
    const int c0 = nnz[idx + 0];
    const int c1 = nnz[idx + 1];
    const __m512i in0 = _mm512_set1_epi32(in32[c0]);
    const __m512i in1 = _mm512_set1_epi32(in32[c1]);
    const int8_t* col0 = transposed_weights + static_cast<size_t>(c0) * 256;
    const int8_t* col1 = transposed_weights + static_cast<size_t>(c1) * 256;
    acc0 = _mm512_dpbusd_epi32(acc0, in0, _mm512_loadu_si512(col0 + 0));
    acc1 = _mm512_dpbusd_epi32(acc1, in0, _mm512_loadu_si512(col0 + 64));
    acc2 = _mm512_dpbusd_epi32(acc2, in0, _mm512_loadu_si512(col0 + 128));
    acc3 = _mm512_dpbusd_epi32(acc3, in0, _mm512_loadu_si512(col0 + 192));
    acc0 = _mm512_dpbusd_epi32(acc0, in1, _mm512_loadu_si512(col1 + 0));
    acc1 = _mm512_dpbusd_epi32(acc1, in1, _mm512_loadu_si512(col1 + 64));
    acc2 = _mm512_dpbusd_epi32(acc2, in1, _mm512_loadu_si512(col1 + 128));
    acc3 = _mm512_dpbusd_epi32(acc3, in1, _mm512_loadu_si512(col1 + 192));
  }
  for (; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const __m512i in_val = _mm512_set1_epi32(in32[c]);
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * 256;
    acc0 = _mm512_dpbusd_epi32(acc0, in_val, _mm512_loadu_si512(col + 0));
    acc1 = _mm512_dpbusd_epi32(acc1, in_val, _mm512_loadu_si512(col + 64));
    acc2 = _mm512_dpbusd_epi32(acc2, in_val, _mm512_loadu_si512(col + 128));
    acc3 = _mm512_dpbusd_epi32(acc3, in_val, _mm512_loadu_si512(col + 192));
  }

  StoreRelu32FromRegs(_mm512_castsi512_si256(acc0), _mm512_extracti64x4_epi64(acc0, 1),
                      _mm512_castsi512_si256(acc1), _mm512_extracti64x4_epi64(acc1, 1),
                      out_a1 + 0, shift);
  StoreRelu32FromRegs(_mm512_castsi512_si256(acc2), _mm512_extracti64x4_epi64(acc2, 1),
                      _mm512_castsi512_si256(acc3), _mm512_extracti64x4_epi64(acc3, 1),
                      out_a1 + 32, shift);
#else
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 0));
  __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 8));
  __m256i acc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 16));
  __m256i acc3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 24));
  __m256i acc4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 32));
  __m256i acc5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 40));
  __m256i acc6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 48));
  __m256i acc7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases + 56));

  for (int idx = 0; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const __m256i in_val = _mm256_set1_epi32(in32[c]);
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * 256;
    acc0 = MaddUbsAdd32(acc0, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 0)), ones);
    acc1 = MaddUbsAdd32(acc1, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 32)), ones);
    acc2 = MaddUbsAdd32(acc2, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 64)), ones);
    acc3 = MaddUbsAdd32(acc3, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 96)), ones);
    acc4 = MaddUbsAdd32(acc4, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 128)), ones);
    acc5 = MaddUbsAdd32(acc5, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 160)), ones);
    acc6 = MaddUbsAdd32(acc6, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 192)), ones);
    acc7 = MaddUbsAdd32(acc7, in_val,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 224)), ones);
  }

  StoreRelu32FromRegs(acc0, acc1, acc2, acc3, out_a1 + 0, shift);
  StoreRelu32FromRegs(acc4, acc5, acc6, acc7, out_a1 + 32, shift);
#endif
}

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
      acc0 = MaddUbsAdd32(acc0, in_val,
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 0)), ones);
      acc1 = MaddUbsAdd32(acc1, in_val,
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 32)), ones);
      acc2 = MaddUbsAdd32(acc2, in_val,
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 64)), ones);
      acc3 = MaddUbsAdd32(acc3, in_val,
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + 96)), ones);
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

inline int ClippedReluWithNnz(const int16_t* in0,
                              const int16_t* in1,
                              uint8_t* out,
                              uint16_t* nnz,
                              int half_dim) {
  ClippedRelu(in0, out, half_dim);
  ClippedRelu(in1, out + half_dim, half_dim);
  const auto* in32 = reinterpret_cast<const uint32_t*>(out);
  const int chunks = (2 * half_dim) / 4;
  int count = 0;
  for (int c = 0; c < chunks; ++c) {
    if (in32[c] != 0) nnz[count++] = static_cast<uint16_t>(c);
  }
  return count;
}

inline void PairwiseRelu(const int16_t* in, uint8_t* out, int pair_dim) {
  const int16x8_t zero = vdupq_n_s16(0);
  const int16x8_t v127 = vdupq_n_s16(127);
  int i = 0;
  for (; i + 8 <= pair_dim; i += 8) {
    const int16x8_t a = vminq_s16(vmaxq_s16(vld1q_s16(in + i), zero), v127);
    const int16x8_t b = vminq_s16(vmaxq_s16(vld1q_s16(in + pair_dim + i), zero), v127);
    const uint16x8_t prod = vshrq_n_u16(vreinterpretq_u16_s16(vmulq_s16(a, b)), 7);
    vst1_u8(out + i, vqmovn_u16(prod));
  }
  for (; i < pair_dim; ++i) {
    const int a = in[i] < 0 ? 0 : (in[i] > 127 ? 127 : in[i]);
    const int b = in[pair_dim + i] < 0 ? 0 : (in[pair_dim + i] > 127 ? 127 : in[pair_dim + i]);
    out[i] = static_cast<uint8_t>((a * b) >> 7);
  }
}

inline int PairwiseReluWithNnz(const int16_t* in0,
                               const int16_t* in1,
                               uint8_t* out,
                               uint16_t* nnz,
                               int half_dim) {
  const int pair_dim = half_dim / 2;
  PairwiseRelu(in0, out, pair_dim);
  PairwiseRelu(in1, out + pair_dim, pair_dim);
  const auto* in32 = reinterpret_cast<const uint32_t*>(out);
  const int chunks = (2 * pair_dim) / 4;
  int count = 0;
  for (int c = 0; c < chunks; ++c) {
    if (in32[c] != 0) nnz[count++] = static_cast<uint16_t>(c);
  }
  return count;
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

inline void AffineSparse32Relu(const int8_t* transposed_weights,
                               const int32_t* biases,
                               const uint8_t* input,
                               const uint16_t* nnz,
                               int nnz_count,
                               uint8_t* out_a1,
                               int shift) {
#if defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc[8];
  for (int k = 0; k < 8; ++k) acc[k] = vld1q_s32(biases + k * 4);
  const auto* in32 = reinterpret_cast<const uint32_t*>(input);
  for (int idx = 0; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const int8x16_t in_val = vreinterpretq_s8_u32(vdupq_n_u32(in32[c]));
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * 128;
    for (int k = 0; k < 8; ++k) {
      acc[k] = vdotq_s32(acc[k], in_val, vld1q_s8(col + k * 16));
    }
  }
  alignas(16) int32_t tmp[32];
  for (int k = 0; k < 8; ++k) vst1q_s32(tmp + k * 4, acc[k]);
  ClippedRelu32(tmp, out_a1, 32, shift);
#else
  reference::AffineSparse32Relu(transposed_weights, biases, input, nnz, nnz_count, out_a1, shift);
#endif
}

inline void AffineSparse64Relu(const int8_t* transposed_weights,
                               const int32_t* biases,
                               const uint8_t* input,
                               const uint16_t* nnz,
                               int nnz_count,
                               uint8_t* out_a1,
                               int shift) {
#if defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc[16];
  for (int k = 0; k < 16; ++k) acc[k] = vld1q_s32(biases + k * 4);
  const auto* in32 = reinterpret_cast<const uint32_t*>(input);
  for (int idx = 0; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const int8x16_t in_val = vreinterpretq_s8_u32(vdupq_n_u32(in32[c]));
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * 256;
    for (int k = 0; k < 16; ++k) {
      acc[k] = vdotq_s32(acc[k], in_val, vld1q_s8(col + k * 16));
    }
  }
  alignas(16) int32_t tmp[64];
  for (int k = 0; k < 16; ++k) vst1q_s32(tmp + k * 4, acc[k]);
  ClippedRelu32(tmp, out_a1, 64, shift);
#else
  reference::AffineSparse64Relu(transposed_weights, biases, input, nnz, nnz_count, out_a1, shift);
#endif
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
using reference::AffineSparse32Relu;
using reference::AffineSparse64Relu;
using reference::ClippedRelu;
using reference::ClippedRelu32;
using reference::ClippedReluWithNnz;
using reference::PairwiseRelu;
using reference::PairwiseReluWithNnz;
using reference::RefreshRows;
using reference::SubRow;
using reference::UpdateSub2Add2;
using reference::UpdateSubAdd;

#endif

}  // namespace luna::nnue
