#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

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

// Single-pass Finny delta apply: updates `cache_acc` in place with all removed
// and added feature rows and mirrors the result into `dst` without a second pass.
inline void UpdateMultiRows(int16_t* dst,
                            int16_t* cache_acc,
                            const int16_t* const* removed,
                            int rem_n,
                            const int16_t* const* added,
                            int add_n,
                            int dim) {
  for (int i = 0; i < dim; ++i) {
    int16_t v = cache_acc[i];
    for (int k = 0; k < rem_n; ++k) v = static_cast<int16_t>(v - removed[k][i]);
    for (int k = 0; k < add_n; ++k) v = static_cast<int16_t>(v + added[k][i]);
    cache_acc[i] = v;
    dst[i] = v;
  }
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

inline void UpdateMultiRows(int16_t* dst,
                            int16_t* cache_acc,
                            const int16_t* const* removed,
                            int rem_n,
                            const int16_t* const* added,
                            int add_n,
                            int dim) {
  int i = 0;
#if defined(LUNA_NNUE_AVX512_VNNI)
  for (; i + 256 <= dim; i += 256) {
    __m512i r[8];
    for (int j = 0; j < 8; ++j)
      r[j] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(cache_acc + i + j * 32));
    for (int k = 0; k < rem_n; ++k) {
      const int16_t* row = removed[k] + i;
      for (int j = 0; j < 8; ++j)
        r[j] = _mm512_sub_epi16(
            r[j], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + j * 32)));
    }
    for (int k = 0; k < add_n; ++k) {
      const int16_t* row = added[k] + i;
      for (int j = 0; j < 8; ++j)
        r[j] = _mm512_add_epi16(
            r[j], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + j * 32)));
    }
    for (int j = 0; j < 8; ++j) {
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(cache_acc + i + j * 32), r[j]);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i + j * 32), r[j]);
    }
  }
#endif
  for (; i + 128 <= dim; i += 128) {
    __m256i r[8];
    for (int j = 0; j < 8; ++j)
      r[j] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cache_acc + i + j * 16));
    for (int k = 0; k < rem_n; ++k) {
      const int16_t* row = removed[k] + i;
      for (int j = 0; j < 8; ++j)
        r[j] = _mm256_sub_epi16(
            r[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j * 16)));
    }
    for (int k = 0; k < add_n; ++k) {
      const int16_t* row = added[k] + i;
      for (int j = 0; j < 8; ++j)
        r[j] = _mm256_add_epi16(
            r[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j * 16)));
    }
    for (int j = 0; j < 8; ++j) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(cache_acc + i + j * 16), r[j]);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + j * 16), r[j]);
    }
  }
  for (; i < dim; ++i) {
    int16_t v = cache_acc[i];
    for (int k = 0; k < rem_n; ++k) v = static_cast<int16_t>(v - removed[k][i]);
    for (int k = 0; k < add_n; ++k) v = static_cast<int16_t>(v + added[k][i]);
    cache_acc[i] = v;
    dst[i] = v;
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
  // Use 16 of ARM64's 32 NEON registers (128 int16 = 2 passes for 256).
  for (; i + 128 <= dim; i += 128) {
    int16x8_t r[16];
    for (int j = 0; j < 16; ++j) r[j] = vld1q_s16(bias + i + j * 8);
    for (int k = 0; k < count; ++k) {
      const int16_t* row = rows[k] + i;
      for (int j = 0; j < 16; ++j) r[j] = vaddq_s16(r[j], vld1q_s16(row + j * 8));
    }
    for (int j = 0; j < 16; ++j) vst1q_s16(half + i + j * 8, r[j]);
  }
  for (; i + 64 <= dim; i += 64) {
    int16x8_t r[8];
    for (int j = 0; j < 8; ++j) r[j] = vld1q_s16(bias + i + j * 8);
    for (int k = 0; k < count; ++k) {
      const int16_t* row = rows[k] + i;
      for (int j = 0; j < 8; ++j) r[j] = vaddq_s16(r[j], vld1q_s16(row + j * 8));
    }
    for (int j = 0; j < 8; ++j) vst1q_s16(half + i + j * 8, r[j]);
  }
  for (; i < dim; ++i) {
    int16_t sum = bias[i];
    for (int k = 0; k < count; ++k) sum = static_cast<int16_t>(sum + rows[k][i]);
    half[i] = sum;
  }
}

inline void UpdateMultiRows(int16_t* __restrict dst,
                            int16_t* __restrict cache_acc,
                            const int16_t* const* __restrict removed,
                            int rem_n,
                            const int16_t* const* __restrict added,
                            int add_n,
                            int dim) {
  int i = 0;
  for (; i + 128 <= dim; i += 128) {
    int16x8_t r[16];
    for (int j = 0; j < 16; ++j) r[j] = vld1q_s16(cache_acc + i + j * 8);
    for (int k = 0; k < rem_n; ++k) {
      const int16_t* row = removed[k] + i;
      for (int j = 0; j < 16; ++j) r[j] = vsubq_s16(r[j], vld1q_s16(row + j * 8));
    }
    for (int k = 0; k < add_n; ++k) {
      const int16_t* row = added[k] + i;
      for (int j = 0; j < 16; ++j) r[j] = vaddq_s16(r[j], vld1q_s16(row + j * 8));
    }
    for (int j = 0; j < 16; ++j) {
      vst1q_s16(cache_acc + i + j * 8, r[j]);
      vst1q_s16(dst + i + j * 8, r[j]);
    }
  }
  for (; i + 64 <= dim; i += 64) {
    int16x8_t r[8];
    for (int j = 0; j < 8; ++j) r[j] = vld1q_s16(cache_acc + i + j * 8);
    for (int k = 0; k < rem_n; ++k) {
      const int16_t* row = removed[k] + i;
      for (int j = 0; j < 8; ++j) r[j] = vsubq_s16(r[j], vld1q_s16(row + j * 8));
    }
    for (int k = 0; k < add_n; ++k) {
      const int16_t* row = added[k] + i;
      for (int j = 0; j < 8; ++j) r[j] = vaddq_s16(r[j], vld1q_s16(row + j * 8));
    }
    for (int j = 0; j < 8; ++j) {
      vst1q_s16(cache_acc + i + j * 8, r[j]);
      vst1q_s16(dst + i + j * 8, r[j]);
    }
  }
  for (; i < dim; ++i) {
    int16_t v = cache_acc[i];
    for (int k = 0; k < rem_n; ++k) v = static_cast<int16_t>(v - removed[k][i]);
    for (int k = 0; k < add_n; ++k) v = static_cast<int16_t>(v + added[k][i]);
    cache_acc[i] = v;
    dst[i] = v;
  }
}

namespace detail {

// 256-entry lookup table mapping an 8-bit non-zero chunk mask to up to 8
// packed uint8_t relative chunk offsets (0..7) and their population count.
struct alignas(64) NnzLut8 {
  uint8_t indices[256][8];
  uint8_t popcnt[256];
};

constexpr NnzLut8 BuildNnzLut8() {
  NnzLut8 lut{};
  for (int m = 0; m < 256; ++m) {
    int c = 0;
    for (int b = 0; b < 8; ++b) {
      if ((m >> b) & 1) lut.indices[m][c++] = static_cast<uint8_t>(b);
    }
    lut.popcnt[m] = static_cast<uint8_t>(c);
    while (c < 8) lut.indices[m][c++] = 0;
  }
  return lut;
}

alignas(64) inline constexpr NnzLut8 kNnzLut8 = BuildNnzLut8();

// Extracts an 8-bit mask of non-zero 4-byte chunks across two 16-byte vectors
// (chunks 0..3 in v0, chunks 4..7 in v1) without horizontal NEON reductions.
inline uint32_t Mask8NonZero(uint8x16_t v0, uint8x16_t v1) {
  const uint32x4_t nz0 = vtstq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v0));
  const uint32x4_t nz1 = vtstq_u32(vreinterpretq_u32_u8(v1), vreinterpretq_u32_u8(v1));
  const uint8x8_t m8 = vmovn_u16(vcombine_u16(vmovn_u32(nz0), vmovn_u32(nz1)));
  const uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(m8), 0) & 0x0101010101010101ULL;
  return static_cast<uint32_t>((bits * 0x0102040810204080ULL) >> 56);
}

inline uint8x16_t ClippedRelu16(const int16_t* in, int8x16_t zero) {
  const int8x16_t packed =
      vcombine_s8(vqmovn_s16(vld1q_s16(in)), vqmovn_s16(vld1q_s16(in + 8)));
  return vreinterpretq_u8_s8(vmaxq_s8(packed, zero));
}

inline uint8x16_t PairwiseRelu16(const int16_t* in, int pair_dim, int8x16_t zero) {
  const uint8x16_t ua = ClippedRelu16(in, zero);
  const uint8x16_t ub = ClippedRelu16(in + pair_dim, zero);
  const uint8x8_t lo = vshrn_n_u16(vmull_u8(vget_low_u8(ua), vget_low_u8(ub)), 7);
  const uint8x8_t hi = vshrn_n_u16(vmull_high_u8(ua, ub), 7);
  return vcombine_u8(lo, hi);
}

template <int Shift>
inline int8x16_t Relu32From4Regs(int32x4_t v0, int32x4_t v1, int32x4_t v2, int32x4_t v3) {
  const int16x8_t h0 = vcombine_s16(vqshrn_n_s32(v0, Shift), vqshrn_n_s32(v1, Shift));
  const int16x8_t h1 = vcombine_s16(vqshrn_n_s32(v2, Shift), vqshrn_n_s32(v3, Shift));
  return vmaxq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vdupq_n_s8(0));
}

inline void StoreNnz16(uint16_t* nnz, int& count, int max_chunks, uint32_t mask, int base_chunk) {
  const int n = kNnzLut8.popcnt[mask];
  if (count + 8 <= max_chunks) {
    const uint16x8_t rel = vmovl_u8(vld1_u8(kNnzLut8.indices[mask]));
    vst1q_u16(nnz + count, vaddq_u16(rel, vdupq_n_u16(static_cast<uint16_t>(base_chunk))));
    count += n;
  } else {
    for (int k = 0; k < n; ++k) {
      nnz[count++] = static_cast<uint16_t>(base_chunk + kNnzLut8.indices[mask][k]);
    }
  }
}

#if defined(__ARM_FEATURE_DOTPROD)
inline int32x4_t Dot4(int32x4_t acc, int8x16_t a, int8x16_t b) {
  return vdotq_s32(acc, a, b);
}
#else
inline int32x4_t Dot4(int32x4_t acc, int8x16_t a, int8x16_t b) {
  acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
  return vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
}
#endif

}  // namespace detail

inline void ClippedRelu(const int16_t* in, uint8_t* out, int dim) {
  const int8x16_t zero = vdupq_n_s8(0);
  int i = 0;
  for (; i + 16 <= dim; i += 16) {
    vst1q_u8(out + i, detail::ClippedRelu16(in + i, zero));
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
  const int8x16_t zero = vdupq_n_s8(0);
  const int max_chunks = (2 * half_dim) / 4;
  int count = 0;
  auto process_half = [&](const int16_t* src, uint8_t* dst, int base_chunk) {
    int i = 0;
    for (; i + 32 <= half_dim; i += 32) {
      const uint8x16_t v0 = detail::ClippedRelu16(src + i, zero);
      const uint8x16_t v1 = detail::ClippedRelu16(src + i + 16, zero);
      vst1q_u8(dst + i, v0);
      vst1q_u8(dst + i + 16, v1);
      const uint32_t mask = detail::Mask8NonZero(v0, v1);
      detail::StoreNnz16(nnz, count, max_chunks, mask, base_chunk + (i >> 2));
    }
    for (; i < half_dim; ++i) {
      const int v = src[i];
      dst[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
    }
    for (int c = (i & ~31) / 4; c < half_dim / 4; ++c) {
      if ((dst[4 * c] | dst[4 * c + 1] | dst[4 * c + 2] | dst[4 * c + 3]) != 0) {
        nnz[count++] = static_cast<uint16_t>(base_chunk + c);
      }
    }
  };
  process_half(in0, out, 0);
  process_half(in1, out + half_dim, half_dim >> 2);
  return count;
}

// Branchless single-pass ClippedReLU + uint8_t NNZ extraction.
// Requires half_dim % 32 == 0, (2 * half_dim) / 4 <= 256, and nnz padded by +8 bytes.
inline int ClippedReluWithNnzU8(const int16_t* __restrict in0,
                                const int16_t* __restrict in1,
                                uint8_t* __restrict out,
                                uint8_t* __restrict nnz,
                                int half_dim) {
  const int8x16_t zero = vdupq_n_s8(0);
  int count = 0;
  auto process_half = [&](const int16_t* __restrict src, uint8_t* __restrict dst,
                          uint8_t base_chunk) {
    uint8x8_t base_vec = vdup_n_u8(base_chunk);
    const uint8x8_t step8 = vdup_n_u8(8);
    for (int i = 0; i < half_dim; i += 32) {
      const uint8x16_t v0 = detail::ClippedRelu16(src + i, zero);
      const uint8x16_t v1 = detail::ClippedRelu16(src + i + 16, zero);
      vst1q_u8(dst + i, v0);
      vst1q_u8(dst + i + 16, v1);
      const uint32_t mask = detail::Mask8NonZero(v0, v1);
      vst1_u8(nnz + count, vadd_u8(vld1_u8(detail::kNnzLut8.indices[mask]), base_vec));
      count += detail::kNnzLut8.popcnt[mask];
      base_vec = vadd_u8(base_vec, step8);
    }
  };
  process_half(in0, out, 0);
  process_half(in1, out + half_dim, static_cast<uint8_t>(half_dim >> 2));
  return count;
}

inline void PairwiseRelu(const int16_t* in, uint8_t* out, int pair_dim) {
  const int8x16_t zero = vdupq_n_s8(0);
  int i = 0;
  for (; i + 16 <= pair_dim; i += 16) {
    vst1q_u8(out + i, detail::PairwiseRelu16(in + i, pair_dim, zero));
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
  const int8x16_t zero = vdupq_n_s8(0);
  const int max_chunks = (2 * pair_dim) / 4;
  int count = 0;
  auto process_half = [&](const int16_t* src, uint8_t* dst, int base_chunk) {
    int i = 0;
    for (; i + 32 <= pair_dim; i += 32) {
      const uint8x16_t v0 = detail::PairwiseRelu16(src + i, pair_dim, zero);
      const uint8x16_t v1 = detail::PairwiseRelu16(src + i + 16, pair_dim, zero);
      vst1q_u8(dst + i, v0);
      vst1q_u8(dst + i + 16, v1);
      const uint32_t mask = detail::Mask8NonZero(v0, v1);
      detail::StoreNnz16(nnz, count, max_chunks, mask, base_chunk + (i >> 2));
    }
    for (; i < pair_dim; ++i) {
      const int a = src[i] < 0 ? 0 : (src[i] > 127 ? 127 : src[i]);
      const int b = src[pair_dim + i] < 0 ? 0 : (src[pair_dim + i] > 127 ? 127 : src[pair_dim + i]);
      dst[i] = static_cast<uint8_t>((a * b) >> 7);
    }
    for (int c = (i & ~31) / 4; c < pair_dim / 4; ++c) {
      if ((dst[4 * c] | dst[4 * c + 1] | dst[4 * c + 2] | dst[4 * c + 3]) != 0) {
        nnz[count++] = static_cast<uint16_t>(base_chunk + c);
      }
    }
  };
  process_half(in0, out, 0);
  process_half(in1, out + pair_dim, pair_dim >> 2);
  return count;
}

// Branchless single-pass PairwiseReLU + uint8_t NNZ extraction.
// Requires (half_dim / 2) % 32 == 0, half_dim / 4 <= 256, and nnz padded by +8 bytes.
inline int PairwiseReluWithNnzU8(const int16_t* __restrict in0,
                                 const int16_t* __restrict in1,
                                 uint8_t* __restrict out,
                                 uint8_t* __restrict nnz,
                                 int half_dim) {
  const int pair_dim = half_dim / 2;
  const int8x16_t zero = vdupq_n_s8(0);
  int count = 0;
  auto process_half = [&](const int16_t* __restrict src, uint8_t* __restrict dst,
                          uint8_t base_chunk) {
    uint8x8_t base_vec = vdup_n_u8(base_chunk);
    const uint8x8_t step8 = vdup_n_u8(8);
    for (int i = 0; i < pair_dim; i += 32) {
      const uint8x16_t v0 = detail::PairwiseRelu16(src + i, pair_dim, zero);
      const uint8x16_t v1 = detail::PairwiseRelu16(src + i + 16, pair_dim, zero);
      vst1q_u8(dst + i, v0);
      vst1q_u8(dst + i + 16, v1);
      const uint32_t mask = detail::Mask8NonZero(v0, v1);
      vst1_u8(nnz + count, vadd_u8(vld1_u8(detail::kNnzLut8.indices[mask]), base_vec));
      count += detail::kNnzLut8.popcnt[mask];
      base_vec = vadd_u8(base_vec, step8);
    }
  };
  process_half(in0, out, 0);
  process_half(in1, out + pair_dim, static_cast<uint8_t>(pair_dim >> 2));
  return count;
}

inline void ClippedRelu32(const int32_t* in, uint8_t* out, int dim, int shift) {
  int i = 0;
  if (shift == 6) {
    for (; i + 16 <= dim; i += 16) {
      const int8x16_t v = detail::Relu32From4Regs<6>(
          vld1q_s32(in + i + 0), vld1q_s32(in + i + 4), vld1q_s32(in + i + 8),
          vld1q_s32(in + i + 12));
      vst1q_u8(out + i, vreinterpretq_u8_s8(v));
    }
  } else if (shift == 7) {
    for (; i + 16 <= dim; i += 16) {
      const int8x16_t v = detail::Relu32From4Regs<7>(
          vld1q_s32(in + i + 0), vld1q_s32(in + i + 4), vld1q_s32(in + i + 8),
          vld1q_s32(in + i + 12));
      vst1q_u8(out + i, vreinterpretq_u8_s8(v));
    }
  } else {
    const int8x16_t zero = vdupq_n_s8(0);
    const int32x4_t neg_shift = vdupq_n_s32(-shift);
    for (; i + 16 <= dim; i += 16) {
      const int16x8_t p0 = vcombine_s16(vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 0), neg_shift)),
                                        vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 4), neg_shift)));
      const int16x8_t p1 = vcombine_s16(vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 8), neg_shift)),
                                        vqmovn_s32(vshlq_s32(vld1q_s32(in + i + 12), neg_shift)));
      const int8x16_t packed = vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
      vst1q_u8(out + i, vreinterpretq_u8_s8(vmaxq_s8(packed, zero)));
    }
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
  int o = 0;
  if ((in_dim & 15) == 0) {
    for (; o + 4 <= out_dim; o += 4) {
      const int8_t* r0 = weights + static_cast<size_t>(o + 0) * in_dim;
      const int8_t* r1 = weights + static_cast<size_t>(o + 1) * in_dim;
      const int8_t* r2 = weights + static_cast<size_t>(o + 2) * in_dim;
      const int8_t* r3 = weights + static_cast<size_t>(o + 3) * in_dim;
      int32x4_t a0 = vdupq_n_s32(0);
      int32x4_t a1 = vdupq_n_s32(0);
      int32x4_t a2 = vdupq_n_s32(0);
      int32x4_t a3 = vdupq_n_s32(0);
      for (int i = 0; i < in_dim; i += 16) {
        const int8x16_t in_v = vld1q_s8(reinterpret_cast<const int8_t*>(input + i));
        a0 = detail::Dot4(a0, in_v, vld1q_s8(r0 + i));
        a1 = detail::Dot4(a1, in_v, vld1q_s8(r1 + i));
        a2 = detail::Dot4(a2, in_v, vld1q_s8(r2 + i));
        a3 = detail::Dot4(a3, in_v, vld1q_s8(r3 + i));
      }
      const int32x4_t sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
      vst1q_s32(output + o, vaddq_s32(sums, vld1q_s32(biases + o)));
    }
  }

  for (; o < out_dim; ++o) {
    const int8_t* row = weights + static_cast<size_t>(o) * in_dim;
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 32 <= in_dim; i += 32) {
      acc0 = detail::Dot4(acc0, vld1q_s8(reinterpret_cast<const int8_t*>(input + i)),
                          vld1q_s8(row + i));
      acc1 = detail::Dot4(acc1, vld1q_s8(reinterpret_cast<const int8_t*>(input + i + 16)),
                          vld1q_s8(row + i + 16));
    }
    for (; i + 16 <= in_dim; i += 16) {
      acc0 = detail::Dot4(acc0, vld1q_s8(reinterpret_cast<const int8_t*>(input + i)),
                          vld1q_s8(row + i));
    }
    int32_t sum = biases[o] + vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; i < in_dim; ++i) sum += row[i] * input[i];
    output[o] = sum;
  }
}

#if defined(__ARM_FEATURE_DOTPROD)
#if defined(__GNUC__) || defined(__clang__)
#define LUNA_NEON_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define LUNA_NEON_ALWAYS_INLINE inline
#endif

namespace detail {

template <int kAccCount, typename IndexT>
LUNA_NEON_ALWAYS_INLINE std::array<int32x4_t, kAccCount> AccumulateSparseL1(
    const int8_t* __restrict transposed_weights,
    const int32_t* __restrict biases,
    const uint32_t* __restrict in32,
    const IndexT* __restrict nnz,
    int nnz_count) {
  static_assert(kAccCount == 8 || kAccCount == 16);
  constexpr size_t kColBytes = static_cast<size_t>(kAccCount) * 16;

  int32x4_t a0 = vld1q_s32(biases + 0);
  int32x4_t a1 = vld1q_s32(biases + 4);
  int32x4_t a2 = vld1q_s32(biases + 8);
  int32x4_t a3 = vld1q_s32(biases + 12);
  int32x4_t a4 = vld1q_s32(biases + 16);
  int32x4_t a5 = vld1q_s32(biases + 20);
  int32x4_t a6 = vld1q_s32(biases + 24);
  int32x4_t a7 = vld1q_s32(biases + 28);
  int32x4_t a8{}, a9{}, a10{}, a11{}, a12{}, a13{}, a14{}, a15{};
  if constexpr (kAccCount == 16) {
    a8 = vld1q_s32(biases + 32);
    a9 = vld1q_s32(biases + 36);
    a10 = vld1q_s32(biases + 40);
    a11 = vld1q_s32(biases + 44);
    a12 = vld1q_s32(biases + 48);
    a13 = vld1q_s32(biases + 52);
    a14 = vld1q_s32(biases + 56);
    a15 = vld1q_s32(biases + 60);
  }

  auto apply_lane = [&](const int8_t* col, int8x16_t inv, auto lane_tag) {
    constexpr int lane = decltype(lane_tag)::value;
    a0 = vdotq_laneq_s32(a0, vld1q_s8(col + 0), inv, lane);
    a1 = vdotq_laneq_s32(a1, vld1q_s8(col + 16), inv, lane);
    a2 = vdotq_laneq_s32(a2, vld1q_s8(col + 32), inv, lane);
    a3 = vdotq_laneq_s32(a3, vld1q_s8(col + 48), inv, lane);
    a4 = vdotq_laneq_s32(a4, vld1q_s8(col + 64), inv, lane);
    a5 = vdotq_laneq_s32(a5, vld1q_s8(col + 80), inv, lane);
    a6 = vdotq_laneq_s32(a6, vld1q_s8(col + 96), inv, lane);
    a7 = vdotq_laneq_s32(a7, vld1q_s8(col + 112), inv, lane);
    if constexpr (kAccCount == 16) {
      a8 = vdotq_laneq_s32(a8, vld1q_s8(col + 128), inv, lane);
      a9 = vdotq_laneq_s32(a9, vld1q_s8(col + 144), inv, lane);
      a10 = vdotq_laneq_s32(a10, vld1q_s8(col + 160), inv, lane);
      a11 = vdotq_laneq_s32(a11, vld1q_s8(col + 176), inv, lane);
      a12 = vdotq_laneq_s32(a12, vld1q_s8(col + 192), inv, lane);
      a13 = vdotq_laneq_s32(a13, vld1q_s8(col + 208), inv, lane);
      a14 = vdotq_laneq_s32(a14, vld1q_s8(col + 224), inv, lane);
      a15 = vdotq_laneq_s32(a15, vld1q_s8(col + 240), inv, lane);
    }
  };

  int idx = 0;
  for (; idx + 4 <= nnz_count; idx += 4) {
    const int c0 = nnz[idx + 0];
    const int c1 = nnz[idx + 1];
    const int c2 = nnz[idx + 2];
    const int c3 = nnz[idx + 3];
    uint32x4_t in_u32 = vdupq_n_u32(in32[c0]);
    in_u32 = vsetq_lane_u32(in32[c1], in_u32, 1);
    in_u32 = vsetq_lane_u32(in32[c2], in_u32, 2);
    in_u32 = vsetq_lane_u32(in32[c3], in_u32, 3);
    const int8x16_t in_v = vreinterpretq_s8_u32(in_u32);
    apply_lane(transposed_weights + static_cast<size_t>(c0) * kColBytes, in_v,
               std::integral_constant<int, 0>{});
    apply_lane(transposed_weights + static_cast<size_t>(c1) * kColBytes, in_v,
               std::integral_constant<int, 1>{});
    apply_lane(transposed_weights + static_cast<size_t>(c2) * kColBytes, in_v,
               std::integral_constant<int, 2>{});
    apply_lane(transposed_weights + static_cast<size_t>(c3) * kColBytes, in_v,
               std::integral_constant<int, 3>{});
  }
  for (; idx < nnz_count; ++idx) {
    const int c = nnz[idx];
    const int8x16_t in_val = vreinterpretq_s8_u32(vdupq_n_u32(in32[c]));
    const int8_t* col = transposed_weights + static_cast<size_t>(c) * kColBytes;
    a0 = vdotq_s32(a0, in_val, vld1q_s8(col + 0));
    a1 = vdotq_s32(a1, in_val, vld1q_s8(col + 16));
    a2 = vdotq_s32(a2, in_val, vld1q_s8(col + 32));
    a3 = vdotq_s32(a3, in_val, vld1q_s8(col + 48));
    a4 = vdotq_s32(a4, in_val, vld1q_s8(col + 64));
    a5 = vdotq_s32(a5, in_val, vld1q_s8(col + 80));
    a6 = vdotq_s32(a6, in_val, vld1q_s8(col + 96));
    a7 = vdotq_s32(a7, in_val, vld1q_s8(col + 112));
    if constexpr (kAccCount == 16) {
      a8 = vdotq_s32(a8, in_val, vld1q_s8(col + 128));
      a9 = vdotq_s32(a9, in_val, vld1q_s8(col + 144));
      a10 = vdotq_s32(a10, in_val, vld1q_s8(col + 160));
      a11 = vdotq_s32(a11, in_val, vld1q_s8(col + 176));
      a12 = vdotq_s32(a12, in_val, vld1q_s8(col + 192));
      a13 = vdotq_s32(a13, in_val, vld1q_s8(col + 208));
      a14 = vdotq_s32(a14, in_val, vld1q_s8(col + 224));
      a15 = vdotq_s32(a15, in_val, vld1q_s8(col + 240));
    }
  }

  if constexpr (kAccCount == 8) {
    return {a0, a1, a2, a3, a4, a5, a6, a7};
  } else {
    return {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15};
  }
}

template <int kOutVecs>
LUNA_NEON_ALWAYS_INLINE void StoreRelu32Vecs(const std::array<int32x4_t, kOutVecs * 4>& acc,
                                             uint8_t* out,
                                             int shift) {
  if (shift == 7) {
    for (int g = 0; g < kOutVecs; ++g) {
      vst1q_u8(out + g * 16,
               vreinterpretq_u8_s8(Relu32From4Regs<7>(
                   acc[g * 4 + 0], acc[g * 4 + 1], acc[g * 4 + 2], acc[g * 4 + 3])));
    }
  } else if (shift == 6) {
    for (int g = 0; g < kOutVecs; ++g) {
      vst1q_u8(out + g * 16,
               vreinterpretq_u8_s8(Relu32From4Regs<6>(
                   acc[g * 4 + 0], acc[g * 4 + 1], acc[g * 4 + 2], acc[g * 4 + 3])));
    }
  } else {
    alignas(16) int32_t tmp[kOutVecs * 16];
    for (int k = 0; k < kOutVecs * 4; ++k) vst1q_s32(tmp + k * 4, acc[k]);
    ClippedRelu32(tmp, out, kOutVecs * 16, shift);
  }
}

}  // namespace detail
#endif

inline void AffineSparse32Relu(const int8_t* transposed_weights,
                               const int32_t* biases,
                               const uint8_t* input,
                               const uint16_t* nnz,
                               int nnz_count,
                               uint8_t* out_a1,
                               int shift) {
#if defined(__ARM_FEATURE_DOTPROD)
  const auto acc = detail::AccumulateSparseL1<8>(
      transposed_weights, biases, reinterpret_cast<const uint32_t*>(input), nnz, nnz_count);
  detail::StoreRelu32Vecs<2>(acc, out_a1, shift);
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
  const auto acc = detail::AccumulateSparseL1<16>(
      transposed_weights, biases, reinterpret_cast<const uint32_t*>(input), nnz, nnz_count);
  detail::StoreRelu32Vecs<4>(acc, out_a1, shift);
#else
  reference::AffineSparse64Relu(transposed_weights, biases, input, nnz, nnz_count, out_a1, shift);
#endif
}

// Fully fused NEON dotprod propagation: keeps L1 and L2 activations in NEON
// registers straight through to the output dot product with zero stack spills
// between layers and branchless uint8_t NNZ extraction.
#if defined(__ARM_FEATURE_DOTPROD)
template <int TransformedDim, int L1OutDim, int L2OutDim, bool Pairwise, bool SkipL1>
LUNA_NEON_ALWAYS_INLINE int32_t PropagateFusedNeonDotprod(const int16_t* __restrict stm_half,
                                                          const int16_t* __restrict opp_half,
                                                          const int8_t* __restrict l1_sparse_w,
                                                          const int32_t* __restrict l1_bias,
                                                          const int8_t* __restrict l2_w,
                                                          const int32_t* __restrict l2_bias,
                                                          const int8_t* __restrict l3_w,
                                                          int32_t l3_bias,
                                                          int l1_shift) {
  constexpr int kEffL1In = Pairwise ? TransformedDim : (TransformedDim * 2);
  constexpr int kL1Accs = L1OutDim / 4;
  constexpr int kL1Vecs = L1OutDim / 16;
  constexpr int kL2Vecs = L2OutDim / 16;

  alignas(kSimdAlignment) uint8_t input[kEffL1In];
  alignas(16) uint8_t nnz[kEffL1In / 4 + 8];
  const int nnz_count = Pairwise ? PairwiseReluWithNnzU8(stm_half, opp_half, input, nnz, TransformedDim)
                                 : ClippedReluWithNnzU8(stm_half, opp_half, input, nnz, TransformedDim);

  const auto acc = detail::AccumulateSparseL1<kL1Accs>(
      l1_sparse_w, l1_bias, reinterpret_cast<const uint32_t*>(input), nnz, nnz_count);

  int8x16_t a1[kL1Vecs];
  if (l1_shift == 7) {
    for (int g = 0; g < kL1Vecs; ++g) {
      a1[g] = detail::Relu32From4Regs<7>(acc[g * 4 + 0], acc[g * 4 + 1], acc[g * 4 + 2],
                                         acc[g * 4 + 3]);
    }
  } else {
    for (int g = 0; g < kL1Vecs; ++g) {
      a1[g] = detail::Relu32From4Regs<6>(acc[g * 4 + 0], acc[g * 4 + 1], acc[g * 4 + 2],
                                         acc[g * 4 + 3]);
    }
  }

  auto l2_block4 = [&](int o) -> int32x4_t {
    const int8_t* r0 = l2_w + static_cast<size_t>(o + 0) * L1OutDim;
    const int8_t* r1 = l2_w + static_cast<size_t>(o + 1) * L1OutDim;
    const int8_t* r2 = l2_w + static_cast<size_t>(o + 2) * L1OutDim;
    const int8_t* r3 = l2_w + static_cast<size_t>(o + 3) * L1OutDim;
    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), a1[0], vld1q_s8(r0));
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), a1[0], vld1q_s8(r1));
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), a1[0], vld1q_s8(r2));
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), a1[0], vld1q_s8(r3));
    for (int g = 1; g < kL1Vecs; ++g) {
      s0 = vdotq_s32(s0, a1[g], vld1q_s8(r0 + g * 16));
      s1 = vdotq_s32(s1, a1[g], vld1q_s8(r1 + g * 16));
      s2 = vdotq_s32(s2, a1[g], vld1q_s8(r2 + g * 16));
      s3 = vdotq_s32(s3, a1[g], vld1q_s8(r3 + g * 16));
    }
    const int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
    return vaddq_s32(sums, vld1q_s32(l2_bias + o));
  };

  int8x16_t a2[kL2Vecs];
  for (int g = 0; g < kL2Vecs; ++g) {
    const int base = g * 16;
    a2[g] = detail::Relu32From4Regs<6>(l2_block4(base + 0), l2_block4(base + 4),
                                       l2_block4(base + 8), l2_block4(base + 12));
  }

  int32x4_t out0 = vdotq_s32(vdupq_n_s32(0), a2[0], vld1q_s8(l3_w + 0));
  int32x4_t out1 = vdotq_s32(vdupq_n_s32(0), a2[1], vld1q_s8(l3_w + 16));
  for (int g = 2; g < kL2Vecs; g += 2) {
    out0 = vdotq_s32(out0, a2[g + 0], vld1q_s8(l3_w + (g + 0) * 16));
    out1 = vdotq_s32(out1, a2[g + 1], vld1q_s8(l3_w + (g + 1) * 16));
  }
  if constexpr (SkipL1) {
    const int8_t* skip_w = l3_w + L2OutDim;
    for (int g = 0; g < kL1Vecs; g += 2) {
      out0 = vdotq_s32(out0, a1[g + 0], vld1q_s8(skip_w + (g + 0) * 16));
      out1 = vdotq_s32(out1, a1[g + 1], vld1q_s8(skip_w + (g + 1) * 16));
    }
  }
  return l3_bias + vaddvq_s32(vaddq_s32(out0, out1));
}
#endif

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
using reference::UpdateMultiRows;
using reference::UpdateSub2Add2;
using reference::UpdateSubAdd;

#endif

}  // namespace luna::nnue
