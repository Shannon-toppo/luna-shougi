#include "nnue/network.hpp"

#include <array>
#include <cstring>
#include <istream>
#include <ostream>

namespace luna::nnue {
namespace {

constexpr size_t kFeatureWeightCount = static_cast<size_t>(kFeatureDimensions) * kTransformedDim;

uint32_t ReadU32(const unsigned char* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void WriteU32(unsigned char* p, uint32_t value) {
  p[0] = static_cast<unsigned char>(value & 0xFF);
  p[1] = static_cast<unsigned char>((value >> 8) & 0xFF);
  p[2] = static_cast<unsigned char>((value >> 16) & 0xFF);
  p[3] = static_cast<unsigned char>((value >> 24) & 0xFF);
}

template <typename T>
bool ReadBuffer(std::istream& in, AlignedBuffer<T>& buffer) {
  in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.Bytes()));
  return static_cast<size_t>(in.gcount()) == buffer.Bytes();
}

template <typename T>
bool WriteBuffer(std::ostream& out, const AlignedBuffer<T>& buffer) {
  out.write(reinterpret_cast<const char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.Bytes()));
  return static_cast<bool>(out);
}

}  // namespace

void Weights::Allocate(int l1_out_dim, int l2_out_dim, uint32_t flags) {
  l1_out = l1_out_dim;
  l2_out = l2_out_dim;
  arch_flags = flags;
  const int l1_in = L1In();
  const int l3_in = L3In();

  ft_weight.Resize(kFeatureWeightCount);
  ft_bias.Resize(kTransformedDim);
  l1_weight.Resize(static_cast<size_t>(l1_out) * l1_in);
  l1_weight_sparse.Resize(static_cast<size_t>(l1_out) * l1_in);
  l1_bias.Resize(static_cast<size_t>(l1_out));
  l2_weight.Resize(static_cast<size_t>(l2_out) * l1_out);
  l2_bias.Resize(static_cast<size_t>(l2_out));
  l3_weight.Resize(static_cast<size_t>(l3_in));
  l3_bias.Resize(1);

  std::memset(ft_weight.data(), 0, ft_weight.Bytes());
  std::memset(ft_bias.data(), 0, ft_bias.Bytes());
  std::memset(l1_weight.data(), 0, l1_weight.Bytes());
  std::memset(l1_weight_sparse.data(), 0, l1_weight_sparse.Bytes());
  std::memset(l1_bias.data(), 0, l1_bias.Bytes());
  std::memset(l2_weight.data(), 0, l2_weight.Bytes());
  std::memset(l2_bias.data(), 0, l2_bias.Bytes());
  std::memset(l3_weight.data(), 0, l3_weight.Bytes());
  std::memset(l3_bias.data(), 0, l3_bias.Bytes());
  scale_generation = 0;
}

Weights& Network::Parameters() {
  if (!weights_.Allocated()) weights_.Allocate();
  loaded_ = true;
  sparse_ready_ = false;
  UpdateDispatch();
  return weights_;
}

Weights& Network::Parameters(int l1_out, int l2_out, uint32_t arch_flags) {
  if (!weights_.Allocated() || weights_.l1_out != l1_out || weights_.l2_out != l2_out ||
      weights_.arch_flags != arch_flags) {
    weights_.Allocate(l1_out, l2_out, arch_flags);
  }
  loaded_ = true;
  sparse_ready_ = false;
  UpdateDispatch();
  return weights_;
}

void Network::PrepareSparseWeights() {
  if (!weights_.Allocated()) return;
  const int l1_in = weights_.L1In();
  const int chunks = l1_in / 4;
  const int l1_out = weights_.l1_out;
  int8_t* dst = weights_.l1_weight_sparse.data();
  const int8_t* src = weights_.l1_weight.data();
  for (int c = 0; c < chunks; ++c) {
    for (int o = 0; o < l1_out; ++o) {
      const int8_t* row = src + static_cast<size_t>(o) * l1_in + static_cast<size_t>(c) * 4;
      int8_t* out = dst + (static_cast<size_t>(c) * l1_out + static_cast<size_t>(o)) * 4;
      out[0] = row[0];
      out[1] = row[1];
      out[2] = row[2];
      out[3] = row[3];
    }
  }
  sparse_ready_ = true;
  UpdateDispatch();
}

bool Network::ReadFrom(std::istream& in, std::string& error) {
  loaded_ = false;

  unsigned char header[kHeaderBytes];
  in.read(reinterpret_cast<char*>(header), kHeaderBytes);
  if (static_cast<size_t>(in.gcount()) != kHeaderBytes) {
    error = "file is too short to hold a header";
    return false;
  }
  if (std::memcmp(header, kFileMagic, sizeof(kFileMagic)) != 0) {
    error = "not a luna nnue file";
    return false;
  }
  const uint32_t version = ReadU32(header + 8);
  if (version != kFileVersion && version != kFileVersionV2) {
    error = "unsupported file version";
    return false;
  }

  // Feature and transformed dimensions are compile-time constants because the
  // accumulator and Finny table are sized to them. Hidden layer widths (L1/L2)
  // are dispatched at runtime so one binary can load and compare multiple
  // hidden shapes.
  const uint32_t got_features = ReadU32(header + 12);
  if (got_features != static_cast<uint32_t>(kFeatureDimensions)) {
    error = "wrong feature dimensions: file has " + std::to_string(got_features) +
            ", engine was built for " + std::to_string(kFeatureDimensions);
    return false;
  }
  const uint32_t got_transformed = ReadU32(header + 16);
  if (got_transformed != static_cast<uint32_t>(kTransformedDim)) {
    error = "wrong transformed dimensions: file has " + std::to_string(got_transformed) +
            ", engine was built for " + std::to_string(kTransformedDim);
    return false;
  }
  const uint32_t got_l1_out = ReadU32(header + 20);
  if (!IsSupportedHiddenDim(static_cast<int>(got_l1_out))) {
    error = "unsupported L1 outputs: file has " + std::to_string(got_l1_out) +
            ", engine supports 32 or 64";
    return false;
  }
  const uint32_t got_l2_out = ReadU32(header + 24);
  if (!IsSupportedHiddenDim(static_cast<int>(got_l2_out))) {
    error = "unsupported L2 outputs: file has " + std::to_string(got_l2_out) +
            ", engine supports 32 or 64";
    return false;
  }

  // Unlike the dimensions above, a generation this build does not know is not
  // a shape mismatch that a differently-built binary would accept -- it is a
  // file from a newer engine, and there is nothing to fall back to.
  const uint32_t generation = ReadU32(header + 28);
  if (generation >= kScaleGenerationNb) {
    error = "unknown quantization scale generation " + std::to_string(generation) +
            "; this build knows 0.." + std::to_string(kScaleGenerationNb - 1);
    return false;
  }

  uint32_t arch_flags = 0;
  if (version == kFileVersionV2) {
    unsigned char ext[kHeaderBytesV2 - kHeaderBytes];
    in.read(reinterpret_cast<char*>(ext), sizeof(ext));
    if (static_cast<size_t>(in.gcount()) != sizeof(ext)) {
      error = "file is too short to hold a v2 header";
      return false;
    }
    arch_flags = ReadU32(ext + 0);
    if ((arch_flags & ~kArchKnownMask) != 0) {
      error = "unknown v2 architecture flags " + std::to_string(arch_flags);
      return false;
    }
  }

  if (!weights_.Allocated() || weights_.l1_out != static_cast<int>(got_l1_out) ||
      weights_.l2_out != static_cast<int>(got_l2_out) || weights_.arch_flags != arch_flags) {
    weights_.Allocate(static_cast<int>(got_l1_out), static_cast<int>(got_l2_out), arch_flags);
  }
  weights_.scale_generation = generation;

  const bool ok = ReadBuffer(in, weights_.ft_bias) && ReadBuffer(in, weights_.ft_weight) &&
                  ReadBuffer(in, weights_.l1_bias) && ReadBuffer(in, weights_.l1_weight) &&
                  ReadBuffer(in, weights_.l2_bias) && ReadBuffer(in, weights_.l2_weight) &&
                  ReadBuffer(in, weights_.l3_bias) && ReadBuffer(in, weights_.l3_weight);
  if (!ok) {
    error = "file ended in the middle of the weights";
    return false;
  }

  PrepareSparseWeights();
  loaded_ = true;
  return true;
}

bool Network::WriteTo(std::ostream& out) const {
  if (!weights_.Allocated()) return false;

  const bool is_v2 = weights_.arch_flags != 0;
  unsigned char header[kHeaderBytesV2] = {};
  std::memcpy(header, kFileMagic, sizeof(kFileMagic));
  WriteU32(header + 8, is_v2 ? kFileVersionV2 : kFileVersion);
  WriteU32(header + 12, static_cast<uint32_t>(kFeatureDimensions));
  WriteU32(header + 16, static_cast<uint32_t>(kTransformedDim));
  WriteU32(header + 20, static_cast<uint32_t>(weights_.l1_out));
  WriteU32(header + 24, static_cast<uint32_t>(weights_.l2_out));
  WriteU32(header + 28, weights_.scale_generation);
  if (is_v2) {
    WriteU32(header + 32, weights_.arch_flags);
    WriteU32(header + 36, 0);
  }
  out.write(reinterpret_cast<const char*>(header),
            static_cast<std::streamsize>(is_v2 ? kHeaderBytesV2 : kHeaderBytes));

  return WriteBuffer(out, weights_.ft_bias) && WriteBuffer(out, weights_.ft_weight) &&
         WriteBuffer(out, weights_.l1_bias) && WriteBuffer(out, weights_.l1_weight) &&
         WriteBuffer(out, weights_.l2_bias) && WriteBuffer(out, weights_.l2_weight) &&
         WriteBuffer(out, weights_.l3_bias) && WriteBuffer(out, weights_.l3_weight);
}

void Network::Refresh(Accumulator& acc,
                      Color perspective,
                      const BonaList& list,
                      Square king) const {
  const int16_t* rows[kMaxActiveFeatures];
  for (int i = 0; i < list.size; ++i) {
    const BonaPiece bona = perspective == kBlack ? list.pieces[i] : InvertBona(list.pieces[i]);
    rows[i] = FeatureRow(FeatureIndex(king, bona));
  }
  RefreshRows(acc.half[perspective].data(), weights_.ft_bias.data(), rows, list.size,
              kTransformedDim);
}

namespace {

inline int ClampEvalScore(int32_t out) {
  const int score = out / kFvScale;
  if (score > kMaxEvalScore) return kMaxEvalScore;
  if (score < -kMaxEvalScore) return -kMaxEvalScore;
  return score;
}

}  // namespace

template <int L1OutDim, int L2OutDim, bool Pairwise, bool SkipL1>
int Network::PropagateSparseShape(const Accumulator& acc, Color side_to_move) const {
  constexpr int kEffL1In = Pairwise ? kTransformedDim : kL1In;
  constexpr int kEffL3In = SkipL1 ? (L2OutDim + L1OutDim) : L2OutDim;
  const int l1_scale_bits = kL1WeightScaleBits[weights_.scale_generation];

#if defined(LUNA_NNUE_NEON) && defined(__ARM_FEATURE_DOTPROD)
  if constexpr ((kEffL1In / 4) <= 256 && (kTransformedDim % 64) == 0) {
    const int16_t* stm_half = acc.half[side_to_move].data();
    const int16_t* opp_half = acc.half[Opponent(side_to_move)].data();
    const int32_t out =
        PropagateFusedNeonDotprod<kTransformedDim, L1OutDim, L2OutDim, Pairwise, SkipL1>(
            stm_half, opp_half, weights_.l1_weight_sparse.data(), weights_.l1_bias.data(),
            weights_.l2_weight.data(), weights_.l2_bias.data(), weights_.l3_weight.data(),
            weights_.l3_bias.data()[0], l1_scale_bits);
    return ClampEvalScore(out);
  }
#endif

  // The side to move goes first, always. The network is trained that way, and
  // it is the only thing that tells it whose turn it is.
  alignas(kSimdAlignment) std::array<uint8_t, kEffL1In> input;
  alignas(kSimdAlignment) std::array<uint8_t, L1OutDim> a1;
  uint16_t nnz[kEffL1In / 4];
  const int nnz_count =
      Pairwise ? PairwiseReluWithNnz(acc.half[side_to_move].data(),
                                     acc.half[Opponent(side_to_move)].data(), input.data(), nnz,
                                     kTransformedDim)
               : ClippedReluWithNnz(acc.half[side_to_move].data(),
                                    acc.half[Opponent(side_to_move)].data(), input.data(), nnz,
                                    kTransformedDim);
  if constexpr (L1OutDim == 32) {
    AffineSparse32Relu(weights_.l1_weight_sparse.data(), weights_.l1_bias.data(), input.data(),
                       nnz, nnz_count, a1.data(), l1_scale_bits);
  } else if constexpr (L1OutDim == 64) {
    AffineSparse64Relu(weights_.l1_weight_sparse.data(), weights_.l1_bias.data(), input.data(),
                       nnz, nnz_count, a1.data(), l1_scale_bits);
  }

  alignas(kSimdAlignment) std::array<int32_t, L2OutDim> l2;
  Affine(weights_.l2_weight.data(), weights_.l2_bias.data(), a1.data(), l2.data(), L1OutDim,
         L2OutDim);
  alignas(kSimdAlignment) std::array<uint8_t, kEffL3In> a2;
  ClippedRelu32(l2.data(), a2.data(), L2OutDim, kWeightScaleBits);
  if constexpr (SkipL1) {
    std::memcpy(a2.data() + L2OutDim, a1.data(), L1OutDim);
  }

  int32_t out = 0;
  Affine(weights_.l3_weight.data(), weights_.l3_bias.data(), a2.data(), &out, kEffL3In, 1);
  return ClampEvalScore(out);
}

template <int L1OutDim, int L2OutDim, bool Pairwise, bool SkipL1>
int Network::PropagateDenseShape(const Accumulator& acc, Color side_to_move) const {
  constexpr int kEffL1In = Pairwise ? kTransformedDim : kL1In;
  constexpr int kEffL3In = SkipL1 ? (L2OutDim + L1OutDim) : L2OutDim;

  alignas(kSimdAlignment) std::array<uint8_t, kEffL1In> input;
  alignas(kSimdAlignment) std::array<uint8_t, L1OutDim> a1;
  const int l1_scale_bits = kL1WeightScaleBits[weights_.scale_generation];

  if constexpr (Pairwise) {
    constexpr int kPairDim = kTransformedDim / 2;
    PairwiseRelu(acc.half[side_to_move].data(), input.data(), kPairDim);
    PairwiseRelu(acc.half[Opponent(side_to_move)].data(), input.data() + kPairDim, kPairDim);
  } else {
    ClippedRelu(acc.half[side_to_move].data(), input.data(), kTransformedDim);
    ClippedRelu(acc.half[Opponent(side_to_move)].data(), input.data() + kTransformedDim,
                kTransformedDim);
  }
  alignas(kSimdAlignment) std::array<int32_t, L1OutDim> l1;
  Affine(weights_.l1_weight.data(), weights_.l1_bias.data(), input.data(), l1.data(), kEffL1In,
         L1OutDim);
  ClippedRelu32(l1.data(), a1.data(), L1OutDim, l1_scale_bits);

  alignas(kSimdAlignment) std::array<int32_t, L2OutDim> l2;
  Affine(weights_.l2_weight.data(), weights_.l2_bias.data(), a1.data(), l2.data(), L1OutDim,
         L2OutDim);
  alignas(kSimdAlignment) std::array<uint8_t, kEffL3In> a2;
  ClippedRelu32(l2.data(), a2.data(), L2OutDim, kWeightScaleBits);
  if constexpr (SkipL1) {
    std::memcpy(a2.data() + L2OutDim, a1.data(), L1OutDim);
  }

  int32_t out = 0;
  Affine(weights_.l3_weight.data(), weights_.l3_bias.data(), a2.data(), &out, kEffL3In, 1);
  return ClampEvalScore(out);
}

void Network::UpdateDispatch() {
  const uint32_t key = (weights_.l1_out == 64 ? 1u : 0u) |
                       (weights_.l2_out == 64 ? 2u : 0u) |
                       (weights_.PairwiseFt() ? 4u : 0u) |
                       (weights_.SkipL1() ? 8u : 0u);
  if (sparse_ready_) {
    static constexpr std::array<PropagateFn, 16> kSparseTable = {
        &Network::PropagateSparseShape<32, 32, false, false>,
        &Network::PropagateSparseShape<64, 32, false, false>,
        &Network::PropagateSparseShape<32, 64, false, false>,
        &Network::PropagateSparseShape<64, 64, false, false>,
        &Network::PropagateSparseShape<32, 32, true, false>,
        &Network::PropagateSparseShape<64, 32, true, false>,
        &Network::PropagateSparseShape<32, 64, true, false>,
        &Network::PropagateSparseShape<64, 64, true, false>,
        &Network::PropagateSparseShape<32, 32, false, true>,
        &Network::PropagateSparseShape<64, 32, false, true>,
        &Network::PropagateSparseShape<32, 64, false, true>,
        &Network::PropagateSparseShape<64, 64, false, true>,
        &Network::PropagateSparseShape<32, 32, true, true>,
        &Network::PropagateSparseShape<64, 32, true, true>,
        &Network::PropagateSparseShape<32, 64, true, true>,
        &Network::PropagateSparseShape<64, 64, true, true>,
    };
    propagate_fn_ = kSparseTable[key];
  } else {
    static constexpr std::array<PropagateFn, 16> kDenseTable = {
        &Network::PropagateDenseShape<32, 32, false, false>,
        &Network::PropagateDenseShape<64, 32, false, false>,
        &Network::PropagateDenseShape<32, 64, false, false>,
        &Network::PropagateDenseShape<64, 64, false, false>,
        &Network::PropagateDenseShape<32, 32, true, false>,
        &Network::PropagateDenseShape<64, 32, true, false>,
        &Network::PropagateDenseShape<32, 64, true, false>,
        &Network::PropagateDenseShape<64, 64, true, false>,
        &Network::PropagateDenseShape<32, 32, false, true>,
        &Network::PropagateDenseShape<64, 32, false, true>,
        &Network::PropagateDenseShape<32, 64, false, true>,
        &Network::PropagateDenseShape<64, 64, false, true>,
        &Network::PropagateDenseShape<32, 32, true, true>,
        &Network::PropagateDenseShape<64, 32, true, true>,
        &Network::PropagateDenseShape<32, 64, true, true>,
        &Network::PropagateDenseShape<64, 64, true, true>,
    };
    propagate_fn_ = kDenseTable[key];
  }
}

int Network::Propagate(const Accumulator& acc, Color side_to_move) const {
  return (this->*propagate_fn_)(acc, side_to_move);
}

}  // namespace luna::nnue
