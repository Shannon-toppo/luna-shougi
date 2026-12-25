#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "core/movegen.hpp"
#include "core/position.hpp"
#include "datagen/sample.hpp"
#include "mirror.hpp"
#include "nnue/evaluate.hpp"
#include "nnue/features.hpp"
#include "nnue/network.hpp"
#include "nnue/simd.hpp"
#include "search/eval.hpp"

namespace {

using luna::Color;
using luna::kBlack;
using luna::kWhite;
using luna::Move;
using luna::MoveList;
using luna::Position;
using luna::Square;
namespace nnue = luna::nnue;

// xorshift64*, so the tests are the same run to run and on every machine. A
// SIMD kernel that only fails on one input in a million is exactly the kind
// of bug this file exists to catch, and that needs the inputs to be
// reproducible when it does.
class Rng {
 public:
  explicit Rng(uint64_t seed) : state_(seed) {}

  uint64_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 7;
    state_ ^= state_ << 17;
    return state_;
  }

  // Uniform on [low, high].
  int Range(int low, int high) {
    return low + static_cast<int>(Next() % static_cast<uint64_t>(high - low + 1));
  }

 private:
  uint64_t state_;
};

// Weights that exercise the arithmetic without overflowing it: 38 features
// plus a bias have to stay inside an int16 accumulator, and the int8 layers
// have to stay inside what maddubs can hold.
void FillNetwork(nnue::Network& network, uint64_t seed, int l1_out = nnue::kL1Out,
                 int l2_out = nnue::kL2Out, uint32_t arch_flags = 0) {
  nnue::Weights& w = network.Parameters(l1_out, l2_out, arch_flags);
  Rng rng(seed);

  for (size_t i = 0; i < w.ft_weight.size(); ++i) {
    w.ft_weight.data()[i] = static_cast<int16_t>(rng.Range(-40, 40));
  }
  for (size_t i = 0; i < w.ft_bias.size(); ++i) {
    w.ft_bias.data()[i] = static_cast<int16_t>(rng.Range(-127, 127));
  }
  for (size_t i = 0; i < w.l1_weight.size(); ++i) {
    w.l1_weight.data()[i] = static_cast<int8_t>(rng.Range(-127, 127));
  }
  for (size_t i = 0; i < w.l1_bias.size(); ++i) {
    w.l1_bias.data()[i] = rng.Range(-4000, 4000);
  }
  for (size_t i = 0; i < w.l2_weight.size(); ++i) {
    w.l2_weight.data()[i] = static_cast<int8_t>(rng.Range(-127, 127));
  }
  for (size_t i = 0; i < w.l2_bias.size(); ++i) {
    w.l2_bias.data()[i] = rng.Range(-4000, 4000);
  }
  for (size_t i = 0; i < w.l3_weight.size(); ++i) {
    w.l3_weight.data()[i] = static_cast<int8_t>(rng.Range(-127, 127));
  }
  // The output bias is int32 at the trainer's own scale, which the engine
  // never sees. Any magnitude of that order exercises the same arithmetic.
  w.l3_bias.data()[0] = rng.Range(-9600, 9600);
}

// The evaluation with nothing cached and nothing incremental: what
// nnue::Evaluate has to agree with, however it got there.
int ReferenceEval(const nnue::Network& network, const Position& pos) {
  nnue::Accumulator acc;
  const nnue::BonaList list = nnue::BuildBonaList(pos);
  network.Refresh(acc, kBlack, list, nnue::PerspectiveKing(pos, kBlack));
  network.Refresh(acc, kWhite, list, nnue::PerspectiveKing(pos, kWhite));
  return network.Propagate(acc, pos.SideToMove());
}

std::vector<int> FeatureSet(const Position& pos, Color perspective) {
  const nnue::BonaList list = nnue::BuildBonaList(pos);
  const Square king = nnue::PerspectiveKing(pos, perspective);
  std::vector<int> indices;
  indices.reserve(static_cast<size_t>(list.size));
  for (int i = 0; i < list.size; ++i) {
    const nnue::BonaPiece bona =
        perspective == kBlack ? list.pieces[i] : nnue::InvertBona(list.pieces[i]);
    indices.push_back(nnue::FeatureIndex(king, bona));
  }
  std::sort(indices.begin(), indices.end());
  return indices;
}

Position PositionOf(const std::string& sfen) {
  Position pos;
  REQUIRE(pos.SetSfen(sfen));
  return pos;
}

// A middlegame with pieces in hand, promoted pieces on the board and both
// kings out of their starting squares. Hand-written positions are the only
// way to reach one of these without playing fifty moves first.
constexpr const char* kMiddlegameSfen =
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w GR5pnsg 1";

}  // namespace

TEST_CASE("inverting a BonaPiece twice is the identity", "[nnue]") {
  for (int p = 0; p < nnue::kBonaEnd; ++p) {
    const nnue::BonaPiece inverted = nnue::InvertBona(static_cast<nnue::BonaPiece>(p));
    REQUIRE(inverted < nnue::kBonaEnd);
    REQUIRE(nnue::InvertBona(inverted) == p);
  }
}

TEST_CASE("inverting a board piece swaps its colour and rotates its square", "[nnue]") {
  for (Square sq = 0; sq < luna::kSquareNb; ++sq) {
    for (const luna::PieceType pt : {luna::kPawn,
                                     luna::kLance,
                                     luna::kKnight,
                                     luna::kSilver,
                                     luna::kGold,
                                     luna::kBishop,
                                     luna::kRook,
                                     luna::kHorse,
                                     luna::kDragon,
                                     luna::kProPawn,
                                     luna::kProSilver}) {
      const nnue::BonaPiece black = nnue::BoardBona(kBlack, pt, sq);
      const nnue::BonaPiece white = nnue::BoardBona(kWhite, pt, nnue::RotateSquare(sq));
      REQUIRE(nnue::InvertBona(black) == white);
    }
  }
}

TEST_CASE("every position has one feature per piece that is not a king", "[nnue]") {
  const Position start;
  REQUIRE(nnue::BuildBonaList(start).size == nnue::kActiveFeatures);
  REQUIRE(nnue::BuildBonaList(PositionOf(kMiddlegameSfen)).size == nnue::kActiveFeatures);

  // Captured pieces move from the board to a hand, and both are features, so
  // the count cannot change however the game goes.
  Position pos = PositionOf("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
  const Move capture[] = {Move::Normal(luna::MakeSquare(7, 7), luna::MakeSquare(7, 6), false),
                          Move::Normal(luna::MakeSquare(3, 3), luna::MakeSquare(3, 4), false),
                          Move::Normal(luna::MakeSquare(8, 8), luna::MakeSquare(2, 2), true)};
  for (const Move m : capture) {
    REQUIRE(luna::movegen::IsLegal(pos, m));
    pos.DoMove(m);
    REQUIRE(nnue::BuildBonaList(pos).size == nnue::kActiveFeatures);
  }
}

TEST_CASE("a position and its mirror look the same from opposite sides", "[nnue]") {
  for (const char* sfen :
       {luna::kStartSfen, kMiddlegameSfen, "9/9/9/4k4/9/4K4/9/9/9 b 2R2B4G4S4N4L18P 1"}) {
    const Position pos = PositionOf(sfen);
    const Position mirrored = PositionOf(test::MirrorSfen(sfen));
    REQUIRE(FeatureSet(pos, kBlack) == FeatureSet(mirrored, kWhite));
    REQUIRE(FeatureSet(pos, kWhite) == FeatureSet(mirrored, kBlack));
  }
}

TEST_CASE("the vector kernels compute what the scalar ones do", "[nnue]") {
  Rng rng(0xC0FFEE);

  SECTION("accumulator updates") {
    constexpr int kDim = nnue::kTransformedDim;
    std::vector<int16_t> row(kDim);
    std::vector<int16_t> vector_acc(kDim);
    for (int i = 0; i < kDim; ++i) {
      row[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-2000, 2000));
      vector_acc[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-2000, 2000));
    }
    std::vector<int16_t> scalar_acc = vector_acc;

    nnue::AddRow(vector_acc.data(), row.data(), kDim);
    nnue::reference::AddRow(scalar_acc.data(), row.data(), kDim);
    REQUIRE(vector_acc == scalar_acc);

    nnue::SubRow(vector_acc.data(), row.data(), kDim);
    nnue::reference::SubRow(scalar_acc.data(), row.data(), kDim);
    REQUIRE(vector_acc == scalar_acc);

    std::vector<int16_t> sub1(kDim), add1(kDim);
    for (int i = 0; i < kDim; ++i) {
      sub1[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-2000, 2000));
      add1[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-2000, 2000));
    }
    std::vector<int16_t> fused_vec(kDim), fused_ref(kDim);
    nnue::UpdateSubAdd(fused_vec.data(), vector_acc.data(), row.data(), add1.data(), kDim);
    nnue::reference::UpdateSubAdd(
        fused_ref.data(), vector_acc.data(), row.data(), add1.data(), kDim);
    REQUIRE(fused_vec == fused_ref);

    nnue::UpdateSub2Add2(
        fused_vec.data(), vector_acc.data(), row.data(), sub1.data(), add1.data(), sub1.data(),
        kDim);
    nnue::reference::UpdateSub2Add2(
        fused_ref.data(), vector_acc.data(), row.data(), sub1.data(), add1.data(), sub1.data(),
        kDim);
    REQUIRE(fused_vec == fused_ref);

    const int16_t* rem_rows[] = {row.data(), sub1.data(), add1.data()};
    const int16_t* add_rows[] = {add1.data(), row.data()};
    std::vector<int16_t> cache_vec = vector_acc;
    std::vector<int16_t> cache_ref = vector_acc;
    std::vector<int16_t> multi_vec(kDim), multi_ref(kDim);
    nnue::UpdateMultiRows(multi_vec.data(), cache_vec.data(), rem_rows, 3, add_rows, 2, kDim);
    nnue::reference::UpdateMultiRows(
        multi_ref.data(), cache_ref.data(), rem_rows, 3, add_rows, 2, kDim);
    REQUIRE(multi_vec == multi_ref);
    REQUIRE(cache_vec == cache_ref);
    REQUIRE(multi_vec == cache_vec);
  }

  SECTION("clipped relu, including both ends of the clamp") {
    constexpr int kDim = nnue::kTransformedDim;
    std::vector<int16_t> in(kDim);
    for (int i = 0; i < kDim; ++i)
      in[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-300, 300));
    std::vector<uint8_t> vector_out(kDim);
    std::vector<uint8_t> scalar_out(kDim);
    nnue::ClippedRelu(in.data(), vector_out.data(), kDim);
    nnue::reference::ClippedRelu(in.data(), scalar_out.data(), kDim);
    REQUIRE(vector_out == scalar_out);

    // Pairwise ClippedReLU multiplication matches scalar reference.
    constexpr int kPairDim = kDim / 2;
    std::vector<int16_t> in2(kDim);
    for (int i = 0; i < kDim; ++i)
      in2[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-300, 300));
    std::vector<uint8_t> pw_v(kPairDim), pw_r(kPairDim);
    nnue::PairwiseRelu(in.data(), pw_v.data(), kPairDim);
    nnue::reference::PairwiseRelu(in.data(), pw_r.data(), kPairDim);
    REQUIRE(pw_v == pw_r);

    std::vector<uint8_t> pw_out_v(kDim), pw_out_r(kDim);
    std::vector<uint16_t> pw_nnz_v(kDim / 4), pw_nnz_r(kDim / 4);
    const int pw_n_v =
        nnue::PairwiseReluWithNnz(in.data(), in2.data(), pw_out_v.data(), pw_nnz_v.data(), kDim);
    const int pw_n_r = nnue::reference::PairwiseReluWithNnz(
        in.data(), in2.data(), pw_out_r.data(), pw_nnz_r.data(), kDim);
    REQUIRE(pw_out_v == pw_out_r);
    REQUIRE(pw_n_v == pw_n_r);
    for (int i = 0; i < pw_n_v; ++i) {
      REQUIRE(pw_nnz_v[static_cast<size_t>(i)] == pw_nnz_r[static_cast<size_t>(i)]);
    }

    std::vector<int32_t> in32(nnue::kL1Out);
    for (int i = 0; i < nnue::kL1Out; ++i)
      in32[static_cast<size_t>(i)] = rng.Range(-200000, 200000);
    std::vector<uint8_t> v32(nnue::kL1Out), s32(nnue::kL1Out);
    for (int shift : {6, 7}) {
      nnue::ClippedRelu32(in32.data(), v32.data(), nnue::kL1Out, shift);
      nnue::reference::ClippedRelu32(in32.data(), s32.data(), nnue::kL1Out, shift);
      REQUIRE(v32 == s32);
    }
  }

  SECTION("sparse L1 affine matches dense reference") {
    constexpr int kIn = nnue::kL1In;
    constexpr int kOut = nnue::kL1Out;
    std::vector<int8_t> weights(static_cast<size_t>(kIn) * kOut);
    std::vector<int8_t> transposed(static_cast<size_t>(kIn) * kOut);
    std::vector<int32_t> biases(kOut);
    std::vector<uint8_t> input(kIn, 0);
    for (auto& w : weights) w = static_cast<int8_t>(rng.Range(-128, 127));
    for (auto& b : biases) b = rng.Range(-100000, 100000);
    // Sparse input (~80% zeros) plus non-zero edge cases.
    for (int i = 0; i < kIn; ++i) {
      if (rng.Range(0, 4) == 0) input[static_cast<size_t>(i)] = static_cast<uint8_t>(rng.Range(1, 127));
    }
    for (int c = 0; c < kIn / 4; ++c) {
      for (int o = 0; o < kOut; ++o) {
        for (int k = 0; k < 4; ++k) {
          transposed[(static_cast<size_t>(c) * kOut + o) * 4 + k] =
              weights[static_cast<size_t>(o) * kIn + c * 4 + k];
        }
      }
    }
    std::vector<int32_t> sparse_out(kOut), scalar_out(kOut);
    nnue::AffineSparse32(transposed.data(), biases.data(), input.data(), sparse_out.data(), kIn);
    nnue::reference::Affine(weights.data(), biases.data(), input.data(), scalar_out.data(), kIn, kOut);
    REQUIRE(sparse_out == scalar_out);

    // Fused ClippedReluWithNnz + AffineSparse32Relu matches reference pipeline.
    std::vector<int16_t> acc0(nnue::kTransformedDim), acc1(nnue::kTransformedDim);
    for (int i = 0; i < nnue::kTransformedDim; ++i) {
      acc0[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-300, 100));
      acc1[static_cast<size_t>(i)] = static_cast<int16_t>(rng.Range(-300, 100));
    }
    std::vector<uint8_t> out_v(kIn), out_r(kIn);
    std::vector<uint16_t> nnz_v(kIn / 4), nnz_r(kIn / 4);
    const int n_v =
        nnue::ClippedReluWithNnz(acc0.data(), acc1.data(), out_v.data(), nnz_v.data(),
                                 nnue::kTransformedDim);
    const int n_r = nnue::reference::ClippedReluWithNnz(
        acc0.data(), acc1.data(), out_r.data(), nnz_r.data(), nnue::kTransformedDim);
    REQUIRE(out_v == out_r);
    REQUIRE(n_v == n_r);
    for (int i = 0; i < n_v; ++i) REQUIRE(nnz_v[static_cast<size_t>(i)] == nnz_r[static_cast<size_t>(i)]);

    std::vector<uint8_t> a1_v(kOut), a1_r(kOut);
    for (int shift : {6, 7}) {
      nnue::AffineSparse32Relu(transposed.data(), biases.data(), out_v.data(), nnz_v.data(), n_v,
                               a1_v.data(), shift);
      nnue::reference::AffineSparse32Relu(
          transposed.data(), biases.data(), out_r.data(), nnz_r.data(), n_r, a1_r.data(), shift);
      REQUIRE(a1_v == a1_r);
    }

    // Also verify AffineSparse64Relu against both reference sparse and dense.
    constexpr int kOut64 = 64;
    std::vector<int8_t> w64(static_cast<size_t>(kIn) * kOut64);
    std::vector<int8_t> t64(static_cast<size_t>(kIn) * kOut64);
    std::vector<int32_t> b64(kOut64);
    for (auto& w : w64) w = static_cast<int8_t>(rng.Range(-128, 127));
    for (auto& b : b64) b = rng.Range(-100000, 100000);
    for (int c = 0; c < kIn / 4; ++c) {
      for (int o = 0; o < kOut64; ++o) {
        for (int k = 0; k < 4; ++k) {
          t64[(static_cast<size_t>(c) * kOut64 + o) * 4 + k] =
              w64[static_cast<size_t>(o) * kIn + c * 4 + k];
        }
      }
    }
    std::vector<int32_t> dense64(kOut64);
    nnue::reference::Affine(w64.data(), b64.data(), out_v.data(), dense64.data(), kIn, kOut64);
    std::vector<uint8_t> a1_64_v(kOut64), a1_64_r(kOut64), a1_64_d(kOut64);
    for (int shift : {6, 7}) {
      nnue::AffineSparse64Relu(t64.data(), b64.data(), out_v.data(), nnz_v.data(), n_v,
                               a1_64_v.data(), shift);
      nnue::reference::AffineSparse64Relu(
          t64.data(), b64.data(), out_r.data(), nnz_r.data(), n_r, a1_64_r.data(), shift);
      nnue::reference::ClippedRelu32(dense64.data(), a1_64_d.data(), kOut64, shift);
      REQUIRE(a1_64_v == a1_64_r);
      REQUIRE(a1_64_v == a1_64_d);
    }
  }

  SECTION("affine layers at every shape the network uses") {
    const int shapes[][2] = {{nnue::kL1In, 32}, {nnue::kL1In, 64}, {32, 32}, {32, 64},
                             {64, 32},          {64, 64},          {32, 1},  {64, 1}};
    for (const auto& shape : shapes) {
      const int in_dim = shape[0];
      const int out_dim = shape[1];
      std::vector<int8_t> weights(static_cast<size_t>(in_dim) * out_dim);
      std::vector<int32_t> biases(static_cast<size_t>(out_dim));
      std::vector<uint8_t> input(static_cast<size_t>(in_dim));
      for (auto& w : weights) w = static_cast<int8_t>(rng.Range(-128, 127));
      for (auto& b : biases) b = rng.Range(-100000, 100000);
      // Clipped ReLU never produces more than 127, and the vector kernels
      // rely on that, so the test has to respect it too.
      for (auto& v : input) v = static_cast<uint8_t>(rng.Range(0, 127));

      std::vector<int32_t> vector_out(static_cast<size_t>(out_dim));
      std::vector<int32_t> scalar_out(static_cast<size_t>(out_dim));
      nnue::Affine(weights.data(), biases.data(), input.data(), vector_out.data(), in_dim, out_dim);
      nnue::reference::Affine(
          weights.data(), biases.data(), input.data(), scalar_out.data(), in_dim, out_dim);
      REQUIRE(vector_out == scalar_out);
    }
  }
}

TEST_CASE("a network survives a trip through the file format", "[nnue]") {
  nnue::Network written;
  FillNetwork(written, 12345);

  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  REQUIRE(written.WriteTo(stream));

  nnue::Network read;
  std::string error;
  REQUIRE(read.ReadFrom(stream, error));
  REQUIRE(error.empty());

  const nnue::Weights& a = written.Parameters();
  const nnue::Weights& b = read.Parameters();
  REQUIRE(a.ft_weight.size() == b.ft_weight.size());
  // Checking 32 million weights one at a time is not worth the seconds; a
  // stride that is coprime with the row length walks every part of the array.
  for (size_t i = 0; i < a.ft_weight.size(); i += 9973) {
    REQUIRE(a.ft_weight.data()[i] == b.ft_weight.data()[i]);
  }
  for (size_t i = 0; i < a.ft_bias.size(); ++i) {
    REQUIRE(a.ft_bias.data()[i] == b.ft_bias.data()[i]);
  }
  for (size_t i = 0; i < a.l1_weight.size(); ++i) {
    REQUIRE(a.l1_weight.data()[i] == b.l1_weight.data()[i]);
  }
  for (size_t i = 0; i < a.l3_weight.size(); ++i) {
    REQUIRE(a.l3_weight.data()[i] == b.l3_weight.data()[i]);
  }
  REQUIRE(a.l3_bias.data()[0] == b.l3_bias.data()[0]);

  const Position pos = PositionOf(kMiddlegameSfen);
  REQUIRE(ReferenceEval(written, pos) == ReferenceEval(read, pos));
}

TEST_CASE("wider hidden layer shapes round-trip and match dense propagation", "[nnue]") {
  const Position pos = PositionOf(kMiddlegameSfen);
  struct Config {
    int l1_out;
    int l2_out;
    uint32_t flags;
  };
  const Config configs[] = {
      {64, 32, 0},
      {32, 64, 0},
      {64, 64, 0},
      {32, 64, nnue::kArchSkipL1},
      {64, 32, nnue::kArchPairwiseFt},
      {64, 32, nnue::kArchSkipL1 | nnue::kArchPairwiseFt},
      {32, 32, nnue::kArchSkipL1 | nnue::kArchPairwiseFt},
  };

  for (const auto& cfg : configs) {
    nnue::Network written;
    FillNetwork(written, static_cast<uint64_t>(cfg.l1_out * 1000 + cfg.l2_out * 10 + cfg.flags),
                cfg.l1_out, cfg.l2_out, cfg.flags);
    written.Parameters(cfg.l1_out, cfg.l2_out, cfg.flags).scale_generation = 1;
    // Dense path (sparse_ready_ == false) before WriteTo.
    const int dense_score = ReferenceEval(written, pos);

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    REQUIRE(written.WriteTo(stream));

    nnue::Network read;
    std::string error;
    REQUIRE(read.ReadFrom(stream, error));
    REQUIRE(error.empty());
    REQUIRE(read.L1Out() == cfg.l1_out);
    REQUIRE(read.L2Out() == cfg.l2_out);
    REQUIRE(read.ArchFlags() == cfg.flags);
    // ReadFrom prepares sparse weights, so this cross-checks sparse vs dense.
    REQUIRE(ReferenceEval(read, pos) == dense_score);
  }
}

TEST_CASE("L1's scale comes from the file, not from the build", "[nnue]") {
  // Doubling L1's weights and its bias and then shifting one more bit is the
  // same arithmetic exactly: (2x) >> 7 == x >> 6 for every int32. So a
  // generation-1 network built that way has to score identically to the
  // generation-0 one it came from -- which it cannot if the engine is reading
  // the shift off the build instead of off the header.
  static_assert(nnue::kL1WeightScaleBits[1] == nnue::kL1WeightScaleBits[0] + 1,
                "this test's doubling assumes generation 1 is exactly one bit finer");

  nnue::Network coarse;
  FillNetwork(coarse, 31337);
  nnue::Weights& c = coarse.Parameters();
  // Scaled down so the doubled copy fits in int8 and L1/L2 stay out of full
  // ClippedRelu saturation at wider feature transformers (e.g. 512).
  for (size_t i = 0; i < c.l1_weight.size(); ++i) c.l1_weight.data()[i] /= 8;
  for (size_t i = 0; i < c.l2_weight.size(); ++i) c.l2_weight.data()[i] /= 4;

  nnue::Network fine;
  FillNetwork(fine, 31337);
  nnue::Weights& f = fine.Parameters();
  for (size_t i = 0; i < f.l1_weight.size(); ++i) {
    f.l1_weight.data()[i] = static_cast<int8_t>(c.l1_weight.data()[i] * 2);
  }
  for (size_t i = 0; i < f.l1_bias.size(); ++i) f.l1_bias.data()[i] = c.l1_bias.data()[i] * 2;
  for (size_t i = 0; i < f.l2_weight.size(); ++i) f.l2_weight.data()[i] = c.l2_weight.data()[i];
  f.scale_generation = 1;

  const Position pos = PositionOf(kMiddlegameSfen);
  REQUIRE(ReferenceEval(fine, pos) == ReferenceEval(coarse, pos));

  // And the same numbers read as generation 0 must not agree, or the test
  // above would pass on a network where the scale happened not to matter.
  f.scale_generation = 0;
  REQUIRE(ReferenceEval(fine, pos) != ReferenceEval(coarse, pos));
  f.scale_generation = 1;

  // The generation has to survive the file, since that is the only place it
  // is recorded.
  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  REQUIRE(fine.WriteTo(stream));
  nnue::Network reread;
  std::string error;
  REQUIRE(reread.ReadFrom(stream, error));
  REQUIRE(reread.Parameters().scale_generation == 1u);
  REQUIRE(ReferenceEval(reread, pos) == ReferenceEval(coarse, pos));

  // A generation this build does not know is a file from a newer engine, and
  // reading it with the shift it does know would score every position wrong
  // without failing.
  std::string bytes = stream.str();
  bytes[28] = static_cast<char>(nnue::kScaleGenerationNb);
  std::stringstream newer(bytes, std::ios::in | std::ios::binary);
  nnue::Network rejected;
  REQUIRE_FALSE(rejected.ReadFrom(newer, error));
  REQUIRE_FALSE(rejected.Loaded());
}

TEST_CASE("a file that is not a network is refused rather than believed", "[nnue]") {
  nnue::Network network;
  std::string error;

  std::stringstream empty(std::ios::in | std::ios::out | std::ios::binary);
  REQUIRE_FALSE(network.ReadFrom(empty, error));
  REQUIRE_FALSE(error.empty());

  std::stringstream wrong(std::ios::in | std::ios::out | std::ios::binary);
  wrong.write("NOTANNUEnotanetworkatallreally...", 33);
  REQUIRE_FALSE(network.ReadFrom(wrong, error));

  // A header that agrees with the build but a body that stops early is the
  // one that would otherwise be read as a network of zeros.
  nnue::Network good;
  FillNetwork(good, 7);
  std::stringstream truncated(std::ios::in | std::ios::out | std::ios::binary);
  REQUIRE(good.WriteTo(truncated));
  std::string bytes = truncated.str();
  bytes.resize(bytes.size() / 2);
  std::stringstream half(bytes, std::ios::in | std::ios::binary);
  REQUIRE_FALSE(network.ReadFrom(half, error));
  REQUIRE_FALSE(network.Loaded());
}

TEST_CASE("updating an accumulator gives the same score as rebuilding it", "[nnue]") {
  nnue::Network& network = nnue::InstallNetwork();
  FillNetwork(network, 99);
  nnue::ClearCache();

  Rng rng(4242);
  Position pos;
  MoveList moves;

  // A random game rather than a scripted one: 240 plies from the start
  // position runs through captures, promotions, drops and king moves in
  // whatever order they turn up, which is the point.
  for (int ply = 0; ply < 240; ++ply) {
    // GenerateLegal appends, so the list has to be emptied first.
    moves.Clear();
    luna::movegen::GenerateLegal(pos, moves);
    if (moves.Empty()) break;
    pos.DoMove(moves[rng.Range(0, moves.Size() - 1)]);

    // Not every ply, so that the walk back has to cross more than one move
    // sometimes, the way it does when a search skips evaluating a node.
    if (rng.Range(0, 2) == 0) continue;
    REQUIRE(nnue::Evaluate(pos) == ReferenceEval(network, pos));
  }

  // Taking moves back and playing different ones leaves stale accumulators
  // behind at exactly the plies about to be reused.
  for (int i = 0; i < 40 && pos.UndoableMoves() > 0; ++i) pos.UndoMove();
  for (int ply = 0; ply < 60; ++ply) {
    moves.Clear();
    luna::movegen::GenerateLegal(pos, moves);
    if (moves.Empty()) break;
    pos.DoMove(moves[rng.Range(0, moves.Size() - 1)]);
    REQUIRE(nnue::Evaluate(pos) == ReferenceEval(network, pos));
  }

  nnue::Unload();
}

TEST_CASE("a king move rebuilds only the half that needs it", "[nnue]") {
  nnue::Network& network = nnue::InstallNetwork();
  FillNetwork(network, 5150);
  nnue::ClearCache();

  // 5i5h and 5a5b are king moves; the ones between them are not, so the
  // rebuild has to happen in the middle of a chain of incremental updates.
  Position pos;
  const Move script[] = {
      Move::Normal(luna::MakeSquare(5, 9), luna::MakeSquare(5, 8), false),
      Move::Normal(luna::MakeSquare(5, 1), luna::MakeSquare(5, 2), false),
      Move::Normal(luna::MakeSquare(7, 7), luna::MakeSquare(7, 6), false),
      Move::Normal(luna::MakeSquare(3, 3), luna::MakeSquare(3, 4), false),
      Move::Normal(luna::MakeSquare(5, 8), luna::MakeSquare(4, 8), false),
      Move::Normal(luna::MakeSquare(5, 2), luna::MakeSquare(6, 2), false),
  };
  for (const Move m : script) {
    REQUIRE(luna::movegen::IsLegal(pos, m));
    pos.DoMove(m);
    REQUIRE(nnue::Evaluate(pos) == ReferenceEval(network, pos));
  }

  // Exercise EvalState + Finny Table across random captures, drops, king moves,
  // undo/redo, and null moves.
  nnue::EvalState state;
  Position rand_pos;
  state.Reset(rand_pos);
  Rng rng(7777);
  MoveList moves;
  for (int ply = 0; ply < 120; ++ply) {
    moves.Clear();
    luna::movegen::GenerateLegal(rand_pos, moves);
    if (moves.Empty()) break;
    rand_pos.DoMove(moves[rng.Range(0, moves.Size() - 1)]);
    state.OnDoMove(rand_pos);
    if (rng.Range(0, 2) != 0) {
      REQUIRE(state.Evaluate(rand_pos) == ReferenceEval(network, rand_pos));
    }
    if (ply > 0 && (ply % 7) == 0) {
      rand_pos.UndoMove();
      REQUIRE(state.Evaluate(rand_pos) == ReferenceEval(network, rand_pos));
    }
  }

  nnue::Unload();
}

TEST_CASE("a training sample survives a trip through its record", "[datagen]") {
  const Position pos = PositionOf(kMiddlegameSfen);
  luna::datagen::Sample sample;
  REQUIRE(luna::datagen::MakeSample(pos, -437, sample));
  sample.result = -1;

  REQUIRE(sample.king_black == pos.KingSquare(kBlack));
  REQUIRE(sample.king_white == pos.KingSquare(kWhite));
  REQUIRE(sample.side_to_move == static_cast<uint8_t>(kWhite));
  REQUIRE(sample.score == -437);

  unsigned char bytes[luna::datagen::kSampleBytes];
  sample.Encode(bytes);
  luna::datagen::Sample back;
  luna::datagen::Sample::Decode(bytes, back);

  REQUIRE(back.bona == sample.bona);
  REQUIRE(back.king_black == sample.king_black);
  REQUIRE(back.king_white == sample.king_white);
  REQUIRE(back.side_to_move == sample.side_to_move);
  REQUIRE(back.result == sample.result);
  REQUIRE(back.score == sample.score);
  REQUIRE(back.ply == sample.ply);
}

TEST_CASE("a position with no king falls back to the hand-written terms", "[nnue]") {
  nnue::Network& network = nnue::InstallNetwork();
  FillNetwork(network, 1);

  const Position kingless = PositionOf("9/9/9/9/4p4/9/9/9/9 b - 1");
  REQUIRE_FALSE(nnue::CanEvaluate(kingless));
  // eval::Evaluate has to answer for it anyway rather than index a feature
  // table with a square that does not exist.
  REQUIRE(luna::eval::Evaluate(kingless) == luna::eval::Trace(kingless).total);

  nnue::Unload();
}
