#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/types.hpp"

namespace luna::zobrist {

// A hand can hold at most 18 pawns, so counts 0..18 need 19 slots.
constexpr int kMaxHandCount = 18;

struct Table {
  std::array<std::array<uint64_t, kSquareNb>, kPieceNb> psq{};
  std::array<std::array<std::array<uint64_t, kMaxHandCount + 1>, kPieceTypeNb>, kColorNb> hand{};
  uint64_t side = 0;

  constexpr Table() = default;
};

// Deterministic across runs and platforms: the keys come from a fixed seed.
// Built at compile time so hot paths (DoMove, DoNullMove) pay no call or
// function-local static guard.
namespace detail {

class SplitMix64 {
 public:
  explicit constexpr SplitMix64(uint64_t seed) : state_(seed) {}

  constexpr uint64_t Next() {
    state_ += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

 private:
  uint64_t state_;
};

constexpr Table BuildTable() {
  Table t{};
  SplitMix64 rng(0x6C756E61UL);  // "luna"
  for (auto& per_piece : t.psq) {
    for (uint64_t& key : per_piece) key = rng.Next();
  }
  for (auto& per_color : t.hand) {
    for (auto& per_type : per_color) {
      per_type[0] = 0;
      for (std::size_t n = 1; n < per_type.size(); ++n) per_type[n] = rng.Next();
    }
  }
  t.side = rng.Next();
  return t;
}

inline constexpr Table kTable = BuildTable();

}  // namespace detail

inline constexpr const Table& Keys() {
  return detail::kTable;
}

}  // namespace luna::zobrist
