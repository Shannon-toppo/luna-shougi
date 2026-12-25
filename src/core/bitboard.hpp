#pragma once

#include <array>
#include <bit>
#include <cstdint>

#if defined(__BMI2__)
#include <immintrin.h>
#endif

#include "core/types.hpp"

namespace luna {

// 81-square bitboard split on a rank boundary:
//   lo: bits 0..62 -> squares 0..62 (ranks 1..7, 7 full ranks)
//   hi: bits 0..17 -> squares 63..80 (ranks 8..9, 2 full ranks)
// Keeping every rank wholly inside either `lo` or `hi` makes rank attacks a
// single shift and mask with no cross-word boundary handling.
struct Bitboard {
  static constexpr uint64_t kLoMask = (1ULL << 63) - 1;
  static constexpr uint64_t kHiMask = (1ULL << 18) - 1;

  uint64_t lo = 0;
  uint64_t hi = 0;

  constexpr Bitboard() = default;
  constexpr Bitboard(uint64_t l, uint64_t h) : lo(l), hi(h) {}

  static constexpr Bitboard All() { return Bitboard(kLoMask, kHiMask); }

  constexpr bool Empty() const { return (lo | hi) == 0; }
  constexpr bool Any() const { return (lo | hi) != 0; }
  constexpr bool MoreThanOne() const {
    return (lo && hi) || (lo & (lo - 1)) != 0 || (hi & (hi - 1)) != 0;
  }

  constexpr int Count() const { return std::popcount(lo) + std::popcount(hi); }

  constexpr bool Test(Square sq) const {
    return sq < 63 ? (((lo >> sq) & 1ULL) != 0) : (((hi >> (sq - 63)) & 1ULL) != 0);
  }

  constexpr void Set(Square sq) {
    if (sq < 63)
      lo |= 1ULL << sq;
    else
      hi |= 1ULL << (sq - 63);
  }

  constexpr void Clear(Square sq) {
    if (sq < 63)
      lo &= ~(1ULL << sq);
    else
      hi &= ~(1ULL << (sq - 63));
  }

  constexpr void Toggle(Square sq) {
    if (sq < 63)
      lo ^= 1ULL << sq;
    else
      hi ^= 1ULL << (sq - 63);
  }

  // Extracts and clears the lowest set square. Caller must ensure Any().
  Square PopLsb() {
    if (lo != 0) {
      const Square sq = std::countr_zero(lo);
      lo &= lo - 1;
      return sq;
    }
    const Square sq = std::countr_zero(hi) + 63;
    hi &= hi - 1;
    return sq;
  }

  Square Lsb() const {
    if (lo != 0) return std::countr_zero(lo);
    return std::countr_zero(hi) + 63;
  }

  constexpr Bitboard operator|(Bitboard o) const { return Bitboard(lo | o.lo, hi | o.hi); }
  constexpr Bitboard operator&(Bitboard o) const { return Bitboard(lo & o.lo, hi & o.hi); }
  constexpr Bitboard operator^(Bitboard o) const { return Bitboard(lo ^ o.lo, hi ^ o.hi); }
  constexpr Bitboard operator~() const { return Bitboard(lo ^ kLoMask, hi ^ kHiMask); }

  constexpr Bitboard& operator|=(Bitboard o) {
    lo |= o.lo;
    hi |= o.hi;
    return *this;
  }
  constexpr Bitboard& operator&=(Bitboard o) {
    lo &= o.lo;
    hi &= o.hi;
    return *this;
  }
  constexpr Bitboard& operator^=(Bitboard o) {
    lo ^= o.lo;
    hi ^= o.hi;
    return *this;
  }

  constexpr bool operator==(Bitboard o) const { return lo == o.lo && hi == o.hi; }
  constexpr bool operator!=(Bitboard o) const { return lo != o.lo || hi != o.hi; }
};

constexpr Bitboard AndNot(Bitboard a, Bitboard b) {
  return Bitboard(a.lo & ~b.lo, a.hi & ~b.hi);
}

namespace bb {

struct DiagEntry {
  uint64_t mask_lo = 0;
  uint64_t mask_hi = 0;
  uint64_t magic = 0;
  uint32_t offset = 0;
  uint8_t shift = 64;
};

struct Tables {
  std::array<Bitboard, kSquareNb> sq_bb{};
  std::array<Bitboard, 9> file_bb{};
  std::array<Bitboard, 9> rank_bb{};
  std::array<Bitboard, kColorNb> promo_zone{};
  // Legal drop target masks for each (color, piece_type), excluding dead ranks.
  std::array<std::array<Bitboard, kPieceTypeNb>, kColorNb> drop_mask{};
  // Step attacks for each (color, piece_type, square). Includes knight jumps,
  // gold/pro-piece steps, king 8-way steps, and horse/dragon single-step moves.
  std::array<std::array<std::array<Bitboard, kSquareNb>, kPieceTypeNb>, kColorNb> step{};
  // Strictly between `a` and `b` on a shared ray (empty if adjacent or unaligned).
  std::array<std::array<Bitboard, kSquareNb>, kSquareNb> between{};
  // Forward ray from `sq` along a lance's direction (used to mask file attacks).
  std::array<std::array<Bitboard, kSquareNb>, kColorNb> lance_ray{};
  // Empty-board diagonal pseudo-attacks (all 4 diagonal rays from `sq`).
  std::array<Bitboard, kSquareNb> bishop_pseudo{};

  // Rank attacks: 9 columns * 128 inner-7-bit occupancies -> 9-bit mask.
  std::array<std::array<uint16_t, 128>, 9> rank_attacks{};
  // File attacks: 81 squares * 128 inner-7-bit occupancies -> Bitboard.
  std::array<std::array<Bitboard, 128>, kSquareNb> file_attacks{};

  // Diagonal (+10 = SE/NW, +8 = SW/NE) sliding attack tables.
  std::array<DiagEntry, kSquareNb> diag_se{};
  std::array<DiagEntry, kSquareNb> diag_sw{};
  std::array<Bitboard, 2048> diag_se_attacks{};
  std::array<Bitboard, 2048> diag_sw_attacks{};

  Tables();
};

// Initialized once at startup (pointer-sized read on the hot path, no guard).
extern const Tables kTables;

inline Bitboard SquareBb(Square sq) {
  return kTables.sq_bb[sq];
}

inline Bitboard FileBb(int col) {
  return kTables.file_bb[col];
}

inline Bitboard RankBb(int rank_zero_based) {
  return kTables.rank_bb[rank_zero_based];
}

inline Bitboard PromoZone(Color c) {
  return kTables.promo_zone[c];
}

inline Bitboard DropMask(Color c, PieceType pt) {
  return kTables.drop_mask[c][pt];
}

inline Bitboard StepAttack(Color c, PieceType pt, Square sq) {
  return kTables.step[c][pt][sq];
}

inline Bitboard Between(Square a, Square b) {
  return kTables.between[a][b];
}

inline Bitboard LanceRay(Color c, Square sq) {
  return kTables.lance_ray[c][sq];
}

inline Bitboard BishopPseudo(Square sq) {
  return kTables.bishop_pseudo[sq];
}

inline Bitboard RankAttacks(Square sq, Bitboard occ) {
  const int rank = sq / 9;
  const int col = sq - rank * 9;
  if (rank < 7) {
    const int shift = rank * 9;
    const unsigned inner = static_cast<unsigned>((occ.lo >> (shift + 1)) & 0x7FULL);
    return Bitboard(static_cast<uint64_t>(kTables.rank_attacks[col][inner]) << shift, 0);
  }
  const int shift = (rank - 7) * 9;
  const unsigned inner = static_cast<unsigned>((occ.hi >> (shift + 1)) & 0x7FULL);
  return Bitboard(0, static_cast<uint64_t>(kTables.rank_attacks[col][inner]) << shift);
}

inline Bitboard FileAttacks(Square sq, Bitboard occ) {
  const int col = sq % 9;
  // Pack the 7 inner file squares (ranks 1..6 in lo at bits 9,18,27,36,45,54
  // and rank 7 in hi at bit 0) into one uint64_t, then compress to bits 57..63
  // via a single carry-free magic multiply.
  constexpr uint64_t kLoFileInner = 0x0040201008040200ULL;
  constexpr uint64_t kFileMagic =
      (1ULL << 57) | (1ULL << 49) | (1ULL << 41) | (1ULL << 33) | (1ULL << 25) | (1ULL << 17) |
      (1ULL << 9);
  const uint64_t packed = ((occ.lo >> col) & kLoFileInner) | ((occ.hi >> col) & 1ULL);
  const unsigned idx = static_cast<unsigned>((packed * kFileMagic) >> 57);
  return kTables.file_attacks[sq][idx];
}

inline Bitboard LanceAttacks(Color c, Square sq, Bitboard occ) {
  return FileAttacks(sq, occ) & kTables.lance_ray[c][sq];
}

inline Bitboard RookAttacks(Square sq, Bitboard occ) {
  return RankAttacks(sq, occ) | FileAttacks(sq, occ);
}

inline Bitboard DiagAttack(const DiagEntry& entry, const Bitboard* table, Bitboard occ) {
  const uint64_t bits = (occ.lo & entry.mask_lo) | (occ.hi & entry.mask_hi);
#if defined(__BMI2__)
  const uint64_t idx = _pext_u64(bits, entry.mask_lo | entry.mask_hi);
#else
  const uint64_t idx = (bits * entry.magic) >> entry.shift;
#endif
  return table[entry.offset + idx];
}

inline Bitboard BishopAttacks(Square sq, Bitboard occ) {
  return DiagAttack(kTables.diag_se[sq], kTables.diag_se_attacks.data(), occ) |
         DiagAttack(kTables.diag_sw[sq], kTables.diag_sw_attacks.data(), occ);
}

inline Bitboard PieceAttacks(Color c, PieceType pt, Square sq, Bitboard occ) {
  switch (pt) {
    case kLance:
      return LanceAttacks(c, sq, occ);
    case kBishop:
      return BishopAttacks(sq, occ);
    case kRook:
      return RookAttacks(sq, occ);
    case kHorse:
      return BishopAttacks(sq, occ) | StepAttack(c, kHorse, sq);
    case kDragon:
      return RookAttacks(sq, occ) | StepAttack(c, kDragon, sq);
    default:
      return StepAttack(c, pt, sq);
  }
}

}  // namespace bb
}  // namespace luna
