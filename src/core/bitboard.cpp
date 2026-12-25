#include "core/bitboard.hpp"

#include <cstring>

#include "core/attacks.hpp"

namespace luna::bb {
namespace {

#if !defined(__BMI2__)
class Rng64 {
 public:
  explicit Rng64(uint64_t seed) : state_(seed) {}
  uint64_t Next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1DULL;
  }
  uint64_t Sparse() { return Next() & Next() & Next(); }

 private:
  uint64_t state_;
};
#endif

Bitboard RayAttacksSlow(Square sq, Direction d1, Direction d2, Bitboard occ) {
  Bitboard res;
  for (const Direction d : {d1, d2}) {
    const SquareList& line = Ray(sq, d);
    for (int i = 0; i < line.size; ++i) {
      const Square to = line.squares[i];
      res.Set(to);
      if (occ.Test(to)) break;
    }
  }
  return res;
}

// Build inner-square mask along directions (d1, d2) excluding board edges.
void BuildDiagMask(Square sq, Direction d1, Direction d2, uint64_t& mask_lo, uint64_t& mask_hi) {
  Bitboard mask;
  for (const Direction d : {d1, d2}) {
    const SquareList& line = Ray(sq, d);
    // Exclude the last square on each ray since an edge square cannot block
    // any square behind it.
    for (int i = 0; i + 1 < line.size; ++i) mask.Set(line.squares[i]);
  }
  mask_lo = mask.lo;
  mask_hi = mask.hi;
}

void BuildDiagTable(std::array<DiagEntry, kSquareNb>& entries,
                    std::array<Bitboard, 2048>& table,
                    Direction d1,
                    Direction d2,
                    [[maybe_unused]] uint64_t seed) {
#if !defined(__BMI2__)
  Rng64 rng(seed);
#endif
  uint32_t offset = 0;

  for (Square sq = 0; sq < kSquareNb; ++sq) {
    DiagEntry& entry = entries[sq];
    BuildDiagMask(sq, d1, d2, entry.mask_lo, entry.mask_hi);
    const uint64_t combined = entry.mask_lo | entry.mask_hi;
    const int bits = std::popcount(combined);
    const uint32_t subsets = 1u << bits;
    entry.offset = offset;

    // Collect every subset of `combined` and its exact attack bitboard.
    uint64_t subset_keys[128];
    Bitboard subset_attacks[128];

    // Map each set bit of `combined` back to whether it came from lo or hi.
    uint64_t sub = 0;
    for (uint32_t k = 0; k < subsets; ++k) {
      subset_keys[k] = sub;
      const Bitboard occ(sub & entry.mask_lo, sub & entry.mask_hi);
      subset_attacks[k] = RayAttacksSlow(sq, d1, d2, occ);
      sub = (sub - combined) & combined;
    }

#if defined(__BMI2__)
    entry.magic = 0;
    entry.shift = 0;
    for (uint32_t k = 0; k < subsets; ++k) {
      const uint64_t idx = _pext_u64(subset_keys[k], combined);
      table[offset + idx] = subset_attacks[k];
    }
#else
    if (bits == 0) {
      entry.magic = 0;
      entry.shift = 0;
      table[offset] = subset_attacks[0];
    } else {
      entry.shift = static_cast<uint8_t>(64 - bits);
      Bitboard used[128];
      int epoch[128] = {};
      int cur_epoch = 0;
      while (true) {
        const uint64_t magic = rng.Sparse();
        ++cur_epoch;
        bool ok = true;
        for (uint32_t k = 0; k < subsets; ++k) {
          const uint32_t idx = static_cast<uint32_t>((subset_keys[k] * magic) >> entry.shift);
          if (epoch[idx] != cur_epoch) {
            epoch[idx] = cur_epoch;
            used[idx] = subset_attacks[k];
          } else if (used[idx] != subset_attacks[k]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          entry.magic = magic;
          for (uint32_t k = 0; k < subsets; ++k) {
            const uint32_t idx = static_cast<uint32_t>((subset_keys[k] * magic) >> entry.shift);
            table[offset + idx] = subset_attacks[k];
          }
          break;
        }
      }
    }
#endif
    offset += subsets;
  }
}

}  // namespace

Tables::Tables() {
  for (Square sq = 0; sq < kSquareNb; ++sq) {
    sq_bb[sq].Set(sq);
    file_bb[ColumnOf(sq)].Set(sq);
    rank_bb[sq / 9].Set(sq);
  }

  for (Square sq = 0; sq < kSquareNb; ++sq) {
    if (InPromotionZone(kBlack, sq)) promo_zone[kBlack].Set(sq);
    if (InPromotionZone(kWhite, sq)) promo_zone[kWhite].Set(sq);
  }

  // Drop masks (legal non-dead ranks per piece type).
  for (int c = 0; c < kColorNb; ++c) {
    const Color color = static_cast<Color>(c);
    for (int pt = 0; pt < kPieceTypeNb; ++pt) drop_mask[c][pt] = Bitboard::All();
    const Bitboard back1 = color == kBlack ? rank_bb[0] : rank_bb[8];
    const Bitboard back2 = color == kBlack ? (rank_bb[0] | rank_bb[1]) : (rank_bb[7] | rank_bb[8]);
    drop_mask[c][kPawn] = ~back1;
    drop_mask[c][kLance] = ~back1;
    drop_mask[c][kKnight] = ~back2;
  }

  // Step attacks (including knight jumps).
  for (int c = 0; c < kColorNb; ++c) {
    const Color color = static_cast<Color>(c);
    for (int pt = 0; pt < kPieceTypeNb; ++pt) {
      const PieceType piece = static_cast<PieceType>(pt);
      for (Square sq = 0; sq < kSquareNb; ++sq) {
        Bitboard mask;
        for (uint8_t steps = StepDirections(color, piece); steps != 0; steps &= steps - 1) {
          const Direction d = static_cast<Direction>(std::countr_zero(steps));
          const Square to = Neighbor(sq, d);
          if (to != kSquareNone) mask.Set(to);
        }
        if (piece == kKnight) {
          for (const uint8_t to : KnightAttacks(color, sq)) mask.Set(to);
        }
        step[c][pt][sq] = mask;
      }
    }
  }

  // Between table and lance forward rays.
  for (Square a = 0; a < kSquareNb; ++a) {
    for (int d = 0; d < kDirectionNb; ++d) {
      const SquareList& line = Ray(a, static_cast<Direction>(d));
      Bitboard acc;
      for (int i = 0; i < line.size; ++i) {
        const Square b = line.squares[i];
        between[a][b] = acc;
        acc.Set(b);
      }
    }
    for (int c = 0; c < kColorNb; ++c) {
      const Direction fwd = (c == kBlack) ? kNorth : kSouth;
      const SquareList& line = Ray(a, fwd);
      for (int i = 0; i < line.size; ++i) lance_ray[c][a].Set(line.squares[i]);
    }
  }

  // Rank attacks (9-bit mask per column and 7-bit inner occupancy).
  for (int col = 0; col < 9; ++col) {
    for (unsigned inner = 0; inner < 128; ++inner) {
      const unsigned occ9 = inner << 1;
      uint16_t att = 0;
      for (int x = col - 1; x >= 0; --x) {
        att |= static_cast<uint16_t>(1u << x);
        if ((occ9 >> x) & 1u) break;
      }
      for (int x = col + 1; x < 9; ++x) {
        att |= static_cast<uint16_t>(1u << x);
        if ((occ9 >> x) & 1u) break;
      }
      rank_attacks[col][inner] = att;
    }
  }

  // File attacks (matches the carry-free magic bit ordering in FileAttacks()).
  for (Square sq = 0; sq < kSquareNb; ++sq) {
    const int col = ColumnOf(sq);
    constexpr uint64_t kFileMagic =
        (1ULL << 57) | (1ULL << 49) | (1ULL << 41) | (1ULL << 33) | (1ULL << 25) | (1ULL << 17) |
        (1ULL << 9);
    for (unsigned bits = 0; bits < 128; ++bits) {
      // Bit 0..5 -> ranks 1..6 (lo), bit 6 -> rank 7 (hi).
      Bitboard occ;
      uint64_t packed = 0;
      for (int r = 1; r <= 6; ++r) {
        if ((bits >> (r - 1)) & 1u) {
          occ.Set(r * 9 + col);
          packed |= 1ULL << (r * 9);
        }
      }
      if ((bits >> 6) & 1u) {
        occ.Set(7 * 9 + col);
        packed |= 1ULL;
      }
      const unsigned idx = static_cast<unsigned>((packed * kFileMagic) >> 57);
      file_attacks[sq][idx] = RayAttacksSlow(sq, kNorth, kSouth, occ);
    }
  }

  // Diagonal sliding attack tables.
  BuildDiagTable(diag_se, diag_se_attacks, kSouthEast, kNorthWest, 0x9E3779B97F4A7C15ULL);
  BuildDiagTable(diag_sw, diag_sw_attacks, kSouthWest, kNorthEast, 0xBF58476D1CE4E5B9ULL);
  for (Square sq = 0; sq < kSquareNb; ++sq) {
    bishop_pseudo[sq] =
        RayAttacksSlow(sq, kSouthEast, kNorthWest, Bitboard{}) |
        RayAttacksSlow(sq, kSouthWest, kNorthEast, Bitboard{});
  }
}

const Tables kTables;

}  // namespace luna::bb
