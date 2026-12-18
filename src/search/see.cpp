#include "search/see.hpp"

#include <algorithm>
#include <array>

#include "core/bitboard.hpp"
#include "search/eval.hpp"

namespace luna {
namespace {

constexpr int kMaxSwaps = 48;

// Pieces ordered by increasing PieceValue (matching eval.cpp's kValues):
// Pawn(90) < Lance(315) < Knight(405) < Silver(495) < Gold/Pro*(540)
// < Bishop(855) < Horse(945) < Rook(990) < Dragon(1395) < King(15000).
constexpr std::array<PieceType, 14> kAttackerOrder = {
    kPawn,      kLance,     kKnight,   kSilver,  kProPawn, kProLance, kProKnight,
    kProSilver, kGold,      kBishop,   kHorse,   kRook,    kDragon,   kKing,
};

// Returns the least valuable piece type of `side` currently attacking `to`,
// setting `from_sq` to its square, or kNoPieceType when none remains.
PieceType LeastValuableAttacker(const Position& pos,
                                Bitboard attackers,
                                Color side,
                                Square& from_sq) {
  const Bitboard side_att = attackers & pos.Pieces(side);
  if (side_att.Empty()) return kNoPieceType;

  for (const PieceType pt : kAttackerOrder) {
    const Bitboard b = side_att & pos.Pieces(pt);
    if (b.Any()) {
      from_sq = b.Lsb();
      return pt;
    }
  }
  return kNoPieceType;
}

}  // namespace

int See(const Position& pos, Move m) {
  const Square to = m.To();
  Bitboard occ = pos.Occupied();

  std::array<int, kMaxSwaps> gain;
  const Piece victim = pos.PieceOn(to);
  gain[0] = victim == kNoPiece ? 0 : eval::CaptureValue(TypeOf(victim));

  PieceType occupant;
  if (m.IsDrop()) {
    occupant = m.DroppedType();
  } else {
    const Square from = m.From();
    const PieceType mover = TypeOf(pos.PieceOn(from));
    occupant = mover;
    if (m.IsPromotion()) {
      gain[0] += eval::PromotionGain(mover);
      occupant = PromotedType(mover);
    }
    occ ^= bb::SquareBb(from);
  }

  // All pieces attacking `to` (for both sides) after the initial mover leaves.
  Bitboard attackers =
      (pos.AttackersTo(to, kBlack, occ) | pos.AttackersTo(to, kWhite, occ)) & occ;

  // Sliding pieces whose x-rays may be uncovered as pieces leave the board.
  const Bitboard rooks = pos.Pieces(kRook) | pos.Pieces(kDragon);
  const Bitboard bishops = pos.Pieces(kBishop) | pos.Pieces(kHorse);
  const Bitboard b_lances = pos.Pieces(kBlack, kLance);
  const Bitboard w_lances = pos.Pieces(kWhite, kLance);

  int depth = 0;
  Color side = Opponent(pos.SideToMove());
  while (depth + 1 < kMaxSwaps) {
    if (occupant == kKing) break;

    Square from_sq = kSquareNone;
    const PieceType attacker = LeastValuableAttacker(pos, attackers, side, from_sq);
    if (attacker == kNoPieceType) break;

    if (attacker == kKing) {
      if ((attackers & pos.Pieces(Opponent(side))).Any()) break;
    }

    ++depth;
    gain[depth] = eval::CaptureValue(occupant) - gain[depth - 1];

    occupant = attacker;
    occ ^= bb::SquareBb(from_sq);

    // Uncover any slider (rook, dragon, bishop, horse, lance) standing behind
    // the spent attacker.
    attackers |= (bb::RookAttacks(to, occ) & rooks) | (bb::BishopAttacks(to, occ) & bishops) |
                 (bb::LanceAttacks(kWhite, to, occ) & b_lances) |
                 (bb::LanceAttacks(kBlack, to, occ) & w_lances);
    attackers &= occ;

    side = Opponent(side);
  }

  while (--depth >= 0) gain[depth] = -std::max(-gain[depth], gain[depth + 1]);
  return gain[0];
}

bool SeeGe(const Position& pos, Move m, int threshold) {
  const Square to = m.To();
  const Piece victim = pos.PieceOn(to);
  int swap = (victim == kNoPiece ? 0 : eval::CaptureValue(TypeOf(victim))) - threshold;

  Bitboard occ = pos.Occupied();
  PieceType occupant;
  if (m.IsDrop()) {
    occupant = m.DroppedType();
  } else {
    const Square from = m.From();
    const PieceType mover = TypeOf(pos.PieceOn(from));
    occupant = mover;
    if (m.IsPromotion()) {
      swap += eval::PromotionGain(mover);
      occupant = PromotedType(mover);
    }
    occ ^= bb::SquareBb(from);
  }

  if (swap < 0) return false;
  if (occupant == kKing) return true;
  swap = eval::CaptureValue(occupant) - swap;
  if (swap <= 0) return true;

  Bitboard attackers =
      (pos.AttackersTo(to, kBlack, occ) | pos.AttackersTo(to, kWhite, occ)) & occ;
  const Bitboard rooks = pos.Pieces(kRook) | pos.Pieces(kDragon);
  const Bitboard bishops = pos.Pieces(kBishop) | pos.Pieces(kHorse);
  const Bitboard b_lances = pos.Pieces(kBlack, kLance);
  const Bitboard w_lances = pos.Pieces(kWhite, kLance);

  int res = 1;
  Color side = Opponent(pos.SideToMove());
  while (true) {
    Square from_sq = kSquareNone;
    const PieceType attacker = LeastValuableAttacker(pos, attackers, side, from_sq);
    if (attacker == kNoPieceType) break;

    if (attacker == kKing) {
      if ((attackers & pos.Pieces(Opponent(side))).Any()) break;
      res ^= 1;
      break;
    }

    res ^= 1;
    swap = eval::CaptureValue(attacker) - swap;
    if (swap < res) break;

    occ ^= bb::SquareBb(from_sq);
    attackers |= (bb::RookAttacks(to, occ) & rooks) | (bb::BishopAttacks(to, occ) & bishops) |
                 (bb::LanceAttacks(kWhite, to, occ) & b_lances) |
                 (bb::LanceAttacks(kBlack, to, occ) & w_lances);
    attackers &= occ;

    side = Opponent(side);
  }

  return res != 0;
}

}  // namespace luna
