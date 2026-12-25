#include "search/see.hpp"

#include <algorithm>
#include <array>

#include "core/attacks.hpp"
#include "core/bitboard.hpp"
#include "search/eval.hpp"

namespace luna {
namespace {

constexpr int kMaxSwaps = 48;

// Returns the least valuable piece type of `side` currently attacking `to`,
// setting `from_sq` to its square, or kNoPieceType when none remains.
// Checks piece types in exact PieceValue order (matching eval.cpp's kValues):
// Pawn(90) < Lance(315) < Knight(405) < Silver(495) < Pro*/Gold(540)
// < Bishop(855) < Horse(945) < Rook(990) < Dragon(1395) < King(15000),
// guarding the five 540-value gold-like types with a single GoldLike check.
PieceType LeastValuableAttacker(const Position& pos,
                                Bitboard attackers,
                                Color side,
                                Square& from_sq) {
  const Bitboard side_att = attackers & pos.Pieces(side);
  if (side_att.Empty()) return kNoPieceType;

  Bitboard b;
  if ((b = side_att & pos.Pieces(kPawn)).Any()) {
    from_sq = b.Lsb();
    return kPawn;
  }
  if ((b = side_att & pos.Pieces(kLance)).Any()) {
    from_sq = b.Lsb();
    return kLance;
  }
  if ((b = side_att & pos.Pieces(kKnight)).Any()) {
    from_sq = b.Lsb();
    return kKnight;
  }
  if ((b = side_att & pos.Pieces(kSilver)).Any()) {
    from_sq = b.Lsb();
    return kSilver;
  }
  if ((side_att & pos.GoldLike(side)).Any()) {
    for (const PieceType pt : {kProPawn, kProLance, kProKnight, kProSilver, kGold}) {
      if ((b = side_att & pos.Pieces(pt)).Any()) {
        from_sq = b.Lsb();
        return pt;
      }
    }
  }
  for (const PieceType pt : {kBishop, kHorse, kRook, kDragon, kKing}) {
    if ((b = side_att & pos.Pieces(pt)).Any()) {
      from_sq = b.Lsb();
      return pt;
    }
  }
  return kNoPieceType;
}

// Uncovers only the slider axis that `from_sq` just vacated relative to `to`.
// Knights never block any ray, and a piece on a diagonal/rank/file can only
// uncover sliders along that same line.
inline void UncoverXray(Bitboard& attackers,
                        Square to,
                        Square from_sq,
                        PieceType attacker,
                        Bitboard occ,
                        Bitboard rooks,
                        Bitboard bishops,
                        Bitboard b_lances,
                        Bitboard w_lances) {
  if (attacker == kKnight) return;
  const int8_t dir = DirectionBetween(to, from_sq);
  if (dir < 0) return;
  if ((dir & 1) != 0) {
    if ((bb::BishopPseudo(to) & bishops & occ).Any()) {
      attackers |= bb::BishopAttacks(to, occ) & bishops;
    }
  } else if (dir == kEast || dir == kWest) {
    if ((bb::RankBb(to / 9) & rooks & occ).Any()) {
      attackers |= bb::RankAttacks(to, occ) & rooks;
    }
  } else {
    const Bitboard file_sliders =
        ((bb::FileBb(ColumnOf(to)) & rooks) | (bb::LanceRay(kWhite, to) & b_lances) |
         (bb::LanceRay(kBlack, to) & w_lances)) &
        occ;
    if (file_sliders.Any()) {
      attackers |= bb::FileAttacks(to, occ) & file_sliders;
    }
  }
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

    UncoverXray(attackers, to, from_sq, attacker, occ, rooks, bishops, b_lances, w_lances);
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
    UncoverXray(attackers, to, from_sq, attacker, occ, rooks, bishops, b_lances, w_lances);
    attackers &= occ;

    side = Opponent(side);
  }

  return res != 0;
}

}  // namespace luna
