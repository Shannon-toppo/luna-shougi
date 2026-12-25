#include "core/movegen.hpp"

#include <bit>

#include "core/attacks.hpp"
#include "core/bitboard.hpp"

namespace luna::movegen {
namespace {

// A move to `to` is worth generating without promotion only if the piece would
// still have somewhere to go afterwards (行きどころのない駒).
bool CanStayUnpromoted(Color us, PieceType pt, Square to) {
  const int rank = RelativeRankOf(us, to);
  switch (pt) {
    case kPawn:
    case kLance:
      return rank >= 2;
    case kKnight:
      return rank >= 3;
    default:
      return true;
  }
}

void AddBoardMove(Color us, PieceType pt, Square from, Square to, MoveList& out) {
  if (CanPromoteType(pt) && (InPromotionZone(us, from) || InPromotionZone(us, to))) {
    out.Add(Move::Normal(from, to, true));
  }
  if (CanStayUnpromoted(us, pt, to)) out.Add(Move::Normal(from, to, false));
}

void AddCaptureOrPromotion(Color us, PieceType pt, Square from, Square to, bool is_capture,
                           MoveList& out) {
  const bool can_promote =
      CanPromoteType(pt) && (InPromotionZone(us, from) || InPromotionZone(us, to));
  if (can_promote) out.Add(Move::Normal(from, to, true));
  if (is_capture && CanStayUnpromoted(us, pt, to)) out.Add(Move::Normal(from, to, false));
}

Bitboard PawnFilesMask(const Position& pos, Color us) {
  Bitboard files;
  Bitboard pawns = pos.Pieces(us, kPawn);
  while (pawns.Any()) files |= bb::FileBb(ColumnOf(pawns.PopLsb()));
  return files;
}

void GenerateDropsOn(const Position& pos, Color us, Bitboard targets, MoveList& out) {
  if (targets.Empty()) return;

  const bool have_pawn = pos.HandCount(us, kPawn) > 0;
  const Bitboard pawn_files = have_pawn ? PawnFilesMask(pos, us) : Bitboard{};

  for (const PieceType pt : kHandTypes) {
    if (pos.HandCount(us, pt) == 0) continue;
    Bitboard dst = targets & bb::DropMask(us, pt);
    if (pt == kPawn) dst = AndNot(dst, pawn_files);
    while (dst.Any()) out.Add(Move::Drop(pt, dst.PopLsb()));
  }
}

bool CheckMoveLegalityFull(Position& pos, Move m, Color us) {
  pos.DoMove(m);
  bool legal = !pos.IsKingAttacked(us);
  if (legal && m.IsDrop() && m.DroppedType() == kPawn && pos.InCheck()) {
    legal = !IsCheckmate(pos);
  }
  pos.UndoMove();
  return legal;
}

// Computes pinned pieces bitboard for `us`. Works both in and out of check:
// when in check, any friendly piece pinned by a non-checking slider cannot
// move to block/capture the checker without uncovering a second check.
Bitboard PinnedBitboard(const Position& pos, Color us, Square ksq) {
  Bitboard pinned;
  if (ksq == kSquareNone) return pinned;
  const Color them = Opponent(us);
  const Bitboard occ = pos.Occupied();
  const Bitboard own = pos.Pieces(us);

  const Bitboard rook_axes = bb::FileBb(ColumnOf(ksq)) | bb::RankBb(ksq / 9);
  Bitboard snipers = (rook_axes & pos.Rooks(them)) |
                     (bb::BishopPseudo(ksq) & pos.Bishops(them)) |
                     (bb::LanceRay(us, ksq) & pos.Pieces(them, kLance));
  while (snipers.Any()) {
    const Square s = snipers.PopLsb();
    const Bitboard between = bb::Between(ksq, s) & occ;
    if (between.Any() && !between.MoreThanOne() && (between & own).Any()) {
      pinned |= between;
    }
  }
  return pinned;
}

// Direct legal evasion generator when `us` is in check. Avoids generating
// irrelevant moves/drops and avoids DoMove/UndoMove for every move except a
// rare checking pawn-drop block (打ち歩詰め).
void GenerateLegalEvasions(Position& pos, MoveList& out) {
  const Color us = pos.SideToMove();
  const Color them = Opponent(us);
  const Square ksq = pos.KingSquare(us);
  const Bitboard occ = pos.Occupied();
  const Bitboard own = pos.Pieces(us);
  const Bitboard checkers = pos.AttackersTo(ksq, them, occ);

  // 1. King moves to any square not occupied by us and not attacked by `them`
  //    once our king vacates `ksq` (handles sliding x-ray through `ksq`).
  const Bitboard occ_no_king = occ ^ bb::SquareBb(ksq);
  Bitboard king_dst = AndNot(bb::StepAttack(us, kKing, ksq), own);
  while (king_dst.Any()) {
    const Square to = king_dst.PopLsb();
    if (pos.AttackersTo(to, them, occ_no_king).Empty()) {
      out.Add(Move::Normal(ksq, to, false));
    }
  }

  // 2. Double check: only king evasions can be legal.
  if (checkers.MoreThanOne()) return;

  // 3. Single check: capture the checker or interpose on the ray between king
  //    and checker with any unpinned non-king piece or drop.
  const Square checker_sq = checkers.Lsb();
  const Bitboard between = bb::Between(ksq, checker_sq);
  const Bitboard target = between | bb::SquareBb(checker_sq);
  const Bitboard pinned = PinnedBitboard(pos, us, ksq);

  Bitboard movers = AndNot(own, bb::SquareBb(ksq) | pinned);
  while (movers.Any()) {
    const Square from = movers.PopLsb();
    const PieceType pt = TypeOf(pos.PieceOn(from));
    Bitboard dst = bb::PieceAttacks(us, pt, from, occ) & target;
    while (dst.Any()) AddBoardMove(us, pt, from, dst.PopLsb(), out);
  }

  if (between.Any()) {
    const Square enemy_king = pos.KingSquare(them);
    const Square pawn_check_sq =
        enemy_king == kSquareNone ? kSquareNone : Neighbor(enemy_king, us == kBlack ? kSouth : kNorth);

    const bool have_pawn = pos.HandCount(us, kPawn) > 0;
    const Bitboard pawn_files = have_pawn ? PawnFilesMask(pos, us) : Bitboard{};

    for (const PieceType pt : kHandTypes) {
      if (pos.HandCount(us, pt) == 0) continue;
      Bitboard dst = between & bb::DropMask(us, pt);
      if (pt == kPawn) dst = AndNot(dst, pawn_files);
      while (dst.Any()) {
        const Square to = dst.PopLsb();
        const Move m = Move::Drop(pt, to);
        if (pt == kPawn && to == pawn_check_sq) {
          pos.DoMove(m);
          const bool legal = !IsCheckmate(pos);
          pos.UndoMove();
          if (!legal) continue;
        }
        out.Add(m);
      }
    }
  }
}

}  // namespace

PinInfo ComputePins(const Position& pos, Color us) {
  PinInfo info;
  info.own_king = pos.KingSquare(us);

  const Color them = Opponent(us);
  const Square enemy_king = pos.KingSquare(them);
  if (enemy_king != kSquareNone) {
    info.pawn_check_sq = Neighbor(enemy_king, us == kBlack ? kSouth : kNorth);
  }

  if (info.own_king == kSquareNone) return info;

  const Bitboard occ = pos.Occupied();
  const Bitboard own = pos.Pieces(us);
  const Bitboard rook_axes = bb::FileBb(ColumnOf(info.own_king)) | bb::RankBb(info.own_king / 9);
  Bitboard snipers = (rook_axes & pos.Rooks(them)) |
                     (bb::BishopPseudo(info.own_king) & pos.Bishops(them)) |
                     (bb::LanceRay(us, info.own_king) & pos.Pieces(them, kLance));
  while (snipers.Any()) {
    const Square s = snipers.PopLsb();
    const Bitboard between = bb::Between(info.own_king, s) & occ;
    if (between.Any() && !between.MoreThanOne() && (between & own).Any()) {
      info.pinned |= between;
    }
  }
  return info;
}

bool IsMoveLegalNotInCheck(Position& pos, Move m, const PinInfo& pins) {
  if (m.IsDrop()) {
    if (m.DroppedType() == kPawn && m.To() == pins.pawn_check_sq) {
      pos.DoMove(m);
      const bool legal = !IsCheckmate(pos);
      pos.UndoMove();
      return legal;
    }
    return true;
  }

  const Square from = m.From();
  if (from == pins.own_king) {
    const Color them = Opponent(pos.SideToMove());
    const Bitboard occ_no_king = pos.Occupied() ^ bb::SquareBb(from);
    return pos.AttackersTo(m.To(), them, occ_no_king).Empty();
  }

  if (!pins.pinned.Test(from)) return true;

  const int8_t pin = DirectionBetween(pins.own_king, from);
  const int8_t move_dir = DirectionBetween(from, m.To());
  return move_dir == pin || move_dir == static_cast<int8_t>(Opposite(static_cast<Direction>(pin)));
}

bool IsPseudoLegal(const Position& pos, Move m) {
  if (m.IsNone()) return false;
  const Square to = m.To();
  if (!IsSquareValid(to)) return false;

  const Color us = pos.SideToMove();

  if (m.IsDrop()) {
    if (m.IsPromotion()) return false;
    const PieceType pt = m.DroppedType();
    if (pt < kPawn || pt > kGold) return false;
    if (pos.HandCount(us, pt) <= 0) return false;
    if (pos.PieceOn(to) != kNoPiece) return false;
    if (!bb::DropMask(us, pt).Test(to)) return false;
    if (pt == kPawn && (pos.Pieces(us, kPawn) & bb::FileBb(ColumnOf(to))).Any()) return false;
    return true;
  }

  const Square from = m.From();
  if (!IsSquareValid(from) || from == to) return false;

  const Piece p = pos.PieceOn(from);
  if (p == kNoPiece || ColorOf(p) != us) return false;

  const Piece target = pos.PieceOn(to);
  if (target != kNoPiece && ColorOf(target) == us) return false;

  const PieceType pt = TypeOf(p);
  if (m.IsPromotion()) {
    if (!CanPromoteType(pt)) return false;
    if (!InPromotionZone(us, from) && !InPromotionZone(us, to)) return false;
  } else {
    if (!CanStayUnpromoted(us, pt, to)) return false;
  }

  return bb::PieceAttacks(us, pt, from, pos.Occupied()).Test(to);
}

void GeneratePseudoLegal(const Position& pos, MoveList& out) {
  const Color us = pos.SideToMove();
  const Bitboard occ = pos.Occupied();
  const Bitboard own = pos.Pieces(us);

  Bitboard movers = own;
  while (movers.Any()) {
    const Square from = movers.PopLsb();
    const PieceType pt = TypeOf(pos.PieceOn(from));
    Bitboard dst = AndNot(bb::PieceAttacks(us, pt, from, occ), own);
    while (dst.Any()) AddBoardMove(us, pt, from, dst.PopLsb(), out);
  }
  GenerateDropsOn(pos, us, ~occ, out);
}

void GeneratePseudoLegalCaptures(const Position& pos, MoveList& out) {
  const Color us = pos.SideToMove();
  const Bitboard occ = pos.Occupied();
  const Bitboard enemy = pos.Pieces(Opponent(us));
  const Bitboard empty = ~occ;
  const Bitboard promo_zone = bb::PromoZone(us);

  Bitboard movers = pos.Pieces(us);
  while (movers.Any()) {
    const Square from = movers.PopLsb();
    const PieceType pt = TypeOf(pos.PieceOn(from));
    const Bitboard att = bb::PieceAttacks(us, pt, from, occ);

    Bitboard caps = att & enemy;
    while (caps.Any()) AddCaptureOrPromotion(us, pt, from, caps.PopLsb(), true, out);

    if (CanPromoteType(pt)) {
      Bitboard promos = att & empty;
      if (!InPromotionZone(us, from)) promos &= promo_zone;
      while (promos.Any()) out.Add(Move::Normal(from, promos.PopLsb(), true));
    }
  }
}

void GeneratePseudoLegalQuiets(const Position& pos, MoveList& out) {
  const Color us = pos.SideToMove();
  const Bitboard occ = pos.Occupied();
  const Bitboard empty = ~occ;

  Bitboard movers = pos.Pieces(us);
  while (movers.Any()) {
    const Square from = movers.PopLsb();
    const PieceType pt = TypeOf(pos.PieceOn(from));
    Bitboard dst = bb::PieceAttacks(us, pt, from, occ) & empty;
    while (dst.Any()) {
      const Square to = dst.PopLsb();
      if (CanStayUnpromoted(us, pt, to)) out.Add(Move::Normal(from, to, false));
    }
  }
  GenerateDropsOn(pos, us, empty, out);
}

void GenerateLegal(Position& pos, MoveList& out) {
  if (pos.InCheck()) {
    GenerateLegalEvasions(pos, out);
    return;
  }

  const Color us = pos.SideToMove();
  const PinInfo pins = ComputePins(pos, us);
  const Bitboard occ = pos.Occupied();
  const Bitboard own = pos.Pieces(us);

  Bitboard movers = own;
  while (movers.Any()) {
    const Square from = movers.PopLsb();
    const PieceType pt = TypeOf(pos.PieceOn(from));
    Bitboard dst = AndNot(bb::PieceAttacks(us, pt, from, occ), own);
    if (from == pins.own_king) {
      const Color them = Opponent(us);
      const Bitboard occ_no_king = occ ^ bb::SquareBb(from);
      while (dst.Any()) {
        const Square to = dst.PopLsb();
        if (pos.AttackersTo(to, them, occ_no_king).Empty()) {
          out.Add(Move::Normal(from, to, false));
        }
      }
    } else if (pins.pinned.Test(from)) {
      const int8_t pin = DirectionBetween(pins.own_king, from);
      const int8_t opp = static_cast<int8_t>(Opposite(static_cast<Direction>(pin)));
      while (dst.Any()) {
        const Square to = dst.PopLsb();
        const int8_t d = DirectionBetween(from, to);
        if (d == pin || d == opp) AddBoardMove(us, pt, from, to, out);
      }
    } else {
      while (dst.Any()) AddBoardMove(us, pt, from, dst.PopLsb(), out);
    }
  }

  const Bitboard empty = ~occ;
  if (empty.Any()) {
    const bool have_pawn = pos.HandCount(us, kPawn) > 0;
    const Bitboard pawn_files = have_pawn ? PawnFilesMask(pos, us) : Bitboard{};

    for (const PieceType pt : kHandTypes) {
      if (pos.HandCount(us, pt) == 0) continue;
      Bitboard dst = empty & bb::DropMask(us, pt);
      if (pt == kPawn) dst = AndNot(dst, pawn_files);
      while (dst.Any()) {
        const Square to = dst.PopLsb();
        const Move m = Move::Drop(pt, to);
        if (pt == kPawn && to == pins.pawn_check_sq) {
          pos.DoMove(m);
          const bool legal = !IsCheckmate(pos);
          pos.UndoMove();
          if (!legal) continue;
        }
        out.Add(m);
      }
    }
  }
}

MoveList GenerateLegal(Position& pos) {
  MoveList moves;
  GenerateLegal(pos, moves);
  return moves;
}

void GenerateLegalCaptures(Position& pos, MoveList& out) {
  MoveList pseudo;
  GeneratePseudoLegalCaptures(pos, pseudo);

  const Color us = pos.SideToMove();
  if (!pos.InCheck()) {
    const PinInfo pins = ComputePins(pos, us);
    for (const Move m : pseudo) {
      if (IsMoveLegalNotInCheck(pos, m, pins)) out.Add(m);
    }
    return;
  }

  for (const Move m : pseudo) {
    pos.DoMove(m);
    const bool legal = !pos.IsKingAttacked(us);
    pos.UndoMove();
    if (legal) out.Add(m);
  }
}

bool IsCheckmate(Position& pos) {
  if (!pos.InCheck()) return false;

  const Color us = pos.SideToMove();
  const Color them = Opponent(us);
  const Square ksq = pos.KingSquare(us);
  const Bitboard occ = pos.Occupied();
  const Bitboard own = pos.Pieces(us);
  const Bitboard checkers = pos.AttackersTo(ksq, them, occ);

  // 1. King escape?
  const Bitboard occ_no_king = occ ^ bb::SquareBb(ksq);
  Bitboard king_dst = AndNot(bb::StepAttack(us, kKing, ksq), own);
  while (king_dst.Any()) {
    if (pos.AttackersTo(king_dst.PopLsb(), them, occ_no_king).Empty()) return false;
  }

  // 2. Double check with no king escape -> mate.
  if (checkers.MoreThanOne()) return true;

  // 3. Single check: any unpinned non-king capture of checker or interposition?
  const Square checker_sq = checkers.Lsb();
  const Bitboard between = bb::Between(ksq, checker_sq);
  const Bitboard target = between | bb::SquareBb(checker_sq);
  const Bitboard pinned = PinnedBitboard(pos, us, ksq);

  Bitboard movers = AndNot(own, bb::SquareBb(ksq) | pinned);
  while (movers.Any()) {
    const Square from = movers.PopLsb();
    const PieceType pt = TypeOf(pos.PieceOn(from));
    if ((bb::PieceAttacks(us, pt, from, occ) & target).Any()) return false;
  }

  if (between.Any()) {
    const Square enemy_king = pos.KingSquare(them);
    const Square pawn_check_sq =
        enemy_king == kSquareNone ? kSquareNone : Neighbor(enemy_king, us == kBlack ? kSouth : kNorth);
    const bool have_pawn = pos.HandCount(us, kPawn) > 0;
    const Bitboard pawn_files = have_pawn ? PawnFilesMask(pos, us) : Bitboard{};

    for (const PieceType pt : kHandTypes) {
      if (pos.HandCount(us, pt) == 0) continue;
      Bitboard dst = between & bb::DropMask(us, pt);
      if (pt == kPawn) dst = AndNot(dst, pawn_files);
      while (dst.Any()) {
        const Square to = dst.PopLsb();
        if (pt == kPawn && to == pawn_check_sq) {
          pos.DoMove(Move::Drop(pt, to));
          const bool legal = !IsCheckmate(pos);
          pos.UndoMove();
          if (!legal) continue;
        }
        return false;
      }
    }
  }

  return true;
}

bool IsLegal(Position& pos, Move m) {
  if (!IsPseudoLegal(pos, m)) return false;
  return CheckMoveLegalityFull(pos, m, pos.SideToMove());
}

}  // namespace luna::movegen
