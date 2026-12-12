#include "core/movegen.hpp"

#include <bit>

#include "core/attacks.hpp"

namespace luna::movegen {
namespace {

Direction LowestDirection(uint8_t mask) {
  return static_cast<Direction>(std::countr_zero(mask));
}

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

void AddQuietBoardMove(Color us, PieceType pt, Square from, Square to, MoveList& out) {
  if (CanStayUnpromoted(us, pt, to)) out.Add(Move::Normal(from, to, false));
}

void GeneratePieceMoves(const Position& pos, Color us, Square from, MoveList& out) {
  const PieceType pt = TypeOf(pos.PieceOn(from));

  for (uint8_t steps = StepDirections(us, pt); steps != 0; steps &= steps - 1) {
    const Direction d = LowestDirection(steps);
    const Square to = Neighbor(from, d);
    if (to == kSquareNone) continue;
    const Piece target = pos.PieceOn(to);
    if (target != kNoPiece && ColorOf(target) == us) continue;
    AddBoardMove(us, pt, from, to, out);
  }

  for (uint8_t slides = SlideDirections(us, pt); slides != 0; slides &= slides - 1) {
    const Direction d = LowestDirection(slides);
    const SquareList& line = Ray(from, d);
    for (int i = 0; i < line.size; ++i) {
      const Square to = line.squares[i];
      const Piece target = pos.PieceOn(to);
      if (target != kNoPiece) {
        if (ColorOf(target) != us) AddBoardMove(us, pt, from, to, out);
        break;
      }
      AddBoardMove(us, pt, from, to, out);
    }
  }

  if (pt == kKnight) {
    for (const uint8_t to : KnightAttacks(us, from)) {
      const Piece target = pos.PieceOn(to);
      if (target != kNoPiece && ColorOf(target) == us) continue;
      AddBoardMove(us, pt, from, to, out);
    }
  }
}

void GeneratePieceCaptures(const Position& pos, Color us, Square from, MoveList& out) {
  const PieceType pt = TypeOf(pos.PieceOn(from));

  for (uint8_t steps = StepDirections(us, pt); steps != 0; steps &= steps - 1) {
    const Direction d = LowestDirection(steps);
    const Square to = Neighbor(from, d);
    if (to == kSquareNone) continue;
    const Piece target = pos.PieceOn(to);
    if (target != kNoPiece && ColorOf(target) == us) continue;
    AddCaptureOrPromotion(us, pt, from, to, target != kNoPiece, out);
  }

  for (uint8_t slides = SlideDirections(us, pt); slides != 0; slides &= slides - 1) {
    const Direction d = LowestDirection(slides);
    const SquareList& line = Ray(from, d);
    for (int i = 0; i < line.size; ++i) {
      const Square to = line.squares[i];
      const Piece target = pos.PieceOn(to);
      if (target != kNoPiece) {
        if (ColorOf(target) != us) AddCaptureOrPromotion(us, pt, from, to, true, out);
        break;
      }
      AddCaptureOrPromotion(us, pt, from, to, false, out);
    }
  }

  if (pt == kKnight) {
    for (const uint8_t to : KnightAttacks(us, from)) {
      const Piece target = pos.PieceOn(to);
      if (target != kNoPiece && ColorOf(target) == us) continue;
      AddCaptureOrPromotion(us, pt, from, to, target != kNoPiece, out);
    }
  }
}

void GeneratePieceQuiets(const Position& pos, Color us, Square from, MoveList& out) {
  const PieceType pt = TypeOf(pos.PieceOn(from));

  for (uint8_t steps = StepDirections(us, pt); steps != 0; steps &= steps - 1) {
    const Direction d = LowestDirection(steps);
    const Square to = Neighbor(from, d);
    if (to == kSquareNone) continue;
    if (pos.PieceOn(to) != kNoPiece) continue;
    AddQuietBoardMove(us, pt, from, to, out);
  }

  for (uint8_t slides = SlideDirections(us, pt); slides != 0; slides &= slides - 1) {
    const Direction d = LowestDirection(slides);
    const SquareList& line = Ray(from, d);
    for (int i = 0; i < line.size; ++i) {
      const Square to = line.squares[i];
      if (pos.PieceOn(to) != kNoPiece) break;
      AddQuietBoardMove(us, pt, from, to, out);
    }
  }

  if (pt == kKnight) {
    for (const uint8_t to : KnightAttacks(us, from)) {
      if (pos.PieceOn(to) != kNoPiece) continue;
      AddQuietBoardMove(us, pt, from, to, out);
    }
  }
}

void GenerateDrops(const Position& pos, Color us, MoveList& out) {
  bool any_hand = false;
  for (const PieceType pt : kHandTypes) {
    if (pos.HandCount(us, pt) > 0) {
      any_hand = true;
      break;
    }
  }
  if (!any_hand) return;

  const Piece own_pawn = MakePiece(us, kPawn);
  const bool have_pawn = pos.HandCount(us, kPawn) > 0;

  // Gather empty squares once and track files with an unpromoted pawn (二歩).
  uint8_t empty_squares[kSquareNb];
  int empty_count = 0;
  bool file_has_pawn[9] = {};
  for (Square sq = 0; sq < kSquareNb; ++sq) {
    const Piece p = pos.PieceOn(sq);
    if (p == kNoPiece) {
      empty_squares[empty_count++] = static_cast<uint8_t>(sq);
    } else if (have_pawn && p == own_pawn) {
      file_has_pawn[ColumnOf(sq)] = true;
    }
  }

  for (const PieceType pt : kHandTypes) {
    if (pos.HandCount(us, pt) == 0) continue;

    Square min_sq = 0;
    Square max_sq = kSquareNb - 1;
    if (pt == kPawn || pt == kLance) {
      if (us == kBlack)
        min_sq = 9;
      else
        max_sq = kSquareNb - 10;
    } else if (pt == kKnight) {
      if (us == kBlack)
        min_sq = 18;
      else
        max_sq = kSquareNb - 19;
    }

    if (pt == kPawn) {
      for (int i = 0; i < empty_count; ++i) {
        const Square to = empty_squares[i];
        if (to < min_sq) continue;
        if (to > max_sq) break;
        if (file_has_pawn[ColumnOf(to)]) continue;
        out.Add(Move::Drop(pt, to));
      }
    } else {
      for (int i = 0; i < empty_count; ++i) {
        const Square to = empty_squares[i];
        if (to < min_sq) continue;
        if (to > max_sq) break;
        out.Add(Move::Drop(pt, to));
      }
    }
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

}  // namespace

PinInfo ComputePins(const Position& pos, Color us) {
  PinInfo info;
  info.pin_dir.fill(-1);
  info.own_king = pos.KingSquare(us);

  const Color them = Opponent(us);
  const Square enemy_king = pos.KingSquare(them);
  if (enemy_king != kSquareNone) {
    info.pawn_check_sq = Neighbor(enemy_king, us == kBlack ? kSouth : kNorth);
  }

  if (info.own_king == kSquareNone) return info;

  for (int d = 0; d < kDirectionNb; ++d) {
    const SquareList& line = Ray(info.own_king, static_cast<Direction>(d));
    Square friendly_sq = kSquareNone;
    for (int i = 0; i < line.size; ++i) {
      const Square sq = line.squares[i];
      const Piece p = pos.PieceOn(sq);
      if (p == kNoPiece) continue;
      if (ColorOf(p) == us) {
        if (friendly_sq != kSquareNone) break;  // Two friendly pieces block the ray.
        friendly_sq = sq;
      } else {
        if (friendly_sq != kSquareNone) {
          const Direction back = Opposite(static_cast<Direction>(d));
          if ((SlideDirections(them, TypeOf(p)) >> back) & 1) {
            info.pin_dir[friendly_sq] = static_cast<int8_t>(d);
          }
        }
        break;
      }
    }
  }
  return info;
}

bool IsMoveLegalNotInCheck(Position& pos, Move m, const PinInfo& pins) {
  if (m.IsDrop()) {
    // A drop can never uncover a check on our own king; only a pawn drop in
    // front of the enemy king can be illegal (打ち歩詰め).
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
    const Color us = pos.SideToMove();
    pos.DoMove(m);
    const bool legal = !pos.IsKingAttacked(us);
    pos.UndoMove();
    return legal;
  }

  const int8_t pin = pins.pin_dir[from];
  if (pin < 0) return true;

  // A pinned piece may only move along the pin ray (toward or away from the
  // king). Comparing DirectionBetween against `pin` and `Opposite(pin)` is O(1).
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

    const int rank = RelativeRankOf(us, to);
    if ((pt == kPawn || pt == kLance) && rank < 2) return false;
    if (pt == kKnight && rank < 3) return false;

    if (pt == kPawn) {
      const Piece own_pawn = MakePiece(us, kPawn);
      const int col = ColumnOf(to);
      for (int sq = col; sq < kSquareNb; sq += 9) {
        if (pos.PieceOn(sq) == own_pawn) return false;
      }
    }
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

  if (pt == kKnight) {
    for (const uint8_t sq : KnightAttacks(us, from)) {
      if (sq == to) return true;
    }
    return false;
  }

  const int8_t d = DirectionBetween(from, to);
  if (d < 0) return false;

  const Direction dir = static_cast<Direction>(d);
  if (Neighbor(from, dir) == to) {
    return (((StepDirections(us, pt) | SlideDirections(us, pt)) >> dir) & 1) != 0;
  }

  if (((SlideDirections(us, pt) >> dir) & 1) == 0) return false;

  const SquareList& line = Ray(from, dir);
  for (int i = 0; i < line.size; ++i) {
    const Square sq = line.squares[i];
    if (sq == to) return true;
    if (pos.PieceOn(sq) != kNoPiece) return false;
  }
  return false;
}

void GeneratePseudoLegal(const Position& pos, MoveList& out) {
  const Color us = pos.SideToMove();
  for (Square from = 0; from < kSquareNb; ++from) {
    const Piece p = pos.PieceOn(from);
    if (p == kNoPiece || ColorOf(p) != us) continue;
    GeneratePieceMoves(pos, us, from, out);
  }
  GenerateDrops(pos, us, out);
}

void GeneratePseudoLegalCaptures(const Position& pos, MoveList& out) {
  const Color us = pos.SideToMove();
  for (Square from = 0; from < kSquareNb; ++from) {
    const Piece p = pos.PieceOn(from);
    if (p == kNoPiece || ColorOf(p) != us) continue;
    GeneratePieceCaptures(pos, us, from, out);
  }
}

void GeneratePseudoLegalQuiets(const Position& pos, MoveList& out) {
  const Color us = pos.SideToMove();
  for (Square from = 0; from < kSquareNb; ++from) {
    const Piece p = pos.PieceOn(from);
    if (p == kNoPiece || ColorOf(p) != us) continue;
    GeneratePieceQuiets(pos, us, from, out);
  }
  GenerateDrops(pos, us, out);
}

void GenerateLegal(Position& pos, MoveList& out) {
  MoveList pseudo;
  GeneratePseudoLegal(pos, pseudo);

  const Color us = pos.SideToMove();
  if (!pos.InCheck()) {
    const PinInfo pins = ComputePins(pos, us);
    for (const Move m : pseudo) {
      if (IsMoveLegalNotInCheck(pos, m, pins)) out.Add(m);
    }
    return;
  }

  for (const Move m : pseudo) {
    if (CheckMoveLegalityFull(pos, m, us)) out.Add(m);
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
  // Try king evasions first: when the king can step out of check we return
  // immediately without generating moves for any other piece or drops.
  const Square ksq = pos.KingSquare(us);
  if (ksq != kSquareNone) {
    MoveList king_moves;
    GeneratePieceMoves(pos, us, ksq, king_moves);
    for (const Move m : king_moves) {
      pos.DoMove(m);
      const bool legal = !pos.IsKingAttacked(us);
      pos.UndoMove();
      if (legal) return false;
    }
  }

  MoveList pseudo;
  for (Square from = 0; from < kSquareNb; ++from) {
    if (from == ksq) continue;
    const Piece p = pos.PieceOn(from);
    if (p == kNoPiece || ColorOf(p) != us) continue;
    pseudo.Clear();
    GeneratePieceMoves(pos, us, from, pseudo);
    for (const Move m : pseudo) {
      if (CheckMoveLegalityFull(pos, m, us)) return false;
    }
  }

  pseudo.Clear();
  GenerateDrops(pos, us, pseudo);
  for (const Move m : pseudo) {
    if (CheckMoveLegalityFull(pos, m, us)) return false;
  }
  return true;
}

bool IsLegal(Position& pos, Move m) {
  if (!IsPseudoLegal(pos, m)) return false;
  return CheckMoveLegalityFull(pos, m, pos.SideToMove());
}

}  // namespace luna::movegen
