#pragma once

#include <array>
#include <cstdint>

#include "core/move.hpp"
#include "core/position.hpp"

namespace luna::movegen {

// Pin and king-square summary for a position where `us` is NOT in check.
// Allows O(1) legality checks for almost all pseudo-legal moves without
// playing/undoing them on the board.
struct PinInfo {
  // Direction (0..7) from `own_king` toward `sq` if a friendly piece on `sq`
  // is pinned by an enemy slider, or -1 otherwise.
  std::array<int8_t, kSquareNb> pin_dir;
  Square own_king = kSquareNone;
  // Square directly in front of the opponent's king, where a pawn drop gives
  // check and may be illegal (打ち歩詰め).
  Square pawn_check_sq = kSquareNone;
};

// Computes pinned pieces for `us`. Only valid when `us` is not in check.
PinInfo ComputePins(const Position& pos, Color us);

// Fast legality check for a pseudo-legal move `m` when the side to move is
// NOT in check. Uses `pins` to skip DoMove/IsKingAttacked/UndoMove for all
// unpinned non-king board moves and all drops other than checking pawn drops.
bool IsMoveLegalNotInCheck(Position& pos, Move m, const PinInfo& pins);

// True when `m` is a pseudo-legal move in `pos` (valid piece movement, drop
// rules including 二歩 and 行きどころのない駒, promotion rules). Does not test
// king safety or 打ち歩詰め; used to validate TT and killer hints without
// generating the full move list.
bool IsPseudoLegal(const Position& pos, Move m);

// Moves that respect piece movement, the drop restrictions that can be checked
// without searching (二歩, 行きどころのない駒), and nothing else. In particular
// these may leave the moving side's king in check.
void GeneratePseudoLegal(const Position& pos, MoveList& out);

// Pseudo-legal tactical moves only: captures and promotions (no drops).
void GeneratePseudoLegalCaptures(const Position& pos, MoveList& out);

// Pseudo-legal quiet moves only: non-capturing non-promoting board moves plus
// all drops. Partition of GeneratePseudoLegal together with Captures.
void GeneratePseudoLegalQuiets(const Position& pos, MoveList& out);

// Fully legal moves: pseudo-legal, minus moves that leave the king in check,
// minus pawn drops that deliver mate (打ち歩詰め).
//
// Takes the position by reference because legality is decided by playing each
// move when needed; `pos` is always restored before returning.
void GenerateLegal(Position& pos, MoveList& out);

MoveList GenerateLegal(Position& pos);

// The legal moves that change material: captures and promotions. This is what
// a quiescence search follows, so drops are left out entirely — a drop neither
// captures nor promotes, which also keeps 打ち歩詰め out of the picture.
//
// Not valid when the side to move is in check: an evasion may well be a quiet
// move, and this would report none.
void GenerateLegalCaptures(Position& pos, MoveList& out);

// True when `pos` is check and the side to move has no legal reply.
bool IsCheckmate(Position& pos);

// True when `m` is one of the legal moves in `pos`.
bool IsLegal(Position& pos, Move m);

}  // namespace luna::movegen
