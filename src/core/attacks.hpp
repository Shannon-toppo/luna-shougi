#pragma once

#include <array>
#include <cstdint>

#include "core/types.hpp"

namespace luna {

// A short list of squares; nothing on a shogi board needs more than 8.
struct SquareList {
  uint8_t size = 0;
  std::array<uint8_t, 8> squares{};

  const uint8_t* begin() const { return squares.data(); }
  const uint8_t* end() const { return squares.data() + size; }
};

namespace detail {

constexpr int kDeltaColumn[kDirectionNb] = {0, +1, +1, +1, 0, -1, -1, -1};
constexpr int kDeltaRank[kDirectionNb] = {-1, -1, 0, +1, +1, +1, 0, -1};

constexpr uint8_t DirBit(Direction d) {
  return static_cast<uint8_t>(1u << d);
}

constexpr uint8_t RotateHalfTurn(uint8_t mask) {
  return static_cast<uint8_t>((mask << 4) | (mask >> 4));
}

constexpr uint8_t kOrthogonal = DirBit(kNorth) | DirBit(kEast) | DirBit(kSouth) | DirBit(kWest);
constexpr uint8_t kDiagonal =
    DirBit(kNorthEast) | DirBit(kSouthEast) | DirBit(kSouthWest) | DirBit(kNorthWest);

constexpr uint8_t BlackStepDirections(PieceType pt) {
  switch (pt) {
    case kPawn:
      return DirBit(kNorth);
    case kSilver:
      return DirBit(kNorth) | DirBit(kNorthEast) | DirBit(kNorthWest) | DirBit(kSouthEast) |
             DirBit(kSouthWest);
    case kGold:
    case kProPawn:
    case kProLance:
    case kProKnight:
    case kProSilver:
      return DirBit(kNorth) | DirBit(kNorthEast) | DirBit(kEast) | DirBit(kWest) |
             DirBit(kNorthWest) | DirBit(kSouth);
    case kKing:
      return kOrthogonal | kDiagonal;
    case kHorse:
      return kOrthogonal;
    case kDragon:
      return kDiagonal;
    default:
      return 0;
  }
}

constexpr uint8_t BlackSlideDirections(PieceType pt) {
  switch (pt) {
    case kLance:
      return DirBit(kNorth);
    case kBishop:
    case kHorse:
      return kDiagonal;
    case kRook:
    case kDragon:
      return kOrthogonal;
    default:
      return 0;
  }
}

constexpr bool OnBoard(int column, int rank) {
  return column >= 0 && column < 9 && rank >= 1 && rank <= 9;
}

constexpr Square FromColumnRank(int column, int rank) {
  return (rank - 1) * 9 + column;
}

struct AttackTables {
  std::array<std::array<Square, kDirectionNb>, kSquareNb> neighbor{};
  std::array<std::array<SquareList, kDirectionNb>, kSquareNb> ray{};
  std::array<std::array<SquareList, kSquareNb>, kColorNb> knight{};
  std::array<std::array<uint8_t, kPieceTypeNb>, kColorNb> step_dirs{};
  std::array<std::array<uint8_t, kPieceTypeNb>, kColorNb> slide_dirs{};
  // Direction (0..7) from `from` toward `to` if aligned on a rank, file, or
  // diagonal, or -1 otherwise.
  std::array<std::array<int8_t, kSquareNb>, kSquareNb> dir_between{};
};

constexpr AttackTables BuildAttackTables() {
  AttackTables t{};
  for (auto& row : t.dir_between) row.fill(-1);
  for (Square sq = 0; sq < kSquareNb; ++sq) {
    for (int d = 0; d < kDirectionNb; ++d) {
      int column = ColumnOf(sq) + kDeltaColumn[d];
      int rank = RankOf(sq) + kDeltaRank[d];
      t.neighbor[sq][d] = OnBoard(column, rank) ? FromColumnRank(column, rank) : kSquareNone;

      SquareList& line = t.ray[sq][d];
      while (OnBoard(column, rank)) {
        const Square target = FromColumnRank(column, rank);
        line.squares[line.size++] = static_cast<uint8_t>(target);
        t.dir_between[sq][target] = static_cast<int8_t>(d);
        column += kDeltaColumn[d];
        rank += kDeltaRank[d];
      }
    }
  }

  for (int c = 0; c < kColorNb; ++c) {
    const int forward = (c == kBlack) ? -1 : +1;
    for (Square sq = 0; sq < kSquareNb; ++sq) {
      SquareList& list = t.knight[c][sq];
      for (const int side : {-1, +1}) {
        const int column = ColumnOf(sq) + side;
        const int rank = RankOf(sq) + 2 * forward;
        if (OnBoard(column, rank)) {
          list.squares[list.size++] = static_cast<uint8_t>(FromColumnRank(column, rank));
        }
      }
    }
    for (int pt = 0; pt < kPieceTypeNb; ++pt) {
      const uint8_t steps = BlackStepDirections(static_cast<PieceType>(pt));
      const uint8_t slides = BlackSlideDirections(static_cast<PieceType>(pt));
      t.step_dirs[c][pt] = (c == kBlack) ? steps : RotateHalfTurn(steps);
      t.slide_dirs[c][pt] = (c == kBlack) ? slides : RotateHalfTurn(slides);
    }
  }
  return t;
}

inline constexpr AttackTables kAttackTables = BuildAttackTables();

}  // namespace detail

// Bitmask of directions the piece can step one square along. Horse and dragon
// include their single-step directions here, not in SlideDirections.
inline constexpr uint8_t StepDirections(Color c, PieceType pt) {
  return detail::kAttackTables.step_dirs[c][pt];
}

// Bitmask of directions the piece slides along until blocked.
inline constexpr uint8_t SlideDirections(Color c, PieceType pt) {
  return detail::kAttackTables.slide_dirs[c][pt];
}

// Adjacent square in direction `d`, or kSquareNone when off the board.
inline constexpr Square Neighbor(Square sq, Direction d) {
  return detail::kAttackTables.neighbor[sq][d];
}

// Every square from `sq` along `d`, ordered by increasing distance.
inline constexpr const SquareList& Ray(Square sq, Direction d) {
  return detail::kAttackTables.ray[sq][d];
}

// The one or two squares a knight of color `c` on `sq` attacks.
inline constexpr const SquareList& KnightAttacks(Color c, Square sq) {
  return detail::kAttackTables.knight[c][sq];
}

// Direction (0..7) from `from` toward `to` if aligned on a ray, or -1.
inline constexpr int8_t DirectionBetween(Square from, Square to) {
  return detail::kAttackTables.dir_between[from][to];
}

}  // namespace luna
