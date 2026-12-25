#include "core/position.hpp"

#include <cctype>
#include <string_view>

#include "core/attacks.hpp"
#include "core/zobrist.hpp"

namespace luna {
namespace {

bool IsDigit(char c) {
  return c >= '0' && c <= '9';
}

bool NextToken(std::string_view& sv, std::string_view& token) {
  size_t i = 0;
  while (i < sv.size() && (sv[i] == ' ' || sv[i] == '\t' || sv[i] == '\r' || sv[i] == '\n')) ++i;
  if (i >= sv.size()) {
    sv = {};
    return false;
  }
  size_t j = i;
  while (j < sv.size() && sv[j] != ' ' && sv[j] != '\t' && sv[j] != '\r' && sv[j] != '\n') ++j;
  token = sv.substr(i, j - i);
  sv.remove_prefix(j);
  return true;
}

bool ParsePositiveInt(std::string_view sv, int& out) {
  if (sv.empty()) return false;
  int64_t val = 0;
  for (const char ch : sv) {
    if (!IsDigit(ch)) return false;
    val = val * 10 + (ch - '0');
    if (val > 1'000'000'000) return false;
  }
  if (val < 1) return false;
  out = static_cast<int>(val);
  return true;
}

char* WriteUInt(char* p, int val) {
  char tmp[12];
  int n = 0;
  do {
    tmp[n++] = static_cast<char>('0' + (val % 10));
    val /= 10;
  } while (val > 0);
  while (n > 0) *p++ = tmp[--n];
  return p;
}

}  // namespace

Position::Position() {
  history_.reserve(512);
  SetSfen(kStartSfen);
}

void Position::Clear() {
  board_.fill(kNoPiece);
  by_color_.fill(Bitboard{});
  by_type_.fill(Bitboard{});
  for (auto& per_color : hand_) per_color.fill(0);
  king_.fill(kSquareNone);
  side_ = kBlack;
  ply_ = 1;
  key_ = 0;
  history_.clear();
}

bool Position::SetSfen(const std::string& sfen) {
  std::string_view sv(sfen);
  std::string_view board_field;
  std::string_view side_field;
  std::string_view hand_field;
  std::string_view ply_field;
  if (!NextToken(sv, board_field) || !NextToken(sv, side_field)) return false;
  if (!NextToken(sv, hand_field)) hand_field = "-";
  if (!NextToken(sv, ply_field)) ply_field = "1";

  // Parse into locals so a malformed SFEN leaves the position untouched.
  std::array<Piece, kSquareNb> board{};
  board.fill(kNoPiece);
  std::array<std::array<int, kPieceTypeNb>, kColorNb> hand{};

  int column = 0;
  int rank = 1;
  bool promoted = false;
  for (const char ch : board_field) {
    if (ch == '/') {
      if (column != 9 || promoted || rank >= 9) return false;
      column = 0;
      ++rank;
      continue;
    }
    if (ch == '+') {
      if (promoted) return false;
      promoted = true;
      continue;
    }
    if (IsDigit(ch)) {
      if (promoted || ch == '0') return false;
      column += ch - '0';
      if (column > 9) return false;
      continue;
    }
    PieceType pt = PieceTypeFromChar(ch);
    if (pt == kNoPieceType || column >= 9) return false;
    if (promoted) {
      if (!CanPromoteType(pt)) return false;
      pt = PromotedType(pt);
      promoted = false;
    }
    const Color color = (ch >= 'A' && ch <= 'Z') ? kBlack : kWhite;
    board[(rank - 1) * 9 + column] = MakePiece(color, pt);
    ++column;
  }
  if (rank != 9 || column != 9 || promoted) return false;

  if (side_field != "b" && side_field != "w") return false;
  const Color side = side_field == "b" ? kBlack : kWhite;

  if (hand_field != "-") {
    int count = 0;
    for (const char ch : hand_field) {
      if (IsDigit(ch)) {
        count = count * 10 + (ch - '0');
        if (count > zobrist::kMaxHandCount) return false;
        continue;
      }
      const PieceType pt = PieceTypeFromChar(ch);
      if (pt == kNoPieceType || pt == kKing) return false;
      const Color color = (ch >= 'A' && ch <= 'Z') ? kBlack : kWhite;
      hand[color][pt] += (count == 0 ? 1 : count);
      if (hand[color][pt] > zobrist::kMaxHandCount) return false;
      count = 0;
    }
    if (count != 0) return false;
  }

  int ply = 1;
  if (!ParsePositiveInt(ply_field, ply)) return false;

  Clear();
  board_ = board;
  hand_ = hand;
  side_ = side;
  ply_ = ply;
  for (Square sq = 0; sq < kSquareNb; ++sq) {
    const Piece p = board_[sq];
    if (p != kNoPiece) {
      const Color c = ColorOf(p);
      const PieceType pt = TypeOf(p);
      by_color_[c].Set(sq);
      by_type_[pt].Set(sq);
      if (pt == kKing) king_[c] = sq;
    }
  }
  key_ = ComputeKey();
  return true;
}

std::string Position::ToSfen() const {
  // Worst-case SFEN is well under 180 bytes (81 squares * 2 chars + 8 slashes
  // + side + hands + ply). Writing directly into a stack buffer avoids dozens
  // of temporary std::string allocations per position.
  char buf[224];
  char* out = buf;

  for (int rank = 0; rank < 9; ++rank) {
    int empty = 0;
    const int base = rank * 9;
    for (int col = 0; col < 9; ++col) {
      const Piece p = board_[base + col];
      if (p == kNoPiece) {
        ++empty;
        continue;
      }
      if (empty > 0) {
        *out++ = static_cast<char>('0' + empty);
        empty = 0;
      }
      const PieceType pt = TypeOf(p);
      if (IsPromotedType(pt)) *out++ = '+';
      const char letter = PieceTypeToChar(RawType(pt));
      *out++ = ColorOf(p) == kBlack ? letter : static_cast<char>(letter + ('a' - 'A'));
    }
    if (empty > 0) *out++ = static_cast<char>('0' + empty);
    if (rank != 8) *out++ = '/';
  }

  *out++ = ' ';
  *out++ = side_ == kBlack ? 'b' : 'w';
  *out++ = ' ';

  char* const hand_start = out;
  for (const Color color : {kBlack, kWhite}) {
    for (const PieceType pt : kHandTypes) {
      const int count = hand_[color][pt];
      if (count == 0) continue;
      if (count > 1) out = WriteUInt(out, count);
      const char letter = PieceTypeToChar(pt);
      *out++ = color == kBlack ? letter : static_cast<char>(letter + ('a' - 'A'));
    }
  }
  if (out == hand_start) *out++ = '-';

  *out++ = ' ';
  out = WriteUInt(out, ply_);
  return std::string(buf, static_cast<size_t>(out - buf));
}

uint64_t Position::ComputeKey() const {
  const zobrist::Table& keys = zobrist::Keys();
  uint64_t key = 0;
  for (Square sq = 0; sq < kSquareNb; ++sq) {
    const Piece p = board_[sq];
    if (p != kNoPiece) key ^= keys.psq[p][sq];
  }
  for (int color = 0; color < kColorNb; ++color) {
    for (const PieceType pt : kHandTypes) key ^= keys.hand[color][pt][hand_[color][pt]];
  }
  if (side_ == kWhite) key ^= keys.side;
  return key;
}

Bitboard Position::AttackersTo(Square sq, Color by, Bitboard occ) const {
  const Color them = Opponent(by);
  const Bitboard by_bb = by_color_[by];
  const Bitboard golds = by_type_[kGold] | by_type_[kProPawn] | by_type_[kProLance] |
                         by_type_[kProKnight] | by_type_[kProSilver];
  const Bitboard hdk = by_type_[kKing] | by_type_[kHorse] | by_type_[kDragon];

  Bitboard att = ((bb::StepAttack(them, kPawn, sq) & by_type_[kPawn]) |
                  (bb::StepAttack(them, kKnight, sq) & by_type_[kKnight]) |
                  (bb::StepAttack(them, kSilver, sq) & by_type_[kSilver]) |
                  (bb::StepAttack(them, kGold, sq) & golds) |
                  (bb::StepAttack(them, kKing, sq) & hdk)) &
                 by_bb;

  const Bitboard bishops = by_bb & (by_type_[kBishop] | by_type_[kHorse]);
  if ((bb::BishopPseudo(sq) & bishops).Any()) {
    att |= bb::BishopAttacks(sq, occ) & bishops;
  }

  const Bitboard rooks = by_bb & (by_type_[kRook] | by_type_[kDragon]);
  const Bitboard lances = by_bb & by_type_[kLance];
  if ((bb::RankBb(sq / 9) & rooks).Any()) {
    att |= bb::RankAttacks(sq, occ) & rooks;
  }
  const Bitboard file_sliders =
      (bb::FileBb(ColumnOf(sq)) & rooks) | (bb::LanceRay(them, sq) & lances);
  if (file_sliders.Any()) {
    att |= bb::FileAttacks(sq, occ) & file_sliders;
  }
  return att;
}

bool Position::IsSquareAttacked(Square sq, Color by) const {
  const Color them = Opponent(by);
  const Bitboard by_bb = by_color_[by];
  const Bitboard golds = by_type_[kGold] | by_type_[kProPawn] | by_type_[kProLance] |
                         by_type_[kProKnight] | by_type_[kProSilver];
  const Bitboard hdk = by_type_[kKing] | by_type_[kHorse] | by_type_[kDragon];

  const Bitboard step_att = ((bb::StepAttack(them, kPawn, sq) & by_type_[kPawn]) |
                             (bb::StepAttack(them, kKnight, sq) & by_type_[kKnight]) |
                             (bb::StepAttack(them, kSilver, sq) & by_type_[kSilver]) |
                             (bb::StepAttack(them, kGold, sq) & golds) |
                             (bb::StepAttack(them, kKing, sq) & hdk)) &
                            by_bb;
  if (step_att.Any()) return true;

  const Bitboard occ = Occupied();
  const Bitboard bishops = by_bb & (by_type_[kBishop] | by_type_[kHorse]);
  if ((bb::BishopPseudo(sq) & bishops).Any() && (bb::BishopAttacks(sq, occ) & bishops).Any()) {
    return true;
  }

  const Bitboard rooks = by_bb & (by_type_[kRook] | by_type_[kDragon]);
  if ((bb::RankBb(sq / 9) & rooks).Any() && (bb::RankAttacks(sq, occ) & rooks).Any()) {
    return true;
  }

  const Bitboard lances = by_bb & by_type_[kLance];
  const Bitboard file_sliders =
      (bb::FileBb(ColumnOf(sq)) & rooks) | (bb::LanceRay(them, sq) & lances);
  if (file_sliders.Any() && (bb::FileAttacks(sq, occ) & file_sliders).Any()) {
    return true;
  }
  return false;
}

bool Position::IsKingAttacked(Color c) const {
  const Square king = king_[c];
  if (king == kSquareNone) return false;
  return IsSquareAttacked(king, Opponent(c));
}

bool Position::GivesCheck(Move m) const {
  const Color us = side_;
  const Color them = Opponent(us);
  const Square eks = king_[them];
  if (eks == kSquareNone) return false;

  const Square to = m.To();
  if (m.IsDrop()) {
    const PieceType pt = m.DroppedType();
    if (pt == kLance || pt == kBishop || pt == kRook) {
      return bb::PieceAttacks(us, pt, to, Occupied()).Test(eks);
    }
    return bb::StepAttack(us, pt, to).Test(eks);
  }

  const Square from = m.From();
  const PieceType moved_pt = TypeOf(board_[from]);
  const PieceType placed_pt = m.IsPromotion() ? PromotedType(moved_pt) : moved_pt;
  const Bitboard from_bb = bb::SquareBb(from);

  // 1. Direct check by the moved (and possibly promoted) piece.
  if (placed_pt == kLance || placed_pt == kBishop || placed_pt == kRook ||
      placed_pt == kHorse || placed_pt == kDragon) {
    if (bb::PieceAttacks(us, placed_pt, to, Occupied() ^ from_bb).Test(eks)) return true;
  } else {
    if (bb::StepAttack(us, placed_pt, to).Test(eks)) return true;
  }

  // 2. Discovered check uncovered by vacating `from`.
  const int8_t dir = DirectionBetween(eks, from);
  if (dir < 0 || DirectionBetween(eks, to) == dir) return false;

  const Bitboard occ_after = (Occupied() ^ from_bb) | bb::SquareBb(to);
  if ((dir & 1) != 0) {
    return (bb::BishopAttacks(eks, occ_after) & AndNot(Bishops(us), from_bb)).Any();
  }
  if (dir == kEast || dir == kWest) {
    return (bb::RankAttacks(eks, occ_after) & AndNot(Rooks(us), from_bb)).Any();
  }
  const Bitboard file_att = bb::FileAttacks(eks, occ_after);
  if ((file_att & AndNot(Rooks(us), from_bb)).Any()) return true;
  if (dir == (us == kBlack ? kSouth : kNorth)) {
    return (file_att & bb::LanceRay(them, eks) & AndNot(Pieces(us, kLance), from_bb)).Any();
  }
  return false;
}

bool Position::IsRepetition() const {
  const int played = static_cast<int>(history_.size());
  for (int i = played - 1; i >= 0; --i) {
    const Undo& state = history_[i];
    // state.key is the position before state.move was played.
    if (state.captured != kNoPiece || state.move.IsDrop()) break;
    if ((played - i) % 2 == 0 && state.key == key_) return true;
  }
  return false;
}

void Position::DoMove(Move m) {
  const zobrist::Table& keys = zobrist::Keys();
  const Color us = side_;
  const Square to = m.To();
  Undo state{m, kNoPiece, kNoPiece, -1, key_};

  if (m.IsDrop()) {
    const PieceType pt = m.DroppedType();
    const Piece dropped = MakePiece(us, pt);
    state.moved = dropped;
    board_[to] = dropped;
    const Bitboard to_bb = bb::SquareBb(to);
    by_color_[us] |= to_bb;
    by_type_[pt] |= to_bb;
    key_ ^= keys.psq[dropped][to];
    key_ ^= keys.hand[us][pt][hand_[us][pt]];
    --hand_[us][pt];
    state.hand_index = static_cast<int8_t>(hand_[us][pt]);
    key_ ^= keys.hand[us][pt][hand_[us][pt]];
  } else {
    const Square from = m.From();
    const Piece moved = board_[from];
    const PieceType moved_pt = TypeOf(moved);
    state.moved = moved;
    key_ ^= keys.psq[moved][from];
    board_[from] = kNoPiece;

    const Bitboard from_bb = bb::SquareBb(from);
    const Bitboard to_bb = bb::SquareBb(to);
    by_color_[us] ^= from_bb | to_bb;
    by_type_[moved_pt] ^= from_bb;

    const Piece captured = board_[to];
    if (captured != kNoPiece) {
      state.captured = captured;
      const PieceType cap_pt = TypeOf(captured);
      by_color_[Opponent(us)] ^= to_bb;
      by_type_[cap_pt] ^= to_bb;
      const PieceType raw = RawType(cap_pt);
      key_ ^= keys.psq[captured][to];
      key_ ^= keys.hand[us][raw][hand_[us][raw]];
      state.hand_index = static_cast<int8_t>(hand_[us][raw]);
      ++hand_[us][raw];
      key_ ^= keys.hand[us][raw][hand_[us][raw]];
    }

    const PieceType placed_pt = m.IsPromotion() ? PromotedType(moved_pt) : moved_pt;
    const Piece placed = MakePiece(us, placed_pt);
    board_[to] = placed;
    by_type_[placed_pt] |= to_bb;
    key_ ^= keys.psq[placed][to];
    if (placed_pt == kKing) king_[us] = to;
  }

  side_ = Opponent(us);
  key_ ^= keys.side;
  ++ply_;
  history_.push_back(state);
}

void Position::UndoMove() {
  const Undo state = history_.back();
  history_.pop_back();

  side_ = Opponent(side_);
  --ply_;
  key_ = state.key;

  const Color us = side_;
  const Move m = state.move;
  const Square to = m.To();
  const Bitboard to_bb = bb::SquareBb(to);

  if (m.IsDrop()) {
    const PieceType pt = m.DroppedType();
    board_[to] = kNoPiece;
    by_color_[us] ^= to_bb;
    by_type_[pt] ^= to_bb;
    ++hand_[us][pt];
    return;
  }

  const Square from = m.From();
  const Bitboard from_bb = bb::SquareBb(from);
  const Piece placed = board_[to];
  const PieceType placed_pt = TypeOf(placed);
  const PieceType moved_pt = m.IsPromotion() ? RawType(placed_pt) : placed_pt;
  const Piece moved = MakePiece(us, moved_pt);
  board_[from] = moved;
  board_[to] = state.captured;

  by_color_[us] ^= from_bb | to_bb;
  by_type_[placed_pt] ^= to_bb;
  by_type_[moved_pt] |= from_bb;

  if (state.captured != kNoPiece) {
    const PieceType cap_pt = TypeOf(state.captured);
    by_color_[Opponent(us)] |= to_bb;
    by_type_[cap_pt] |= to_bb;
    --hand_[us][RawType(cap_pt)];
  }
  if (moved_pt == kKing) king_[us] = from;
}

void Position::DoNullMove() {
  side_ = Opponent(side_);
  key_ ^= zobrist::Keys().side;
  ++ply_;
}

void Position::UndoNullMove() {
  side_ = Opponent(side_);
  key_ ^= zobrist::Keys().side;
  --ply_;
}

}  // namespace luna
