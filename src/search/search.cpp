#include "search/search.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <thread>

#include "core/movegen.hpp"
#include "nnue/evaluate.hpp"
#include "search/evaldump.hpp"
#include "search/see.hpp"

namespace luna {
namespace {

// Ordering bands, from best to worst. Captures and promotions sit above the
// killers, killers above every quiet move, and the transposition table move
// above all of them: it is the one move already known to be good here.
constexpr int kTtMoveScore = 1 << 24;
constexpr int kTacticalBase = 1 << 20;
constexpr int kKillerScore[2] = {kTacticalBase - 1, kTacticalBase - 2};
constexpr int kCountermoveScore = kTacticalBase - 3;

// History scores are bounded with Stockfish-style gravity so positive bonuses
// and negative penalties stay balanced well below the killer/tactical bands.
constexpr int kMaxHistory = 16384;

// Continuation history: 2 slots (1-ply countermove, 2-ply follow-up),
// perspective-normalized by RelSq and 10 movement-distinct piece types
// (promoted pawn/lance/knight/silver share the gold slot).
constexpr int kContPieceTypeNb = 10;
constexpr int kContSliceSize = kContPieceTypeNb * kSquareNb;  // 810
constexpr int kContSliceNb = 2 * kContSliceSize;              // 1620
constexpr std::array<int16_t, kContSliceSize> kZeroContSlice{};

// Static evaluation correction history: learns online systematic residuals of
// the NNUE evaluation conditioned on pawn+king structure, hands, major piece
// placement, and the opponent's previous move.
constexpr int kCorrTableSize = 16384;
constexpr int kCorrTableMask = kCorrTableSize - 1;
constexpr int kCorrMax = 16384;
constexpr int kCorrGrain = 64;
constexpr int kCorrDivisor = 6 * kCorrGrain;  // 384
constexpr int kCorrClamp = 400;

inline uint64_t Mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

inline size_t PawnKingCorrIndex(const Position& pos) {
  const Bitboard bp = pos.Pieces(kBlack, kPawn);
  const Bitboard wp = pos.Pieces(kWhite, kPawn);
  const uint64_t kings = static_cast<uint64_t>(pos.KingSquare(kBlack)) |
                         (static_cast<uint64_t>(pos.KingSquare(kWhite)) << 8);
  const uint64_t h = Mix64(bp.lo ^ (bp.hi << 17) ^ (kings << 37)) ^
                     Mix64(wp.lo ^ (wp.hi << 23) ^ 0x9e3779b97f4a7c15ULL);
  return static_cast<size_t>(h & kCorrTableMask);
}

inline size_t HandCorrIndex(const Position& pos) {
  uint64_t hb = 0;
  uint64_t hw = 0;
  int shift = 0;
  for (const PieceType pt : kHandTypes) {
    hb |= static_cast<uint64_t>(pos.HandCount(kBlack, pt)) << shift;
    hw |= static_cast<uint64_t>(pos.HandCount(kWhite, pt)) << shift;
    shift += 5;
  }
  const uint64_t h = Mix64(hb ^ (hw << 35)) ^ Mix64(hw ^ 0xd6e8feb86659fd93ULL);
  return static_cast<size_t>(h & kCorrTableMask);
}

inline size_t MajorCorrIndex(const Position& pos) {
  const Bitboard br = pos.Rooks(kBlack);
  const Bitboard wr = pos.Rooks(kWhite);
  const Bitboard bb = pos.Bishops(kBlack);
  const Bitboard wb = pos.Bishops(kWhite);
  const uint64_t h = Mix64(br.lo ^ (br.hi << 19) ^ (bb.lo << 7) ^ (bb.hi << 41)) ^
                     Mix64(wr.lo ^ (wr.hi << 29) ^ (wb.lo << 11) ^ (wb.hi << 43));
  return static_cast<size_t>(h & kCorrTableMask);
}

// Capture history victim dimension: 0 = non-capture promotion, 1..7 = RawType, 8 = king guard.
constexpr int kCaptureVictimNb = 9;

constexpr int ContPieceIndex(PieceType pt) {
  constexpr std::array<int8_t, kPieceTypeNb> kMap = {
      -1,  // kNoPieceType
      0,   // kPawn
      1,   // kLance
      2,   // kKnight
      3,   // kSilver
      4,   // kBishop
      5,   // kRook
      6,   // kGold
      7,   // kKing
      6,   // kProPawn
      6,   // kProLance
      6,   // kProKnight
      6,   // kProSilver
      8,   // kHorse
      9,   // kDragon
  };
  return kMap[pt];
}

constexpr Square RelSq(Color us, Square sq) {
  return us == kBlack ? sq : (kSquareNb - 1 - sq);
}

void ApplyGravity(int16_t& entry, int bonus, int max_val) {
  const int clamped = std::clamp(bonus, -max_val, max_val);
  entry = static_cast<int16_t>(entry + clamped - (entry * std::abs(clamped)) / max_val);
}

// Time is only read every so many nodes; the clock call is not free.
constexpr int64_t kTimeCheckMask = 1023;

// A new iteration that cannot finish is wasted, so deepening stops well
// before the soft limit rather than at it.
constexpr int64_t kIterationStartNumerator = 6;
constexpr int64_t kIterationStartDenominator = 10;

// How far short of alpha a capture may fall and still be searched. Material is
// not the only thing a move changes, and one move's worth of positional swing
// is about a pawn.
constexpr int kDeltaMargin = 200;

// Reverse futility: a position this far above beta is not going to fall back
// under it within `depth` moves, so there is nothing to search for. Tuned for
// the NNUE evaluation scale (pawn = 90).
constexpr int kReverseFutilityMaxDepth = 7;
constexpr int kReverseFutilityMargin = 100;
constexpr int kReverseFutilityImprovingBonus = 40;

// Razoring: when static eval is far below alpha at very shallow depth, verify
// with quiescence search and cut if it still fails low.
constexpr int kRazorMaxDepth = 2;
constexpr int kRazorMargin = 240;

// Null move pruning: give the opponent a free move and see whether the
// position still beats beta. Shogi barely has zugzwang -- a captured piece
// comes back as a drop, so a side with anything in hand always has a move
// worth making -- which is why passing is a fair test of "I am winning here
// even a tempo down". It is still wrong in check, where the free move would be
// taking the king.
constexpr int kNullMoveMinDepth = 2;
constexpr int kNullMoveBaseReduction = 3;
constexpr int kNullMoveDepthDivisor = 3;
constexpr int kNullMoveEvalDivisor = 200;
constexpr int kNullMoveMaxEvalBonus = 3;

// Futility: a quiet move at low depth that leaves the static evaluation this
// far below alpha is not going to make up the difference.
constexpr int kFutilityMaxDepth = 6;
constexpr int kFutilityBaseImproving = 100;
constexpr int kFutilitySlopeImproving = 110;
constexpr int kFutilityBaseNotImproving = 70;
constexpr int kFutilitySlopeNotImproving = 90;

// Late move pruning: how many quiet moves are searched at each depth before
// the rest are taken on trust from the move ordering. Indexed by depth.
constexpr int kLateMoveMaxDepth = 6;
constexpr int kLateMoveCount[kLateMoveMaxDepth + 1] = {0, 6, 9, 14, 21, 30, 41};

// Captures that lose this much material are not worth a full search at low
// depth. Quiet moves (including drops) that hang material into enemy attacks
// are pruned with a quadratic depth margin so pawn sacrifices at depth >= 2
// remain searchable.
constexpr int kSeePruningMaxDepth = 6;
constexpr int kSeePruningMargin = 100;
constexpr int kQuietSeePruningMaxDepth = 6;
constexpr int kQuietSeePruningMargin = 50;

// History leaf pruning: skip quiet moves with strongly negative combined
// history at very shallow depths.
constexpr int kHistoryPruningMaxDepth = 2;
constexpr int kHistoryPruningMargin = 4096;

// Late move reductions start here: deep enough for a reduction to save
// anything, and late enough in the move list that the ordering has already
// been given its chance.
constexpr int kLmrMinDepth = 2;
constexpr int kLmrHistoryDivisor = 12288;

// Singular extensions: when the TT move stands well above every alternative
// at reduced depth, extend it by one ply; if an alternative also beats beta
// (multi-cut), cut off immediately.
constexpr int kSingularMinDepth = 8;
constexpr int kSingularMarginPerDepth = 4;

// Reduction table, in 1/1024-ply fixed point, indexed by depth and move number.
// Fractional precision preserves the logarithmic curve and lets continuous
// quiet-history adjustments take effect without integer truncation to zero.
constexpr int kReductionDepths = kMaxDepth + 1;
constexpr int kReductionMoves = 128;

const std::array<std::array<uint16_t, kReductionMoves>, kReductionDepths>& Reductions() {
  static const auto table = [] {
    std::array<std::array<uint16_t, kReductionMoves>, kReductionDepths> t{};
    for (int depth = 1; depth < kReductionDepths; ++depth) {
      for (int move = 1; move < kReductionMoves; ++move) {
        const double r = 0.75 + std::log(depth) * std::log(move) / 2.25;
        t[depth][move] = static_cast<uint16_t>(std::lround(r * 1024.0));
      }
    }
    return t;
  }();
  return table;
}

int Reduction1024(int depth, int move_index) {
  const int d = std::clamp(depth, 0, kReductionDepths - 1);
  const int m = std::clamp(move_index, 0, kReductionMoves - 1);
  return Reductions()[d][m];
}

// A move is quiet when it neither captures nor promotes. Must be called
// before the move is played.
bool IsQuiet(const Position& pos, Move m) {
  if (m.IsDrop()) return true;
  return !m.IsPromotion() && pos.PieceOn(m.To()) == kNoPiece;
}

// The most `m` can add to the material count: what it captures plus what it
// gains by promoting. Must be called before the move is played.
int MaterialGain(const Position& pos, Move m) {
  if (m.IsDrop()) return 0;
  int gain = 0;
  const Piece captured = pos.PieceOn(m.To());
  if (captured != kNoPiece) gain += eval::CaptureValue(TypeOf(captured));
  if (m.IsPromotion()) gain += eval::PromotionGain(TypeOf(pos.PieceOn(m.From())));
  return gain;
}

}  // namespace

// One thread's search. Everything a search touches that is not the
// transposition table lives here, one copy per thread, so the only memory two
// threads write to in common is the table.
class Search::Worker {
 public:
  Worker(Search& search, int id) : search_(search), id_(id) {
    move_bufs_.resize(kMaxPly + 1);
    history_.assign(static_cast<size_t>(kColorNb) * kHistoryOriginNb * kSquareNb, 0);
    capture_history_.assign(kCaptureHistorySize, 0);
    cont_history_.assign(static_cast<size_t>(kContSliceNb) * kContSliceSize, 0);
    pawn_corr_.assign(static_cast<size_t>(kColorNb) * kCorrTableSize, 0);
    hand_corr_.assign(static_cast<size_t>(kColorNb) * kCorrTableSize, 0);
    major_corr_.assign(static_cast<size_t>(kColorNb) * kCorrTableSize, 0);
    cont_corr_.assign(static_cast<size_t>(kColorNb) * kContSliceSize, 0);
  }

  void NewGame() {
    if (history_dirty_) {
      std::fill(history_.begin(), history_.end(), int16_t{0});
      std::fill(capture_history_.begin(), capture_history_.end(), int16_t{0});
      std::fill(pawn_corr_.begin(), pawn_corr_.end(), int16_t{0});
      std::fill(hand_corr_.begin(), hand_corr_.end(), int16_t{0});
      std::fill(major_corr_.begin(), major_corr_.end(), int16_t{0});
      std::fill(cont_corr_.begin(), cont_corr_.end(), int16_t{0});
      for (auto& c : countermoves_) {
        for (auto& pt : c) pt.fill(Move::None());
      }
      history_dirty_ = false;
    }
    if (++cont_gen_id_ == 0) {
      cont_gen_.fill(0);
      cont_gen_id_ = 1;
    }
    for (PlyState& state : stack_) {
      state.killers.fill(Move::None());
      state.static_eval = eval::kInfinite;
      state.moved_pt = kNoPieceType;
      state.moved_to = kSquareNone;
      state.excluded = Move::None();
    }
  }

  // Sets up for one search of `root`, which is copied.
  void Prepare(const Position& root, Move fallback) {
    pos_ = root;
    use_nnue_ = nnue::IsLoaded();
    if (use_nnue_) eval_state_.Reset(pos_);
    nodes_.store(0, std::memory_order_relaxed);
    local_nodes_ = 0;
    seldepth_ = 0;
    root_depth_ = 0;
    result_ = SearchResult{};
    result_.best = fallback;

    // Killers belong to a position, which the opponent's reply has changed.
    // History is about which moves tend to work and only needs to fade.
    for (PlyState& state : stack_) {
      state.killers.fill(Move::None());
      state.static_eval = eval::kInfinite;
      state.moved_pt = kNoPieceType;
      state.moved_to = kSquareNone;
      state.excluded = Move::None();
    }
    if (history_dirty_) {
      for (int16_t& entry : history_) entry = static_cast<int16_t>(entry / 2);
      for (int16_t& entry : capture_history_) entry = static_cast<int16_t>(entry / 2);
    }
  }

  // Iterative deepening, up to and including `max_depth`.
  void Iterate(int max_depth);

  int64_t Nodes() const { return nodes_.load(std::memory_order_relaxed); }
  const SearchResult& Result() const { return result_; }

 private:
  // Compact per-ply metadata kept separate from the large move buffers (SoA)
  // so all 129 plies stay within ~3 KiB of L1D cache.
  struct PlyState {
    std::array<Move, 2> killers{};
    int static_eval = eval::kInfinite;
    PieceType moved_pt = kNoPieceType;
    Square moved_to = kSquareNone;
    Move excluded;
  };

  // Per-ply move generation scratch space (~6.7 KB per ply), kept off the call
  // stack and separate from hot PlyState metadata.
  struct MoveBuffer {
    static constexpr int kMaxBadTacticals = 256;
    MoveList moves;
    std::array<int, kMaxMoves> scores{};
    std::array<Move, kMaxBadTacticals> bad_tacticals;
  };

  struct CorrIndices {
    size_t pawn;
    size_t hand;
    size_t major;
  };

  struct ContSlices {
    const int16_t* ply1;
    const int16_t* ply2;
  };

  // Drops use kSquareNb + piece type as their origin index.
  static constexpr int kHistoryOriginNb = kSquareNb + kPieceTypeNb;
  static constexpr size_t kCaptureHistorySize =
      static_cast<size_t>(kColorNb) * kPieceTypeNb * kSquareNb * kCaptureVictimNb;

  int AlphaBeta(int depth, int alpha, int beta, int ply, bool null_ok, bool cut_node);
  int Quiescence(int alpha, int beta, int ply, bool in_check);

  int TacticalScore(Color us, Move m) const;
  void ScoreMoves(int ply, Move tt_move);
  void ScoreTacticals(int ply, Move tt_move = Move::None());
  void ScoreQuiets(int ply, Color us, const ContSlices& cont);
  Move PickMove(int ply, int index);
  void UpdateKillers(int ply, Move m);
  void ApplyQuietHistory(Color us, int ply, Move m, int bonus);
  size_t CaptureHistoryIndex(Color us, Move m) const;
  void ApplyCaptureHistory(Color us, Move m, int bonus);
  int ContSliceIndex(Color us, int ply, int ply_slot) const;
  const int16_t* ReadContSlice(int slice) const;
  int16_t* MutableContSlice(int slice);
  ContSlices GetContSlices(Color us, int ply) const;
  int ContMoveIndex(Color us, Move m) const;
  int CombinedQuietHistory(Color us, const ContSlices& cont, Move m) const;
  void UpdateCountermove(Color us, int ply, Move m);
  Move CountermoveFor(Color us, int ply) const;
  int16_t& HistoryOf(Color us, Move m);
  int HistoryScore(Color us, Move m) const;
  void UpdatePv(int ply, Move m);
  CorrIndices ComputeCorrIndices() const;
  int EvalCorrection(Color us, int ply, const CorrIndices& idx) const;
  void UpdateEvalCorrection(Color us, int ply, int depth, int diff, const CorrIndices& idx);

  int Evaluate(eval::dump::Site site, int ply) {
    const int score =
        (use_nnue_ && nnue::CanEvaluate(pos_)) ? eval_state_.Evaluate(pos_) : eval::Evaluate(pos_);
    if (eval::dump::Enabled()) eval::dump::Record(pos_, score, site, ply, id_);
    return score;
  }

  void DoMove(Move m) {
    pos_.DoMove(m);
    search_.tt_.Prefetch(pos_.Key());
    if (use_nnue_) eval_state_.OnDoMove(pos_);
  }

  bool ShouldStop();
  bool Stopped() const { return search_.stop_.load(std::memory_order_relaxed); }

  Search& search_;
  int id_;
  Position pos_;
  bool use_nnue_ = false;
  nnue::EvalState eval_state_;

  std::array<PlyState, kMaxPly + 1> stack_{};
  std::vector<MoveBuffer> move_bufs_;
  std::vector<int16_t> history_;
  std::vector<int16_t> capture_history_;
  std::vector<int16_t> cont_history_;
  std::vector<int16_t> pawn_corr_;
  std::vector<int16_t> hand_corr_;
  std::vector<int16_t> major_corr_;
  std::vector<int16_t> cont_corr_;
  std::array<uint16_t, kContSliceNb> cont_gen_{};
  uint16_t cont_gen_id_ = 1;
  bool history_dirty_ = false;
  std::array<std::array<std::array<Move, kSquareNb>, kPieceTypeNb>, kColorNb> countermoves_{};
  // Triangular PV table. One extra ply so that a node at the deepest ply can
  // still read its (always empty) child entry.
  std::array<std::array<Move, kMaxPly>, kMaxPly + 1> pv_{};
  std::array<int, kMaxPly + 1> pv_length_{};

  // Published periodically so the main thread can total up the search's node
  // count without paying an atomic store on every node; `local_nodes_` is the
  // copy the hot path actually counts with. 128-byte alignment avoids false
  // sharing on Apple Silicon's 128-byte cache lines.
  alignas(128) std::atomic<int64_t> nodes_{0};
  alignas(128) int64_t local_nodes_ = 0;
  int seldepth_ = 0;
  int root_depth_ = 0;
  SearchResult result_;
};

int16_t& Search::Worker::HistoryOf(Color us, Move m) {
  const int origin = m.IsDrop() ? kSquareNb + m.DroppedType() : m.From();
  return history_[(static_cast<size_t>(us) * kHistoryOriginNb + origin) * kSquareNb + m.To()];
}

int Search::Worker::HistoryScore(Color us, Move m) const {
  const int origin = m.IsDrop() ? kSquareNb + m.DroppedType() : m.From();
  return history_[(static_cast<size_t>(us) * kHistoryOriginNb + origin) * kSquareNb + m.To()];
}

void Search::Worker::UpdateKillers(int ply, Move m) {
  std::array<Move, 2>& killers = stack_[ply].killers;
  if (killers[0] == m) return;
  killers[1] = killers[0];
  killers[0] = m;
}

int Search::Worker::ContSliceIndex(Color us, int ply, int ply_slot) const {
  const int prev_ply = ply - (ply_slot + 1);
  if (prev_ply < 0) return -1;
  const PlyState& prev = stack_[prev_ply];
  if (prev.moved_pt == kNoPieceType || !IsSquareValid(prev.moved_to)) return -1;
  return (ply_slot * kContPieceTypeNb + ContPieceIndex(prev.moved_pt)) * kSquareNb +
         RelSq(us, prev.moved_to);
}

const int16_t* Search::Worker::ReadContSlice(int slice) const {
  if (slice < 0 || cont_gen_[slice] != cont_gen_id_) return kZeroContSlice.data();
  return &cont_history_[static_cast<size_t>(slice) * kContSliceSize];
}

int16_t* Search::Worker::MutableContSlice(int slice) {
  int16_t* ptr = &cont_history_[static_cast<size_t>(slice) * kContSliceSize];
  if (cont_gen_[slice] != cont_gen_id_) {
    std::fill_n(ptr, kContSliceSize, int16_t{0});
    cont_gen_[slice] = cont_gen_id_;
  }
  return ptr;
}

Search::Worker::ContSlices Search::Worker::GetContSlices(Color us, int ply) const {
  return {ReadContSlice(ContSliceIndex(us, ply, 0)), ReadContSlice(ContSliceIndex(us, ply, 1))};
}

int Search::Worker::ContMoveIndex(Color us, Move m) const {
  const PieceType pt = m.IsDrop() ? m.DroppedType() : TypeOf(pos_.PieceOn(m.From()));
  return ContPieceIndex(pt) * kSquareNb + RelSq(us, m.To());
}

int Search::Worker::CombinedQuietHistory(Color us, const ContSlices& cont, Move m) const {
  const int idx = ContMoveIndex(us, m);
  return HistoryScore(us, m) + cont.ply1[idx] + cont.ply2[idx];
}

void Search::Worker::ApplyQuietHistory(Color us, int ply, Move m, int bonus) {
  history_dirty_ = true;
  ApplyGravity(HistoryOf(us, m), bonus, kMaxHistory);
  const int curr_idx = ContMoveIndex(us, m);
  for (int ply_slot = 0; ply_slot < 2; ++ply_slot) {
    const int slice = ContSliceIndex(us, ply, ply_slot);
    if (slice < 0) continue;
    int16_t* table = MutableContSlice(slice);
    ApplyGravity(table[curr_idx], bonus, kMaxHistory);
  }
}

size_t Search::Worker::CaptureHistoryIndex(Color us, Move m) const {
  const PieceType mover = TypeOf(pos_.PieceOn(m.From()));
  const Piece captured = pos_.PieceOn(m.To());
  const int victim = captured != kNoPiece ? RawType(TypeOf(captured)) : kNoPieceType;
  return (((static_cast<size_t>(us) * kPieceTypeNb + mover) * kSquareNb + m.To()) *
          kCaptureVictimNb) +
         victim;
}

void Search::Worker::ApplyCaptureHistory(Color us, Move m, int bonus) {
  history_dirty_ = true;
  ApplyGravity(capture_history_[CaptureHistoryIndex(us, m)], bonus, kMaxHistory);
}

void Search::Worker::UpdateCountermove(Color us, int ply, Move m) {
  if (ply <= 0) return;
  const PlyState& prev = stack_[ply - 1];
  if (prev.moved_pt != kNoPieceType && IsSquareValid(prev.moved_to)) {
    history_dirty_ = true;
    countermoves_[us][prev.moved_pt][prev.moved_to] = m;
  }
}

Move Search::Worker::CountermoveFor(Color us, int ply) const {
  if (ply <= 0) return Move::None();
  const PlyState& prev = stack_[ply - 1];
  if (prev.moved_pt != kNoPieceType && IsSquareValid(prev.moved_to)) {
    return countermoves_[us][prev.moved_pt][prev.moved_to];
  }
  return Move::None();
}

int Search::Worker::TacticalScore(Color us, Move m) const {
  const Piece captured = pos_.PieceOn(m.To());
  const PieceType mover = TypeOf(pos_.PieceOn(m.From()));
  int tactical = 0;
  if (captured != kNoPiece) {
    // MVV-LVA: the fatter the victim and the cheaper the attacker, the
    // more likely the capture is to be worth searching first.
    tactical += eval::CaptureValue(TypeOf(captured)) * 16 - eval::PieceValue(mover);
  }
  if (m.IsPromotion()) tactical += eval::PromotionGain(mover) * 16;
  tactical += capture_history_[CaptureHistoryIndex(us, m)] / 2;
  // Offset keeps negative scores (e.g. king captures, bad history) ordered above killers.
  return kTacticalBase + std::max(tactical + 32768, 1);
}

void Search::Worker::ScoreMoves(int ply, Move tt_move) {
  const PlyState& state = stack_[ply];
  MoveBuffer& buf = move_bufs_[ply];
  const Color us = pos_.SideToMove();
  const Move cm = CountermoveFor(us, ply);
  const ContSlices cont = GetContSlices(us, ply);

  for (int i = 0; i < buf.moves.Size(); ++i) {
    const Move m = buf.moves[i];
    if (m == tt_move) {
      buf.scores[i] = kTtMoveScore;
    } else if (!IsQuiet(pos_, m)) {
      buf.scores[i] = TacticalScore(us, m);
    } else if (m == state.killers[0]) {
      buf.scores[i] = kKillerScore[0];
    } else if (m == state.killers[1]) {
      buf.scores[i] = kKillerScore[1];
    } else if (m == cm) {
      buf.scores[i] = kCountermoveScore;
    } else {
      buf.scores[i] = CombinedQuietHistory(us, cont, m);
    }
  }
}

void Search::Worker::ScoreTacticals(int ply, Move tt_move) {
  MoveBuffer& buf = move_bufs_[ply];
  const Color us = pos_.SideToMove();
  for (int i = 0; i < buf.moves.Size(); ++i) {
    const Move m = buf.moves[i];
    if (m == tt_move) {
      buf.scores[i] = kTtMoveScore;
      continue;
    }
    buf.scores[i] = TacticalScore(us, m);
  }
}

void Search::Worker::ScoreQuiets(int ply, Color us, const ContSlices& cont) {
  MoveBuffer& buf = move_bufs_[ply];
  for (int i = 0; i < buf.moves.Size(); ++i) {
    buf.scores[i] = CombinedQuietHistory(us, cont, buf.moves[i]);
  }
}

Move Search::Worker::PickMove(int ply, int index) {
  MoveBuffer& buf = move_bufs_[ply];
  int best = index;
  for (int i = index + 1; i < buf.moves.Size(); ++i) {
    if (buf.scores[i] > buf.scores[best]) best = i;
  }
  if (best != index) {
    std::swap(buf.moves[index], buf.moves[best]);
    std::swap(buf.scores[index], buf.scores[best]);
  }
  return buf.moves[index];
}

void Search::Worker::UpdatePv(int ply, Move m) {
  pv_[ply][0] = m;
  const int tail = std::min(pv_length_[ply + 1], kMaxPly - ply - 1);
  for (int i = 0; i < tail; ++i) pv_[ply][i + 1] = pv_[ply + 1][i];
  pv_length_[ply] = tail + 1;
}

Search::Worker::CorrIndices Search::Worker::ComputeCorrIndices() const {
  return {PawnKingCorrIndex(pos_), HandCorrIndex(pos_), MajorCorrIndex(pos_)};
}

int Search::Worker::EvalCorrection(Color us, int ply, const CorrIndices& corr_idx) const {
  const size_t base = static_cast<size_t>(us) * kCorrTableSize;
  const int p = pawn_corr_[base + corr_idx.pawn];
  const int h = hand_corr_[base + corr_idx.hand];
  const int m = major_corr_[base + corr_idx.major];
  int c = 0;
  if (ply > 0) {
    const PlyState& prev = stack_[ply - 1];
    if (prev.moved_pt != kNoPieceType && IsSquareValid(prev.moved_to)) {
      const size_t idx = static_cast<size_t>(us) * kContSliceSize +
                         static_cast<size_t>(ContPieceIndex(prev.moved_pt)) * kSquareNb +
                         RelSq(us, prev.moved_to);
      c = cont_corr_[idx];
    }
  }
  const int corr = (4 * p + 3 * h + 3 * m + 2 * c) / kCorrDivisor;
  return std::clamp(corr, -kCorrClamp, kCorrClamp);
}

void Search::Worker::UpdateEvalCorrection(Color us,
                                          int ply,
                                          int depth,
                                          int diff,
                                          const CorrIndices& corr_idx) {
  history_dirty_ = true;
  const int clamped = std::clamp(diff, -kCorrClamp, kCorrClamp);
  const int weight = std::min(depth + 1, 16);
  const int bonus = (clamped * weight) / 8;
  const size_t base = static_cast<size_t>(us) * kCorrTableSize;
  ApplyGravity(pawn_corr_[base + corr_idx.pawn], bonus, kCorrMax);
  ApplyGravity(hand_corr_[base + corr_idx.hand], bonus, kCorrMax);
  ApplyGravity(major_corr_[base + corr_idx.major], bonus, kCorrMax);
  if (ply > 0) {
    const PlyState& prev = stack_[ply - 1];
    if (prev.moved_pt != kNoPieceType && IsSquareValid(prev.moved_to)) {
      const size_t idx = static_cast<size_t>(us) * kContSliceSize +
                         static_cast<size_t>(ContPieceIndex(prev.moved_pt)) * kSquareNb +
                         RelSq(us, prev.moved_to);
      ApplyGravity(cont_corr_[idx], bonus, kCorrMax);
    }
  }
}

bool Search::Worker::ShouldStop() {
  if (Stopped()) return true;

  // Reading the clock, and summing every thread's node count, are both too
  // expensive to do per node. The exception is a node limit with a single
  // thread: that is what makes a datagen run reproducible, so it is checked
  // exactly rather than every 1024 nodes.
  const bool solo = search_.workers_.size() == 1;
  const bool sample = (local_nodes_ & kTimeCheckMask) == 0;
  if (sample) nodes_.store(local_nodes_, std::memory_order_relaxed);

  if (search_.limits_.nodes > 0 && (solo || sample)) {
    const int64_t counted = solo ? local_nodes_ : search_.TotalNodes();
    if (counted >= search_.limits_.nodes) {
      nodes_.store(local_nodes_, std::memory_order_relaxed);
      search_.Stop();
      return true;
    }
  }
  if (sample && !search_.budget_.Unlimited() &&
      search_.ElapsedMs() >= search_.budget_.hard_ms) {
    search_.Stop();
    return true;
  }
  return false;
}

int Search::Worker::Quiescence(int alpha, int beta, int ply, bool in_check) {
  const bool pv_node = beta - alpha > 1;
  const int orig_alpha = alpha;

  ++local_nodes_;
  if (ShouldStop()) return eval::kDraw;

  seldepth_ = std::max(seldepth_, ply);
  if (ply >= kMaxPly) return Evaluate(eval::dump::Site::kHorizon, ply);
  stack_[ply].moved_pt = kNoPieceType;
  stack_[ply].moved_to = kSquareNone;

  TtProbe probe;
  Move tt_move;
  const bool tt_hit = search_.tt_.Probe(pos_.Key(), ply, probe);
  if (tt_hit) {
    tt_move = probe.move;
    if (!pv_node) {
      if (probe.bound == Bound::kExact) return probe.value;
      if (probe.bound == Bound::kLower && probe.value >= beta) return probe.value;
      if (probe.bound == Bound::kUpper && probe.value <= alpha) return probe.value;
    }
  }

  // Standing pat: the side to move is not obliged to capture, so the static
  // evaluation is a lower bound on what it can get. That reasoning does not
  // hold in check, where every move is forced to be an evasion.
  int best = -eval::kInfinite;
  int stand_pat = 0;
  if (!in_check) {
    const CorrIndices corr_idx = ComputeCorrIndices();
    stand_pat = std::clamp(Evaluate(eval::dump::Site::kStandPat, ply) +
                               EvalCorrection(pos_.SideToMove(), ply, corr_idx),
                           -kMateInMaxPly + 1, kMateInMaxPly - 1);
    best = stand_pat;
    if (tt_hit && !IsMateScore(probe.value)) {
      if (probe.bound == Bound::kExact ||
          (probe.bound == Bound::kLower && probe.value > best) ||
          (probe.bound == Bound::kUpper && probe.value < best)) {
        best = probe.value;
      }
    }
    if (best >= beta) return best;
    alpha = std::max(alpha, best);
  }

  MoveBuffer& buf = move_bufs_[ply];
  buf.moves.Clear();
  Move best_move;
  if (in_check) {
    movegen::GenerateLegal(pos_, buf.moves);
    if (buf.moves.Empty()) return -eval::kMate + ply;
    ScoreMoves(ply, tt_move);

    for (int i = 0; i < buf.moves.Size(); ++i) {
      const Move m = PickMove(ply, i);
      DoMove(m);
      const int score = -Quiescence(-beta, -alpha, ply + 1, pos_.InCheck());
      pos_.UndoMove();
      if (Stopped()) return eval::kDraw;

      if (score > best) {
        best = score;
        best_move = m;
        if (score > alpha) {
          alpha = score;
          if (score >= beta) break;
        }
      }
    }
    const Bound bound =
        best >= beta ? Bound::kLower : (best > orig_alpha ? Bound::kExact : Bound::kUpper);
    const Move store_move = bound == Bound::kUpper ? Move::None() : best_move;
    search_.tt_.Store(pos_.Key(), ply, 0, best, bound, store_move);
    return best;
  }

  movegen::GeneratePseudoLegalCaptures(pos_, buf.moves);
  if (!buf.moves.Empty()) {
    ScoreTacticals(ply, tt_move);
    const movegen::PinInfo pins = movegen::ComputePins(pos_, pos_.SideToMove());

    for (int i = 0; i < buf.moves.Size(); ++i) {
      const Move m = PickMove(ply, i);

      // Delta pruning and SEE run before legality checking so pruned captures
      // pay nothing for king-safety verification.
      if (stand_pat + MaterialGain(pos_, m) + kDeltaMargin <= alpha) continue;
      if (!SeeGe(pos_, m, 0)) continue;
      if (!movegen::IsMoveLegalNotInCheck(pos_, m, pins)) continue;

      DoMove(m);
      const int score = -Quiescence(-beta, -alpha, ply + 1, pos_.InCheck());
      pos_.UndoMove();
      if (Stopped()) return eval::kDraw;

      if (score > best) {
        best = score;
        best_move = m;
        if (score > alpha) {
          alpha = score;
          if (score >= beta) break;
        }
      }
    }
  }

  const Bound bound =
      best >= beta ? Bound::kLower : (best > orig_alpha ? Bound::kExact : Bound::kUpper);
  const Move store_move = bound == Bound::kUpper ? Move::None() : best_move;
  search_.tt_.Store(pos_.Key(), ply, 0, best, bound, store_move);
  return best;
}

int Search::Worker::AlphaBeta(int depth, int alpha, int beta, int ply, bool null_ok, bool cut_node) {
  // A window wider than one point means this node can still improve the
  // principal variation, and everything below is more careful there: the
  // score of a PV node is used as a score, while the score of any other node
  // only has to be on the right side of a bound.
  const bool pv_node = beta - alpha > 1;
  const Move excluded = stack_[ply].excluded;

  ++local_nodes_;
  pv_length_[ply] = 0;
  if (ShouldStop()) return eval::kDraw;

  if (ply > 0 && excluded.IsNone()) {
    if (pos_.IsRepetition()) return eval::kDraw;

    // Mate distance pruning. A mate found here can be no shorter than `ply`
    // plies, so a window already promising something better is unreachable.
    alpha = std::max(alpha, -eval::kMate + ply);
    beta = std::min(beta, eval::kMate - ply - 1);
    if (alpha >= beta) return alpha;
  }

  if (ply >= kMaxPly) return Evaluate(eval::dump::Site::kHorizon, ply);

  // Being in check means the position is unsettled and the reply is nearly
  // forced, so it is cheap to look one ply further. This also keeps the
  // quiescence search from ever being entered while in check at depth 0.
  const bool in_check = pos_.InCheck();
  if (in_check && excluded.IsNone() && depth < kMaxDepth) ++depth;

  if (depth <= 0) return Quiescence(alpha, beta, ply, false);

  TtProbe probe;
  Move tt_move;
  const bool tt_hit = excluded.IsNone() && search_.tt_.Probe(pos_.Key(), ply, probe);
  if (tt_hit) {
    tt_move = probe.move;
    // The stored bound only answers this window if it was proven at least as
    // deeply. PV nodes and root are excluded so PV lines and repetition paths
    // remain intact.
    if (!pv_node && ply > 0 && probe.depth >= depth) {
      if (probe.bound == Bound::kExact) return probe.value;
      if (probe.bound == Bound::kLower && probe.value >= beta) return probe.value;
      if (probe.bound == Bound::kUpper && probe.value <= alpha) return probe.value;
    }
  }

  // Internal Iterative Reductions: when a deep node has no TT move to anchor
  // move ordering, reduce by one ply so we populate the table cheaply first.
  if (ply > 0 && depth >= 4 && tt_move.IsNone() && !in_check && excluded.IsNone()) --depth;

  // Compute raw static evaluation whenever not in check (including PV nodes)
  // so descendant nodes always have a valid baseline for `improving`.
  // Refine `eval` with TT bounds for pruning decisions while keeping the raw
  // static eval in `stack_[ply].static_eval`.
  PlyState& node = stack_[ply];
  MoveBuffer& buf = move_bufs_[ply];
  const bool prune_ok = !pv_node && !in_check && !IsMateScore(beta) && !IsMateScore(alpha);
  int raw_eval = eval::kInfinite;
  int eval = 0;
  bool improving = false;
  CorrIndices corr_idx{};
  node.static_eval = eval::kInfinite;

  if (!in_check) {
    corr_idx = ComputeCorrIndices();
    raw_eval = std::clamp(Evaluate(eval::dump::Site::kPrune, ply) +
                              EvalCorrection(pos_.SideToMove(), ply, corr_idx),
                          -kMateInMaxPly + 1, kMateInMaxPly - 1);
    node.static_eval = raw_eval;
    eval = raw_eval;
    if (tt_hit && !IsMateScore(probe.value)) {
      if (probe.bound == Bound::kExact ||
          (probe.bound == Bound::kLower && probe.value > eval) ||
          (probe.bound == Bound::kUpper && probe.value < eval)) {
        eval = probe.value;
      }
    }
    if (ply >= 2 && stack_[ply - 2].static_eval != eval::kInfinite) {
      improving = raw_eval > stack_[ply - 2].static_eval;
    } else if (ply >= 4 && stack_[ply - 4].static_eval != eval::kInfinite) {
      improving = raw_eval > stack_[ply - 4].static_eval;
    }
  }

  // Clear child killers so sibling branches do not leak killers into subtrees.
  if (ply + 1 < kMaxPly) stack_[ply + 1].killers.fill(Move::None());

  if (prune_ok && excluded.IsNone()) {
    // Reverse futility. Being this far above beta with this little depth left
    // means the opponent cannot claw it back, so there is nothing to look at.
    const int rfp_margin =
        kReverseFutilityMargin * depth - (improving ? kReverseFutilityImprovingBonus : 0);
    if (depth <= kReverseFutilityMaxDepth && eval - rfp_margin >= beta) {
      return eval;
    }

    // Razoring. At very shallow depth, if the position is already far below
    // alpha, verify with quiescence search before spending a full node.
    if (depth <= kRazorMaxDepth && eval + kRazorMargin * depth <= alpha) {
      const int qscore = Quiescence(alpha, alpha + 1, ply, false);
      if (Stopped()) return eval::kDraw;
      if (qscore <= alpha) return qscore;
    }

    // Null move pruning.
    if (null_ok && depth >= kNullMoveMinDepth && eval >= beta) {
      const int eval_bonus = std::min((eval - beta) / kNullMoveEvalDivisor, kNullMoveMaxEvalBonus);
      const int reduction = kNullMoveBaseReduction + depth / kNullMoveDepthDivisor + eval_bonus;
      const bool tt_skip_nmp = tt_hit && probe.bound == Bound::kUpper && probe.value < beta &&
                               probe.depth >= depth - reduction - 1;
      if (!tt_skip_nmp) {
        node.moved_pt = kNoPieceType;
        node.moved_to = kSquareNone;
        pos_.DoNullMove();
        search_.tt_.Prefetch(pos_.Key());
        const int score =
            -AlphaBeta(depth - reduction - 1, -beta, -beta + 1, ply + 1, false, !cut_node);
        pos_.UndoNullMove();
        if (Stopped()) return eval::kDraw;
        if (score >= beta) {
          // A mate score proved by giving the opponent a free move is not a
          // mate; only the bound it establishes is worth anything.
          return IsMateScore(score) ? beta : score;
        }
      }
    }
  }

  const Color us = pos_.SideToMove();
  const Move cm = CountermoveFor(us, ply);
  const ContSlices cont = GetContSlices(us, ply);
  int best = -eval::kInfinite;
  Move best_move;
  Bound bound = Bound::kUpper;
  int quiets_tried = 0;
  int legal_moves = 0;
  bool tt_capture = false;
  Move quiets_searched[64];
  int quiets_searched_count = 0;
  Move tacticals_searched[32];
  int tacticals_searched_count = 0;

  if (in_check) {
    buf.moves.Clear();
    movegen::GenerateLegal(pos_, buf.moves);
    // Shogi has no stalemate: no legal move means mated, whether in check or not.
    if (buf.moves.Empty()) return -eval::kMate + ply;

    ScoreMoves(ply, tt_move);

    for (int i = 0; i < buf.moves.Size(); ++i) {
      const Move m = PickMove(ply, i);
      const bool quiet = IsQuiet(pos_, m);
      if (i == 0 && m == tt_move && !quiet) tt_capture = true;
      if (quiet) {
        ++quiets_tried;
        if (quiets_searched_count < 64) quiets_searched[quiets_searched_count++] = m;
      } else {
        if (tacticals_searched_count < 32) tacticals_searched[tacticals_searched_count++] = m;
      }

      int reduction = 0;
      const int child_depth = depth - 1;
      if (i > 0 && quiet && depth >= 3 && i >= 2 + (pv_node ? 1 : 0)) {
        const bool is_killer_or_cm = (m == node.killers[0] || m == node.killers[1] || m == cm);
        const bool gives_check = pos_.GivesCheck(m);
        const int quiet_hist = CombinedQuietHistory(us, cont, m);
        int r = Reduction1024(depth, i);
        if (pv_node) r -= 1024;
        if (cut_node) r += 1024;
        if (tt_capture) r += 1024;
        if (is_killer_or_cm) r -= 1024;
        if (gives_check) r -= 1024;
        r -= std::clamp((quiet_hist * 1024) / kLmrHistoryDivisor, -2048, 2048);
        reduction = std::clamp(r / 1024, 0, std::max(child_depth - 1, 0));
      }

      const PieceType raw_mover = m.IsDrop() ? m.DroppedType() : TypeOf(pos_.PieceOn(m.From()));
      node.moved_pt = m.IsPromotion() ? PromotedType(raw_mover) : raw_mover;
      node.moved_to = m.To();
      DoMove(m);

      int score;
      if (i == 0) {
        score = -AlphaBeta(child_depth, -beta, -alpha, ply + 1, true, pv_node ? false : !cut_node);
      } else {
        score = -AlphaBeta(child_depth - reduction, -alpha - 1, -alpha, ply + 1, true, true);
        if (reduction > 0 && score > alpha) {
          score = -AlphaBeta(child_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
        }
        if (pv_node && score > alpha && score < beta) {
          score = -AlphaBeta(child_depth, -beta, -alpha, ply + 1, true, false);
        }
      }

      pos_.UndoMove();
      if (Stopped()) return eval::kDraw;

      if (score <= best) continue;
      best = score;
      best_move = m;
      if (score <= alpha) continue;

      alpha = score;
      bound = Bound::kExact;
      UpdatePv(ply, m);

      if (score >= beta) {
        bound = Bound::kLower;
        const int bonus = std::min(depth * depth * 16, 2048);
        if (quiet) {
          UpdateKillers(ply, m);
          UpdateCountermove(us, ply, m);
          ApplyQuietHistory(us, ply, m, bonus);
          for (int q = 0; q < quiets_searched_count - 1; ++q) {
            ApplyQuietHistory(us, ply, quiets_searched[q], -bonus);
          }
          for (int t = 0; t < tacticals_searched_count; ++t) {
            ApplyCaptureHistory(us, tacticals_searched[t], -bonus);
          }
        } else {
          ApplyCaptureHistory(us, m, bonus);
          for (int t = 0; t < tacticals_searched_count - 1; ++t) {
            ApplyCaptureHistory(us, tacticals_searched[t], -bonus);
          }
        }
        break;
      }
    }

    const Move store_move = bound == Bound::kUpper ? Move::None() : best_move;
    search_.tt_.Store(pos_.Key(), ply, depth, best, bound, store_move);
    return best;
  }

  // Staged move generation when not in check: try TT move, SEE-winning
  // captures/promotions, killers, countermove, quiet moves/drops, and finally
  // SEE-losing captures/promotions. Legality is checked lazily via ComputePins
  // in O(1) for nearly every move.
  enum Stage {
    kStageTt,
    kStageGenTacticals,
    kStageGoodTacticals,
    kStageKiller0,
    kStageKiller1,
    kStageCounter,
    kStageGenQuiets,
    kStageQuiets,
    kStageBadTacticals,
    kStageDone,
  };

  const movegen::PinInfo pins = movegen::ComputePins(pos_, us);
  Stage stage = kStageTt;
  int move_idx = 0;
  int bad_tactical_count = 0;
  int bad_idx = 0;
  Move tried_k0;
  Move tried_k1;
  Move tried_cm;
  bool skip_quiets = false;
  bool is_good_tactical = false;

  const auto next_move = [&]() -> Move {
    is_good_tactical = false;
    while (true) {
      switch (stage) {
        case kStageTt:
          stage = kStageGenTacticals;
          if (!tt_move.IsNone() && movegen::IsPseudoLegal(pos_, tt_move) &&
              movegen::IsMoveLegalNotInCheck(pos_, tt_move, pins)) {
            return tt_move;
          }
          break;

        case kStageGenTacticals:
          buf.moves.Clear();
          movegen::GeneratePseudoLegalCaptures(pos_, buf.moves);
          ScoreTacticals(ply);
          move_idx = 0;
          stage = kStageGoodTacticals;
          break;

        case kStageGoodTacticals:
          while (move_idx < buf.moves.Size()) {
            const Move m = PickMove(ply, move_idx++);
            if (m == tt_move) continue;
            if (!movegen::IsMoveLegalNotInCheck(pos_, m, pins)) continue;
            if (SeeGe(pos_, m, 0)) {
              is_good_tactical = true;
              return m;
            }
            if (bad_tactical_count < MoveBuffer::kMaxBadTacticals) {
              buf.bad_tacticals[bad_tactical_count++] = m;
            } else {
              return m;
            }
          }
          stage = skip_quiets ? kStageBadTacticals : kStageKiller0;
          break;

        case kStageKiller0: {
          if (skip_quiets) {
            stage = kStageBadTacticals;
            break;
          }
          stage = kStageKiller1;
          const Move k0 = node.killers[0];
          if (!k0.IsNone() && k0 != tt_move && movegen::IsPseudoLegal(pos_, k0) &&
              IsQuiet(pos_, k0) && movegen::IsMoveLegalNotInCheck(pos_, k0, pins)) {
            tried_k0 = k0;
            return k0;
          }
          break;
        }

        case kStageKiller1: {
          if (skip_quiets) {
            stage = kStageBadTacticals;
            break;
          }
          stage = kStageCounter;
          const Move k1 = node.killers[1];
          if (!k1.IsNone() && k1 != tt_move && k1 != tried_k0 && movegen::IsPseudoLegal(pos_, k1) &&
              IsQuiet(pos_, k1) && movegen::IsMoveLegalNotInCheck(pos_, k1, pins)) {
            tried_k1 = k1;
            return k1;
          }
          break;
        }

        case kStageCounter: {
          if (skip_quiets) {
            stage = kStageBadTacticals;
            break;
          }
          stage = kStageGenQuiets;
          if (!cm.IsNone() && cm != tt_move && cm != tried_k0 && cm != tried_k1 &&
              movegen::IsPseudoLegal(pos_, cm) && IsQuiet(pos_, cm) &&
              movegen::IsMoveLegalNotInCheck(pos_, cm, pins)) {
            tried_cm = cm;
            return cm;
          }
          break;
        }

        case kStageGenQuiets:
          if (skip_quiets) {
            stage = kStageBadTacticals;
            break;
          }
          buf.moves.Clear();
          movegen::GeneratePseudoLegalQuiets(pos_, buf.moves);
          ScoreQuiets(ply, us, cont);
          move_idx = 0;
          stage = kStageQuiets;
          break;

        case kStageQuiets:
          if (skip_quiets) {
            stage = kStageBadTacticals;
            break;
          }
          while (move_idx < buf.moves.Size()) {
            const Move m = PickMove(ply, move_idx++);
            if (m == tt_move || m == tried_k0 || m == tried_k1 || m == tried_cm) continue;
            if (movegen::IsMoveLegalNotInCheck(pos_, m, pins)) return m;
          }
          stage = kStageBadTacticals;
          break;

        case kStageBadTacticals:
          if (bad_idx < bad_tactical_count) {
            return buf.bad_tacticals[bad_idx++];
          }
          stage = kStageDone;
          break;

        case kStageDone:
          return Move::None();
      }
    }
  };

  while (true) {
    const Move m = next_move();
    if (m.IsNone()) break;
    if (m == excluded) continue;

    const int move_index = legal_moves++;
    const bool quiet = IsQuiet(pos_, m);
    if (move_index == 0 && m == tt_move && !quiet) tt_capture = true;

    int gives_check_cache = -1;
    const auto gives_check = [&]() -> bool {
      if (gives_check_cache < 0) gives_check_cache = pos_.GivesCheck(m) ? 1 : 0;
      return gives_check_cache != 0;
    };

    bool quiet_hist_ready = false;
    int quiet_hist_val = 0;
    const auto quiet_hist = [&]() -> int {
      if (!quiet_hist_ready) {
        quiet_hist_val = CombinedQuietHistory(us, cont, m);
        quiet_hist_ready = true;
      }
      return quiet_hist_val;
    };

    const bool is_killer_or_cm =
        quiet && (m == node.killers[0] || m == node.killers[1] || m == cm);

    if (prune_ok && best > -eval::kInfinite) {
      if (quiet) {
        constexpr int kMaxQuietPruneDepth =
            std::max({kLateMoveMaxDepth, kFutilityMaxDepth, kHistoryPruningMaxDepth,
                      kQuietSeePruningMaxDepth});
        if (depth <= kMaxQuietPruneDepth && !gives_check()) {
          const int lmp_limit =
              depth <= kLateMoveMaxDepth
                  ? (improving ? kLateMoveCount[depth] : (kLateMoveCount[depth] + 1) / 2 + 2)
                  : 0;
          if (depth <= kLateMoveMaxDepth && quiets_tried >= lmp_limit) {
            skip_quiets = true;
            continue;
          }
          const int fp_margin =
              improving ? (kFutilityBaseImproving + kFutilitySlopeImproving * depth)
                        : (kFutilityBaseNotImproving + kFutilitySlopeNotImproving * depth);
          if (depth <= kFutilityMaxDepth && eval + fp_margin <= alpha) {
            skip_quiets = true;
            continue;
          }
          if (depth <= kHistoryPruningMaxDepth && !is_killer_or_cm &&
              quiet_hist() < -kHistoryPruningMargin * depth) {
            continue;
          }
          if (depth <= kQuietSeePruningMaxDepth &&
              !SeeGe(pos_, m, -kQuietSeePruningMargin * depth * depth)) {
            continue;
          }
        }
      } else if (!is_good_tactical && depth <= kSeePruningMaxDepth && !gives_check() &&
                 !SeeGe(pos_, m, -kSeePruningMargin * depth)) {
        continue;
      }
    }
    if (quiet) {
      ++quiets_tried;
      if (quiets_searched_count < 64) quiets_searched[quiets_searched_count++] = m;
    } else {
      if (tacticals_searched_count < 32) tacticals_searched[tacticals_searched_count++] = m;
    }

    int extension = 0;
    if (ply > 0 && m == tt_move && excluded.IsNone() && depth >= kSingularMinDepth && tt_hit &&
        !IsMateScore(probe.value) &&
        (probe.bound == Bound::kLower || probe.bound == Bound::kExact) &&
        probe.depth >= depth - 3) {
      const int singular_beta =
          std::clamp(probe.value - kSingularMarginPerDepth * depth,
                     -kMateInMaxPly + 1, kMateInMaxPly - 1);
      const int singular_depth = (depth - 1) / 2;
      const int saved_static_eval = node.static_eval;
      const std::array<Move, 2> saved_killers = node.killers;
      node.excluded = m;
      const int singular_score =
          AlphaBeta(singular_depth, singular_beta - 1, singular_beta, ply, false, cut_node);
      node.excluded = Move::None();
      node.static_eval = saved_static_eval;
      node.killers = saved_killers;
      pv_length_[ply] = 0;
      if (ply + 1 < kMaxPly) stack_[ply + 1].killers.fill(Move::None());
      if (Stopped()) return eval::kDraw;

      if (singular_score < singular_beta) {
        if (depth < kMaxDepth && ply < 2 * root_depth_) extension = 1;
      } else if (singular_beta >= beta) {
        return singular_beta;
      } else if (probe.value >= beta) {
        extension = -1;
      }
    }

    const int child_depth = depth - 1 + extension;
    int reduction = 0;
    if (move_index > 0 && quiet && depth >= kLmrMinDepth &&
        move_index >= 1 + (pv_node ? 1 : 0)) {
      int r = Reduction1024(depth, move_index);
      if (pv_node) r -= 1024;
      if (cut_node) r += 1024;
      if (prune_ok && !improving) r += 1024;
      if (tt_capture) r += 1024;
      if (is_killer_or_cm) r -= 1024;
      if (gives_check()) r -= 1024;
      r -= std::clamp((quiet_hist() * 1024) / kLmrHistoryDivisor, -2048, 2048);
      const int max_reduction = (depth == 2) ? 1 : std::max(child_depth - 1, 0);
      reduction = std::clamp(r / 1024, 0, max_reduction);
    }

    const PieceType raw_mover = m.IsDrop() ? m.DroppedType() : TypeOf(pos_.PieceOn(m.From()));
    node.moved_pt = m.IsPromotion() ? PromotedType(raw_mover) : raw_mover;
    node.moved_to = m.To();
    DoMove(m);

    int score;
    if (move_index == 0) {
      score = -AlphaBeta(child_depth, -beta, -alpha, ply + 1, true, pv_node ? false : !cut_node);
    } else {
      score = -AlphaBeta(child_depth - reduction, -alpha - 1, -alpha, ply + 1, true, true);
      if (reduction > 0 && score > alpha) {
        score = -AlphaBeta(child_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
      }
      if (pv_node && score > alpha && score < beta) {
        score = -AlphaBeta(child_depth, -beta, -alpha, ply + 1, true, false);
      }
    }

    pos_.UndoMove();
    if (Stopped()) return eval::kDraw;

    if (score <= best) continue;
    best = score;
    best_move = m;
    if (score <= alpha) continue;

    alpha = score;
    bound = Bound::kExact;
    UpdatePv(ply, m);

    if (score >= beta) {
      bound = Bound::kLower;
      const int bonus = std::min(depth * depth * 16, 2048);
      if (quiet) {
        UpdateKillers(ply, m);
        UpdateCountermove(us, ply, m);
        ApplyQuietHistory(us, ply, m, bonus);
        for (int q = 0; q < quiets_searched_count - 1; ++q) {
          ApplyQuietHistory(us, ply, quiets_searched[q], -bonus);
        }
        for (int t = 0; t < tacticals_searched_count; ++t) {
          ApplyCaptureHistory(us, tacticals_searched[t], -bonus);
        }
      } else {
        ApplyCaptureHistory(us, m, bonus);
        for (int t = 0; t < tacticals_searched_count - 1; ++t) {
          ApplyCaptureHistory(us, tacticals_searched[t], -bonus);
        }
      }
      break;
    }
  }

  if (legal_moves == 0) return excluded.IsNone() ? (-eval::kMate + ply) : alpha;

  if (excluded.IsNone() && !in_check && !Stopped() && !IsMateScore(best) &&
      raw_eval != eval::kInfinite && (best_move.IsNone() || IsQuiet(pos_, best_move))) {
    const bool update_corr = bound == Bound::kExact ||
                             (bound == Bound::kLower && best > raw_eval) ||
                             (bound == Bound::kUpper && best < raw_eval);
    if (update_corr) {
      UpdateEvalCorrection(us, ply, depth, best - raw_eval, corr_idx);
    }
  }

  if (excluded.IsNone()) {
    const Move store_move = bound == Bound::kUpper ? Move::None() : best_move;
    search_.tt_.Store(pos_.Key(), ply, depth, best, bound, store_move);
  }
  return best;
}

void Search::Worker::Iterate(int max_depth) {
  // Helper threads start deeper than the main one and so reach a given depth
  // at a different time and in a different order. That is the whole mechanism
  // of Lazy SMP: what one thread proves early lands in the shared table, and
  // the others walk into it and skip the work.
  const int first_depth = 1 + (id_ % 3);

  // Only the main thread is held to the depth that was asked for. A helper
  // that stopped there would go idle while the main thread was still finishing
  // that same iteration — the longest one — and take a core's worth of table
  // filling with it. Nothing it finds past the limit is ever reported; it is
  // there to keep feeding the main thread until the main thread is done.
  const int last_depth = id_ == 0 ? max_depth : kMaxDepth;

  int prev_score = 0;
  bool have_prev_score = false;

  for (int depth = std::min(first_depth, last_depth); depth <= last_depth; ++depth) {
    root_depth_ = depth;
    int score = 0;
    if (depth >= 4 && have_prev_score && !IsMateScore(prev_score)) {
      int delta = 20;
      int alpha = std::max(-eval::kInfinite, prev_score - delta);
      int beta = std::min(eval::kInfinite, prev_score + delta);
      while (true) {
        score = AlphaBeta(depth, alpha, beta, 0, true, false);
        if (Stopped()) break;
        if (score <= alpha) {
          if (alpha > -eval::kInfinite && beta < eval::kInfinite) beta = (alpha + beta) / 2;
          alpha = (delta >= 500) ? -eval::kInfinite : std::max(-eval::kInfinite, score - delta);
          delta += delta / 2 + 10;
        } else if (score >= beta) {
          beta = (delta >= 500) ? eval::kInfinite : std::min(eval::kInfinite, score + delta);
          delta += delta / 2 + 10;
        } else {
          break;
        }
      }
    } else {
      score = AlphaBeta(depth, -eval::kInfinite, eval::kInfinite, 0, true, false);
    }

    if (!Stopped()) {
      prev_score = score;
      have_prev_score = true;
    }

    // Only the main thread reports. A helper's numbers are not wrong, they
    // just describe a search nobody asked for, and interleaving them would
    // make the depth counter in a GUI jump about.
    if (id_ == 0) {
      // An aborted iteration searched only part of the root moves, so its
      // score is not comparable with the completed one before it. The
      // exception is the very first iteration, whose partial result is all
      // there is.
      const bool usable = !Stopped() || (result_.depth == 0 && pv_length_[0] > 0);
      if (usable) {
        nodes_.store(local_nodes_, std::memory_order_relaxed);
        result_.score = score;
        result_.depth = depth;
        result_.seldepth = seldepth_;
        result_.nodes = search_.TotalNodes();
        result_.time_ms = search_.ElapsedMs();
        result_.pv.assign(pv_[0].begin(), pv_[0].begin() + pv_length_[0]);
        if (!result_.pv.empty()) result_.best = result_.pv.front();
        if (search_.info_sink_) search_.info_sink_(search_.BuildInfoLine(result_));
      }
    }

    if (Stopped()) break;
    // A forced mate is the end of the line; searching deeper cannot improve it.
    if (score >= kMateInMaxPly) break;
    // Only the main thread's clock decides when to stop deepening. A helper
    // that gave up here would leave the machine idle while the main thread is
    // still working.
    if (id_ == 0 && !search_.budget_.Unlimited() &&
        search_.ElapsedMs() * kIterationStartDenominator >=
            search_.budget_.soft_ms * kIterationStartNumerator) {
      break;
    }
  }

  // Publish the final node count before returning so TotalNodes() is exact.
  nodes_.store(local_nodes_, std::memory_order_relaxed);

  // The main thread finishing is what ends the search: the helpers exist to
  // feed its table, and there is nothing to do with what they find afterwards.
  if (id_ == 0) search_.Stop();
}

struct Search::ThreadPool {
  std::mutex mutex;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::vector<std::thread> threads;
  uint64_t generation = 0;
  int max_depth = 0;
  size_t active = 0;
  bool quit = false;

  void Start(std::vector<std::unique_ptr<Worker>>& workers) {
    Stop();
    if (workers.size() <= 1) return;
    quit = false;
    threads.reserve(workers.size() - 1);
    for (size_t i = 1; i < workers.size(); ++i) {
      Worker* w = workers[i].get();
      threads.emplace_back([this, w] {
        uint64_t seen = 0;
        while (true) {
          int depth = 0;
          {
            std::unique_lock<std::mutex> lock(mutex);
            cv_start.wait(lock, [this, seen] { return quit || generation != seen; });
            if (quit) return;
            seen = generation;
            depth = max_depth;
          }
          w->Iterate(depth);
          {
            std::lock_guard<std::mutex> lock(mutex);
            if (--active == 0) cv_done.notify_one();
          }
        }
      });
    }
  }

  void Dispatch(int depth) {
    if (threads.empty()) return;
    {
      std::lock_guard<std::mutex> lock(mutex);
      max_depth = depth;
      active = threads.size();
      ++generation;
    }
    cv_start.notify_all();
  }

  void Wait() {
    if (threads.empty()) return;
    std::unique_lock<std::mutex> lock(mutex);
    cv_done.wait(lock, [this] { return active == 0; });
  }

  void Stop() {
    if (threads.empty()) return;
    {
      std::lock_guard<std::mutex> lock(mutex);
      quit = true;
    }
    cv_start.notify_all();
    for (std::thread& t : threads) {
      if (t.joinable()) t.join();
    }
    threads.clear();
  }

  ~ThreadPool() { Stop(); }
};

Search::Search() : pool_(std::make_unique<ThreadPool>()) {
  SetThreads(1);
}

Search::~Search() {
  pool_.reset();
}

void Search::SetThreads(int count) {
  count = std::clamp(count, 1, kMaxThreads);
  if (static_cast<int>(workers_.size()) == count) return;

  pool_->Stop();
  workers_.clear();
  for (int i = 0; i < count; ++i) {
    workers_.push_back(std::make_unique<Worker>(*this, i));
  }
  pool_->Start(workers_);
}

void Search::NewGame() {
  tt_.Clear();
  for (std::unique_ptr<Worker>& worker : workers_) worker->NewGame();
  nnue::ClearCache();
}

void Search::NewPosition() {
  tt_.Reset();
  for (std::unique_ptr<Worker>& worker : workers_) worker->NewGame();
  nnue::ClearCache();
}

int64_t Search::ElapsedMs() const {
  const auto elapsed = std::chrono::steady_clock::now() - start_;
  return std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
}

int64_t Search::TotalNodes() const {
  int64_t total = 0;
  for (const std::unique_ptr<Worker>& worker : workers_) total += worker->Nodes();
  return total;
}

std::string Search::BuildInfoLine(const SearchResult& result) const {
  std::ostringstream info;
  info << "info depth " << result.depth << " seldepth " << result.seldepth << " time "
       << result.time_ms << " nodes " << result.nodes;
  if (result.time_ms > 0) info << " nps " << result.nodes * 1000 / result.time_ms;
  info << " hashfull " << tt_.HashFull();

  if (IsMateScore(result.score)) {
    info << " score mate " << MateDistance(result.score);
  } else {
    info << " score cp " << result.score;
  }

  if (!result.pv.empty()) {
    info << " pv";
    for (const Move m : result.pv) info << ' ' << ToUsi(m);
  }
  return info.str();
}

SearchResult Search::Think(Position& pos, const SearchLimits& limits) {
  MoveList root_moves;
  movegen::GenerateLegal(pos, root_moves);
  if (root_moves.Empty()) {
    stop_.store(false, std::memory_order_relaxed);
    return SearchResult{};
  }
  return Think(pos, limits, root_moves[0]);
}

SearchResult Search::Think(const Position& pos, const SearchLimits& limits, Move fallback) {
  limits_ = limits;
  budget_ = ComputeTimeBudget(limits, pos.SideToMove());
  start_ = std::chrono::steady_clock::now();

  tt_.NewSearch();

  // Whatever happens from here on, there is a move to return.
  for (std::unique_ptr<Worker>& worker : workers_) worker->Prepare(pos, fallback);

  const int max_depth = limits.depth > 0 ? std::min(limits.depth, kMaxDepth) : kMaxDepth;

  pool_->Dispatch(max_depth);
  workers_[0]->Iterate(max_depth);
  pool_->Wait();

  SearchResult result = workers_[0]->Result();
  result.nodes = TotalNodes();
  result.time_ms = ElapsedMs();

  // Cleared here rather than on the way in. A stop asked for between the
  // moment this search was started on another thread and the moment that
  // thread got here has to survive, or the search it was meant to end runs
  // forever.
  stop_.store(false, std::memory_order_relaxed);
  return result;
}

}  // namespace luna
