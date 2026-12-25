#include "nnue/evaluate.hpp"

#include <fstream>
#include <vector>

#include "core/zobrist.hpp"
#include "nnue/features.hpp"
#include "nnue/simd.hpp"

namespace luna::nnue {
namespace {

// How far back Evaluate will look for an accumulator it can update instead of
// rebuilding. Every extra ply costs a copy of the accumulator plus a few row
// updates, and a rebuild costs 38 row updates, so there is a point past which
// walking back stops paying. In practice the parent is nearly always there:
// quiescence evaluates every node it visits.
constexpr int kMaxChain = 4;

struct Entry {
  Accumulator acc;
  uint64_t key = 0;
  bool valid = false;
};

// Indexed by how many moves have been played into the position, so a search
// that walks down and back up reuses the same slots. The key check is what
// makes that safe: taking a move back and playing a different one leaves a
// stale entry behind, and it is rejected the moment its key does not match.
struct Cache {
  std::vector<Entry> entries;
  uint32_t generation = 0;
};

Network& TheNetwork() {
  static Network network;
  return network;
}

std::string& ThePath() {
  static std::string path;
  return path;
}

// Bumped every time the network changes, so caches built from the old weights
// are discarded rather than silently mixed with the new ones.
uint32_t& TheGeneration() {
  static uint32_t generation = 1;
  return generation;
}

Cache& ThreadCache() {
  static thread_local Cache cache;
  if (cache.generation != TheGeneration()) {
    cache.entries.clear();
    cache.generation = TheGeneration();
  }
  return cache;
}

BonaPiece Orient(Color perspective, BonaPiece bona) {
  return perspective == kBlack ? bona : InvertBona(bona);
}

inline void PrefetchFeatureRow(const int16_t* row) {
#if defined(__GNUC__) || defined(__clang__)
  const auto* p = reinterpret_cast<const char*>(row);
  constexpr size_t kRowBytes = static_cast<size_t>(kTransformedDim) * sizeof(int16_t);
  for (size_t off = 0; off < kRowBytes; off += 128) {
    __builtin_prefetch(p + off, 0, 3);
  }
#else
  (void)row;
#endif
}

void RefreshBoth(const Network& net, const Position& pos, Accumulator& acc) {
  const BonaList list = BuildBonaList(pos);
  net.Refresh(acc, kBlack, list, PerspectiveKing(pos, kBlack));
  net.Refresh(acc, kWhite, list, PerspectiveKing(pos, kWhite));
}

// Applies one move's delta from `src` directly into `dst` using single-pass
// fused SIMD kernels wherever possible (avoiding both a 1KB copy and multiple
// read-modify-write passes). `pos` is the position after, read only when a
// king moved and a half must be rebuilt.
void ApplyDeltaFrom(const Network& net,
                    Accumulator& dst,
                    const Accumulator& src,
                    const Position::Undo& undo,
                    const Position& pos) {
  const FeatureDelta delta = ComputeDelta(undo);
  for (int c = 0; c < kColorNb; ++c) {
    const Color perspective = static_cast<Color>(c);
    const Square king = PerspectiveKing(pos, perspective);
    if (delta.king_moved == c) {
      net.Refresh(dst, perspective, BuildBonaList(pos), king);
      continue;
    }
    int16_t* dst_half = dst.half[perspective].data();
    const int16_t* src_half = src.half[perspective].data();
    if (delta.removed_size == 1 && delta.added_size == 1) {
      const int16_t* sub0 =
          net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[0])));
      const int16_t* add0 = net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[0])));
      UpdateSubAdd(dst_half, src_half, sub0, add0, kTransformedDim);
    } else if (delta.removed_size == 2 && delta.added_size == 2) {
      const int16_t* sub0 =
          net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[0])));
      const int16_t* sub1 =
          net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[1])));
      const int16_t* add0 = net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[0])));
      const int16_t* add1 = net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[1])));
      UpdateSub2Add2(dst_half, src_half, sub0, sub1, add0, add1, kTransformedDim);
    } else {
      dst.half[perspective] = src.half[perspective];
      for (int i = 0; i < delta.removed_size; ++i) {
        SubRow(dst_half, net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[i]))),
               kTransformedDim);
      }
      for (int i = 0; i < delta.added_size; ++i) {
        AddRow(dst_half, net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[i]))),
               kTransformedDim);
      }
    }
  }
}

// Strip the side-to-move bit from a Zobrist key. Both perspectives sit inside
// Accumulator, so a null move does not change the accumulator and must not
// invalidate or overwrite the parent's cache slot.
uint64_t AccKey(uint64_t key, Color side) {
  return side == kWhite ? (key ^ zobrist::Keys().side) : key;
}

// The side-invariant key of the position `index` moves into the game.
uint64_t KeyAt(const Position& pos, int index, int depth) {
  if (index == depth) return AccKey(pos.Key(), pos.SideToMove());
  const Position::Undo& u = pos.UndoAt(index);
  return AccKey(u.key, ColorOf(u.moved));
}

// Where to start replaying from, or -1 for "rebuild".
int FindChainStart(const Position& pos, const Cache& cache, int depth) {
  int start = -1;
  for (int j = depth - 1; j >= 0 && depth - j <= kMaxChain; --j) {
    const Position::Undo& u = pos.UndoAt(j);
    if (cache.entries[j].valid && cache.entries[j].key == AccKey(u.key, ColorOf(u.moved))) {
      start = j;
      break;
    }
  }
  if (start < 0) return -1;

  // A king move rebuilds a whole half, and rebuilding needs the position the
  // king ended up in. Only the last move of a chain ends up in a position we
  // still have, and only when it is the sole link, because otherwise the
  // earlier links would have been computed against the wrong king square.
  for (int i = start; i < depth; ++i) {
    if (TypeOf(pos.UndoAt(i).moved) == kKing) return start == depth - 1 ? start : -1;
  }
  return start;
}

}  // namespace

bool Load(const std::string& path, std::string& error) {
  Unload();

  std::ifstream file(path, std::ios::binary);
  if (!file) {
    error = "cannot open " + path;
    return false;
  }
  if (!TheNetwork().ReadFrom(file, error)) {
    error = path + ": " + error;
    return false;
  }
  ThePath() = path;
  return true;
}

void Unload() {
  TheNetwork().Clear();
  ThePath().clear();
  ++TheGeneration();
}

Network& InstallNetwork() {
  Unload();
  Network& network = TheNetwork();
  network.Parameters();  // allocates if needed and marks it loaded
  return network;
}

bool IsLoaded() {
  return TheNetwork().Loaded();
}

const std::string& LoadedPath() {
  return ThePath();
}

void ClearCache() {
  ThreadCache().entries.clear();
}

int Evaluate(const Position& pos) {
  const Network& net = TheNetwork();
  Cache& cache = ThreadCache();
  const int depth = pos.UndoableMoves();
  if (static_cast<int>(cache.entries.size()) <= depth) {
    cache.entries.resize(static_cast<size_t>(depth) + 1);
  }
  const uint64_t cur_key = AccKey(pos.Key(), pos.SideToMove());
  if (!(cache.entries[depth].valid && cache.entries[depth].key == cur_key)) {
    const int start = FindChainStart(pos, cache, depth);
    if (start < 0) {
      RefreshBoth(net, pos, cache.entries[depth].acc);
      cache.entries[depth].key = cur_key;
      cache.entries[depth].valid = true;
    } else {
      for (int i = start; i < depth; ++i) {
        ApplyDeltaFrom(net, cache.entries[i + 1].acc, cache.entries[i].acc, pos.UndoAt(i), pos);
        cache.entries[i + 1].key = KeyAt(pos, i + 1, depth);
        cache.entries[i + 1].valid = true;
      }
    }
  }

  return net.Propagate(cache.entries[depth].acc, pos.SideToMove());
}

void EvalState::Reset(const Position& root) {
  root_undo_depth_ = root.UndoableMoves();
  computed_[0] = 0;
  if (!finny_) finny_ = std::make_unique<FinnyTable>();
  const uint32_t gen = TheGeneration();
  if (net_generation_ != gen) {
    for (auto& per_color : *finny_) {
      for (FinnyEntry& entry : per_color) entry.valid = false;
    }
    net_generation_ = gen;
  }
}

void EvalState::RefreshHalfWithFinny(const Network& net,
                                     Accumulator& acc,
                                     Color perspective,
                                     const Position& pos) {
  static_assert(kPieceNb <= 256, "Piece enum must fit in uint8_t for compact FinnyEntry");
  const Square king = PerspectiveKing(pos, perspective);
  FinnyEntry& fe = (*finny_)[perspective][king];
  const Bitboard cur_occ = AndNot(pos.Occupied(), pos.Pieces(kKing));

  if (!fe.valid) {
    net.Refresh(acc, perspective, BuildBonaList(pos), king);
    fe.acc = acc.half[perspective];
    fe.occ = cur_occ;
    fe.board.fill(static_cast<uint8_t>(kNoPiece));
    Bitboard b = cur_occ;
    while (b.Any()) {
      const Square sq = b.PopLsb();
      fe.board[sq] = static_cast<uint8_t>(pos.PieceOn(sq));
    }
    for (int c = 0; c < kColorNb; ++c) {
      for (size_t h = 0; h < kHandTypes.size(); ++h) {
        fe.hand[c][h] = static_cast<uint8_t>(pos.HandCount(static_cast<Color>(c), kHandTypes[h]));
      }
    }
    fe.valid = true;
    return;
  }

  const int16_t* removed[64];
  const int16_t* added[64];
  int rem_n = 0;
  int add_n = 0;

  // Scan only squares occupied before or now (excluding kings), skipping empty
  // squares in O(1) via bitboard iteration.
  Bitboard scan = cur_occ | fe.occ;
  while (scan.Any()) {
    const Square sq = scan.PopLsb();
    const Piece raw = pos.PieceOn(sq);
    const uint8_t cur =
        (raw != kNoPiece && TypeOf(raw) != kKing) ? static_cast<uint8_t>(raw) : uint8_t{kNoPiece};
    const uint8_t prev = fe.board[sq];
    if (cur == prev) continue;
    if (prev != kNoPiece && rem_n < 64) {
      const Piece p = static_cast<Piece>(prev);
      removed[rem_n++] = net.FeatureRow(
          FeatureIndex(king, Orient(perspective, BoardBona(ColorOf(p), TypeOf(p), sq))));
    }
    if (cur != kNoPiece && add_n < 64) {
      const Piece p = static_cast<Piece>(cur);
      added[add_n++] = net.FeatureRow(
          FeatureIndex(king, Orient(perspective, BoardBona(ColorOf(p), TypeOf(p), sq))));
    }
    fe.board[sq] = cur;
  }
  fe.occ = cur_occ;

  for (int c = 0; c < kColorNb; ++c) {
    const Color color = static_cast<Color>(c);
    for (size_t h = 0; h < kHandTypes.size(); ++h) {
      const PieceType pt = kHandTypes[h];
      const int cur_cnt = pos.HandCount(color, pt);
      const int prev_cnt = fe.hand[c][h];
      if (cur_cnt == prev_cnt) continue;
      for (int i = cur_cnt; i < prev_cnt && rem_n < 64; ++i) {
        removed[rem_n++] =
            net.FeatureRow(FeatureIndex(king, Orient(perspective, HandBona(color, pt, i))));
      }
      for (int i = prev_cnt; i < cur_cnt && add_n < 64; ++i) {
        added[add_n++] =
            net.FeatureRow(FeatureIndex(king, Orient(perspective, HandBona(color, pt, i))));
      }
      fe.hand[c][h] = static_cast<uint8_t>(cur_cnt);
    }
  }

  if (rem_n + add_n == 0) {
    acc.half[perspective] = fe.acc;
    return;
  }
  if (rem_n + add_n >= 32) {
    net.Refresh(acc, perspective, BuildBonaList(pos), king);
    fe.acc = acc.half[perspective];
    return;
  }

  UpdateMultiRows(acc.half[perspective].data(), fe.acc.data(), removed, rem_n, added, add_n,
                  kTransformedDim);
}

int EvalState::Evaluate(const Position& pos) {
  const int depth = pos.UndoableMoves();
  const int idx = depth - root_undo_depth_;
  if (idx < 0 || idx >= kMaxSlots) return nnue::Evaluate(pos);

  const Network& net = TheNetwork();
  if (!computed_[static_cast<size_t>(idx)]) {
    int start = -1;
    for (int j = idx - 1; j >= 0 && idx - j <= kMaxChain; --j) {
      if (computed_[static_cast<size_t>(j)]) {
        start = j;
        break;
      }
    }
    if (start >= 0) {
      for (int k = start; k < idx; ++k) {
        if (TypeOf(pos.UndoAt(root_undo_depth_ + k).moved) == kKing) {
          start = (start == idx - 1) ? start : -1;
          break;
        }
      }
    }

    if (start < 0) {
      RefreshHalfWithFinny(net, accs_[static_cast<size_t>(idx)], kBlack, pos);
      RefreshHalfWithFinny(net, accs_[static_cast<size_t>(idx)], kWhite, pos);
      computed_[static_cast<size_t>(idx)] = 1;
    } else {
      const Square bking = PerspectiveKing(pos, kBlack);
      const Square wking = PerspectiveKing(pos, kWhite);
      for (int k = start; k < idx; ++k) {
        const Position::Undo& undo = pos.UndoAt(root_undo_depth_ + k);
        const FeatureDelta delta = ComputeDelta(undo);
        Accumulator& dst = accs_[static_cast<size_t>(k + 1)];
        const Accumulator& src = accs_[static_cast<size_t>(k)];

        // Fast path (no king moved): prefetch white's feature rows before
        // updating black's half so 64 MiB ft_weight latencies overlap.
        if (delta.king_moved == kColorNb && delta.removed_size == 1 && delta.added_size == 1) {
          const BonaPiece rem0 = delta.removed[0];
          const BonaPiece add0 = delta.added[0];
          const int16_t* b_sub0 = net.FeatureRow(FeatureIndex(bking, rem0));
          const int16_t* b_add0 = net.FeatureRow(FeatureIndex(bking, add0));
          const int16_t* w_sub0 = net.FeatureRow(FeatureIndex(wking, InvertBona(rem0)));
          const int16_t* w_add0 = net.FeatureRow(FeatureIndex(wking, InvertBona(add0)));
          PrefetchFeatureRow(w_sub0);
          PrefetchFeatureRow(w_add0);
          UpdateSubAdd(dst.half[kBlack].data(), src.half[kBlack].data(), b_sub0, b_add0,
                       kTransformedDim);
          UpdateSubAdd(dst.half[kWhite].data(), src.half[kWhite].data(), w_sub0, w_add0,
                       kTransformedDim);
          computed_[static_cast<size_t>(k + 1)] = 1;
          continue;
        }
        if (delta.king_moved == kColorNb && delta.removed_size == 2 && delta.added_size == 2) {
          const BonaPiece rem0 = delta.removed[0];
          const BonaPiece rem1 = delta.removed[1];
          const BonaPiece add0 = delta.added[0];
          const BonaPiece add1 = delta.added[1];
          const int16_t* b_sub0 = net.FeatureRow(FeatureIndex(bking, rem0));
          const int16_t* b_sub1 = net.FeatureRow(FeatureIndex(bking, rem1));
          const int16_t* b_add0 = net.FeatureRow(FeatureIndex(bking, add0));
          const int16_t* b_add1 = net.FeatureRow(FeatureIndex(bking, add1));
          const int16_t* w_sub0 = net.FeatureRow(FeatureIndex(wking, InvertBona(rem0)));
          const int16_t* w_sub1 = net.FeatureRow(FeatureIndex(wking, InvertBona(rem1)));
          const int16_t* w_add0 = net.FeatureRow(FeatureIndex(wking, InvertBona(add0)));
          const int16_t* w_add1 = net.FeatureRow(FeatureIndex(wking, InvertBona(add1)));
          PrefetchFeatureRow(w_sub0);
          PrefetchFeatureRow(w_sub1);
          PrefetchFeatureRow(w_add0);
          PrefetchFeatureRow(w_add1);
          UpdateSub2Add2(dst.half[kBlack].data(), src.half[kBlack].data(), b_sub0, b_sub1, b_add0,
                         b_add1, kTransformedDim);
          UpdateSub2Add2(dst.half[kWhite].data(), src.half[kWhite].data(), w_sub0, w_sub1, w_add0,
                         w_add1, kTransformedDim);
          computed_[static_cast<size_t>(k + 1)] = 1;
          continue;
        }

        for (int c = 0; c < kColorNb; ++c) {
          const Color perspective = static_cast<Color>(c);
          if (delta.king_moved == c) {
            RefreshHalfWithFinny(net, dst, perspective, pos);
            continue;
          }
          const Square king = perspective == kBlack ? bking : wking;
          int16_t* dst_half = dst.half[perspective].data();
          const int16_t* src_half = src.half[perspective].data();
          if (delta.removed_size == 1 && delta.added_size == 1) {
            const int16_t* sub0 =
                net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[0])));
            const int16_t* add0 =
                net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[0])));
            UpdateSubAdd(dst_half, src_half, sub0, add0, kTransformedDim);
          } else if (delta.removed_size == 2 && delta.added_size == 2) {
            const int16_t* sub0 =
                net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[0])));
            const int16_t* sub1 =
                net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[1])));
            const int16_t* add0 =
                net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[0])));
            const int16_t* add1 =
                net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[1])));
            UpdateSub2Add2(dst_half, src_half, sub0, sub1, add0, add1, kTransformedDim);
          } else {
            dst.half[perspective] = src.half[perspective];
            for (int i = 0; i < delta.removed_size; ++i) {
              SubRow(dst_half,
                     net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.removed[i]))),
                     kTransformedDim);
            }
            for (int i = 0; i < delta.added_size; ++i) {
              AddRow(dst_half,
                     net.FeatureRow(FeatureIndex(king, Orient(perspective, delta.added[i]))),
                     kTransformedDim);
            }
          }
        }
        computed_[static_cast<size_t>(k + 1)] = 1;
      }
    }
  }

  return net.Propagate(accs_[static_cast<size_t>(idx)], pos.SideToMove());
}

}  // namespace luna::nnue
