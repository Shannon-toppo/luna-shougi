#pragma once

#include <memory>
#include <string>

#include "core/position.hpp"
#include "nnue/network.hpp"

namespace luna::nnue {

// The network the engine plays with, and the accumulator caches that go with
// it.
//
// One network, shared; one accumulator cache per thread, held in thread-local
// storage. The per-thread cache is what makes the Lazy SMP search safe here:
// several threads evaluate at once and none of them touch each other's
// accumulators.
//
// Loading is only safe while no search is running, the same as resizing the
// transposition table. The USI layer enforces that by stopping the search
// before it acts on any "setoption".

// Replaces the network. On failure the previous one is dropped and `error`
// says why.
bool Load(const std::string& path, std::string& error);

// Goes back to the hand-written evaluation.
void Unload();

// Hands back the shared network, empty and marked loaded, for a caller that
// builds one in memory instead of reading a file. The tests use it; so would
// anything that generates a network programmatically.
Network& InstallNetwork();

bool IsLoaded();

// The path the current network came from, empty when none is loaded.
const std::string& LoadedPath();

// False when the position has no king for one of the sides, which HalfKP
// cannot describe. Only contrived positions manage this, but the evaluation
// has to answer for them too.
inline bool CanEvaluate(const Position& pos) {
  return pos.KingSquare(kBlack) != kSquareNone && pos.KingSquare(kWhite) != kSquareNone;
}

// Static evaluation in engine units, from the side to move's point of view.
// Requires IsLoaded() and CanEvaluate(pos).
int Evaluate(const Position& pos);

// Drops this thread's cached accumulators. Not needed for correctness — every
// cached accumulator is checked against the Zobrist key of the position it
// was computed for — but it keeps a long game from holding on to the memory.
void ClearCache();

// Per-worker accumulator stack owned directly by Search::Worker. Avoids TLS
// lookup, vector bounds resizing, and Zobrist key probing on the search hot
// path while supporting lazy incremental updates and zero-cost null moves.
class EvalState {
 public:
  static constexpr int kMaxSlots = 140;

  void Reset(const Position& root);

  // Marks the slot for the position just reached by DoMove as uncomputed.
  // DoNullMove leaves the accumulator unchanged and does not call this.
  void OnDoMove(const Position& pos) {
    const int idx = pos.UndoableMoves() - root_undo_depth_;
    if (idx >= 0 && idx < kMaxSlots) computed_[static_cast<size_t>(idx)] = 0;
  }

  int Evaluate(const Position& pos);

 private:
  // Finny table entry: caches the last computed half-accumulator and compact
  // piece layout for each (perspective, king square), turning king-move
  // refreshes into small incremental updates instead of 38-row rebuilds.
  // Storing board as uint8_t[81] + non-king occupancy Bitboard keeps the full
  // 2x81 table at ~104 KiB (within Apple Silicon's 128 KiB L1D).
  struct alignas(kSimdAlignment) FinnyEntry {
    std::array<int16_t, kTransformedDim> acc;
    Bitboard occ{};
    std::array<uint8_t, kSquareNb> board{};
    std::array<std::array<uint8_t, 7>, kColorNb> hand{};
    bool valid = false;
  };

  using FinnyTable = std::array<std::array<FinnyEntry, kSquareNb>, kColorNb>;

  void RefreshHalfWithFinny(const Network& net,
                            Accumulator& acc,
                            Color perspective,
                            const Position& pos);

  std::array<Accumulator, kMaxSlots> accs_{};
  std::array<uint8_t, kMaxSlots> computed_{};
  std::unique_ptr<FinnyTable> finny_;
  uint32_t net_generation_ = 0;
  int root_undo_depth_ = 0;
};

}  // namespace luna::nnue
