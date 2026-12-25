#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

#include "core/move.hpp"

namespace luna {

// What a stored score says about the true value of the position.
enum class Bound : uint8_t {
  kNone = 0,
  kUpper = 1,  // the search failed low: the true value is at most `value`
  kLower = 2,  // the search failed high: the true value is at least `value`
  kExact = 3,
};

struct TtProbe {
  int value = 0;
  int depth = 0;
  Move move;
  Bound bound = Bound::kNone;
};

// 4-way set-associative transposition table. Each bucket holds four 64-bit
// atomic entries (32 bytes, fitting inside half a cache line) so one cache
// fetch probes four ways and dramatically lowers hash collisions compared to
// direct mapping.
//
// Each 64-bit word is self-contained (lock-free under Lazy SMP):
//
//   bits  0-7   generation in the high 6 bits, Bound in the low 2
//   bits  8-15  depth
//   bits 16-31  value
//   bits 32-47  move
//   bits 48-63  tag, the high 16 bits of the Zobrist key
//
// Callers must still validate probed moves against the position because a
// 16-bit tag can collide once in ~65536 bucket hits.
class TranspositionTable {
 public:
  static constexpr size_t kDefaultSizeMb = 64;
  static constexpr size_t kMaxSizeMb = 4096;
  static constexpr size_t kClusterSize = 4;

  TranspositionTable() { Resize(kDefaultSizeMb); }

  // Rounds the total entry count down to a power of two and clears the table.
  // Not safe while a search is running.
  void Resize(size_t mb);
  void Clear();

  // O(1) logical clear: invalidates all existing entries by advancing the
  // generation floor, falling back to a physical Clear() only once every 63
  // resets when the 6-bit generation wraps.
  void Reset();

  // Ages the table so entries from earlier searches become replaceable.
  void NewSearch();

  // Prefetches the bucket for `key` into L1/L2 cache right after DoMove.
  void Prefetch(uint64_t key) const {
    const void* addr = &clusters_[key & mask_];
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(addr, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(addr), _MM_HINT_T0);
#else
    (void)addr;
#endif
  }

  // `ply` undoes the mate-score encoding applied by Store.
  bool Probe(uint64_t key, int ply, TtProbe& out) const;

  // `value` is relative to `ply`; mate scores are rewritten to be relative to
  // the root before being stored.
  void Store(uint64_t key, int ply, int depth, int value, Bound bound, Move move);

  // Permille of entries holding a result from the current search, sampled over
  // the first 1000 entries. This is what USI "hashfull" wants.
  int HashFull() const;

  size_t EntryCount() const { return clusters_.size() * kClusterSize; }

 private:
  struct alignas(32) Cluster {
    std::atomic<uint64_t> entries[kClusterSize];
  };

  static constexpr uint8_t kBoundMask = 3;
  static constexpr uint8_t kGenerationStep = 4;

  static uint16_t TagOf(uint64_t e) { return static_cast<uint16_t>(e >> 48); }
  static uint16_t MoveOf(uint64_t e) { return static_cast<uint16_t>(e >> 32); }
  static int16_t ValueOf(uint64_t e) { return static_cast<int16_t>(e >> 16); }
  static uint8_t DepthOf(uint64_t e) { return static_cast<uint8_t>(e >> 8); }
  static Bound BoundOf(uint64_t e) { return static_cast<Bound>(e & kBoundMask); }
  static uint8_t GenerationOf(uint64_t e) {
    return static_cast<uint8_t>(static_cast<uint8_t>(e) & ~kBoundMask);
  }

  static uint16_t TagFor(uint64_t key) { return static_cast<uint16_t>(key >> 48); }

  std::vector<Cluster> clusters_;
  size_t mask_ = 0;
  uint8_t generation_ = 0;
  uint8_t clear_gen_ = 0;
};

}  // namespace luna
