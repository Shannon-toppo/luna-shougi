#include "search/tt.hpp"

#include <algorithm>

#include "search/eval.hpp"

namespace luna {
namespace {

// Anything this large is a mate score rather than a material count: the most
// material one side can ever hold is well under 25000.
constexpr int kMateScoreFloor = eval::kMate - 1000;

// Mate scores are stored as "distance from this node" so the entry stays
// correct when the same position turns up at a different ply.
int16_t ToStorage(int value, int ply) {
  if (value >= kMateScoreFloor) return static_cast<int16_t>(value + ply);
  if (value <= -kMateScoreFloor) return static_cast<int16_t>(value - ply);
  return static_cast<int16_t>(value);
}

int FromStorage(int value, int ply) {
  if (value >= kMateScoreFloor) return value - ply;
  if (value <= -kMateScoreFloor) return value + ply;
  return value;
}

uint64_t Pack(uint16_t tag, uint16_t move, int16_t value, uint8_t depth, uint8_t gen_bound) {
  return (static_cast<uint64_t>(tag) << 48) | (static_cast<uint64_t>(move) << 32) |
         (static_cast<uint64_t>(static_cast<uint16_t>(value)) << 16) |
         (static_cast<uint64_t>(depth) << 8) | gen_bound;
}

// Every access is relaxed. The table is a cache of results that can each be
// recomputed, so a thread reading a slightly stale word costs at most the
// search it saved; there is nothing here that another thread's write has to
// happen-before.
constexpr std::memory_order kOrder = std::memory_order_relaxed;

}  // namespace

void TranspositionTable::Resize(size_t mb) {
  mb = std::clamp<size_t>(mb, 1, kMaxSizeMb);

  size_t total_entries = (mb * 1024 * 1024) / sizeof(uint64_t);
  size_t cluster_count = std::max<size_t>(1, total_entries / kClusterSize);
  size_t power_of_two = 1;
  while (power_of_two * 2 <= cluster_count) power_of_two *= 2;
  cluster_count = power_of_two;

  clusters_ = std::vector<Cluster>(cluster_count);
  mask_ = cluster_count - 1;
  generation_ = 0;
  clear_gen_ = 0;
  Clear();
}

void TranspositionTable::Clear() {
  for (Cluster& cluster : clusters_) {
    for (std::atomic<uint64_t>& entry : cluster.entries) entry.store(0, kOrder);
  }
  generation_ = 0;
  clear_gen_ = 0;
}

void TranspositionTable::Reset() {
  if (generation_ >= static_cast<uint8_t>(256 - kGenerationStep)) {
    Clear();
    return;
  }
  generation_ = static_cast<uint8_t>(generation_ + kGenerationStep);
  clear_gen_ = generation_;
}

void TranspositionTable::NewSearch() {
  if (clear_gen_ != 0 && generation_ >= static_cast<uint8_t>(256 - kGenerationStep)) {
    Clear();
    return;
  }
  generation_ = static_cast<uint8_t>(generation_ + kGenerationStep);
}

bool TranspositionTable::Probe(uint64_t key, int ply, TtProbe& out) const {
  const Cluster& cluster = clusters_[key & mask_];
  const uint16_t tag = TagFor(key);

  for (size_t i = 0; i < kClusterSize; ++i) {
    const uint64_t entry = cluster.entries[i].load(kOrder);
    if (BoundOf(entry) != Bound::kNone && GenerationOf(entry) >= clear_gen_ &&
        TagOf(entry) == tag) {
      out.value = FromStorage(ValueOf(entry), ply);
      out.depth = DepthOf(entry);
      out.move = Move::FromRaw(MoveOf(entry));
      out.bound = BoundOf(entry);
      return true;
    }
  }
  return false;
}

void TranspositionTable::Store(uint64_t key, int ply, int depth, int value, Bound bound,
                               Move move) {
  Cluster& cluster = clusters_[key & mask_];
  const uint16_t tag = TagFor(key);
  const int clamped_depth = std::clamp(depth, 0, 255);

  size_t replace_idx = 0;
  int replace_score = 1 << 30;
  uint64_t replace_entry = 0;
  bool found_empty = false;

  for (size_t i = 0; i < kClusterSize; ++i) {
    const uint64_t entry = cluster.entries[i].load(kOrder);
    const bool valid = BoundOf(entry) != Bound::kNone && GenerationOf(entry) >= clear_gen_;

    if (valid && TagOf(entry) == tag) {
      // Refresh our own entry; preserve the previous best move if this cutoff
      // did not establish a new one.
      if (move.IsNone()) move = Move::FromRaw(MoveOf(entry));
      // Avoid overwriting a deeper exact/bound result from the same search with
      // a much shallower quiescence entry unless the new depth is at least as
      // deep or the previous entry is from an earlier search.
      if (GenerationOf(entry) == generation_ && clamped_depth < static_cast<int>(DepthOf(entry)) &&
          bound != Bound::kExact) {
        return;
      }
      cluster.entries[i].store(
          Pack(tag, move.Raw(), ToStorage(value, ply), static_cast<uint8_t>(clamped_depth),
               static_cast<uint8_t>(generation_ | static_cast<uint8_t>(bound))),
          kOrder);
      return;
    }

    if (!valid && !found_empty) {
      replace_idx = i;
      replace_entry = entry;
      found_empty = true;
      continue;
    }

    if (!found_empty) {
      // Prefer evicting entries from earlier searches over the current search,
      // and among those with the same recency, evict the shallowest entry.
      const bool stale = GenerationOf(entry) != generation_;
      const int score = static_cast<int>(DepthOf(entry)) + (stale ? 0 : 1024);
      if (score < replace_score) {
        replace_score = score;
        replace_idx = i;
        replace_entry = entry;
      }
    }
  }

  if (!found_empty && GenerationOf(replace_entry) == generation_ &&
      clamped_depth < static_cast<int>(DepthOf(replace_entry))) {
    return;
  }

  cluster.entries[replace_idx].store(
      Pack(tag, move.Raw(), ToStorage(value, ply), static_cast<uint8_t>(clamped_depth),
           static_cast<uint8_t>(generation_ | static_cast<uint8_t>(bound))),
      kOrder);
}

int TranspositionTable::HashFull() const {
  const size_t sample = std::min<size_t>(1000, EntryCount());
  if (sample == 0) return 0;

  size_t used = 0;
  for (size_t i = 0; i < sample; ++i) {
    const uint64_t entry = clusters_[i / kClusterSize].entries[i % kClusterSize].load(kOrder);
    if (BoundOf(entry) != Bound::kNone && GenerationOf(entry) == generation_) ++used;
  }
  return static_cast<int>(used * 1000 / sample);
}

}  // namespace luna
