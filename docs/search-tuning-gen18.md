# `gen18` 基準・探索強化と再チューニング記録

2026年12月21日。評価関数が前回探索強化時点 (`a6df3f7` / `gen14`) から **+426.6 Elo** 強くなった最新最強ネット **`nets/gen18-mix5gen-cos-ema-s23730-g1.nnue`** を固定し、探索側 (`src/search/search.cpp`) の新手法導入とパラメータ再チューニングを段階的に増分検証した記録。全対局で `build-avx512/luna-shougi.exe`（GCC 16.1 + Ninja, Release, LTO, `avx512vnni`）および同一の時間管理 (`timeman.cpp` 無変更) を使用。

---

## 1. 段階別変更内容

### Step T1: 4 系統 Correction History ＋ 基盤修正 ＋ Aspiration Window / NMP 改善 (**採用: +84.1 Elo**)
1. **将棋特化 4 系統 Correction History (`src/search/search.cpp`)**:
   - `Position::DoMove` / `UndoMove` に一切オーバーヘッドを足さず、評価ノードで既存のビットボード・持ち駒配列から O(1) でハッシュを計算し、NNUE 静的評価の局所的な系統誤差を探索中にオンライン補正する（合計 195 KiB/worker、`NewGame()` で `history_dirty_` 時にのみクリア、`Prepare()` では対局中維持）:
     - `pawn_corr_[2][16384]`（盤上の先後歩ビットボード＋双方玉位置）
     - `hand_corr_[2][16384]`（先後の 7 種持ち駒構成）
     - `major_corr_[2][16384]`（先後の飛龍・角馬ビットボード）
     - `cont_corr_[2][10 * 81]`（直前 1 手の駒種・移動先に対する補正）
   - 補正値: `clamp((4 * pawn + 3 * hand + 3 * major + 2 * cont) / 384, -400, 400)` を `AlphaBeta` および `Quiescence` の `stand_pat` の静的評価に適用（`EvalDump` には生の NNUE 値を記録）。
   - 更新: `!in_check && !Stopped() && !IsMateScore(best)` かつ `best_move` が静手または `Move::None()` であり、`kExact` / `kLower && best > raw_eval` / `kUpper && best < raw_eval` のとき、残差 `clamp(best - raw_eval, -400, 400) * min(depth + 1, 16) / 8` を `ApplyGravity` (`±16384`) で 4 テーブルへ更新。
2. **兄弟枝 killer 汚染の修正**:
   - `AlphaBeta` 内で子ノード探索前に `stack_[ply + 1].killers.fill(Move::None())` を実行し、兄弟枝の killer が別部分木へ残留する不具合を修正。
3. **NMP の TT upper-bound スキップ**:
   - `tt_hit && probe.bound == Bound::kUpper && probe.value < beta && probe.depth >= depth - reduction - 1` のとき、すでに TT が `< beta` を証明しているため無駄な null-move 探索をスキップ。
4. **Aspiration Window 改善**:
   - 初期幅 `delta = 35 -> 20`、拡大式 `delta += delta / 2 + 10` に滑らか化し、fail-low 時に `beta = (alpha + beta) / 2` で上端を引き締めて再探索ノードを削減。

---

## 2. 測定結果 (`luna-match`, 200ms/手・400 局・seed 1・8 並列, `gen18-mix5gen-cos-ema-s23730-g1.nnue`)

| 対戦カード | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 | 判定 |
|---|---|---:|---:|---:|---:|---|
| **`T1` vs `base (09a078e)`** | **230 - 135 - 35** | **61.9%** | **+84.1 ± 33.5** | **100.0%** | **17m11s** | **採用** |

### `bench 10` (1T, 3 回中央値, `build-avx512`, `gen18-mix5gen-cos-ema-s23730-g1.nnue`)

| ステップ | nodes | time | NPS | 対 `base` 比 |
|---|---:|---:|---:|---|
| `base (09a078e)` | 421,594 | 163 ms | 2.59M nps | 基準 |
| **`T1`** | **390,064** | **139 ms** | **2.81M nps** | ノード **-7.5%** / 時間 **-14.7%** |
