# NNUE 向け探索強化と枝刈りチューニング (+213.6 Elo)

2026年12月18日。基準ネット `nets/gen14-s6250-g1.nnue`（手書き評価比・時間制累計約 +352 Elo）に対し、手書き評価時代のまま残っていた探索側の枝刈りマージン・バグ・オーダリングを段階的に刷新し、すべての変更を同一ネット・同一時間管理（`timeman.cpp` 無変更）・時間制 200ms/手（400 局・8 並列）で増分検証した記録。

結論から書くと、**3 段階（S1〜S3）がすべて LOS 99% 超で勝ち越し、変更前ベースライン（コミット `8078f01`）に対して +213.6 ± 39.9 Elo (302-83-15, 勝率 77.4%, LOS 100.0%) の大幅強化を達成した**。さらに `bench 10` の所要時間は **1.84x 高速化（ノード数 -41.9%）**、`luna-datagen`（`--depth 8`）のスループットも **約 2.7 倍** へ向上している。なお 4 段階目（S4: Singular Extensions + ProbCut）は `-6.1 ± 32.4 Elo` となったため規律に従いリバートした。

---

## 1. 段階別変更内容

### Step S1: 基盤バグ修正 ＋ TT 補正評価 ＋ NNUE 向け RFP / Razoring / NMP / FP (`src/search/search.cpp`)
1. **基盤バグ修正**:
   - `Bound::kUpper`（fail-low）時の TT 保存で `Move::None()` を渡すよう修正（既存の優良な TT move の上書きと IIR 阻害を防止）。
   - `AlphaBeta` の TT カットオフに `!pv_node` 条件を追加（PV・千日手経路の保全）。
   - `!in_check` なら PV ノードでも生の静的評価を `stack_[ply].static_eval` に保存し、`improving` を `ply - 2` → `ply - 4` フォールバック付きで正常化。
   - `ScoreTacticals` / `ScoreMoves` の成り加点を `PromotionGain * 16` へ統一（`CaptureValue * 16` と同スケール化）。
2. **TT 補正評価**:
   - `AlphaBeta` および `Quiescence` の `stand_pat` で、TT ヒット時に `probe.bound` に従って `eval` を精緻化（詰みスコア除外）。
3. **NNUE 向けマージン・式への刷新**（歩 = 90 スケール）:
   - **RFP**: `depth <= 7`, `margin = 100 * depth - (improving ? 40 : 0)`（旧 `depth <= 6, 190 * depth - 50`）。
   - **Razoring**: `depth <= 2 && eval + 240 * depth <= alpha` で `Quiescence` 検証カットを追加。
   - **NMP**: `R = 3 + depth / 3 + min((eval - beta) / 200, 3)`（旧 `2 + depth / 6`）。
   - **Futility Pruning**: `improving` 時は `100 + 110 * depth`、非 `improving` 時は `70 + 90 * depth`（旧 `180 * depth`）。

### Step S2: `see.cpp` バグ修正 ＋ ビットボード `GivesCheck` ＋ Good/Bad Tactical 分離 ＋ Quiet SEE 枝刈り
1. **`src/search/see.cpp` 非ゼロ閾値バグ修正と高速化**:
   - `See()` 内にあった `threshold == 0` 専用の早期打ち切り（`max(-gain[d-1], gain[d]) < 0`）を削除し、負の閾値を含む複数応酬で正確な minimax swap score を返すよう修正。
   - `SeeGe(pos, m, threshold)` を配列・巻き戻しなしの直接 `swap`/`res` ループで実装し、全閾値で `See(pos, m) >= threshold` と数学的に完全一致させた。
2. **高速 `Position::GivesCheck(Move m)` (`src/core/bitboard.hpp`, `src/core/position.{hpp,cpp}`)**:
   - 128-bit ビットボードと `DirectionBetween` / `bb::LanceRay` を使い、駒打ちの直接王手・盤上移動（成り含む）の直接王手・飛/龍/角/馬/香による空き王手をゼロアロケーションで判定。
3. **MovePicker の Good/Bad Tactical 分離 ＋ Quiet SEE ＋ 王手保護 (`src/search/search.cpp`)**:
   - `kStageTacticals` を `kStageGoodTacticals`（`SeeGe(pos, m, 0)`）と `kStageBadTacticals`（`kStageQuiets` の後、`skip_quiets` 時も通過）に分離。
   - `prune_ok && best > -kInfinite && !gives_check` の下で、駒打ちを含むタダ捨て静手を `depth <= 6 && !SeeGe(pos, m, -50 * depth * depth)` で枝刈り（歩の叩き `-190` は `depth >= 2` で保持）。
   - FP / LMP / Quiet SEE / Tactical SEE から王手手を保護し、LMR でも `gives_check` は `-1` 緩和。

### Step S3: Continuation History ＋ Capture History ＋ `cut_node` LMR 強化 ＋ History Leaf Pruning (`src/search/search.cpp`)
1. **Continuation History（1-ply Countermove & 2-ply Follow-up）**:
   - 先後視点正規化（`RelSq`）＋金と同一の動きをする成駒 4 種（と・成香・成桂・成銀）を `kGold` スロットへ統合した 10 駒種構成（`[2][10][81][10][81]` = **2.50 MiB/worker**）。
   - `cont_gen_` 世代タグにより `NewGame()` / `NewPosition()`（`datagen --label`）でのクリアを O(1) 化。
2. **Capture History**:
   - `[color][mover_pt][to][victim_raw_pt]`（**42.7 KiB/worker**）を `TacticalScore`（`+ cap_hist / 2`）と beta-cutoff 更新（先行失敗手へのマイナス更新含む）へ統合。
3. **`cut_node` 追跡と LMR 強化・History Leaf Pruning**:
   - `AlphaBeta` に `bool cut_node` を導入し、LMR 開始条件を `depth >= 2 && move_index >= 1 + (pv_node ? 1 : 0)` へ緩和。
   - 調整因子: `pv_node` (-1), `cut_node` (+1), `!improving` (+1), `tt_capture` (+1), `killer/countermove` (-1), `gives_check` (-1), 3 テーブル合算履歴 `clamp(hist / 12288, -2, 2)`。
   - 低深さ（`depth <= 2`）で非王手・非 killer/counter の極端に低い合算履歴（`< -4096 * depth`）を枝刈りする History Leaf Pruning を追加。

### Step S4 (不採用・リバート): Singular Extensions + Multi-Cut + Negative Extension + ProbCut
- `depth >= 7` での Singular Extensions（`singular_margin = 2 * depth`、Double Extension、Multi-Cut、Negative Extension）および `depth >= 5` での ProbCut（`margin = 200`）を実装して検証したが、時間制 200ms/手で `-6.1 ± 32.4 Elo`（LOS 35.6%）となりリバートした。

---

## 2. 測定結果

全対局で `build-avx512/luna-shougi.exe`（GCC 16.1 + Ninja, Release, LTO, `avx512vnni`）および `nets/gen14-s6250-g1.nnue` を使用。時間管理（`timeman.cpp`）は一切変更していない。

### 2.1 対局測定 (`luna-match`, 200ms/手・400 局・seed 1・8 並列)

| 対戦カード | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 | 判定 |
|---|---|---:|---:|---:|---:|---|
| **`S1` vs `base (8078f01)`** | **230 - 127 - 43** | **62.9%** | **+91.5 ± 33.3** | **100.0%** | 17m53s | **採用** |
| **`S2` vs `S1`** | **241 - 130 - 29** | **63.9%** | **+99.0 ± 34.2** | **100.0%** | 16m53s | **採用** |
| **`S3` vs `S2`** | **204 - 159 - 37** | **55.6%** | **+39.3 ± 32.7** | **99.1%** | 18m38s | **採用** |
| `S4` vs `S3` | 177 - 184 - 39 | 49.1% | -6.1 ± 32.4 | 35.6% | 18m14s | 不採用 (リバート) |
| **`final (S3)` vs `base (8078f01)`** | **302 - 83 - 15** | **77.4%** | **+213.6 ± 39.9** | **100.0%** | **16m22s** | **確定** |

### 2.2 探索ベンチマーク・データ生成スループット (`build-avx512`, `gen14-s6250-g1.nnue`)

| 指標 | `base (8078f01)` | `final (S3)` | 変化 |
|---|---|---|---|
| `bench 10` (1T) | 633,183 nodes / 232 ms (2.73M nps) | **367,595 nodes / 126 ms (2.92M nps)** | ノード **-41.9%** / 時間 **1.84x** / NPS **+6.9%** |
| `luna-datagen` (`depth 8`, `--hash 2`, 24 局, 12T) | 14.95s / 3,156 pos (211 pos/s) *(gen12 ネット)* | **7.15s / 4,120 pos (576 pos/s)** | スループット **2.73x** |

---

## 3. 検証・品質確認

- **ユニットテスト (`ctest`, `build-avx512`)**: **179/179 全合格**（追加した `GivesCheck` 全合法手網羅検証・`See`/`SeeGe` 非ゼロ閾値 multi-swap 検証を含む）。
- **ビルド確認**: `build-avx512`（AVX-512 VNNI）および `build-gcc`（AVX2）ともに警告ゼロで全ターゲット（`luna-shougi`, `luna-match`, `luna-datagen`）ビルド通過。
- **NNUE 一致検証 (`training.verify`)**: `nets/gen14-s6250-g1.nnue`・`data/gen14.sfen` 先頭 300 局面で **300/300 完全一致**。
- **ソース文字チェック (`tools/check_source_chars.py`)**: エラーなし。

---

## 4. 次の一手

1. **強化済みエンジンで `gen15`（`--depth 8`, 教師 `nets/gen14-s6250-g1.nnue`, `--seed-base 1400000`〜）を生成**:
   - 探索自体が **+213.6 Elo** 強化されたうえ、`depth 8` 生成速度も **約 2.7 倍** になっているため、クラスタ用バイナリ（`bin/linux/luna-datagen` と `bin/windows/luna-datagen.exe`）を本コミットで更新して `gen15` を回せば、短時間（推定 5〜6 時間前後）でより高品質な教師データが得られる。
2. **時間管理（`src/search/timeman.cpp`）と持ち時間最適化**:
   - 固定 `movetime`・秒読み時の 60% 打切り見直しや強制手（1 手局面）の早期返却は、別途 `tests/test_timeman.cpp` とあわせて検討対象とする。
3. **さらなる探索強化候補**:
   - Correction History（NNUE 静的評価の誤差補正）、`Singular Extensions` のマージン・深さ条件の再チューニング（より長い持ち時間や `ProbCut` 単体との切り分け検証）。
