# `gen18` 基準・探索強化と再チューニング記録

2026年12月21日。評価関数が前回探索強化時点 (`a6df3f7` / `gen14`) から **+426.6 Elo** 強くなった最新最強ネット **`nets/gen18-mix5gen-cos-ema-s23730-g1.nnue`** を固定し、探索側 (`src/search/search.cpp`) の新手法導入とパラメータ再チューニングを段階的に増分検証した記録。全対局で `build-avx512/luna-shougi.exe`（GCC 16.1 + Ninja, Release, LTO, `avx512vnni`）および同一の時間管理 (`timeman.cpp` 無変更) を使用。

---

## 1. 採用された変更

### Step T1: 4 系統 Correction History ＋ 基盤修正 ＋ Aspiration Window / NMP 改善 (**採用: +84.1 Elo**, コミット `5fa50d5`)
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

### Step T7: Singular Extensions ＋ Multi-Cut ＋ Negative Extension (**採用: 800 局 +26.5 Elo**, LOS 98.8%)
- T1 の上に単体導入。`!in_check && ply > 0 && m == tt_move && excluded.IsNone() && depth >= 8` かつ `tt_hit && !IsMateScore(probe.value) && (kLower || kExact) && probe.depth >= depth - 3` のとき、TT 最善手を除外した浅い探索で優位性を検証する：
  - `singular_beta = clamp(probe.value - 4 * depth, -kMateInMaxPly + 1, kMateInMaxPly - 1)`、`singular_depth = (depth - 1) / 2`
  - `excluded` 探索中は TT probe/store、IIR、RFP/Razoring/NMP、CorrHist 更新、千日手/詰み距離枝刈りを無効化し、合法手なしなら `alpha` を返す（`node.static_eval`・`node.killers`・`pv_length_[ply]` を退避・復元）。
  - `singular_score < singular_beta` なら `+1` 延長（暴走防止のため `depth < kMaxDepth && ply < 2 * root_depth_` で上限管理）。
  - `else if (singular_beta >= beta)` なら **Multi-Cut** で即 `return singular_beta;`。
  - `else if (probe.value >= beta)` なら **Negative Extension** (`extension = -1`)。
- 将棋の NNUE スケール（歩 = 90）では `kSingularMarginPerDepth = 2`（depth 8 で 16 cp 差）だと過剰延長で `bench 10` ノードが +60.4% に膨らんだが、`kSingularMinDepth = 8`・`kSingularMarginPerDepth = 4`・Negative Extension の組み合わせによりノード増を +20.7% に抑えつつ、seed 1 / seed 2 の両方で一貫した勝ち越しを得た。

---

## 2. 不採用・リバートした実験ステップ

| ステップ | 内容 | `bench 10` (1T) | 対 T1 結果 (200ms/手) | 判定と考察 |
|---|---|---:|---|---|
| **T2** | RFP / Razoring / FP / LMP / History Pruning / Tactical SEE / NMP の一括タイト化 | `336,721 / 122ms` (`2.76M nps`) | 400局: `178-187-35` (48.9%), `-7.8 ± 32.6` (LOS 31.9%) | **不採用**。`a6df3f7` のハード枝刈りマージンは将棋の戦術的振れ幅に対してすでに十分タイトだった。 |
| **T3** | 1024 固定小数点 LMR ＋ Bad Tactical LMR ＋ `doDeeper`/`doShallower` ＋ 4-ply ContHist ＋ `eval <= alpha` ボーナス | `421,038 / 158ms` (`2.66M nps`) | 400局: `187-181-32` (50.7%), `+5.2 ± 32.8` (LOS 62.3%) | **不採用**。`doDeeper` によるノード +7.9% 膨張が利得を相殺。 |
| **T4** | TT 64B 化 (`raw_eval`＋`tt_pv` 保存・TT ヒット時 NNUE スキップ) ＋ `tt_pv` LMR/RFP ＋ 6 系統 CorrHist ＋ 4-ply ContHist ＋ Bad Tactical LMR | `280,929 / 101ms` (`2.78M nps`) | 400局: `169-199-32` (46.3%), `-26.1 ± 32.8` (LOS 5.9%) | **不採用**。TT ヒット時の `EvalState` スキップが遅延差分更新チェーン（`kMaxChain = 4`）を途切れさせ、TT 容量半減と 6 系統 CorrHist の過学習が重なった。 |
| **T5** | 6 系統 Correction History 単体（T1 に `minor_corr_` 金銀＋成駒、`cont2_corr_` 2-ply を追加、重み計 16 / 512） | `315,255 / 108ms` (`2.92M nps`) | 400局: `160-196-44` (45.5%), `-31.4 ± 32.3` (LOS 2.8%) | **不採用**。ノードは -19.2% 減ったが、金銀＋成駒ビットボードのハッシュ過学習で過剰枝刈りが発生し、T4 悪化の主因も切り分けられた。 |
| **T6** | ProbCut 単体（`depth >= 5`, `probcut_beta = beta + 200 - 40*improving`, `SEE >= max(0, probcut_beta - raw_eval)`, `depth - 4`） | `348,827 / 126ms` (`2.77M nps`) | seed 1 (400局): `201-171-28` (`+26.1 ± 33.0`, LOS 94.0%)<br>seed 2 (400局): `182-182-36` (`+0.0 ± 32.6`, LOS 50.0%)<br>**合算 800局**: `383-353-64` (51.9%), `+13.0 ± 23.1` (LOS 86.6%) | **不採用**。わずかにプラス寄りだが 800 局でも LOS 95% 基準および 95% CI > 0 に届かずリバート。 |

---

## 3. 採用ステップの測定結果 (`luna-match`, 200ms/手・8 並列, `gen18-mix5gen-cos-ema-s23730-g1.nnue`)

| 対戦カード | 局数 / seed | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 | 判定 |
|---|---|---|---:|---:|---:|---:|---|
| **`T1` vs `base (09a078e)`** | 400 / seed 1 | **230 - 135 - 35** | **61.9%** | **+84.1 ± 33.5** | **100.0%** | 17m11s | **採用** |
| `T7` vs `T1` | 400 / seed 1 | 200 - 163 - 37 | 54.6% | +32.2 ± 32.7 | 97.4% | 18m21s | 追加確認へ |
| `T7` vs `T1` | 400 / seed 2 | 192 - 168 - 40 | 53.0% | +20.9 ± 32.4 | 89.7% | 19m05s | 合算判定へ |
| **`T7` vs `T1` (合算)** | **800 / seed 1+2** | **392 - 331 - 77** | **53.8%** | **+26.5 ± 23.0** (`[+3.7, +49.6]`) | **98.8%** | 37m26s | **採用** |
| **`T7 (6f5f269)` vs `base (09a078e)` (累積)** | **400 / seed 1** | **245 - 125 - 30** | **65.0%** | **+107.5 ± 34.3** | **100.0%** | 17m48s | **累積実証** |

### 総合まとめ
- `gen18` 評価関数固定下での探索強化累積: **`+107.5 ± 34.3 Elo`**（`245 - 125 - 30`、勝率 65.0%、LOS 100.0%）。
- T1（4 系統 Correction History ＋ 基盤修正 ＋ Aspiration Window / NMP 改善、`+84.1 Elo`）と T7（Singular Extensions ＋ Multi-Cut ＋ Negative Extension、`+26.5 Elo`）の相乗・加法性が直接対決でもそのまま再現された。
- 手書き初期版からの累計強化幅は NNUE（約 +778 Elo）＋前回探索（`a6df3f7`: +213.6 Elo）＋今回探索（`6f5f269`: +107.5 Elo）で **合計約 +1,099 Elo** に到達。

### `bench 10` (1T, 3 回中央値, `build-avx512`, `gen18-mix5gen-cos-ema-s23730-g1.nnue`)

| ステップ | nodes | time | NPS | 対 `base` 比 |
|---|---:|---:|---:|---|
| `base (09a078e)` | 421,594 | 163 ms | 2.59M nps | 基準 |
| **`T1 (5fa50d5)`** | **390,064** | **139 ms** | **2.81M nps** | ノード -7.5% / 時間 -14.7% |
| **`T7 (T1 + Singular Ext)`** | **470,972** | **176 ms** | **2.68M nps** | ノード +11.7% / 時間 +8.0%（重要変化の深読み延長分） |
