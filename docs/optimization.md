# 最適化・効率化調査レポートと実装計測

コードベース全体を精査し、探索速度（NPS）・探索効率（ノード数削減）・データ生成・NNUE 学習パイプラインのボトルネックと最適化案をまとめた。

## 1. 調査で見つかったボトルネックと改善案

### 1.1 指し手生成・盤面処理（NPS への影響：極大）

1. **`GenerateLegalCaptures` が全駒打ちを含む全疑似合法手を生成して捨てている** (`src/core/movegen.cpp`)
   - 静止探索（`Quiescence`）の毎ノードで呼ばれる `GenerateLegalCaptures` が、最初に `GeneratePseudoLegal` を丸ごと実行し、終盤では数百手になる駒打ちや静かな移動を生成してからフィルタリングで捨てている。
   - **対策**: 盤上の自駒のみを走査し、駒取りと成りのみを直接生成する専用ルーチンに分離する。

2. **全合法手の先行生成・全手 `DoMove/IsKingAttacked/UndoMove` と段階的指し手生成の欠如** (`src/core/movegen.cpp`, `src/search/search.cpp`)
   - 探索ノードの大半は TT ムーブ（1手目）や数手目の駒取りで Beta Cutoff するにもかかわらず、毎回すべての疑似合法手に対して `DoMove` -> `IsKingAttacked` -> `UndoMove` を回してから全手をスコアリングしている。
   - 王手されていない局面では、駒打ちは自玉への王手を開かない（ピンされない）ため、相手玉の頭への歩打ち（打ち歩詰め）以外の合法性検証は不要。ピンされていない盤上駒の移動も王手検証を省略できる。
   - **対策**:
     - ピン駒検出を導入し、非王手時の合法性判定で不要な `DoMove/IsKingAttacked/UndoMove` を省略する。
     - 段階的指し手生成（MovePicker）＋遅延合法性チェック（TT ムーブ -> 駒取り/成り -> キラー -> 静かな手/駒打ち）を導入する。
     - `IsCheckmate` / `IsLegal` を全手生成ではなく早期終了・1手検証にする。

3. **`MoveList` の毎回の 2KB ゼロ初期化** (`src/core/move.hpp`)
   - `std::array<Move, kMaxMoves> moves_{};` の値初期化により、ローカル `MoveList` を構築するたびに 2048 バイトがゼロ埋めされる。`size_ = 0` の初期化のみで十分。

4. **`attacks.cpp` の非インラインテーブル参照と `GenerateDrops` の除算・剰余** (`src/core/attacks.cpp`, `src/core/movegen.cpp`)
   - `StepDirections` / `SlideDirections` / `Neighbor` / `Ray` / `KnightAttacks` が別翻訳単位の関数内 `static const Tables` を経由するため、LTO 無効時はホットループで毎ステップ関数コール＋初期化ガードが発生する。
   - `GenerateDrops` では持ち駒種ごとに 81 マス全走査しつつ毎回 `RelativeRankOf` (`to / 9`) と `ColumnOf` (`to % 9`) を計算している。空マス収集と段範囲限定で削減できる。
   - 長期的には 128-bit ビットボード化（`uint64_t[2]` / `__m128i`）＋ Magic/PEXT 利きテーブル化がさらなる伸び代になる。

### 1.2 NNUE 推論 & アキュムレータ管理（評価コストへの影響：大）

5. **Null Move 時の NNUE アキュムレータキャッシュ破壊・不要な再計算** (`src/core/position.cpp`, `src/nnue/evaluate.cpp`)
   - `DoNullMove` は `history_` に積まず `key_` の手番ビットのみ反転する。一方 `nnue::Evaluate` は `depth = pos.UndoableMoves()` をスロット番号とし `key` の完全一致で照合するため、Null Move 直後にキャッシュミスして親スロットを上書き・再計算してしまう。
   - `Accumulator` は先後両視点を持つため手番変更では不変。キー照合から手番ビットを除外するか、探索ワーカー専有の ply ベーススタックで管理すれば再計算とキャッシュ破壊が消える。

6. **アキュムレータ差分更新の 1パス融合化 & `Refresh` のレジスタブロッキング** (`src/nnue/evaluate.cpp`, `src/nnue/network.cpp`)
   - 現状は 1024B コピー後に `SubRow` 1〜2回、`AddRow` 1〜2回を別パスで回すため、同一アキュムレータに最大 5 回のロード・ストアが発生している。
   - **対策**: `dst = src - sub0 + add0` / `dst = src - sub0 - sub1 + add0 + add1` の 1パス融合 SIMD カーネル化と、`Refresh` のレジスタブロッキング（38特徴をレジスタ上で累積して最後に1回ストア）を行う。
   - 長期的には King-bucketed cache（Finny Table）で玉移動時の再構築も差分更新化できる。

7. **NNUE L1/L2/L3 `Affine` と `Clamp8` の SIMD 最適化（特に Sparse L1 Affine）** (`src/nnue/simd.hpp`, `src/nnue/network.cpp`)
   - `src/nnue/network.hpp` の実測通り、推論時間の主要因は L1 (`512 -> 32`) の密演算。
   - ClippedReLU 後の 512 入力は大半が 0 であり、4バイト（`uint32_t`）単位で非ゼロチャンクを抽出して転置重みと積和する **Sparse L1 Affine** により乗算回数とメモリ帯域を大幅に削減できる。
   - L2/L3 の 4出力同時累積＋一括水平加算、および L1/L2 出力の `Clamp8`（現在 32 要素スカラー処理）の AVX2/NEON SIMD 化、コンパイル時定数次元によるテンプレート展開も有効。

### 1.3 探索・SEE・置換表・マルチスレッド

8. **`SeeGe` に早期終了（Early Exit）がない** (`src/search/see.cpp`)
   - 探索側で使う `SeeGe(pos, m, threshold)` が毎回フル `See`（8方向レイ走査＋桂馬探索＋288B `gain{}` ゼロ埋め）を走らせている。
   - 初手取りの利得と取り返し上限だけで閾値比較が確定するケースを O(1) で早期終了すれば、大半の呼び出しで利き計算を省略できる。

9. **探索ホットパス内の冗長処理とメモリ・スレッド効率** (`src/search/search.cpp`, `src/search/tt.hpp`, `src/search/tt.cpp`)
   - `AlphaBeta` で `!in_check` が確定した状態で `Quiescence` に遷移しているのに、`Quiescence` 冒頭で再度 `pos_.InCheck()`（8方向レイ走査）を呼んでいる。
   - `nodes_.store(local_nodes_, relaxed)` を毎ノード実行している（1024 ノードごとで十分）。
   - `Search::Think` が毎手 `std::thread` を生成・join している（常駐スレッドプール化が望ましい）。
   - TT プリフェッチ欠如、1-way 直接マッピング（4エントリ/キャッシュラインのクラスタ化で衝突率低減）、`Quiescence` での TT 未使用、Aspiration Windows 未導入。

### 1.4 ビルド設定 (`CMakeLists.txt`)

10. **LTO（IPO）とビット操作命令セットの有効化** (`CMakeLists.txt`)
    - 複数翻訳単位にまたがるホット関数群のインライン化に Release ビルドの IPO/LTO が有効。
    - GCC/Clang の x86-64 で `-mbmi -mbmi2 -mpopcnt` を有効にすることでビット操作命令を活用できる。

### 1.5 データ生成 & 学習パイプライン (`src/datagen`, `training/`)

11. **`luna-datagen --label` が毎局面 TT 全体（64MB）をゼロクリアしている** (`src/datagen/datagen.cpp`)
    - `RunLabels` のループ内で毎回 `search.NewGame()` -> `tt_.Clear()` を呼び、全スロットをゼロ埋めしている。世代カウンタによる O(1) 論理クリア（64周に1回だけ物理クリア）で解消できる。

12. **PyTorch 学習ループの同期・データローディング** (`training/train.py`, `training/dataset.py`, `training/quantize.py`, `training/model.py`)
    - `train.py` の毎ステップ `float(loss.detach())` が CUDA ストリームを毎ステップ強制同期している。
    - `dataset.py` の同期読み込み・`to_batch`/`to_device` の二重型変換・pinned memory 未使用・`sample_evenly` の 4096 回ファイル開閉。
    - `quantize.py` の `correct_biases` が `forward()`（重い `accumulate()` 含む）を 5 回重複実行している。
    - `model.py` の `HalfKP.forward` が 256 次元の乗算で視点切替している（インデックス側での切替や `torch.where` が軽量）。

---

## 2. 優先順位別ロードマップ

### フェーズ 1（Quick Wins：低コスト・即効性大）
- `GenerateLegalCaptures` の専用化（駒打ち生成の廃止）
- `MoveList` の `moves_{}` ゼロ初期化削除
- `SeeGe` の早期終了（Early Exit）追加
- `AlphaBeta` -> `Quiescence` の `InCheck()` 二重呼び出し削除 & `nodes_.store` の間引き
- `nnue::Evaluate` の Null Move キャッシュ破壊修正
- `CMakeLists.txt` の Release LTO（IPO）および `-mbmi -mbmi2 -mpopcnt` 有効化 & `attacks` テーブルのインライン化
- `datagen --label` の TT O(1) 論理クリア化
- `train.py` の `float(loss)` 毎ステップ同期削除（＋ `quantize.py` の `correct_biases` 重複計算削減 / `dataset.py` の `sample_evenly` 改善）

### フェーズ 2（中核最適化：エンジン速度・探索効率の大幅向上）
- NNUE アキュムレータの 1パス融合更新 ＋ `Worker` 専有スタック化 ＋ `Refresh` レジスタブロッキング ＋ `Clamp8` SIMD 化 ＋ Sparse L1 Affine（AVX2 / NEON 両対応）
- 非王手時のピン駒判定による合法性チェック省略 ＋ 段階的指し手生成（MovePicker）＋ `IsCheckmate`/`IsLegal` 早期終了
- TT プリフェッチ ＋ 4-way クラスタ化 ＋ 静止探索 TT 対応 ＋ Aspiration Windows

### フェーズ 3（大規模改善：データ生成高速化 Stage 1〜4 で実装済み）
- 128-bit ビットボード化（盤面・指し手生成・直接王手回避・利き・SEE 全般の刷新） -> Stage 4 で実装
- NNUE Finny Table（玉バケットキャッシュ）＋ AVX-512 VNNI カーネル -> Stage 2 で実装
- Move Ordering 強化（History Gravity・Countermove・improving・IIR） -> Stage 3 で実装
- 学習ローダーの GPU 側特徴展開＋バックグラウンドプリフェッチ化（今後の候補）

---

## 3. ベンチマーク結果

計測環境: Windows x86-64 / GCC 16.1.0 + Ninja (`Release`, AVX2) / GPU: NVIDIA GeForce RTX 4070 Ti (PyTorch 2.13.0+cu132)

### 3.1 全体比較（Baseline -> フェーズ 1 -> フェーズ 2）

| 指標 | Baseline (変更前) | フェーズ 1 後 | フェーズ 2 後 | 変化（Baseline 比） |
|---|---|---|---|---|
| 手書き評価 `bench 10` (1T) | 3,933,135 nodes / 2,553 ms (1,540,593 nps) | 3,933,135 nodes / 1,831 ms (2,148,080 nps) | 2,673,289 nodes / 816 ms (3,276,089 nps) | 時間 **3.13x** (-68.0%) / NPS **2.13x** |
| NNUE `gen10-g1` `bench 9` (1T) | 1,685,807 nodes / 1,505 ms (1,120,137 nps) | 1,685,807 nodes / 1,163 ms (1,449,533 nps) | 2,080,728 nodes / 952 ms (2,185,638 nps) | 時間 **1.58x** (-36.7%) / NPS **1.95x** |
| NNUE `gen10-g1` `bench 10` (1T) | 4,673,619 nodes / 4,154 ms (1,125,088 nps) | 4,673,619 nodes / 3,144 ms (1,486,520 nps) | 3,069,714 nodes / 1,307 ms (2,348,671 nps) | 時間 **3.18x** (-68.5%) / NPS **2.09x** |
| NNUE `gen10-g1` `bench 9` (4T) | 5,799,618 nodes / 1,816 ms (3,193,622 nps) | 3,595,246 nodes / 816 ms (4,405,938 nps) | 4,082,927 nodes / 529 ms (7,718,198 nps) | 時間 **3.43x** (-70.9%) / NPS **2.42x** |
| `luna-datagen --label` (300局面, hash 64MB, 1T) | 1,112 ms | 498 ms | 436 ms | 時間 **2.55x** (-60.8%) |
| `training.train` (100 steps, `d6-slice.bin`, CUDA) | 21.3 steps/s | 48.2 steps/s | 51.3 steps/s | 速度 **2.41x** |

### 3.2 フェーズ別の内訳と所見

- **フェーズ 1（Quick Wins）**:
  - 探索ロジックを変更せず、ノード数・スコア・学習ロスすべて完全一致のまま **NPS +29〜39%、`datagen --label` 2.23x、CUDA 学習 2.26x** の高速化を達成した。
  - 特に `GenerateLegalCaptures` の駒打ち生成廃止、`MoveList` 2KB ゼロ初期化削除、`SeeGe` 早期終了、`attacks`/`zobrist` テーブルの `constexpr` 化、LTO 有効化、`tt_.Reset()` O(1) 論理クリア、`train.py` の毎ステップ GPU 同期削減が効いている。
- **フェーズ 2A（NNUE 推論最適化）**:
  - 融合更新 (`UpdateSubAdd`/`UpdateSub2Add2`)、`RefreshRows` レジスタブロッキング、`ClippedRelu32` SIMD 化、`AffineSparse32`、および `Search::Worker` 専有の `nnue::EvalState` を導入。
  - ノード数・スコア完全一致かつ `training.verify`（scale generation 0/1 とも 300/300 局面完全一致）を保ったまま NNUE `bench 10` を 3,144 ms -> 3,047 ms (1,533,842 nps) に短縮。
- **フェーズ 2B（ピン駒検出 ＋ 段階的指し手生成 MovePicker）**:
  - 実行時間の大半を占めていた全合法手先行生成と `DoMove/IsKingAttacked/UndoMove` を排除したことで、1スレッド NPS が **手書き 3.60M nps、NNUE 2.25〜2.33M nps** へと一気に倍増した。
- **フェーズ 2C（TT 4-way クラスタ化＆プリフェッチ・静止探索 TT・Aspiration Windows・常駐スレッドプール）**:
  - 深い探索でのノード削減効果が顕著で、NNUE `bench 10` (1T) のノード数が 4.67M -> 3.07M (-34.3%)、所要時間が 4,154 ms -> **1,307 ms (3.18x)** に到達。
  - 4スレッド NNUE `bench 9` も常駐スレッドプールと TT クラスタ化により **7.72M nps / 529 ms (3.43x)** まで伸びた。

### 3.3 検証結果（フェーズ 1〜2 時点）

- C++ ユニットテスト (`ctest`): **176/176 合格**（2,500万ノード以上の Perft、全 65,536 通りの 16-bit `Move::FromRaw` に対する `IsLegal`/`IsPseudoLegal` 網羅検証、`SeeGe` 一致検証、NNUE AVX2 vs reference 一致検証、4-way TT 置換・HashFull 検証を含む）
- `python -m training.verify`: scale generation 0 / 1 および学習エクスポートモデルすべて 300/300 局面完全一致
- `python tools/check_source_chars.py`: エラーなし

---

## 4. データ生成高速化フェーズ（Stage 1〜4）

HomeLab データ生成クラスタ（`main` Windows PC: Ryzen 7 7800X3D 8C16T / 96MB L3 / AVX-512 VNNI、Proxmox LXC ノード群: Haswell/Coffee Lake 4C4T / 6MB L3 / AVX2+BMI2）での自己対局および `--label` 処理のスループット最大化を目標に、4 段階で追加最適化を実装した。

### 4.1 各 Stage の実装内容

1. **Stage 1: `datagen` / `datagen_cluster.py` / `SetSfen`・`ToSfen` 最適化** (`86dcb70`)
   - `src/core/position.cpp`: `SetSfen` を `std::string_view` のゼロアロケーション走査に、`ToSfen` を固定スタックバッファ書き込みに変更。
   - `src/match/arbiter.hpp`, `src/datagen/datagen.cpp`, `src/datagen/sample.cpp`: `PlayGame` 内の重複 `Position` 保持と毎手ルートでの冗長な全合法手生成を削除。`RunLabels` のジョブ取得をバッチ化（`kBatchSize = 16`）し、`stop_file` の `std::filesystem::exists` 確認を 500ms 間隔にスロットリング。
   - `src/search/search.hpp`, `src/search/search.cpp`: 自己対局のゲーム単位決定論を維持する `NewGame()`（物理 `tt_.Clear()`）と、`--label` 向けの O(1) 論理クリア `NewPosition()`（`tt_.Reset()`）を分離。
   - `tools/datagen_cluster.py`: 完了チャンクの NFS/SMB 書き込みをバックグラウンドスレッド化し、アップロード完了を待たずに次チャンクを即座に取得できるよう非同期化。

2. **Stage 2: AVX-512 VNNI カーネル・融合 L1 パイプライン・Finny Table** (`02140d2`)
   - `CMakeLists.txt`: `LUNA_ENABLE_AVX512_VNNI` オプション（デフォルト `OFF`）を追加。GCC/Clang では `-mavx512f -mavx512bw -mavx512vl -mavx512vnni -mbmi -mbmi2 -mpopcnt`、MSVC では `/arch:AVX512` を付与。
   - `src/nnue/simd.hpp`, `src/nnue/network.cpp`: `_mm512_dpbusd_epi32` / `_mm256_dpbusd_epi32` による AVX-512 VNNI 推論カーネル、512-bit アキュムレータ更新・`RefreshRows`、および `ClippedReluWithNnz` + 2-way アンロール融合 `AffineSparse32Relu`（AVX-512 VNNI / AVX2 / NEON / scalar 全対応）を実装。
   - `src/nnue/evaluate.hpp`, `src/nnue/evaluate.cpp`: `EvalState` 内にヒープ確保の Finny Table（玉マス・視点別キャッシュ）を導入し、玉移動時の再構築も差分更新化。

3. **Stage 3: Move Ordering 強化と探索効率化** (`4f6e40e`)
   - `src/search/search.cpp`:
     - **History Gravity**: カットオフ手の正のボーナスに加え、失敗した探索済み静かな手への負のペナルティを適用。履歴テーブルを `int16_t` 圧縮し、`history_dirty_` フラグで未使用時のゼロ初期化を省略。
     - **Countermove Heuristic**: キラー手の直後・静かな手生成前に直前相手手に対するカウンター手を優先試行（`kStageCounter`）。
     - **`improving` フラグ**: 2 ply 前より静的評価が改善しているかを判定し、RFP・LMP・LMR を適応調整。
     - **IIR (Internal Iterative Reductions)**: `ply > 0 && depth >= 4 && tt_move.IsNone() && !in_check` で深さを 1 減らしてノードを削減。

4. **Stage 4: 128-bit ビットボード全面刷新** (`da5b6ec`)
   - `src/core/bitboard.hpp`, `src/core/bitboard.cpp`: 81 マスを段境界で `lo`（1〜7段 63-bit）と `hi`（8〜9段 18-bit）に分割した `Bitboard` を導入。横利き（2.3KB L1 テーブル）、縦利き（キャリーなし Magic 乗算）、香車利き、斜め利き（x86 BMI2 では `_pext_u64`、ARM64/MSVC/非 BMI2 環境では Magic 乗算に自動フォールバック）を構築。
   - `src/core/position.hpp`, `src/core/position.cpp`: `by_color_` / `by_type_` ビットボードを `DoMove`/`UndoMove` で差分維持し、`AttackersTo()` / `IsSquareAttacked()` をビットボード 1 式に置換。
   - `src/core/movegen.cpp`: `GeneratePseudoLegal*` / `GenerateLegal` / `ComputePins` / `IsMoveLegalNotInCheck` / `IsCheckmate` をビットボード化。王手時の `GenerateLegalEvasions` は `DoMove`/`UndoMove` を一切使わず直接合法回避手のみを生成（打ち歩詰めのレアケースのみ検証）。
   - `src/search/see.cpp`: ビットボードによる全利き取得＋スライダー X-ray 解放＋駒価値昇順（馬 945 < 飛 990）で `See()` を刷新。

### 4.2 Stage 1〜4 ベンチマーク推移

計測環境: Ryzen 7 7800X3D (8C16T, 96MB L3, AVX-512 VNNI) / Windows / GCC 16.1.0 + Ninja (`Release`)。
比較対象として、最適化前（PR #17 以前）の MSVC ビルド＋デフォルト `--hash 32` も併記する。

#### エンジン探索ベンチマーク（`luna-shougi`）

| 指標 | Baseline (PR #17 前, AVX2) | フェーズ 2 後 (Stage 0, AVX2) | Stage 2 (AVX-512 VNNI) | Stage 3 (AVX-512 VNNI) | Stage 4 (AVX2) | Stage 4 (AVX-512 VNNI) | 累計改善（Baseline 比） |
|---|---|---|---|---|---|---|---|
| 手書き評価 `bench 10` (1T) | 3.93M / 2,553 ms (1.54M nps) | 2.67M / 816 ms (3.28M nps) | - | 1.61M / 538 ms (2.98M nps) | 1.73M / 386 ms (4.47M nps) | **1.73M / 374 ms (4.61M nps)** | 時間 **6.83x** / NPS **2.99x** |
| NNUE `gen10-g1` `bench 10` (1T) | 4.67M / 4,154 ms (1.13M nps) | 3.07M / 1,307 ms (2.35M nps) | 3.07M / 1,391 ms (2.21M nps) | 2.43M / 1,263 ms (1.93M nps) | 1.78M / 671 ms (2.66M nps) | **1.78M / 626 ms (2.85M nps)** | 時間 **6.64x** / NPS **2.53x** |
| NNUE `gen10-g1` `bench 9` (1T) | 1.69M / 1,505 ms (1.12M nps) | 2.08M / 952 ms (2.19M nps) | - | - | - | **1.25M / 497 ms (2.51M nps)** | 時間 **3.03x** / NPS **2.24x** |
| NNUE `gen10-g1` `bench 9` (4T) | 5.80M / 1,816 ms (3.19M nps) | 4.08M / 529 ms (7.72M nps) | - | - | - | **2.11M / 232 ms (9.10M nps)** | 時間 **7.83x** / NPS **2.85x** |

#### データ生成スループット（`luna-datagen`, 16T, `gen10-s3125-g1.nnue`, `depth 6`, `--nodes 2000000`）

| ワークロード | 変更前 (MSVC, `--hash 32`) | Stage 0 (GCC AVX2, `--hash 1`) | Stage 1 (GCC AVX2, `--hash 1`) | Stage 2 (AVX-512 VNNI, `--hash 1`) | Stage 3 (AVX-512 VNNI, `--hash 1`) | Stage 4 (GCC AVX2, `--hash 1`) | Stage 4 (AVX-512 VNNI, `--hash 1`) |
|---|---|---|---|---|---|---|---|
| `--label` 1,000局面 (`tree-gen2.sfen`) | 31,695 ms (**31.5 pos/s**) | 5,112 ms (195.6 pos/s) | 5,654 ms (176.9 pos/s) | 5,281 ms (189.3 pos/s) | 5,313 ms (188.2 pos/s) | 3,181 ms (**314.4 pos/s**) | **3,043 ms (328.6 pos/s, 10.42x)** |
| 自己対局 32局 (`--seed 100000`, `--score-limit 16000`) | - | - | 12,739 ms (5,424 pos / 425.8 pos/s) | 11,601 ms (5,424 pos / 467.5 pos/s) | 14,663 ms (4,928 pos / 336.1 pos/s) | 4,804 ms (4,622 pos / **962.1 pos/s**) | **4,465 ms (4,622 pos / 1,035.2 pos/s)** |

- **Stage 4（ビットボード）の効果が極めて大きい**:
  - 将棋の深さ 6 自己対局・ラベリングでは終盤の王手回避・静止探索の SEE・利き判定の比重が非常に高く、ビットボード化＋直接王手回避生成により `--label` は Stage 3 比 **1.75x**（旧 MSVC 比 **10.42x**）、自己対局は Stage 1 比 **2.43x（pos/s）・2.85x（局/秒）** で **1,035 pos/s** に到達した。
- **AVX-512 VNNI の効果**:
  - 同一ビットボード実装で比較して、AVX2 比で `bench 10` **+7.2%**、`--label` 16T **+4.5%**、自己対局 16T **+7.6%** の上乗せを確認。かつ AVX2 と AVX-512 VNNI の評価・自己対局結果（4,622 局面 / 20勝10敗2分）は **100% ビット完全一致**。

### 4.3 HomeLab データ生成クラスタでの推奨運用設定

1. **スレッドあたりハッシュサイズを `--hash 1`（最大 `2`）に設定**
   - `depth 6` 探索では各スレッドの実効使用 TT 量は 1MB 未満であり、デフォルトの `--hash 32` では L3 キャッシュ（Proxmox LXC ノードは 6MB、7800X3D でも 16T で 512MB > 96MB）を溢れて帯域律速になる。`--hash 1` 指定のみで 7800X3D 8T 実測 **+16%**、6MB L3 の LXC ノードではさらに大きな改善が見込める。
2. **Windows `main` PC は GCC + AVX-512 VNNI でビルド**
   - `manifest.json` は `bin/windows/luna-datagen.exe` と `bin/linux/luna-datagen` を独立に管理しているため、`main` PC 向けバイナリのみ `-DLUNA_ENABLE_AVX512_VNNI=ON` を有効化して GCC（w64devkit 等）でビルドするのが最も高速（MSVC 比で約 1.65x + AVX-512 VNNI でさらに約 +7%）。
3. **Proxmox LXC（Linux）ノードはデフォルト GCC ビルド（AVX2 + BMI2）を使用**
   - Haswell（`i5-4460S`）/ Coffee Lake（`i3-8100`/`8100T`）は全機 AVX2 + BMI1 + BMI2 + POPCNT 対応のため、デフォルトの Release ビルドで `_pext_u64` ビットボード＋AVX2 Sparse NNUE がそのまま動作する。

### 4.4 最終検証結果（Stage 4 完了時点）

- C++ ユニットテスト (`ctest`): **177/177 合格**（AVX2 / AVX-512 VNNI 両ビルド。Perft、王手・両王手局面を含む全 65,536 通り `Move::FromRaw` 網羅検証、ランダム盤面でのビットボード利き vs レイ走査一致検証、NNUE 融合カーネル＆Finny Table 検証、SEE 検証を含む）
- 非 BMI2 ビルド確認 (`-mno-bmi2`): 警告ゼロでコンパイル通過（ARM64 macOS / MSVC 向け Magic パス確認）
- `python -m training.verify`: scale generation 0 / 1 とも **300/300 局面完全一致**
- 自己対局決定論: AVX2 / AVX-512 VNNI 両ビルドで 32 局・4,622 局面・20-10-2 が完全一致
- `python tools/check_source_chars.py`: エラーなし

