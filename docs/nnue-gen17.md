# 第17世代NNUE — 強化教師による 4 世代深探索純血統合 (7,783 万局面) + EMA でさらに +89.7 Elo

2026年12月20日。複数世代統合 + EMA (`docs/nnue-multigen-ema.md`) で `gen14-s6250` から累計 +219.4 Elo 強くなった基準ネット **`nets/gen16-mix3gen-ema-s15625-g1.nnue`** を教師に据え、固定ノード数 (`--depth 0 --nodes 50000`) で新規に 130,000 局 (1,940 万局面) を生成して累積統合学習を行った記録。

結論から書くと、**4 世代深探索純血統合 (`gen14 + gen15 + gen16 + gen17` = 7,783 万局面) + EMA 0.999 (`gen17-mix4gen-ema-s18750`) が、現行最強 `gen16-mix3gen-ema-s15625` に対して固定深さ 6 で +48.6 ± 21.1 Elo (LOS 100.0%)、時間制 200ms/手で +89.7 ± 34.4 Elo (241-140-19, 勝率 62.6%, LOS 100.0%) の圧勝**を達成した。

- 新たな最強基準ネットとして **`nets/gen17-mix4gen-ema-s18750-g1.nnue`** を採用した。
- **同日追記 (6 節)**: 続けて `training/train.py` に **Cosine Annealing LR 減衰 (`--lr-schedule cosine --lr-min 1e-5`)** を実装し、同一データ・同一 `18,750 steps` で一変数対照検証したところ、**`gen17-mix4gen-cos18k-ema-s18750` が `gen17-mix4gen-ema-s18750` に対して固定深さ 6 で +49.3 ± 21.0 Elo (LOS 100.0%)、時間制 200ms/手で +56.1 ± 33.3 Elo (218-154-28, 勝率 58.0%, LOS 100.0%)** を記録 (`bench 10` も `247,528 nodes / 81 ms`, `-23.0%` 削減)。最強基準ネットを **`nets/gen17-mix4gen-cos18k-ema-s18750-g1.nnue`** へさらに更新する (`gen14-s6250` から累計 **+365.2 Elo**)。
- `bench 10` (1T) のノード数も `394,312` -> **`321,583` (-18.4%)**、所要時間も `133 ms` -> **`110 ms` (-17.3%, 3 回中央値, 最速 3.01M nps)** へ大きく引き締まり、深い探索ほど優位が広がる (`+48.6` -> `+89.7 Elo`) 理想的な伸び方を示した。
- これで `gen14-s6250` からの累計上積みは **+309.1 Elo** (`+138.0` -> `+81.4` -> `+89.7`)、手書き評価からの累計は **約 +661 Elo** (＋探索強化 `a6df3f7` `+213.6 Elo`) に到達した。

## 1. 教師データの生成 (`gen17`)

`gen16/bin/` (強化探索 `a6df3f7`、幅 256) をそのまま流用し、教師ネットのみを `nets/gen16-mix3gen-ema-s15625-g1.nnue` へ差し替えてクラスタで生成した。

- **教師ネット**: `nets/gen16-mix3gen-ema-s15625-g1.nnue` (幅 256、scale generation 1)
- **エンジンコミット**: `a6df3f7` (S1〜S3 探索強化版)
- **探索・チャンク条件**: `--games-per-chunk 325 --chunks 400 --seed-base 2000000 --depth 0 --nodes 50000 --score-limit 16000 --hash 4` (計 130,000 局、シード `2,000,000` 〜 `2,129,999`、8 手ランダム開始)
- **ワーカー別完了チャンク (400/400)**: `main` 269 / `i3-8100` 70 / `i3-8100T` 61
- **生成成果物**: `data/gen17.bin` (`1,629,485,760` bytes, 余り 0 = **19,398,640 局面**、149.2 局面/局)、`data/gen17.sfen` (`1,499,443,823` bytes)

## 2. 学習 (2 系統の並列比較: 「量 7,783 万」 vs 「固定ノード純血 3,857 万」)

GPU 2 枚 (`cuda:0` RTX 4070 Ti / `cuda:1` RTX 3070) で、以下の 2 系統を並列学習した (いずれも幅 256、`--score-weight 0.3 --lambda-score 0.7 --ema-decay 0.999`, `seed 0`)。

| 実験 | run 名 | 構成データ | 総局面数 (batches/epoch) | 総 steps (epochs) | GPU / 所要時間 |
|---|---|---|---:|---:|---|
| **B1** (本命・4 世代深探索) | `runs/gen17-mix4gen-ema` | `gen14 + gen15 + gen16 + gen17` | **77,825,141** (9,500) | 25,000 (2.63 ep) | `cuda:0` / 9m54s |
| **B2** (対照・固定ノード 2 世代) | `runs/gen17-mix1617-ema` | `gen16 + gen17` | 38,571,483 (4,708) | 15,625 (3.32 ep) | `cuda:1` / 6m56s |

```powershell
# B1 (本命)
.\.venv\Scripts\python.exe -m training.train --run runs/gen17-mix4gen-ema `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin `
  --val-data data/holdout6.bin --steps 25000 --score-weight 0.3 --lambda-score 0.7 `
  --ema-decay 0.999 --save-every 3125 --keep-every 3125 --val-every 6250 `
  --log-every 2000 --device cuda:0
```

- **B1 (`runs/gen17-mix4gen-ema`) のホールドアウト推移 (`data/holdout6.bin`, 7,488 局面)**:

| step | epoch | train loss *(直近2000step)* | val loss | val resid (決着帯 / 全体) | val bias |
|---:|---:|---:|---:|---:|---:|
| 6,250 | 0.66 | 0.091546 *(step 6000)* | 0.219603 | 499 / 848 | +42 |
| 12,500 | 1.32 | 0.080989 *(step 12000)* | 0.196071 | 428 / 756 | +78 |
| **18,750** | **1.97** | **0.083018 *(step 18000)*** | **0.182913** | **409 / 713** | **+28** |
| 25,000 | 2.63 | 0.075259 *(step 24000)* | 0.200510 | 446 / 800 | +66 |

## 3. 量子化書き出し・一致検証・ドリフトゲート・`bench 10`

全 7 ネットを各実験の学習データに対する `--calibration` (4,096 局面均等サンプル) で scale generation 1 (`L1 at 128`) として書き出し、`build-avx512/luna-shougi.exe` (`avx512vnni`) で `training.verify` (`data/gen17.sfen` 300 局面) と `training.drift` (`data/tree-gen2.labelled.sfen` 6,000 局面) を計測した。全 7 ネットが verify 300/300 完全一致・drift PASS。

| 実験 | ネット | 補正前 -> 補正後 | `verify` | 探索木ドリフト (mean / sd / max) | ±20 ゲート | `bench 10` (1T) |
|---|---|---|---|---|---|---|
| B1 | `nets/gen17-mix4gen-ema-s15625-g1.nnue` | -79.7 -> +0.0 | 300/300 | mean +17.5 / sd 33.2 / max 164 | PASS | - |
| **B1** | **`nets/gen17-mix4gen-ema-s18750-g1.nnue`** | **-17.2 -> +0.0** | **300/300** | **mean +6.1 / sd 31.8 / max 176** | **PASS** | **`321,583` / `110 ms` *(3回中央値, 2.92M nps)*** |
| B1 | `nets/gen17-mix4gen-ema-s21875-g1.nnue` | -38.1 -> +0.0 | 300/300 | mean +4.3 / sd 28.9 / max 125 | PASS | `297,692` / `115 ms` |
| B1 | `nets/gen17-mix4gen-ema-s25000-g1.nnue` | -19.3 -> +0.0 | 300/300 | mean +0.7 / sd 35.0 / max 186 | PASS | `395,487` / `135 ms` |
| B2 | `nets/gen17-mix1617-ema-s9375-g1.nnue` | +41.1 -> -0.0 | 300/300 | mean -1.6 / sd 56.4 / max 210 | PASS | `335,327` / `116 ms` |
| B2 | `nets/gen17-mix1617-ema-s12500-g1.nnue` | +117.0 -> -0.0 | 300/300 | mean -14.6 / sd 38.5 / max 253 | PASS | - |
| B2 | `nets/gen17-mix1617-ema-s15625-g1.nnue` | +65.7 -> +0.0 | 300/300 | mean +0.9 / sd 34.3 / max 214 | PASS | - |

*(参考: 前基準 `gen16-mix3gen-ema-s15625-g1.nnue` の `bench 10` は `394,312 nodes / 133 ms (2.96M nps)`。)*

## 4. 対局測定 (`luna-match`)

全対局で `build-avx512/luna-shougi.exe` (コミット `a6df3f7`, `avx512vnni`) を使用し、両側の NNUE 読み込みを確認済み。

| 対戦カード | 検証軸 | 条件 | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 |
|---|---|---|---:|---:|---:|---:|---:|
| `mix1617-ema-s9375` vs `s12500` | B2 ステップ確定 | 固定深さ 6・1,000 局 (seed 1) | 497 - 429 - 74 | 53.4% | +23.7 ± 20.8 | 98.7% | 1m51s |
| `mix1617-ema-s9375` vs `gen16-mix3gen-ema-s15625` | B2 (38.6M) vs 前基準 (58.4M) | 固定深さ 6・1,000 局 (seed 1) | 460 - 492 - 48 | 48.4% | -11.1 ± 21.0 | 15.0% | 1m45s |
| `mix4gen-ema-s18750` vs `s21875` | B1 ステップ確定 (後半) | 固定深さ 6・1,000 局 (seed 1) | 524 - 418 - 58 | 55.3% | **+37.0 ± 21.0** | **100.0%** | 1m29s |
| `mix4gen-ema-s15625` vs `s18750` | B1 ステップ確定 (前半) | 固定深さ 6・1,000 局 (seed 1) | 420 - 524 - 56 | 44.8% | -36.3 ± 21.1 | 0.0% | 1m23s |
| `gen17-mix4gen-ema-s18750` vs `gen16-mix3gen-ema-s15625` | **B1 (77.8M) vs 前基準 (58.4M)** | 固定深さ 6・1,000 局 (seed 1) | 540 - 401 - 59 | 57.0% | **+48.6 ± 21.1** | **100.0%** | 1m32s |
| **`gen17-mix4gen-ema-s18750` vs `gen16-mix3gen-ema-s15625`** | **新基準採用判定 (実戦)** | **200ms/手・400 局 (seed 1, 8並列)** | **241 - 140 - 19** | **62.6%** | **+89.7 ± 34.4** | **100.0%** | **15m26s** |

## 5. 所見と次の一手

1. **定数ずれ差の確認 (規律 7)**:
   - `gen17-mix4gen-ema-s18750` (`mean +6.1 / sd 31.8 / max 176`) と `gen16-mix3gen-ema-s15625` (`mean -9.0 / sd 52.2 / max 222`) の定数ずれ差は `15.1 点` (≒ 約 `27.2 Elo`)。実戦実測 **`+89.7 ± 34.4 Elo`** はその 3.3 倍を超えており、sd の大幅改善 (`52.2` -> `31.8`)・`bench 10` ノード削減 (`-18.4%`) とも完全に整合している。
2. **「約 2.0 エポック山頂の法則」と「品質 × 総量の両輪」**:
   - 38.6M (B2: `s9375` = 1.99 ep)、58.4M (A2: `s15625` = 2.19 ep)、77.8M (B1: `s18750` = 1.97 ep) の全規模で **ちょうど約 2.0 エポック** が急峻な山頂になった (`s15625` / `s21875` の前後どちらも -36〜37 Elo 落ちる)。
   - また、固定ノード 2 世代 (`gen16 + gen17`, 38.6M) は同規模の `gen14 + gen16` 比で約 +50 Elo 強いものの 3 世代 58.4M にはわずかに届かず (-11.1 Elo)、一方 4 世代 77.8M (`gen14〜gen17`) にすると一気に **+48.6 Elo (固定深さ 6) / +89.7 Elo (時間制)** まで突き抜けた。**古い深探索データを捨てずに累積しつつ、より強い教師で新規データを追加する戦略が現在最も強く効いている**。
3. **基準点の鎖の更新 (時間制 200ms/手)**:
   - 手書き -> `gen10-s3125-g1` (+170.6) -> `gen11-sp-s6250-g1` (+62.3) -> `gen12-s6250-g1` (+85.0) -> `gen14-s6250-g1` (+34.4) -> `gen16-mix14-s9375-g1` (+138.0) -> `gen16-mix3gen-ema-s15625-g1` (+81.4) -> **`gen17-mix4gen-ema-s18750-g1` (+89.7 ± 34.4, LOS 100.0%)**。
   - 現行最強の基準ネットを **`nets/gen17-mix4gen-ema-s18750-g1.nnue`** へ更新する。
4. **次の一手 (シード範囲管理: `gen18` は `--seed-base 2300000`〜)**:
   - **選択肢 1: 累積自己対局ループの継続 (`gen18` 生成 → 5 世代深探索純血 9,700 万局面 + EMA)**: まだ 1 回転あたり **+89.7 Elo** という極めて高い伸び率が維持されているため、`nets/gen17-mix4gen-ema-s18750-g1.nnue` を教師に `gen18` (`--depth 0 --nodes 50000`, `--seed-base 2300000`〜) を回して約 1 億局面級へ到達させるのが最も確実。
   - **選択肢 2: 約 7,783 万〜1 億局面での学習レシピ・アーキテクチャ刷新 (追加生成ゼロで即検証可能)**:
     - **Cosine Annealing LR 減衰** -> **同日実施し +56.1 Elo 達成 (下記 6 節)**。
     - **NNUE アーキテクチャ拡張 (出力バケット / SCReLU)** や **評価スケール変化に伴う探索パラメータ再チューニング** (`gen14` 比 +365 Elo 強くなったため、枝刈りマージン再最適化の余地が大きい)。

---

## 6. 追記: Cosine Annealing LR 減衰 (`--lr-schedule cosine --lr-min 1e-5`) でさらに +56.1 Elo

同日 (`2026年12月20日`)、`training/train.py` に `--lr-schedule {step,cosine}` と `--lr-min` (既定 `1e-5`, `CosineAnnealingLR`) を追加し、7,783 万局面 (`gen14〜gen17`) で一変数対照実験を実施した。

### 6.1 実験構成 (GPU 2 枚並列)

| 実験 | run 名 | ステップ数 (エポック) | LR スケジュール | GPU / 所要時間 | 最終 holdout val loss |
|---|---|---:|---|---|---:|
| **C1** (1.97 ep 一変数対照) | `runs/gen17-mix4gen-cos18k` | 18,750 (1.97 ep) | cosine (`1e-3 -> 1e-5`) | `cuda:0` / 6m19s | `0.186080` (resid 441 / 747) |
| **C2** (3.00 ep 長期 Cosine) | `runs/gen17-mix4gen-cos28k` | 28,500 (3.00 ep) | cosine (`1e-3 -> 1e-5`) | `cuda:1` / 10m15s | `0.180305` (resid 426 / 724) |

```powershell
# C1 (新標準レシピ)
.\.venv\Scripts\python.exe -m training.train --run runs/gen17-mix4gen-cos18k `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin `
  --val-data data/holdout6.bin --steps 18750 --score-weight 0.3 --lambda-score 0.7 `
  --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999 `
  --save-every 6250 --keep-every 6250 --val-every 6250 --log-every 2000 --device cuda:0
```

### 6.2 量子化・一致検証・ドリフトゲート・`bench 10`

全 5 ネットとも `--calibration data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin` (4,096 局面) で scale generation 1 書き出し、`verify` 300/300 完全一致・探索木 6,000 局面 `drift` PASS。

| 実験 | ネット | 補正前 -> 補正後 | `verify` | 探索木ドリフト (mean / sd / max) | ±20 ゲート | `bench 10` (1T) |
|---|---|---|---|---|---|---|
| **C1** | **`nets/gen17-mix4gen-cos18k-ema-s18750-g1.nnue`** | **-28.0 -> +0.0** | **300/300** | **mean +6.0 / sd 32.7 / max 146** | **PASS** | **`247,528` / `81 ms` *(3回中央値, 3.06M nps)*** |
| C1 | `nets/gen17-mix4gen-cos18k-s18750-g1.nnue` *(非EMA)* | -33.7 -> -0.0 | 300/300 | mean +9.7 / sd 35.8 / max 200 | PASS | - |
| C2 | `nets/gen17-mix4gen-cos28k-ema-s19000-g1.nnue` | +133.2 -> +0.0 | 300/300 | mean -6.8 / sd 31.9 / max 168 | PASS | - |
| C2 | `nets/gen17-mix4gen-cos28k-ema-s28500-g1.nnue` | +120.9 -> -0.0 | 300/300 | mean -12.9 / sd 34.2 / max 195 | PASS | - |
| C2 | `nets/gen17-mix4gen-cos28k-s28500-g1.nnue` *(非EMA)* | +69.7 -> -0.0 | 300/300 | mean -2.7 / sd 40.1 / max 170 | PASS | `260,872` / `85 ms` |

### 6.3 対局測定 (`luna-match`)

| 対戦カード | 検証軸 | 条件 | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 |
|---|---|---|---:|---:|---:|---:|---:|
| `cos18k-ema-s18750` vs `gen17-mix4gen-ema-s18750` | **Cosine LR 単独** | 固定深さ 6・1,000 局 (seed 1) | 538 - 397 - 65 | 57.1% | **+49.3 ± 21.0** | **100.0%** | 1m49s |
| `cos18k-noema-s18750` vs `cos18k-ema-s18750` | Cosine 下の EMA 有無 | 固定深さ 6・1,000 局 (seed 1) | 456 - 447 - 97 | 50.4% | +3.1 ± 20.5 | 61.8% | 1m49s |
| `cos28k-s28500` vs `cos18k-ema-s18750` | 3.00 ep vs 1.97 ep | 固定深さ 6・1,000 局 (seed 1) | 462 - 468 - 70 | 49.7% | -2.1 ± 20.8 | 42.2% | 1m18s |
| **`cos18k-ema-s18750` vs `gen17-mix4gen-ema-s18750`** | **新基準採用判定 (実戦)** | **200ms/手・400 局 (seed 1, 8並列)** | **218 - 154 - 28** | **58.0%** | **+56.1 ± 33.3** | **100.0%** | **15m45s** |

### 6.4 考察と確立された最新標準レシピ

1. **完全一変数対照での純粋 +56.1 Elo**:
   - `cos18k-ema-s18750` (`mean +6.0`) と `gen17-mix4gen-ema-s18750` (`mean +6.1`) の定数ずれ差はわずか **`0.1 点` (≒ 0.18 Elo)**。固定深さ 6 `+49.3 Elo`・時間制 200ms/手 `+56.1 Elo`・`bench 10` ノード `-23.0%` / 時間 `-27.0%` (`81 ms`, `3.06M nps`) のすべてが純粋な Cosine LR 減衰の効果である。
2. **Cosine LR による過学習耐性と EMA の関係**:
   - StepLR では 2.0 ep -> 2.3 ep で `-37.0 Elo` 急落していたが、Cosine LR では 3.00 ep (`cos28k-s28500`) でも 1.97 ep (`cos18k-ema-s18750`) と完全互角 (`-2.1 ± 20.8 Elo`) を維持した。計算効率から **約 2.0 エポック + `--lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999`** を新標準レシピとする (EMA は量子化 max ドリフト `200 -> 146` の平滑化に寄与)。
3. **基準点の鎖の更新 (時間制 200ms/手)**:
   - 手書き -> `gen10` (+170.6) -> `gen11` (+62.3) -> `gen12` (+85.0) -> `gen14` (+34.4) -> `gen16-mix14` (+138.0) -> `gen16-mix3gen-ema` (+81.4) -> `gen17-mix4gen-ema` (+89.7) -> **`gen17-mix4gen-cos18k-ema-s18750` (+56.1 ± 33.3, LOS 100.0%)**。
   - 現行最強の基準ネットを **`nets/gen17-mix4gen-cos18k-ema-s18750-g1.nnue`** へ更新する。
