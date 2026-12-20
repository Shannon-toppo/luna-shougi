# 第18世代NNUE — 5 世代深探索純血統合 (9,721 万局面) + Cosine LR + EMA でさらに +61.4 Elo

2026年12月20日。Cosine Annealing LR 減衰 (`docs/nnue-gen17.md` 6 節) で `gen14-s6250` から累計 +365.2 Elo 強くなった基準ネット **`nets/gen17-mix4gen-cos18k-ema-s18750-g1.nnue`** を教師に据え、固定ノード数 (`--depth 0 --nodes 50000`) で新規に 130,000 局 (1,938 万局面) を生成して 5 世代累積統合学習 (約 1 億局面級) を行った記録。

結論から書くと、**5 世代深探索純血統合 (`gen14 + gen15 + gen16 + gen17 + gen18` = 9,721 万局面) + Cosine LR + EMA 0.999 (`gen18-mix5gen-cos-ema-s23730`) が、現行最強 `gen17-mix4gen-cos18k-ema-s18750` に対して固定深さ 6 で +36.6 ± 21.0 Elo (LOS 100.0%)、時間制 200ms/手で +61.4 ± 33.7 Elo (224-154-22, 勝率 58.8%, LOS 100.0%) の圧勝**を達成した。

- 新たな最強基準ネットとして **`nets/gen18-mix5gen-cos-ema-s23730-g1.nnue`** を採用する。
- これで `gen14-s6250` からの累計上積みは **+426.6 Elo** (`+138.0` -> `+81.4` -> `+89.7` -> `+56.1` -> `+61.4`)、手書き評価からの累計は **約 +778 Elo** (＋探索強化 `a6df3f7` `+213.6 Elo` で **合計約 +992 Elo**) に到達した。
- 一方、古い `gen14`・`gen15` を除いて固定ノード 50k 世代のみ 3 世代 (`gen16 + gen17 + gen18` = 5,795 万局面) で学習した対照実験 D2 は、古い手書き探索木 `tree-gen2.labelled.sfen` 上のドリフトが `-23.8` (EMA) / `-28.6` (Raw) となり ±20 ゲート FAIL となった (規律 2 に従い未対局)。

## 1. 教師データの生成 (`gen18`)

`gen17/bin/` (強化探索 `a6df3f7`、幅 256) をそのまま流用し、教師ネットを `nets/gen17-mix4gen-cos18k-ema-s18750-g1.nnue` へ差し替えてクラスタで生成した。

- **教師ネット**: `nets/gen17-mix4gen-cos18k-ema-s18750-g1.nnue` (幅 256、scale generation 1)
- **エンジンコミット**: `a6df3f7` (S1〜S3 探索強化版)
- **探索・チャンク条件**: `--games-per-chunk 325 --chunks 400 --seed-base 2300000 --depth 0 --nodes 50000 --score-limit 16000 --hash 4` (計 130,000 局、シード `2,300,000` 〜 `2,429,999`、8 手ランダム開始)
- **ワーカー別完了チャンク (400/400)**: `main` 275 / `i3-8100` 67 / `i3-8100T` 58
- **生成成果物**: `data/gen18.bin` (`1,628,057,172` bytes, 余り 0 = **19,381,633 局面**、149.1 局面/局)、`data/gen18.sfen` (`1,500,591,454` bytes)

## 2. 学習 (GPU 2 枚並列: 5 世代 9,721 万局面 vs 固定ノード純血 3 世代 5,795 万局面)

確立した標準レシピ (`--score-weight 0.3 --lambda-score 0.7 --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999`, 約 2.00 エポック, 幅 256, `seed 0`) で 2 系統を並列学習した。

| 実験 | run 名 | 構成データ | 総局面数 (batches/epoch) | 総 steps (epochs) | GPU / 所要時間 | 最終 holdout val loss |
|---|---|---|---:|---:|---|---:|
| **D1** (本命・5 世代深探索) | `runs/gen18-mix5gen-cos` | `gen14〜gen18` | **97,206,774** (11,866) | 23,730 (2.00 ep) | `cuda:0` / 9m04s | `0.184916` (resid 427 / 744) |
| **D2** (対照・固定ノード 3 世代) | `runs/gen18-mix161718-cos` | `gen16 + gen17 + gen18` | 57,953,116 (7,074) | 14,150 (2.00 ep) | `cuda:1` / 5m48s | `0.250523` (resid 535 / 962) |

```powershell
# D1 (本命)
.\.venv\Scripts\python.exe -m training.train --run runs/gen18-mix5gen-cos `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin data/gen18.bin `
  --val-data data/holdout6.bin --steps 23730 --score-weight 0.3 --lambda-score 0.7 `
  --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999 `
  --save-every 11865 --keep-every 11865 --val-every 11865 --log-every 2000 --device cuda:0
```

## 3. 量子化書き出し・一致検証・ドリフトゲート・`bench 10`

各実験の全学習データに対する `--calibration` (4,096 局面均等サンプル) で scale generation 1 (`L1 at 128`) として書き出し、`build-avx512/luna-shougi.exe` (`avx512vnni`) で `training.verify` (`data/gen18.sfen` 300 局面) と `training.drift` (`data/tree-gen2.labelled.sfen` 6,000 局面) を計測した。

| 実験 | ネット | 補正前 -> 補正後 | `verify` | 探索木ドリフト (mean / sd / max) | ±20 ゲート | `bench 10` (1T) |
|---|---|---|---|---|---|---|
| **D1** | **`nets/gen18-mix5gen-cos-ema-s23730-g1.nnue`** | **+39.2 -> +0.0** | **300/300** | **mean -6.4 / sd 31.2 / max 151** | **PASS** | **`421,594` / `162 ms` *(3回中央値, 2.60M nps)*** |
| D1 | `nets/gen18-mix5gen-cos-s23730-g1.nnue` *(非EMA)* | +46.4 -> +0.0 | 300/300 | mean -4.2 / sd 32.4 / max 184 | PASS | `325,813` / `162 ms` |
| D2 | `nets/gen18-mix161718-cos-ema-s14150-g1.nnue` | +64.8 -> +0.0 | 300/300 | mean -23.8 / sd 38.6 / max 209 | **FAIL** | *(未対局)* |
| D2 | `nets/gen18-mix161718-cos-s14150-g1.nnue` *(非EMA)* | +81.2 -> -0.0 | 300/300 | mean -28.6 / sd 40.4 / max 224 | **FAIL** | *(未対局)* |

## 4. 対局測定 (`luna-match`)

全対局で `build-avx512/luna-shougi.exe` (コミット `a6df3f7`, `avx512vnni`) を使用し、両側の NNUE 読み込みを確認済み。

| 対戦カード | 条件 | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 |
|---|---|---|---:|---:|---:|---:|
| `gen18-mix5gen-cos-ema` vs `gen17-mix4gen-cos18k-ema` | 固定深さ 6・1,000 局 (seed 1, 12 並列) | 520 - 415 - 65 | 55.3% | **+36.6 ± 21.0** | **100.0%** | 8m13s |
| **`gen18-mix5gen-cos-ema` vs `gen17-mix4gen-cos18k-ema`** | **200ms/手・400 局 (seed 1, 8 並列)** | **224 - 154 - 22** | **58.8%** | **+61.4 ± 33.7** | **100.0%** | **15m07s** |

## 5. 所見と次の一手

1. **定数ずれ差の確認 (規律 7)**:
   - `gen18-mix5gen-cos-ema-s23730` (`mean -6.4 / sd 31.2 / max 151`) と `gen17-mix4gen-cos18k-ema-s18750` (`mean +6.0 / sd 32.7 / max 146`) の探索木ドリフト差は `12.4 点` (≒ 約 `22.3 Elo`)。時間制実測の **`+61.4 ± 33.7 Elo`** はその約 2.8 倍であり、さらに固定深さ 6 (`+36.6`) -> 時間制 200ms/手 (`+61.4`) と深い探索ほど差が広がる理想的な伸びを示した。
2. **約 1 億局面級での継続的なスケーリングと、古い検証集合との乖離**:
   - 深探索データの累積総量が 9,721 万局面へ達してもなお 1 回転あたり **+61.4 Elo (LOS 100.0%)** の大きな伸びが続いている。
   - 一方で D2 (`gen16〜gen18` のみ) が古い手書き探索木 `tree-gen2.labelled.sfen` で `drift -23.8` となったことは、最新世代の局面・評価値分布が手書き時代の探索木から大きく進化・乖離しつつあるサインでもある。今後も古い `gen14`・`gen15` をアンカーに含めることで安定通過しているが、将来的には現行 NNUE の探索木から新しいドリフト検証集合を更新する検討価値がある。
3. **基準点の鎖の更新 (時間制 200ms/手)**:
   - 手書き -> `gen10` (+170.6) -> `gen11` (+62.3) -> `gen12` (+85.0) -> `gen14` (+34.4) -> `gen16-mix14` (+138.0) -> `gen16-mix3gen-ema` (+81.4) -> `gen17-mix4gen-ema` (+89.7) -> `gen17-mix4gen-cos18k-ema` (+56.1) -> **`gen18-mix5gen-cos-ema-s23730` (+61.4 ± 33.7, LOS 100.0%)**。
   - 現行最強の基準ネットを **`nets/gen18-mix5gen-cos-ema-s23730-g1.nnue`** へ更新する。
4. **次の一手 (シード範囲管理: `gen19` は `--seed-base 2600000`〜)**:
   - **選択肢 1 (NNUE アーキテクチャ刷新 — 約 1 億局面のデータ資産を最大活用)**: ついに高品質深探索データが **約 1 億局面 (9,721 万局面)** に到達したため、今の HalfKP 256×2->32->32->1 の表現力天井を押し上げる **SCReLU (二乗 ClippedReLU) / 出力バケット (駒数・手数別ヘッド)**、あるいは 1 億局面下での **幅 512 + Cosine LR** 再挑戦が極めて有望。
   - **選択肢 2 (探索パラメータ再チューニング)**: 評価関数が `a6df3f7` 時点 (`gen14`) から **+426.6 Elo** も強くなっており、評価の精度向上に合わせた RFP / Futility / LMR / Aspiration Window の再チューニングでエンジン単体からさらに大きな Elo を引き出せる可能性が高い。
   - **選択肢 3 (`gen19` 累積生成の継続)**: `nets/gen18-mix5gen-cos-ema-s23730-g1.nnue` を教師に `--seed-base 2600000`〜 で 6 世代目 (約 1.16 億局面) を生成。
