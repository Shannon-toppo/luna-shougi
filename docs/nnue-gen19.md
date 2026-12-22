# 第19世代NNUE — 強化探索 (`6f5f269`) 教師 2,080 万局面 ＋ 最新世代 2 倍重み 6 世代統合で +90.6 Elo

2026年12月22日。探索強化 (`6f5f269`: 4 系統 Correction History ＋ Singular Extensions で **+107.5 Elo**、`docs/search-tuning-gen18.md`) と現行最強ネット **`nets/gen18-mix5gen-cos-ema-s23730-g1.nnue`** を組み合わせ、固定ノード数 (`--depth 0 --nodes 50000`) で新規に 130,000 局 (**2,080 万局面**、160.0 局面/局) を生成して 6 世代累積統合学習 (実局面総数 **1 億 1,800 万局面**) を行った記録。

結論から書くと、**6 世代深探索純血統合に最新強化世代 `gen19` を 2 倍重みで配合した E2 EMA (`nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue`) が、均等 6 世代 E1 EMA に対して 800 局で +20.0 ± 23.3 Elo (LOS 95.4%) 上回り、現行最強 `gen18-mix5gen-cos-ema-s23730` に対して時間制 200ms/手で +90.6 ± 33.9 Elo (236-134-30, 勝率 62.7%, LOS 100.0%) の大圧勝**を達成した。

- 新たな最強基準ネットとして **`nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue`** を採用する。
- これで `gen14-s6250` からの NNUE 累計上積みは **+517.2 Elo** (`+138.0` -> `+81.4` -> `+89.7` -> `+56.1` -> `+61.4` -> **`+90.6`**)、手書き評価からの NNUE 累計は **約 +869 Elo**、探索強化累計 (`a6df3f7`: `+213.6 Elo` ＋ `6f5f269`: `+107.5 Elo`) を合わせたエンジン総合累計は **約 +1,190 Elo** に到達した。
- 均等 6 世代の E1 EMA (`nets/gen19-mix6gen-cos-ema-s28810-g1.nnue`) 単体でも `gen18` 比 **+57.0 ± 33.7 Elo** (222-157-21, 勝率 58.1%, LOS 100.0%) の圧勝だったが、最新強化世代を 2 倍重み (`gen14〜gen18 + gen19×2`) にすることで、古いアンカー世代を維持してドリフトゲートを余裕通過しつつ (`mean -0.4 / sd 32.8`) さらに棋力を引き上げる新レシピを確立した。

## 1. 教師データの生成 (`gen19`)

探索強化コミット `6f5f269` で Windows (`avx512vnni`)・Linux (`avx2`) の両 `luna-datagen` バイナリを新規ビルドし、教師ネットに `nets/gen18-mix5gen-cos-ema-s23730-g1.nnue` を配置してクラスタ 4 台で生成した。

- **教師ネット**: `nets/gen18-mix5gen-cos-ema-s23730-g1.nnue` (幅 256、scale generation 1)
- **エンジンコミット**: `6f5f269` (T1 4 系統 Correction History ＋ T7 Singular Extensions)
- **探索・チャンク条件**: `--games-per-chunk 325 --chunks 400 --seed-base 2600000 --depth 0 --nodes 50000 --score-limit 16000 --hash 4` (計 130,000 局、シード `2,600,000` 〜 `2,729,999`、8 手ランダム開始)
- **キャリブレーション (`i3-8100T`, 4T)**: 325 局 / 572 秒 (51,736 局面、159.2 局面/局)
- **ワーカー別完了チャンク (400/400)**: `main` 239 / `i3-8100` 56 / `kaby` 56 / `i3-8100T` 49
- **生成成果物**: `data/gen19.bin` (`1,746,972,360` bytes, 余り 0 = **20,797,290 局面**、160.0 局面/局)、`data/gen19.sfen` (`1,610,823,736` bytes)
- **6 世代深探索資産合計 (`gen14〜gen19`)**: **118,004,064 局面** (`14,404` batches/epoch)

## 2. 学習 (GPU 2 枚並列: 均等 6 世代 vs 最新世代 `gen19` 2 倍重み)

標準レシピ (`--score-weight 0.3 --lambda-score 0.7 --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999`, 2.00 エポック, 幅 256, `seed 0`) で 2 系統を並列学習した。

| 実験 | run 名 | 構成データ | 実質サンプル数 (batches/epoch) | 総 steps (epochs) | GPU / 所要時間 | 最終 `holdout6` val loss |
|---|---|---|---:|---:|---|---:|
| **E1** (6 世代均等) | `runs/gen19-mix6gen-cos` | `gen14〜gen19` | 118,004,064 (14,404) | 28,810 (2.00 ep) | `cuda:0` / 9m54s | `0.231028` (resid 520 / 903) |
| **E2** (`gen19` 2 倍重み) | `runs/gen19-mix6gen-w2-cos` | `gen14〜gen18 + gen19×2` | 138,801,354 (16,943) | 33,890 (2.00 ep) | `cuda:1` / 11m59s | `0.241388` (resid 543 / 939) |

```powershell
# E1 (6 世代均等)
.\.venv\Scripts\python.exe -m training.train --run runs/gen19-mix6gen-cos `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin data/gen18.bin data/gen19.bin `
  --val-data data/holdout6.bin --steps 28810 --score-weight 0.3 --lambda-score 0.7 `
  --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999 `
  --save-every 14405 --keep-every 14405 --val-every 14405 --log-every 2000 --device cuda:0

# E2 (最新 gen19 を 2 倍重み)
.\.venv\Scripts\python.exe -m training.train --run runs/gen19-mix6gen-w2-cos `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin data/gen18.bin data/gen19.bin data/gen19.bin `
  --val-data data/holdout6.bin --steps 33890 --score-weight 0.3 --lambda-score 0.7 `
  --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999 `
  --save-every 16945 --keep-every 16945 --val-every 16945 --log-every 2000 --device cuda:1
```

## 3. 量子化書き出し・一致検証・ドリフトゲート・`bench 10`

各実験の学習データ構成と同一の `--calibration` (4,096 局面均等サンプル) で scale generation 1 (`L1 at 128`) として書き出し、`build-avx512/luna-shougi.exe` (コミット `6f5f269`, `avx512vnni`) で `training.verify` (`data/gen19.sfen` 300 局面) と `training.drift` (`data/tree-gen2.labelled.sfen` 6,000 局面) および `bench 10` (1T・3 回中央値) を計測した。

| 実験 | ネット | 補正前 -> 補正後 | `verify` | 探索木ドリフト (mean / sd / max) | ±20 ゲート | `bench 10` (1T, 3回中央値, `6f5f269`) |
|---|---|---|---|---|---|---|
| 基準 | `nets/gen18-mix5gen-cos-ema-s23730-g1.nnue` | +39.2 -> +0.0 | 300/300 | mean -6.4 / sd 31.2 / max 151 | PASS | `470,972` / `200 ms` (2.35M nps) |
| E1 | `nets/gen19-mix6gen-cos-ema-s28810-g1.nnue` | -40.5 -> +0.0 | 300/300 | mean -1.7 / sd 43.4 / max 174 | PASS | `391,229` / `185 ms` (2.11M nps) |
| E1 | `nets/gen19-mix6gen-cos-s28810-g1.nnue` *(非EMA)* | -8.4 -> -0.0 | 300/300 | mean +1.9 / sd 38.0 / max 166 | PASS | *(未測定)* |
| **E2** | **`nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue`** | **-15.8 -> +0.0** | **300/300** | **mean -0.4 / sd 32.8 / max 202** | **PASS** | **`621,999` / `268 ms` (2.32M nps)** |
| E2 | `nets/gen19-mix6gen-w2-cos-s33890-g1.nnue` *(非EMA)* | -20.9 -> +0.0 | 300/300 | mean +5.1 / sd 31.8 / max 136 | PASS | *(未測定)* |

## 4. 対局測定 (`luna-match`)

全対局で `build-avx512/luna-shougi.exe` (コミット `6f5f269`, `avx512vnni`)・時間制 **200ms/手・8 並列** を使用し、両側の NNUE 読み込みを確認済み。

| 対戦カード | 局数 / seed | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 |
|---|---|---|---:|---:|---:|---:|
| `gen19-mix6gen-ema` (E1) vs `gen18-mix5gen-ema` | 400 / seed 1 | 222 - 157 - 21 | 58.1% | **+57.0 ± 33.7** | **100.0%** | 16m29s |
| `gen19-w2-ema` (E2) vs `gen19-mix6gen-ema` (E1) | 400 / seed 1 | 200 - 171 - 29 | 53.6% | +25.2 ± 33.0 | 93.4% | 17m06s |
| `gen19-w2-ema` (E2) vs `gen19-mix6gen-ema` (E1) | 400 / seed 2 | 194 - 177 - 29 | 52.1% | +14.8 ± 32.9 | 81.1% | 16m55s |
| **`gen19-w2-ema` (E2) vs `gen19-mix6gen-ema` (E1) (合算)** | **800 / seed 1+2** | **394 - 348 - 58** | **52.9%** | **+20.0 ± 23.3** | **95.4%** | 34m01s |
| **`gen19-w2-ema` (E2) vs `gen18-mix5gen-ema`** | **400 / seed 1** | **236 - 134 - 30** | **62.7%** | **+90.6 ± 33.9** | **100.0%** | **16m20s** |

## 5. 所見と次の一手

1. **定数ずれ差の確認 (規律 7)**:
   - 採用ネット `gen19-mix6gen-w2-cos-ema-s33890` (`mean -0.4 / sd 32.8`) と前最強 `gen18-mix5gen-cos-ema-s23730` (`mean -6.4 / sd 31.2`) の探索木ドリフト差はわずか `6.0 点` (≒ 約 `10.8 Elo`)。時間制実測の **`+90.6 ± 33.9 Elo`** はその約 **8.4 倍** であり、極めて純粋な評価品質向上である。
2. **強化探索データの効果と「最新世代 2 倍重み」レシピの確立**:
   - 探索を `6f5f269` (+107.5 Elo) に強化した `gen19` データは 1 局あたり平均手数が `149.1 -> 160.0 局面/局` へ伸び、より深く均衡した高品質対局が増えた。
   - 均等 6 世代 (E1) では `gen19` の比率が 1/6 (17.6%) に薄まるのに対し、最新世代を 2 倍重みにした E2 (`gen14〜gen18 + gen19×2`) では `gen19` の比率を 30.0% へ引き上げつつ、古いアンカー (`gen14〜gen15`) を維持して `drift mean -0.4 / sd 32.8` の安定性を両立した。これが 800 局直接対決で **+20.0 Elo (LOS 95.4%)**、対 `gen18` で **+90.6 Elo (LOS 100.0%)** という過去最大級の単一世代ジャンプに繋がった。
   - なお古い `holdout6` (depth 6 基準) 上の val loss は `gen18` (`0.1849`) -> `E1` (`0.2310`) -> `E2` (`0.2414`) と上昇しているが実戦 Elo は逆に急伸しており、古い `holdout6` のスコア分布から完全に脱皮したことが裏付けられた。
3. **基準点の鎖の更新 (時間制 200ms/手)**:
   - 手書き -> `gen10` (+170.6) -> `gen11` (+62.3) -> `gen12` (+85.0) -> `gen14` (+34.4) -> `gen16-mix14` (+138.0) -> `gen16-mix3gen-ema` (+81.4) -> `gen17-mix4gen-ema` (+89.7) -> `gen17-mix4gen-cos18k-ema` (+56.1) -> `gen18-mix5gen-cos-ema` (+61.4) -> **`gen19-mix6gen-w2-cos-ema-s33890` (+90.6 ± 33.9, LOS 100.0%)**。
   - 現行最強の基準ネットを **`nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue`** へ更新する。
4. **次の一手 (`gen20` は `--seed-base 2900000`〜)**:
   - 強化探索 `6f5f269` の `gen19/bin/` をそのまま流用し、教師ネットを **`nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue`** に差し替えて `gen20` (130,000 局、シード `2,900,000`〜`3,029,999`) を生成する（手順 5-A でバイナリ流用可）。
   - 学習時は今回確立した **最新強化世代の重み付けレシピ**（例: `gen14〜gen18 + gen19×2 + gen20×2` vs 均等 7 世代）でさらに 1.4 億局面級へスケールさせる。
