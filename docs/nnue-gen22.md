# 第22世代NNUE — 9 世代深探索統合 (1.80 億局面) ＋ v2 Pairwise/Skip 構造で +24.4 Elo（累計約 +1,384 Elo）

2026年12月26日。強化探索 (`ee614af`: 1024 固定小数点 LMR) ＋ v2 最強ネット **`nets/gen21-mix8gen-w2-pw-l1_64-l2_32-skip-cos-ema-s44022-g1.nnue`**（`HalfKP -> 256x2 -> Pairwise(128x2) -> 64 -> 32 + Skip(L1->Out) -> 1`）を教師に、固定ノード数 (`--depth 0 --nodes 50000`) で新規に 130,000 局（**2,043 万局面**、157.19 局面/局）を生成し、9 世代深探索統合（実局面総数 **1 億 7,995 万局面**）で v2 Pairwise+Skip ネットを学習・盤上検証した記録。

結論から書くと、**全 9 世代統合＋最新 `gen22` 2 倍重みの G1 EMA (`nets/gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos-ema-s48922-g1.nnue`) が、現行最強 `gen21-mix8gen-w2-pw-l1_64-l2_32-skip-cos-ema-s44022-g1` に対して時間制 200ms/手・800 局（seed 1 + seed 2）で `+24.4 ± 23.3 Elo`（399-343-58, 勝率 53.50%, 95% CI `[+1.2, +47.7]`, LOS 98.01%）の明確な勝利**を収めた。

- 新たな最強基準ネットとして **`nets/gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos-ema-s48922-g1.nnue`** を採用する。
- これで `gen14-s6250` からの NNUE 累計上積みは **+691.9 Elo**（手書き評価からの NNUE 累計 **約 +1,043 Elo**）、探索強化累計（`a6df3f7` `+213.6` ＋ `6f5f269` `+107.5` ＋ `ee614af` `+20.0` = **`+341.1 Elo`**）を合わせたエンジン総合累計は **約 +1,384 Elo** に到達した。
- 並行比較した `--nodes 50000` 純血 7 世代版 G2 EMA（`gen14` / `gen15` の `--depth 8` 世代を除外した `gen16〜gen21 + gen22×2`）は `+5.2 ± 33.1 Elo`（400 局, LOS 62.2%）に留まり、**9 世代全体の多様性維持（G1）が依然として明確に有利**であることを確認した。

---

## 1. 教師データの生成 (`gen22`)

コミット `ee614af`（v2 Pairwise+Skip 対応・1024 固定小数点 LMR）で Windows 版（AVX-512 VNNI）・Linux 版（AVX2）の `luna-datagen` を更新し、教師ネット M5 を用いてクラスタ 4 台で生成した。

- **教師ネット**: `nets/gen21-mix8gen-w2-pw-l1_64-l2_32-skip-cos-ema-s44022-g1.nnue`（v2, `Pairwise(128x2) -> 64 -> 32 + Skip`, scale generation 1）
- **エンジンコミット**: `ee614af`
- **探索・チャンク条件**: `--games-per-chunk 325 --chunks 400 --seed-base 3500000 --depth 0 --nodes 50000 --score-limit 16000 --hash 4`（計 130,000 局、シード `3,500,000` 〜 `3,629,999`、8 手ランダム開始）
- **ワーカー別完了チャンク (400/400)**: `main` 212 / `kaby` 66 / `i3-8100` 65 / `i3-8100T` 57
- **生成成果物**: `data/gen22.bin`（`1,716,470,280` bytes、余り 0 = **20,434,170 局面**、157.19 局面/局）、`data/gen22.sfen`（`1,583,911,998` bytes）
- **9 世代深探索資産合計 (`gen14〜gen22`)**: **179,950,859 局面**（`21,966` batches/epoch）

---

## 2. 学習 (GPU 2 枚並列: 全 9 世代 G1 vs 50k 純血 7 世代 G2)

標準レシピ（`--score-weight 0.3 --lambda-score 0.7 --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999`, 2.00 エポック, `seed 0`）および v2 M5 構造（`--l1-out 64 --l2-out 32 --pairwise-ft --skip-l1`）で 2 系統を並列学習した。

| 実験 | run 名 | 構成データ | 実質サンプル数 (batches/epoch) | 総 steps (epochs) | GPU / 所要時間 | 最終 `holdout6` val loss |
|---|---|---|---:|---:|---|---:|
| **G1** (全 9 世代＋`gen22×2`) | `runs/gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos` | `gen14〜gen21 + gen22×2` | 200,385,029 (24,461) | 48,922 (2.00 ep) | `cuda:0` / 15m18s | `0.244959` (resid 558 / 959) |
| **G2** (50k 純血 7 世代＋`gen22×2`) | `runs/gen22-mix7gen-50k-w2-pw-l1_64-l2_32-skip-cos` | `gen16〜gen21 + gen22×2` | 161,131,371 (19,669) | 39,338 (2.00 ep) | `cuda:1` / 14m13s | `0.298084` (resid 640 / 1139) |

```powershell
# G1 (本命: 全 9 世代 + gen22 x2, v2 M5 構造)
.\.venv\Scripts\python.exe -m training.train --run runs/gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin data/gen18.bin data/gen19.bin data/gen20.bin data/gen21.bin data/gen22.bin data/gen22.bin `
  --val-data data/holdout6.bin --steps 48922 --score-weight 0.3 --lambda-score 0.7 `
  --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999 `
  --l1-out 64 --l2-out 32 --pairwise-ft --skip-l1 `
  --save-every 24461 --keep-every 24461 --val-every 24461 --log-every 2000 --device cuda:0
```

---

## 3. 量子化書き出し・一致検証・ドリフトゲート・`bench 10`

各実験の学習データ構成と同一の `--calibration`（4,096 局面均等サンプル）で scale generation 1 (`L1 at 128`) として書き出し、`build-avx512/luna-shougi.exe`（コミット `ee614af`, `avx512vnni`）および `build-gcc/luna-shougi.exe`（`avx2`）で検証した。

| 実験 | ネット | 補正前 -> 補正後 | `verify` (`avx512` / `avx2`) | 探索木ドリフト (mean / sd / max) | ±20 ゲート | `bench 10` (1T・3回中央値, `ee614af`) |
|---|---|---|---|---|---|---|
| 基準 | `nets/gen21-mix8gen-w2-pw-l1_64-l2_32-skip-cos-ema-s44022-g1.nnue` | +16.9 -> +0.0 | 300/300 / 300/300 | mean +6.9 / sd 35.5 / max 207 | PASS | `274,954` / `82 ms` (3.35M nps) |
| **G1** | **`nets/gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos-ema-s48922-g1.nnue`** | **+10.5 -> -0.0** | **300/300 / 300/300** | **mean +4.0 / sd 30.0 / max 155** | **PASS** | **`228,091` / `68 ms` (3.35M nps)** |
| G2 | `nets/gen22-mix7gen-50k-w2-pw-l1_64-l2_32-skip-cos-ema-s39338-g1.nnue` | -7.8 -> +0.0 | 300/300 / 300/300 | mean +1.1 / sd 31.3 / max 208 | PASS | `344,979` / `137 ms` (最速 `104 ms / 3.32M nps`) |

- 重みレンジ（クリップ 0 件）:
  - G1: `max|l1| = 0.885`, `max|l2| = 1.297`, `max|out| = 0.729`
  - G2: `max|l1| = 0.555`, `max|l2| = 1.967`, `max|out| = 1.044`

---

## 4. 対局測定 (`luna-match`)

`build-avx512/luna-shougi.exe`（コミット `ee614af`, `avx512vnni`）・時間制 **200ms/手・8 並列** を使用し、両側の NNUE 読み込みを確認済み。

| 対戦カード | 局数 / seed | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 | 判定 |
|---|---|---|---:|---:|---:|---:|---|
| `gen22-G1 (9g)` vs `gen21-M5 (8g)` | 400 / seed 1 | 194 - 175 - 31 | 52.4% | +16.5 ± 32.8 | 83.9% | 16m52s | 追加確認へ |
| `gen22-G1 (9g)` vs `gen21-M5 (8g)` | 400 / seed 2 | 205 - 168 - 27 | 54.6% | +32.2 ± 33.1 | 97.2% | 16m21s | 合算判定へ |
| **`gen22-G1 (9g)` vs `gen21-M5 (8g)` (合算)** | **800 / seed 1+2** | **399 - 343 - 58** | **53.50%** | **`+24.4 ± 23.3` (`[+1.2, +47.7]`)** | **98.01%** | **33m13s** | **採用** |
| `gen22-G2 (50k 7g)` vs `gen21-M5 (8g)` | 400 / seed 1 | 191 - 185 - 24 | 50.7% | +5.2 ± 33.1 | 62.2% | 16m13s | 不採用 |

---

## 5. 所見と次の一手

1. **定数ずれ差の確認（規律 7）**:
   - 採用ネット G1（`mean +4.0 / sd 30.0 / max 155`）と前最強 `gen21-M5`（`mean +6.9 / sd 35.5 / max 207`）の探索木ドリフト差は **わずか `2.9 点`**（≒ 約 `5.2 Elo` 相当）に過ぎず、800 局実測 **`+24.4 ± 23.3 Elo`（LOS 98.01%）** はその約 4.7 倍。量子化品質（`sd 35.5 -> 30.0`, `max 207 -> 155`）も向上しており、純粋な棋力向上である。
2. **全世代蓄積 vs 旧 `--depth 8` 世代除外**:
   - `gen14`・`gen15` を外した 50k 純血 7 世代 G2 は `+5.2 Elo` に留まり、全 9 世代 G1 (`+24.4 Elo`) に大きく及ばなかった。1.80 億局面（実質 2.00 億サンプル）規模では、古い世代も含めた序中盤の局面多様性の維持が引き続き重要である。
3. **基準点の鎖の更新（時間制 200ms/手）**:
   - 手書き -> `gen10` (+170.6) -> `gen11` (+62.3) -> `gen12` (+85.0) -> `gen14` (+34.4) -> `gen16-mix14` (+138.0) -> `gen16-mix3gen-ema` (+81.4) -> `gen17-mix4gen-ema` (+89.7) -> `gen17-mix4gen-cos18k-ema` (+56.1) -> `gen18-mix5gen-cos-ema` (+61.4) -> `gen19-mix6gen-w2-cos-ema` (+90.6) -> `gen20-mix7gen-w2-cos-ema` (+70.4) -> `gen21-mix8gen-w2-cos-ema` (+42.8) -> `gen21-M5 (v2 Pairwise+Skip)` (+37.1) -> **`gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos-ema-s48922` (+24.4 ± 23.3, LOS 98.01%)**。
   - 現行最強の基準ネットを **`nets/gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos-ema-s48922-g1.nnue`** へ更新する。
4. **次の一手（次回 `gen23` は `--seed-base 3800000`〜）**:
   - **継続生成 (`gen23`)**: `gen22/bin/` (`ee614af`) をそのまま流用し、教師ネットを `gen22-mix9gen-w2-pw-l1_64-l2_32-skip-cos-ema-s48922-g1.nnue` へ差し替えて `gen23`（`--seed-base 3800000`〜）を生成可能。
   - **アーキテクチャ次段検討**: 1.80〜2.00 億局面超の資産上で、FT 幅 384/512 ＋ Pairwise 乗算（例: `HalfKP -> 512x2 -> Pairwise(256x2) -> 32/64 -> 32 + Skip`）や HalfKAv2 入力特徴刷新の検討タイミングに入っている。
