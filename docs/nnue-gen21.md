# 第21世代NNUE — 8 世代深探索統合 (1.60 億局面) ＋ 最新 `gen21` 2 倍重みで +42.8 Elo（累計約 +1,303 Elo）

2026年12月24日。強化探索 (`6f5f269`) ＋ 第 20 世代最強ネット **`nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue`** を教師に、固定ノード数 (`--depth 0 --nodes 50000`) で新規に 130,000 局 (**2,080 万局面**、160.0 局面/局) を生成し、8 世代深探索純血統合 (実局面総数 **1 億 5,952 万局面**) を行った記録。

結論から書くと、**8 世代統合＋最新 `gen21` 2 倍重みの G1 EMA (`nets/gen21-mix8gen-w2-cos-ema-s44022-g1.nnue`) が、現行最強 `gen20-mix7gen-w2-cos-ema-s38924` に対して時間制 200ms/手で +42.8 ± 33.6 Elo (215-166-19, 勝率 56.1%, LOS 99.4%) の明確な勝利**を収めた。

- 新たな最強基準ネットとして **`nets/gen21-mix8gen-w2-cos-ema-s44022-g1.nnue`** を採用する。
- これで `gen14-s6250` からの NNUE 累計上積みは **+630.4 Elo** (`+138.0` -> `+81.4` -> `+89.7` -> `+56.1` -> `+61.4` -> `+90.6` -> `+70.4` -> **`+42.8`**)、手書き評価からの NNUE 累計は **約 +982 Elo**、探索強化累計 (`a6df3f7`: `+213.6 Elo` ＋ `6f5f269`: `+107.5 Elo`) を合わせたエンジン総合累計は **約 +1,303 Elo** に到達した。
- 並行して検証した最古の旧探索世代 `gen14` 卒業版 G2 EMA (`gen15〜gen20 + gen21×2`) もドリフトゲート (`mean +4.5 / sd 33.0`) を余裕通過し、G1 EMA との直接対決で `188-190-22` (`-1.7 ± 33.2 Elo`, LOS 45.9%) とほぼ完全互角だった。

## 1. 教師データの生成 (`gen21`)

`gen20/bin/` (強化探索 `6f5f269`、幅 256) をそのまま流用し、教師ネットを `nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue` へ差し替えてクラスタ 4 台で生成した。

- **教師ネット**: `nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue` (幅 256、scale generation 1)
- **エンジンコミット**: `6f5f269` (T1 4 系統 Correction History ＋ T7 Singular Extensions)
- **探索・チャンク条件**: `--games-per-chunk 325 --chunks 400 --seed-base 3200000 --depth 0 --nodes 50000 --score-limit 16000 --hash 4` (計 130,000 局、シード `3,200,000` 〜 `3,329,999`、8 手ランダム開始)
- **ワーカー別完了チャンク (400/400)**: `main` 225 / `kaby` 61 / `i3-8100` 61 / `i3-8100T` 53
- **生成成果物**: `data/gen21.bin` (`1,746,990,000` bytes, 余り 0 = **20,797,500 局面**、160.0 局面/局)、`data/gen21.sfen` (`1,613,030,515` bytes)
- **8 世代深探索資産合計 (`gen14〜gen21`)**: **159,516,689 局面** (`19,472` batches/epoch)

## 2. 学習 (GPU 2 枚並列: 全 8 世代 vs `gen14` 卒業スライディング 7 世代)

標準レシピ (`--score-weight 0.3 --lambda-score 0.7 --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999`, 2.00 エポック, 幅 256, `seed 0`) で 2 系統を並列学習した。

| 実験 | run 名 | 構成データ | 実質サンプル数 (batches/epoch) | 総 steps (epochs) | GPU / 所要時間 | 最終 `holdout6` val loss |
|---|---|---|---:|---:|---|---:|
| **G1** (全 8 世代＋`gen21` 2 倍) | `runs/gen21-mix8gen-w2-cos` | `gen14〜gen20 + gen21×2` | 180,314,189 (22,011) | 44,022 (2.00 ep) | `cuda:0` / 15m24s | `0.241847` (resid 546 / 951) |
| **G2** (`gen14` 卒業＋`gen21` 2 倍) | `runs/gen21-mix7gen-no14-w2-cos` | `gen15〜gen20 + gen21×2` | 161,127,670 (19,668) | 39,336 (2.00 ep) | `cuda:1` / 15m19s | `0.275536` (resid 621 / 1067) |

```powershell
# G1 (本命: 全 8 世代 + gen21 x2)
.\.venv\Scripts\python.exe -m training.train --run runs/gen21-mix8gen-w2-cos `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin data/gen18.bin data/gen19.bin data/gen20.bin data/gen21.bin data/gen21.bin `
  --val-data data/holdout6.bin --steps 44022 --score-weight 0.3 --lambda-score 0.7 `
  --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999 `
  --save-every 22011 --keep-every 22011 --val-every 22011 --log-every 2000 --device cuda:0
```

## 3. 量子化書き出し・一致検証・ドリフトゲート・`bench 10`

各実験の学習データ構成と同一の `--calibration` (4,096 局面均等サンプル) で scale generation 1 (`L1 at 128`) として書き出し、`build-avx512/luna-shougi.exe` (コミット `6f5f269`, `avx512vnni`) で `training.verify` (`data/gen21.sfen` 300 局面) と `training.drift` (`data/tree-gen2.labelled.sfen` 6,000 局面) および `bench 10` (1T・3 回中央値) を計測した。

| 実験 | ネット | 補正前 -> 補正後 | `verify` | 探索木ドリフト (mean / sd / max) | ±20 ゲート | `bench 10` (1T, 3回中央値, `6f5f269`) |
|---|---|---|---|---|---|---|
| 基準 | `nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue` | +70.9 -> -0.0 | 300/300 | mean -0.3 / sd 33.6 / max 153 | PASS | `374,456` / `134 ms` (2.79M nps) |
| **G1** | **`nets/gen21-mix8gen-w2-cos-ema-s44022-g1.nnue`** | **-35.8 -> -0.0** | **300/300** | **mean -6.7 / sd 32.5 / max 160** | **PASS** | **`682,897` / `309 ms` (2.21M nps)** |
| G1 | `nets/gen21-mix8gen-w2-cos-s44022-g1.nnue` *(非EMA)* | -18.3 -> +0.0 | 300/300 | mean -7.4 / sd 31.4 / max 227 | PASS | *(未測定)* |
| G2 | `nets/gen21-mix7gen-no14-w2-cos-ema-s39336-g1.nnue` | -3.6 -> -0.0 | 300/300 | mean +4.5 / sd 33.0 / max 198 | PASS | `568,447` / `257 ms` (2.21M nps) |
| G2 | `nets/gen21-mix7gen-no14-w2-cos-s39336-g1.nnue` *(非EMA)* | -25.1 -> +0.0 | 300/300 | mean +6.0 / sd 31.7 / max 156 | PASS | *(未測定)* |

## 4. 対局測定 (`luna-match`)

`build-avx512/luna-shougi.exe` (コミット `6f5f269`, `avx512vnni`)・時間制 **200ms/手・8 並列** を使用し、両側の NNUE 読み込みを確認済み。

| 対戦カード | 局数 / seed | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 |
|---|---|---|---:|---:|---:|---:|
| **`gen21-8g-w2-ema` (G1) vs `gen20-w2-ema`** | **400 / seed 1** | **215 - 166 - 19** | **56.1%** | **+42.8 ± 33.6** | **99.4%** | **16m41s** |
| `gen21-no14-ema` (G2) vs `gen21-8g-w2-ema` (G1) | 400 / seed 1 | 188 - 190 - 22 | 49.8% | -1.7 ± 33.2 | 45.9% | 15m28s |

## 5. 所見と次の一手

1. **定数ずれ差の確認 (規律 7)**:
   - 採用ネット `gen21-mix8gen-w2-cos-ema-s44022` (`mean -6.7 / sd 32.5`) と前最強 `gen20-mix7gen-w2-cos-ema-s38924` (`mean -0.3 / sd 33.6`) の探索木ドリフト差は `6.4 点` (≒ 約 `11.5 Elo`)。実測 **`+42.8 ± 33.6 Elo`** はその約 **3.7 倍** であり、確かな棋力向上である。
2. **最古世代 (`gen14`) 卒業の実証と今後のスケーリング**:
   - `gen14`（旧探索 `e979d2d`）を卒業させた G2 (`gen15〜gen20 + gen21×2`) でも `drift mean +4.5` でゲートを余裕通過し、全 8 世代 G1 と `-1.7 Elo` の完全互角となった。つまり学習コストや世代数を抑えたい場合は最古世代から 1 世代ずつスライディング卒業できる見通しが立った。
   - 1 世代あたりの伸び幅は強化探索導入後の `gen19` (`+90.6`) -> `gen20` (`+70.4`) -> `gen21` (`+42.8`) と着実に積み上がりつつ、緩やかな収束カーブに入っている。
3. **基準点の鎖の更新 (時間制 200ms/手)**:
   - 手書き -> `gen10` (+170.6) -> `gen11` (+62.3) -> `gen12` (+85.0) -> `gen14` (+34.4) -> `gen16-mix14` (+138.0) -> `gen16-mix3gen-ema` (+81.4) -> `gen17-mix4gen-ema` (+89.7) -> `gen17-mix4gen-cos18k-ema` (+56.1) -> `gen18-mix5gen-cos-ema` (+61.4) -> `gen19-mix6gen-w2-cos-ema` (+90.6) -> `gen20-mix7gen-w2-cos-ema` (+70.4) -> **`gen21-mix8gen-w2-cos-ema-s44022` (+42.8 ± 33.6, LOS 99.4%)**。
   - 現行最強の基準ネットを **`nets/gen21-mix8gen-w2-cos-ema-s44022-g1.nnue`** へ更新する。
4. **次の一手 (`gen22` は `--seed-base 3500000`〜)**:
   - **選択肢 1 (`gen22` 継続生成)**: `gen21/bin/` (`6f5f269`) を流用して `nets/gen21-mix8gen-w2-cos-ema-s44022-g1.nnue` 教師で `gen22`（`--seed-base 3500000`〜）を生成し、さらに +30〜40 Elo を積む。
   - **選択肢 2 (1.6 億局面資産を活用したモデル/探索の次段突破)**: 1.6 億局面（+630 Elo 進んだ高品質データ）上で **中間層拡張（例: `L1 32 -> 64`、NPS 影響ほぼゼロ）** や **次段の探索強化（LMR / History 細部 / 1-ply 詰み判定等）** を再検証する。
