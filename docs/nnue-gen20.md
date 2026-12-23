# 第20世代NNUE — 7 世代深探索統合 (1.39 億局面) ＋ 最新 `gen20` 2 倍重みでさらに +70.4 Elo

2026年12月23日。強化探索 (`6f5f269`) ＋ 第 19 世代最強ネット **`nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue`** を教師に、固定ノード数 (`--depth 0 --nodes 50000`) で新規に 130,000 局 (**2,072 万局面**、159.3 局面/局) を生成し、7 世代深探索純血統合 (実局面総数 **1 億 3,872 万局面**) を行った記録。

結論から書くと、**最新世代 `gen20` のみを 2 倍重みにした F1 EMA (`nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue`) が、現行最強 `gen19-mix6gen-w2-cos-ema-s33890` に対して時間制 200ms/手で +70.4 ± 34.2 Elo (233-153-14, 勝率 60.0%, LOS 100.0%) の圧勝**を達成した。

- 新たな最強基準ネットとして **`nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue`** を採用する。
- これで `gen14-s6250` からの NNUE 累計上積みは **+587.6 Elo** (`+138.0` -> `+81.4` -> `+89.7` -> `+56.1` -> `+61.4` -> `+90.6` -> **`+70.4`**)、手書き評価からの NNUE 累計は **約 +939 Elo**、探索強化累計 (`a6df3f7`: `+213.6 Elo` ＋ `6f5f269`: `+107.5 Elo`) を合わせたエンジン総合累計は **約 +1,260 Elo** に到達した。
- 一方、強化探索世代 2 本を同時に 2 倍重みにした対照実験 F2 (`gen14〜gen18 + gen19×2 + gen20×2`) は古いアンカー比が薄まり、探索木 `tree-gen2.labelled.sfen` 上のドリフトが `+21.3` (EMA) / `+22.7` (Raw) で ±20 ゲート FAIL となった (規律 2 に従い未対局)。**「最新 1 世代のみ 2 倍重み (`gen14〜gen(N-1) + genN×2`)」** が精度とアンカー安定性 (`mean -0.3 / sd 33.6`) を両立する最適レシピであることを再確認した。

## 1. 教師データの生成 (`gen20`)

`gen19/bin/` (強化探索 `6f5f269`、幅 256) をそのまま流用し、教師ネットを `nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue` へ差し替えてクラスタ 4 台で生成した。

- **教師ネット**: `nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue` (幅 256、scale generation 1)
- **エンジンコミット**: `6f5f269` (T1 4 系統 Correction History ＋ T7 Singular Extensions)
- **探索・チャンク条件**: `--games-per-chunk 325 --chunks 400 --seed-base 2900000 --depth 0 --nodes 50000 --score-limit 16000 --hash 4` (計 130,000 局、シード `2,900,000` 〜 `3,029,999`、8 手ランダム開始)
- **ワーカー別完了チャンク (400/400)**: `main` 235 / `kaby` 58 / `i3-8100` 57 / `i3-8100T` 50
- **生成成果物**: `data/gen20.bin` (`1,740,070,500` bytes, 余り 0 = **20,715,125 局面**、159.3 局面/局)、`data/gen20.sfen` (`1,605,459,809` bytes)
- **7 世代深探索資産合計 (`gen14〜gen20`)**: **138,719,189 局面** (`16,933` batches/epoch)

## 2. 学習 (GPU 2 枚並列: 最新 1 世代 2 倍重み vs 最新 2 世代 2 倍重み)

標準レシピ (`--score-weight 0.3 --lambda-score 0.7 --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999`, 2.00 エポック, 幅 256, `seed 0`) で 2 系統を並列学習した。

| 実験 | run 名 | 構成データ | 実質サンプル数 (batches/epoch) | 総 steps (epochs) | GPU / 所要時間 | 最終 `holdout6` val loss |
|---|---|---|---:|---:|---|---:|
| **F1** (`gen20` 2 倍重み) | `runs/gen20-mix7gen-w2-cos` | `gen14〜gen19 + gen20×2` | 159,434,314 (19,462) | 38,924 (2.00 ep) | `cuda:0` / 12m06s | `0.244436` (resid 566 / 952) |
| **F2** (`gen19,20` 2 倍重み) | `runs/gen20-mix7gen-w1920-cos` | `gen14〜gen18 + gen19×2 + gen20×2` | 180,231,604 (22,000) | 44,000 (2.00 ep) | `cuda:1` / 15m40s | `0.242113` (resid 540 / 944) |

```powershell
# F1 (本命: 最新 gen20 のみ 2 倍重み)
.\.venv\Scripts\python.exe -m training.train --run runs/gen20-mix7gen-w2-cos `
  --data data/gen14.bin data/gen15.bin data/gen16.bin data/gen17.bin data/gen18.bin data/gen19.bin data/gen20.bin data/gen20.bin `
  --val-data data/holdout6.bin --steps 38924 --score-weight 0.3 --lambda-score 0.7 `
  --lr-schedule cosine --lr-min 1e-5 --ema-decay 0.999 `
  --save-every 19462 --keep-every 19462 --val-every 19462 --log-every 2000 --device cuda:0
```

## 3. 量子化書き出し・一致検証・ドリフトゲート・`bench 10`

各実験の学習データ構成と同一の `--calibration` (4,096 局面均等サンプル) で scale generation 1 (`L1 at 128`) として書き出し、`build-avx512/luna-shougi.exe` (コミット `6f5f269`, `avx512vnni`) で `training.verify` (`data/gen20.sfen` 300 局面) と `training.drift` (`data/tree-gen2.labelled.sfen` 6,000 局面) および `bench 10` (1T・3 回中央値) を計測した。

| 実験 | ネット | 補正前 -> 補正後 | `verify` | 探索木ドリフト (mean / sd / max) | ±20 ゲート | `bench 10` (1T, 3回中央値, `6f5f269`) |
|---|---|---|---|---|---|---|
| 基準 | `nets/gen19-mix6gen-w2-cos-ema-s33890-g1.nnue` | -15.8 -> +0.0 | 300/300 | mean -0.4 / sd 32.8 / max 202 | PASS | `621,999` / `268 ms` (2.32M nps) |
| **F1** | **`nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue`** | **+70.9 -> -0.0** | **300/300** | **mean -0.3 / sd 33.6 / max 153** | **PASS** | **`374,456` / `134 ms` (2.79M nps)** |
| F1 | `nets/gen20-mix7gen-w2-cos-s38924-g1.nnue` *(非EMA)* | +32.2 -> -0.0 | 300/300 | mean +1.3 / sd 36.4 / max 162 | PASS | *(未測定)* |
| F2 | `nets/gen20-mix7gen-w1920-cos-ema-s44000-g1.nnue` | -140.4 -> +0.0 | 300/300 | mean +21.3 / sd 47.9 / max 219 | **FAIL** | *(未対局)* |
| F2 | `nets/gen20-mix7gen-w1920-cos-s44000-g1.nnue` *(非EMA)* | -126.5 -> +0.0 | 300/300 | mean +22.7 / sd 41.4 / max 239 | **FAIL** | *(未対局)* |

## 4. 対局測定 (`luna-match`)

`build-avx512/luna-shougi.exe` (コミット `6f5f269`, `avx512vnni`)・時間制 **200ms/手・8 並列** を使用し、両側の NNUE 読み込みを確認済み。

| 対戦カード | 局数 / seed | W - L - D | 勝率 | Elo (95%) | LOS | 所要時間 |
|---|---|---|---:|---:|---:|---:|
| **`gen20-w2-ema` (F1) vs `gen19-w2-ema`** | **400 / seed 1** | **233 - 153 - 14** | **60.0%** | **+70.4 ± 34.2** | **100.0%** | **15m43s** |

## 5. 所見と次の一手

1. **定数ずれ差の確認 (規律 7)**:
   - 採用ネット `gen20-mix7gen-w2-cos-ema-s38924` (`mean -0.3 / sd 33.6 / max 153`) と前最強 `gen19-mix6gen-w2-cos-ema-s33890` (`mean -0.4 / sd 32.8 / max 202`) の探索木ドリフト差はわずか **`0.1 点`** (≒ `0.2 Elo` 未満)。実測 **`+70.4 ± 34.2 Elo`** はバイアス差の影響が実質ゼロの純粋な棋力向上であり、さらに `bench 10` ノード数も `621,999 -> 374,456` (-39.8%) と大きく引き締まった。
2. **重み付けとアンカー比率の境界**:
   - `F1` (`gen14〜gen19 + gen20×2`) は `mean -0.3` で完璧にゲート通過したのに対し、`F2` (`gen14〜gen18 + gen19×2 + gen20×2`) は古いアンカー (`gen14〜gen15`) の比率低下とステップ増に伴う丸め誤差拡大により `+21.3` / `+22.7` で ±20 ゲートを超過した。今後も古いアンカーを含めつつ **最新 1 世代のみ 2 倍重み** を標準とするのが最も安全かつ強い。
   - また、実戦 Elo は `gen18` -> `gen19` (+90.6) -> `gen20` (+70.4) と 2 世代合計 **+161.0 Elo** も伸び続けており、幅 256 HalfKP モデルは 1.39 億局面級でもまだ頭打ちしていない。
3. **基準点の鎖の更新 (時間制 200ms/手)**:
   - 手書き -> `gen10` (+170.6) -> `gen11` (+62.3) -> `gen12` (+85.0) -> `gen14` (+34.4) -> `gen16-mix14` (+138.0) -> `gen16-mix3gen-ema` (+81.4) -> `gen17-mix4gen-ema` (+89.7) -> `gen17-mix4gen-cos18k-ema` (+56.1) -> `gen18-mix5gen-cos-ema` (+61.4) -> `gen19-mix6gen-w2-cos-ema` (+90.6) -> **`gen20-mix7gen-w2-cos-ema-s38924` (+70.4 ± 34.2, LOS 100.0%)**。
   - 現行最強の基準ネットを **`nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue`** へ更新する。
4. **次の一手 (`gen21` は `--seed-base 3200000`〜)**:
   - 引き続き `gen20/bin/` (`6f5f269`) を流用し、教師ネットを **`nets/gen20-mix7gen-w2-cos-ema-s38924-g1.nnue`** に差し替えて `gen21` (130,000 局、シード `3,200,000`〜`3,329,999`) を生成すれば、8 世代累計約 1.6 億局面へ到達し、まだ残るスケーリング余地をそのまま回収できる。
