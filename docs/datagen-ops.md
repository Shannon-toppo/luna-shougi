# データ生成クラスタ運用チートシート

HomeLab クラスタでの教師データ生成・進捗確認・停止/再開・マージ、および後続の学習〜対局評価でよく使うコマンド集。設計と初回構築手順は `docs/datagen-cluster.md` を参照。

---

## 0. 環境メモと使用済みシード範囲

- **ファイルサーバ (`luna-files`)**: `192.168.100.17`
  - Windows 共有: `\\192.168.100.17\luna\<世代>`
  - Linux (LXC 内): `/srv/luna/<世代>`
- **ワーカー一覧 (4 台・計 24 スレッド)**:
  - `main`: Windows / Ryzen 7 7800X3D (`--concurrency 12`〜`16`)
  - `i3-8100`: Proxmox LXC (`--concurrency 4`)
  - `kaby`: Proxmox LXC / Core i5-7500 (`--concurrency 4`)
  - `i3-8100T`: Proxmox LXC (`--concurrency 4`)
- **使用済みシード範囲（重複禁止）**:

| 世代 / 用途 | `--seed-base` | 使用範囲 | 備考 |
|---|---:|---|---|
| `holdout` / `holdout6` | `999` | `999` 〜 `1,058` | 60 局 |
| `gen11` | `100000` | `100,000` 〜 | depth 6 |
| `gen12` | `500000` | `500,000` 〜 `629,999` | depth 6 (130,000 局) |
| `gen13` | `800000` | `800,000` 〜 `929,999` | depth 6 (130,000 局) |
| `gen14` | `1100000` | `1,100,000` 〜 `1,229,999` | depth 8 (130,000 局) |
| `gen15` | `1400000` | `1,400,000` 〜 `1,529,999` | depth 8 (130,000 局, 強化探索 `a6df3f7`) |
| `gen16` | `1700000` | `1,700,000` 〜 `1,829,999` | nodes 50,000 (130,000 局, 強化探索 `a6df3f7`) |
| `gen17` | `2000000` | `2,000,000` 〜 `2,129,999` | nodes 50,000 (130,000 局, 教師 `gen16-mix3gen-ema-s15625`) |
| `gen18` | `2300000` | `2,300,000` 〜 `2,429,999` | nodes 50,000 (130,000 局, 教師 `gen17-mix4gen-cos18k-ema-s18750`) |
| `gen19` | `2600000` | `2,600,000` 〜 `2,729,999` | nodes 50,000 (130,000 局, 強化探索 `6f5f269`, 教師 `gen18-mix5gen-cos-ema-s23730`) |
| `gen20` | `2900000` | `2,900,000` 〜 `3,029,999` | nodes 50,000 (130,000 局, 強化探索 `6f5f269`, 教師 `gen19-mix6gen-w2-cos-ema-s33890`) |
| `gen21` | `3200000` | `3,200,000` 〜 `3,329,999` | nodes 50,000 (130,000 局, 強化探索 `6f5f269`, 教師 `gen20-mix7gen-w2-cos-ema-s38924`) |
| *(次回 `gen22` 目安)* | `3500000` | `3,500,000` 〜 | 余裕を持って +300,000 刻み |

---

## 1. 進捗確認 (`status` / ログ)

以下、世代名 `gen15` は必要に応じて対象世代へ置き換えて実行する。

**ブラウザ**: `http://192.168.100.30:8080/`（i5-4460S 機の `luna-dashboard`。構築手順は `docs/datagen-dashboard.md`）

**Windows (PowerShell、リポジトリルートで実行)**
```powershell
.\.venv\Scripts\python.exe tools\datagen_cluster.py status \\192.168.100.17\luna\gen15
```

**Linux (LXC 内)**
```bash
python3 /opt/luna/datagen_cluster.py status /srv/luna/gen15
```

**LXC ワーカーのサービス状態・ライブログ確認**
```bash
systemctl status luna-worker
journalctl -fu luna-worker
```

---

## 2. ワーカーの起動・停止・再開 (`work` / `pause` / `resume`)

### Windows メイン機 (`main`)
```powershell
# 起動（普段使い併用なら 12、夜間フル稼働なら 16）
.\.venv\Scripts\python.exe tools\datagen_cluster.py work \\192.168.100.17\luna\gen15 --name main --concurrency 12

# 特定プロセス実行中だけ自動で一時停止する例（複数指定可）
.\.venv\Scripts\python.exe tools\datagen_cluster.py work \\192.168.100.17\luna\gen15 --name main --concurrency 12 --pause-while game.exe
```

### 一時停止・即時停止・再開（どのマシンからでも実行可能）
```powershell
# 現在のチャンク完了後に停止（ロスなし）
.\.venv\Scripts\python.exe tools\datagen_cluster.py pause \\192.168.100.17\luna\gen15 main

# 今すぐ停止（進行中チャンクは破棄してプールへ戻す。main 上なら 1 秒以内）
.\.venv\Scripts\python.exe tools\datagen_cluster.py pause \\192.168.100.17\luna\gen15 main --now

# 全ワーカーを一斉停止 / 再開（名前を "all" にする）
.\.venv\Scripts\python.exe tools\datagen_cluster.py pause \\192.168.100.17\luna\gen15 all
.\.venv\Scripts\python.exe tools\datagen_cluster.py resume \\192.168.100.17\luna\gen15 all

# 個別ワーカーを再開（例: main, i3-8100, kaby, i3-8100T）
.\.venv\Scripts\python.exe tools\datagen_cluster.py resume \\192.168.100.17\luna\gen15 main
```

### Proxmox LXC の systemd 制御
```bash
systemctl stop luna-worker      # SIGTERM で安全停止し claim を返却
systemctl start luna-worker     # 起動
systemctl restart luna-worker   # 設定変更後の再起動
```

---

## 3. 落ちたチャンクの回収 (`reap`) とチャンク数延長

ワーカーが電源断やスリープで落ちた場合、15 分（900 秒）ハートビートが途絶えると他ワーカーが自動回収するが、手動でも回収できる。

```powershell
# 15 分以上応答のない stale claim を手動回収
.\.venv\Scripts\python.exe tools\datagen_cluster.py reap \\192.168.100.17\luna\gen15
```

**チャンク数を後から増やしたい場合**:
- `\\192.168.100.17\luna\gen15\manifest.json` の `"chunks"` の数値だけを増やして保存すれば、既存チャンクを変えずに後ろへ追加できる（停止済みのワーカーは再起動する）。

---

## 4. 完了後のマージ (`merge`) と局面数確認

全チャンク完了（`status` で `done == chunks`）後、メイン機の PowerShell でローカルの `data/` へ連結する。

```powershell
# 欠番なしを検証して data/gen15.bin と data/gen15.sfen を生成
.\.venv\Scripts\python.exe tools\datagen_cluster.py merge \\192.168.100.17\luna\gen15 --out data/gen15

# （途中経過で試しに学習したい場合のみ）欠番を飛ばしてマージ
.\.venv\Scripts\python.exe tools\datagen_cluster.py merge \\192.168.100.17\luna\gen15 --out data/gen15-partial --allow-gaps
```

**マージ結果の整合性・局面数確認**:
```powershell
.\.venv\Scripts\python.exe -c "import os; b=os.path.getsize('data/gen15.bin'); print('bytes:', b, 'rem:', b%84, 'positions:', b//84, 'batches/epoch:', (b//84)//8192)"
```

---

## 5. 新世代のセットアップ手順 (`genXX`)

### 5-A. バイナリを前世代から流用する場合（エンジン変更なし）
```bash
# LXC 側（1 台で実行）
mkdir -p /srv/luna/gen16
cp -a /srv/luna/gen15/bin /srv/luna/gen16/
```
```powershell
# Windows 側（教師ネット配置＋SHA256 確認）
Copy-Item .\nets\gen15-s6250-g1.nnue \\192.168.100.17\luna\gen16\eval.nnue
Get-FileHash .\nets\gen15-s6250-g1.nnue, \\192.168.100.17\luna\gen16\eval.nnue
```

### 5-B. エンジン更新後にバイナリを更新する場合（コミット `<HASH>`）
```powershell
# Windows 側: 共有作成・ソース tar 出力・Windows バイナリ＆教師ネット配置
New-Item -ItemType Directory -Force \\192.168.100.17\luna\gen16\bin\linux, \\192.168.100.17\luna\gen16\bin\windows | Out-Null
git archive -o \\192.168.100.17\luna\tools\luna-shougi-<HASH>.tar <HASH>
Copy-Item .\build-avx512\luna-datagen.exe \\192.168.100.17\luna\gen16\bin\windows\luna-datagen.exe
Copy-Item .\nets\gen15-s6250-g1.nnue \\192.168.100.17\luna\gen16\eval.nnue
```
```bash
# LXC 1 台で Linux 版ビルド
rm -rf /root/src-<HASH> && mkdir -p /root/src-<HASH>
tar -xf /srv/luna/tools/luna-shougi-<HASH>.tar -C /root/src-<HASH>
cd /root/src-<HASH>
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=OFF
cmake --build build --target luna-datagen -j4
cp build/luna-datagen /srv/luna/gen16/bin/linux/luna-datagen
```

### 5-C. `--calibrate` → 本番 `init` → LXC 切替
```bash
# 1. 最遅 LXC (i3-8100T) でキャリブレーション
python3 /opt/luna/datagen_cluster.py init /srv/luna/gen16 \
  --mode selfplay --chunks 650 --games-per-chunk 200 \
  --seed-base 1700000 --commit <HASH> \
  --calibrate --concurrency 4 \
  -- --depth 8 --nodes 2000000 --score-limit 16000 --hash 2

# 2. --calibrate を外し、確定した --games-per-chunk / --chunks で manifest.json 生成
python3 /opt/luna/datagen_cluster.py init /srv/luna/gen16 \
  --mode selfplay --chunks 260 --games-per-chunk 500 \
  --seed-base 1700000 --commit <HASH> \
  -- --depth 8 --nodes 2000000 --score-limit 16000 --hash 2

# 3. 各 LXC (i3-8100, kaby, i3-8100T) で世代切替＆再起動
sed -i 's|^LUNA_DIR=.*|LUNA_DIR=/srv/luna/gen16|' /etc/default/luna-worker
systemctl restart luna-worker
```

---

## 6. マージ後の学習・量子化・検証・対局コマンド

### 学習 (`runs/gen15`, RTX 4070 Ti `cuda:0`)
```powershell
.\.venv\Scripts\python.exe -m training.train --run runs/gen15 `
  --data data/gen15.bin --val-data data/holdout6.bin `
  --steps 9375 --score-weight 0.3 --lambda-score 0.7 `
  --save-every 3125 --keep-every 3125 --val-every 3125 `
  --log-every 500 --device cuda:0
```

### 量子化書き出し・ドリフトゲート・一致検証（3 時点一括）
```powershell
foreach ($s in 3125, 6250, 9375) {
  $ckpt = "runs/gen15/checkpoint-{0:D9}.pt" -f $s
  $net  = "nets/gen15-s{0}-g1.nnue" -f $s
  .\.venv\Scripts\python.exe -m training.serialize $ckpt $net --calibration data/gen15.bin
  .\.venv\Scripts\python.exe -m training.drift --checkpoint $ckpt --net $net --sfen data/tree-gen2.labelled.sfen --engine .\build-avx512\luna-shougi.exe
  .\.venv\Scripts\python.exe -m training.verify --engine .\build-avx512\luna-shougi.exe --net $net --sfen data/gen15.sfen --positions 300
}
```

### 対局測定 (`luna-match`)
```powershell
# 固定深さ 6・1,000 局 (12 並列、チェックポイント比較など)
.\build-avx512\luna-match.exe `
  --engine .\build-avx512\luna-shougi.exe --name gen15-s6250 --option EvalFile=nets/gen15-s6250-g1.nnue `
  --engine .\build-avx512\luna-shougi.exe --name gen14-s6250 --option EvalFile=nets/gen14-s6250-g1.nnue `
  --depth 6 --games 1000 --seed 1 --concurrency 12 --quiet

# 時間制 200ms/手・400 局 (8 並列、本番採用判定。別シード確認時は --seed 1001)
.\build-avx512\luna-match.exe `
  --engine .\build-avx512\luna-shougi.exe --name gen15-s6250 --option EvalFile=nets/gen15-s6250-g1.nnue `
  --engine .\build-avx512\luna-shougi.exe --name gen14-s6250 --option EvalFile=nets/gen14-s6250-g1.nnue `
  --movetime 200 --games 400 --seed 1 --concurrency 8 --quiet
```

### コミット前の文字チェック
```powershell
.\.venv\Scripts\python.exe tools/check_source_chars.py
```
