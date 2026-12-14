# strata-ocr

Windows 環境でローカル LLM サーバー（**Strata + Qwen4-35B-A3B**）を使い、日本語の書籍・印刷物画像を高精度かつ安定して自動 OCR する Python CLI ツールおよびワンクリック実行用 Windows バッチファイル一式です。

12GB VRAM / 16GB RAM 環境での安定動作を前提に、検証済みの Strata 起動パラメータ（`--kv int8`, `--vision cpu`, `--parallel 1`, `--set STRATA_RESIDENT_HEADROOM_GIB=2.5`, `--set STRATA_ARENA_RAM_WAIT_S=0` 等）で自動起動・モデル切替を行い、直列処理（`concurrency = 1`）・OpenCC 漢字正規化・異常検出＆1回自動リトライ・`merged.md` 結合・2モデル比較レポート生成まで一気通貫で実行します。

---

## 主な特徴

- **Strata 自動起動・ヘルスチェック待機・モデル切替**
  - 対応モデル:
    - `ud-iq3_xxs`（デフォルト）
    - `iq3_xxs`（ISTA-DASLab GSQ-RCO-IQ3_XXS）
  - `STRATA_*` を含む全設定を `--set` 引数で渡し、OpenAI 互換 API（デフォルト `http://127.0.0.1:8080/v1/models`）が応答可能になるまで自動待機します。
  - `--no-launch` により、すでに起動済みの Strata サーバーへ直接接続することも可能です。
- **幅広い画像形式と前処理**
  - `.heic`, `.heif`, `.jpg`, `.jpeg`, `.png`, `.webp` に対応（`pillow-heif` + `Pillow`）。
  - EXIF の向き補正（`exif_transpose`）と、長辺上限（デフォルト `2048px`）の自動リサイズを実施します。
- **出力管理と結合**
  - 画像 1 枚につき同名の `.txt` を出力。既存 `.txt` があるページは自動スキップし（`--overwrite` で上書き可）、中断後の再開も容易です。
  - 処理完了後、フォルダ内の全 `.txt` を自然順（`page2` → `page10`）で結合した `merged.md` を生成します（`--no-merge` で無効化可）。
- **OpenCC 正規化・異常検出・1回自動リトライ**
  - OpenCC で `s2t` → `t2jp` の順に簡体字を日本の漢字（新字体）へ正規化します。
  - 変換後も簡体字が残存している場合や、同一フレーズの無限繰り返し（出力崩壊）・空出力を検出します。
  - 異常検出時は、プロンプトとサンプリングパラメータを調整して**自動で 1 回だけリトライ**し、リトライ実施の有無・異常種別・解消結果をコンソールログと `report.json` の両方に明記します。
- **2モデル比較実験（`compare` コマンド）**
  - `ud-iq3_xxs` と `iq3_xxs` を順番に自動再起動しながら実行し、モデル別サブフォルダに出力を保存します。
  - 速度指標（総処理時間・平均秒/枚・平均文字数/秒・`tok/s`）・異常/リトライ件数・画像ごとの一覧・出力テキスト差分サマリーをまとめた `compare_report.md` と `compare_report.json` を生成します。

---

## 動作環境・前提条件

- OS: Windows 10 / 11（64bit 推奨）
- Python: 3.10 以上（Windows Store / python.org 公式版）
- Strata CLI: `strata` コマンドが PATH に通っていること（または `--strata-bin` で実行パスを指定可能）
  - 対象ファミリー `qwen4-35b-a3b` およびモデル `ud-iq3_xxs` / `iq3_xxs` が利用可能であること
- 推奨ハードウェア: VRAM 12GB / システム RAM 16GB 以上

---

## セットアップ手順（Windows）

PowerShell またはコマンドプロンプトでリポジトリ直下に移動し、仮想環境 `.venv` を作成して依存パッケージをインストールします。

```bat
git clone https://github.com/yakitori1129/strata-ocr.git
cd strata-ocr

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

任意で開発・テスト用にパッケージと `pytest` をインストールする場合は以下を実行してください。

```bat
pip install -e .[dev]
```

> **補足**: ルート直下の `run_ocr.bat` / `run_compare.bat` は `.venv\Scripts\python.exe` を自動検出して優先使用するため、`.venv` を作成しておくとワンクリックで動作します。

---

## ワンクリック実行用バッチファイルの使い方

ルート直下に 2 つの Windows バッチファイル（UTF-8 / CRLF / `chcp 65001` 対応）を配置しています。

### 1. `run_ocr.bat`（単一モデル OCR 実行）

- **ドラッグ＆ドロップ起動**:
  1. エクスプローラーで画像が入ったフォルダを `run_ocr.bat` にドラッグ＆ドロップします。
  2. モデル選択メニューで `1: ud-iq3_xxs` または `2: iq3_xxs` を選択します。
  3. サーバー起動方式で `1: 自動起動・切替` または `2: 起動済みサーバーに接続 (--no-launch)` を選択します。
- **ダブルクリック起動**:
  1. `run_ocr.bat` をダブルクリックします。
  2. `[1] Windows フォルダ選択ダイアログを開く`（PowerShell によるフォルダ選択ウィンドウ）または `[2] フォルダパスを手入力する` で対象フォルダを指定します。
  3. モデルとサーバー起動方式を選ぶと OCR が開始され、終了時は結果を確認できるよう `pause` で停止します。

### 2. `run_compare.bat`（2モデル比較実験）

- `run_ocr.bat` と同様に、**フォルダのドラッグ＆ドロップ** または **ダブルクリック起動（ダイアログ / パス手入力）** で対象フォルダを指定します。
- `ud-iq3_xxs` と `iq3_xxs` を自動切替で順番に実行し、対象フォルダ内に `ud-iq3_xxs/`、`iq3_xxs/`、`compare_report.md`、`compare_report.json` を生成します。

---

## CLI の使い方とオプション一覧

仮想環境を有効化した状態、または `.venv\Scripts\python.exe` を使って直接 CLI を実行できます。

### 基本コマンド例

```bat
rem デフォルトモデル (ud-iq3_xxs) でフォルダ内画像を OCR
python -m strata_ocr ocr "C:\books\scan01"

rem iq3_xxs モデルを指定し、長辺上限 1600px・既存 .txt を上書きして実行
python -m strata_ocr ocr "C:\books\scan01" --model iq3_xxs --max-edge 1600 --overwrite

rem すでに起動済みの Strata サーバーへ接続して実行
python -m strata_ocr ocr "C:\books\scan01" --no-launch

rem 出力先を別フォルダにして merged.md 生成をスキップ
python -m strata_ocr ocr "C:\books\scan01" -o "C:\books\out01" --no-merge

rem 2モデル比較実験を実行
python -m strata_ocr compare "C:\books\scan01" -o "C:\books\compare01"
```

### `ocr` サブコマンド オプション一覧

| オプション | デフォルト値 | 説明 |
| --- | --- | --- |
| `input_dir` | （必須） | OCR 対象画像が入ったフォルダパス |
| `-o`, `--output-dir` | 入力フォルダと同じ | `.txt` / `merged.md` / `report.json` の出力先フォルダ |
| `--model` | `ud-iq3_xxs` | 使用モデル（`ud-iq3_xxs` または `iq3_xxs`） |
| `--api-base` | `http://127.0.0.1:8080/v1` | Strata の OpenAI 互換 API ベース URL |
| `--api-model` | 自動判定 | API リクエストに指定する `model` 名を上書き |
| `--api-key` | なし | API キーが必要な場合に指定 |
| `--strata-bin` | `strata` | `strata` 実行ファイルのコマンド名またはフルパス |
| `--no-launch` | `False` | Strata の自動起動をスキップし既存サーバーに接続 |
| `--overwrite` | `False` | 既存の `.txt` ファイルがあっても上書き実行 |
| `--no-merge` | `False` | 全ページ `.txt` の結合（`merged.md`）を無効化 |
| `--max-edge` | `2048` | 自動リサイズ時の画像長辺上限 px（`0` でリサイズ無効） |
| `--image-format` | `jpeg` | API 送信時の画像形式（`jpeg` または `png`） |
| `--jpeg-quality` | `92` | JPEG 送信品質（1–100） |
| `--max-tokens` | `4096` | 1 ページあたりの最大生成トークン数 |
| `--startup-timeout` | `300` | Strata 起動後のヘルスチェック待機上限（秒） |
| `--request-timeout` | `300` | 1 画像あたりの API タイムアウト（秒） |
| `--recursive` | `False` | サブフォルダ内の画像も再帰的に探索 |
| `-v`, `--verbose` | `False` | 詳細ログ（DEBUG）を表示 |

### `compare` サブコマンド オプション一覧

`--model` を除き、`ocr` と同じ共通オプション（`-o/--output-dir`, `--api-base`, `--no-launch`, `--overwrite`, `--no-merge`, `--max-edge`, `--recursive` 等）をすべて利用できます。

---

## 出力ファイル構成

### `ocr` 実行時（出力フォルダ内）

```text
output_dir/
├── page_001.txt
├── page_002.txt
├── ...
├── merged.md                 # 自然順で全 .txt を結合（--no-merge 時は生成なし）
├── report.json               # 処理時間・異常検出・リトライ実施/解消結果・トークン統計
└── strata_launch_<model>.log # Strata 起動ログ
```

### `compare` 実行時（出力ルート配下）

```text
output_dir/
├── ud-iq3_xxs/
│   ├── page_001.txt
│   ├── merged.md
│   └── report.json
├── iq3_xxs/
│   ├── page_001.txt
│   ├── merged.md
│   └── report.json
├── compare_report.md         # 2モデル比較サマリー＆差分レポート（Markdown）
└── compare_report.json       # 比較用構造化データ（JSON）
```

---

## Strata 起動コマンド仕様

自動起動時は Windows 環境で検証済みの以下コマンドをそのまま使用し、`STRATA_*` 設定もすべて `--set` 引数として渡します。

```text
strata launch --family qwen4-35b-a3b --model <MODEL> --drafting dflash2 --kv int8 --parallel 1 --context 16384 --vision cpu --set thinking=off --set conversation-cache-mib=256 --set prefill=auto --set draft-conf=0.5 --set STRATA_RESIDENT_HEADROOM_GIB=2.5 --set STRATA_ARENA_RAM_WAIT_S=0 --tune skip --restart
```

---

## テストの実行

GPU や Strata 本体がインストールされていない環境でも、Strata 起動および OpenAI 互換 API をモック化した単体テストを実行できます。

```bash
python -m pytest -v
```