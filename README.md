# st-OMR

Streamlitベースのマークシート読取アプリケーションです。PDFの各ページを画像化し、解答枠と塗りつぶされたマークを検出してCSVと検出画像PDFを出力します。

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run src/app.py
```

## マーク数設定

サイドバーの「各フレームのマーク数」には、表示中のページの検出枠内の画像から
推測した行数と列数が設定されます。推測は常に正しいとは限らないため、
プレビューを確認し、必要に応じて修正してください。推測できない場合は手入力します。
PDFや表示ページを変更すると再推測します。枠外のマークは対象外です。
一括処理では、現在入力されている設定を全ページに適用します。

```text
(4x10), (30x10), (30x10)
```

## テスト

```bash
python -m pip install pytest
pytest
```

`tests/fixtures/` の画像・PDFは、アプリのArUcoマーカー検出を検証します。
検出したマーカーと、やまぶき色のIDを描画した画像は `test-results/aruco/` に保存されます。
マーカーは長辺が1000px以下の画像で検出し、座標を元画像に戻します。
PDFはアプリと同じページ画像化処理を経由します。
フィクスチャを追加した場合は `tests/test_aruco.py` の期待マーカーも追加してください。
マーカーの組み合わせによる解答枠の検出も検証します。

### PyCharm

1. Settings → Project → Python Interpreter で `.venv/bin/python` を選び、同じ環境に `pytest` をインストールします。
2. Settings → Tools → Python Integrated Tools → Testing → Default test runner を `pytest` に設定します。
3. プロジェクトの `tests` ディレクトリを右クリックし、pytestで実行します。

以前の `test.py` や `unittest` を対象にした実行構成では検出できません。
必要に応じて Run → Edit Configurations で古い構成を削除し、
pytestの実行対象を `tests`、Working directoryをプロジェクトルートに設定してください。

## ライセンス

MIT License。詳細は [LICENSE](LICENSE) を参照してください。
