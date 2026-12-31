<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>普通の CPU や NVIDIA のグラフィックボードで、言語モデルを高速に提供。</b><br>OpenAI 形式の API とウェブチャットを内蔵した小さなプログラムです。ほかに何もインストールする必要はありません。</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <b>日本語</b> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="同時 8 ユーザー：llama.cpp の 2.5 倍の速度" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 ユーザー：llama.cpp の 1.8 倍の速度" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="長いプロンプトの最初の単語：llama.cpp の約半分の待ち時間" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="8 ユーザー時のメモリ：llama.cpp より 44% 少ない" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B、4 ビット、CPU 1 コア。省メモリ設定の llama.cpp と比較。 <a href="../performance.md">測定方法</a></sub></p>

- **まとめて速い。** 複数のリクエストを同じステップで計算するため、ユーザーが増えるほど合計速度が上がります。
- **小さい。** 8 ユーザーに応答中のメモリは 402 MB。プログラムは 2 MB のファイル 1 つです。
- **グラフィックボードにも対応。** `--gpu` を付けると、8 ユーザー時の速度は CUDA 版 llama.cpp の 2.1 倍です。バージョン 0.4.0 以降が必要です。
- **なじみやすい。** ストリーミングを含め、OpenAI のチャット API に沿っています。
- **すぐに使える。** ウェブチャットとターミナルチャットが付属しています。

| RTX 4060 Laptop での 1 秒あたりのトークン数（ユーザー数別） | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

| Jetson Orin Nano Super での 1 秒あたりのトークン数（ユーザー数別） | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **MojoServe `--gpu`** | **94** | **242** | **713** | **1112** |
| llama.cpp, CUDA | 68 | 164 | 220 | 497 |

## クイックスタート

64 ビットの Linux、Windows、macOS（Intel、AMD、ARM）と、GGUF 形式の Qwen2 または Qwen2.5 モデルが必要です。次のコマンドは Linux と macOS 用で、小さなモデルをダウンロードします。 [Windows とその他のインストール方法](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

http://127.0.0.1:8000 を開いてチャットするか、ターミナルから質問します：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "果物を三つ挙げてください。"}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="MojoServe のウェブチャット" width="80%"></picture>
</p>

## ドキュメント

- [インストール](../install.md): ダウンロード、Docker、ビルド、オプション
- [移行](../migration/README.md): llama.cpp、Ollama、vLLM、Python、オンライン API からの移行
- [API](../api.md): アドレス、リクエスト項目、エラー
- [性能](../performance.md): 全結果、精度、測定方法
- [仕組み](../how-it-works.md): 速くて小さい理由
- [開発](../development.md): テスト、確認用ツール、構成
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## 制限

MojoServe は Qwen2 系モデルを CPU または 1 枚の NVIDIA グラフィックボードで実行します。動作確認済みなのは 0.5B モデルだけです。パスワードも利用制限もないため、インターネットに公開する前にプロキシを前に置いてください。

## ライセンス

[MIT](../../LICENSE)

<sub>これは翻訳です。内容が異なる場合は英語版が優先されます。</sub>
