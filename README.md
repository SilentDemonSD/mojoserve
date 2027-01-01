<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg"><img src="docs/assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Fast language model serving on an ordinary CPU or an NVIDIA graphics card.</b><br>One small program with an OpenAI-style API and a web chat built in. Nothing else to install.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><b>English</b> · <a href="docs/i18n/README.zh-CN.md">简体中文</a> · <a href="docs/i18n/README.ja.md">日本語</a> · <a href="docs/i18n/README.ko.md">한국어</a> · <a href="docs/i18n/README.es.md">Español</a> · <a href="docs/i18n/README.pt-BR.md">Português</a> · <a href="docs/i18n/README.fr.md">Français</a> · <a href="docs/i18n/README.de.md">Deutsch</a> · <a href="docs/i18n/README.ru.md">Русский</a> · <a href="docs/i18n/README.ar.md">العربية</a> · <a href="docs/i18n/README.tr.md">Türkçe</a> · <a href="docs/i18n/README.vi.md">Tiếng&nbsp;Việt</a> · <a href="docs/i18n/README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/card-eight-users-dark.svg"><img src="docs/assets/card-eight-users-light.svg" alt="8 users at once: 2.5x faster than llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/card-one-user-dark.svg"><img src="docs/assets/card-one-user-light.svg" alt="1 user: 1.8x faster than llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/card-first-word-dark.svg"><img src="docs/assets/card-first-word-light.svg" alt="First word of a long prompt: 2x sooner than llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/card-memory-dark.svg"><img src="docs/assets/card-memory-light.svg" alt="Memory with 8 users: 44% less than llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4-bit, on one CPU core, against llama.cpp in its low-memory mode. <a href="docs/performance.md">How it was measured</a></sub></p>

- **Faster together.** Requests are computed in shared steps, so total speed grows as users join.
- **Small.** 402 MB of memory while answering 8 users. The program is one 2 MB file.
- **On a graphics card too.** With `--gpu`, 8 users get 2.1x the speed of llama.cpp with CUDA. Needs version 0.4.0 or newer.
- **Familiar.** Follows OpenAI's chat API, including streaming.
- **Ready to use.** A web chat and a terminal chat are included.

| Tokens per second on an RTX 4060 Laptop, by number of users | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

## Models are text, not code

Most servers need new program code for every model family. MojoServe knows only simple maths steps. A short text, the recipe, says which steps a model uses and in which order.

1. **It reads the model file.** The names and sizes of the tables show most of the design.
2. **It tests what the file does not say.** It tries each option on a short text and keeps the one that predicts best.
3. **It saves the recipe.** The same recipe runs on the processor and on the graphics card.

From Qwen2 to Qwen3 takes two lines:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

So a new family can run without waiting for us, and every step we speed up helps all models that use it. Only a new kind of calculation needs new code. [How a new model gets running](docs/new-models.md)

Tokens per second on a Jetson Orin Nano Super with `--gpu`:

| Model | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | Faster, 8 👤 |
|---|---|---|---|---|---|
| Qwen2.5 0.5B | **88** | 68 | **648** | 219 | **2.9x** |
| Qwen3.5 0.8B | **50** | 30 | **289** | 144 | **2.0x** |
| Qwen3 0.6B | **65** | 38 | **342** | 179 | **1.9x** |
| Llama 3.2 1B | **40** | 34 | **305** | 254 | **1.2x** |
| Granite 4 350M | **98** | 56 | **644** | 275 | **2.3x** |
| Gemma 3 270M | **119** | 87 | **739** | 228 | **3.2x** |
| LFM2 350M | **113** | 66 | **733** | 344 | **2.1x** |
| Granite 4 hybrid 350M | **77** | 62 | **396** | 149 | **2.6x** |
| Falcon-H1 0.5B | **53** | 38 | **280** | 128 | **2.1x** |

## Quick start

You need a 64-bit Linux, Windows or macOS computer, on Intel, AMD or ARM, and a model in GGUF format. These commands are for Linux and macOS and download a small model. [Windows and other ways to install](docs/install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Open http://127.0.0.1:8000 to chat, or ask from the terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three fruits."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/chat-dark.png"><img src="docs/assets/chat-light.png" alt="The web chat in MojoServe" width="80%"></picture>
</p>

## Documentation

- [Install](docs/install.md): download, Docker, building, options
- [Migration](docs/migration/README.md): moving from llama.cpp, Ollama, vLLM, Python or online APIs
- [API](docs/api.md): addresses, request fields, errors
- [Performance](docs/performance.md): full results, accuracy, method
- [How it works](docs/how-it-works.md): what makes it fast and small
- [New models](docs/new-models.md): how a model MojoServe has never seen gets running
- [Development](docs/development.md): tests, checks, project layout
- [AGENTS.md](AGENTS.md), [llms.txt](llms.txt)

## Limits

Graphics cards and model families other than Qwen2 need version 0.4.0. It is not released yet, but you can build it from this repository. Nothing above 3B has been tested. There is no password or usage limit, so put a proxy in front before opening it to the internet.

## License

[MIT](LICENSE)
