<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>在普通 CPU 或 NVIDIA 显卡上快速运行语言模型服务。</b><br>一个小巧的程序，内置 OpenAI 风格的 API 和网页聊天，无需安装其他东西。</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <b>简体中文</b> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 个用户同时使用：速度是 llama.cpp 的 2.5 倍" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 个用户：速度是 llama.cpp 的 1.8 倍" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="长提示词的首个词：等待时间约为 llama.cpp 的一半" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="8 个用户时的内存：比 llama.cpp 少 44%" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B，4 位，单个 CPU 核心，对比低内存模式下的 llama.cpp。 <a href="../performance.md">测试方法</a></sub></p>

- **人越多，总速度越快。** 多个请求在同一步中一起计算，用户增加时总速度也会提高。
- **体积小。** 同时回答 8 个用户时占用 402 MB 内存。整个程序只是一个 2 MB 的文件。
- **也支持显卡。** 加上 `--gpu`，8 个用户同时使用时，速度是 CUDA 版 llama.cpp 的 2.1 倍。需要 0.4.0 或更新版本。
- **接口熟悉。** 遵循 OpenAI 的聊天 API，支持流式输出。
- **开箱即用。** 自带网页聊天和终端聊天。

| RTX 4060 Laptop 上每秒生成的 token 数，按用户数 | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

## 模型是文本，不是代码

大多数服务器每支持一个模型系列都要写新的程序代码。MojoServe 只认识简单的数学步骤。一段简短的文本，也就是“配方”，说明模型用哪些步骤、按什么顺序执行。

1. **读取模型文件。** 各个表的名称和大小已经说明了大部分结构。
2. **测试文件没有说明的部分。** 用一小段文字逐一尝试各个选项，保留预测最准的那个。
3. **保存配方。** 同一份配方既能在处理器上运行，也能在显卡上运行。

从 Qwen2 到 Qwen3 只需两行：

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

因此新的模型系列不必等我们就能运行，而我们每加快一个步骤，所有用到它的模型都会受益。只有全新的计算方式才需要新代码。 [新模型如何运行起来](../new-models.md)

Jetson Orin Nano Super 上使用 `--gpu` 时每秒生成的 token 数:

| 模型 | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | 倍数, 8 👤 |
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

## 快速开始

你需要一台 64 位的 Linux、Windows 或 macOS 电脑（Intel、AMD 或 ARM），以及一个 GGUF 格式的模型。以下命令适用于 Linux 和 macOS，并会下载一个小模型。 [Windows 及其他安装方式](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

打开 http://127.0.0.1:8000 开始聊天，或在终端里提问：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "说出三种水果。"}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="MojoServe 的网页聊天" width="80%"></picture>
</p>

## 文档

- [安装](../install.md): 下载、Docker、构建、选项
- [迁移](../migration/README.md): 从 llama.cpp、Ollama、vLLM、Python 或在线 API 迁移
- [API](../api.md): 地址、请求字段、错误
- [性能](../performance.md): 完整结果、准确度、方法
- [工作原理](../how-it-works.md): 为什么又快又小
- [新模型](../new-models.md): MojoServe 从未见过的模型如何运行
- [开发](../development.md): 测试、检查、项目结构
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## 限制

显卡支持和 Qwen2 以外的模型系列需要 0.4.0 版本。该版本尚未发布，但可以从本仓库自行构建。3B 以上的模型尚未测试。它没有密码，也没有用量限制，对外网开放前请在前面加一层代理。

## 许可证

[MIT](../../LICENSE)

<sub>本文为译文，如有出入，以英文版为准。</sub>
