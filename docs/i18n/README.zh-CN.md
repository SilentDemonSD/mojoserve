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

| Jetson Orin Nano Super 上每秒生成的 token 数，按用户数 | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **MojoServe `--gpu`** | **94** | **242** | **713** | **1112** |
| llama.cpp, CUDA | 68 | 164 | 220 | 497 |

## 快速开始

你需要一台 64 位的 Linux、Windows 或 macOS 电脑（Intel、AMD 或 ARM），以及 GGUF 格式的 Qwen2 或 Qwen2.5 模型。以下命令适用于 Linux 和 macOS，并会下载一个小模型。 [Windows 及其他安装方式](../install.md)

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
- [开发](../development.md): 测试、检查、项目结构
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## 限制

MojoServe 可以在 CPU 或一块 NVIDIA 显卡上运行 Qwen2 类模型，目前只测试过 0.5B 模型。它没有密码，也没有用量限制，对外网开放前请在前面加一层代理。

## 许可证

[MIT](../../LICENSE)

<sub>本文为译文，如有出入，以英文版为准。</sub>
