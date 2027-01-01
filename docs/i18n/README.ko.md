<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>평범한 CPU나 NVIDIA 그래픽 카드에서 빠르게 언어 모델을 서비스하세요.</b><br>OpenAI 방식의 API와 웹 채팅이 들어 있는 작은 프로그램 하나입니다. 따로 설치할 것이 없습니다.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <b>한국어</b> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="동시 사용자 8명: llama.cpp의 2.5배 속도" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="사용자 1명: llama.cpp의 1.8배 속도" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="긴 프롬프트의 첫 단어: llama.cpp의 약 절반 대기 시간" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="사용자 8명일 때 메모리: llama.cpp보다 44% 적음" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4비트, CPU 코어 1개. 저메모리 모드의 llama.cpp와 비교. <a href="../performance.md">측정 방법</a></sub></p>

- **함께할수록 빠릅니다.** 여러 요청을 같은 단계에서 계산하므로 사용자가 늘면 전체 속도도 올라갑니다.
- **작습니다.** 사용자 8명에게 답하는 동안 메모리 402 MB를 씁니다. 프로그램은 2 MB 파일 하나입니다.
- **그래픽 카드도 지원합니다.** `--gpu`를 붙이면 사용자 8명일 때 CUDA용 llama.cpp보다 2.1배 빠릅니다. 0.4.0 이상 버전이 필요합니다.
- **익숙합니다.** 스트리밍을 포함해 OpenAI 채팅 API를 따릅니다.
- **바로 쓸 수 있습니다.** 웹 채팅과 터미널 채팅이 포함되어 있습니다.

| RTX 4060 Laptop의 초당 토큰 수, 사용자 수별 | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

## 모델은 코드가 아니라 텍스트입니다

대부분의 서버는 모델 계열마다 새 프로그램 코드가 필요합니다. MojoServe는 단순한 수학 단계만 알고 있습니다. 짧은 텍스트인 레시피가 모델이 어떤 단계를 어떤 순서로 쓰는지 알려 줍니다.

1. **모델 파일을 읽습니다.** 표의 이름과 크기가 설계의 대부분을 보여 줍니다.
2. **파일에 없는 내용은 시험합니다.** 짧은 글로 선택지를 하나씩 시험하고 가장 잘 예측한 것을 남깁니다.
3. **레시피를 저장합니다.** 같은 레시피가 프로세서와 그래픽 카드에서 모두 실행됩니다.

Qwen2에서 Qwen3로 가는 데는 두 줄이면 됩니다:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

그래서 새 계열도 저희를 기다리지 않고 실행할 수 있고, 한 단계를 빠르게 하면 그 단계를 쓰는 모든 모델이 빨라집니다. 새로운 종류의 계산에만 새 코드가 필요합니다. [새 모델이 실행되는 과정](../new-models.md)

Jetson Orin Nano Super에서 `--gpu` 사용 시 초당 토큰 수:

| 모델 | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | 배율, 8 👤 |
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

## 빠른 시작

64비트 Linux, Windows 또는 macOS 컴퓨터(Intel, AMD, ARM)와 GGUF 형식의 모델이 필요합니다. 아래 명령은 Linux와 macOS 기준이며 작은 모델을 내려받습니다. [Windows 및 다른 설치 방법](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

http://127.0.0.1:8000 을 열어 채팅하거나 터미널에서 질문하세요:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "과일 세 가지를 말해 주세요."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="MojoServe 웹 채팅" width="80%"></picture>
</p>

## 문서

- [설치](../install.md): 다운로드, Docker, 빌드, 옵션
- [이전](../migration/README.md): llama.cpp, Ollama, vLLM, Python, 온라인 API에서 옮기기
- [API](../api.md): 주소, 요청 필드, 오류
- [성능](../performance.md): 전체 결과, 정확도, 방법
- [작동 원리](../how-it-works.md): 빠르고 작은 이유
- [새 모델](../new-models.md): MojoServe가 처음 보는 모델이 실행되는 과정
- [개발](../development.md): 테스트, 점검 도구, 구조
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## 제한 사항

그래픽 카드와 Qwen2 이외의 모델 계열에는 0.4.0 버전이 필요합니다. 아직 출시되지 않았지만 이 저장소에서 직접 빌드할 수 있습니다. 3B보다 큰 모델은 테스트하지 않았습니다. 비밀번호나 사용량 제한이 없으므로 인터넷에 공개하기 전에 앞단에 프록시를 두세요.

## 라이선스

[MIT](../../LICENSE)

<sub>이 문서는 번역본입니다. 내용이 다르면 영어판이 우선합니다.</sub>
