<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Modelos de lenguaje rápidos en una CPU corriente o una tarjeta gráfica NVIDIA.</b><br>Un solo programa pequeño con una API al estilo de OpenAI y un chat web incluido. No hay que instalar nada más.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <b>Español</b> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 usuarios a la vez: 2,5 veces la velocidad de llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 usuario: 1,8 veces la velocidad de llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Primera palabra con un texto largo: la mitad de espera que llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="Memoria con 8 usuarios: un 44 % menos que llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4 bits, en un núcleo de CPU, frente a llama.cpp en su modo de poca memoria. <a href="../performance.md">Cómo se midió</a></sub></p>

- **Más rápido en grupo.** Las peticiones se calculan en pasos compartidos, así que la velocidad total crece al sumarse usuarios.
- **Pequeño.** 402 MB de memoria al responder a 8 usuarios. El programa es un único archivo de 2 MB.
- **También en una tarjeta gráfica.** Con `--gpu`, 8 usuarios obtienen 2,1 veces la velocidad de llama.cpp con CUDA. Requiere la versión 0.4.0 o posterior.
- **Familiar.** Sigue la API de chat de OpenAI, incluido el streaming.
- **Listo para usar.** Incluye un chat web y un chat en la terminal.

| Tokens por segundo en una RTX 4060 Laptop, según el número de usuarios | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

| Tokens por segundo en un Jetson Orin Nano Super, según el número de usuarios | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **MojoServe `--gpu`** | **94** | **242** | **713** | **1112** |
| llama.cpp, CUDA | 68 | 164 | 220 | 497 |

## Inicio rápido

Necesitas un equipo de 64 bits con Linux, Windows o macOS, con procesador Intel, AMD o ARM, y un modelo Qwen2 o Qwen2.5 en formato GGUF. Estos comandos son para Linux y macOS y descargan un modelo pequeño. [Windows y otras formas de instalar](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Abre http://127.0.0.1:8000 para chatear, o pregunta desde la terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Nombra tres frutas."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="El chat web de MojoServe" width="80%"></picture>
</p>

## Documentación

- [Instalación](../install.md): descarga, Docker, compilación, opciones
- [Migración](../migration/README.md): pasar desde llama.cpp, Ollama, vLLM, Python o API en línea
- [API](../api.md): direcciones, campos, errores
- [Rendimiento](../performance.md): resultados completos, precisión, método
- [Cómo funciona](../how-it-works.md): qué lo hace rápido y pequeño
- [Desarrollo](../development.md): pruebas, comprobaciones, estructura
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Límites

MojoServe solo ejecuta modelos de tipo Qwen2 en CPU o en una tarjeta gráfica NVIDIA, y solo se ha probado el de 0.5B. No tiene contraseña ni límite de uso, así que pon un proxy delante antes de abrirlo a internet.

## Licencia

[MIT](../../LICENSE)

<sub>Esto es una traducción. Si hay diferencias, vale la versión en inglés.</sub>
