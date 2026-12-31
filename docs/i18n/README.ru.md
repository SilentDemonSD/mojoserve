<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Быстрый запуск языковых моделей на обычном процессоре или видеокарте NVIDIA.</b><br>Одна небольшая программа с API в стиле OpenAI и встроенным веб-чатом. Больше ничего устанавливать не нужно.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <b>Русский</b> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 пользователей сразу: в 2,5 раза быстрее llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 пользователь: в 1,8 раза быстрее llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Первое слово при длинном запросе: ожидание вдвое меньше, чем у llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="Память при 8 пользователях: на 44 % меньше, чем у llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4 бита, одно ядро процессора, в сравнении с llama.cpp в режиме экономии памяти. <a href="../performance.md">Как проводились измерения</a></sub></p>

- **Вместе быстрее.** Запросы вычисляются общими шагами, поэтому общая скорость растёт с числом пользователей.
- **Небольшой.** 402 МБ памяти при ответах 8 пользователям. Программа — это один файл размером 2 МБ.
- **Работает и на видеокарте.** С `--gpu` скорость для 8 пользователей в 2,1 раза выше, чем у llama.cpp с CUDA. Нужна версия 0.4.0 или новее.
- **Привычный.** Следует чат-API OpenAI, включая потоковую передачу.
- **Готов к работе.** Веб-чат и чат в терминале уже внутри.

| Токенов в секунду на RTX 4060 Laptop, по числу пользователей | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

| Токенов в секунду на Jetson Orin Nano Super, по числу пользователей | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **MojoServe `--gpu`** | **94** | **242** | **713** | **1112** |
| llama.cpp, CUDA | 68 | 164 | 220 | 497 |

## Быстрый старт

Нужны 64-разрядный компьютер с Linux, Windows или macOS на процессоре Intel, AMD или ARM и модель Qwen2 или Qwen2.5 в формате GGUF. Эти команды — для Linux и macOS, они скачают небольшую модель. [Windows и другие способы установки](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Откройте http://127.0.0.1:8000, чтобы начать чат, или задайте вопрос из терминала:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Назови три фрукта."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="Веб-чат MojoServe" width="80%"></picture>
</p>

## Документация

- [Установка](../install.md): загрузка, Docker, сборка, параметры
- [Переход](../migration/README.md): с llama.cpp, Ollama, vLLM, Python или онлайн-API
- [API](../api.md): адреса, поля запроса, ошибки
- [Производительность](../performance.md): все результаты, точность, методика
- [Как это работает](../how-it-works.md): за счёт чего он быстрый и небольшой
- [Разработка](../development.md): тесты, проверки, структура
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Ограничения

MojoServe запускает только модели типа Qwen2 на процессоре или одной видеокарте NVIDIA. Проверена лишь модель 0.5B. Пароля и ограничения нагрузки нет, поэтому поставьте перед сервером прокси, прежде чем открывать его в интернет.

## Лицензия

[MIT](../../LICENSE)

<sub>Это перевод. При расхождениях верна английская версия.</sub>
