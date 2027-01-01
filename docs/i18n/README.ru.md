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

## Модели — это текст, а не код

Большинству серверов для каждого семейства моделей нужен новый программный код. MojoServe знает только простые математические шаги. Короткий текст, рецепт, говорит, какие шаги использует модель и в каком порядке.

1. **Читает файл модели.** Имена и размеры таблиц раскрывают почти всё устройство.
2. **Проверяет то, чего нет в файле.** Пробует каждый вариант на коротком тексте и оставляет тот, что предсказывает лучше всех.
3. **Сохраняет рецепт.** Один и тот же рецепт работает на процессоре и на видеокарте.

Qwen3 отличается от Qwen2 двумя строками:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

Поэтому новое семейство может заработать, не дожидаясь нас, а каждый ускоренный шаг помогает всем моделям, которые его используют. Новый код нужен только для нового вида вычислений. [Как запускается новая модель](../new-models.md)

Токенов в секунду на Jetson Orin Nano Super с `--gpu`:

| Модель | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | Быстрее, 8 👤 |
|---|---|---|---|---|---|
| Qwen2.5 0.5B | **88** | 68 | **648** | 219 | **2.9x** |
| Qwen3.5 0.8B | **50** | 30 | **289** | 144 | **2.0x** |
| Qwen3 0.6B | **65** | 38 | **342** | 179 | **1.9x** |
| Llama 3.2 1B | **40** | 34 | **305** | 254 | **1.2x** |
| Granite 4 350M | **98** | 56 | **644** | 275 | **2.3x** |
| Gemma 3 270M | **119** | 87 | **739** | 228 | **3.2x** |
| LFM2 350M | **113** | 66 | **733** | 344 | **2.1x** |
| Granite 4 hybrid 350M | **77** | 62 | **396** | 149 | **2.6x** |

## Быстрый старт

Нужны 64-разрядный компьютер с Linux, Windows или macOS на процессоре Intel, AMD или ARM и модель в формате GGUF. Эти команды — для Linux и macOS, они скачают небольшую модель. [Windows и другие способы установки](../install.md)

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
- [Новые модели](../new-models.md): как запускается модель, которую MojoServe никогда не видел
- [Разработка](../development.md): тесты, проверки, структура
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Ограничения

Для видеокарт и семейств моделей, кроме Qwen2, нужна версия 0.4.0. Она ещё не выпущена, но её можно собрать из этого репозитория. Модели со смесью экспертов работают только на процессоре, а модели крупнее 3B не проверялись. Пароля и ограничения нагрузки нет, поэтому поставьте перед сервером прокси, прежде чем открывать его в интернет.

## Лицензия

[MIT](../../LICENSE)

<sub>Это перевод. При расхождениях верна английская версия.</sub>
