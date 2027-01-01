<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Schnelle Sprachmodelle auf einer gewöhnlichen CPU oder einer NVIDIA-Grafikkarte.</b><br>Ein einziges kleines Programm mit einer API im OpenAI-Stil und eingebautem Web-Chat. Sonst ist nichts zu installieren.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <b>Deutsch</b> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 Nutzer gleichzeitig: 2,5-mal so schnell wie llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 Nutzer: 1,8-mal so schnell wie llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Erstes Wort bei langem Text: halb so lange Wartezeit wie bei llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="Speicher bei 8 Nutzern: 44 % weniger als llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4 Bit, auf einem CPU-Kern, verglichen mit llama.cpp im speichersparenden Modus. <a href="../performance.md">So wurde gemessen</a></sub></p>

- **Gemeinsam schneller.** Anfragen werden in gemeinsamen Schritten berechnet, daher steigt das Gesamttempo mit der Zahl der Nutzer.
- **Klein.** 402 MB Speicher bei Antworten für 8 Nutzer. Das Programm ist eine einzige Datei mit 2 MB.
- **Auch auf der Grafikkarte.** Mit `--gpu` bekommen 8 Nutzer die 2,1-fache Geschwindigkeit von llama.cpp mit CUDA. Benötigt Version 0.4.0 oder neuer.
- **Vertraut.** Folgt der Chat-API von OpenAI, einschließlich Streaming.
- **Sofort nutzbar.** Ein Web-Chat und ein Terminal-Chat sind dabei.

| Tokens pro Sekunde auf einer RTX 4060 Laptop, nach Zahl der Nutzer | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

## Modelle sind Text, kein Code

Die meisten Server brauchen für jede Modellfamilie neuen Programmcode. MojoServe kennt nur einfache Rechenschritte. Ein kurzer Text, das Rezept, sagt, welche Schritte ein Modell nutzt und in welcher Reihenfolge.

1. **Es liest die Modelldatei.** Namen und Größen der Tabellen zeigen den größten Teil des Aufbaus.
2. **Es testet, was die Datei nicht verrät.** Es probiert jede Möglichkeit an einem kurzen Text aus und behält die mit der besten Vorhersage.
3. **Es speichert das Rezept.** Dasselbe Rezept läuft auf dem Prozessor und auf der Grafikkarte.

Von Qwen2 zu Qwen3 sind es zwei Zeilen:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

So kann eine neue Familie laufen, ohne auf uns zu warten, und jeder schnellere Schritt hilft allen Modellen, die ihn nutzen. Nur eine neue Art von Berechnung braucht neuen Code. [So kommt ein neues Modell zum Laufen](../new-models.md)

Tokens pro Sekunde auf einem Jetson Orin Nano Super mit `--gpu`:

| Modell | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | Schneller, 8 👤 |
|---|---|---|---|---|---|
| Qwen2.5 0.5B | **88** | 68 | **648** | 219 | **2.9x** |
| Qwen3.5 0.8B | **50** | 30 | **289** | 144 | **2.0x** |
| Qwen3 0.6B | **65** | 38 | **342** | 179 | **1.9x** |
| Llama 3.2 1B | **40** | 34 | **305** | 254 | **1.2x** |
| Granite 4 350M | **98** | 56 | **644** | 275 | **2.3x** |
| Gemma 3 270M | **119** | 87 | **739** | 228 | **3.2x** |
| LFM2 350M | **113** | 66 | **733** | 344 | **2.1x** |
| Granite 4 hybrid 350M | **77** | 62 | **396** | 149 | **2.6x** |

## Schnellstart

Du brauchst einen 64-Bit-Rechner mit Linux, Windows oder macOS und einem Prozessor von Intel, AMD oder ARM sowie ein Modell im GGUF-Format. Diese Befehle sind für Linux und macOS und laden ein kleines Modell herunter. [Windows und andere Installationswege](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Öffne http://127.0.0.1:8000 zum Chatten oder frag im Terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Nenne drei Früchte."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="Der Web-Chat von MojoServe" width="80%"></picture>
</p>

## Dokumentation

- [Installation](../install.md): Download, Docker, Bauen, Optionen
- [Umstieg](../migration/README.md): von llama.cpp, Ollama, vLLM, Python oder Online-APIs
- [API](../api.md): Adressen, Felder, Fehler
- [Leistung](../performance.md): alle Ergebnisse, Genauigkeit, Methode
- [Funktionsweise](../how-it-works.md): was es schnell und klein macht
- [Neue Modelle](../new-models.md): wie ein Modell läuft, das MojoServe noch nie gesehen hat
- [Entwicklung](../development.md): Tests, Prüfungen, Aufbau
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Grenzen

Grafikkarten und andere Modellfamilien als Qwen2 brauchen Version 0.4.0. Sie ist noch nicht veröffentlicht, lässt sich aber aus diesem Repository bauen. Mixture-of-Experts-Modelle laufen nur auf dem Prozessor, und über 3B wurde nichts getestet. Es gibt weder Passwort noch Nutzungslimit, also schalte einen Proxy davor, bevor du es ins Internet stellst.

## Lizenz

[MIT](../../LICENSE)

<sub>Dies ist eine Übersetzung. Bei Abweichungen gilt die englische Fassung.</sub>
