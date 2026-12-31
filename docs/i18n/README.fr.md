<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Des modèles de langage rapides sur un simple CPU ou une carte graphique NVIDIA.</b><br>Un seul petit programme avec une API de style OpenAI et un chat web intégré. Rien d'autre à installer.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <b>Français</b> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 utilisateurs à la fois : 2,5 fois la vitesse de llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 utilisateur : 1,8 fois la vitesse de llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Premier mot d'un long texte : deux fois moins d'attente que llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="Mémoire avec 8 utilisateurs : 44 % de moins que llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4 bits, sur un cœur de CPU, face à llama.cpp en mode économe en mémoire. <a href="../performance.md">Méthode de mesure</a></sub></p>

- **Plus rapide à plusieurs.** Les requêtes sont calculées par étapes communes : la vitesse totale augmente avec le nombre d'utilisateurs.
- **Petit.** 402 Mo de mémoire en répondant à 8 utilisateurs. Le programme tient dans un seul fichier de 2 Mo.
- **Aussi sur une carte graphique.** Avec `--gpu`, 8 utilisateurs obtiennent 2,1 fois la vitesse de llama.cpp avec CUDA. Nécessite la version 0.4.0 ou une version plus récente.
- **Familier.** Suit l'API de chat d'OpenAI, streaming compris.
- **Prêt à l'emploi.** Un chat web et un chat dans le terminal sont inclus.

| Tokens par seconde sur une RTX 4060 Laptop, selon le nombre d'utilisateurs | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

| Tokens par seconde sur un Jetson Orin Nano Super, selon le nombre d'utilisateurs | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **MojoServe `--gpu`** | **94** | **242** | **713** | **1112** |
| llama.cpp, CUDA | 68 | 164 | 220 | 497 |

## Démarrage rapide

Il vous faut un ordinateur 64 bits sous Linux, Windows ou macOS, avec un processeur Intel, AMD ou ARM, et un modèle Qwen2 ou Qwen2.5 au format GGUF. Ces commandes sont pour Linux et macOS et téléchargent un petit modèle. [Windows et autres façons d'installer](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Ouvrez http://127.0.0.1:8000 pour discuter, ou posez une question depuis le terminal :

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Cite trois fruits."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="Le chat web de MojoServe" width="80%"></picture>
</p>

## Documentation

- [Installation](../install.md): téléchargement, Docker, compilation, options
- [Migration](../migration/README.md): venir de llama.cpp, Ollama, vLLM, Python ou d'une API en ligne
- [API](../api.md): adresses, champs, erreurs
- [Performances](../performance.md): résultats complets, précision, méthode
- [Fonctionnement](../how-it-works.md): ce qui le rend rapide et petit
- [Développement](../development.md): tests, vérifications, structure
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Limites

MojoServe n'exécute que des modèles de type Qwen2, sur CPU ou sur une carte graphique NVIDIA, et seul le modèle 0.5B a été testé. Il n'a ni mot de passe ni limite d'utilisation : placez un proxy devant avant de l'ouvrir à Internet.

## Licence

[MIT](../../LICENSE)

<sub>Ceci est une traduction. En cas de différence, la version anglaise fait foi.</sub>
