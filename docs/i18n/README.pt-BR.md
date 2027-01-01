<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Modelos de linguagem rápidos em uma CPU comum ou em uma placa de vídeo NVIDIA.</b><br>Um único programa pequeno com uma API no estilo da OpenAI e um chat web incluído. Nada mais para instalar.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <b>Português</b> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 usuários ao mesmo tempo: 2,5 vezes a velocidade do llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 usuário: 1,8 vez a velocidade do llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Primeira palavra com texto longo: metade da espera do llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="Memória com 8 usuários: 44% menos que o llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4 bits, em um núcleo de CPU, contra o llama.cpp no modo de pouca memória. <a href="../performance.md">Como foi medido</a></sub></p>

- **Mais rápido em grupo.** Os pedidos são calculados em etapas compartilhadas, então a velocidade total cresce com mais usuários.
- **Pequeno.** 402 MB de memória ao responder a 8 usuários. O programa é um único arquivo de 2 MB.
- **Também em uma placa de vídeo.** Com `--gpu`, 8 usuários têm 2,1 vezes a velocidade do llama.cpp com CUDA. Requer a versão 0.4.0 ou mais recente.
- **Familiar.** Segue a API de chat da OpenAI, incluindo streaming.
- **Pronto para usar.** Inclui um chat web e um chat no terminal.

| Tokens por segundo em uma RTX 4060 Laptop, por número de usuários | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

## Modelos são texto, não código

A maioria dos servidores precisa de código novo para cada família de modelos. O MojoServe conhece apenas passos matemáticos simples. Um texto curto, a receita, diz quais passos o modelo usa e em que ordem.

1. **Ele lê o arquivo do modelo.** Os nomes e tamanhos das tabelas mostram a maior parte do projeto.
2. **Ele testa o que o arquivo não diz.** Experimenta cada opção em um texto curto e fica com a que prevê melhor.
3. **Ele salva a receita.** A mesma receita roda no processador e na placa de vídeo.

Do Qwen2 ao Qwen3 são duas linhas:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

Assim, uma família nova pode rodar sem esperar por nós, e cada passo que aceleramos ajuda todos os modelos que o usam. Só um novo tipo de cálculo precisa de código novo. [Como um modelo novo começa a rodar](../new-models.md)

Tokens por segundo em um Jetson Orin Nano Super com `--gpu`:

| Modelo | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | Ganho, 8 👤 |
|---|---|---|---|---|---|
| Qwen2.5 0.5B | **88** | 68 | **648** | 219 | **2.9x** |
| Qwen3.5 0.8B | **50** | 30 | **289** | 144 | **2.0x** |
| Qwen3 0.6B | **65** | 38 | **342** | 179 | **1.9x** |
| Llama 3.2 1B | **40** | 34 | **305** | 254 | **1.2x** |
| Granite 4 350M | **98** | 56 | **644** | 275 | **2.3x** |
| Gemma 3 270M | **119** | 87 | **739** | 228 | **3.2x** |
| LFM2 350M | **113** | 66 | **733** | 344 | **2.1x** |
| Granite 4 hybrid 350M | **77** | 62 | **396** | 149 | **2.6x** |

## Início rápido

Você precisa de um computador de 64 bits com Linux, Windows ou macOS, com processador Intel, AMD ou ARM, e de um modelo em formato GGUF. Os comandos abaixo são para Linux e macOS e baixam um modelo pequeno. [Windows e outras formas de instalar](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Abra http://127.0.0.1:8000 para conversar ou pergunte pelo terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Cite três frutas."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="O chat web do MojoServe" width="80%"></picture>
</p>

## Documentação

- [Instalação](../install.md): download, Docker, compilação, opções
- [Migração](../migration/README.md): vir do llama.cpp, Ollama, vLLM, Python ou de APIs online
- [API](../api.md): endereços, campos, erros
- [Desempenho](../performance.md): resultados completos, precisão, método
- [Como funciona](../how-it-works.md): o que o torna rápido e pequeno
- [Modelos novos](../new-models.md): como um modelo que o MojoServe nunca viu começa a rodar
- [Desenvolvimento](../development.md): testes, verificações, estrutura
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Limites

Placas de vídeo e famílias de modelos além do Qwen2 exigem a versão 0.4.0. Ela ainda não foi lançada, mas você pode compilá-la a partir deste repositório. Modelos de mistura de especialistas rodam apenas no processador, e nada acima de 3B foi testado. Não há senha nem limite de uso, então coloque um proxy na frente antes de abrir para a internet.

## Licença

[MIT](../../LICENSE)

<sub>Esta é uma tradução. Se houver diferenças, vale a versão em inglês.</sub>
