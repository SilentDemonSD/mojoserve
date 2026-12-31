# Performance

Model: Qwen2.5-0.5B-Instruct. Processor: one core (two threads) of a Xeon 8370C on a shared cloud server. Speed is total tokens per second.

## 4-bit and 8-bit

Average of three rounds, with the servers taking turns.

| Server | Weights | 1 user | 4 users | 8 users | First word, 1 user | First word, 450-word prompt | Busy memory |
|---|---|---|---|---|---|---|---|
| **MojoServe** | 4-bit | 44.7 | 101.7 | 107.3 | 0.17 s | 2.1 s | 402 MB |
| llama.cpp | 4-bit | 23.9 | 41.3 | 42.0 | 0.40 s | 4.6 s | 904 MB |
| llama.cpp, `--load-mode none` | 4-bit | 24.1 | 41.5 | 41.9 | 0.40 s | 4.6 s | 712 MB |
| **MojoServe** | 8-bit | 26.5 | 57.1 | 58.7 | 0.34 s | 4.3 s | 676 MB |
| llama.cpp | 8-bit | 18.9 | 31.9 | 33.3 | 0.55 s | 6.4 s | not measured |

The two plain llama.cpp rows were measured a few hours earlier on the same server. The cards in the README compare against the `--load-mode none` row, which was measured in turn with MojoServe.

Busy memory is the highest value seen during one run with 8 users and 300-word prompts. It includes file pages the system can take back. When idle, 4-bit MojoServe uses about 300 MB.

## 4-bit against 4-bit

All servers with 4-bit weights of the same model. Average of two rounds, with the servers taking turns. Guess-ahead was off (`--guess 0`).

| Server | 1 user | 4 users | 8 users | First word, 1 user | First word, 450-word prompt |
|---|---|---|---|---|---|
| **MojoServe** | 45.0 | 105.5 | 111.7 | 0.16 s | 2.1 s |
| ik_llama.cpp, `-rtr` | 32.4 | 54.2 | 59.1 | 0.30 s | 4.3 s |
| llama.cpp, `--load-mode none` | 24.2 | 41.4 | 41.7 | 0.40 s | 4.6 s |
| ik_llama.cpp | 22.6 | 33.8 | 38.2 | 0.44 s | 5.5 s |
| OpenVINO, INT4 | 17.1 | 26.0 | 26.4 | 0.54 s | 3.1 s |
| vLLM, GPTQ | 6.5 | 13.4 | 18.6 | 0.88 s | 6.2 s |
| vLLM, AWQ | 6.4 | 12.6 | 16.9 | 0.88 s | 6.3 s |

MojoServe and the llama.cpp family used the same Q4_0 file. OpenVINO and vLLM need their own 4-bit formats. vLLM is faster here with full-size weights, see below. It is made for GPUs and large servers, which this test does not show.

## Without AVX-512

The same processor, using only the AVX2 code that older and most home processors run. One round, 4-bit.

| 1 user | 4 users | 8 users | First word, 1 user | First word, 450-word prompt |
|---|---|---|---|---|
| 42.3 | 70.5 | 72.5 | 0.26 s | 3.2 s |

## Graphics card

RTX 4060 Laptop (8 GB), Windows 11, driver 621.01. Both servers used the same Q4_0 file, 8 places and greedy choice. Average of two rounds, with the servers taking turns. Guess-ahead was off (`--guess 0`).

| Server | 1 user | 4 users | 8 users | First word, 1 user | First word, 1,600-token prompt |
|---|---|---|---|---|---|
| **MojoServe `--gpu`** | 404 | 1,179 | 1,643 | 8 ms | 105 ms |
| llama.cpp b13852, CUDA 13.5 | 375 | 871 | 771 | 21 ms | 92 ms |

- With guess-ahead on, as it is by default, one user got 572 tokens per second. This depends on the text.
- llama.cpp reads long prompts slightly faster once it is warm. Its first long prompt after starting took 115 to 132 ms, and 376 to 407 ms in earlier runs.
- Requests asked for up to 300 tokens. Speed is the best of three tries in each round.
- On the same computer without the card (Ryzen 7 7840HS), MojoServe reached 144 tokens per second with 1 user and 538 with 8.

### Jetson

Jetson Orin Nano Super (8 GB) in its 15 W mode, L4T 39.2. Both servers used the same Q4_0 file, 16 places, 2,048 tokens for each chat and greedy choice. Average of two rounds, with the servers taking turns. Guess-ahead was off (`--guess 0`).

| Server | 1 user | 4 users | 8 users | 16 users | First word, 1 user | First word, 1,600-token prompt |
|---|---|---|---|---|---|---|
| **MojoServe `--gpu`** | 94 | 242 | 713 | 1,112 | 15 ms | 520 ms |
| llama.cpp b13219 | 68 | 164 | 220 | 497 | 30 ms | 554 ms |
| Times better | 1.4x | 1.5x | 3.2x | 2.2x | 2.0x | 1.1x |

- The RTX 4060 table above was measured with an earlier build that read long prompts more slowly.
- Requests asked for 200 tokens. Speed is the best of three tries in each round.
- The Jetson was also running its desktop and other idle services. Its faster 25 W and maximum modes were not tested.

### Accuracy

Each engine's answers were also compared with a slow, exact calculation of the same file. Share of 515 answer tokens that were truly the most likely choice:

| Engine | Exact choice |
|---|---|
| MojoServe, card | 514 of 515 |
| MojoServe, processor | 507 of 515 |
| llama.cpp, CUDA | 507 of 515 |

## Follow-up messages

MojoServe keeps recent chats in memory. After a 450-word message and its reply, the next message got its first word in 0.09 s, against 2.0 s for the first message (middle value of five chats).

## Other servers

The same model, limits and requests. Average of two rounds.

| Server | Weights | 1 user | 4 users | 8 users | First word, 1 user |
|---|---|---|---|---|---|
| llama.cpp | full | 13.6 | 37.6 | 44.2 | 0.36 s |
| vLLM | full | 6.2 | 21.6 | 33.7 | 0.44 s |
| MAX | full | 4.1 | 14.8 | 25.6 | 0.54 s |
| OpenVINO | full | 10.8 | 19.2 | 19.2 | 0.61 s |
| Transformers, continuous batching | full | 6.1 | 12.5 | 18.7 | 0.61 s |
| llama-cpp-python | full | 12.7 | 12.6 | 12.6 | 0.48 s |
| Transformers | full | 6.3 | 6.3 | 6.3 | 0.58 s |
| OpenVINO | 8-bit | 15.9 | 25.5 | 25.5 | 0.51 s |
| llama-cpp-python | 8-bit | 16.3 | 16.2 | 16.2 | 0.79 s |

Do not compare full-size rows directly with 4-bit rows. They do more work per token and keep more of the model's quality. "Full" means 16-bit or 32-bit weights, depending on the server.

## Accuracy

Share of 997 test tokens where the most likely next token was the same.

| Compared | Same choice |
|---|---|
| MojoServe 4-bit and Transformers, same file | 97% |
| MojoServe 8-bit and Transformers, same file | 98.5% |
| MojoServe 4-bit and the full-size model | about 80% |
| MojoServe 8-bit and the full-size model | about 92% |

The first two rows show how closely the engine follows its file. The last two show what making the model smaller costs, which any engine using these files also pays.

## Method

- Every server ran in Docker with the same two threads and a 6 GB memory limit.
- Requests were streamed, with random 20-word prompts and 64-token replies. The long prompt had 450 words and 32-token replies.
- Replies always took the most likely token, and penalties for repetition were turned off everywhere.
- Text splitting was compared with the official Qwen tokenizer on 3,095 texts in many languages. All matched.
- Versions: llama.cpp server image from December 2026, ik_llama.cpp 9343a11, vLLM 0.36.0, OpenVINO Model Server 2026.5.1, MAX 26.8.
- One small model on one shared server is a narrow test. Measure on your own machine before relying on these numbers.
