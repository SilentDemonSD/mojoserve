# From llama.cpp

The same GGUF file works if it is a text model in Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0 or F16. Before version 0.4.0, only Qwen2 and Qwen2.5 in Q4_0, Q8_0 or F16 work.

```bash
# before
llama-server -m model.gguf -np 8 -c 16384 --port 8080

# after
mojoserve serve model.gguf --users 8 --context 2048 --port 8080
```

| llama-server | MojoServe | Note |
|---|---|---|
| `-m FILE` | `FILE` | No flag needed |
| `-np 8` | `--users 8` | |
| `-c 16384` | `--context 2048` | llama.cpp shares `-c` between all users. MojoServe counts per chat, so divide by `-np` |
| `-t 4`, `-tb 4` | `--threads 4` | One setting for both |
| `--host`, `--port` | the same | The default port is 8000, not 8080 |
| `-ngl` | `--gpu` | The whole model runs on the card |
| `--api-key` | none | Use a proxy |
| `-hf` | none | Download the file first |

| Address | MojoServe |
|---|---|
| `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` | the same |
| `/completion`, `/tokenize`, `/embedding`, `/slots`, `/metrics` | not available |

## If the file does not load

Make a Q4_0 file from an F16 file with llama.cpp:

```bash
llama-quantize model-f16.gguf model-q4_0.gguf Q4_0
```

Do not convert a smaller file to Q4_0. Shrinking it twice loses quality.
