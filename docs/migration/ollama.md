# From Ollama

Ollama usually downloads Q4_K_M files. MojoServe reads them from version 0.4.0 on. With version 0.3.0, download a Q4_0 file of a Qwen2 model instead:

```bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf
```

| Ollama | MojoServe |
|---|---|
| `ollama run NAME` | `mojoserve chat model.gguf` |
| `ollama serve` | `mojoserve serve model.gguf` |
| `http://localhost:11434/v1` | `http://127.0.0.1:8000/v1` |
| `OLLAMA_NUM_PARALLEL` | `--users` |
| `num_ctx`, `OLLAMA_CONTEXT_LENGTH` | `--context` |
| `num_predict` | `max_tokens` in the request |
| `SYSTEM` in a Modelfile | A `system` message in the request |

## What changes

- **Address.** `/api/chat` and `/api/generate` are not available. Use `/v1/chat/completions`. Tools that offer an "OpenAI compatible" setting can use that.
- **Models.** One program serves one model file. Start a second one on another port for another model.
- **Memory.** The model stays loaded until you stop the program.
