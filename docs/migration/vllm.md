# From vLLM

MojoServe is for small models on a CPU or one NVIDIA graphics card. If you serve large models or use several cards, stay with vLLM.

The API stays the same. The model does not: vLLM reads Hugging Face folders, MojoServe reads one GGUF file.

```bash
# before
vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 2048 --max-num-seqs 8

# after
mojoserve serve model.gguf --context 2048 --users 8
```

| vLLM | MojoServe | Note |
|---|---|---|
| `--max-model-len` | `--context` | |
| `--max-num-seqs` | `--users` | |
| `--served-model-name` | none | The file name is the model name, and the name in a request is not checked |
| `--dtype` | `--weights` | `4-bit` or `8-bit` |
| `--api-key` | none | Use a proxy |
| `/metrics` | `/health` | Only running and waiting counts |

For the closest answers to the full-size model, use a Q8_0 file with `--weights 8-bit`. See [accuracy](../performance.md#accuracy).

Prompt caching needs no setting. LoRA adapters, guided output, tool calls and embeddings are not available.
