# Moving to MojoServe

Pick where you are coming from:

- [llama.cpp](llama-cpp.md)
- [Ollama](ollama.md)
- [vLLM](vllm.md)
- [Transformers or llama-cpp-python](python.md)
- [OpenAI or another online API](openai.md)

## Check first

MojoServe fits if all of these are true:

- The model is a text model in GGUF format. Thirteen families up to 3B have been tested, see [performance](../performance.md#model-families). Families other than Qwen2 need version 0.4.0.
- The computer runs 64-bit Linux, Windows or macOS, on ARM or on an Intel or AMD processor with AVX2. An NVIDIA graphics card is optional.
- You need text chat or text completion, without tools, images, embeddings, JSON mode or log probabilities.

If one is not true, stay with what you have.

## Rules

1. **Use the right file.** MojoServe reads GGUF files in Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0 or F16. Version 0.3.0 reads only Q4_0, Q8_0 and F16. Q2_K, Q3_K and IQ files do not load.
2. **Change the address, not the code.** Point the base URL to `http://127.0.0.1:8000/v1`. Keep your OpenAI client library.
3. **Set the sampling yourself.** Defaults differ between servers. Send `temperature`, `top_p` and `max_tokens` in every request if results must be comparable.
4. **Check ignored fields.** Unknown fields do not cause an error. Repetition penalties, `min_p`, `n`, `logprobs`, `tools` and `response_format` have no effect.
5. **Count tokens per chat.** `--context` is the limit for one chat, not for all users together.
6. **Protect it yourself.** API keys are not checked. Put a reverse proxy in front if others can reach it.
7. **Run both for a while.** Start MojoServe on another port, compare answers on your own prompts, then switch.
8. **Keep the old setup until you are sure.** The model file is never changed, so going back is changing the address again.

## Test the switch

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Say hello."}], "temperature": 0, "max_tokens": 20}'
```
