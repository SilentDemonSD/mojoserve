# From OpenAI or another online API

Change the address. The rest of a basic chat program stays the same.

```python
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
```

Many programs also read it from the environment:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=none
```

## Expect these differences

- **Quality.** A 0.5B model is far weaker than a large online model. It suits short, simple jobs such as rewriting, sorting and short answers. Test it on your own prompts first.
- **Length.** A chat holds 2048 tokens by default. Raise it with `--context`.
- **Endpoints.** Use `chat.completions`. The Responses API, embeddings, images, audio and files are not available.
- **Fields.** Tools, `response_format`, `n` and `logprobs` are ignored.
- **Privacy.** Nothing leaves the computer that runs MojoServe.
