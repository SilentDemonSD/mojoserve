# API

The API follows OpenAI's chat format. OpenAI client libraries work when their base URL is `http://127.0.0.1:8000/v1`. The key can be any text.

| Address | What it does |
|---|---|
| `GET /` | The web chat, only with `--web` |
| `POST /v1/chat/completions` | Answer a chat |
| `POST /v1/completions` | Continue a text |
| `GET /v1/models` | List the loaded model |
| `GET /health` | Status, the number of running replies, and whether the model is asleep |

## Request fields

| Field | Default | Meaning |
|---|---|---|
| `messages` | required | The chat, as a list of `role` and `content` |
| `prompt` | required | The text to continue, for `/v1/completions` only |
| `stream` | `false` | Send the reply piece by piece |
| `stream_options.include_usage` | `false` | Add token counts at the end of a stream |
| `max_tokens`, `max_completion_tokens` | what fits | Longest reply. `/v1/completions` uses 16 |
| `temperature` | `0.7` | From 0 to 2. 0 always takes the most likely token |
| `top_p` | `0.95` | From 0 to 1 |
| `top_k` | `40` | 0 or anything above 64 means 64 |
| `seed` | random | Repeats the random choices. An answer can still differ slightly when part of the chat was remembered or the number of threads changed |
| `stop` | none | Up to 4 texts that end the reply |

`model` and other fields are accepted and ignored. Tools, images, JSON mode and several answers per request are not supported.

To continue a chat, send all earlier messages again. MojoServe remembers recent chats and only reads the new part.

## Speed data

Replies include `usage` with `prompt_tokens_details.cached_tokens`, and `timings` with the same names llama.cpp uses. In a stream they come in the last part, if `stream_options.include_usage` is true.

| Field | Meaning |
|---|---|
| `cache_n` | Tokens that were remembered and not read again |
| `prompt_n`, `prompt_ms`, `prompt_per_second` | Reading the new part of the prompt |
| `predicted_n`, `predicted_ms`, `predicted_per_second` | Writing the reply |

## Errors

Errors look like `{"error": {"message": "...", "type": "..."}}`.

| Status | Reason |
|---|---|
| 400 | A field is wrong, or the prompt is too long |
| 404 | Unknown address |
| 411 | The request has no `Content-Length` |
| 413 | The request is larger than 4 MB |
| 431 | The headers are larger than 16 KB |
| 503 | 256 requests are already waiting |
