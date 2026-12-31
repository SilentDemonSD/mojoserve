# From Transformers or llama-cpp-python

With these libraries the model runs inside your Python program. With MojoServe it runs beside it, and your program sends requests. Your program no longer needs PyTorch.

```python
# before
from transformers import pipeline

chat = pipeline("text-generation", "Qwen/Qwen2.5-0.5B-Instruct")
reply = chat([{"role": "user", "content": "Name three fruits."}], max_new_tokens=100)
print(reply[0]["generated_text"][-1]["content"])
```

```python
# after, with `mojoserve serve model.gguf` running
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
reply = client.chat.completions.create(
    model="any",
    messages=[{"role": "user", "content": "Name three fruits."}],
    max_tokens=100,
)
print(reply.choices[0].message.content)
```

| Before | MojoServe request |
|---|---|
| `max_new_tokens` | `max_tokens` |
| `do_sample=False` | `temperature: 0` |
| `repetition_penalty` | not available |
| `apply_chat_template` | not needed, send `messages` |
| A list of prompts in one call | Several requests at the same time |

Send several requests at once with threads or `AsyncOpenAI`. They share the work, so ten at once finish far sooner than ten in a row.
