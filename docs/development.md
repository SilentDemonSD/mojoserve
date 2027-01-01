# Development

```bash
pip install mojo==1.3.0 max-core==26.8.0 ziglang==0.17.1
sh build.sh
MOJOSERVE_MODEL=model.gguf python tests/test_server.py
```

The tests start the real program with a real model. They need Python 3.11 or newer and nothing else. Use the 0.5B model from the README, because some tests check its answers.

`build.sh` builds the web chat only if `web/build` is missing. After changing it, run `npm run build` in `web` first. To work on it with live updates, start MojoServe on port 8000 (`--web` is not needed) and run `npm run dev` in `web`.

Each program holds several versions of the maths and picks the best one at start. Set `MOJOSERVE_LEVEL` to a lower number to use a simpler one. Test each level your processor has.

| Processor | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Intel and AMD | AVX2 | AVX-512 | AVX-512 with VNNI |
| ARM | NEON | NEON with dot product | |

Set `MOJOSERVE_OPTIONS=--gpu` to run the tests on an NVIDIA graphics card. The release workflow has no card, so do this by hand after changing anything in `mojo/gpu`.

Set `MOJOSERVE` to test another file, for example `MOJOSERVE="qemu-aarch64-static build/mojoserve-linux-arm64"`. The release workflow runs the tests on all systems before it publishes anything. It also runs for every pull request, without publishing.

## Layout

| Path | Contents |
|---|---|
| `mojo/mojoserve.mojo` | Commands and options, terminal chat |
| `mojo/core/server.mojo` | HTTP, streaming, the main loop |
| `mojo/core/ask.mojo` | Reading and checking a request |
| `mojo/core/json.mojo` | JSON |
| `mojo/core/text.mojo` | Text splitting and chat format |
| `mojo/core/letters.mojo` | Which characters are letters and numbers |
| `mojo/core/tokenizer.mojo` | Text to tokens and back |
| `mojo/core/engine.mojo` | Users, shared steps, remembered chats, token choice |
| `mojo/core/model.mojo` | Runs the steps of a recipe, and chat memory |
| `mojo/core/recipe.mojo`, `recipes/` | Reads a recipe and checks it against the file. One text file for each known family |
| `mojo/core/scout.mojo` | Works out the recipe of an unknown model |
| `mojo/core/template.mojo` | Runs the chat format stored in the model file |
| `mojo/core/kernels.mojo` | Weight packing and matrix maths |
| `mojo/core/gpu.mojo` | The order of work on a graphics card |
| `mojo/gpu/` | The programs that run on the card. `build.sh` compiles them and puts them inside MojoServe. `driver.c` talks to the NVIDIA driver |
| `mojo/core/gguf.mojo` | Model file reader |
| `mojo/core/team.mojo` | Worker threads |
| `mojo/runtime.c` | Program start, processor check, everything that differs between systems |
| `web/` | The web chat, made with SvelteKit and Tailwind, built into the program |

## Engine checks

Run these after changing the engine or the text splitting:

```bash
sh build.sh check-profile check-agree check-tokens
./build/profile model.gguf 4
./build/agree model.gguf 4 50 tokens.txt
./build/tokens model.gguf texts.txt
```

- `profile` times a step for 1, 8 and 128 tokens.
- `agree` prints the most likely next token for each token in a file of token numbers, to compare with another engine. The third value is the group size. Test both `1` and `50`, because they use different code paths.
- `tokens` prints the tokens of each text in a file. Separate texts with a zero byte.

## Translations

The English README is the main one. Translations are in `docs/i18n`. If you change the README, update them too.
