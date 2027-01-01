# Notes for AI agents

MojoServe serves language models on a CPU or an NVIDIA graphics card. Models are text recipes in `recipes/`, never code. See `docs/how-it-works.md`. It is one Mojo program with an OpenAI-style API with a web chat built in, off by default. To use it rather than change it, read `llms.txt`.

## Commands

```bash
pip install mojo==1.3.0 ziglang==0.17.1                  # once, also needs Node.js
sh build.sh                                              # about a minute, writes build/mojoserve-linux-amd64
MOJOSERVE_MODEL=model.gguf python tests/test_server.py   # about 30 seconds
MOJOSERVE_LEVEL=1 MOJOSERVE_MODEL=model.gguf python tests/test_server.py
```

Build on Linux x86-64. `sh build.sh windows-amd64` and similar names build for other systems, listed in `docs/install.md`. The model is linked in `README.md`. A map of the files and the extra engine checks are in `docs/development.md`.

## How a request flows

`server.mojo` reads it, `ask.mojo` checks it, `text.mojo` turns it into tokens, `engine.mojo` gives it a slot and runs shared steps through `model.mojo`, and `server.mojo` streams each token back. This is one loop on one thread. Only `team.mojo` starts others, for the maths.

## Rules

- Never add code for one model family, and never check a model name in the engine. Add a recipe. If a step is missing, add a general step to the processor and card programs.
- No comments or docstrings. Use clear names and keep state on structs.
- No new dependencies. The program must stay one file.
- Mojo code never calls the operating system. Add a `mojoserve_` function to `runtime.c` with a version for Linux, Windows and macOS.
- Never block inside the loop. Sockets do not wait, and every user is held up by a slow step.
- Memory from `Region` is addressed by plain integers. Mojo frees a value after its last use, so keep the owner alive with `_ = value^` when only its address is used later.
- Changes to `kernels.mojo` or `model.mojo` must give the same tokens for group sizes `1` and `50` and at every `MOJOSERVE_LEVEL`.
- Measure speed before and after, one run at a time, on an idle machine. Report what you measured.
- The web chat is SvelteKit with Tailwind, built into one file. It makes no outside requests. After changing it, run `npm run build` in `web`, then `sh build.sh`.
- If behaviour changes, update `docs/`, including `docs/migration`, `llms.txt` and the help text in `mojoserve.mojo`.

## Mojo 1.3 notes

- `def` only, `var` for every variable, `comptime` for constants.
- Lists cannot be indexed from the end. Use `values[len(values) - 1]`.
- Build a changed copy in a new variable, then move it: `var rest = List[Byte](span)` and `target = rest^`.
- `external_call` must match the types the standard library already uses for the same function, for example `write`.
- If linking reports a missing `KGEN_CompilerRT_...` function, add it to `runtime.c`.
