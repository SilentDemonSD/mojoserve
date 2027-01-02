# How it works

```mermaid
flowchart LR
  A[Request] --> B[Waiting line]
  B --> C[Shared step]
  C -->|one token each| D[Stream]
  C --> C
```

Everything is one Mojo program. A single loop takes in requests, runs one step of the model for everyone, and sends out the new words. Only the maths uses more threads, so there are no locks and no hand-offs between programs.

## Our principle: models are text, not code

Most servers need new program code for every model family. Someone has to read the paper, write the steps, tune them for each kind of chip and release a new version. Until then the model does not run.

MojoServe turns this around. The program knows 22 simple steps, such as multiply, add, norm and attend. The maths part knows no model names. A recipe, a text of 20 to 65 lines, lists the steps of one family.

```mermaid
flowchart LR
  A[Model file] --> B{Recipe known?}
  B -->|yes| D[Recipe]
  B -->|no| C[Read the tables, test the open questions]
  C --> D
  D --> E[Steps for the processor]
  D --> F[Steps for the graphics card]
```

**How small the differences are.** Qwen3 is the Qwen2 recipe with two more lines:

```diff
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

**What this gives you**

- **No waiting.** If a new family uses known steps, it can run as soon as there is a GGUF file. MojoServe works out the recipe from the file, or its makers put the recipe inside the file.
- **Speed for everyone.** The steps are tuned, not the models. A faster multiply helps every family, on every processor and card.
- **A small price.** The recipe is read once at start and turned into a fixed list of work. On the processor, Qwen2 kept its speed when it moved from its own code to a recipe. On a graphics card, code written only for Qwen2 was up to 10% faster with one or eight users and about 15% faster at reading long messages. The recipe was about 40% faster with two or four. We are working on the rest.
- **Honest failure.** If a file has parts that no step can compute, MojoServe names them and stops. It does not guess.

**Where it ends.** A new kind of calculation needs a new step, and that is code. Mamba-2 layers were the last one: one step in the processor and card programs, then a recipe. MojoServe also cannot prove from a short text that every detail is right, so it tells you what it assumed. Compare some answers before you rely on a new model.

[Write or read a recipe](new-models.md)

## Speed

- **Packed weights.** At start, weights are rearranged in groups of 32 rows to fit the processor's widest instructions. Each packed number is unpacked once and used for four tokens.
- **Shared steps.** Every step mixes new prompts with running replies. While others are being answered, prompts are read in smaller parts so replies keep flowing.
- **Shared history reads.** When reading a prompt, four tokens look back at the chat in one pass.
- **Remembered chats.** After a reply, the chat stays in memory. The next message continues from there. Up to one full chat's worth of tokens is kept, the oldest goes first.
- **Guess ahead.** With one user, the next words are guessed from text that already appeared in the chat and checked together in one step. Wrong guesses are dropped, so answers keep their quality. This helps most when text is corrected, edited or summarised. It is off while several users are served, because their shared steps already use the processor fully.
- **Rough, then exact.** A 4-bit pass scores all 151,936 vocabulary entries. The best 64 are scored again from the original file.

With one user, speed is limited by how fast the computer reads memory. With more users, it is limited by the processor.

## Graphics cards

With `--gpu`, the weights and chat memory live on the card and stay in the same 4-bit or 8-bit form.

The card follows the same recipe as the processor. Small steps in a row become one launch, and products that read the same input are joined. So a new model family needs no new code for the card.

- **Written in Mojo.** The card's programs are compiled ahead of time and stored inside MojoServe. It talks to the NVIDIA driver directly, so there is no CUDA toolkit to install.
- **Recorded plans.** All work for one step is recorded once and then started with a single call.
- **Tensor cores.** On newer cards, prompts and groups of tokens use the units made for matrix maths. At start, MojoServe measures from how many tokens on they are faster for this model and card. Older cards use the normal ones. A long prompt is compared and summed up in one go, so its scores never leave the chip.
- **Shared memory.** The card writes its results straight into the computer's memory.

## Memory

- Weights are stored once and shared by all users.
- The model file is mapped, not copied. Only the parts in use are loaded.
- Chat memory is half-precision, claimed as a chat grows, and returned when the chat is forgotten. On a card, a place for a chat takes memory when it is first used.
- On a card, an 8-bit word table is split in two halves. The rough pass reads only the upper halves, the exact pass reads both, so there is no second table.
- After five quiet minutes the model leaves memory. The next message loads it again. `--sleep` changes the time or turns it off.

## One file

Mojo compiles the program two or three times for each kind of processor, from simple to newest, and the right one is chosen at start. A short C file handles everything that differs between Linux, Windows and macOS, and replaces the few helper functions Mojo normally loads from its own libraries. The result needs nothing else installed, including Mojo.

## No lock-in

Models are ordinary GGUF files and the API is the common OpenAI format, so you can switch to or from MojoServe without converting anything. No account or online service is involved.
