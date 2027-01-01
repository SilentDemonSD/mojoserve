# How it works

```mermaid
flowchart LR
  A[Request] --> B[Waiting line]
  B --> C[Shared step]
  C -->|one token each| D[Stream]
  C --> C
```

Everything is one Mojo program. A single loop takes in requests, runs one step of the model for everyone, and sends out the new words. Only the maths uses more threads, so there are no locks and no hand-offs between programs.

## Speed

- **No code per model.** Every model family is a short text recipe. Unknown families are worked out from the model file, see [new models](new-models.md).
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
- **Tensor cores.** On newer cards, prompts and groups of more than four tokens use the units made for matrix maths. Older cards use the normal ones. A long prompt is compared and summed up in one go, so its scores never leave the chip.
- **Shared memory.** The card writes its results straight into the computer's memory.

## Memory

- Weights are stored once and shared by all users.
- The model file is mapped, not copied. Only the parts in use are loaded.
- Chat memory is half-precision, claimed as a chat grows, and returned when the chat is forgotten.

## One file

Mojo compiles the program two or three times for each kind of processor, from simple to newest, and the right one is chosen at start. A short C file handles everything that differs between Linux, Windows and macOS, and replaces the few helper functions Mojo normally loads from its own libraries. The result needs nothing else installed, including Mojo.

## No lock-in

Models are ordinary GGUF files and the API is the common OpenAI format, so you can switch to or from MojoServe without converting anything. No account or online service is involved.
