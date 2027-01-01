# Run a model MojoServe has never seen

MojoServe has no code for single model families. Each family is described in a short text file, a recipe, in the `recipes` folder. If there is no recipe for your model, MojoServe works one out from the model file itself.

## What happens at the first start

1. It reads the names and sizes of the tables in the GGUF file. They show most of the design: gates, norms, experts, convolution layers and their order.
2. Some choices are not written in the file, such as how word order is stored. MojoServe tries each of them on a short text and keeps the one that predicts the text best.
3. It looks for habits that change from layer to layer. A habit is only accepted when it repeats at least three times and the gain is clear. MojoServe tells you when it assumes one, because text alone cannot prove it.
4. If the file does not say how its text is cut into words, MojoServe tries the rules it knows in the same way.
5. It saves the recipe as `model.gguf.recipe` next to the model, so the next start is fast.

Chats need no setup either. A GGUF file carries its chat format as a small program (a Jinja template). MojoServe runs that program itself, and control words typed by a user stay plain text.

If the file has parts that no step can compute, MojoServe names them and stops. It does not guess.

## Help it, or ship your own recipe

```sh
mojoserve serve model.gguf --recipe my-model.recipe
```

MojoServe uses the first one it finds:

1. the file given with `--recipe`
2. `model.gguf.recipe` next to the model
3. the built-in recipe for the family
4. the text in the GGUF key `mojoserve.recipe`
5. a recipe it works out itself

Model makers can put their recipe in the `mojoserve.recipe` key. Then people need nothing but the model file.

## What a recipe looks like

```text
for my-model
start
  h = embed token_embd
layer
  x = norm h attn_norm
  q = multiply x attn_q
  k = multiply x attn_k
  v = multiply x attn_v
  q = rotate q
  k = rotate k
  a = attend q k v
  a = multiply a attn_output
  h = add h a
  y = norm h ffn_norm
  g = multiply y ffn_gate
  u = multiply y ffn_up
  g = silu g
  y = times g u
  y = multiply y ffn_down
  h = add h y
end
  h = norm h output_norm
```

| Rule or step | Meaning |
|---|---|
| `layer with NAME` | only layers that have this table |
| `layer each N`, `layer except N` | every Nth layer, or all the others |
| `multiply`, `norm`, `center` | table product, norm by size, norm around the mean. A bias in the file is added by itself |
| `silu`, `gelu`, `relu`, `sigmoid`, `softplus`, `exp` | curves |
| `add`, `times`, `grow`, `shrink`, `split` | sums, products, scales, cutting into parts |
| `rotate q [pairs] [base N]` | word order |
| `attend q k v [near SIZE] [SCALE]` | attention, if needed only over the last tokens |
| `experts`, `window` | mixture of experts, short convolution |
| `carry q k v fade gate`, `mamba q k v fade gate SIZE` | running memory: gated delta layers, and Mamba-2 layers |

## Limits

- A new kind of computation needs a new step first.
- MojoServe cannot tell from a short text whether a model with both Mamba-2 and attention uses word order in its attention. It picks what fits the text best and prints what it assumed.
- Working out a recipe happens on the processor. After that the model also runs on a graphics card, except for mixture of experts models.
- A file without a chat format still works with `/v1/completions`.
- Check a new model before you rely on it: compare some answers with the original.
