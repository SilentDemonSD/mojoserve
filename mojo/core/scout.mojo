from std.math import sqrt

from .engine import Engine
from .gguf import ModelFile
from .text import Splitter

comptime SAMPLE = (
    "The capital of France is Paris. Water freezes at 0 degrees Celsius and"
    " boils at 100 degrees. In 1969, two people walked on the Moon for the"
    " first time. She opened the door, looked outside and said: \"It is"
    " raining again.\""
)
comptime STORY = (
    "\n"
    "\n"
    "The Lighthouse Keeper\n"
    "\n"
    "Mara had kept the lighthouse at Gull Point for thirty-one years. "
    "Every evening she climbed the 142 steps, cleaned the glass, and lit "
    "the lamp before the sun touched the water. \"Ships do not care about "
    "the weather in my kitchen,\" she liked to say. \"They care about the "
    "light.\"\n"
    "\n"
    "One winter a young engineer named Tomas arrived with a letter. The "
    "harbour office wanted to replace the lamp with an automatic one. He "
    "spread his drawings across her table and explained how a small "
    "motor, a sensor and a battery could do the whole job for less than "
    "900 dollars a year. Mara listened, poured the tea, and asked a "
    "single question: \"What does it do when the battery is empty?\"\n"
    "\n"
    "Tomas did not have an answer. That night a storm broke the power "
    "line on the hill. The two of them carried oil up the 142 steps, and "
    "Mara lit the old lamp by hand while Tomas held the door against the "
    "wind. At four in the morning a fishing boat with six people on board"
    " turned away from the rocks and found the harbour.\n"
    "\n"
    "In his report, Tomas wrote that the automatic lamp should be built, "
    "and that the old lamp should stay beside it. The office agreed. "
    "Today visitors can see both lamps at Gull Point, and the keeper "
    "still climbs the steps every evening.\n"
    "\n"
    "Questions and answers\n"
    "\n"
    "Q: How many steps does the lighthouse have?\n"
    "A: The lighthouse has 142 steps.\n"
    "Q: Who brought the letter from the harbour office?\n"
    "A: A young engineer named Tomas brought it.\n"
    "\n"
    "def average(numbers):\n"
    "    total = 0\n"
    "    for number in numbers:\n"
    "        total += number\n"
    "    return total / len(numbers)\n"
    "\n"
    "Plants make their own food. They take in carbon dioxide from the air"
    " and water from the soil, and they use the energy of sunlight to "
    "turn them into sugar and oxygen. This process is called "
    "photosynthesis. Animals cannot do this, so they have to eat plants "
    "or other animals. When an animal breathes out, it returns carbon "
    "dioxide to the air, and the cycle starts again.\n"
    "\n"
    "1. Wash the rice until the water is clear.\n"
    "2. Add two cups of water for every cup of rice.\n"
    "3. Bring it to a boil, cover the pot and turn down the heat.\n"
    "4. Wait fifteen minutes, then take the pot off the heat.\n"
)
comptime ROOM = 1024
comptime GLANCE = 17
comptime SHORT = 57
comptime FINALISTS = 8
comptime CONFUSED = 5.5
comptime LONGEST_HABIT = 8
comptime REPEATS = 3
comptime CLEAR_GAIN = 0.1
comptime TURN = 0
comptime ACT = 1
comptime ROOT = 2
comptime BESIDE = 3
comptime SWAPPED = 4
comptime DOOR = 5
comptime CROSSED = 6
comptime STILL = 7
comptime NEAR = 8


struct Scout:
    @staticmethod
    def has(file: ModelFile, word: String) raises -> Bool:
        var layers = file.number_of(
            file.texts.get("general.architecture", "") + ".block_count"
        )
        for layer in range(layers):
            var name = String("blk.", layer, ".", word)
            if name in file.tensors or name + ".weight" in file.tensors:
                return True
        return False

    @staticmethod
    def check(file: ModelFile) raises:
        var strange = List[String]()
        for name in file.tensors.keys():
            var parts = name.split(".")
            var word = String(parts[2 if parts[0] == "blk" else 0])
            var known = word in strange
            for start in [
                "attn_", "ffn_", "post_", "shortconv", "token_embd", "output",
                "rope_",
            ]:
                known |= word.startswith(start)
            known |= word.startswith("ssm_") and Self.has(file, "ssm_in")
            if not known:
                strange.append(word)
        if strange:
            Self.refuse(
                file.texts.get("general.architecture", ""),
                "it has parts that are new to it: " + String(", ").join(strange),
            )

    @staticmethod
    def options(file: ModelFile) raises -> List[Int]:
        var family = file.texts.get("general.architecture", "")
        var gated = Self.has(file, "ffn_gate") or Self.has(
            file, "ffn_gate_exps"
        )
        var fused = not gated and Self.is_fused(file)
        return [
            3 if Self.has(file, "ssm_in") and Self.has(file, "attn_q") else 2,
            3,
            1 if family + ".embedding_scale" in file.numbers else 2,
            2 if Self.has(file, "attn_norm") and Self.has(file, "ffn_norm")
            else 1,
            2 if fused else 1,
            3 if Self.has(file, "shortconv.conv") else 1,
            2 if Self.has(file, "ssm_in") else 1,
        ]

    @staticmethod
    def is_fused(file: ModelFile) raises -> Bool:
        return (
            "blk.0.ffn_up.weight" in file.tensors
            and "blk.0.ffn_down.weight" in file.tensors
            and file.tensors["blk.0.ffn_up.weight"].rows
            == 2 * file.tensors["blk.0.ffn_down.weight"].cols
        )

    @staticmethod
    def pick(file: ModelFile, number: Int) raises -> List[Int]:
        var left = number
        var picks = List[Int]()
        for count in Self.options(file):
            picks.append(left % count)
            left //= count
        picks.append(0)
        picks.append(0)
        return picks^

    @staticmethod
    def count(file: ModelFile) raises -> Int:
        var total = 1
        for count in Self.options(file):
            total *= count
        return total

    @staticmethod
    def draft(file: ModelFile, picks: List[Int]) raises -> String:
        var family = file.texts.get("general.architecture", "")
        var norm = "norm" if (
            family + ".attention.layer_norm_rms_epsilon" in file.numbers
        ) else "center"
        var act = ["silu", "gelu", "relu"][picks[ACT]]
        var beside = picks[BESIDE] == 1 or not (
            Self.has(file, "ffn_norm")
            or Self.has(file, "post_attention_norm")
            or Self.has(file, "post_ffw_norm")
        )
        var late = Self.has(file, "post_attention_norm") and (
            Self.has(file, "ffn_norm") or not Self.has(file, "attn_norm")
        )
        var text = String("for ", family, "\n")
        if Self.has(file, "ssm_in"):
            text += (
                "let inner = ssm.inner_size\nlet state = ssm.state_size\n"
                "let keys = ssm.state_size * ssm.group_count\n"
                "let parts = ssm.time_step_rank\n"
            )
        text += "start\n  h = embed token_embd\n"
        var closes = "output_norm.weight" in file.tensors
        if "token_embd_norm.weight" in file.tensors and closes:
            text += String("  h = ", norm, " h token_embd_norm\n")
        if family + ".embedding_scale" in file.numbers:
            text += "  h = grow h embedding_scale\n"
        elif picks[ROOT] == 1:
            text += "  h = grow h root embedding_length\n"
        text += "layer\n"
        var source = "h"
        if Self.has(file, "attn_norm"):
            text += String("  x = ", norm, " h attn_norm\n")
            source = "x"
        if Self.has(file, "attn_output"):
            text += "layer with attn_output\n"
            text += Self.attention(file, source, norm, picks)
        if Self.has(file, "ssm_in"):
            text += Self.memory(file, source, norm, picks[CROSSED] == 1)
        if Self.has(file, "shortconv.conv"):
            text += String(
                "layer with shortconv.conv\n  c = multiply ", source,
                " shortconv.in_proj\n  ",
                ["a g c", "g a c", "a c g"][picks[DOOR]],
                " = split c width width width\n"
                "  c = times a c\n  c = window c shortconv.conv\n"
                "  a = times g c\n  a = multiply a shortconv.out_proj\n",
            )
        text += "layer\n"
        if late:
            text += String("  a = ", norm, " a post_attention_norm\n")
        var shrinks = family + ".residual_scale" in file.numbers
        if shrinks:
            text += "  a = grow a residual_scale\n"
        if not beside:
            text += "  h = add h a\n"
            source = "h"
        var feeds = Self.has(file, "ffn_down") or Self.has(
            file, "ffn_down_exps"
        )
        if Self.has(file, "ffn_norm"):
            text += String("  y = ", norm, " h ffn_norm\n")
            source = "y"
        elif Self.has(file, "post_attention_norm") and not late:
            text += String("  y = ", norm, " h post_attention_norm\n")
            source = "y"
        if feeds:
            text += Self.feed(file, source, act, norm, picks[SWAPPED])
        if Self.has(file, "post_ffw_norm"):
            text += String("  y = ", norm, " y post_ffw_norm\n")
        if shrinks and feeds:
            text += "  y = grow y residual_scale\n"
        if beside:
            text += "  h = add h a\n"
        if feeds:
            text += "  h = add h y\n"
        text += "end\n"
        text += String(
            "  h = ", norm, " h ",
            "output_norm" if closes else "token_embd_norm", "\n",
        )
        if family + ".logit_scale" in file.numbers:
            text += "  h = shrink h logit_scale\n"
        return text^

    @staticmethod
    def memory(
        file: ModelFile, source: String, norm: String, crossed: Bool
    ) raises -> String:
        var beside = (
            "blk.0.ssm_in.weight" in file.tensors
            and "blk.0.attn_output.weight" in file.tensors
        )
        var target = "m" if beside else "a"
        var text = String(
            "layer with ssm_in\n  m = multiply ", source, " ssm_in\n"
            "  z m t = split m inner inner+2*keys parts\n"
            "  m = window m ssm_conv1d\n",
        )
        if "blk.0.ssm_conv1d.bias" in file.tensors:
            text += "  m = add m ssm_conv1d.bias\n"
        text += String(
            "  m = silu m\n  v ", "r w" if crossed else "w r",
            " = split m inner keys keys\n  t = add t ssm_dt.bias\n"
            "  f = softplus t\n  t = times f ssm_a\n  t = exp t\n"
            "  m = mamba r w v t f state\n  v = times v ssm_d\n"
            "  m = add m v\n  z = silu z\n  m = times m z\n",
        )
        if Self.has(file, "ssm_norm"):
            text += String("  m = ", norm, " m ssm_norm\n")
        text += String("  ", target, " = multiply m ssm_out\n")
        if beside:
            text += "  a = add a m\n"
        return text

    @staticmethod
    def attention(
        file: ModelFile, source: String, norm: String, picks: List[Int]
    ) raises -> String:
        var text = String()
        if Self.has(file, "attn_qkv"):
            text += String(
                "  q = multiply ", source, " attn_qkv\n"
                "  q k v = split q heads*head_width key_heads*head_width"
                " key_heads*head_width\n",
            )
        else:
            text += String(
                "  q = multiply ", source, " attn_q\n  k = multiply ", source,
                " attn_k\n  v = multiply ", source, " attn_v\n",
            )
        if Self.has(file, "attn_q_norm"):
            text += String(
                "  q = ", norm, " q attn_q_norm\n  k = ", norm,
                " k attn_k_norm\n",
            )
        var turn = " pairs" if picks[TURN] == 1 else ""
        var spin = String(
            "  q = rotate q", turn, "\n  k = rotate k", turn, "\n"
        ) if picks[TURN] < 2 else String()
        var scale = " attention.scale" if (
            file.texts.get("general.architecture", "") + ".attention.scale"
            in file.numbers
        ) else ""
        var look = String("  a = attend q k v", scale, "\n")
        if picks[STILL] > 0:
            text += String(
                "layer with attn_output except ", picks[STILL], "\n", spin,
                "layer with attn_output\n",
            )
        elif picks[NEAR] > 0:
            var close = String(turn, " base 10000\n")
            text += String(
                "layer with attn_output each ", picks[NEAR], "\n", spin, look,
                "layer with attn_output except ", picks[NEAR], "\n  q = rotate q", close,
                "  k = rotate k", close,
                "  a = attend q k v near attention.sliding_window", scale,
                "\nlayer with attn_output\n",
            )
        else:
            text += spin
        if picks[NEAR] == 0:
            text += look
        if Self.has(file, "attn_sub_norm"):
            text += String("  a = ", norm, " a attn_sub_norm\n")
        return text + "  a = multiply a attn_output\n"

    @staticmethod
    def feed(
        file: ModelFile, source: String, act: String, norm: String, swapped: Int
    ) raises -> String:
        var text = String()
        var gated = String("  g = ", act, " g\n  y = times g u\n")
        if Self.has(file, "ffn_sub_norm"):
            gated += String("  y = ", norm, " y ffn_sub_norm\n")
        gated += "  y = multiply y ffn_down\n"
        if Self.has(file, "ffn_gate_exps"):
            text += String(
                "layer with ffn_gate_inp\n  y = experts ", source,
                " ffn_gate_inp ffn_gate_exps ffn_up_exps ffn_down_exps\n",
            )
        if Self.has(file, "ffn_gate"):
            text += String(
                "layer with ffn_gate\n  g = multiply ", source,
                " ffn_gate\n  u = multiply ", source, " ffn_up\n", gated,
            )
        elif Self.is_fused(file):
            text += String(
                "  g = multiply ", source, " ffn_up\n",
                "  u g" if swapped else "  g u", " = split g hidden hidden\n",
                gated,
            )
        elif Self.has(file, "ffn_up"):
            text += String(
                "  y = multiply ", source, " ffn_up\n  y = ", act,
                " y\n  y = multiply y ffn_down\n",
            )
        return text + "layer\n"

    @staticmethod
    def rules(mut engine: Engine) raises -> String:
        var best = String()
        var least = Float64(1e30)
        for rules in ["llama-bpe", "qwen2", "smollm"]:
            var tokens = Self.sample(engine, rules)
            tokens.shrink(min(len(tokens), 8 * SHORT))
            var score = Self.total(engine.surprise(tokens))
            if score < least:
                least = score
                best = rules
        return best^

    @staticmethod
    def total(losses: List[Float64]) -> Float64:
        var total = 0.0
        for loss in losses:
            total += loss
        return total

    @staticmethod
    def sure(before: List[Float64], after: List[Float64]) -> Bool:
        var count = Float64(len(before))
        var gain = (Self.total(before) - Self.total(after)) / count
        var spread = 0.0
        for index in range(len(before)):
            spread += (before[index] - after[index] - gain) ** 2
        return gain > CLEAR_GAIN and gain * count > 3 * sqrt(spread)

    @staticmethod
    def refuse(family: String, reason: String) raises:
        raise Error(
            "MojoServe cannot work out this ", family, " model: ",
            reason, "; give it a recipe with --recipe FILE",
        )

    @staticmethod
    def study(mut engine: Engine) raises -> String:
        ref model = engine.model[]
        var family = model.recipe.family
        var unread = model.recipe.unread(model.file[])
        if unread:
            Self.refuse(family, "it has parts that are new to it: " + unread)
        var total = Self.count(model.file[])
        var tokens = Self.sample(engine, "qwen2")
        var glance = List[Int](tokens[: min(GLANCE, len(tokens))])
        var scores = List[Float64]()
        for number in range(total):
            model.adopt(Self.draft(model.file[], Self.pick(model.file[], number)))
            scores.append(Self.total(engine.surprise(glance)))
        var best = List[Int]()
        var losses = List[Float64]()
        for _ in range(min(FINALISTS, total)):
            var next = 0
            for number in range(total):
                if scores[number] < scores[next]:
                    next = number
            scores[next] = 1e30
            var picks = Self.pick(model.file[], next)
            model.adopt(Self.draft(model.file[], picks))
            var found = engine.surprise(tokens, losses)
            if not best or (
                len(found) == len(losses)
                and Self.total(found) < Self.total(losses)
            ):
                losses = found^
                best = picks^
        var slides = (
            model.recipe.family + ".attention.sliding_window"
            in model.file[].numbers
        )
        var layers = model.file[].number_of(family + ".block_count")
        for habit in [STILL, NEAR]:
            if best[TURN] == 2 or habit == NEAR and not slides:
                continue
            var start = best.copy()
            var before = losses.copy()
            for period in range(2, min(LONGEST_HABIT, layers // REPEATS) + 1):
                var picks = start.copy()
                picks[STILL] = 0
                picks[habit] = period
                total += 1
                model.adopt(Self.draft(model.file[], picks))
                var found = engine.surprise(tokens, losses)
                if len(found) == len(losses) and Self.total(
                    found
                ) < Self.total(losses) and Self.sure(before, found):
                    losses = found^
                    best = picks^
        var recipe = Self.draft(model.file[], best)
        model.adopt(recipe)
        var confusion = Float32(Self.total(losses) / Float64(len(losses)))
        if not confusion < CONFUSED:
            Self.refuse(
                family,
                String(
                    "tried ", total, " ways and none makes sense, confusion ",
                    confusion, " (clear models are below 4)",
                ),
            )
        print(
            "MojoServe worked out this ", model.recipe.family,
            " model by itself: tried ", total, " ways, confusion ", confusion,
            sep="", flush=True,
        )
        if best[TURN] == 2:
            print(
                "It assumes that attention ignores word order; compare some"
                " answers with the original model",
                flush=True,
            )
        if best[STILL] + best[NEAR] > 0:
            print(
                "It assumes that ",
                "every layer except each " if best[NEAR] else "each ",
                max(best[STILL], best[NEAR]), "th layer ",
                "looks back a short way" if best[NEAR]
                else "ignores word order",
                "; compare some answers with the original model",
                sep="", flush=True,
            )
        if slides and best[NEAR] == 0:
            print(
                "Some of its layers may look back only ",
                Int(
                    model.file[].numbers[
                        model.recipe.family + ".attention.sliding_window"
                    ]
                ),
                " tokens; longer chats may be less exact",
                sep="", flush=True,
            )
        return recipe^

    @staticmethod
    def sample(engine: Engine, rules: String) raises -> List[Int]:
        var tokens = List[Int]()
        if engine.tokenizer.begin >= 0:
            tokens.append(engine.tokenizer.begin)
        Splitter("plain" if engine.tokenizer.plain else rules).encode(
            engine.tokenizer, String(SAMPLE, STORY), tokens
        )
        tokens.shrink(min(len(tokens), engine.model[].context))
        return tokens^
