from std.ffi import external_call
from std.math import cos, exp, log, sin, sqrt

from .gguf import Q4_0, Q4_1, Q4_K, ModelFile, Tensor
from .gpu import TRAYS, Desk, Gpu, Shape
from .gpu import Step as CardStep
from .kernels import BLOCK, ROWS, TILE, Inputs, Matrix, Source, Wide
from .memory import Region, at
from .recipe import (
    ADD, ATTEND, CARRY, CENTER, CROSSING, EMBED, EXP, EXPERTS, FILL, GATED, GELU, KEEP, MULTIPLY, NORM, RELU, ROTATE,
    SCALE, SIGMOID, SILU, SOFTPLUS, STORE, TAKE, TIMES, UNIT, WINDOW, Recipe, Step,
)
from .team import LINE, Team

comptime Floats = MutPointer[Float32, MutUntrackedOrigin]
comptime Halves = MutPointer[Float16, MutUntrackedOrigin]
comptime GUESSES = 7
comptime SCORED = 32
comptime CHOICES = 64
comptime MARGIN = Float32(6)


struct Op(Movable):
    var code: Int
    var gate: Bool
    var until: Int
    var target: Int
    var stride: Int
    var sources: Array[Int, 5]
    var strides: Array[Int, 5]
    var width: Int
    var size: Int
    var skip: Int
    var memory: Int
    var weights: Int
    var kind: Int
    var matrix: Int
    var factor: Float32

    def __init__(out self, step: Step):
        self.code = step.code
        self.gate = step.gate
        self.until = 0
        self.target = 0
        self.stride = 0
        self.sources = Array[Int, 5](fill=0)
        self.strides = Array[Int, 5](fill=0)
        self.width = step.target.width
        self.size = step.size
        self.skip = step.skip
        self.memory = step.memory
        self.weights = 0
        self.kind = 0
        self.matrix = 0
        self.factor = step.factor


struct Model(Movable):
    var file: ModelFile
    var width: Int
    var hidden: Int
    var heads: Int
    var key_heads: Int
    var head_width: Int
    var vocabulary: Int
    var context: Int
    var slots: Int
    var batch: Int
    var epsilon: Float32
    var paces: List[Float64]
    var recipe: Recipe
    var ops: List[Op]
    var matrices: List[Matrix]
    var numbers: Dict[String, Int]
    var blends: List[Region]
    var room: Region
    var final: Int
    var final_stride: Int
    var weights: Region
    var head: Matrix
    var words: Tensor
    var exact: Tensor
    var tilt: Int
    var team: Team
    var counters: Region
    var memory: Region
    var slot_bytes: Int
    var turns: Region
    var scratch: Region
    var logits: Region
    var settings: Region
    var choice_scores: Region
    var choice_words: Region
    var inputs: List[Inputs]
    var last: Inputs
    var portions: Inputs
    var mixing: Region
    var tokens: Region
    var positions: Region
    var places: Region
    var wanted: Region
    var count: Int
    var wants: Int
    var gpu: Optional[Gpu]
    var tray: Int

    def __init__(
        out self,
        path: String,
        book: String,
        weights: Optional[Bool],
        gpu: Bool,
        threads: Int,
        slots: Int,
        context: Int,
        batch: Int,
    ) raises:
        self.file = ModelFile(path)
        var family = self.file.texts.get("general.architecture", "")
        var trained = self.file.number_of(family + ".context_length")
        self.context = (min(context, trained) + 15) // 16 * 16
        self.recipe = Recipe(self.file, book, self.context)
        self.width = self.file.number_of(family + ".embedding_length")
        self.hidden = self.file.number_of(family + ".feed_forward_length")
        self.heads = self.recipe.heads
        self.key_heads = self.recipe.key_heads
        self.head_width = self.recipe.head_width
        self.epsilon = Float32(
            self.file.numbers.get(
                family + ".attention.layer_norm_rms_epsilon",
                self.file.numbers.get(
                    family + ".attention.layer_norm_epsilon", 1e-5
                ),
            )
        )
        self.tilt = 0
        if "output.bias" in self.file.tensors:
            self.tilt = Self.plain(self.file, "output.bias").address
        self.paces = List[Float64]()
        self.turns = Region(1)
        self.slots = slots
        self.batch = batch
        self.words = self.file.tensor("token_embd.weight")
        self.exact = (
            self.file.tensor(
                "output.weight"
            ) if "output.weight" in self.file.tensors else self.words.copy()
        )
        self.vocabulary = self.words.rows
        var size = weights.copy()
        if gpu and not size:
            size = self.file.tensors["blk.0.attn_q.weight"].kind == Q4_0
        var total = Matrix.size(self.exact, True, gpu)
        for step in self.recipe.steps:
            for name in step.names:
                ref tensor = self.file.tensors[name]
                total += Matrix.size(
                    tensor, size.or_else(Self.coarse(tensor.kind)), gpu
                )
        self.weights = Region(total, huge=True)
        var address = self.weights.address
        self.head = Self.load(
            self.file,
            "output.weight" if "output.weight"
            in self.file.tensors else "token_embd.weight",
            True,
            gpu,
            address,
        )
        self.matrices = List[Matrix]()
        self.numbers = Dict[String, Int]()
        for step in self.recipe.steps:
            for name in step.names:
                self.numbers[name] = len(self.matrices)
                self.matrices.append(
                    Self.load(
                        self.file, name,
                        size.or_else(
                            Self.coarse(self.file.tensors[name].kind)
                        ),
                        gpu, address,
                    )
                )
        self.team = Team(threads)
        self.counters = Region((len(self.matrices) + 1) * LINE)
        self.slot_bytes = self.recipe.slot_bytes
        self.memory = Region(1 if gpu else self.slot_bytes * slots)
        self.scratch = Region(threads * TILE * (self.context + 64) * 4)
        var asked = max(slots, GUESSES + 1 if gpu else SCORED)
        self.logits = Region(
            1 if gpu else asked * (self.vocabulary + ROWS) * 4
        )
        self.settings = Region(asked * 16)
        self.choice_scores = Region(asked * CHOICES * 4)
        self.choice_words = Region(asked * CHOICES * 4)
        self.inputs = List[Inputs]()
        self.last = Inputs(self.width, asked)
        self.portions = Inputs(self.hidden, threads)
        self.mixing = Region(1)
        self.ops = List[Op]()
        self.blends = List[Region]()
        self.room = Region(4096)
        self.final = 0
        self.final_stride = 0
        self.tokens = Region(batch * 4)
        self.positions = Region(batch * 4)
        self.places = Region(batch * 4)
        self.wanted = Region(batch * 4)
        self.count = 0
        self.wants = 0
        self.gpu = None
        self.tray = 0
        self.tune()
        if gpu:
            self.move_to_gpu(asked)
        else:
            self.prepare()

    @staticmethod
    def coarse(kind: Int) -> Bool:
        return kind in (Q4_0, Q4_1, Q4_K)

    @staticmethod
    def load(
        file: ModelFile, name: String, small: Bool, card: Bool, mut address: Int
    ) raises -> Matrix:
        var tensor = file.tensor(name)
        var matrix = Matrix(tensor, small, card, address)
        file.region.release(
            tensor.address - file.region.address,
            ModelFile.row_bytes(tensor.kind, tensor.cols) * tensor.rows,
        )
        return matrix^

    @staticmethod
    def plain(file: ModelFile, name: String) raises -> Tensor:
        var tensor = file.tensor(name)
        if tensor.kind != 0:
            raise Error(name, " must be stored as F32")
        return tensor^

    def adopt(mut self, book: String) raises:
        self.recipe = Recipe(self.file, book, self.context)
        for step in self.recipe.steps:
            for name in step.names:
                if name not in self.numbers:
                    raise Error("the new recipe needs other tables: ", name)
        self.tune()
        self.ops.clear()
        self.inputs.clear()
        self.blends.clear()
        self.prepare()

    def tune(mut self) raises:
        var key = self.recipe.family + ".rope."
        var half = self.recipe.turn // 2
        self.paces.clear()
        for index in range(len(self.recipe.bases)):
            var base = self.recipe.bases[index]
            var slow = 1.0
            if index == 0:
                base = self.file.numbers.get(key + "freq_base", 10000.0)
                if self.file.texts.get(key + "scaling.type", "") == "linear":
                    slow = self.file.numbers.get(key + "scaling.factor", 1.0)
            for step in range(half):
                self.paces.append(
                    exp(-log(base) * Float64(step) / Float64(half)) / slow
                )
        if "rope_freqs.weight" in self.file.tensors:
            var slower = Self.plain(self.file, "rope_freqs.weight")
            if slower.cols != half:
                raise Error("the model file has wrong position factors")
            for step in range(half):
                self.paces[step] /= Float64(
                    at[Float32](slower.address).unsafe_load(step)
                )
        self.turns = Region(self.batch * (len(self.paces) * 8 + 64))

    def prepare(mut self) raises:
        var recipe = self.recipe.copy()
        var total = 0
        var starts = List[Int]()
        for size in recipe.rooms:
            starts.append(total)
            total += ((size + ROWS) * self.batch * 4 + 4095) // 4096 * 4096
        self.room = Region(total)
        for step in recipe.steps:
            var op = Op(step)
            if step.target.buffer >= 0:
                var place = recipe.places[step.target.buffer]
                op.target = self.room.address + starts[place]
                op.stride = (recipe.rooms[place] + ROWS) * 4
            for index in range(len(step.inputs)):
                ref source = step.inputs[index]
                var place = recipe.places[source.buffer]
                op.sources[index] = (
                    self.room.address + starts[place] + source.offset * 4
                )
                op.strides[index] = (recipe.rooms[place] + ROWS) * 4
            if step.target.buffer < 0:
                op.target = op.sources[0]
                op.width = step.inputs[0].width
            if step.code in (FILL, MULTIPLY, EXPERTS):
                op.kind = self.inputs_for(step.size)
            if step.names:
                op.matrix = self.numbers[step.names[0]]
            if step.code == EXPERTS:
                self.mixing = Region(
                    max(
                        self.mixing.length,
                        self.batch * step.memory * (step.size + 2) * 4
                        + self.team.size * self.hidden * 8,
                    )
                )
            if step.code == WINDOW:
                op.weights = self.blend(String(step.name))
            elif step.code == EMBED:
                op.sources[0] = op.target
            elif step.name and step.code != MULTIPLY:
                op.weights = Self.plain(self.file, step.name).address
            self.ops.append(op^)
        var until = len(self.ops)
        for index in reversed(range(len(self.ops))):
            self.ops[index].until = until
            if self.ops[index].gate or self.ops[index].code >= CROSSING or (
                index > 0 and self.ops[index - 1].code >= CROSSING
            ):
                until = index
        var place = recipe.places[recipe.final.buffer]
        self.final = (
            self.room.address + starts[place] + recipe.final.offset * 4
        )
        self.final_stride = (recipe.rooms[place] + ROWS) * 4

    def inputs_for(mut self, cols: Int) raises -> Int:
        for index in range(len(self.inputs)):
            if self.inputs[index].cols == cols:
                return index
        self.inputs.append(Inputs(cols, self.batch))
        return len(self.inputs) - 1

    def blend(mut self, name: String) raises -> Int:
        var tensor = Self.plain(self.file, name)
        var turned = Region(tensor.rows * tensor.cols * 4)
        for row in range(tensor.rows):
            for col in range(tensor.cols):
                turned.floats().unsafe_store(
                    col * tensor.rows + row,
                    at[Float32](tensor.address).unsafe_load(
                        row * tensor.cols + col
                    ),
                )
        self.blends.append(turned^)
        return self.blends[len(self.blends) - 1].address

    def move_to_gpu(mut self, asked: Int) raises:
        if self.recipe.family != "qwen2":
            raise Error(
                self.recipe.family, " models do not run on graphics cards yet"
            )
        Gpu.open()
        var gpu = Gpu(
            Shape(
                self.width, self.hidden, self.heads, self.key_heads,
                self.head_width, self.context, self.batch, self.slots, asked,
                self.vocabulary, self.epsilon,
            ),
            self.weights,
            self.slot_bytes,
            self.head,
            self.words,
            self.exact,
        )
        gpu.final_norm = self.send("output_norm.weight")
        for index in range(self.file.number_of("qwen2.block_count")):
            var name = String("blk.", index, ".")
            gpu.steps.append(
                CardStep(
                    gpu.sheet(
                        self.matrices[self.numbers[name + "attn_q.weight"]],
                        self.matrices[self.numbers[name + "attn_k.weight"]],
                        self.matrices[self.numbers[name + "attn_v.weight"]],
                    ),
                    gpu.sheet(self.matrices[self.numbers[name + "attn_output.weight"]]),
                    gpu.sheet(
                        self.matrices[self.numbers[name + "ffn_gate.weight"]],
                        self.matrices[self.numbers[name + "ffn_up.weight"]],
                    ),
                    gpu.sheet(self.matrices[self.numbers[name + "ffn_down.weight"]]),
                    self.send(name + "attn_q.bias"),
                    self.send(name + "attn_k.bias"),
                    self.send(name + "attn_v.bias"),
                    self.send(name + "attn_norm.weight"),
                    self.send(name + "ffn_norm.weight"),
                )
            )
        self.weights.release(0, self.weights.length)
        self.gpu = gpu^

    def send(self, name: String) raises -> Int:
        var tensor = Self.plain(self.file, name)
        return Gpu.send(tensor.address, tensor.cols * tensor.rows * 4)

    @inline(.always)
    def pad(self, rows: Int) -> Int:
        return (rows + ROWS - 1) // ROWS * ROWS

    @inline(.always)
    def meet(self):
        Team.meet(self.team.board.address, self.team.size)

    def add(mut self, token: Int, position: Int, slot: Int, want: Bool) -> Int:
        var place = self.count
        at[Int32](self.tokens.address).unsafe_store(place, Int32(token))
        at[Int32](self.positions.address).unsafe_store(place, Int32(position))
        at[Int32](self.places.address).unsafe_store(place, Int32(slot))
        at[Int32](self.wanted.address).unsafe_store(
            place, Int32(self.wants if want else -1)
        )
        self.count += 1
        if want:
            self.wants += 1
            return self.wants - 1
        return -1

    def forget(self, slot: Int):
        if self.gpu:
            return
        self.memory.release(slot * self.slot_bytes, self.slot_bytes)

    @inline(.always)
    def memory_of(self, slot: Int, op: Op, head: Int, value: Int) -> Int:
        return (
            self.memory.address
            + slot * self.slot_bytes
            + op.memory
            + (value * self.key_heads + head)
            * self.context
            * self.head_width
            * 2
        )

    def work(self, thread: Int):
        self.start(thread)
        self.finish(thread)

    def start(self, thread: Int):
        var own = Team.share(self.count, thread, self.team.size)
        for index in range(own[0], own[1]):
            self.begin(index)
        self.meet()
        if self.gpu and thread == 0:
            self.compute(self.gpu.value())

    def finish(self, thread: Int):
        var own = Team.share(self.count, thread, self.team.size)
        if self.gpu:
            if thread == 0:
                Gpu.wait()
            self.meet()
        else:
            self.pass_layers(thread, own[0], own[1])
            for index in range(own[0], own[1]):
                var want = Int(
                    at[Int32](self.wanted.address).unsafe_load(index)
                )
                if want >= 0:
                    self.choose(index, want)
        self.meet()

    def compute(self, gpu: Gpu):
        var longest = 0
        var places = at[Int32](self.places.address)
        var alone = True
        for index in range(self.count):
            alone &= places.unsafe_load(index) == places.unsafe_load(0)
            longest = max(
                longest,
                Int(at[Int32](self.positions.address).unsafe_load(index)) + 1,
            )
        var desk = gpu.tray(gpu.trays.address, self.tray)
        for index in range(self.count):
            at[Int32](desk.tokens).unsafe_store(
                index, at[Int32](self.tokens.address).unsafe_load(index)
            )
            at[Int32](desk.positions).unsafe_store(
                index, at[Int32](self.positions.address).unsafe_load(index)
            )
            at[Int32](desk.places).unsafe_store(index, places.unsafe_load(index))
            at[Int32](desk.wanted).unsafe_store(
                index, at[Int32](self.wanted.address).unsafe_load(index)
            )
        var turns = at[Float32](self.turns.address)
        for step in range(0, self.count * self.head_width, 32):
            at[Float32](desk.turns).unsafe_store(
                step, turns.unsafe_load[width=32](step)
            )
        for want in range(self.wants):
            at[Float32](desk.settings).unsafe_store(
                want * 4,
                at[Float32](self.settings.address).unsafe_load[width=4](want * 4),
            )
        gpu.compute(self.count, self.wants, longest, alone, self.tray)

    def wish(
        self, want: Int, heat: Float32, top_p: Float32, limit: Int, chance: Float32
    ):
        at[Float32](self.settings.address).unsafe_store(
            want * 4,
            SIMD[DType.float32, 4](heat, top_p, Float32(limit), chance),
        )

    @inline(.always)
    def pass_layers(self, thread: Int, first: Int, last: Int):
        var step = 0
        while step < len(self.ops):
            ref op = self.ops[step]
            if op.gate:
                self.meet()
            if op.code >= CROSSING:
                self.cross(op, thread, first, last)
                step += 1
                continue
            var final = step >= self.recipe.ends
            for index in range(first, last):
                if final and self.want(index) < 0:
                    continue
                for next in range(step, op.until):
                    self.pass_row(self.ops[next], index)
            step = op.until
        for index in range(first, last):
            if self.want(index) >= 0:
                self.last.fill(self.want(index), self.result(index))
        self.meet()
        self.multiply(
            self.head, self.last, self.wants, self.logits.address,
            self.pad(self.head.rows), self.counter(len(self.matrices)),
        )
        self.meet()

    @inline(.always)
    def want(self, index: Int) -> Int:
        return Int(at[Int32](self.wanted.address).unsafe_load(index))

    @inline(.always)
    def result(self, index: Int) -> Floats:
        return at[Float32](self.final + index * self.final_stride)

    @inline(.always)
    def slot(self, index: Int) -> Int:
        return Int(at[Int32](self.places.address).unsafe_load(index))

    def begin(self, index: Int):
        var position = Float64(
            at[Int32](self.positions.address).unsafe_load(index)
        )
        var half = self.recipe.turn // 2
        for set in range(len(self.recipe.bases)):
            var turns = self.angles(index, set)
            for step in range(half):
                var angle = position * self.paces[set * half + step]
                turns.unsafe_store(step, Float32(cos(angle)))
                turns.unsafe_store(half + step, Float32(sin(angle)))

    @inline(.always)
    def angles(self, index: Int, set: Int) -> Floats:
        return at[Float32](
            self.turns.address
            + (set * self.batch + index) * self.recipe.turn * 4
        )

    @inline(.always)
    def multiply(
        self,
        matrix: Matrix,
        inputs: Inputs,
        count: Int,
        target: Int,
        stride: Int,
        counter: Int,
    ):
        var size = max(1, matrix.groups // (self.team.size * 4))
        while True:
            var first = self.team.claim(counter, size)
            if first >= matrix.groups:
                return
            matrix.multiply(
                inputs, count, target, stride, first,
                min(first + size, matrix.groups),
            )

    @inline(.always)
    def counter(self, matrix: Int) -> Int:
        return self.counters.address + matrix * LINE

    def cross(self, op: Op, thread: Int, first: Int, last: Int):
        if op.code == MULTIPLY:
            self.multiply(
                self.matrices[op.matrix], self.inputs[op.kind], self.count,
                op.target, op.stride // 4, self.counter(op.matrix),
            )
        elif op.code == ATTEND:
            var tiles = (self.count + TILE - 1) // TILE
            var units = Team.share(tiles * self.heads, thread, self.team.size)
            for unit in range(units[0], units[1]):
                var index = unit % tiles * TILE
                var head = unit // tiles
                if index + TILE <= self.count and self.follows(
                    index, index + TILE - 1
                ):
                    self.attend[TILE](op, index, head, thread)
                    continue
                for each in range(index, min(index + TILE, self.count)):
                    self.attend[1](op, each, head, thread)
        elif op.code == EXPERTS:
            self.consult(op, thread, first, last)
        elif op.code == WINDOW:
            for index in range(first, last):
                self.window(op, index)
        elif op.code == KEEP:
            for index in range(first, last):
                if index + 1 == self.count or self.slot(index) != self.slot(
                    index + 1
                ):
                    self.keep(op, index)
        elif op.code == CARRY:
            var units = Team.share(op.width, thread, self.team.size)
            for unit in range(units[0], units[1]):
                self.carry(op, unit)

    def consult(self, op: Op, thread: Int, first: Int, last: Int):
        for index in range(first, last):
            self.route(op, index)
        self.meet()
        var units = Team.share(self.count * op.memory, thread, self.team.size)
        for unit in range(units[0], units[1]):
            self.expert(op, unit, thread)
        self.meet()
        var shares = at[Float32](self.mixing.address)
        for index in range(first, last):
            var target = at[Float32](op.target + index * op.stride)
            for step in range(0, op.width, 16):
                var total = Wide(0)
                for unit in range(index * op.memory, (index + 1) * op.memory):
                    total = at[Float32](
                        self.opinion(op, unit)
                    ).unsafe_load[width=16](step).fma(
                        shares.unsafe_load(unit), total
                    )
                target.unsafe_store(step, total)

    @inline(.always)
    def opinion(self, op: Op, unit: Int) -> Int:
        return self.mixing.address + (
            self.batch * op.memory * 2 + unit * op.size
        ) * 4

    def route(self, op: Op, index: Int):
        var source = at[Float32](op.sources[0] + index * op.strides[0])
        var router = at[Float32](op.weights)
        var scores = List[Float32](capacity=op.skip)
        for row in range(op.skip):
            var total = Wide(0)
            for step in range(0, op.size, 16):
                total = router.unsafe_load[width=16](row * op.size + step).fma(
                    source.unsafe_load[width=16](step), total
                )
            scores.append(total.reduce_add())
        var place = index * op.memory
        var shares = at[Float32](self.mixing.address)
        var chosen = at[Int32](
            self.mixing.address + self.batch * op.memory * 4
        )
        var peak = Float32(0)
        var mass = Float32(0)
        for unit in range(place, place + op.memory):
            var best = 0
            for row in range(op.skip):
                if scores[row] > scores[best]:
                    best = row
            if unit == place:
                peak = scores[best]
            var share = exp(scores[best] - peak)
            mass += share
            shares.unsafe_store(unit, share)
            chosen.unsafe_store(unit, Int32(best))
            scores[best] = Float32.MIN
        for unit in range(place, place + op.memory):
            shares.unsafe_store(unit, shares.unsafe_load(unit) / mass)

    def expert(self, op: Op, unit: Int, thread: Int):
        var chosen = Int(
            at[Int32](
                self.mixing.address + self.batch * op.memory * 4
            ).unsafe_load(unit)
        )
        var left = self.opinion(op, self.batch * op.memory) + (
            thread * self.hidden * 8
        )
        var right = left + self.hidden * 4
        var index = unit // op.memory
        self.ask(op.matrix, self.inputs[op.kind], index, chosen, op.skip, left)
        self.ask(
            op.matrix + 1, self.inputs[op.kind], index, chosen, op.skip, right
        )
        var gate = at[Float32](left)
        for step in range(0, self.hidden, 16):
            gate.unsafe_store(
                step,
                Self.swish(gate.unsafe_load[width=16](step))
                * at[Float32](right).unsafe_load[width=16](step),
            )
        self.portions.fill(thread, gate)
        self.ask(
            op.matrix + 2, self.portions, thread, chosen, op.skip,
            self.opinion(op, unit),
        )

    @inline(.always)
    def ask(
        self, matrix: Int, inputs: Inputs, index: Int, chosen: Int, count: Int,
        target: Int,
    ):
        ref weights = self.matrices[matrix]
        var groups = weights.groups // count
        for group in range(groups):
            weights.tile[1](
                inputs, index, chosen * groups + group,
                target + group * ROWS * 4, 0,
            )

    @staticmethod
    @inline(.always)
    def swish(part: Wide) -> Wide:
        return part / (1 + exp(-part))

    def pass_row(self, op: Op, index: Int):
        var source = at[Float32](op.sources[0] + index * op.strides[0])
        var target = at[Float32](op.target + index * op.stride)
        if op.code == NORM:
            for part in range(0, op.width, op.size):
                self.normalize(
                    source.unsafe_offset(part),
                    target.unsafe_offset(part),
                    at[Float32](op.weights),
                    op.size,
                )
        elif op.code == CENTER:
            for part in range(0, op.width, op.size):
                self.center(
                    source.unsafe_offset(part),
                    target.unsafe_offset(part),
                    at[Float32](op.weights),
                    op.size,
                )
        elif op.code == FILL:
            self.inputs[op.kind].fill(index, source)
        elif op.code == ADD or op.code == TIMES:
            var other = at[Float32](
                op.weights if op.weights else op.sources[1]
                + index * op.strides[1]
            )
            if op.code == ADD:
                for step in range(0, op.width, 16):
                    target.unsafe_store(
                        step,
                        source.unsafe_load[width=16](step)
                        + other.unsafe_load[width=16](step),
                    )
            else:
                for step in range(0, op.width, 16):
                    target.unsafe_store(
                        step,
                        source.unsafe_load[width=16](step)
                        * other.unsafe_load[width=16](step),
                    )
        elif op.code == SCALE:
            for step in range(0, op.width, 16):
                target.unsafe_store(
                    step, source.unsafe_load[width=16](step) * op.factor
                )
        elif op.code == GATED:
            var other = at[Float32](op.sources[1] + index * op.strides[1])
            for step in range(0, op.width, 16):
                target.unsafe_store(
                    step,
                    Self.swish(source.unsafe_load[width=16](step))
                    * other.unsafe_load[width=16](step),
                )
        elif op.code == SILU:
            for step in range(0, op.width, 16):
                target.unsafe_store(
                    step, Self.swish(source.unsafe_load[width=16](step))
                )
        elif op.code == GELU:
            for step in range(0, op.width, 16):
                var part = source.unsafe_load[width=16](step)
                var bend = part * (part * part * 0.044715 + 1) * -1.5957691216
                target.unsafe_store(step, part / (1 + exp(bend)))
        elif op.code == RELU:
            for step in range(0, op.width, 16):
                target.unsafe_store(
                    step, max(source.unsafe_load[width=16](step), Wide(0))
                )
        elif op.code == ROTATE:
            for head in range(0, op.width, self.head_width):
                var turns = self.angles(index, op.skip)
                var left = source.unsafe_offset(head)
                var right = target.unsafe_offset(head)
                if self.recipe.turn % 32:
                    self.rotate[8](turns, left, right, op.size == 1)
                else:
                    self.rotate[16](turns, left, right, op.size == 1)
        elif op.code == STORE:
            self.store(op, index)
        elif op.code == EMBED:
            var token = Int(at[Int32](self.tokens.address).unsafe_load(index))
            Source.floats(self.words, token, target)
        elif op.code == SIGMOID:
            for step in range(0, op.width, 16):
                target.unsafe_store(
                    step, 1 / (1 + exp(-source.unsafe_load[width=16](step)))
                )
        elif op.code == EXP:
            for step in range(0, op.width, 16):
                target.unsafe_store(
                    step, exp(source.unsafe_load[width=16](step))
                )
        elif op.code == SOFTPLUS:
            for step in range(0, op.width, 16):
                var part = source.unsafe_load[width=16](step)
                target.unsafe_store(
                    step, max(part, Wide(0)) + log(1 + exp(-abs(part)))
                )
        elif op.code == TAKE:
            var place = 0
            for start in range(0, op.width // op.size * op.skip, op.skip):
                for step in range(0, op.size, 16):
                    target.unsafe_store(
                        place, source.unsafe_load[width=16](start + step)
                    )
                    place += 16
        elif op.code == UNIT:
            for part in range(0, op.width, op.size):
                var total = Wide(0)
                for step in range(part, part + op.size, 16):
                    var value = source.unsafe_load[width=16](step)
                    total = value.fma(value, total)
                var scale = 1 / sqrt(total.reduce_add() + self.epsilon)
                for step in range(part, part + op.size, 16):
                    target.unsafe_store(
                        step, source.unsafe_load[width=16](step) * scale
                    )

    def center(
        self, source: Floats, target: Floats, gains: Floats, width: Int
    ):
        var total = Wide(0)
        for step in range(0, width, 16):
            total += source.unsafe_load[width=16](step)
        var middle = Wide(total.reduce_add() / Float32(width))
        total = Wide(0)
        for step in range(0, width, 16):
            var part = source.unsafe_load[width=16](step) - middle
            total = part.fma(part, total)
        var scale = 1 / sqrt(
            total.reduce_add() / Float32(width) + self.epsilon
        )
        for step in range(0, width, 16):
            target.unsafe_store(
                step,
                (source.unsafe_load[width=16](step) - middle)
                * scale
                * gains.unsafe_load[width=16](step),
            )

    @inline(.always)
    def normalize(
        self, source: Floats, target: Floats, gains: Floats, width: Int
    ):
        var total = Wide(0)
        for step in range(0, width, 16):
            var part = source.unsafe_load[width=16](step)
            total = part.fma(part, total)
        var scale = 1 / sqrt(
            total.reduce_add() / Float32(width) + self.epsilon
        )
        for step in range(0, width, 16):
            target.unsafe_store(
                step,
                source.unsafe_load[width=16](step)
                * scale
                * gains.unsafe_load[width=16](step),
            )

    @inline(.always)
    def rotate[
        ways: Int
    ](self, turns: Floats, source: Floats, target: Floats, pairs: Bool):
        var half = self.recipe.turn // 2
        for step in range(0, half, ways):
            var cosine = turns.unsafe_load[width=ways](step)
            var sine = turns.unsafe_load[width=ways](half + step)
            if pairs:
                var parts = source.unsafe_load[width = 2 * ways](
                    step * 2
                ).deinterleave()
                var even = rebind[SIMD[DType.float32, ways]](parts[0])
                var odd = rebind[SIMD[DType.float32, ways]](parts[1])
                target.unsafe_store(
                    step * 2,
                    (even * cosine - odd * sine).interleave(
                        odd * cosine + even * sine
                    ),
                )
                continue
            var left = source.unsafe_load[width=ways](step)
            var right = source.unsafe_load[width=ways](half + step)
            target.unsafe_store(step, left * cosine - right * sine)
            target.unsafe_store(half + step, right * cosine + left * sine)
        if source == target:
            return
        for step in range(half * 2, self.head_width, 16):
            target.unsafe_store(step, source.unsafe_load[width=16](step))

    @inline(.always)
    def store(self, op: Op, index: Int):
        var keys = at[Float32](op.sources[0] + index * op.strides[0])
        var values = at[Float32](op.sources[1] + index * op.strides[1])
        var slot = self.slot(index)
        var column = Int(at[Int32](self.positions.address).unsafe_load(index))
        var offset = column * self.head_width
        var base = column // 16 * 16 * self.head_width + column % 16
        for head in range(self.key_heads):
            var start = head * self.head_width
            var key_memory = at[Float16](self.memory_of(slot, op, head, 0))
            var value_memory = at[Float16](self.memory_of(slot, op, head, 1))
            for step in range(self.head_width):
                key_memory.unsafe_store(
                    base + step * 16,
                    keys.unsafe_load(start + step).cast[DType.float16](),
                )
            for step in range(0, self.head_width, 16):
                value_memory.unsafe_store(
                    offset + step,
                    values.unsafe_load[width=16](start + step).cast[
                        DType.float16
                    ](),
                )

    @inline(.always)
    def past(self, op: Op, index: Int, back: Int) -> Floats:
        var slot = self.slot(index)
        var step = 0
        while (
            step < back and index > step
            and self.slot(index - step - 1) == slot
        ):
            step += 1
        if step == back:
            return at[Float32](op.sources[0] + (index - back) * op.strides[0])
        return at[Float32](
            self.memory.address + slot * self.slot_bytes + op.memory
            + (op.size - 1 - back + step) * op.width * 4
        )

    def window(self, op: Op, index: Int):
        var target = at[Float32](op.target + index * op.stride)
        for turn in range(op.size):
            var source = self.past(op, index, op.size - 1 - turn)
            var weights = at[Float32](op.weights + turn * op.width * 4)
            for step in range(0, op.width, 16):
                var part = source.unsafe_load[width=16](
                    step
                ) * weights.unsafe_load[width=16](step)
                if turn > 0:
                    part += target.unsafe_load[width=16](step)
                target.unsafe_store(step, part)

    def keep(self, op: Op, index: Int):
        var base = self.memory.address + self.slot(
            index
        ) * self.slot_bytes + op.memory
        for turn in range(op.size - 1):
            var source = self.past(op, index, op.size - 2 - turn)
            var target = at[Float32](base + turn * op.width * 4)
            for step in range(0, op.width, 16):
                target.unsafe_store(step, source.unsafe_load[width=16](step))

    def carry(self, op: Op, unit: Int):
        var side = op.size
        var head = unit // side
        var row = at[Float32](self.memory.address)
        var slot = -1
        var query_start = head * side
        var scale = 1 / sqrt(Float32(side))
        for index in range(self.count):
            if self.slot(index) != slot:
                slot = self.slot(index)
                row = at[Float32](
                    self.memory.address + slot * self.slot_bytes + op.memory
                    + unit * side * 4
                )
            var query = at[Float32](
                op.sources[0] + index * op.strides[0] + query_start * 4
            )
            var key = at[Float32](
                op.sources[1] + index * op.strides[1] + query_start * 4
            )
            var value = at[Float32](
                op.sources[2] + index * op.strides[2]
            ).unsafe_load(unit)
            var fade = at[Float32](
                op.sources[3] + index * op.strides[3]
            ).unsafe_load(head)
            var gate = at[Float32](
                op.sources[4] + index * op.strides[4]
            ).unsafe_load(head)
            var first = Wide(0)
            var second = Wide(0)
            for step in range(0, side, 32):
                first = row.unsafe_load[width=16](step).fma(
                    key.unsafe_load[width=16](step), first
                )
                second = row.unsafe_load[width=16](step + 16).fma(
                    key.unsafe_load[width=16](step + 16), second
                )
            var change = Wide(
                (value - (first + second).reduce_add() * fade) * gate
            )
            var fading = Wide(fade)
            first = Wide(0)
            second = Wide(0)
            for step in range(0, side, 32):
                var low = row.unsafe_load[width=16](step).fma(
                    fading, change * key.unsafe_load[width=16](step)
                )
                var high = row.unsafe_load[width=16](step + 16).fma(
                    fading, change * key.unsafe_load[width=16](step + 16)
                )
                row.unsafe_store(step, low)
                row.unsafe_store(step + 16, high)
                first = low.fma(query.unsafe_load[width=16](step), first)
                second = high.fma(query.unsafe_load[width=16](step + 16), second)
            at[Float32](op.target + index * op.stride).unsafe_store(
                unit, (first + second).reduce_add() * scale
            )

    @inline(.always)
    def follows(self, first: Int, last: Int) -> Bool:
        var places = at[Int32](self.places.address)
        var positions = at[Int32](self.positions.address)
        return (
            places.unsafe_load(first) == places.unsafe_load(last)
            and positions.unsafe_load(last) - positions.unsafe_load(first)
            == Int32(last - first)
        )

    @inline(.always)
    def attend[
        size: Int
    ](self, op: Op, index: Int, head: Int, thread: Int):
        comptime WAYS = 2 if size > 1 else 4
        var slot = Int(at[Int32](self.places.address).unsafe_load(index))
        var length = (
            Int(at[Int32](self.positions.address).unsafe_load(index)) + 1
        )
        var longest = length + size - 1
        var shared = head * self.key_heads // self.heads
        var keys = at[Float16](self.memory_of(slot, op, shared, 0))
        var values = at[Float16](self.memory_of(slot, op, shared, 1))
        var start = head * self.head_width
        var span = op.strides[0] // 4
        var query = at[Float32](
            op.sources[0] + (index * span + start) * 4
        )
        var room = self.context + 64
        var scores = at[Float32](
            self.scratch.address + thread * TILE * room * 4
        )
        var scale = 1 / sqrt(Float32(self.head_width))
        for place in range(0, longest, 16):
            var totals = Array[Wide, size * WAYS](fill=Wide(0))
            var key = keys.unsafe_offset(place * self.head_width)
            for step in range(0, self.head_width, WAYS):
                comptime for way in range(WAYS):
                    var column = key.unsafe_load[width=16](
                        (step + way) * 16
                    ).cast[DType.float32]()
                    comptime for each in range(size):
                        totals[each * WAYS + way] = Wide(
                            query.unsafe_load(each * span + step + way)
                        ).fma(column, totals[each * WAYS + way])
            comptime for each in range(size):
                var total = totals[each * WAYS]
                comptime for way in range(1, WAYS):
                    total += totals[each * WAYS + way]
                scores.unsafe_store(each * room + place, total * scale)
        comptime for each in range(size):
            if op.size > 0:
                for place in range(length + each - op.size):
                    scores.unsafe_store(each * room + place, Float32(-1e30))
            Self.soften(scores.unsafe_offset(each * room), length + each)
            for place in range(length + each, longest):
                scores.unsafe_store(each * room + place, Float32(0))
        for step in range(0, self.head_width, 32):
            var totals = Array[Wide, size * 2](fill=Wide(0))
            for place in range(longest):
                var value = values.unsafe_offset(
                    place * self.head_width + step
                )
                var low = value.unsafe_load[width=16]().cast[DType.float32]()
                var high = value.unsafe_load[width=16](16).cast[
                    DType.float32
                ]()
                comptime for each in range(size):
                    var weight = Wide(scores.unsafe_load(each * room + place))
                    totals[each * 2] = weight.fma(low, totals[each * 2])
                    totals[each * 2 + 1] = weight.fma(
                        high, totals[each * 2 + 1]
                    )
            comptime for each in range(size):
                var target = at[Float32](
                    op.target
                    + (index + each) * op.stride
                    + (start + step) * 4
                )
                target.unsafe_store(totals[each * 2])
                if step + 16 < self.head_width:
                    target.unsafe_store(16, totals[each * 2 + 1])

    @staticmethod
    @inline(.always)
    def soften(scores: Floats, length: Int):
        for step in range(length, (length + 15) // 16 * 16):
            scores.unsafe_store(step, Float32(-1e30))
        var peaks = Wide(-1e30)
        for step in range(0, length, 16):
            peaks = max(peaks, scores.unsafe_load[width=16](step))
        var peak = peaks.reduce_max()
        var mass = Wide(0)
        for step in range(0, length, 16):
            var part = exp(scores.unsafe_load[width=16](step) - peak)
            scores.unsafe_store(step, part)
            mass += part
        var share = 1 / mass.reduce_add()
        for step in range(0, length, 16):
            scores.unsafe_store(
                step, scores.unsafe_load[width=16](step) * share
            )

    def choose(self, index: Int, want: Int):
        var logits = at[Float32](
            self.logits.address
            + want * self.pad(self.head.rows) * 4
        )
        if self.tilt:
            for start in range(self.vocabulary):
                logits[start] += at[Float32](self.tilt)[start]
        var scores = at[Float32](self.choice_scores.address + want * CHOICES * 4)
        var words = at[Int32](self.choice_words.address + want * CHOICES * 4)
        for step in range(CHOICES):
            scores.unsafe_store(step, Float32(-1e30))
            words.unsafe_store(step, Int32(0))
        var floor = Float32(-1e30)
        var weakest = 0
        for start in range(0, self.vocabulary, 16):
            var part = logits.unsafe_load[width=16](start)
            if part.reduce_max() <= floor:
                continue
            for lane in range(min(16, self.vocabulary - start)):
                if part[lane] <= floor:
                    continue
                scores.unsafe_store(weakest, part[lane])
                words.unsafe_store(weakest, Int32(start + lane))
                var lowest = scores.unsafe_load[width=16](0)
                for step in range(16, CHOICES, 16):
                    lowest = min(lowest, scores.unsafe_load[width=16](step))
                floor = lowest.reduce_min()
                weakest = 0
                while weakest < CHOICES - 1 and scores[weakest] != floor:
                    weakest += 1
        var highest = scores.unsafe_load[width=16](0)
        for step in range(16, CHOICES, 16):
            highest = max(highest, scores.unsafe_load[width=16](step))
        var hopeless = highest.reduce_max() - MARGIN
        var values = self.result(index)
        for step in range(CHOICES):
            if scores.unsafe_load(step) < hopeless:
                continue
            scores.unsafe_store(
                step,
                Source.dot(self.exact, Int(words.unsafe_load(step)), values)
                + (
                    at[Float32](self.tilt)[
                        Int(words.unsafe_load(step))
                    ] if self.tilt else 0
                ),
            )
