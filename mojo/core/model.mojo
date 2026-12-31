from std.ffi import external_call
from std.math import cos, exp, log, sin, sqrt

from .gguf import ModelFile, Tensor
from .gpu import TRAYS, Desk, Gpu, Shape, Step
from .kernels import BLOCK, ROWS, TILE, Inputs, Matrix, Source, Wide
from .memory import Region, at
from .team import Team

comptime Floats = MutPointer[Float32, MutUntrackedOrigin]
comptime Halves = MutPointer[Float16, MutUntrackedOrigin]
comptime GUESSES = 7
comptime CHOICES = 64
comptime MARGIN = Float32(6)


struct Layer(Movable):
    var query: Matrix
    var key: Matrix
    var value: Matrix
    var merge: Matrix
    var gate: Matrix
    var up: Matrix
    var down: Matrix
    var query_bias: Tensor
    var key_bias: Tensor
    var value_bias: Tensor
    var attention_norm: Tensor
    var feed_norm: Tensor

    def __init__(
        out self,
        file: ModelFile,
        index: Int,
        small: Bool,
        card: Bool,
        mut address: Int,
    ) raises:
        var prefix = String("blk.", index, ".")
        self.query = Self.load(file, prefix + "attn_q.weight", small, card, address)
        self.key = Self.load(file, prefix + "attn_k.weight", small, card, address)
        self.value = Self.load(file, prefix + "attn_v.weight", small, card, address)
        self.merge = Self.load(file, prefix + "attn_output.weight", small, card, address)
        self.gate = Self.load(file, prefix + "ffn_gate.weight", small, card, address)
        self.up = Self.load(file, prefix + "ffn_up.weight", small, card, address)
        self.down = Self.load(file, prefix + "ffn_down.weight", small, card, address)
        self.query_bias = Self.plain(file, prefix + "attn_q.bias")
        self.key_bias = Self.plain(file, prefix + "attn_k.bias")
        self.value_bias = Self.plain(file, prefix + "attn_v.bias")
        self.attention_norm = Self.plain(file, prefix + "attn_norm.weight")
        self.feed_norm = Self.plain(file, prefix + "ffn_norm.weight")

    @staticmethod
    def plain(file: ModelFile, name: String) raises -> Tensor:
        var tensor = file.tensor(name)
        if tensor.kind != 0:
            raise Error(name, " must be stored as F32")
        return tensor^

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
    var layers: List[Layer]
    var weights: Region
    var head: Matrix
    var words: Tensor
    var exact: Tensor
    var final_norm: Tensor
    var team: Team
    var memory: Region
    var slot_bytes: Int
    var state: Region
    var normed: Region
    var queries: Region
    var keys: Region
    var values: Region
    var gated: Region
    var lifted: Region
    var turns: Region
    var scratch: Region
    var logits: Region
    var settings: Region
    var choice_scores: Region
    var choice_words: Region
    var narrow: Inputs
    var broad: Inputs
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
        small: Bool,
        gpu: Bool,
        threads: Int,
        slots: Int,
        context: Int,
        batch: Int,
    ) raises:
        self.file = ModelFile(path)
        var family = self.file.texts.get("general.architecture", "")
        if family != "qwen2":
            raise Error("only qwen2 models are supported, this is ", family)
        var trained = self.file.number_of("qwen2.context_length")
        self.context = (min(context, trained) + 15) // 16 * 16
        self.width = self.file.number_of("qwen2.embedding_length")
        self.hidden = self.file.number_of("qwen2.feed_forward_length")
        self.heads = self.file.number_of("qwen2.attention.head_count")
        self.key_heads = self.file.number_of("qwen2.attention.head_count_kv")
        self.head_width = self.width // self.heads
        self.epsilon = Float32(
            self.file.numbers["qwen2.attention.layer_norm_rms_epsilon"]
        )
        var base = self.file.numbers.get("qwen2.rope.freq_base", 10000.0)
        var half = self.head_width // 2
        self.paces = [
            exp(-log(base) * Float64(step) / Float64(half))
            for step in range(half)
        ]
        if self.head_width % 32:
            raise Error("head width must be a multiple of 32")
        self.slots = slots
        self.batch = batch
        self.words = self.file.tensor("token_embd.weight")
        self.exact = (
            self.file.tensor(
                "output.weight"
            ) if "output.weight" in self.file.tensors else self.words.copy()
        )
        self.vocabulary = self.words.rows
        var total = Matrix.size(self.exact, True)
        for entry in self.file.tensors.items():
            if entry.key.startswith("blk.") and entry.value.rows > 1:
                total += Matrix.size(entry.value, small)
        self.weights = Region(total, huge=True)
        var address = self.weights.address
        self.head = Layer.load(
            self.file,
            "output.weight" if "output.weight"
            in self.file.tensors else "token_embd.weight",
            True,
            gpu,
            address,
        )
        self.final_norm = Layer.plain(self.file, "output_norm.weight")
        self.layers = List[Layer]()
        for index in range(self.file.number_of("qwen2.block_count")):
            self.layers.append(Layer(self.file, index, small, gpu, address))
        self.team = Team(threads)
        self.slot_bytes = (
            len(self.layers)
            * self.key_heads
            * self.head_width
            * self.context
            * 4
        )
        self.memory = Region(1 if gpu else self.slot_bytes * slots)
        var span = self.key_heads * self.head_width + ROWS
        self.state = Region(batch * self.width * 4)
        self.normed = Region(batch * self.width * 4)
        self.queries = Region(batch * (self.width + ROWS) * 4)
        self.keys = Region(batch * span * 4)
        self.values = Region(batch * span * 4)
        self.gated = Region(batch * (self.hidden + ROWS) * 4)
        self.lifted = Region(batch * (self.hidden + ROWS) * 4)
        self.turns = Region(batch * self.head_width * 4)
        self.scratch = Region(threads * TILE * (self.context + 64) * 4)
        var asked = max(slots, GUESSES + 1)
        self.logits = Region(
            1 if gpu else asked * (self.vocabulary + ROWS) * 4
        )
        self.settings = Region(asked * 16)
        self.choice_scores = Region(asked * CHOICES * 4)
        self.choice_words = Region(asked * CHOICES * 4)
        self.narrow = Inputs(self.width, batch)
        self.broad = Inputs(self.hidden, batch)
        self.tokens = Region(batch * 4)
        self.positions = Region(batch * 4)
        self.places = Region(batch * 4)
        self.wanted = Region(batch * 4)
        self.count = 0
        self.wants = 0
        self.gpu = None
        self.tray = 0
        if gpu:
            self.move_to_gpu(asked)

    def move_to_gpu(mut self, asked: Int) raises:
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
        gpu.final_norm = Self.send(self.final_norm)
        for index in range(len(self.layers)):
            ref layer = self.layers[index]
            gpu.steps.append(
                Step(
                    gpu.sheet(layer.query, layer.key, layer.value),
                    gpu.sheet(layer.merge),
                    gpu.sheet(layer.gate, layer.up),
                    gpu.sheet(layer.down),
                    Self.send(layer.query_bias),
                    Self.send(layer.key_bias),
                    Self.send(layer.value_bias),
                    Self.send(layer.attention_norm),
                    Self.send(layer.feed_norm),
                )
            )
        self.weights.release(0, self.weights.length)
        self.gpu = gpu^

    @staticmethod
    def send(tensor: Tensor) raises -> Int:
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
    def memory_of(self, slot: Int, layer: Int, head: Int, value: Int) -> Int:
        return (
            self.memory.address
            + slot * self.slot_bytes
            + ((layer * 2 + value) * self.key_heads + head)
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
        for index in range(len(self.layers)):
            self.pass_layer(index, thread, first, last)
        for index in range(first, last):
            var want = Int(at[Int32](self.wanted.address).unsafe_load(index))
            if want >= 0:
                self.normalize(index, self.final_norm)
                self.narrow.fill(want, self.row(self.normed, index))
        self.meet()
        self.multiply(self.head, self.narrow, self.wants, self.logits, thread)
        self.meet()

    @inline(.always)
    def row(self, region: Region, index: Int) -> Floats:
        return at[Float32](region.address + index * self.width * 4)

    def begin(self, index: Int):
        if not self.gpu:
            var token = Int(at[Int32](self.tokens.address).unsafe_load(index))
            Source.floats(self.words, token, self.row(self.state, index))
        var position = Float64(
            at[Int32](self.positions.address).unsafe_load(index)
        )
        var half = self.head_width // 2
        var turns = at[Float32](
            self.turns.address + index * self.head_width * 4
        )
        for step in range(half):
            var angle = position * self.paces[step]
            turns.unsafe_store(step, Float32(cos(angle)))
            turns.unsafe_store(half + step, Float32(sin(angle)))

    @inline(.always)
    def normalize(self, index: Int, weights: Tensor):
        var source = self.row(self.state, index)
        var target = self.row(self.normed, index)
        var gains = at[Float32](weights.address)
        var total = Wide(0)
        for step in range(0, self.width, 16):
            var part = source.unsafe_load[width=16](step)
            total = part.fma(part, total)
        var scale = 1 / sqrt(
            total.reduce_add() / Float32(self.width) + self.epsilon
        )
        for step in range(0, self.width, 16):
            target.unsafe_store(
                step,
                source.unsafe_load[width=16](step)
                * scale
                * gains.unsafe_load[width=16](step),
            )

    @inline(.always)
    def multiply(
        self,
        matrix: Matrix,
        inputs: Inputs,
        count: Int,
        target: Region,
        thread: Int,
    ):
        var share = Team.share(matrix.groups, thread, self.team.size)
        matrix.multiply(
            inputs,
            count,
            target.address,
            self.pad(matrix.rows),
            share[0],
            share[1],
        )

    @inline(.always)
    def increase(self, index: Int, source: Region):
        var state = self.row(self.state, index)
        var change = at[Float32](
            source.address + index * self.pad(self.width) * 4
        )
        for step in range(0, self.width, 16):
            state.unsafe_store(
                step,
                state.unsafe_load[width=16](step)
                + change.unsafe_load[width=16](step),
            )

    @inline(.always)
    def pass_layer(self, number: Int, thread: Int, first: Int, last: Int):
        ref layer = self.layers[number]
        for index in range(first, last):
            self.normalize(index, layer.attention_norm)
            self.narrow.fill(index, self.row(self.normed, index))
        self.meet()
        self.multiply(
            layer.query, self.narrow, self.count, self.queries, thread
        )
        self.multiply(layer.key, self.narrow, self.count, self.keys, thread)
        self.multiply(
            layer.value, self.narrow, self.count, self.values, thread
        )
        self.meet()
        for index in range(first, last):
            self.remember(layer, number, index)
        self.meet()
        var units = Team.share(
            self.count * self.heads, thread, self.team.size
        )
        var unit = units[0]
        while unit < units[1]:
            var index = unit % self.count
            var head = unit // self.count
            if (
                unit + TILE <= units[1]
                and index + TILE <= self.count
                and self.follows(index, index + TILE - 1)
            ):
                self.attend[TILE](number, index, head, thread)
                unit += TILE
            else:
                self.attend[1](number, index, head, thread)
                unit += 1
        self.meet()
        for index in range(first, last):
            self.narrow.fill(index, self.row(self.normed, index))
        self.meet()
        self.multiply(
            layer.merge, self.narrow, self.count, self.queries, thread
        )
        self.meet()
        for index in range(first, last):
            self.increase(index, self.queries)
            self.normalize(index, layer.feed_norm)
            self.narrow.fill(index, self.row(self.normed, index))
        self.meet()
        self.multiply(layer.gate, self.narrow, self.count, self.gated, thread)
        self.multiply(layer.up, self.narrow, self.count, self.lifted, thread)
        self.meet()
        for index in range(first, last):
            self.activate(index)
        self.meet()
        self.multiply(layer.down, self.broad, self.count, self.queries, thread)
        self.meet()
        for index in range(first, last):
            self.increase(index, self.queries)
        self.meet()

    @inline(.always)
    def activate(self, index: Int):
        var offset = index * self.pad(self.hidden) * 4
        var gate = at[Float32](self.gated.address + offset)
        var up = at[Float32](self.lifted.address + offset)
        for step in range(0, self.hidden, 16):
            var part = gate.unsafe_load[width=16](step)
            gate.unsafe_store(
                step,
                part / (1 + exp(-part)) * up.unsafe_load[width=16](step),
            )
        self.broad.fill(index, gate)

    @inline(.always)
    def rotate(self, index: Int, values: Floats):
        var half = self.head_width // 2
        var turns = at[Float32](
            self.turns.address + index * self.head_width * 4
        )
        for step in range(0, half, 16):
            var left = values.unsafe_load[width=16](step)
            var right = values.unsafe_load[width=16](half + step)
            var cosine = turns.unsafe_load[width=16](step)
            var sine = turns.unsafe_load[width=16](half + step)
            values.unsafe_store(step, left * cosine - right * sine)
            values.unsafe_store(half + step, right * cosine + left * sine)

    @inline(.always)
    def shift(self, values: Floats, bias: Tensor):
        var amounts = at[Float32](bias.address)
        for step in range(0, bias.cols, 16):
            values.unsafe_store(
                step,
                values.unsafe_load[width=16](step)
                + amounts.unsafe_load[width=16](step),
            )

    @inline(.always)
    def remember(self, layer: Layer, number: Int, index: Int):
        var span = self.pad(self.key_heads * self.head_width)
        var keys = at[Float32](self.keys.address + index * span * 4)
        var values = at[Float32](self.values.address + index * span * 4)
        var queries = at[Float32](
            self.queries.address + index * self.pad(self.width) * 4
        )
        self.shift(queries, layer.query_bias)
        self.shift(keys, layer.key_bias)
        self.shift(values, layer.value_bias)
        for head in range(self.heads):
            self.rotate(index, queries.unsafe_offset(head * self.head_width))
        var slot = Int(at[Int32](self.places.address).unsafe_load(index))
        var offset = (
            Int(at[Int32](self.positions.address).unsafe_load(index))
            * self.head_width
        )
        for head in range(self.key_heads):
            var start = head * self.head_width
            self.rotate(index, keys.unsafe_offset(start))
            var key_memory = at[Float16](
                self.memory_of(slot, number, head, 0)
            )
            var value_memory = at[Float16](
                self.memory_of(slot, number, head, 1)
            )
            var column = offset // self.head_width
            var base = column // 16 * 16 * self.head_width + column % 16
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
    ](self, number: Int, index: Int, head: Int, thread: Int):
        comptime WAYS = 2 if size > 1 else 4
        var slot = Int(at[Int32](self.places.address).unsafe_load(index))
        var length = (
            Int(at[Int32](self.positions.address).unsafe_load(index)) + 1
        )
        var longest = length + size - 1
        var shared = head * self.key_heads // self.heads
        var keys = at[Float16](self.memory_of(slot, number, shared, 0))
        var values = at[Float16](self.memory_of(slot, number, shared, 1))
        var start = head * self.head_width
        var span = self.pad(self.width)
        var query = at[Float32](
            self.queries.address + (index * span + start) * 4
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
                var target = self.row(self.normed, index + each).unsafe_offset(
                    start + step
                )
                target.unsafe_store(totals[each * 2])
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
        var values = self.row(self.normed, index)
        for step in range(CHOICES):
            if scores.unsafe_load(step) < hopeless:
                continue
            scores.unsafe_store(
                step,
                Source.dot(self.exact, Int(words.unsafe_load(step)), values),
            )
