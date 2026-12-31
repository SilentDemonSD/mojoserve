from std.ffi import external_call
from std.memory import bitcast

from .kernels import ROWS, Matrix
from .memory import Region, at

comptime SMALL = 0
comptime LARGE = 3
comptime JOIN = 6
comptime REMEMBER = 7
comptime SCORE = 8
comptime MIX = 9
comptime ACTIVATE = 10
comptime COLLECT = 11
comptime LANES = 128
comptime WARP = 32
comptime TALL = 8192


@fieldwise_init
struct Shape(Copyable):
    var width: Int
    var hidden: Int
    var heads: Int
    var key_heads: Int
    var head_width: Int
    var context: Int
    var batch: Int
    var slots: Int
    var asked: Int
    var epsilon: Float32


@fieldwise_init
struct Sheet(Copyable):
    var address: Int
    var blocks: Int
    var rows: Int
    var small: Bool


@fieldwise_init
struct Step(Copyable):
    var query: Sheet
    var key: Sheet
    var value: Sheet
    var merge: Sheet
    var gate: Sheet
    var up: Sheet
    var down: Sheet
    var query_bias: Int
    var key_bias: Int
    var value_bias: Int
    var attention_norm: Int
    var feed_norm: Int


struct Gpu(Movable):
    var shape: Shape
    var steps: List[Step]
    var head: Sheet
    var final_norm: Int
    var weights: Int
    var origin: Int
    var slot_bytes: Int
    var memory: Int
    var state: Int
    var spare: Int
    var normed: Int
    var queries: Int
    var keys: Int
    var values: Int
    var mixed: Int
    var change: Int
    var gates: Int
    var lifts: Int
    var scores: Int
    var turns: Int
    var positions: Int
    var places: Int
    var wanted: Int
    var picked: Int
    var logits: Int

    @staticmethod
    def open() raises:
        if not external_call["mojoserve_gpu_open", Int32]():
            raise Error("no NVIDIA graphics card or driver was found")

    @staticmethod
    def name() -> String:
        var text = List[Byte](length=128, fill=0)
        var length = external_call["mojoserve_gpu_name", Int](
            text.unsafe_ptr(), Int(len(text))
        )
        return String(from_utf8_lossy=Span(text)[:length])

    @staticmethod
    def room(length: Int) raises -> Int:
        var address = external_call["mojoserve_gpu_room", Int](length)
        if address == 0:
            raise Error("the graphics card has too little free memory")
        return address

    @staticmethod
    def put(target: Int, source: Int, length: Int):
        external_call["mojoserve_gpu_put", NoneType](target, source, length)

    @staticmethod
    def take(target: Int, source: Int, length: Int):
        external_call["mojoserve_gpu_take", NoneType](target, source, length)

    @staticmethod
    def send(source: Int, length: Int) raises -> Int:
        var address = Self.room(length)
        Self.put(address, source, length)
        return address

    @staticmethod
    def pad(size: Int) -> Int:
        return (size + ROWS - 1) // ROWS * ROWS

    def __init__(
        out self, var shape: Shape, weights: Region, slot_bytes: Int, head: Matrix
    ) raises:
        var row = shape.batch * 4
        var span = Self.pad(shape.key_heads * shape.head_width)
        self.origin = weights.address
        self.weights = Self.send(weights.address, weights.length)
        self.slot_bytes = slot_bytes
        self.memory = Self.room(slot_bytes * shape.slots)
        self.state = Self.room(row * shape.width)
        self.spare = Self.room(row * shape.width)
        self.normed = Self.room(row * shape.width)
        self.mixed = Self.room(row * shape.width)
        self.queries = Self.room(row * Self.pad(shape.width))
        self.change = Self.room(row * Self.pad(shape.width))
        self.keys = Self.room(row * span)
        self.values = Self.room(row * span)
        self.gates = Self.room(row * Self.pad(shape.hidden))
        self.lifts = Self.room(row * Self.pad(shape.hidden))
        self.scores = Self.room(row * shape.heads * shape.context)
        self.turns = Self.room(row * shape.head_width)
        self.positions = Self.room(row)
        self.places = Self.room(row)
        self.wanted = Self.room(row)
        self.picked = Self.room(shape.asked * shape.width * 4)
        self.logits = Self.room(shape.asked * Self.pad(head.rows) * 4)
        self.shape = shape^
        self.steps = List[Step]()
        self.head = Sheet(0, 0, 0, True)
        self.final_norm = 0
        self.head = self.sheet(head)

    def sheet(self, matrix: Matrix) -> Sheet:
        return Sheet(
            self.weights + matrix.address - self.origin,
            matrix.blocks,
            matrix.groups * ROWS,
            matrix.small,
        )

    @staticmethod
    def run(kernel: Int, x: Int, y: Int, z: Int, lanes: Int, *values: Int):
        var cells = Array[Int, 20](fill=0)
        for index in range(len(values)):
            cells[index] = values[index]
        external_call["mojoserve_gpu_run", NoneType](
            Int32(kernel),
            Int32(x),
            Int32(y),
            Int32(z),
            Int32(lanes),
            Pointer(to=cells),
            Int32(len(values)),
        )

    @staticmethod
    def blocks_for(lanes: Int) -> Int:
        return (lanes + LANES - 1) // LANES

    def multiply(
        self, sheet: Sheet, inputs: Int, stride: Int, count: Int, target: Int
    ):
        var width = 0 if count == 1 else 1 if count <= 4 else 2
        var tile = 1 if count == 1 else 4 if count <= 4 else 8
        Self.run(
            (SMALL if sheet.small else LARGE) + width,
            sheet.rows // ROWS,
            (count + tile - 1) // tile,
            1,
            WARP if sheet.rows > TALL else LANES,
            sheet.address,
            sheet.blocks,
            inputs,
            stride,
            count,
            target,
            sheet.rows,
        )

    def join(self, source: Int, change: Int, gains: Int, target: Int, count: Int):
        Self.run(
            JOIN,
            1,
            count,
            1,
            LANES,
            source,
            change,
            Self.pad(self.shape.width),
            gains,
            self.shape.width,
            target,
            self.normed,
            Int(bitcast[DType.uint32](self.shape.epsilon)),
        )

    def attend(self, step: Step, index: Int, count: Int, longest: Int):
        ref shape = self.shape
        var width = Self.pad(shape.width)
        var span = Self.pad(shape.key_heads * shape.head_width)
        var memory = self.memory + index * (
            shape.key_heads * shape.head_width * shape.context * 4
        )
        self.multiply(step.query, self.normed, shape.width, count, self.queries)
        self.multiply(step.key, self.normed, shape.width, count, self.keys)
        self.multiply(step.value, self.normed, shape.width, count, self.values)
        Self.run(
            REMEMBER, Self.blocks_for(shape.width // 2), count, 1, LANES,
            self.queries, width, step.query_bias, self.keys, self.values, span,
            step.key_bias, step.value_bias, self.turns, shape.heads,
            shape.key_heads, shape.head_width, self.positions, self.places,
            memory, shape.context, self.slot_bytes,
        )
        Self.run(
            SCORE, Self.blocks_for(longest), shape.heads, count, LANES,
            self.queries, width, shape.heads, shape.key_heads,
            shape.head_width, self.positions, self.places, memory,
            shape.context, self.slot_bytes, self.scores,
        )
        Self.run(
            MIX, shape.heads, count, 1, LANES,
            self.scores, shape.heads, shape.key_heads, shape.head_width,
            self.positions, self.places, memory, shape.context,
            self.slot_bytes, self.mixed, shape.width,
        )
        self.multiply(step.merge, self.mixed, shape.width, count, self.change)

    def compute(
        self,
        count: Int,
        wants: Int,
        longest: Int,
        state: Int,
        turns: Int,
        positions: Int,
        places: Int,
        wanted: Int,
        picked: Int,
        logits: Int,
    ):
        ref shape = self.shape
        Self.put(self.state, state, count * shape.width * 4)
        Self.put(self.turns, turns, count * shape.head_width * 4)
        Self.put(self.positions, positions, count * 4)
        Self.put(self.places, places, count * 4)
        Self.put(self.wanted, wanted, count * 4)
        var blocks = Self.blocks_for(longest)
        var key = (blocks * 1024 + count) * 1024 + wants
        if external_call["mojoserve_gpu_record", Int32](key):
            self.pass_layers(count, wants, blocks * LANES)
        external_call["mojoserve_gpu_launch", NoneType]()
        if wants > 0:
            Self.take(logits, self.logits, wants * self.head.rows * 4)
            Self.take(picked, self.picked, wants * shape.width * 4)

    def pass_layers(self, count: Int, wants: Int, longest: Int):
        ref shape = self.shape
        var hidden = Self.pad(shape.hidden)
        self.join(
            self.state, 0, self.steps[0].attention_norm, self.state, count
        )
        for index in range(len(self.steps)):
            ref step = self.steps[index]
            self.attend(step, index, count, longest)
            self.join(
                self.state, self.change, step.feed_norm, self.spare, count
            )
            self.multiply(step.gate, self.normed, shape.width, count, self.gates)
            self.multiply(step.up, self.normed, shape.width, count, self.lifts)
            Self.run(
                ACTIVATE, Self.blocks_for(shape.hidden), count, 1, LANES,
                self.gates, self.lifts, hidden, shape.hidden,
            )
            self.multiply(step.down, self.gates, hidden, count, self.change)
            var next = self.final_norm
            if index + 1 < len(self.steps):
                next = self.steps[index + 1].attention_norm
            self.join(self.spare, self.change, next, self.state, count)
        if wants == 0:
            return
        Self.run(
            COLLECT, Self.blocks_for(shape.width), count, 1, LANES,
            self.normed, self.wanted, shape.width, self.picked,
        )
        self.multiply(self.head, self.picked, shape.width, wants, self.logits)
