from std.ffi import external_call
from std.memory import bitcast

from .gguf import ModelFile, Tensor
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
comptime PICK = 12
comptime HEED = 13
comptime EMBED = 14
comptime SMALL_PRESS = 15
comptime LARGE_PRESS = 16
comptime WIDE_PRESS = 17
comptime ATTEND_PRESS = 18
comptime TRAYS = 2
comptime PRESSED = 16
comptime WIDE = 32
comptime HALF = 64
comptime FEW = 4
comptime SHARE = 8
comptime LANES = 128
comptime WARP = 32
comptime PLENTY = 400
comptime GROUP = 4


def pad(size: Int) -> Int:
    return (size + ROWS - 1) // ROWS * ROWS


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
    var vocabulary: Int
    var epsilon: Float32

    def asked_width(self) -> Int:
        return pad(self.width) + 2 * pad(self.key_heads * self.head_width)


@fieldwise_init
struct Sheet(Copyable):
    var address: Int
    var blocks: Int
    var rows: Int
    var small: Bool


@fieldwise_init
struct Step(Copyable):
    var ask: Sheet
    var merge: Sheet
    var lift: Sheet
    var down: Sheet
    var query_bias: Int
    var key_bias: Int
    var value_bias: Int
    var attention_norm: Int
    var feed_norm: Int


@fieldwise_init
struct Table(Copyable):
    var address: Int
    var kind: Int


@fieldwise_init
struct Desk(Copyable):
    var tokens: Int
    var positions: Int
    var places: Int
    var wanted: Int
    var turns: Int
    var settings: Int
    var chosen: Int

    def __init__(out self, address: Int, shape: Shape):
        var row = shape.batch * 4
        self.tokens = address
        self.positions = address + row
        self.places = address + row * 2
        self.wanted = address + row * 3
        self.turns = address + row * 4
        self.settings = self.turns + row * shape.head_width
        self.chosen = self.settings + shape.asked * 16

    @staticmethod
    def size(shape: Shape) -> Int:
        return (
            shape.batch * 4 * (4 + shape.head_width) + shape.asked * 20 + 15
        ) // 16 * 16


struct Gpu(Movable):
    var shape: Shape
    var presses: Bool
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
    var asks: Int
    var mixed: Int
    var change: Int
    var gates: Int
    var packed: Int
    var scores: Int
    var desk: Desk
    var trays: Region
    var shared: Int
    var words: Table
    var exact: Table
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
    def copy(target: Int, source: Int, length: Int):
        external_call["mojoserve_gpu_copy", NoneType](target, source, length)

    @staticmethod
    def share(region: Region) -> Int:
        return external_call["mojoserve_gpu_share", Int](
            region.address, region.length
        )

    @staticmethod
    def send(source: Int, length: Int) raises -> Int:
        var address = Self.room(length)
        Self.put(address, source, length)
        return address

    @staticmethod
    def table(tensor: Tensor) raises -> Table:
        return Table(
            Self.send(
                tensor.address,
                ModelFile.row_bytes(tensor.kind, tensor.cols) * tensor.rows,
            ),
            tensor.kind,
        )

    def tray(self, base: Int, index: Int) -> Desk:
        return Desk(base + index * Desk.size(self.shape), self.shape)

    def chosen(self, tray: Int, want: Int) -> Int:
        return Int(
            at[Int32](self.tray(self.trays.address, tray).chosen).unsafe_load(
                want
            )
        )

    def __init__(
        out self,
        var shape: Shape,
        weights: Region,
        slot_bytes: Int,
        head: Matrix,
        words: Tensor,
        exact: Tensor,
    ) raises:
        var row = shape.batch * 4
        self.presses = external_call["mojoserve_gpu_presses", Int32]() != 0
        self.origin = weights.address
        self.weights = Self.send(weights.address, weights.length)
        self.slot_bytes = slot_bytes
        self.memory = Self.room(slot_bytes * shape.slots)
        self.state = Self.room(row * shape.width)
        self.spare = Self.room(row * shape.width)
        self.normed = Self.room(row * shape.width)
        self.mixed = Self.room(row * shape.width)
        self.asks = Self.room(row * shape.asked_width())
        self.change = Self.room(row * pad(shape.width))
        self.gates = Self.room(row * 2 * pad(shape.hidden))
        self.packed = Self.room(row // 2 * pad(shape.hidden))
        self.scores = Self.room(row * shape.heads * shape.context)
        self.desk = Desk(Self.room(Desk.size(shape)), shape)
        self.trays = Region(Desk.size(shape) * TRAYS)
        self.shared = Self.share(self.trays)
        self.words = Self.table(words)
        self.exact = self.words.copy()
        if exact.address != words.address:
            self.exact = Self.table(exact)
        self.picked = Self.room(shape.asked * shape.width * 4)
        self.logits = Self.room(shape.asked * head.groups * ROWS * 4)
        self.shape = shape^
        self.steps = List[Step]()
        self.head = Sheet(0, 0, 0, True)
        self.final_norm = 0
        self.head = self.sheet(head)

    def sheet(self, *neighbours: Matrix) -> Sheet:
        var groups = 0
        for index in range(len(neighbours)):
            groups += neighbours[index].groups
        ref first = neighbours[0]
        return Sheet(
            self.weights + first.address - self.origin,
            first.blocks,
            groups * ROWS,
            first.small,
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
        self,
        sheet: Sheet,
        inputs: Int,
        stride: Int,
        count: Int,
        target: Int,
        halved: Bool = False,
    ):
        var width = 0 if count == 1 else 1 if count <= 4 else 2
        var tile = 1 if count == 1 else 4 if count <= 4 else 8
        var kernel = (SMALL if sheet.small else LARGE) + width
        var press = self.presses and count > FEW
        if press:
            kernel = SMALL_PRESS if sheet.small else LARGE_PRESS
            tile = PRESSED
            if sheet.small and count > PRESSED:
                kernel = WIDE_PRESS
                tile = WIDE
        var groups = sheet.rows // ROWS
        var tiles = (count + tile - 1) // tile
        var lanes = WARP if groups * tiles > PLENTY and not press else LANES
        if kernel == WIDE_PRESS and sheet.blocks < HALF:
            lanes = HALF
        Self.run(
            kernel,
            groups,
            tiles,
            1,
            lanes,
            sheet.address,
            sheet.blocks,
            self.packed if press else inputs,
            stride,
            count,
            target,
            sheet.rows,
            Int(halved),
        )

    def packs(self, count: Int) -> Int:
        return self.packed if self.presses and count > FEW else 0

    def join(
        self,
        source: Int,
        change: Int,
        gains: Int,
        target: Int,
        count: Int,
        final: Bool = False,
    ):
        Self.run(
            JOIN,
            1,
            count,
            1,
            LANES,
            source,
            change,
            pad(self.shape.width),
            gains,
            self.shape.width,
            target,
            self.normed,
            0 if final else self.packs(count),
            Int(bitcast[DType.uint32](self.shape.epsilon)),
        )

    def attend(
        self,
        step: Step,
        index: Int,
        count: Int,
        longest: Int,
        alone: Bool,
        ends: Bool,
    ):
        ref shape = self.shape
        var span = shape.asked_width()
        var keys = self.asks + pad(shape.width) * 4
        var values = keys + pad(shape.key_heads * shape.head_width) * 4
        var memory = self.memory + index * (
            shape.key_heads * shape.head_width * shape.context * 4
        )
        self.multiply(step.ask, self.normed, shape.width, count, self.asks)
        Self.run(
            REMEMBER, Self.blocks_for(shape.width // 2), count, 1, LANES,
            self.asks, span, step.query_bias, keys, values, span,
            step.key_bias, step.value_bias, self.desk.turns, shape.heads,
            shape.key_heads, shape.head_width, self.desk.positions, self.desk.places,
            memory, shape.context, self.slot_bytes,
        )
        if ends:
            return
        if self.presses and alone and count > FEW:
            Self.run(
                ATTEND_PRESS, shape.heads, (count + PRESSED - 1) // PRESSED, 1,
                HALF, self.asks, span, shape.heads, shape.key_heads,
                shape.head_width, self.desk.positions, self.desk.places, memory,
                shape.context, self.slot_bytes, self.packed, shape.width, count,
            )
            self.multiply(
                step.merge, self.mixed, shape.width, count, self.change
            )
            return
        if count > FEW:
            var fan = shape.heads // shape.key_heads
            Self.run(
                HEED, (fan + SHARE - 1) // SHARE * shape.key_heads, count, 1,
                LANES, self.asks, span, shape.heads, shape.key_heads,
                shape.head_width, self.desk.positions, self.desk.places, memory,
                shape.context, self.slot_bytes, self.scores, self.mixed,
                shape.width, count, self.packs(count),
            )
            self.multiply(
                step.merge, self.mixed, shape.width, count, self.change
            )
            return
        Self.run(
            SCORE, Self.blocks_for(longest), shape.heads,
            (count + GROUP - 1) // GROUP, LANES,
            self.asks, span, shape.heads, shape.key_heads,
            shape.head_width, self.desk.positions, self.desk.places, memory,
            shape.context, self.slot_bytes, self.scores, count,
        )
        Self.run(
            MIX, shape.heads, count, 1, LANES,
            self.scores, shape.heads, shape.key_heads, shape.head_width,
            self.desk.positions, self.desk.places, memory, shape.context,
            self.slot_bytes, self.mixed,
            shape.width, count,
        )
        self.multiply(step.merge, self.mixed, shape.width, count, self.change)

    def compute(
        self,
        count: Int,
        wants: Int,
        longest: Int,
        alone: Bool,
        tray: Int,
    ):
        var blocks = 1
        while blocks * LANES < longest:
            blocks *= 2
        var key = ((blocks * 1024 + count) * 1024 + wants) * 2 + Int(alone)
        key = key * TRAYS + tray
        if external_call["mojoserve_gpu_record", Int32](key):
            self.pass_layers(count, wants, blocks * LANES, alone, tray)
        external_call["mojoserve_gpu_launch", NoneType]()

    @staticmethod
    def wait():
        external_call["mojoserve_gpu_wait", NoneType]()

    def pass_layers(
        self,
        count: Int,
        wants: Int,
        longest: Int,
        alone: Bool,
        tray: Int,
    ):
        ref shape = self.shape
        var hidden = pad(shape.hidden)
        var desk = self.tray(self.shared, tray)
        Self.copy(self.desk.tokens, desk.tokens, shape.batch * 16)
        Self.copy(self.desk.turns, desk.turns, count * shape.head_width * 4)
        Self.copy(self.desk.settings, desk.settings, max(wants, 1) * 16)
        Self.run(
            EMBED, Self.blocks_for(shape.width), count, 1, LANES,
            self.words.address, self.words.kind, shape.width,
            self.desk.tokens, self.desk.chosen, self.spare,
        )
        self.join(
            self.spare, 0, self.steps[0].attention_norm, self.state, count
        )
        for index in range(len(self.steps)):
            ref step = self.steps[index]
            var ends = wants == 0 and index + 1 == len(self.steps)
            self.attend(step, index, count, longest, alone, ends)
            if ends:
                return
            self.join(
                self.state, self.change, step.feed_norm, self.spare, count
            )
            self.multiply(
                step.lift, self.normed, shape.width, count, self.gates,
                self.packs(count) != 0,
            )
            Self.run(
                ACTIVATE, Self.blocks_for(shape.hidden // 4), count, 1, LANES,
                self.gates, hidden, hidden * 2, shape.hidden,
                self.packs(count),
            )
            self.multiply(step.down, self.gates, hidden * 2, count, self.change)
            var next = self.final_norm
            if index + 1 < len(self.steps):
                next = self.steps[index + 1].attention_norm
            self.join(
                self.spare, self.change, next, self.state, count,
                index + 1 == len(self.steps),
            )
        Self.run(
            COLLECT, Self.blocks_for(shape.width // 4), count, 1, LANES,
            self.normed, self.desk.wanted, shape.width, self.picked,
            self.packs(wants),
        )
        self.multiply(self.head, self.picked, shape.width, wants, self.logits)
        Self.run(
            PICK, wants, 1, 1, LANES,
            self.logits, self.head.rows, shape.vocabulary,
            self.exact.address, self.exact.kind, shape.width, self.picked,
            self.desk.settings, self.desk.chosen, desk.chosen,
        )
