from std.ffi import external_call
from std.memory import bitcast
from std.sys import size_of

from .codes import ATTEND, CARRY, MAMBA, MULTIPLY
from .gguf import F16, F32, Q4_0, Q8_0, ModelFile, Tensor
from .kernels import BLOCK, Q4_BYTES, Q8_BYTES, ROWS, Matrix, Source
from .memory import Region, at

comptime SCORE = 9
comptime MIX = 10
comptime COLLECT = 11
comptime PICK = 12
comptime HEED = 13
comptime PLAY = 14
comptime CARRIES = 15
comptime PLAYS = [34, 35, 46]
comptime PLAYERS = 16
comptime PRESS = 19
comptime WIDE_PRESS = 22
comptime ATTEND_PRESS = 25
comptime HEADS_PRESS = 26
comptime LONGEST = 256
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
comptime SLAB = 64
comptime CELLS = 16
comptime STEPS = 32
comptime TAPS = 8


def pad(size: Int) -> Int:
    return (size + ROWS - 1) // ROWS * ROWS


@fieldwise_init
struct Shape(Copyable):
    var width: Int
    var heads: Int
    var key_heads: Int
    var head_width: Int
    var turn: Int
    var bases: Int
    var context: Int
    var batch: Int
    var slots: Int
    var asked: Int
    var vocabulary: Int
    var epsilon: Float32

    def turned(self) -> Int:
        return self.turn * self.bases


@fieldwise_init
struct Sheet(Copyable):
    var address: Int
    var blocks: Int
    var rows: Int
    var grade: Int


@fieldwise_init
struct Act(Copyable):
    var code: Int
    var first: Int
    var last: Int
    var sheet: Sheet
    var spots: Int
    var inputs: Int
    var direct: Int
    var cols: Int
    var target: Int
    var sources: Array[Int, 5]
    var memory: Int
    var size: Int
    var units: Int
    var skip: Int
    var spread: Int
    var lasting: Bool
    var idle: Bool
    var skills: Int

    def __init__(out self, code: Int, number: Int):
        self.code = code
        self.first = number
        self.last = number
        self.sheet = Sheet(0, 0, 0, 0)
        self.spots = 0
        self.inputs = 0
        self.direct = 0
        self.cols = 0
        self.target = 0
        self.sources = Array[Int, 5](fill=0)
        self.memory = 0
        self.size = 0
        self.units = 0
        self.skip = 0
        self.spread = 0
        self.lasting = False
        self.idle = False
        self.skills = 0

    def player(self) -> Int:
        comptime for index in range(len(PLAYS)):
            comptime kind = PLAYS[index]
            if self.skills & ~kind == 0:
                return PLAYERS + index
        return PLAY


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
        self.settings = self.turns + row * shape.turned()
        self.chosen = self.settings + shape.asked * 16

    @staticmethod
    def size(shape: Shape) -> Int:
        return (
            shape.batch * 4 * (4 + shape.turned()) + shape.asked * 20 + 15
        ) // 16 * 16


struct Gpu(Movable):
    var shape: Shape
    var presses: Bool
    var few: Int
    var acts: List[Act]
    var quiet: Int
    var head: Sheet
    var weights: Int
    var origin: Int
    var slot_bytes: Int
    var memory: Int
    var span: Int
    var rows: Int
    var inputs: Dict[Int, Int]
    var scores: Int
    var desk: Desk
    var trays: Region
    var shared: Int
    var words: Table
    var exact: Table
    var tilt: Int
    var final: Int
    var board: Int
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
    def send_all[T: Copyable](values: List[T]) raises -> Int:
        return Self.send(
            Int(values.unsafe_ptr()), len(values) * size_of[T]()
        )

    @staticmethod
    def table(tensor: Tensor) raises -> Table:
        if tensor.kind in (F32, F16, Q4_0, Q8_0):
            return Table(
                Self.send(
                    tensor.address,
                    ModelFile.row_bytes(tensor.kind, tensor.cols)
                    * tensor.rows,
                ),
                tensor.kind,
            )
        var blocks = tensor.cols // BLOCK
        var plain = Region(tensor.rows * blocks * 34)
        for row in range(tensor.rows):
            for block in range(blocks):
                var source = Source.block(tensor, row, block)
                var scale = abs(source).reduce_max() / 127
                var place = plain.address + (row * blocks + block) * 34
                at[Float16](place).unsafe_store(
                    scale.cast[DType.float16]()
                )
                at[Int8](place + 2).unsafe_store(
                    (
                        round(source / scale) if scale > 0 else source
                    ).cast[DType.int8]()
                )
        var address = Self.send(plain.address, plain.length)
        _ = plain^
        return Table(address, Q8_0)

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
        origin: Int,
        weights: Int,
        slot_bytes: Int,
        span: Int,
        head: Matrix,
        words: Tensor,
        exact: Tensor,
    ) raises:
        self.presses = external_call["mojoserve_gpu_presses", Int32]() != 0
        self.few = FEW
        self.origin = origin
        self.weights = weights
        self.slot_bytes = slot_bytes
        self.memory = Self.room(slot_bytes * shape.slots)
        self.span = span
        self.rows = Self.room(span * shape.batch)
        self.inputs = Dict[Int, Int]()
        self.scores = Self.room(
            shape.batch * 4 * shape.heads * shape.context
        )
        self.desk = Desk(Self.room(Desk.size(shape)), shape)
        self.trays = Region(Desk.size(shape) * TRAYS)
        self.shared = Self.share(self.trays)
        self.words = Self.table(words)
        self.exact = self.words.copy()
        if exact.address != words.address:
            self.exact = Self.table(exact)
        self.tilt = 0
        self.final = 0
        self.board = 0
        self.quiet = 0
        self.picked = Self.room(shape.asked * shape.width * 4)
        self.logits = Self.room(shape.asked * head.groups * ROWS * 4)
        self.shape = shape^
        self.acts = List[Act]()
        self.head = Sheet(0, 0, 0, 0)
        self.head = self.sheet(head)
        _ = self.feed(self.shape.width)

    def feed(mut self, cols: Int) raises -> Int:
        if cols not in self.inputs:
            self.inputs[cols] = Self.room(self.shape.batch * pad(cols) * 4)
        return self.inputs[cols]

    def begin(mut self, mut cells: List[Int64]) raises:
        for fact in [
            self.desk.tokens, self.desk.chosen, self.desk.positions,
            self.desk.places, self.desk.turns, self.words.address,
            self.words.kind, 0, 0, self.slot_bytes, self.shape.context,
            self.shape.key_heads, self.shape.head_width, self.shape.turn,
            self.shape.batch, 0,
        ]:
            cells.append(Int64(fact))

    def sheet(self, matrix: Matrix) -> Sheet:
        return Sheet(
            self.weights + matrix.address - self.origin,
            matrix.blocks,
            matrix.groups * ROWS,
            0 if matrix.bytes == Q4_BYTES else 1 if matrix.bytes
            == Q8_BYTES else 2,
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
        target_stride: Int,
        spots: Int,
    ):
        var width = 0 if count == 1 else 1 if count <= 4 else 2
        var tile = 1 if count == 1 else 4 if count <= 4 else 8
        var kernel = sheet.grade * 3 + width
        var press = self.presses and count > self.few
        if press:
            kernel = PRESS + sheet.grade
            tile = PRESSED
            if count > PRESSED:
                kernel = WIDE_PRESS + sheet.grade
                tile = WIDE
        var groups = sheet.rows // ROWS
        var tiles = (count + tile - 1) // tile
        var lanes = WARP if groups * tiles > PLENTY and not press else LANES
        if press and tile == WIDE and sheet.blocks < HALF:
            lanes = HALF
        Self.run(
            kernel,
            tiles,
            groups,
            1,
            lanes,
            sheet.address,
            sheet.blocks,
            inputs,
            self.masses(inputs, sheet.blocks) if press else stride,
            count,
            target,
            target_stride,
            spots,
        )

    def masses(self, inputs: Int, blocks: Int) -> Int:
        return inputs + self.shape.batch * blocks * BLOCK * 2

    def packs(self, count: Int) -> Bool:
        return self.presses and count > self.few

    def attend(self, act: Act, count: Int, longest: Int, alone: Bool):
        ref shape = self.shape
        var asks = act.sources[0]
        var stride = self.span // 4
        if (
            self.packs(count) and alone
            and shape.head_width <= LONGEST
            and (shape.head_width == SLAB or shape.head_width % (SLAB * 2) == 0)
        ):
            var thin = shape.head_width == SLAB
            var slab = SLAB if thin else SLAB * 2
            Self.run(
                ATTEND_PRESS if thin else HEADS_PRESS,
                shape.heads * ((shape.head_width + slab - 1) // slab), (count + PRESSED - 1) // PRESSED, 1,
                HALF, asks, stride, shape.heads, shape.key_heads,
                shape.head_width, self.desk.positions, self.desk.places,
                act.memory, shape.context, self.slot_bytes, act.target, stride,
                count, act.size,
            )
            return
        if count > FEW and shape.head_width <= SLAB:
            var fan = shape.heads // shape.key_heads
            Self.run(
                HEED, (fan + SHARE - 1) // SHARE * shape.key_heads, count, 1,
                LANES, asks, stride, shape.heads, shape.key_heads,
                shape.head_width, self.desk.positions, self.desk.places,
                act.memory, shape.context, self.slot_bytes, self.scores,
                act.target, stride, act.size,
            )
            return
        Self.run(
            SCORE, Self.blocks_for(longest), shape.heads,
            (count + GROUP - 1) // GROUP, LANES,
            asks, stride, shape.heads, shape.key_heads,
            shape.head_width, self.desk.positions, self.desk.places,
            act.memory, shape.context, self.slot_bytes, self.scores, count,
        )
        Self.run(
            MIX, shape.heads * ((shape.head_width + SLAB - 1) // SLAB), count,
            1, LANES,
            self.scores, shape.heads, shape.key_heads, shape.head_width,
            self.desk.positions, self.desk.places, act.memory, shape.context,
            self.slot_bytes, act.target, stride, act.size,
        )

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
        key = (key * TRAYS + tray) * (FEW + 1) + self.few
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
        var desk = self.tray(self.shared, tray)
        Self.copy(self.desk.tokens, desk.tokens, shape.batch * 16)
        for base in range(shape.bases):
            var shift = base * shape.batch * shape.turn * 4
            Self.copy(
                self.desk.turns + shift, desk.turns + shift,
                count * shape.turn * 4,
            )
        Self.copy(self.desk.settings, desk.settings, max(wants, 1) * 16)
        for index in range(len(self.acts) if wants else self.quiet):
            ref act = self.acts[index]
            if act.code == MULTIPLY:
                var direct = act.direct != 0 and not self.packs(count)
                self.multiply(
                    act.sheet, act.direct if direct else act.inputs,
                    self.span // 4 if direct else act.cols, count, self.rows,
                    self.span // 4, act.spots,
                )
            elif act.code == ATTEND:
                self.attend(act, count, longest, alone)
            elif act.code == CARRY or act.code == MAMBA:
                Self.run(
                    CARRIES, (act.units + HALF - 1) // HALF, 1, 1, LANES,
                    act.memory, self.slot_bytes, self.desk.places,
                    self.desk.positions, count, self.span, act.sources[0],
                    act.sources[1], act.sources[2], act.sources[3],
                    act.sources[4], act.target, act.size, act.units,
                    act.skip, act.spread, Int(act.code == CARRY),
                )
            elif self.packs(count) or not act.idle:
                Self.run(
                    act.player(), 1, count, 1, LANES, self.board, act.first, act.last,
                    self.span, count, Int(self.packs(count)),
                    Int(bitcast[DType.uint32](shape.epsilon)),
                )
        if wants == 0:
            return
        var packed = self.inputs.get(shape.width, 0) if self.packs(
            wants
        ) else 0
        Self.run(
            COLLECT, Self.blocks_for(shape.width // 4), count, 1, LANES,
            self.final, self.span, self.desk.wanted, shape.width, self.picked,
            packed, self.masses(packed, shape.width // BLOCK),
        )
        self.multiply(
            self.head, packed if packed else self.picked, shape.width, wants,
            self.logits, self.head.rows, 0,
        )
        Self.run(
            PICK, wants, 1, 1, LANES,
            self.logits, self.head.rows, shape.vocabulary,
            self.exact.address, self.exact.kind, shape.width, self.picked,
            self.desk.settings, self.desk.chosen, desk.chosen, self.tilt,
        )
