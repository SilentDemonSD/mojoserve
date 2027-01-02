from std.ffi import external_call
from std.memory import bitcast
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget

from .gguf import (
    BF16, F16, F32, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, Tensor,
)
from .memory import Region, at

comptime BLOCK = 32
comptime ROWS = 32
comptime X86 = CompilationTarget.is_x86()
comptime DOT = CompilationTarget.has_neon_int8_dotprod()
comptime VNNI = CompilationTarget.has_avx512f() and CompilationTarget.has_vnni()
comptime WHOLE = DOT or VNNI
comptime LIFT = Int8(-128 if VNNI else 0)
comptime TILE = 4 if X86 else 2
comptime Q4_BYTES = 64 + 8 * 64
comptime Q4_SHIFTED = Q4_BYTES + 64
comptime Q8_BYTES = 64 + 16 * 64
comptime Wide = SIMD[DType.float32, 16]


@inline(.always)
def byte_pairs(
    weights: SIMD[DType.uint8, 64], inputs: SIMD[DType.int8, 64]
) -> SIMD[DType.int16, 32]:
    comptime if CompilationTarget.has_avx512f():
        return llvm_intrinsic[
            "llvm.x86.avx512.pmaddubs.w.512", SIMD[DType.int16, 32]
        ](bitcast[DType.int8](weights), inputs)
    else:
        var low = llvm_intrinsic[
            "llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]
        ](
            bitcast[DType.int8](weights.slice[32, offset=0]()),
            inputs.slice[32, offset=0](),
        )
        var high = llvm_intrinsic[
            "llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]
        ](
            bitcast[DType.int8](weights.slice[32, offset=32]()),
            inputs.slice[32, offset=32](),
        )
        return low.join(high)


@inline(.always)
def neighbours[
    kind: DType, size: Int
](values: SIMD[kind, size * 2]) -> SIMD[kind, size]:
    var parts = values.deinterleave()
    return rebind[SIMD[kind, size]](parts[0] + parts[1])


@inline(.always)
def dot_quarter[
    part: Int
](
    sums: SIMD[DType.int32, 16],
    weights: SIMD[DType.int8, 64],
    inputs: SIMD[DType.int8, 64],
) -> SIMD[DType.int32, 4]:
    return llvm_intrinsic[
        "llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]
    ](
        sums.slice[4, offset=part * 4](),
        weights.slice[16, offset=part * 16](),
        inputs.slice[16, offset=part * 16](),
    )


@inline(.always)
def gather(
    mut sums: SIMD[DType.int16, 32],
    weights: SIMD[DType.uint8, 64],
    inputs: SIMD[DType.int8, 64],
):
    comptime if VNNI:
        sums = bitcast[DType.int16, 32](
            llvm_intrinsic[
                "llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]
            ](bitcast[DType.int32, 16](sums), weights, inputs)
        )
    elif X86:
        sums += byte_pairs(weights, inputs)
    elif DOT:
        var before = bitcast[DType.int32, 16](sums)
        var signed = bitcast[DType.int8](weights)
        sums = bitcast[DType.int16, 32](
            dot_quarter[0](before, signed, inputs)
            .join(dot_quarter[1](before, signed, inputs))
            .join(
                dot_quarter[2](before, signed, inputs).join(
                    dot_quarter[3](before, signed, inputs)
                )
            )
        )
    else:
        sums += neighbours[DType.int16, 32](
            weights.cast[DType.int16]() * inputs.cast[DType.int16]()
        )


@inline(.always)
def settle(
    sums: SIMD[DType.int16, 32], offset: Int32
) -> SIMD[DType.int32, 16]:
    comptime if WHOLE:
        var halves = bitcast[DType.int16, 2](offset)
        return bitcast[DType.int32, 16](sums) - (
            Int32(halves[0]) + Int32(halves[1])
        )
    else:
        return word_pairs(
            sums - bitcast[DType.int16, 32](SIMD[DType.int32, 16](offset)),
            SIMD[DType.int16, 32](1),
        )


@inline(.always)
def word_pairs(
    weights: SIMD[DType.int16, 32], inputs: SIMD[DType.int16, 32]
) -> SIMD[DType.int32, 16]:
    comptime if CompilationTarget.has_avx512f():
        return llvm_intrinsic[
            "llvm.x86.avx512.pmaddw.d.512", SIMD[DType.int32, 16]
        ](weights, inputs)
    elif not X86:
        return neighbours[DType.int32, 16](
            weights.cast[DType.int32]() * inputs.cast[DType.int32]()
        )
    else:
        var low = llvm_intrinsic[
            "llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]
        ](weights.slice[16, offset=0](), inputs.slice[16, offset=0]())
        var high = llvm_intrinsic[
            "llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]
        ](weights.slice[16, offset=16](), inputs.slice[16, offset=16]())
        return low.join(high)


struct Inputs(Movable):
    var region: Region
    var cols: Int
    var blocks: Int
    var stride: Int

    def __init__(out self, cols: Int, count: Int) raises:
        self.cols = cols
        self.blocks = cols // BLOCK
        self.stride = cols * 3 + self.blocks * 8
        self.region = Region(self.stride * count)

    @inline(.always)
    def values(self, index: Int) -> Int:
        return self.region.address + index * self.stride

    @inline(.always)
    def words(self, index: Int) -> Int:
        return self.values(index) + self.cols

    @inline(.always)
    def scales(self, index: Int) -> Int:
        return self.values(index) + self.cols * 3

    @inline(.always)
    def offsets(self, index: Int) -> Int:
        return self.scales(index) + self.blocks * 4

    def fill(self, index: Int, source: MutPointer[Float32, _]):
        var values = at[Int8](self.values(index))
        var scales = at[Float32](self.scales(index))
        var offsets = at[Int32](self.offsets(index))
        var wides = at[Int16](self.words(index))
        for block in range(self.blocks):
            var low = source.unsafe_load[width=16](block * BLOCK)
            var high = source.unsafe_load[width=16](block * BLOCK + 16)
            var peak = max(abs(low), abs(high)).reduce_max()
            var scale = peak / 127
            var inverse = 1 / scale if peak > 0 else Float32(0)
            var words = (
                round(low * inverse)
                .cast[DType.int32]()
                .join(round(high * inverse).cast[DType.int32]())
            )
            values.unsafe_store(block * BLOCK, words.cast[DType.int8]())
            scales.unsafe_store(block, scale)
            var narrow = words.cast[DType.int16]()
            wides.unsafe_store(block * BLOCK, narrow)
            offsets.unsafe_store(block, Self.quads(narrow))


    @staticmethod
    @inline(.always)
    def quads(values: SIMD[DType.int16, 32]) -> Int32:
        var sums = SIMD[DType.int16, 4](0)
        comptime for step in range(8):
            sums += values.slice[4, offset=step * 4]()
        return bitcast[DType.int32, 1](
            SIMD[DType.int16, 2](sums[0] + sums[1], sums[2] + sums[3]) * 8
        )


struct Source:
    @staticmethod
    def floats(tensor: Tensor, row: Int, out_values: MutPointer[Float32, _]):
        for block in range(tensor.cols // BLOCK):
            out_values.unsafe_store(
                block * BLOCK, Self.block(tensor, row, block)
            )

    @staticmethod
    @inline(.always)
    def block(tensor: Tensor, row: Int, block: Int) -> SIMD[DType.float32, 32]:
        var index = row * (tensor.cols // BLOCK) + block
        if tensor.kind == Q4_0:
            var place = tensor.address + index * 18
            return (
                Self.nibbles(place).cast[DType.float32]() - 8
            ) * Self.half(place)
        if tensor.kind == Q8_0:
            var place = tensor.address + index * 34
            return at[Int8](place + 2).unsafe_load[width=32]().cast[
                DType.float32
            ]() * Self.half(place)
        if tensor.kind == F16:
            return (
                at[Float16](tensor.address + index * 64)
                .unsafe_load[width=32, alignment=1]()
                .cast[DType.float32]()
            )
        if tensor.kind == BF16:
            return bitcast[DType.float32, 32](
                at[UInt16](tensor.address + index * 64)
                .unsafe_load[width=32, alignment=1]()
                .cast[DType.uint32]()
                << 16
            )
        if tensor.kind == Q4_1:
            var place = tensor.address + index * 20
            return Self.nibbles(place + 2).cast[DType.float32]() * Self.half(
                place
            ) + Self.half(place + 2)
        if tensor.kind == Q5_0:
            var place = tensor.address + index * 22
            return (
                Self.fives(place + 2).cast[DType.float32]() - 16
            ) * Self.half(place)
        if tensor.kind == Q5_1:
            var place = tensor.address + index * 24
            return Self.fives(place + 4).cast[DType.float32]() * Self.half(
                place
            ) + Self.half(place + 2)
        if tensor.kind == Q6_K:
            return Self.six(tensor.address + index // 8 * 210, index % 8)
        if tensor.kind == Q4_K or tensor.kind == Q5_K:
            var size = 144 if tensor.kind == Q4_K else 176
            return Self.mixed(
                tensor.address + index // 8 * size, index % 8, size
            )
        return at[Float32](tensor.address + index * 128).unsafe_load[
            width=32, alignment=1
        ]()

    @staticmethod
    def fives(place: Int) -> SIMD[DType.uint8, 32]:
        var bits = at[UInt32](place).unsafe_load[alignment=1]()
        var tops = SIMD[DType.uint8, 32](0)
        comptime for index in range(32):
            tops[index] = UInt8(bits >> UInt32(index) & 1) << 4
        return Self.nibbles(place + 2) | tops

    @staticmethod
    def steps(
        tensor: Tensor, row: Int, block: Int
    ) -> Tuple[Float32, Float32, SIMD[DType.uint8, 32]]:
        var index = row * (tensor.cols // BLOCK) + block
        if tensor.kind == Q4_1:
            var place = tensor.address + index * 20
            var scale = Self.half(place)
            return (
                scale, scale + Self.half(place + 2) / 8,
                Self.nibbles(place + 2),
            )
        var place = tensor.address + index // 8 * 144
        var part = index % 8
        var step, shift = Self.ladder(place, part)
        var scale = Self.half(place) * step.cast[DType.float32]()
        var packed = at[UInt8](place + 16 + part // 2 * 32).unsafe_load[
            width=32
        ]()
        return (
            scale,
            scale - Self.half(place + 2) * shift.cast[DType.float32]() / 8,
            packed >> 4 if part % 2 else packed & 15,
        )

    @staticmethod
    @inline(.always)
    def ladder(place: Int, part: Int) -> Tuple[UInt8, UInt8]:
        var scales = at[UInt8](place + 4)
        if part < 4:
            return (scales[part] & 63, scales[part + 4] & 63)
        return (
            scales[part + 4] & 15 | scales[part - 4] >> 6 << 4,
            scales[part + 4] >> 4 | scales[part] >> 6 << 4,
        )

    @staticmethod
    def mixed(place: Int, part: Int, size: Int) -> SIMD[DType.float32, 32]:
        var step, shift = Self.ladder(place, part)
        var packed = at[UInt8](place + size - 128 + part // 2 * 32).unsafe_load[
            width=32
        ]()
        var values = packed >> 4 if part % 2 else packed & 15
        if size == 176:
            values |= (
                at[UInt8](place + 16).unsafe_load[width=32]() >> UInt8(part)
                & 1
            ) << 4
        return values.cast[DType.float32]() * (
            Self.half(place) * step.cast[DType.float32]()
        ) - Self.half(place + 2) * shift.cast[DType.float32]()

    @staticmethod
    def six(place: Int, part: Int) -> SIMD[DType.float32, 32]:
        var half = part // 4
        var quarter = part % 4
        var packed = at[UInt8](
            place + half * 64 + quarter % 2 * 32
        ).unsafe_load[width=32]()
        var values = packed >> 4 if quarter > 1 else packed & 15
        var upper = at[UInt8](place + 128 + half * 32).unsafe_load[width=32]()
        values |= (upper >> UInt8(quarter * 2) & 3) << 4
        var scales = at[Int8](place + 192 + part * 2)
        var steps = SIMD[DType.float32, 16](
            scales[0].cast[DType.float32]()
        ).join(SIMD[DType.float32, 16](scales[1].cast[DType.float32]()))
        return (values.cast[DType.float32]() - 32) * steps * Self.half(
            place + 208
        )

    @staticmethod
    @inline(.always)
    def half(place: Int) -> Float32:
        return (
            at[Float16](place).unsafe_load[alignment=1]().cast[DType.float32]()
        )

    @staticmethod
    @inline(.always)
    def nibbles(place: Int) -> SIMD[DType.uint8, 32]:
        var packed = at[UInt8](place + 2).unsafe_load[width=16]()
        return (packed & 15).join(packed >> 4)

    @staticmethod
    def dot(
        tensor: Tensor, row: Int, values: MutPointer[Float32, _]
    ) -> Float32:
        var total = SIMD[DType.float32, 32](0)
        for block in range(tensor.cols // BLOCK):
            total += Self.block(tensor, row, block) * values.unsafe_load[
                width=32
            ](block * BLOCK)
        return total.reduce_add()


@fieldwise_init
struct Chore(Copyable):
    var matrix: Matrix
    var tensor: Tensor
    var card: Bool
    var lower: Int
    var first: Int
    var last: Int


def carry_out(address: Int) abi(.c) -> Int:
    ref chore = at[Chore](address)[]
    for group in range(chore.first, chore.last):
        for block in range(chore.matrix.blocks):
            if chore.card:
                chore.matrix.pack_card(chore.tensor, group, block, chore.lower)
                continue
            for lane in range(
                min(ROWS, chore.matrix.rows - group * ROWS)
            ):
                if chore.matrix.small:
                    chore.matrix.pack_small(
                        chore.tensor, group * ROWS + lane, block
                    )
                else:
                    chore.matrix.pack_large(
                        chore.tensor, group * ROWS + lane, block
                    )
    return 0


struct Matrix(Copyable):
    var rows: Int
    var cols: Int
    var groups: Int
    var blocks: Int
    var small: Bool
    var bytes: Int
    var address: Int

    @staticmethod
    def block_bytes(tensor: Tensor, small: Bool, halved: Bool) -> Int:
        if halved:
            return Q4_BYTES
        if not small:
            return Q8_BYTES
        return Q4_SHIFTED if tensor.kind in (Q4_1, Q4_K) else Q4_BYTES

    @staticmethod
    def size(
        tensor: Tensor, small: Bool, halved: Bool = False
    ) -> Int:
        return (
            (tensor.rows + ROWS - 1)
            // ROWS
            * (tensor.cols // BLOCK)
            * Self.block_bytes(tensor, small, halved)
        )

    def __init__(
        out self, tensor: Tensor, small: Bool, card: Bool, hands: Int,
        mut address: Int, lower: Int = 0,
    ) raises:
        if tensor.cols % BLOCK:
            raise Error("layer width must be a multiple of 32")
        self.rows = tensor.rows
        self.cols = tensor.cols
        self.groups = (tensor.rows + ROWS - 1) // ROWS
        self.blocks = tensor.cols // BLOCK
        self.small = small
        self.bytes = Self.block_bytes(tensor, small, lower != 0)
        self.address = address
        address += self.groups * self.blocks * self.bytes
        var team = min(hands, self.groups)
        var chores = List[Chore](capacity=team)
        for hand in range(team):
            chores.append(
                Chore(
                    self.copy(), tensor.copy(), card, lower,
                    self.groups * hand // team,
                    self.groups * (hand + 1) // team,
                )
            )
        var helpers = List[Int]()
        for hand in range(1, team):
            var place = Int(Pointer(to=chores[hand]))
            var helper = external_call["mojoserve_start_thread", Int](
                carry_out, place
            )
            if helper:
                helpers.append(helper)
            else:
                _ = carry_out(place)
        _ = carry_out(Int(Pointer(to=chores[0])))
        for helper in helpers:
            external_call["mojoserve_join_thread", NoneType](helper)
        _ = chores^

    @inline(.always)
    def place(self, row: Int, block: Int) -> Int:
        return self.address + (
            row // ROWS * self.blocks + block
        ) * self.bytes

    @staticmethod
    @inline(.always)
    def seat(lane: Int) -> Int:
        return lane % 8 * 4 + lane // 8

    def pack_card(self, tensor: Tensor, group: Int, block: Int, lower: Int):
        var place = self.address + (group * self.blocks + block) * self.bytes
        for half in range(2):
            for low in range(8):
                var lane = half * 16 + low
                var target = place + 64 + low * (64 if self.small else 128)
                if self.small:
                    var packed = self.fours(
                        tensor, group, lane, block, place, lower
                    ) | self.fours(
                        tensor, group, lane + 8, block, place, lower
                    ) << 4
                    var turned = packed.shuffle[
                        0, 8, 1, 9, 16, 24, 17, 25,
                        2, 10, 3, 11, 18, 26, 19, 27,
                        4, 12, 5, 13, 20, 28, 21, 29,
                        6, 14, 7, 15, 22, 30, 23, 31,
                    ]()
                    comptime for part in range(4):
                        at[UInt8](target).unsafe_store(
                            part * 16 + half * 8,
                            turned.slice[8, offset=part * 8](),
                        )
                    continue
                var pairs = bitcast[DType.int32, 16](
                    self.wholes(tensor, group, lane, block, place).interleave(
                        self.wholes(tensor, group, lane + 8, block, place)
                    )
                )
                var turned = pairs.shuffle[
                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15
                ]()
                comptime for part in range(4):
                    at[Int32](target).unsafe_store(
                        part * 8 + half * 4, turned.slice[4, offset=part * 4]()
                    )

    @inline(.always)
    def wholes(
        self, tensor: Tensor, group: Int, lane: Int, block: Int, place: Int
    ) -> SIMD[DType.int16, 16]:
        var row = group * ROWS + lane
        if row >= self.rows:
            return SIMD[DType.int16, 16](0)
        var scale, values = self.eighths(tensor, row, block)
        at[Float16](place).unsafe_store(
            Self.seat(lane), scale.cast[DType.float16]()
        )
        return bitcast[DType.int16, 16](values)

    @inline(.always)
    def fours(
        self, tensor: Tensor, group: Int, lane: Int, block: Int, place: Int,
        lower: Int,
    ) -> SIMD[DType.uint8, 32]:
        var row = group * ROWS + lane
        if row >= self.rows:
            return SIMD[DType.uint8, 32](0)
        var scale: Float32
        var shift: Float32
        var values: SIMD[DType.uint8, 32]
        if lower:
            var fine, whole = self.eighths(tensor, row, block)
            var rest = (whole & 15).cast[DType.uint8]()
            at[UInt8](lower).unsafe_store(
                (row * self.blocks + block) * 16,
                rest.slice[16, offset=0]() | rest.slice[16, offset=16]() << 4,
            )
            scale = fine * 16
            shift = 0
            values = ((whole >> 4) + 8).cast[DType.uint8]()
        else:
            scale, shift, values = self.quarters(tensor, row, block)
        at[Float16](place).unsafe_store(
            Self.seat(lane), scale.cast[DType.float16]()
        )
        if self.bytes == Q4_SHIFTED:
            at[Float16](place + Q4_BYTES).unsafe_store(
                Self.seat(lane), shift.cast[DType.float16]()
            )
        return values

    @inline(.always)
    def quarters(
        self, tensor: Tensor, row: Int, block: Int
    ) -> Tuple[Float32, Float32, SIMD[DType.uint8, 32]]:
        if tensor.kind == Q4_0:
            var place = (
                tensor.address + (row * self.blocks + block) * 18
            )
            return (Source.half(place), Float32(0), Source.nibbles(place))
        if self.bytes == Q4_SHIFTED:
            return Source.steps(tensor, row, block)
        var scale, values = Self.squeeze(Source.block(tensor, row, block))
        return (scale, Float32(0), values)

    def pack_small(self, tensor: Tensor, row: Int, block: Int):
        var scale, shift, values = self.quarters(tensor, row, block)
        var place = self.place(row, block)
        var lane = row % ROWS
        at[Float16](place).unsafe_store(lane, scale.cast[DType.float16]())
        if self.bytes == Q4_SHIFTED:
            at[Float16](place + Q4_BYTES).unsafe_store(
                lane, shift.cast[DType.float16]()
            )
        var quads = bitcast[DType.int32, 4](
            values.slice[16, offset=0]() | values.slice[16, offset=16]() << 4
        )
        comptime for quad in range(4):
            at[Int32](place + 64).unsafe_store(
                (lane // 16 * 4 + quad) * 16 + lane % 16, quads[quad]
            )

    def eighths(
        self, tensor: Tensor, row: Int, block: Int
    ) -> Tuple[Float32, SIMD[DType.int8, 32]]:
        if tensor.kind == Q8_0:
            var place = (
                tensor.address + (row * self.blocks + block) * 34
            )
            return (
                Source.half(place), at[Int8](place + 2).unsafe_load[width=32]()
            )
        var source = Source.block(tensor, row, block)
        var scale = abs(source).reduce_max() / 127
        return (
            scale,
            (round(source / scale) if scale > 0 else source).cast[
                DType.int8
            ](),
        )

    @staticmethod
    def squeeze(
        values: SIMD[DType.float32, 32]
    ) -> Tuple[Float32, SIMD[DType.uint8, 32]]:
        var top = values.reduce_max()
        var bottom = values.reduce_min()
        var peak = top if top > -bottom else bottom
        if peak == 0:
            return (Float32(0), SIMD[DType.uint8, 32](8))
        var best_scale = Float32(0)
        var best_gain = Float32(-1)
        var best = SIMD[DType.float32, 32](0)
        for step in range(12):
            var guess = peak / -(Float32(6.9) + Float32(step) * 0.15)
            var steps = round(values / guess).clamp(-8, 7)
            var size = (steps * steps).reduce_add()
            var match_sum = (steps * values).reduce_add()
            if size > 0 and match_sum * match_sum / size > best_gain:
                best_gain = match_sum * match_sum / size
                best_scale = match_sum / size
                best = steps
        return (best_scale, (best + 8).cast[DType.uint8]())

    def pack_large(self, tensor: Tensor, row: Int, block: Int):
        var scale, values = self.eighths(tensor, row, block)
        var place = self.place(row, block)
        var lane = row % ROWS
        at[Float16](place).unsafe_store(lane, scale.cast[DType.float16]())
        var bytes = at[Int8](place + 64)
        comptime if WHOLE:
            var quads = bitcast[DType.int32, 8](values ^ LIFT)
            comptime for quad in range(8):
                at[Int32](place + 64).unsafe_store(
                    (lane // 16 * 8 + quad) * 16 + lane % 16, quads[quad]
                )
            return
        for col in range(BLOCK):
            bytes.unsafe_store(
                col // 2 * 64 + lane * 2 + col % 2, values[col]
            )

    @inline(.always)
    def multiply(
        self,
        inputs: Inputs,
        count: Int,
        target: Int,
        stride: Int,
        first: Int,
        last: Int,
    ):
        for group in range(first, last):
            var place = target + group * ROWS * 4
            var index = 0
            while index < count:
                var left = count - index
                if left >= TILE:
                    self.tile[TILE](inputs, index, group, place, stride)
                    index += TILE
                elif left >= 2:
                    self.tile[2](inputs, index, group, place, stride)
                    index += 2
                else:
                    self.tile[1](inputs, index, group, place, stride)
                    index += 1

    @inline(.always)
    def tile[
        size: Int
    ](self, inputs: Inputs, first: Int, group: Int, target: Int, stride: Int):
        var totals = Array[Wide, size * 2](fill=Wide(0))
        var place = self.address + group * self.blocks * self.bytes
        if self.bytes == Q4_SHIFTED:
            for block in range(self.blocks):
                Self.block_small[size](inputs, first, block, place, totals)
                Self.shift[size](inputs, first, block, place, totals)
                place += Q4_SHIFTED
        elif self.small:
            for block in range(self.blocks):
                Self.block_small[size](inputs, first, block, place, totals)
                place += Q4_BYTES
        else:
            for block in range(self.blocks):
                Self.block_large[size](inputs, first, block, place, totals)
                place += Q8_BYTES
        comptime for index in range(size):
            var row = at[Float32](target + (first + index) * stride * 4)
            row.unsafe_store(totals[index * 2])
            row.unsafe_store(16, totals[index * 2 + 1])

    @staticmethod
    @inline(.always)
    def shift[
        size: Int
    ](
        inputs: Inputs,
        first: Int,
        block: Int,
        place: Int,
        mut totals: Array[Wide, size * 2],
    ):
        comptime for index in range(size):
            var halves = bitcast[DType.int16, 2](
                at[Int32](inputs.offsets(first + index)).unsafe_load(block)
            )
            var sum = Wide(
                (Int32(halves[0]) + Int32(halves[1])).cast[DType.float32]()
                * at[Float32](inputs.scales(first + index)).unsafe_load(block)
            )
            comptime for half in range(2):
                totals[index * 2 + half] = sum.fma(
                    at[Float16](place + Q4_BYTES + half * 32)
                    .unsafe_load[width=16]()
                    .cast[DType.float32](),
                    totals[index * 2 + half],
                )

    @staticmethod
    @inline(.always)
    def block_small[
        size: Int
    ](
        inputs: Inputs,
        first: Int,
        block: Int,
        place: Int,
        mut totals: Array[Wide, size * 2],
    ):
        var sums = Array[SIMD[DType.int16, 32], size * 2](
            fill=SIMD[DType.int16, 32](0)
        )
        comptime for quad in range(4):
            var top = at[UInt8](place + 64 + quad * 64).unsafe_load[width=64]()
            var bottom = at[UInt8](place + 320 + quad * 64).unsafe_load[
                width=64
            ]()
            var top_low = top & 15
            var top_high = Self.upper(top)
            var bottom_low = bottom & 15
            var bottom_high = Self.upper(bottom)
            comptime for index in range(size):
                var words = at[Int32](
                    inputs.values(first + index) + block * BLOCK
                )
                var low = Self.spread(words, quad)
                gather(sums[index * 2], top_low, low)
                gather(sums[index * 2 + 1], bottom_low, low)
                var high = Self.spread(words, quad + 4)
                gather(sums[index * 2], top_high, high)
                gather(sums[index * 2 + 1], bottom_high, high)
        comptime for half in range(2):
            var row_scales = (
                at[Float16](place + half * 32)
                .unsafe_load[width=16]()
                .cast[DType.float32]()
            )
            comptime for index in range(size):
                var whole = settle(
                    sums[index * 2 + half],
                    at[Int32](inputs.offsets(first + index)).unsafe_load(
                        block
                    ),
                )
                totals[index * 2 + half] = (
                    whole.cast[DType.float32]()
                    * at[Float32](inputs.scales(first + index)).unsafe_load(
                        block
                    )
                ).fma(row_scales, totals[index * 2 + half])

    @staticmethod
    @inline(.always)
    def upper(packed: SIMD[DType.uint8, 64]) -> SIMD[DType.uint8, 64]:
        return (
            bitcast[DType.uint8, 64](bitcast[DType.uint16, 32](packed) >> 4)
            & 15
        )

    @staticmethod
    @inline(.always)
    def block_large[
        size: Int
    ](
        inputs: Inputs,
        first: Int,
        block: Int,
        place: Int,
        mut totals: Array[Wide, size * 2],
    ):
        comptime if WHOLE:
            Self.block_whole[size](inputs, first, block, place, totals)
            return
        var sums = Array[SIMD[DType.int32, 16], size * 2](
            fill=SIMD[DType.int32, 16](0)
        )
        comptime for pair in range(16):
            var row = at[Int8](place + 64 + pair * 64)
            var top = row.unsafe_load[width=32]().cast[DType.int16]()
            var bottom = row.unsafe_load[width=32](32).cast[DType.int16]()
            comptime for index in range(size):
                var words = at[Int32](
                    inputs.words(first + index) + block * BLOCK * 2
                )
                var spread = bitcast[DType.int16, 32](
                    Self.spread(words, pair)
                )
                sums[index * 2] += word_pairs(top, spread)
                sums[index * 2 + 1] += word_pairs(bottom, spread)
        comptime for half in range(2):
            var row_scales = (
                at[Float16](place + half * 32)
                .unsafe_load[width=16]()
                .cast[DType.float32]()
            )
            comptime for index in range(size):
                totals[index * 2 + half] = (
                    sums[index * 2 + half].cast[DType.float32]()
                    * at[Float32](inputs.scales(first + index)).unsafe_load(
                        block
                    )
                ).fma(row_scales, totals[index * 2 + half])

    @staticmethod
    @inline(.always)
    def block_whole[
        size: Int
    ](
        inputs: Inputs,
        first: Int,
        block: Int,
        place: Int,
        mut totals: Array[Wide, size * 2],
    ):
        var sums = Array[SIMD[DType.int16, 32], size * 2](
            fill=SIMD[DType.int16, 32](0)
        )
        comptime for quad in range(8):
            var row = at[UInt8](place + 64 + quad * 64)
            var top = row.unsafe_load[width=64]()
            var bottom = row.unsafe_load[width=64](8 * 64)
            comptime for index in range(size):
                var words = at[Int32](
                    inputs.values(first + index) + block * BLOCK
                )
                var part = Self.spread(words, quad)
                gather(sums[index * 2], top, part)
                gather(sums[index * 2 + 1], bottom, part)
        comptime for index in range(size):
            var lifted = Int32(0)
            comptime if VNNI:
                var halves = bitcast[DType.int16, 2](
                    at[Int32](inputs.offsets(first + index)).unsafe_load(block)
                )
                lifted = (Int32(halves[0]) + Int32(halves[1])) * 16
            var scale = at[Float32](inputs.scales(first + index)).unsafe_load(
                block
            )
            comptime for half in range(2):
                var row_scales = (
                    at[Float16](place + half * 32)
                    .unsafe_load[width=16]()
                    .cast[DType.float32]()
                )
                totals[index * 2 + half] = (
                    (
                        bitcast[DType.int32, 16](sums[index * 2 + half])
                        - lifted
                    ).cast[DType.float32]()
                    * scale
                ).fma(row_scales, totals[index * 2 + half])

    @staticmethod
    @inline(.always)
    def spread(words: MutPointer[Int32, _], place: Int) -> SIMD[DType.int8, 64]:
        return bitcast[DType.int8, 64](
            SIMD[DType.int32, 16](words.unsafe_load(place))
        )
