from std.memory import AddressSpace, stack_allocation
from std.sys import get_defined_int

from common import Four, at, four, four_halves, neighbour, register, settle

comptime ROWS = 32
comptime WARP = 32
comptime PAIRS = 4
comptime TEAMS = WARP // PAIRS
comptime PARTS = 4
comptime Words = SIMD[DType.int32, 4]
comptime size = get_defined_int["size"]()
comptime grade = get_defined_int["grade"]()
comptime small = grade != 1
comptime shifted = grade == 2
comptime bytes = 1088 if not small else 640 if shifted else 576


@inline(.always)
def column[part: Int, step: Int](words: Array[Words, 4]) -> Four:
    var digits = Four(0)
    comptime for row in range(4):
        comptime if small:
            comptime shift = Int32(step * 16 + part % 2 * 8)
            digits[row] = Float32(
                words[2 + row % 2][row // 2 * 2 + part // 2] >> shift & 255
            )
        else:
            comptime shift = Int32(24 - (row % 2 * 2 + step) * 8)
            digits[row] = Float32(words[row // 2][part] << shift >> 24)
    return digits


@export
def multiply(
    weights: Int,
    blocks: Int,
    inputs: Int,
    input_stride: Int,
    count: Int,
    target: Int,
    target_stride: Int,
    spots: Int,
    zero: Float32,
    picks: Int,
    share: Int,
) abi("C"):
    var lane = register["tid.x"]() % WARP
    var chunk = register["tid.x"]() // WARP
    var chunks = register["ntid.x"]() // WARP
    var first = register["ctaid.x"]() * size
    var group = register["ctaid.y"]()
    var team = lane // PAIRS
    var pair = lane % PAIRS
    var place = weights + group * blocks * bytes
    comptime if size == 1:
        if picks != 0:
            place += (
                Int(at[Int32](picks).unsafe_load(first))
                * register["nctaid.y"]() * blocks * bytes
            )
    var sources = Array[Int, size](fill=0)
    comptime for each in range(size):
        sources[each] = (
            inputs + min(first + each, count - 1) // share * input_stride * 4
            + pair * 8
        )
    var totals = Array[Four, size](fill=Four(0))
    for block in range(chunk, blocks, chunks):
        var cells = place + block * bytes
        var sums = Array[Four, size](fill=Four(0))
        var masses = Array[Float32, size](fill=0)
        var words = Array[Words, 4](fill=Words(0))
        comptime if small:
            var packed = at[Int32](cells + 64 + lane * 16).unsafe_load[
                width=4, alignment=16
            ]()
            words[2] = packed & 0x0F0F0F0F
            words[3] = packed >> 4 & 0x0F0F0F0F
        else:
            comptime for side in range(2):
                words[side] = at[Int32](
                    cells + 64 + lane * 32 + side * 16
                ).unsafe_load[width=4, alignment=16]()
        comptime for part in range(4):
            var left = column[part, 0](words)
            var right = column[part, 1](words)
            comptime for each in range(size):
                var source = at[Float32](
                    sources[each] + block * 128 + part * 32
                ).unsafe_load[width=2, alignment=8]()
                comptime if small:
                    masses[each] += source[0] + source[1]
                sums[each] = right.fma(
                    Four(source[1]), left.fma(Four(source[0]), sums[each])
                )
        var scale = (
            at[Float16](cells + team * 8)
            .unsafe_load[width=4, alignment=8]()
            .cast[DType.float32]()
        )
        var base = scale * (zero * -0.125)
        comptime if shifted:
            base += four_halves(cells + 576 + team * 8)
        comptime for each in range(size):
            totals[each] = scale.fma(sums[each], totals[each])
            comptime if small:
                totals[each] = base.fma(Four(masses[each] * 8), totals[each])
    comptime for each in range(size):
        totals[each] += neighbour[1](totals[each])
        totals[each] += neighbour[2](totals[each])
    if chunks > 1:
        var shared = stack_allocation[
            PARTS * TEAMS * size * 4,
            Float32,
            alignment=16,
            address_space=AddressSpace.shared,
        ]()
        if pair == 0:
            comptime for each in range(size):
                shared.unsafe_store[alignment=16](
                    ((chunk * TEAMS + team) * size + each) * 4,
                    totals[each],
                )
        settle()
        if chunk > 0:
            return
        for other in range(1, chunks):
            comptime for each in range(size):
                totals[each] += shared.unsafe_load[width=4, alignment=16](
                    ((other * TEAMS + team) * size + each) * 4
                )
    if pair > 0:
        return
    var spot = group * ROWS
    if spots != 0:
        spot = Int(at[Int32](spots).unsafe_load(group))
    comptime for each in range(size):
        if first + each < count:
            var row = (first + each) * target_stride + spot
            comptime for side in range(4):
                at[Float32](target).unsafe_store(
                    row + side * 8 + team, totals[each][side]
                )
