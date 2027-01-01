from std.math import exp, sqrt
from std.memory import AddressSpace, stack_allocation
from std.sys import get_defined_int, llvm_intrinsic

from common import Four, at, register, settle
from tensor import Halves, halves, press, reduced

comptime WARP = 32
comptime QUERIES = 16
comptime PLACES = 16
comptime SLAB = get_defined_int["slab"]()
comptime TILES = SLAB // 8
comptime LONGEST = 16
comptime STEPS = 4
comptime THIN = SLAB == 64
comptime CELLS = TILES + 1
comptime PARTS = 2
comptime LOWEST = Float32(-1e30)


@inline(.always)
def pair_of(values: Int, place: Int, head_width: Int, column: Int) -> Halves:
    var first = at[Float16](values + (place * head_width + column) * 2)
    return Halves(first.unsafe_load(0), first.unsafe_load(head_width))


@inline(.always)
def twice(upper: Float32, lower: Float32) -> Four:
    return Four(upper, upper, lower, lower)


@inline(.always)
def beside[distance: Int](value: Float32) -> Float32:
    return llvm_intrinsic["llvm.nvvm.shfl.sync.idx.f32", Float32](
        Int32(-1),
        value,
        Int32(register["tid.x"]() % WARP) ^ Int32(distance),
        Int32(31),
    )


@inline(.always)
def score(
    left: Array[Halves, 4], keys: Int, start: Int, head_width: Int, step: Int,
    row: Int, column: Int, mut scores: Array[Four, 2],
):
    comptime for tile in range(2):
        var key = (
            keys + ((start + tile * 8 + row) * head_width + column) * 2
            + step * 32
        )
        var right = Array[Halves, 2](fill=Halves(0))
        right[0] = halves(key)
        right[1] = halves(key + 16)
        scores[tile] = press(left, right, scores[tile])


@export
def attend_press(
    queries: Int, query_stride: Int, heads: Int, key_heads: Int,
    head_width: Int, positions: Int, places: Int, memory: Int, context: Int,
    slot_bytes: Int, target: Int, width: Int, count: Int,
    near: Int,
) abi("C"):
    var lane = register["tid.x"]() % WARP
    var part = register["tid.x"]() // WARP
    var parts = register["ntid.x"]() // WARP
    var slabs = (head_width + SLAB - 1) // SLAB
    var head = register["ctaid.x"]() // slabs
    var slab = register["ctaid.x"]() % slabs * SLAB
    var steps = head_width // 16
    var first = register["ctaid.y"]() * QUERIES
    var row = lane // 4
    var column = lane % 4 * 2
    var limits = Array[Int32, 2](fill=0)
    var held = Array[Halves, STEPS * 4](fill=Halves(0))
    var asks = stack_allocation[
        LONGEST * WARP * 8,
        Float16,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()
    comptime for side in range(2):
        var index = min(first + side * 8 + row, count - 1)
        limits[side] = at[Int32](positions).unsafe_load(index)
        var ask = queries + (index * query_stride + head * head_width) * 4
        comptime if THIN:
            comptime for step in range(STEPS):
                held[step * 4 + side] = reduced(ask, step * 16 + column)
                held[step * 4 + 2 + side] = reduced(ask, step * 16 + column + 8)
        else:
            if part == 0:
                for step in range(steps):
                    var cell = (step * WARP + lane) * 8 + side * 2
                    asks.unsafe_store[alignment=4](
                        cell, reduced(ask, step * 16 + column)
                    )
                    asks.unsafe_store[alignment=4](
                        cell + 4, reduced(ask, step * 16 + column + 8)
                    )
    comptime if not THIN:
        settle()
    var furthest = Int(
        at[Int32](positions).unsafe_load(min(first + QUERIES, count) - 1)
    )
    var slot = Int(at[Int32](places).unsafe_load(0))
    var keys = memory + slot * slot_bytes + (
        head * key_heads // heads * context * head_width * 2
    )
    var values = keys + key_heads * context * head_width * 2
    var scale = 1 / sqrt(Float32(head_width))
    var peaks = SIMD[DType.float32, 2](LOWEST)
    var masses = SIMD[DType.float32, 2](0)
    var totals = Array[Four, TILES](fill=Four(0))
    for start in range(part * PLACES, furthest + 1, parts * PLACES):
        var scores = Array[Four, 2](fill=Four(0))
        comptime if THIN:
            comptime for step in range(STEPS):
                var left = Array[Halves, 4](fill=Halves(0))
                comptime for each in range(4):
                    left[each] = held[step * 4 + each]
                score(left, keys, start, head_width, step, row, column, scores)
        else:
            for step in range(steps):
                var known = asks.unsafe_load[width=8, alignment=16](
                    (step * WARP + lane) * 8
                )
                var left = Array[Halves, 4](fill=Halves(0))
                comptime for each in range(4):
                    left[each] = known.slice[2, offset=each * 2]()
                score(left, keys, start, head_width, step, row, column, scores)
        comptime for tile in range(2):
            scores[tile] *= scale
            comptime for each in range(4):
                var ahead = (
                    start + tile * 8 + column + each % 2
                    - Int(limits[each // 2])
                )
                if ahead > 0 or ahead <= -near:
                    scores[tile][each] = LOWEST
        var tops = Four(peaks[0], peaks[1], 0, 0)
        comptime for tile in range(2):
            tops[0] = max(tops[0], max(scores[tile][0], scores[tile][1]))
            tops[1] = max(tops[1], max(scores[tile][2], scores[tile][3]))
        comptime for bit in range(2):
            comptime for side in range(2):
                tops[side] = max(tops[side], beside[1 << bit](tops[side]))
        if tops[0] > peaks[0] or tops[1] > peaks[1]:
            var fades = twice(
                exp(peaks[0] - tops[0]), exp(peaks[1] - tops[1])
            )
            masses *= fades.slice[2, offset=1]()
            comptime for tile in range(TILES):
                totals[tile] *= fades
            peaks = tops.slice[2]()
        var left = Array[Halves, 4](fill=Halves(0))
        comptime for tile in range(2):
            comptime for side in range(2):
                var shares = Halves(0)
                comptime for each in range(2):
                    var found = scores[tile][side * 2 + each]
                    var share = exp(found - peaks[side])
                    if found == LOWEST:
                        share = 0
                    masses[side] += share
                    shares[each] = share.cast[DType.float16]()
                left[tile * 2 + side] = shares
        comptime for tile in range(TILES):
            var right = Array[Halves, 2](fill=Halves(0))
            right[0] = pair_of(
                values, start + column, head_width, slab + tile * 8 + row
            )
            right[1] = pair_of(
                values, start + column + 8, head_width, slab + tile * 8 + row
            )
            totals[tile] = press(left, right, totals[tile])
    comptime for bit in range(2):
        comptime for side in range(2):
            masses[side] += beside[1 << bit](masses[side])
    if parts > 1:
        var shared = stack_allocation[
            PARTS * WARP * CELLS * 4,
            Float32,
            alignment=16,
            address_space=AddressSpace.shared,
        ]()
        var own = (part * WARP + lane) * CELLS * 4
        shared.unsafe_store[alignment=16](
            own, Four(peaks[0], peaks[1], masses[0], masses[1])
        )
        comptime for tile in range(TILES):
            shared.unsafe_store[alignment=16](
                own + (tile + 1) * 4, totals[tile]
            )
        settle()
        if part > 0:
            return
        for other in range(1, parts):
            var cell = (other * WARP + lane) * CELLS * 4
            var known = shared.unsafe_load[width=4, alignment=16](cell)
            var tops = max(peaks, known.slice[2]())
            var mine = SIMD[DType.float32, 2](
                exp(peaks[0] - tops[0]), exp(peaks[1] - tops[1])
            )
            var theirs = SIMD[DType.float32, 2](
                exp(known[0] - tops[0]), exp(known[1] - tops[1])
            )
            masses = masses * mine + known.slice[2, offset=2]() * theirs
            comptime for tile in range(TILES):
                totals[tile] = totals[tile] * twice(
                    mine[0], mine[1]
                ) + shared.unsafe_load[width=4, alignment=16](
                    cell + (tile + 1) * 4
                ) * twice(theirs[0], theirs[1])
            peaks = tops
    comptime for tile in range(TILES):
        comptime for each in range(4):
            var index = first + row + each // 2 * 8
            if index < count:
                var place = (
                    head * head_width + slab + tile * 8 + column + each % 2
                )
                at[Float32](target).unsafe_store(
                    index * width + place,
                    totals[tile][each] / masses[each // 2],
                )
