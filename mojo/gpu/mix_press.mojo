from std.math import exp
from std.memory import AddressSpace, stack_allocation

from common import Four, at, neighbour, register, settle
from tensor import Halves, press

comptime WARP = 32
comptime PARTS = 4
comptime QUERIES = 16
comptime PLACES = 16
comptime TILES = 8
comptime CELLS = TILES + 1


@export
def mix_press(
    scores: Int, heads: Int, key_heads: Int, head_width: Int, positions: Int,
    places: Int, memory: Int, context: Int, slot_bytes: Int, target: Int,
    width: Int, count: Int,
) abi("C"):
    var lane = register["tid.x"]() % WARP
    var part = register["tid.x"]() // WARP
    var head = register["ctaid.x"]()
    var first = register["ctaid.y"]() * QUERIES
    var row = lane // 4
    var column = lane % 4 * 2
    var rows = Array[Int, 2](fill=0)
    var limits = Array[Int, 2](fill=0)
    comptime for side in range(2):
        var index = min(first + side * 8 + row, count - 1)
        rows[side] = scores + (index * heads + head) * context * 4
        limits[side] = Int(at[Int32](positions).unsafe_load(index))
    var furthest = Int(
        at[Int32](positions).unsafe_load(min(first + QUERIES, count) - 1)
    )
    var shared = stack_allocation[
        PARTS * WARP * CELLS * 4,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()
    var peaks = Four(-1e30)
    for start in range(part * PLACES, furthest + 1, PARTS * PLACES):
        comptime for each in range(8):
            comptime side = each % 2
            var place = start + column + each // 4 * 8 + each // 2 % 2
            if place <= limits[side]:
                peaks[side] = max(
                    peaks[side], at[Float32](rows[side]).unsafe_load(place)
                )
    comptime for bit in range(2):
        peaks = max(peaks, neighbour[1 << bit](peaks))
    var own = (part * WARP + lane) * CELLS * 4
    shared.unsafe_store[alignment=16](own, peaks)
    settle()
    comptime for other in range(PARTS):
        peaks = max(
            peaks,
            shared.unsafe_load[width=4, alignment=16](
                (other * WARP + lane) * CELLS * 4
            ),
        )
    settle()
    var slot = Int(at[Int32](places).unsafe_load(0))
    var value = memory + slot * slot_bytes + (
        (key_heads + head * key_heads // heads) * context + column
    ) * head_width * 2
    var masses = Four(0)
    var totals = Array[Four, TILES](fill=Four(0))
    for start in range(part * PLACES, furthest + 1, PARTS * PLACES):
        var left = Array[Halves, 4](fill=Halves(0))
        comptime for each in range(8):
            comptime side = each % 2
            var place = start + column + each // 4 * 8 + each // 2 % 2
            if place <= limits[side]:
                var share = exp(
                    at[Float32](rows[side]).unsafe_load(place) - peaks[side]
                )
                masses[side] += share
                left[each // 4 * 2 + side][each // 2 % 2] = share.cast[
                    DType.float16
                ]()
        comptime for tile in range(TILES):
            var right = Array[Halves, 2](fill=Halves(0))
            comptime for each in range(4):
                right[each // 2][each % 2] = at[Float16](value).unsafe_load(
                    (start + each // 2 * 8 + each % 2) * head_width
                    + tile * 8
                    + row
                )
            totals[tile] = press(left, right, totals[tile])
    comptime for bit in range(2):
        masses += neighbour[1 << bit](masses)
    shared.unsafe_store[alignment=16](own, masses)
    comptime for tile in range(TILES):
        shared.unsafe_store[alignment=16](own + (tile + 1) * 4, totals[tile])
    settle()
    if part > 0:
        return
    comptime for other in range(1, PARTS):
        var cell = (other * WARP + lane) * CELLS * 4
        masses += shared.unsafe_load[width=4, alignment=16](cell)
        comptime for tile in range(TILES):
            totals[tile] += shared.unsafe_load[width=4, alignment=16](
                cell + (tile + 1) * 4
            )
    comptime for tile in range(TILES):
        comptime for each in range(4):
            var index = first + row + each // 2 * 8
            if index < count:
                var place = head * head_width + tile * 8 + column + each % 2
                at[Float16](target).unsafe_store(
                    (index // 8 * (width // 32) * 2 + place // 16) * 128
                    + index % 8 * 16
                    + place % 8 // 2 * 4
                    + place % 16 // 8 * 2
                    + place % 2,
                    (totals[tile][each] / masses[each // 2]).cast[
                        DType.float16
                    ](),
                )
