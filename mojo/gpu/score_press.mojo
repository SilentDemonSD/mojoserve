from std.math import sqrt

from common import Four, at, register
from tensor import Halves, halves, press, reduced

comptime WARP = 32
comptime PLACES = 16
comptime TILES = 2


@export
def score_press(
    queries: Int, query_stride: Int, heads: Int, key_heads: Int,
    head_width: Int, positions: Int, places: Int, memory: Int, context: Int,
    slot_bytes: Int, scores: Int, count: Int,
) abi("C"):
    var lane = register["tid.x"]() % WARP
    var warps = register["ntid.x"]() // WARP
    var start = (
        register["ctaid.x"]() * warps + register["tid.x"]() // WARP
    ) * PLACES
    var head = register["ctaid.y"]()
    var first = register["ctaid.z"]() * TILES * 8
    var last = min(first + TILES * 8, count) - 1
    if start > Int(at[Int32](positions).unsafe_load(last)):
        return
    var row = lane // 4
    var column = lane % 4 * 2
    var slot = Int(at[Int32](places).unsafe_load(0))
    var upper = memory + slot * slot_bytes + (
        (head * key_heads // heads * context + start + row) * head_width
        + column
    ) * 2
    var lower = upper + 8 * head_width * 2
    var totals = Array[Four, TILES](fill=Four(0))
    for step in range(0, head_width, 16):
        var left = Array[Halves, 4](fill=Halves(0))
        left[0] = halves(upper + step * 2)
        left[1] = halves(lower + step * 2)
        left[2] = halves(upper + step * 2 + 16)
        left[3] = halves(lower + step * 2 + 16)
        comptime for tile in range(TILES):
            var query = queries + (
                min(first + tile * 8 + row, count - 1) * query_stride
                + head * head_width
                + step
            ) * 4
            var right = Array[Halves, 2](fill=Halves(0))
            right[0] = reduced(query, column)
            right[1] = reduced(query, column + 8)
            totals[tile] = press(left, right, totals[tile])
    var scale = 1 / sqrt(Float32(head_width))
    comptime for tile in range(TILES):
        comptime for each in range(4):
            var index = first + tile * 8 + column + each % 2
            if index < count:
                at[Float32](scores).unsafe_store(
                    (index * heads + head) * context
                    + start
                    + row
                    + each // 2 * 8,
                    totals[tile][each] * scale,
                )
