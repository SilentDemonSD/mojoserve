from std.math import sqrt

from common import Four, at, four, four_halves, register, spot

comptime GROUP = 4


@export
def score(
    queries: Int, query_stride: Int, heads: Int, key_heads: Int,
    head_width: Int, positions: Int, places: Int, memory: Int, context: Int,
    slot_bytes: Int, scores: Int, count: Int,
) abi("C"):
    var place = spot()
    var head = register["ctaid.y"]()
    var first = register["ctaid.z"]() * GROUP
    var furthest = Int32(0)
    comptime for each in range(GROUP):
        furthest = max(
            furthest,
            at[Int32](positions).unsafe_load(min(first + each, count - 1)),
        )
    if place > Int(furthest):
        return
    var column = (
        (head * key_heads // heads * context + place) * head_width * 2
    )
    var keys = Array[Int, GROUP](fill=0)
    comptime for each in range(GROUP):
        var slot = at[Int32](places).unsafe_load(min(first + each, count - 1))
        keys[each] = memory + Int(slot) * slot_bytes + column
    var totals = Array[Four, GROUP](fill=Four(0))
    for step in range(0, head_width, 4):
        var key = four_halves(keys[0] + step * 2)
        comptime for each in range(GROUP):
            comptime if each > 0:
                if keys[each] != keys[each - 1]:
                    key = four_halves(keys[each] + step * 2)
            var row = min(first + each, count - 1) * query_stride
            totals[each] = four(
                queries + (row + head * head_width + step) * 4
            ).fma(key, totals[each])
    comptime for each in range(GROUP):
        var index = first + each
        if index < count:
            if place <= Int(at[Int32](positions).unsafe_load(index)):
                at[Float32](scores).unsafe_store(
                    (index * heads + head) * context + place,
                    totals[each].reduce_add() / sqrt(Float32(head_width)),
                )
