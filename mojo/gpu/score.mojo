from std.math import sqrt

from common import Four, at, four, four_halves, register, spot


@export
def score(
    queries: Int, query_stride: Int, heads: Int, key_heads: Int,
    head_width: Int, positions: Int, places: Int, memory: Int, context: Int,
    slot_bytes: Int, scores: Int,
) abi("C"):
    var place = spot()
    var index = register["ctaid.z"]()
    if place > Int(at[Int32](positions).unsafe_load(index)):
        return
    var head = register["ctaid.y"]()
    var slot = Int(at[Int32](places).unsafe_load(index))
    var key = memory + slot * slot_bytes + (
        (head * key_heads // heads * context + place) * head_width * 2
    )
    var query = queries + (index * query_stride + head * head_width) * 4
    var total = Four(0)
    for step in range(0, head_width, 4):
        total = four(query + step * 4).fma(four_halves(key + step * 2), total)
    at[Float32](scores).unsafe_store(
        (index * heads + head) * context + place,
        total.reduce_add() / sqrt(Float32(head_width)),
    )
