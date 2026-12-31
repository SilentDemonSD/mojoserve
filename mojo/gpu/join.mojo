from std.math import sqrt
from std.memory import AddressSpace, stack_allocation

from common import Four, at, four, neighbour, pack, register, settle

comptime WARP = 32
comptime PARTS = 4


@export
def join(
    state: Int, change: Int, change_stride: Int, gains: Int, width: Int,
    target: Int, normed: Int, packed: Int, epsilon: Float32,
) abi("C"):
    var lane = register["tid.x"]()
    var index = register["ctaid.y"]()
    var row = state + index * width * 4
    var added = change + index * change_stride * 4
    var kept = target + index * width * 4
    var sums = Four(0)
    for place in range(lane * 16, width * 4, WARP * PARTS * 16):
        var part = four(row + place)
        if change != 0:
            part += four(added + place)
        at[Float32](kept + place).unsafe_store[alignment=16](0, part)
        sums = part.fma(part, sums)
    comptime for bit in range(5):
        sums += neighbour[1 << bit](sums)
    var shared = stack_allocation[
        PARTS, Float32, address_space=AddressSpace.shared
    ]()
    if lane % WARP == 0:
        shared.unsafe_store(lane // WARP, sums.reduce_add())
    settle()
    var total = Float32(0)
    comptime for part in range(PARTS):
        total += shared.unsafe_load(part)
    var scale = 1 / sqrt(total / Float32(width) + epsilon)
    for place in range(lane * 16, width * 4, WARP * PARTS * 16):
        var part = four(kept + place) * scale * four(gains + place)
        if packed != 0:
            pack(packed, width // 32, index, place // 4, part)
        else:
            at[Float32](normed + index * width * 4 + place).unsafe_store[
                alignment=16
            ](0, part)
