from std.math import exp
from std.memory import AddressSpace, stack_allocation

from common import Four, at, four, four_halves, neighbour, register, settle

comptime WARP = 32
comptime PARTS = 4
comptime LANES = WARP * PARTS
comptime TEAMS = 16
comptime CHUNKS = LANES // TEAMS
comptime SLAB = TEAMS * 4


@export
def mix(
    scores: Int, heads: Int, key_heads: Int, head_width: Int, positions: Int,
    places: Int, memory: Int, context: Int, slot_bytes: Int, target: Int,
    width: Int, near: Int,
) abi("C"):
    var lane = register["tid.x"]()
    var slabs = (head_width + SLAB - 1) // SLAB
    var head = register["ctaid.x"]() // slabs
    var column = register["ctaid.x"]() % slabs * SLAB + lane % TEAMS * 4
    var index = register["ctaid.y"]()
    var length = Int(at[Int32](positions).unsafe_load(index)) + 1
    var begin = max(length - near, 0)
    var slot = Int(at[Int32](places).unsafe_load(index))
    var row = scores + (index * heads + head) * context * 4
    var shared = stack_allocation[
        PARTS * TEAMS * 8,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()
    var peaks = Four(-1e30)
    for place in range(begin + lane, length, LANES):
        peaks = max(peaks, Four(at[Float32](row).unsafe_load(place)))
    comptime for bit in range(5):
        peaks = max(peaks, neighbour[1 << bit](peaks))
    if lane % WARP == 0:
        shared.unsafe_store(lane // WARP, peaks[0])
    settle()
    var peak = shared.unsafe_load(0)
    comptime for part in range(1, PARTS):
        peak = max(peak, shared.unsafe_load(part))
    settle()
    var team = lane % TEAMS
    var value = memory + slot * slot_bytes + (
        (key_heads + head * key_heads // heads) * context * head_width
        + column
    ) * 2
    var mass = Four(0)
    var total = Four(0)
    if column < head_width:
        for place in range(begin + lane // TEAMS, length, CHUNKS):
            var share = Four(
                exp(at[Float32](row).unsafe_load(place) - peak)
            )
            mass += share
            total = share.fma(
                four_halves(value + place * head_width * 2), total
            )
    mass += neighbour[TEAMS](mass)
    total += neighbour[TEAMS](total)
    if lane % WARP < TEAMS:
        var cell = (lane // WARP * TEAMS + team) * 8
        shared.unsafe_store[alignment=16](cell, mass)
        shared.unsafe_store[alignment=16](cell + 4, total)
    settle()
    if lane >= TEAMS or column >= head_width:
        return
    comptime for part in range(1, PARTS):
        var cell = (part * TEAMS + team) * 8
        mass += shared.unsafe_load[width=4, alignment=16](cell)
        total += shared.unsafe_load[width=4, alignment=16](cell + 4)
    at[Float32](target).unsafe_store[alignment=16](
        index * width + head * head_width + column, total / mass
    )
