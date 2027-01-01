from std.math import sqrt
from std.sys import llvm_intrinsic

from common import Four, at, four, register

comptime WARP = 32
comptime ROWS = 16
comptime PARTS = 4
comptime BITS = 4
comptime Wide = Array[Float32, ROWS]


@inline(.always)
def swap[distance: Int](value: Float32) -> Float32:
    return llvm_intrinsic["llvm.nvvm.shfl.sync.idx.f32", Float32](
        Int32(-1),
        value,
        Int32(register["tid.x"]() % WARP) ^ Int32(distance),
        Int32(31),
    )


@inline(.always)
def reply(state: Array[Four, ROWS], asked: Four) -> Float32:
    var lane = register["tid.x"]()
    var sums = Wide(fill=0)
    comptime for row in range(ROWS):
        sums[row] = (state[row] * asked).reduce_add()
    comptime for bit in range(BITS):
        comptime half = ROWS >> (bit + 1)
        var upper = lane >> bit & 1 != 0
        comptime for row in range(half):
            var kept = sums[row + half] if upper else sums[row]
            var given = sums[row] if upper else sums[row + half]
            sums[row] = kept + swap[1 << bit](given)
    return sums[0] + swap[ROWS](sums[0])


@inline(.always)
def spread(own: Float32) -> Wide:
    var lane = register["tid.x"]()
    var parts = Wide(fill=0)
    parts[0] = own
    comptime for bit in reversed(range(BITS)):
        comptime half = ROWS >> (bit + 1)
        var upper = lane >> bit & 1 != 0
        comptime for row in range(half):
            var mine = parts[row]
            var other = swap[1 << bit](mine)
            parts[row] = other if upper else mine
            parts[row + half] = mine if upper else other
    return parts^


@export
def carry(
    memory: Int, slot_bytes: Int, places: Int, positions: Int, count: Int,
    span: Int, queries: Int, keys: Int, values: Int, fades: Int, gates: Int,
    target: Int, side: Int, units: Int,
    skip: Int, spreading: Int, corrected: Int,
) abi("C"):
    var lane = register["tid.x"]() % WARP
    var unit = (
        register["ctaid.x"]() * PARTS + register["tid.x"]() // WARP
    ) * ROWS
    if unit >= units:
        return
    var head = unit // skip
    var start = unit // spreading * side
    var column = lane * 4
    var own = (
        (lane & 1) * 8 + (lane & 2) * 2 + (lane & 4) // 2 + (lane & 8) // 8
    )
    var inside = column < side
    var scale = Float32(1)
    if corrected != 0:
        scale = 1 / sqrt(Float32(side))
    var state = Array[Four, ROWS](fill=Four(0))
    var slot = -1
    var base = 0
    for index in range(count):
        var place = Int(at[Int32](places).unsafe_load(index))
        if place != slot:
            if slot >= 0 and inside:
                comptime for row in range(ROWS):
                    at[Float32](base + row * side * 4).unsafe_store[
                        alignment=16
                    ](0, state[row])
            slot = place
            base = memory + slot * slot_bytes + (unit * side + column) * 4
            var fresh = at[Int32](positions).unsafe_load(index) == 0
            comptime for row in range(ROWS):
                state[row] = Four(0)
                if inside and not fresh:
                    state[row] = four(base + row * side * 4)
        var line = index * span
        var key = Four(0)
        var query = Four(0)
        if inside:
            key = four(keys + line + (start + column) * 4)
            query = four(queries + line + (start + column) * 4)
        var fade = at[Float32](fades + line).unsafe_load(head)
        var gate = at[Float32](gates + line).unsafe_load(head)
        var change = at[Float32](values + line).unsafe_load(unit + own)
        if corrected != 0:
            change -= reply(state, key) * fade
        change *= gate
        var changes = spread(change)
        comptime for row in range(ROWS):
            state[row] = state[row] * fade + key * changes[row]
        var result = reply(state, query)
        if lane < ROWS:
            at[Float32](target + line).unsafe_store(unit + own, result * scale)
    if inside:
        comptime for row in range(ROWS):
            at[Float32](base + row * side * 4).unsafe_store[alignment=16](
                0, state[row]
            )
