from std.math import exp
from std.memory import AddressSpace, stack_allocation

from common import Four, at, four, register, settle, spot

comptime LANES = 128
comptime MOST = 256
comptime CHOOSE = 0
comptime BEND = 1
comptime LOWEST = Float32(-1e30)


@inline(.always)
def choose(
    index: Int, used: Int, total: Int, source: Int, router: Int, width: Int,
    picks: Int, shares: Int,
):
    var lane = register["tid.x"]()
    var scores = stack_allocation[
        MOST, Float32, address_space=AddressSpace.shared
    ]()
    for row in range(lane, total, LANES):
        var sum = Four(0)
        for step in range(0, width, 4):
            sum = four(router + (row * width + step) * 4).fma(
                four(source + step * 4), sum
            )
        scores.unsafe_store(row, sum.reduce_add())
    settle()
    if lane > 0:
        return
    var peak = Float32(0)
    var mass = Float32(0)
    for unit in range(used):
        var best = 0
        for row in range(1, total):
            if scores.unsafe_load(row) > scores.unsafe_load(best):
                best = row
        if unit == 0:
            peak = scores.unsafe_load(best)
        var share = exp(scores.unsafe_load(best) - peak)
        mass += share
        at[Int32](picks).unsafe_store(index * used + unit, Int32(best))
        at[Float32](shares).unsafe_store(index * used + unit, share)
        scores.unsafe_store(best, LOWEST)
    for unit in range(index * used, (index + 1) * used):
        at[Float32](shares).unsafe_store(
            unit, at[Float32](shares).unsafe_load(unit) / mass
        )


@export
def experts(
    mode: Int, used: Int, total: Int, source: Int, span: Int, router: Int,
    width: Int, hidden: Int, picks: Int, shares: Int, lifted: Int,
    opinions: Int, target: Int,
) abi("C"):
    var index = register["ctaid.y"]()
    if mode == CHOOSE:
        choose(
            index, used, total, source + index * span, router, width, picks,
            shares,
        )
        return
    var step = spot() * 16
    if mode == BEND:
        if step >= hidden * 4:
            return
        var gates = lifted + index * hidden * 8 + step
        var gate = four(gates)
        at[Float32](gates).unsafe_store[alignment=16](
            0, gate / (1 + exp(-gate)) * four(gates + hidden * 4)
        )
        return
    if step >= width * 4:
        return
    var sum = Four(0)
    for unit in range(index * used, (index + 1) * used):
        sum = four(opinions + unit * width * 4 + step).fma(
            Four(at[Float32](shares).unsafe_load(unit)), sum
        )
    at[Float32](target + index * span + step).unsafe_store[alignment=16](
        0, sum
    )
