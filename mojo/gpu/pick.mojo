from std.math import exp
from std.memory import AddressSpace, stack_allocation

from common import Four, at, four, neighbour, register, settle
from exact import exact

comptime LANES = 128
comptime WARP = 32
comptime PARTS = LANES // WARP
comptime KEPT = 6
comptime CHOICES = 64
comptime BOARD = CHOICES * 2
comptime MARGIN = Float32(6)
comptime REACH = Float32(12)
comptime NONE = Float32(-1e30)


@inline(.always)
def better(left: Four, right: Four) -> Four:
    if right[0] > left[0] or (right[0] == left[0] and right[2] < left[2]):
        return right
    return left


@export
def pick(
    logits: Int, stride: Int, vocabulary: Int, table: Int, kind: Int,
    width: Int, picked: Int, settings: Int, chosen: Int, shown: Int,
    tilt: Int,
) abi("C"):
    var lane = register["tid.x"]()
    var want = register["ctaid.x"]()
    var row = logits + want * stride * 4
    var best = Array[Float32, KEPT](fill=NONE)
    var found = Array[Float32, KEPT](fill=0)
    for start in range(lane * 4, vocabulary, LANES * 4):
        var part = four(row + start * 4)
        if tilt != 0:
            part += four(tilt + start * 4)
        if part.reduce_max() <= best[KEPT - 1]:
            continue
        comptime for step in range(4):
            var score = part[step]
            var word = Float32(start + step)
            if start + step < vocabulary and score > best[KEPT - 1]:
                comptime for place in range(KEPT):
                    if score > best[place]:
                        var other = best[place]
                        best[place] = score
                        score = other
                        var name = found[place]
                        found[place] = word
                        word = name
    var wishes = four(settings + want * 16)
    var heat = wishes[0]
    var limit = Int(wishes[2])
    var reach = MARGIN if heat <= 0 else REACH * heat
    var values = at[Float32](picked) + want * width
    var shared = stack_allocation[
        BOARD + PARTS * 4,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()
    var peak = Float32(0)
    var count = 0
    while count < limit:
        var top = Four(best[0], found[0], Float32(lane), 0)
        comptime for bit in range(5):
            top = better(top, neighbour[1 << bit](top))
        if lane % WARP == 0:
            shared.unsafe_store[alignment=16](BOARD + lane // WARP * 4, top)
        settle()
        top = shared.unsafe_load[width=4, alignment=16](BOARD)
        comptime for part in range(1, PARTS):
            top = better(
                top,
                shared.unsafe_load[width=4, alignment=16](BOARD + part * 4),
            )
        settle()
        if count == 0:
            peak = top[0]
        elif top[0] < peak - reach or top[0] <= NONE:
            break
        if lane == Int(top[2]):
            comptime for place in range(KEPT - 1):
                best[place] = best[place + 1]
                found[place] = found[place + 1]
            best[KEPT - 1] = NONE
        var score = top[0]
        if score >= peak - MARGIN:
            var total = Four(0)
            for column in range(lane, width, LANES):
                total[0] += values.unsafe_load(column) * exact(
                    table, kind, width, Int(top[1]), column
                )
            comptime for bit in range(5):
                total += neighbour[1 << bit](total)
            if lane % WARP == 0:
                shared.unsafe_store(BOARD + lane // WARP, total[0])
            settle()
            score = 0
            comptime for part in range(PARTS):
                score += shared.unsafe_load(BOARD + part)
            if tilt != 0:
                score += at[Float32](tilt).unsafe_load(Int(top[1]))
            settle()
        if lane == 0:
            var place = count
            while place > 0 and shared.unsafe_load(place - 1) < score:
                shared.unsafe_store(place, shared.unsafe_load(place - 1))
                shared.unsafe_store(
                    CHOICES + place, shared.unsafe_load(CHOICES + place - 1)
                )
                place -= 1
            shared.unsafe_store(place, score)
            shared.unsafe_store(CHOICES + place, top[1])
        count += 1
    if lane > 0:
        return
    var last = 0
    if heat > 0:
        peak = shared.unsafe_load(0)
        var mass = Float32(0)
        for step in range(count):
            var share = exp((shared.unsafe_load(step) - peak) / heat)
            shared.unsafe_store(step, share)
            mass += share
        var kept = Float32(0)
        for step in range(count):
            kept += shared.unsafe_load(step)
            last = step
            if kept >= mass * wishes[1]:
                break
        var target = wishes[3] * kept
        for step in range(last):
            target -= shared.unsafe_load(step)
            if target < 0:
                last = step
                break
    var word = Int32(shared.unsafe_load(CHOICES + last))
    at[Int32](chosen).unsafe_store(want, word)
    at[Int32](shown).unsafe_store(want, word)
