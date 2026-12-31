from std.math import exp, sqrt
from std.memory import AddressSpace, stack_allocation

from common import Four, at, four, four_halves, neighbour, pack, register, settle

comptime WARP = 32
comptime PARTS = 4
comptime LANES = WARP * PARTS
comptime TEAMS = 16
comptime CHUNKS = LANES // TEAMS
comptime SHARE = 8
comptime CELL = SHARE + 2


@export
def heed(
    queries: Int, query_stride: Int, heads: Int, key_heads: Int,
    head_width: Int, positions: Int, places: Int, memory: Int, context: Int,
    slot_bytes: Int, scores: Int, target: Int, width: Int, count: Int,
    packed: Int,
) abi("C"):
    var lane = register["tid.x"]()
    var group = register["ctaid.x"]()
    var index = register["ctaid.y"]()
    var fan = heads // key_heads
    var parts = (fan + SHARE - 1) // SHARE
    var skipped = group % parts * SHARE
    var mine = min(SHARE, fan - skipped)
    var head = group // parts * fan + skipped
    var length = Int(at[Int32](positions).unsafe_load(index)) + 1
    var slot = Int(at[Int32](places).unsafe_load(index))
    var keys = memory + slot * slot_bytes + (
        group // parts * context * head_width * 2
    )
    var values = keys + key_heads * context * head_width * 2
    var table = scores + (index * heads + head) * context * 4
    var asks = queries + (index * query_stride + head * head_width) * 4
    var shared = stack_allocation[
        PARTS * TEAMS * CELL * 4,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()
    for cell in range(lane, mine * head_width // 4, LANES):
        shared.unsafe_store[alignment=16](cell * 4, four(asks + cell * 16))
    settle()
    var peaks = Array[Four, 2](fill=Four(-1e30))
    var scale = 1 / sqrt(Float32(head_width))
    for place in range(lane, length, LANES):
        var totals = Array[Four, SHARE](fill=Four(0))
        for step in range(0, head_width, 4):
            var key = four_halves(keys + (place * head_width + step) * 2)
            comptime for each in range(SHARE):
                if each < mine:
                    totals[each] = shared.unsafe_load[width=4, alignment=16](
                        each * head_width + step
                    ).fma(key, totals[each])
        comptime for each in range(SHARE):
            if each < mine:
                var score = totals[each].reduce_add() * scale
                at[Float32](table).unsafe_store(each * context + place, score)
                peaks[each // 4][each % 4] = max(
                    peaks[each // 4][each % 4], score
                )
    settle()
    comptime for side in range(2):
        comptime for bit in range(5):
            peaks[side] = max(peaks[side], neighbour[1 << bit](peaks[side]))
        if lane % WARP == 0:
            shared.unsafe_store[alignment=16](
                (lane // WARP * 2 + side) * 4, peaks[side]
            )
    settle()
    comptime for side in range(2):
        comptime for part in range(PARTS):
            peaks[side] = max(
                peaks[side],
                shared.unsafe_load[width=4, alignment=16](
                    (part * 2 + side) * 4
                ),
            )
    for place in range(lane, length, LANES):
        comptime for each in range(SHARE):
            if each < mine:
                var cell = at[Float32](table) + each * context + place
                cell.unsafe_store(
                    exp(cell.unsafe_load() - peaks[each // 4][each % 4])
                )
    settle()
    var team = lane % TEAMS
    var masses = Array[Four, CELL](fill=Four(0))
    if team * 4 < head_width:
        for place in range(lane // TEAMS, length, CHUNKS):
            var value = four_halves(
                values + (place * head_width + team * 4) * 2
            )
            comptime for each in range(SHARE):
                if each < mine:
                    var share = at[Float32](table).unsafe_load(
                        each * context + place
                    )
                    masses[SHARE + each // 4][each % 4] += share
                    masses[each] = Four(share).fma(value, masses[each])
    comptime for each in range(CELL):
        masses[each] += neighbour[TEAMS](masses[each])
        if lane % WARP < TEAMS:
            shared.unsafe_store[alignment=16](
                ((lane // WARP * TEAMS + team) * CELL + each) * 4, masses[each]
            )
    settle()
    if lane >= TEAMS or team * 4 >= head_width:
        return
    comptime for each in range(CELL):
        comptime for part in range(1, PARTS):
            masses[each] += shared.unsafe_load[width=4, alignment=16](
                ((part * TEAMS + team) * CELL + each) * 4
            )
    comptime for each in range(SHARE):
        if each < mine:
            var part = masses[each] / masses[SHARE + each // 4][each % 4]
            var column = (head + each) * head_width + team * 4
            if packed != 0:
                pack(packed, width // 32, index, column, part)
            else:
                at[Float32](target).unsafe_store[alignment=16](
                    index * width + column, part
                )
