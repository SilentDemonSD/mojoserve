from std.memory import AddressSpace, stack_allocation
from std.sys import get_defined_int

from common import Four, at, four, neighbour, register, settle

comptime ROWS = 32
comptime WARP = 32
comptime TEAMS = 8
comptime PARTS = 4
comptime size = get_defined_int["size"]()
comptime small = get_defined_int["small"]() == 1
comptime bytes = 576 if small else 1088


@export
def multiply(
    weights: Int,
    blocks: Int,
    inputs: Int,
    input_stride: Int,
    count: Int,
    target: Int,
    target_stride: Int,
) abi("C"):
    var lane = register["tid.x"]()
    var lanes = register["ntid.x"]()
    var group = register["ctaid.x"]()
    var first = register["ctaid.y"]() * size
    var team = lane % TEAMS
    var chunks = lanes // TEAMS
    var place = weights + group * blocks * bytes
    var sources = Array[Int, size](fill=0)
    comptime for each in range(size):
        sources[each] = inputs + min(first + each, count - 1) * input_stride * 4
    var totals = Array[Four, size](fill=Four(0))
    for block in range(lane // TEAMS, blocks, chunks):
        var cells = place + block * bytes
        var sums = Array[Four, size](fill=Four(0))
        comptime if small:
            var column = cells + 64 + team // 4 * 256 + team % 4 * 16
            comptime for quad in range(4):
                var words = at[UInt32](column + quad * 64).unsafe_load[
                    width=4, alignment=16
                ]()
                comptime for half in range(2):
                    var parts = Array[Four, 4](fill=Four(0))
                    comptime for step in range(4):
                        parts[step] = (
                            ((words >> UInt32(step * 8 + half * 4)) & 15).cast[
                                DType.int32
                            ]()
                            - 8
                        ).cast[DType.float32]()
                    comptime for each in range(size):
                        var source = four(
                            sources[each] + block * 128 + quad * 16 + half * 64
                        )
                        comptime for step in range(4):
                            sums[each] = parts[step].fma(
                                Four(source[step]), sums[each]
                            )
        else:
            comptime for quad in range(8):
                var parts = Array[Four, 4](fill=Four(0))
                comptime for pair in range(2):
                    var both = at[Int8](
                        cells + 64 + (quad * 2 + pair) * 64 + team * 8
                    ).unsafe_load[width=8, alignment=8]()
                    comptime for row in range(4):
                        parts[pair * 2][row] = Float32(both[row * 2])
                        parts[pair * 2 + 1][row] = Float32(both[row * 2 + 1])
                comptime for each in range(size):
                    var source = four(sources[each] + block * 128 + quad * 16)
                    comptime for step in range(4):
                        sums[each] = parts[step].fma(
                            Four(source[step]), sums[each]
                        )
        var scale = (
            at[Float16](cells + team * 8)
            .unsafe_load[width=4, alignment=8]()
            .cast[DType.float32]()
        )
        comptime for each in range(size):
            totals[each] = scale.fma(sums[each], totals[each])
    comptime for each in range(size):
        totals[each] += neighbour[TEAMS](totals[each])
        totals[each] += neighbour[TEAMS * 2](totals[each])
    if lanes > WARP:
        var shared = stack_allocation[
            PARTS * TEAMS * size * 4,
            Float32,
            alignment=16,
            address_space=AddressSpace.SHARED,
        ]()
        if lane % WARP < TEAMS:
            comptime for each in range(size):
                shared.unsafe_store[alignment=16](
                    ((lane // WARP * TEAMS + team) * size + each) * 4,
                    totals[each],
                )
        settle()
        if lane >= TEAMS:
            return
        for part in range(1, lanes // WARP):
            comptime for each in range(size):
                totals[each] += shared.unsafe_load[width=4, alignment=16](
                    ((part * TEAMS + team) * size + each) * 4
                )
    if lane >= TEAMS:
        return
    comptime for each in range(size):
        if first + each < count:
            at[Float32](target).unsafe_store[alignment=16](
                (first + each) * target_stride + group * ROWS + team * 4,
                totals[each],
            )
