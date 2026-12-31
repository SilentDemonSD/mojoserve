from std.memory import AddressSpace, bitcast, stack_allocation
from std.sys import get_defined_int

from common import Four, at, four_halves, register, settle
from tensor import Halves, press

comptime ROWS = 32
comptime WARP = 32
comptime PARTS = 4
comptime size = get_defined_int["size"]()
comptime small = get_defined_int["small"]() == 1
comptime bytes = 576 if small else 1088
comptime TILES = size // 8
comptime CELLS = 2 * TILES


@inline(.always)
def spread[each: Int](word: UInt32) -> Halves:
    comptime shift = 6 - each * 4
    var moved = word << UInt32(shift) if shift > 0 else word >> UInt32(-shift)
    return bitcast[DType.float16, 2](
        moved & 0x03C003C0 | 0x4C004C00
    ) - Float16(24)


@inline(.always)
def digits(cells: Int, row: Int, column: Int) -> Halves:
    var word = UInt32(
        at[UInt16](cells + 64 + column * 32 + row * 2).unsafe_load() ^ 0x8080
    )
    return bitcast[DType.float16, 2](
        word & 255 | (word & 0xFF00) << 8 | 0x64006400
    ) - Float16(1024 + 128)


@export
def multiply(
    weights: Int,
    blocks: Int,
    inputs: Int,
    input_stride: Int,
    count: Int,
    target: Int,
    target_stride: Int,
    halved: Int,
) abi("C"):
    var lane = register["tid.x"]() % WARP
    var part = register["tid.x"]() // WARP
    var parts = register["ntid.x"]() // WARP
    var group = register["ctaid.x"]()
    var first = register["ctaid.y"]() * size
    var row = lane // 4
    var column = lane % 4 * 2
    var place = weights + group * blocks * bytes
    var sources = Array[Int, TILES](fill=0)
    comptime for tile in range(TILES):
        sources[tile] = (
            inputs + (first // 8 + tile) * blocks * 512 + lane * 8
        )
    var totals = Array[Four, CELLS](fill=Four(0))
    for block in range(part, blocks, parts):
        var cells = place + block * bytes
        var sums = Array[Four, CELLS](fill=Four(0))
        var words = SIMD[DType.uint32, 4](0)
        comptime if small:
            words = at[UInt32](cells + 64 + lane * 16).unsafe_load[
                width=4, alignment=16
            ]()
        comptime for half in range(2):
            var rights = Array[Array[Halves, 2], TILES](
                fill=Array[Halves, 2](fill=Halves(0))
            )
            comptime for tile in range(TILES):
                var four = at[Float16](
                    sources[tile] + block * 512 + half * 256
                ).unsafe_load[width=4, alignment=8]()
                rights[tile][0] = four.slice[2]()
                rights[tile][1] = four.slice[2, offset=2]()
            comptime for side in range(2):
                var left = Array[Halves, 4](fill=Halves(0))
                comptime for each in range(4):
                    comptime if small:
                        left[each] = spread[each](words[side * 2 + half])
                    else:
                        left[each] = digits(
                            cells,
                            side * 16 + row + each % 2 * 8,
                            half * 16 + column + each // 2 * 8,
                        )
                comptime for tile in range(TILES):
                    sums[side * TILES + tile] = press(
                        left, rights[tile], sums[side * TILES + tile]
                    )
        var scales = Four(0)
        comptime if small:
            scales = four_halves(cells + row * 8)
        else:
            comptime for each in range(4):
                scales[each] = Float32(
                    at[Float16](cells).unsafe_load(row + each * 8)
                )
        comptime for side in range(2):
            var upper = scales[side * 2]
            var lower = scales[side * 2 + 1]
            var scale = Four(upper, upper, lower, lower)
            comptime for tile in range(TILES):
                totals[side * TILES + tile] = scale.fma(
                    sums[side * TILES + tile], totals[side * TILES + tile]
                )
    if parts > 1:
        var shared = stack_allocation[
            PARTS * WARP * CELLS * 4,
            Float32,
            alignment=16,
            address_space=AddressSpace.shared,
        ]()
        comptime for each in range(CELLS):
            shared.unsafe_store[alignment=16](
                ((part * WARP + lane) * CELLS + each) * 4, totals[each]
            )
        settle()
        if part > 0:
            return
        for other in range(1, parts):
            comptime for each in range(CELLS):
                totals[each] += shared.unsafe_load[width=4, alignment=16](
                    ((other * WARP + lane) * CELLS + each) * 4
                )
    comptime for side in range(2):
        comptime for tile in range(TILES):
            comptime for each in range(4):
                var index = first + tile * 8 + column + each % 2
                if index < count:
                    var cell = (
                        index * target_stride
                        + group * ROWS
                        + side * 16
                        + row
                        + each // 2 * 8
                    )
                    var total = totals[side * TILES + tile][each]
                    if halved != 0:
                        at[Float16](target).unsafe_store(
                            cell, total.cast[DType.float16]()
                        )
                    else:
                        at[Float32](target).unsafe_store(cell, total)
