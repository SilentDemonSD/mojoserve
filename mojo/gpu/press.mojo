from std.memory import AddressSpace, bitcast, stack_allocation
from std.sys import get_defined_int

from common import HEADROOM, Four, at, four_halves, register, settle
from tensor import Halves, press

comptime ROWS = 32
comptime WARP = 32
comptime PARTS = 4
comptime size = get_defined_int["size"]()
comptime grade = get_defined_int["grade"]()
comptime small = grade != 1
comptime shifted = grade == 2
comptime bytes = 1088 if not small else 640 if shifted else 576
comptime TILES = size // 8
comptime CELLS = 2 * TILES


@inline(.always)
def spread[each: Int](word: UInt32, zero: Float16) -> Halves:
    comptime shift = 6 - each * 4
    var moved = word << UInt32(shift) if shift > 0 else word >> UInt32(-shift)
    return bitcast[DType.float16, 2](
        moved & 0x03C003C0 | 0x4C004C00
    ) - zero


@inline(.always)
def digits[each: Int](both: SIMD[DType.uint32, 2]) -> Halves:
    var word = both[each // 2] >> UInt32(each % 2 * 16) ^ 0x8080
    return bitcast[DType.float16, 2](
        word & 255 | (word & 0xFF00) << 8 | 0x64006400
    ) - Float16(1024 + 128)


@export
def multiply(
    weights: Int,
    blocks: Int,
    inputs: Int,
    masses: Int,
    count: Int,
    target: Int,
    target_stride: Int,
    spots: Int,
    zero: Float32,
) abi("C"):
    var lane = register["tid.x"]() % WARP
    var part = register["tid.x"]() // WARP
    var parts = register["ntid.x"]() // WARP
    var group = register["ctaid.y"]()
    var first = register["ctaid.x"]() * size
    var row = lane // 4
    var column = lane % 4 * 2
    var place = weights + group * blocks * bytes
    var middle = Float16(zero + 16)
    var sources = Array[Int, TILES](fill=0)
    comptime for tile in range(TILES):
        sources[tile] = (
            inputs + (first // 8 + tile) * blocks * 512 + lane * 8
        )
    var totals = Array[Four, CELLS](fill=Four(0))
    for block in range(part, blocks, parts):
        var cells = place + block * bytes
        var sums = Array[Four, CELLS](fill=Four(0))
        var words = Array[SIMD[DType.uint32, 4], 2](
            fill=SIMD[DType.uint32, 4](0)
        )
        comptime if small:
            words[0] = at[UInt32](cells + 64 + lane * 16).unsafe_load[
                width=4, alignment=16
            ]()
        else:
            comptime for side in range(2):
                words[side] = at[UInt32](
                    cells + 64 + lane * 32 + side * 16
                ).unsafe_load[width=4, alignment=16]()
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
                        left[each] = spread[each](
                            words[0][side * 2 + half], middle
                        )
                    else:
                        left[each] = digits[each](
                            words[side].slice[2, offset=half * 2]()
                        )
                comptime for tile in range(TILES):
                    sums[side * TILES + tile] = press(
                        left, rights[tile], sums[side * TILES + tile]
                    )
        var scales = four_halves(cells + row * 8)
        comptime for side in range(2):
            var upper = scales[side * 2]
            var lower = scales[side * 2 + 1]
            var scale = Four(upper, upper, lower, lower) * HEADROOM
            comptime for tile in range(TILES):
                totals[side * TILES + tile] = scale.fma(
                    sums[side * TILES + tile], totals[side * TILES + tile]
                )
        comptime if shifted:
            var shifts = four_halves(cells + 576 + row * 8) * 8
            comptime for tile in range(TILES):
                var mass = at[Float32](masses).unsafe_load[
                    width=2, alignment=8
                ](((first // 8 + tile) * blocks + block) * 8 + column)
                comptime for side in range(2):
                    totals[side * TILES + tile] = Four(
                        shifts[side * 2], shifts[side * 2],
                        shifts[side * 2 + 1], shifts[side * 2 + 1],
                    ).fma(
                        Four(mass[0], mass[1], mass[0], mass[1]),
                        totals[side * TILES + tile],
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
    var spot = group * ROWS
    if spots != 0:
        spot = Int(at[Int32](spots).unsafe_load(group))
    comptime for side in range(2):
        comptime for tile in range(TILES):
            comptime for each in range(4):
                var index = first + tile * 8 + column + each % 2
                if index < count:
                    var cell = (
                        index * target_stride
                        + spot
                        + side * 16
                        + row
                        + each // 2 * 8
                    )
                    at[Float32](target).unsafe_store(
                        cell, totals[side * TILES + tile][each]
                    )
