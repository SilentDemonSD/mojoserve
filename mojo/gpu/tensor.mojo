from std.sys import llvm_intrinsic
from std.sys.intrinsics import _RegisterPackType

from common import Four, at

comptime Halves = SIMD[DType.float16, 2]


@inline(.always)
def reduced(source: Int, column: Int) -> Halves:
    return (
        at[Float32](source + column * 4)
        .unsafe_load[width=2, alignment=8]()
        .cast[DType.float16]()
    )


@inline(.always)
def press(left: Array[Halves, 4], right: Array[Halves, 2], sums: Four) -> Four:
    var result = llvm_intrinsic[
        "llvm.nvvm.mma.m16n8k16.row.col.f32.f32",
        _RegisterPackType[Float32, Float32, Float32, Float32],
    ](
        left[0], left[1], left[2], left[3], right[0], right[1],
        sums[0], sums[1], sums[2], sums[3],
    )
    return Four(result[0], result[1], result[2], result[3])


@inline(.always)
def halves(address: Int) -> Halves:
    return at[Float16](address).unsafe_load[width=2, alignment=4]()
