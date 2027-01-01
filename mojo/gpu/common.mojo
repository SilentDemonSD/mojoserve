from std.sys import llvm_intrinsic

comptime Four = SIMD[DType.float32, 4]
comptime HEADROOM = Float32(64)


@inline(.always)
def at[T: AnyType](address: Int) -> MutPointer[T, MutUntrackedOrigin]:
    return MutPointer[T, MutUntrackedOrigin](unsafe_from_address=address)


@inline(.always)
def register[name: StringLiteral]() -> Int:
    return Int(llvm_intrinsic["llvm.nvvm.read.ptx.sreg." + name, Int32]())


@inline(.always)
def spot() -> Int:
    return register["ctaid.x"]() * register["ntid.x"]() + register["tid.x"]()


@inline(.always)
def four(address: Int) -> Four:
    return at[Float32](address).unsafe_load[width=4, alignment=16]()


@inline(.always)
def four_halves(address: Int) -> Four:
    return (
        at[Float16](address)
        .unsafe_load[width=4, alignment=8]()
        .cast[DType.float32]()
    )


@inline(.always)
def pack(target: Int, blocks: Int, index: Int, column: Int, values: Four):
    var halves = (values * (1 / HEADROOM)).cast[DType.float16]()
    var cell = target + (
        (index // 8 * blocks * 2 + column // 16) * 128
        + index % 8 * 16
        + column % 8 * 2
        + column % 16 // 8 * 2
    ) * 2
    at[Float16](cell).unsafe_store[alignment=4](0, halves.slice[2]())
    at[Float16](cell).unsafe_store[alignment=4](4, halves.slice[2, offset=2]())


@inline(.always)
def tally(target: Int, blocks: Int, index: Int, column: Int, values: Four):
    var lane = Int32(register["tid.x"]() % 32)
    var total = values.reduce_add()
    comptime for bit in range(3):
        total += llvm_intrinsic["llvm.nvvm.shfl.sync.idx.f32", Float32](
            Int32(255) << (lane & 24), total, lane ^ Int32(1 << bit), Int32(31)
        )
    if lane % 8 == 0:
        at[Float32](target).unsafe_store(
            (index // 8 * blocks + column // 32) * 8 + index % 8, total
        )


@inline(.always)
def settle():
    llvm_intrinsic["llvm.nvvm.barrier.cta.sync.all", NoneType](Int32(0))


@inline(.always)
def neighbour[distance: Int](value: Four) -> Four:
    var lane = Int32(register["tid.x"]() % 32) ^ Int32(distance)
    var result = Four(0)
    comptime for index in range(4):
        result[index] = llvm_intrinsic[
            "llvm.nvvm.shfl.sync.idx.f32", Float32
        ](Int32(-1), value[index], lane, Int32(31))
    return result
