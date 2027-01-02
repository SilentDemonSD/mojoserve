from common import at

comptime F32 = 0
comptime F16 = 1
comptime Q4_0 = 2
comptime PACKED = 3
comptime Q8_0 = 8
comptime BLOCK = 32
comptime ROWS = 32
comptime PACKED_BYTES = 576


@inline(.always)
def packed(
    table: Int, width: Int, row: Int, column: Int
) -> Tuple[Int, Float32]:
    var lane = row % ROWS
    var inner = column % BLOCK
    var place = table + (row // ROWS * (width // BLOCK) + column // BLOCK) * PACKED_BYTES
    var cell = (
        (lane % 8 * 4 + inner % 8 // 2) * 16
        + lane // 16 * 8
        + inner // 16 * 4
        + inner % 2 * 2
        + inner % 16 // 8
    )
    var pair = Int(at[UInt8](place + 64).unsafe_load(cell))
    return (
        (pair >> (lane // 8 % 2 * 4) & 15) - 8,
        Float32(at[Float16](place).unsafe_load(lane % 8 * 4 + lane // 8)),
    )


@inline(.always)
def exact(table: Int, kind: Int, width: Int, row: Int, column: Int) -> Float32:
    var cell = row * width + column
    var inner = column % BLOCK
    if kind == Q8_0:
        var place = table + cell // BLOCK * 34
        return Float32(at[Int8](place + 2).unsafe_load(inner)) * Float32(
            at[Float16](place).unsafe_load()
        )
    if kind == Q4_0:
        var place = table + cell // BLOCK * 18
        var pair = Int(at[UInt8](place + 2).unsafe_load(inner % 16))
        return Float32((pair >> (inner // 16 * 4) & 15) - 8) * Float32(
            at[Float16](place).unsafe_load()
        )
    if kind == PACKED:
        var whole = packed(table, width, row, column)
        return Float32(whole[0]) * whole[1]
    if kind > Q8_0:
        var upper = packed(table, width, row, column)
        var pair = Int(
            at[UInt8](kind).unsafe_load(cell // BLOCK * 16 + inner % 16)
        )
        return (
            Float32(upper[0]) + Float32(pair >> (inner // 16 * 4) & 15) / 16
        ) * upper[1]
    if kind == F16:
        return Float32(at[Float16](table).unsafe_load(cell))
    return at[Float32](table).unsafe_load(cell)
