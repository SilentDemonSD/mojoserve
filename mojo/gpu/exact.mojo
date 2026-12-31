from common import at

comptime F32 = 0
comptime F16 = 1
comptime Q4_0 = 2
comptime Q8_0 = 8
comptime BLOCK = 32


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
    if kind == F16:
        return Float32(at[Float16](table).unsafe_load(cell))
    return at[Float32](table).unsafe_load(cell)
