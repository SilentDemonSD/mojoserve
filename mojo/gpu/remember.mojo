from common import at, register, spot


@inline(.always)
def turned(
    row: Int, bias: Int, turns: Int, step: Int, half: Int
) -> SIMD[DType.float32, 2]:
    var values = at[Float32](row)
    var shifts = at[Float32](bias)
    var left = values.unsafe_load(step) + shifts.unsafe_load(step)
    var right = values.unsafe_load(step + half) + shifts.unsafe_load(step + half)
    var angle = step % half
    var cosine = at[Float32](turns).unsafe_load(angle)
    var sine = at[Float32](turns).unsafe_load(half + angle)
    return SIMD[DType.float32, 2](
        left * cosine - right * sine, right * cosine + left * sine
    )


@export
def remember(
    queries: Int, query_stride: Int, query_bias: Int, keys: Int, values: Int,
    span: Int, key_bias: Int, value_bias: Int, turns: Int, heads: Int,
    key_heads: Int, head_width: Int, positions: Int, places: Int, memory: Int,
    context: Int, slot_bytes: Int,
) abi("C"):
    var pair = spot()
    var half = head_width // 2
    var head = pair // half
    if head >= heads:
        return
    var index = register["ctaid.y"]()
    var step = head * head_width + pair % half
    var angles = turns + index * head_width * 4
    var row = queries + index * query_stride * 4
    var result = turned(row, query_bias, angles, step, half)
    at[Float32](row).unsafe_store(step, result[0])
    at[Float32](row).unsafe_store(step + half, result[1])
    if head >= key_heads:
        return
    var position = Int(at[Int32](positions).unsafe_load(index))
    var slot = Int(at[Int32](places).unsafe_load(index))
    var base = memory + slot * slot_bytes
    var column = (head * context + position) * head_width + pair % half
    var key = turned(keys + index * span * 4, key_bias, angles, step, half)
    at[Float16](base).unsafe_store(column, key[0].cast[DType.float16]())
    at[Float16](base).unsafe_store(column + half, key[1].cast[DType.float16]())
    var value_row = at[Float32](values + index * span * 4)
    var shifts = at[Float32](value_bias)
    var kept = base + key_heads * context * head_width * 2
    at[Float16](kept).unsafe_store(
        column,
        (value_row.unsafe_load(step) + shifts.unsafe_load(step)).cast[
            DType.float16
        ](),
    )
    at[Float16](kept).unsafe_store(
        column + half,
        (
            value_row.unsafe_load(step + half)
            + shifts.unsafe_load(step + half)
        ).cast[DType.float16](),
    )
