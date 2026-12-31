from common import at, four, pack, register, spot


@export
def collect(
    source: Int, wanted: Int, width: Int, target: Int, packed: Int
) abi("C"):
    var step = spot() * 4
    var index = register["ctaid.y"]()
    var want = Int(at[Int32](wanted).unsafe_load(index))
    if step >= width or want < 0:
        return
    var part = four(source + (index * width + step) * 4)
    at[Float32](target + (want * width + step) * 4).unsafe_store[alignment=16](
        0, part
    )
    if packed != 0:
        pack(packed, width // 32, want, step, part)
