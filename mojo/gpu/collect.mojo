from common import at, register, spot


@export
def collect(
    source: Int, wanted: Int, width: Int, target: Int
) abi("C"):
    var step = spot()
    var index = register["ctaid.y"]()
    var want = Int(at[Int32](wanted).unsafe_load(index))
    if step >= width or want < 0:
        return
    at[Float32](target).unsafe_store(
        want * width + step, at[Float32](source).unsafe_load(index * width + step)
    )
