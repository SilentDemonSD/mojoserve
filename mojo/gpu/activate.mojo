from std.math import exp

from common import at, register, spot


@export
def activate(gates: Int, lifts: Int, stride: Int, hidden: Int) abi("C"):
    var step = spot()
    if step >= hidden:
        return
    var place = register["ctaid.y"]() * stride + step
    var gate = at[Float32](gates).unsafe_load(place)
    at[Float32](gates).unsafe_store(
        place,
        gate / (1 + exp(-gate)) * at[Float32](lifts).unsafe_load(place),
    )
