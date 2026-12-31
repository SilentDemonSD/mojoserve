from std.math import exp

from common import Four, at, four, pack, register, spot


@export
def activate(
    gates: Int, lifts: Int, stride: Int, hidden: Int, packed: Int
) abi("C"):
    var step = spot() * 4
    if step >= hidden:
        return
    var index = register["ctaid.y"]()
    var place = (index * stride + step) * 4
    var gate = four(gates + place)
    var part = gate / (1 + exp(-gate)) * four(lifts + place)
    if packed != 0:
        pack(packed, hidden // 32, index, step, part)
    else:
        at[Float32](gates + place).unsafe_store[alignment=16](0, part)
