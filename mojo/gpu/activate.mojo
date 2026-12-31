from std.math import exp

from common import at, four, four_halves, pack, register, spot


@export
def activate(
    gates: Int, lifted: Int, stride: Int, hidden: Int, packed: Int
) abi("C"):
    var step = spot() * 4
    if step >= hidden:
        return
    var index = register["ctaid.y"]()
    var place = index * stride + step
    if packed != 0:
        var gate = four_halves(gates + place * 2)
        var lift = four_halves(gates + (lifted + place) * 2)
        pack(
            packed, hidden // 32, index, step, gate / (1 + exp(-gate)) * lift
        )
        return
    var gate = four(gates + place * 4)
    at[Float32](gates).unsafe_store[alignment=16](
        place, gate / (1 + exp(-gate)) * four(gates + (lifted + place) * 4)
    )
