from common import at, register, spot
from exact import exact


@export
def embed(
    words: Int, kind: Int, width: Int, tokens: Int, chosen: Int, target: Int
) abi("C"):
    var column = spot()
    if column >= width:
        return
    var index = register["ctaid.y"]()
    var token = Int(at[Int32](tokens).unsafe_load(index))
    if token < 0:
        token = Int(at[Int32](chosen).unsafe_load(-1 - token))
    at[Float32](target).unsafe_store(
        index * width + column, exact(words, kind, width, token, column)
    )
