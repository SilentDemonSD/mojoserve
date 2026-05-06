def vector_sum(values: List[Float64]) -> Float64:
    var total = 0.0
    for i in range(len(values)):
        total += values[i]
    return total


def dot(a: List[Float64], b: List[Float64]) raises -> Float64:
    if len(a) != len(b):
        raise Error("dot operands must have identical lengths")
    var total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def scale(values: List[Float64], factor: Float64) -> List[Float64]:
    var output = List[Float64]()
    for i in range(len(values)):
        output.append(values[i] * factor)
    return output^

