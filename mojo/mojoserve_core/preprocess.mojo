def normalize_unit(values: List[Float64]) -> List[Float64]:
    var max_value = 0.0
    for i in range(len(values)):
        if values[i] > max_value:
            max_value = values[i]

    if max_value == 0.0:
        return values.copy()

    var output = List[Float64]()
    for i in range(len(values)):
        output.append(values[i] / max_value)
    return output^

