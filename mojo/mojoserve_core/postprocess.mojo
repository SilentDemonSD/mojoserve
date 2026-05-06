def argmax(values: List[Float64]) -> Int:
    if len(values) == 0:
        return -1
    var best_index = 0
    var best_value = values[0]
    for i in range(1, len(values)):
        if values[i] > best_value:
            best_index = i
            best_value = values[i]
    return best_index

