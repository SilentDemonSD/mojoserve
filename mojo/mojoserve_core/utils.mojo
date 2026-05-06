def clamp_int(value: Int, lower: Int, upper: Int) -> Int:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value

