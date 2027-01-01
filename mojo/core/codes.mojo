comptime EMBED = 0
comptime NORM = 1
comptime UNIT = 2
comptime SILU = 3
comptime SIGMOID = 4
comptime SOFTPLUS = 5
comptime ADD = 6
comptime TIMES = 7
comptime TAKE = 8
comptime ROTATE = 9
comptime FILL = 10
comptime STORE = 11
comptime EXP = 12
comptime GATED = 13
comptime SCALE = 14
comptime GELU = 15
comptime RELU = 16
comptime CENTER = 17
comptime CROSSING = 32
comptime LEVELS = 1
comptime FILLS = 2
comptime TURNS = 4
comptime STORES = 8
comptime RARE = 16
comptime SHAPES = 32
comptime MULTIPLY = 32
comptime ATTEND = 33
comptime WINDOW = 34
comptime KEEP = 35
comptime CARRY = 36
comptime EXPERTS = 37
comptime MAMBA = 38


def skill(code: Int) -> Int:
    if code == NORM or code == UNIT or code == CENTER:
        return LEVELS
    if code == FILL:
        return FILLS
    if code == ROTATE:
        return TURNS
    if code == STORE:
        return STORES
    if code == EMBED or code == TAKE or code == WINDOW or code == KEEP:
        return RARE
    return SHAPES
