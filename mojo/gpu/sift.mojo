from common import Four, at, four, register

comptime LANES = 128
comptime KEPT = 6


@export
def sift(logits: Int, stride: Int, words: Int, scores: Int, names: Int) abi("C"):
    var lane = register["tid.x"]()
    var want = register["ctaid.x"]()
    var row = logits + want * stride * 4
    var best = Array[Float32, KEPT](fill=-1e30)
    var found = Array[Int32, KEPT](fill=0)
    for start in range(lane * 4, words, LANES * 4):
        var part = four(row + start * 4)
        if part.reduce_max() <= best[KEPT - 1]:
            continue
        comptime for step in range(4):
            var score = part[step]
            var word = Int32(start + step)
            if start + step < words and score > best[KEPT - 1]:
                comptime for place in range(KEPT):
                    if score > best[place]:
                        var other = best[place]
                        best[place] = score
                        score = other
                        var name = found[place]
                        found[place] = word
                        word = name
    comptime for place in range(KEPT):
        var cell = (want * LANES + lane) * KEPT + place
        at[Float32](scores).unsafe_store(cell, best[place])
        at[Int32](names).unsafe_store(cell, found[place])
