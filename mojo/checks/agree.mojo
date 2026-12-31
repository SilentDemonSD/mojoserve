from std.sys import argv

from core.memory import at
from core.model import CHOICES, Model


def main() raises:
    var arguments = argv()
    var small = String(arguments[2]) == "4"
    var chunk = Int(String(arguments[3]))
    var source = String(arguments[4])
    var model = Model(String(arguments[1]), small, False, 1, chunk, 512, chunk)
    var tokens = List[Int]()
    for word in open(source, "r").read().split():
        tokens.append(Int(word))
    var done = 0
    while done < len(tokens):
        model.count = 0
        model.wants = 0
        var last = min(len(tokens), done + chunk, (done // 512 + 1) * 512)
        for index in range(done, last):
            _ = model.add(tokens[index], index % 512, 0, True)
        model.work(0)
        for want in range(last - done):
            var scores = at[Float32](
                model.choice_scores.address + want * CHOICES * 4
            )
            var words = at[Int32](
                model.choice_words.address + want * CHOICES * 4
            )
            var best = 0
            for step in range(1, CHOICES):
                if scores.unsafe_load(step) > scores.unsafe_load(best):
                    best = step
            print(words.unsafe_load(best), scores.unsafe_load(best))
        done = last
