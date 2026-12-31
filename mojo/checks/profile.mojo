from std.sys import argv
from std.time import perf_counter_ns

from core.kernels import ROWS
from core.model import Model


def main() raises:
    var arguments = argv()
    var small = String(arguments[2]) == "4"
    var model = Model(String(arguments[1]), small, False, 1, 8, 1024, 128)
    for count in [1, 8, 128]:
        var best = 1 << 60
        var maths = 1 << 60
        for turn in range(4):
            model.count = 0
            model.wants = 0
            for index in range(count):
                _ = model.add(
                    9707 + index,
                    index + 256 if count == 128 else 256,
                    0 if count == 128 else index,
                    index == count - 1 or count < 128,
                )
            var start = perf_counter_ns()
            model.work(0)
            best = min(best, Int(perf_counter_ns() - start))
            start = perf_counter_ns()
            for layer in range(len(model.layers)):
                ref parts = model.layers[layer]
                model.multiply(parts.query, model.narrow, count, model.queries, 0)
                model.multiply(parts.key, model.narrow, count, model.keys, 0)
                model.multiply(parts.value, model.narrow, count, model.values, 0)
                model.multiply(parts.merge, model.narrow, count, model.queries, 0)
                model.multiply(parts.gate, model.narrow, count, model.gated, 0)
                model.multiply(parts.up, model.narrow, count, model.lifted, 0)
                model.multiply(parts.down, model.broad, count, model.queries, 0)
            var layers = Int(perf_counter_ns() - start)
            start = perf_counter_ns()
            model.multiply(model.head, model.narrow, model.wants, model.logits, 0)
            maths = min(maths, layers + Int(perf_counter_ns() - start))
        print(
            "words", count, " whole step ms", Float64(best) / 1e6,
            " matrix maths ms", Float64(maths) / 1e6,
        )
