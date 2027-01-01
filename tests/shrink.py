import math
import mmap
import struct

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34)}
LAYERS = 2


class Shrinker:
    def __init__(self, path):
        with open(path, "rb") as file:
            self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        self.place = 8
        tensors, facts = self.take("<QQ")
        self.facts, self.tensors = [], []
        for _ in range(facts):
            start = self.place
            key = self.text()
            self.skip(*self.take("<I"))
            self.facts.append((key, self.data[start:self.place]))
        for _ in range(tensors):
            name = self.text()
            dims = self.take(f"<{self.take('<I')[0]}Q")
            self.tensors.append((name, dims, *self.take("<IQ")))
        self.place = (self.place + 31) // 32 * 32

    def take(self, shape):
        found = struct.unpack_from(shape, self.data, self.place)
        self.place += struct.calcsize(shape)
        return found

    def text(self):
        length, = self.take("<Q")
        self.place += length
        return self.data[self.place - length:self.place].decode()

    def skip(self, kind):
        if kind == 8:
            self.text()
        elif kind == 9:
            inner, count = self.take("<IQ")
            for _ in range(count):
                self.skip(inner)
        else:
            self.place += SIZES[kind]

    def body(self, dims, kind, offset):
        values, size = BLOCKS[kind]
        start = self.place + offset
        return self.data[start:start + math.prod(dims) // values * size]

    def parts(self, experts):
        for name, dims, kind, offset in self.tensors:
            layer = int(name.split(".")[1]) if name.startswith("blk.") else 0
            if layer >= LAYERS:
                continue
            body = self.body(dims, kind, offset)
            if experts and ".ffn_" in name and "norm" not in name:
                if "gate" in name:
                    yield name.replace("gate", "gate_inp"), (dims[0], 2), 0, bytes(dims[0] * 8)
                yield name.replace(".weight", "_exps.weight"), (*dims, 2), kind, body * 2
            else:
                yield name, dims, kind, body

    def write(self, path, experts):
        word = lambda text: struct.pack("<Q", len(text)) + text.encode()
        number = lambda key, value: word(key) + struct.pack("<II", 4, value)
        facts = [number(key, LAYERS) if key == "qwen2.block_count" else raw for key, raw in self.facts]
        facts.append(number("qwen2.expert_used_count", 2))
        parts, head, offset = list(self.parts(experts)), b"", 0
        for name, dims, kind, body in parts:
            head += word(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)
            offset += (len(body) + 31) // 32 * 32
        head = b"GGUF" + struct.pack("<IQQ", 3, len(parts), len(facts)) + b"".join(facts) + head
        with open(path, "wb") as file:
            file.write(head + bytes(-len(head) % 32))
            for *_, body in parts:
                file.write(body + bytes(-len(body) % 32))
