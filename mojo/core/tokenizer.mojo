from .gguf import ModelFile
from .memory import Region, at

comptime EMPTY = 0xFFFFFFFF


struct Tokenizer(Movable):
    var places: Region
    var count: Int
    var pairs: Region
    var mask: Int
    var singles: List[Int]
    var bytes_of: List[Int]
    var specials: List[Int]

    def __init__(out self, file: ModelFile) raises:
        if file.texts.get("tokenizer.ggml.model", "") != "gpt2":
            raise Error("only GPT-2 style tokenizers are supported")
        var words = file.lists["tokenizer.ggml.tokens"].copy()
        var merges = file.lists["tokenizer.ggml.merges"].copy()
        self.count = words.count
        self.places = Region(words.count * 8)
        self.bytes_of = List[Int](length=512, fill=-1)
        self.singles = List[Int](length=256, fill=0)
        self.specials = List[Int]()
        var kinds = file.lists["tokenizer.ggml.token_type"].copy()
        for word in range(kinds.count):
            var kind = at[Int32](kinds.address).unsafe_load[alignment=1](word)
            if kind == 3 or kind == 4:
                self.specials.append(word)
        var size = 1024
        while size < max(words.count, merges.count) * 2:
            size *= 2
        self.mask = size - 1
        self.pairs = Region(size * 16)
        var index = Region(size * 4)
        var ids = at[UInt32](index.address)
        for step in range(size):
            ids.unsafe_store(step, UInt32(EMPTY))
            at[UInt64](self.pairs.address).unsafe_store(
                step * 2, UInt64.max
            )
        var address = words.address
        for word in range(words.count):
            at[Int](self.places.address).unsafe_store(word, address)
            var length = Self.length_at(address)
            var spot = Self.digest(address + 8, length) & self.mask
            while ids.unsafe_load(spot) != EMPTY:
                spot = (spot + 1) & self.mask
            ids.unsafe_store(spot, UInt32(word))
            address += 8 + length
        self.map_bytes(ids)
        address = merges.address
        for rank in range(merges.count):
            var length = Self.length_at(address)
            self.add_merge(ids, address + 8, length, rank)
            address += 8 + length
        _ = index^

    @staticmethod
    @inline(.always)
    def length_at(address: Int) -> Int:
        return Int(at[UInt64](address).unsafe_load[alignment=1]())

    @staticmethod
    def digest(address: Int, length: Int, start: UInt64 = 1469598103934665603) -> Int:
        var value = start
        for step in range(length):
            value = (value ^ UInt64(at[UInt8](address).unsafe_load(step))) * 1099511628211
        return Int(value >> 20)

    def find(
        self, ids: MutPointer[UInt32, _], text: Int, length: Int, gap: Int
    ) -> Int:
        var value = UInt64(1469598103934665603)
        for step in range(length + (1 if gap >= 0 else 0)):
            if step != gap:
                value = (
                    value ^ UInt64(at[UInt8](text).unsafe_load(step))
                ) * 1099511628211
        var spot = Int(value >> 20) & self.mask
        while ids.unsafe_load(spot) != EMPTY:
            var word = Int(ids.unsafe_load(spot))
            if self.matches(word, text, length, gap):
                return word
            spot = (spot + 1) & self.mask
        return -1

    def matches(self, word: Int, text: Int, length: Int, gap: Int) -> Bool:
        var address = at[Int](self.places.address).unsafe_load(word)
        if Self.length_at(address) != length:
            return False
        for step in range(length):
            var source = step + (1 if gap >= 0 and step >= gap else 0)
            if at[UInt8](address + 8).unsafe_load(step) != at[UInt8](
                text
            ).unsafe_load(source):
                return False
        return True

    def map_bytes(mut self, ids: MutPointer[UInt32, _]) raises:
        var spare = 256
        var buffer = Region(8)
        for value in range(256):
            var plain = (
                (33 <= value <= 126)
                or (161 <= value <= 172)
                or (174 <= value <= 255)
            )
            var code = value if plain else spare
            if not plain:
                spare += 1
            self.bytes_of[code] = value
            var text = at[UInt8](buffer.address)
            var length = 1
            if code < 128:
                text.unsafe_store(0, UInt8(code))
            else:
                text.unsafe_store(0, UInt8(192 | code >> 6))
                text.unsafe_store(1, UInt8(128 | code & 63))
                length = 2
            self.singles[value] = self.find(ids, buffer.address, length, -1)
            if self.singles[value] < 0:
                raise Error("the tokenizer has no entry for byte ", value)
        _ = buffer^

    def add_merge(
        self, ids: MutPointer[UInt32, _], text: Int, length: Int, rank: Int
    ) raises:
        var gap = 1
        while gap < length and at[UInt8](text).unsafe_load(gap) != 32:
            gap += 1
        var left = self.find(ids, text, gap, -1)
        var right = self.find(ids, text + gap + 1, length - gap - 1, -1)
        var joined = self.find(ids, text, length - 1, gap)
        if left < 0 or right < 0 or joined < 0:
            return
        var key = UInt64(left) << 32 | UInt64(right)
        var spot = self.spot_of(key)
        var cells = at[UInt64](self.pairs.address)
        if cells.unsafe_load(spot * 2) == key:
            return
        cells.unsafe_store(spot * 2, key)
        cells.unsafe_store(
            spot * 2 + 1, UInt64(rank) << 32 | UInt64(joined)
        )

    @inline(.always)
    def spot_of(self, key: UInt64) -> Int:
        var spot = Int(key * 0x9E3779B97F4A7C15 >> 33) & self.mask
        var cells = at[UInt64](self.pairs.address)
        while True:
            var found = cells.unsafe_load(spot * 2)
            if found == key or found == UInt64.max:
                return spot
            spot = (spot + 1) & self.mask

    @inline(.always)
    def merge_of(self, left: Int, right: Int) -> UInt64:
        var spot = self.spot_of(UInt64(left) << 32 | UInt64(right))
        var cells = at[UInt64](self.pairs.address)
        if cells.unsafe_load(spot * 2) == UInt64.max:
            return UInt64.max
        return cells.unsafe_load(spot * 2 + 1)

    def encode(self, piece: Span[Byte, _], mut tokens: List[Int]):
        var parts = List[Int](capacity=len(piece))
        for value in piece:
            parts.append(self.singles[Int(value)])
        while len(parts) > 1:
            var best = UInt64.max
            for step in range(len(parts) - 1):
                best = min(best, self.merge_of(parts[step], parts[step + 1]))
            if best == UInt64.max:
                break
            var write = 0
            var read = 0
            while read < len(parts):
                if (
                    read + 1 < len(parts)
                    and self.merge_of(parts[read], parts[read + 1]) == best
                ):
                    parts[write] = Int(best & 0xFFFFFFFF)
                    read += 2
                else:
                    parts[write] = parts[read]
                    read += 1
                write += 1
            parts.shrink(write)
        for part in parts:
            tokens.append(part)

    def special(self, text: StringSpan) -> Int:
        var bytes = text.as_bytes()
        for token in self.specials:
            var address = at[Int](self.places.address).unsafe_load(token)
            if Self.length_at(address) == len(bytes) and self.matches(
                token, Int(bytes.unsafe_ptr()), len(bytes), -1
            ):
                return token
        return -1

    def decode(self, token: Int, mut target: List[Byte]):
        var address = at[Int](self.places.address).unsafe_load(token)
        var length = Self.length_at(address)
        var text = at[UInt8](address + 8)
        var step = 0
        while step < length:
            var code = Int(text.unsafe_load(step))
            if code >= 0xC0 and code < 0xE0 and step + 1 < length:
                step += 1
                code = (code & 31) << 6 | Int(text.unsafe_load(step)) & 63
            step += 1
            if code < 512 and self.bytes_of[code] >= 0:
                target.append(Byte(self.bytes_of[code]))
