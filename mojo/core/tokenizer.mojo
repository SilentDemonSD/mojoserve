from std.memory import bitcast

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
    var index: Region
    var plain: Bool
    var begin: Int
    var lead: Bool
    var owned: List[List[Int]]
    var commands: List[List[Int]]

    @staticmethod
    def start(file: ModelFile, rules: String) -> Int:
        var usual = 1.0 if rules.startswith("llama") or file.texts.get(
            "tokenizer.ggml.model", ""
        ) == "llama" else 0.0
        if file.numbers.get("tokenizer.ggml.add_bos_token", usual) == 0:
            return -1
        return Int(file.numbers.get("tokenizer.ggml.bos_token_id", -1.0))

    def __init__(out self, file: ModelFile) raises:
        var style = file.texts.get("tokenizer.ggml.model", "")
        if style != "gpt2" and style != "llama":
            raise Error("this model splits text in an unknown way: ", style)
        self.plain = style == "llama"
        self.begin = Self.start(
            file, file.texts.get("tokenizer.ggml.pre", "")
        )
        self.lead = (
            file.numbers.get("tokenizer.ggml.add_space_prefix", 1.0) != 0
        )
        self.owned = List[List[Int]](length=256, fill=List[Int]())
        self.commands = List[List[Int]](length=256, fill=List[Int]())
        var words = file.lists["tokenizer.ggml.tokens"].copy()
        var scored = "tokenizer.ggml.merges" not in file.lists
        if scored and not self.plain:
            raise Error("the model file has no merges for its tokenizer")
        var merges = file.lists[
            "tokenizer.ggml.scores" if scored else "tokenizer.ggml.merges"
        ].copy()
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
        var needed = max(words.count, merges.count)
        if scored:
            var place = words.address
            for _ in range(words.count):
                needed += Self.length_at(place)
                place += 8 + Self.length_at(place)
        var size = 1024
        while size < needed * 2:
            size *= 2
        self.mask = size - 1
        self.pairs = Region(size * 16)
        self.index = Region(size * 4)
        var ids = at[UInt32](self.index.address)
        for step in range(size):
            ids.unsafe_store(step, UInt32(EMPTY))
            at[UInt64](self.pairs.address).unsafe_store(
                step * 2, UInt64.max
            )
        var address = words.address
        for word in range(words.count):
            at[Int](self.places.address).unsafe_store(word, address)
            var length = Self.length_at(address)
            if length > 0 and word < kinds.count:
                var kind = at[Int32](kinds.address).unsafe_load[alignment=1](
                    word
                )
                var lead = Int(at[UInt8](address + 8).unsafe_load(0))
                if kind == 4:
                    self.owned[lead].append(word)
                elif kind == 3:
                    self.commands[lead].append(word)
            var spot = Self.digest(address + 8, length) & self.mask
            while ids.unsafe_load(spot) != EMPTY:
                spot = (spot + 1) & self.mask
            ids.unsafe_store(spot, UInt32(word))
            address += 8 + length
        if self.plain:
            self.map_plain(ids)
        else:
            self.map_bytes(ids)
        if scored:
            for word in range(words.count):
                var kind = at[Int32](kinds.address).unsafe_load[alignment=1](
                    word
                )
                if kind == 1:
                    var score = at[Float32](merges.address).unsafe_load[
                        alignment=1
                    ](word)
                    self.add_word(ids, word, score)
            return
        address = merges.address
        for rank in range(merges.count):
            var length = Self.length_at(address)
            self.add_merge(ids, address + 8, length, rank)
            address += 8 + length
        if not self.plain:
            self.index.release(0, self.index.length)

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
        if left >= 0 and right >= 0 and joined >= 0:
            self.add_pair(left, right, UInt64(rank) << 32 | UInt64(joined))

    def map_plain(mut self, ids: MutPointer[UInt32, _]):
        for value in range(256):
            var digits = "0123456789ABCDEF"
            var text = String(
                "<0x", digits[byte = value >> 4 : (value >> 4) + 1],
                digits[byte = value & 15 : (value & 15) + 1], ">",
            )
            self.singles[value] = self.find(
                ids, Int(text.unsafe_ptr()), 6, -1
            )

    def add_word(
        self, ids: MutPointer[UInt32, _], word: Int, score: Float32
    ):
        var address = at[Int](self.places.address).unsafe_load(word)
        var length = Self.length_at(address)
        var text = address + 8
        var rank = UInt64(bitcast[DType.uint32](max(-score, Float32(0))))
        for cut in range(1, length):
            if at[UInt8](text).unsafe_load(cut) & 0xC0 == 0x80:
                continue
            var left = self.find(ids, text, cut, -1)
            if left < 0:
                continue
            var right = self.find(ids, text + cut, length - cut, -1)
            if right >= 0:
                self.add_pair(left, right, rank << 32 | UInt64(word))

    def add_pair(self, left: Int, right: Int, value: UInt64):
        var key = UInt64(left) << 32 | UInt64(right)
        var spot = self.spot_of(key)
        var cells = at[UInt64](self.pairs.address)
        if cells.unsafe_load(spot * 2) == key:
            return
        cells.unsafe_store(spot * 2, key)
        cells.unsafe_store(spot * 2 + 1, value)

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
        self.join(parts, tokens)

    def encode_plain(self, text: String, mut tokens: List[Int]):
        if not text:
            return
        var spaced = String(" " if self.lead else "", text).replace(
            " ", "\u2581"
        )
        var bytes = spaced.as_bytes()
        var ids = at[UInt32](self.index.address)
        var parts = List[Int]()
        var spaces = True
        var place = 0
        while place < len(bytes):
            var lead = bytes[place]
            var size = 1 if lead < 0xC0 else (
                2 if lead < 0xE0 else (3 if lead < 0xF0 else 4)
            )
            size = min(size, len(bytes) - place)
            var space = (
                size == 3 and lead == 0xE2 and bytes[place + 1] == 0x96
                and bytes[place + 2] == 0x81
            )
            if (space and not spaces) or len(parts) >= 2048:
                self.join(parts, tokens)
                parts.clear()
            spaces = space
            var token = self.find(
                ids, Int(bytes.unsafe_ptr()) + place, size, -1
            )
            if token >= 0:
                parts.append(token)
            else:
                for step in range(place, place + size):
                    parts.append(self.singles[Int(bytes[step])])
            place += size
        self.join(parts, tokens)

    def join(self, mut parts: List[Int], mut tokens: List[Int]):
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
            if part >= 0:
                tokens.append(part)

    def own(
        self, text: Span[Byte, _], place: Int, commands: Bool = False
    ) -> Int:
        var best = -1
        var longest = 0
        if place >= len(text):
            return best
        for turn in range(1 + Int(commands)):
            ref words = self.owned if turn == 0 else self.commands
            for word in words[Int(text[place])]:
                var length = self.length_of(word)
                if longest < length <= len(text) - place and self.matches(
                    word, Int(text.unsafe_ptr()) + place, length, -1
                ):
                    best = word
                    longest = length
        return best

    def text_of(self, word: Int) -> String:
        var address = at[Int](self.places.address).unsafe_load(word)
        var bytes = List[Byte]()
        for step in range(Self.length_at(address)):
            bytes.append(at[UInt8](address + 8).unsafe_load(step))
        return String(from_utf8_lossy=Span(bytes))

    @inline(.always)
    def length_of(self, word: Int) -> Int:
        return Self.length_at(at[Int](self.places.address).unsafe_load(word))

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
        if self.plain:
            self.decode_plain(text, length, target)
            return
        if length > 0 and token in self.owned[Int(text.unsafe_load(0))]:
            for place in range(length):
                target.append(text.unsafe_load(place))
            return
        while step < length:
            var code = Int(text.unsafe_load(step))
            if code >= 0xC0 and code < 0xE0 and step + 1 < length:
                step += 1
                code = (code & 31) << 6 | Int(text.unsafe_load(step)) & 63
            step += 1
            if code < 512 and self.bytes_of[code] >= 0:
                target.append(Byte(self.bytes_of[code]))

    def decode_plain(
        self, text: MutPointer[UInt8, _], length: Int, mut target: List[Byte]
    ):
        if length == 6 and text.unsafe_load(0) == 60 and (
            text.unsafe_load(1) == 48 and text.unsafe_load(2) == 120
        ):
            target.append(
                Byte(
                    Self.digit(text.unsafe_load(3)) << 4
                    | Self.digit(text.unsafe_load(4))
                )
            )
            return
        var step = 0
        while step < length:
            if (
                step + 2 < length and text.unsafe_load(step) == 0xE2
                and text.unsafe_load(step + 1) == 0x96
                and text.unsafe_load(step + 2) == 0x81
            ):
                target.append(32)
                step += 3
            else:
                target.append(text.unsafe_load(step))
                step += 1

    @staticmethod
    def digit(letter: UInt8) -> UInt8:
        return letter - 48 if letter < 58 else letter - 55
