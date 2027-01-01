from std.ffi import external_call

from .gguf import ModelFile
from .letters import LETTER_EDGES, MARK_EDGES, NUMBER_EDGES, Family
from .memory import at
from .template import FLAG, LIST, MAP, NONE, Item, Template
from .tokenizer import Tokenizer

comptime OTHER = 0
comptime LETTER = 1
comptime NUMBER = 2
comptime SPACE = 3
comptime LINE = 4
comptime LONGEST = 2048
comptime SHIELD = "\uFDD0"
comptime FRUIT = "kumquat"


struct Splitter(Movable):
    var letters: Family
    var numbers: Family
    var marks: Family
    var digits: Int
    var classic: Bool

    def __init__(out self, rules: String) raises:
        if not Self.knows(rules):
            raise Error("this model splits text in an unknown way: ", rules)
        self.letters = Family(LETTER_EDGES)
        self.numbers = Family(NUMBER_EDGES)
        self.marks = Family(MARK_EDGES if rules == "qwen35" else "")
        self.digits = 3 if rules.startswith("llama") or rules in (
            "dbrx", "smaug-bpe"
        ) else 1
        self.classic = rules in ("smollm", "refact")

    @staticmethod
    def knows(rules: String) -> Bool:
        return rules in (
            "qwen2", "qwen35", "llama-bpe", "llama3", "llama-v3", "smollm",
            "deepseek-r1-qwen", "refact", "dbrx", "smaug-bpe", "plain",
        )

    def kind(self, code: Int) -> Int:
        if code < 128:
            if code == 10 or code == 13:
                return LINE
            if code == 32 or 9 <= code <= 12:
                return SPACE
            if 97 <= code | 32 <= 122:
                return LETTER
            return NUMBER if 48 <= code <= 57 else OTHER
        if (
            code == 0x85
            or code == 0xA0
            or code == 0x1680
            or 0x2000 <= code <= 0x200A
            or code == 0x2028
            or code == 0x2029
            or code == 0x202F
            or code == 0x205F
            or code == 0x3000
        ):
            return SPACE
        if self.letters.has(code) or self.marks.has(code):
            return LETTER
        return NUMBER if self.numbers.has(code) else OTHER

    def encode(
        self, tokenizer: Tokenizer, text: String, mut tokens: List[Int]
    ):
        var bytes = text.as_bytes()
        var start = 0
        var place = 0
        while place < len(bytes):
            var token = tokenizer.own(bytes, place)
            if token < 0:
                place += 1
                continue
            if place > start:
                self.encode_part(
                    tokenizer, String(text[byte=start:place]), tokens
                )
            tokens.append(token)
            place += tokenizer.length_of(token)
            start = place
        if start < len(bytes):
            self.encode_part(tokenizer, String(text[byte=start:]), tokens)

    def encode_part(
        self, tokenizer: Tokenizer, text: String, mut tokens: List[Int]
    ):
        if tokenizer.plain:
            tokenizer.encode_plain(text, tokens)
            return
        var codes = List[Int](capacity=text.byte_length())
        var places = List[Int](capacity=text.byte_length() + 1)
        var kinds = List[Int](capacity=text.byte_length())
        var place = 0
        for point in text.codepoints():
            var code = Int(point)
            codes.append(code)
            places.append(place)
            kinds.append(self.kind(code))
            place += point.utf8_byte_length()
        places.append(place)
        var bytes = text.as_bytes()
        var first = 0
        while first < len(codes):
            var last = min(
                Self.classic_piece(codes, kinds, first) if self.classic
                else self.piece(codes, kinds, first),
                first + LONGEST,
            )
            tokenizer.encode(bytes[places[first] : places[last]], tokens)
            first = last

    @staticmethod
    def run(kinds: List[Int], start: Int, kind: Int) -> Int:
        var last = start
        while last < len(kinds) and kinds[last] == kind:
            last += 1
        return last

    @staticmethod
    def classic_piece(codes: List[Int], kinds: List[Int], first: Int) -> Int:
        var size = len(codes)
        if kinds[first] == NUMBER:
            return first + 1
        if codes[first] == 39 and first + 1 < size and codes[first + 1] >= 97:
            var ending = Self.ending(codes, first + 1)
            if ending and codes[first + 1] < 128:
                return first + 1 + ending
        var start = first
        if (
            codes[first] == 32 and first + 1 < size
            and kinds[first + 1] in (LETTER, OTHER)
        ):
            start += 1
        if kinds[start] < SPACE:
            return Self.run(kinds, start, kinds[start])
        var last = first
        while last < size and kinds[last] >= SPACE:
            last += 1
        if last == size or last - first == 1 or kinds[last] == NUMBER:
            return last
        return last - 1

    def piece(self, codes: List[Int], kinds: List[Int], first: Int) -> Int:
        var size = len(codes)
        var kind = kinds[first]
        if codes[first] == 39:
            var ending = Self.ending(codes, first + 1)
            if ending:
                return first + 1 + ending
        if kind == LETTER:
            return Self.run(kinds, first, LETTER)
        if (
            (kind == OTHER or kind == SPACE)
            and first + 1 < size
            and kinds[first + 1] == LETTER
        ):
            return Self.run(kinds, first + 1, LETTER)
        if kind == NUMBER:
            return min(Self.run(kinds, first, NUMBER), first + self.digits)
        var start = first
        if (
            codes[first] == 32
            and first + 1 < size
            and kinds[first + 1] == OTHER
        ):
            start += 1
        if kinds[start] == OTHER:
            return Self.run(kinds, Self.run(kinds, start, OTHER), LINE)
        var last = first
        var line = 0
        while last < size and kinds[last] >= SPACE:
            last += 1
            if kinds[last - 1] == LINE:
                line = last
        if line:
            return line
        return last if last == size or last - first == 1 else last - 1

    @staticmethod
    def ending(codes: List[Int], place: Int) -> Int:
        if place >= len(codes):
            return 0
        var letter = codes[place] | 32
        if codes[place] == 0x17F or letter == 115 or letter == 116:
            return 1
        if letter == 109 or letter == 100:
            return 1
        if place + 1 >= len(codes):
            return 0
        var next = codes[place + 1] | 32
        if letter == 114 or letter == 118:
            return 2 if next == 101 else 0
        return 2 if letter == 108 and next == 108 else 0


struct Codec(Movable):
    var splitter: Splitter
    var template: Optional[Template]
    var reason: String
    var world: Item
    var ends: List[Int]

    def __init__(
        out self, tokenizer: Tokenizer, file: ModelFile, rules: String
    ) raises:
        self.splitter = Splitter("plain" if tokenizer.plain else rules)
        self.template = None
        self.reason = "this model file has no chat format, use /v1/completions"
        self.ends = List[Int]()
        self.world = Item(MAP)
        self.world.put("tools", Item(NONE))
        self.world.put("documents", Item(NONE))
        self.world.put("add_generation_prompt", Item(FLAG, 1))
        for name in ["bos", "eos", "eot"]:
            var token = Int(
                file.numbers.get(
                    String("tokenizer.ggml.", name, "_token_id"), -1.0
                )
            )
            if not 0 <= token < tokenizer.count:
                continue
            self.world.put(
                name + "_token", Item(tokenizer.text_of(token))
            )
            if name != "bos":
                self.ends.append(token)
        var source = file.texts.get("tokenizer.chat_template", "")
        if not source:
            return
        try:
            self.template = Template(source, Self.today())
            self.find_end(tokenizer)
        except e:
            self.reason = String(e)

    def find_end(mut self, tokenizer: Tokenizer) raises:
        var text = self.render(
            ["user", "assistant", "user"], ["Hi", FRUIT, "Bye"]
        )
        var found = text.find(FRUIT)
        if found:
            var token = tokenizer.own(
                text.as_bytes(), found.value() + FRUIT.byte_length(), True
            )
            if token >= 0:
                self.ends.append(token)

    def render(
        mut self, roles: List[String], contents: List[String]
    ) raises -> String:
        if not self.template:
            raise Error(self.reason)
        var messages = Item(LIST)
        for index in range(len(roles)):
            var message = Item(MAP)
            message.put("role", Item(roles[index]))
            message.put("content", Item(contents[index]))
            messages.items.append(message^)
        self.world.put("messages", messages)
        return self.template.value().render(self.world)

    def chat(
        mut self,
        tokenizer: Tokenizer,
        roles: List[String],
        contents: List[String],
    ) raises -> List[Int]:
        var safe = List[String]()
        for content in contents:
            safe.append(Self.guard(tokenizer, content))
        var text = self.render(roles, safe)
        var bytes = text.as_bytes()
        var tokens = List[Int]()
        var start = 0
        var place = 0
        while place < len(bytes):
            var token = tokenizer.own(bytes, place, True)
            if token < 0:
                place += 1
                continue
            self.add(tokenizer, String(text[byte=start:place]), tokens)
            tokens.append(token)
            place += tokenizer.length_of(token)
            start = place
        self.add(tokenizer, String(text[byte=start:]), tokens)
        if tokenizer.begin >= 0 and (
            not tokens or tokens[0] != tokenizer.begin
        ):
            tokens.insert(0, tokenizer.begin)
        return tokens^

    def add(self, tokenizer: Tokenizer, text: String, mut tokens: List[Int]):
        if text:
            self.splitter.encode(tokenizer, text.replace(SHIELD, ""), tokens)

    @staticmethod
    def guard(tokenizer: Tokenizer, content: String) -> String:
        var text = content.replace(SHIELD, "")
        var bytes = text.as_bytes()
        var safe = String()
        var start = 0
        for place in range(len(bytes)):
            var token = tokenizer.own(bytes, place, True)
            if token < 0 or token in tokenizer.owned[Int(bytes[place])]:
                continue
            var cut = place + 1
            while cut < len(bytes) and bytes[cut] & 0xC0 == 0x80:
                cut += 1
            safe += text[byte=start:cut]
            safe += SHIELD
            start = cut
        safe += text[byte=start:]
        return safe

    @staticmethod
    def today() -> String:
        var days = external_call["mojoserve_date", Int]() // 86400 + 719468
        var era = days // 146097
        var day = days - era * 146097
        var year = (day - day // 1460 + day // 36524 - day // 146096) // 365
        day -= 365 * year + year // 4 - year // 100
        var turn = (5 * day + 2) // 153
        var month = turn + 3 if turn < 10 else turn - 9
        var date = day - (153 * turn + 2) // 5 + 1
        var names = "JanFebMarAprMayJunJulAugSepOctNovDec"
        return String(
            "0" if date < 10 else "", date, " ",
            names[byte = month * 3 - 3 : month * 3], " ",
            year + era * 400 + (1 if month < 3 else 0),
        )
