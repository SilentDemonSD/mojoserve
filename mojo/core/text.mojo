from .letters import LETTER_EDGES, MARK_EDGES, NUMBER_EDGES, Family
from .memory import at
from .tokenizer import Tokenizer

comptime OTHER = 0
comptime LETTER = 1
comptime NUMBER = 2
comptime SPACE = 3
comptime LINE = 4
comptime LONGEST = 2048


struct Splitter(Movable):
    var letters: Family
    var numbers: Family
    var marks: Family

    def __init__(out self, marks: Bool):
        self.letters = Family(LETTER_EDGES)
        self.numbers = Family(NUMBER_EDGES)
        self.marks = Family(MARK_EDGES if marks else "")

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
                Self.piece(codes, kinds, first), first + LONGEST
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
    def piece(codes: List[Int], kinds: List[Int], first: Int) -> Int:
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
            return first + 1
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
    var start: Int
    var end: Int
    var system: String
    var trims: Bool
    var think: Int
    var thought: Int

    def __init__(
        out self, tokenizer: Tokenizer, template: String, rules: String
    ) raises:
        self.splitter = Splitter(rules == "qwen35")
        self.start = tokenizer.special("<|im_start|>")
        self.end = tokenizer.special("<|im_end|>")
        if self.start < 0 or self.end < 0 or "<|im_start|>" not in template:
            raise Error("this model uses a chat format that is not supported")
        self.trims = "|trim" in template
        var brief = "enable_thinking is true" in template
        self.think = tokenizer.special("<think>") if brief else -1
        self.thought = tokenizer.special("</think>") if brief else -1
        self.system = (
            "You are a helpful assistant." if "You are a helpful assistant"
            in template else ""
        )
        if "You are Qwen, created by Alibaba Cloud." in template:
            self.system = (
                "You are Qwen, created by Alibaba Cloud. You are a helpful"
                " assistant."
            )

    def chat(
        self,
        tokenizer: Tokenizer,
        roles: List[String],
        contents: List[String],
    ) -> List[Int]:
        var tokens = List[Int]()
        if self.system and (len(roles) == 0 or roles[0] != "system"):
            self.say(tokenizer, "system", self.system, tokens)
        for index in range(len(roles)):
            self.say(tokenizer, roles[index], contents[index], tokens)
        tokens.append(self.start)
        self.splitter.encode(tokenizer, "assistant\n", tokens)
        if self.think >= 0 and self.thought >= 0:
            tokens.append(self.think)
            self.splitter.encode(tokenizer, "\n\n", tokens)
            tokens.append(self.thought)
            self.splitter.encode(tokenizer, "\n\n", tokens)
        return tokens^

    def say(
        self,
        tokenizer: Tokenizer,
        role: String,
        content: String,
        mut tokens: List[Int],
    ):
        tokens.append(self.start)
        self.splitter.encode(
            tokenizer,
            String(role, "\n", content.strip() if self.trims else content),
            tokens,
        )
        tokens.append(self.end)
        self.splitter.encode(tokenizer, "\n", tokens)
