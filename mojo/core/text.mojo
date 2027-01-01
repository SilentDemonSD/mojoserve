from std.ffi import external_call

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
    var begin: Int
    var start: Int
    var opening: String
    var known: Bool
    var middle: Int
    var gap: String
    var end: Int
    var tail: String
    var preface: String
    var system: String
    var trims: Bool
    var thinks: Bool
    var think: Int
    var thought: Int

    def __init__(
        out self, tokenizer: Tokenizer, template: String, rules: String
    ) raises:
        self.splitter = Splitter("plain" if tokenizer.plain else rules)
        self.trims = "|trim" in template or "| trim" in template
        self.thinks = "</think>" in template
        var brief = "enable_thinking is true" in template
        self.think = tokenizer.special("<think>") if brief else -1
        self.thought = tokenizer.special("</think>") if brief else -1
        self.preface = String()
        self.system = String()
        self.opening = String()
        self.start = -1
        self.middle = -1
        self.gap = String()
        self.tail = String()
        self.known = True
        self.begin = tokenizer.special("<s>") if tokenizer.plain else -1
        if "<|im_start|>" in template:
            self.start = tokenizer.special("<|im_start|>")
            self.middle = -1
            self.gap = "\n"
            self.end = tokenizer.special("<|im_end|>")
            self.tail = "\n"
            self.system = Self.default_system(template)
        elif "<|start_header_id|>" in template:
            self.begin = tokenizer.special("<|begin_of_text|>")
            self.start = tokenizer.special("<|start_header_id|>")
            self.middle = tokenizer.special("<|end_header_id|>")
            self.gap = "\n\n"
            self.end = tokenizer.special("<|eot_id|>")
            self.tail = ""
            if "Cutting Knowledge Date: December 2023" in template:
                self.preface = String(
                    "Cutting Knowledge Date: December 2023\nToday Date: ",
                    Self.today() if "strftime_now" in template
                    else "26 Jul 2024",
                    "\n\n",
                )
        elif "<|start_of_role|>" in template:
            self.start = tokenizer.special("<|start_of_role|>")
            self.middle = tokenizer.special("<|end_of_role|>")
            self.gap = ""
            self.end = tokenizer.special("<|end_of_text|>")
            self.tail = "\n"
        elif "<|user|>" in template and "eos_token" in template:
            self.start = -1
            self.opening = "<|"
            self.middle = -1
            self.gap = "|>\n"
            self.end = tokenizer.special("</s>")
            self.tail = "\n"
        else:
            self.end = -1
        if "default_system_message = '" in template and not self.system:
            self.system = String(
                template.split("default_system_message = '")[1].split("'")[0]
            )
        if self.start < 0 and not self.opening or self.end < 0:
            self.known = False

    @staticmethod
    def default_system(template: String) -> String:
        var text = template.replace("\\n", "\n")
        for part in text.split("<|im_start|>system\n")[1:]:
            var words = String(part.split("<|im_end|>")[0])
            if "'" not in words and '"' not in words and "{" not in words:
                return words
        return String()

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

    def chat(
        self,
        tokenizer: Tokenizer,
        roles: List[String],
        contents: List[String],
    ) raises -> List[Int]:
        if not self.known:
            raise Error("this model uses a chat format that is not supported")
        var tokens = List[Int]()
        var waiting = String()
        if self.begin >= 0:
            tokens.append(self.begin)
        var given = len(roles) > 0 and roles[0] == "system"
        if not given and (self.system or self.preface):
            self.say(tokenizer, "system", self.preface + self.system, waiting, tokens)
        for index in range(len(roles)):
            var content = String(
                contents[index].strip()
            ) if self.trims else contents[index]
            if self.thinks and roles[index] == "assistant":
                var parts = content.split("</think>")
                if len(parts) > 1:
                    var answer = String(parts[len(parts) - 1].lstrip("\n"))
                    content = answer^
            if index == 0 and given:
                content = String(self.preface, content)
            self.say(tokenizer, roles[index], content, waiting, tokens)
        self.head(tokenizer, "assistant", "", waiting, tokens)
        self.splitter.encode(tokenizer, waiting, tokens)
        if self.think >= 0 and self.thought >= 0:
            tokens.append(self.think)
            self.splitter.encode(tokenizer, "\n\n", tokens)
            tokens.append(self.thought)
            self.splitter.encode(tokenizer, "\n\n", tokens)
        return tokens^

    def head(
        self,
        tokenizer: Tokenizer,
        role: String,
        content: String,
        mut waiting: String,
        mut tokens: List[Int],
    ):
        if self.start >= 0:
            self.mark(tokenizer, self.start, waiting, tokens)
        waiting += self.opening
        waiting += role
        if self.middle >= 0:
            self.mark(tokenizer, self.middle, waiting, tokens)
        waiting += self.gap
        waiting += content

    def mark(
        self,
        tokenizer: Tokenizer,
        token: Int,
        mut waiting: String,
        mut tokens: List[Int],
    ):
        self.splitter.encode(tokenizer, waiting, tokens)
        waiting = String()
        tokens.append(token)

    def say(
        self,
        tokenizer: Tokenizer,
        role: String,
        content: String,
        mut waiting: String,
        mut tokens: List[Int],
    ):
        self.head(tokenizer, role, content, waiting, tokens)
        self.mark(tokenizer, self.end, waiting, tokens)
        waiting += self.tail
