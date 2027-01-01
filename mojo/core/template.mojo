comptime MISSING = 0
comptime NONE = 1
comptime FLAG = 2
comptime NUMBER = 3
comptime TEXT = 4
comptime LIST = 5
comptime MAP = 6
comptime MACRO = 7

comptime PLAIN = 0
comptime OPEN = 1
comptime SHOW = 2
comptime SHUT = 3
comptime NAME = 4
comptime QUOTE = 5
comptime DIGITS = 6
comptime MARK = 7

comptime DEEPEST = 64
comptime LARGEST = 1 << 24


struct Item(Copyable):
    var kind: Int
    var number: Int
    var text: String
    var items: List[Item]
    var names: List[String]

    def __init__(out self, kind: Int = MISSING, number: Int = 0):
        self.kind = kind
        self.number = number
        self.text = String()
        self.items = List[Item]()
        self.names = List[String]()

    def __init__(out self, text: String):
        self.kind = TEXT
        self.number = 0
        self.text = text
        self.items = List[Item]()
        self.names = List[String]()

    def put(mut self, name: String, item: Item):
        for index in range(len(self.names)):
            if self.names[index] == name:
                self.items[index] = item.copy()
                return
        self.names.append(name)
        self.items.append(item.copy())

    def place(self, name: String) -> Int:
        for index in range(len(self.names)):
            if self.names[index] == name:
                return index
        return -1

    def get(self, name: String) -> Item:
        var place = self.place(name)
        return self.items[place].copy() if place >= 0 else Item()

    def truth(self) -> Bool:
        if self.kind == TEXT:
            return self.text.byte_length() > 0
        if self.kind == LIST or self.kind == MAP:
            return len(self.items) > 0
        return self.kind == MACRO or self.number != 0

    def equals(self, other: Item) -> Bool:
        if self.kind in (FLAG, NUMBER) and other.kind in (FLAG, NUMBER):
            return self.number == other.number
        if self.kind != other.kind or len(self.items) != len(other.items):
            return False
        for index in range(len(self.items)):
            if not self.items[index].equals(other.items[index]):
                return False
        return self.text == other.text

    def shown(self) raises -> String:
        if self.kind == TEXT:
            return self.text
        if self.kind == NUMBER:
            return String(self.number)
        if self.kind == FLAG:
            return "True" if self.number else "False"
        if self.kind == NONE:
            return "None"
        if self.kind == MISSING:
            return String()
        raise Error("the chat format prints a list")


@fieldwise_init
struct Word(Copyable):
    var kind: Int
    var text: String


struct Template(Copyable):
    var words: List[Word]
    var at: Int
    var live: Bool
    var leave: Int
    var depth: Int
    var output: String
    var frames: List[Item]
    var today: String

    def __init__(out self, source: String, today: String) raises:
        self.words = List[Word]()
        self.at = 0
        self.live = True
        self.leave = 0
        self.depth = 0
        self.output = String()
        self.frames = List[Item]()
        self.today = today
        self.read(source.replace("\r\n", "\n"))

    def read(mut self, source: String) raises:
        var bytes = source.as_bytes()
        var end = len(bytes)
        if end > 0 and bytes[end - 1] == 10:
            end -= 1
        var place = 0
        var tight = False
        var trims = False
        while place < end:
            var start = place
            while place + 1 < end and not (
                bytes[place] == 123 and Int(bytes[place + 1]) in (123, 37, 35)
            ):
                place += 1
            if place + 1 >= end:
                place = end
            var last = place
            var kind = bytes[place + 1] if place < end else Byte(0)
            var sign = bytes[place + 2] if place + 2 < end else Byte(0)
            if place < end and sign == 45:
                while last > start and Self.blank(bytes[last - 1]):
                    last -= 1
            elif place < end and kind != 123 and sign != 43:
                var line = last
                while line > start and Int(bytes[line - 1]) in (32, 9):
                    line -= 1
                if line == 0 or (line > start and bytes[line - 1] == 10):
                    last = line
            if tight:
                while start < last and Self.blank(bytes[start]):
                    start += 1
            elif trims and start < last and bytes[start] == 10:
                start += 1
            if start < last:
                self.words.append(
                    Word(PLAIN, String(source[byte=start:last]))
                )
            if place >= end:
                return
            place += 3 if sign == 45 or sign == 43 else 2
            if kind == 35:
                var close = source.find("#}", place)
                if not close:
                    raise Error("the chat format has an open comment")
                tight = bytes[close.value() - 1] == 45
                trims = True
                place = close.value() + 2
                continue
            self.words.append(Word(OPEN if kind == 37 else SHOW, ""))
            place = self.read_words(source, place, end)
            tight = bytes[place - 3] == 45
            trims = kind == 37

    @staticmethod
    def blank(letter: Byte) -> Bool:
        return letter == 32 or 9 <= letter <= 13

    def read_words(
        mut self, source: String, first: Int, end: Int
    ) raises -> Int:
        var bytes = source.as_bytes()
        var place = first
        while place < end:
            var letter = bytes[place]
            if Self.blank(letter):
                place += 1
                continue
            var start = place
            if letter == 39 or letter == 34:
                var text = List[Byte]()
                place += 1
                while place < end and bytes[place] != letter:
                    if bytes[place] == 92 and place + 1 < end:
                        place += 1
                        var next = bytes[place]
                        text.append(
                            10 if next == 110 else (
                                9 if next == 116 else (
                                    13 if next == 114 else next
                                )
                            )
                        )
                    else:
                        text.append(bytes[place])
                    place += 1
                place += 1
                self.words.append(
                    Word(QUOTE, String(from_utf8_lossy=Span(text)))
                )
                continue
            while place < end and Self.lettered(bytes[place]):
                place += 1
            if place > start:
                self.words.append(
                    Word(
                        DIGITS if 48 <= letter <= 57 else NAME,
                        String(source[byte=start:place]),
                    )
                )
                continue
            var pair = String(source[byte = place : min(place + 2, end)]) if (
                letter < 128 and place + 1 < end and bytes[place + 1] < 128
            ) else String()
            if place + 2 < end and letter == 45 and bytes[place + 2] == 125 and (
                Int(bytes[place + 1]) in (37, 125)
            ):
                self.words.append(Word(SHUT, ""))
                return place + 3
            if pair == "%}" or (pair == "}}" and not self.opened()):
                self.words.append(Word(SHUT, ""))
                return place + 2
            if letter >= 128:
                raise Error("the chat format has an unknown sign")
            if pair not in ("==", "!=", "<=", ">=", "//", "**"):
                pair = String(source[byte = place : place + 1])
            place += pair.byte_length()
            self.words.append(Word(MARK, pair))
        raise Error("the chat format ends in the middle of a step")

    def opened(self) -> Bool:
        var depth = 0
        for index in reversed(range(len(self.words))):
            ref word = self.words[index]
            if word.kind == OPEN or word.kind == SHOW:
                return depth > 0
            if word.kind == MARK:
                depth += Int(word.text == "{") - Int(word.text == "}")
        return False

    @staticmethod
    def lettered(letter: Byte) -> Bool:
        return (
            48 <= letter <= 57 or 65 <= letter <= 90 or 97 <= letter <= 122
            or letter == 95
        )

    def render(mut self, world: Item) raises -> String:
        self.at = 0
        self.live = True
        self.leave = 0
        self.depth = 0
        self.output = String()
        self.frames = [world.copy()]
        self.run()
        if self.at < len(self.words):
            raise Error("the chat format closes a block it never opened")
        return self.output

    def fail(self, reason: String) raises:
        if self.live:
            raise Error("the chat format of this model ", reason)

    def sees(self, text: String, kind: Int = MARK) -> Bool:
        return (
            self.at < len(self.words) and self.words[self.at].kind == kind
            and self.words[self.at].text == text
        )

    def skips(mut self, text: String, kind: Int = MARK) -> Bool:
        if self.sees(text, kind):
            self.at += 1
            return True
        return False

    def expect(mut self, text: String, kind: Int = MARK) raises:
        if not self.skips(text, kind):
            raise Error("the chat format of this model misses ", text or "an end")

    def name(mut self) raises -> String:
        if self.at >= len(self.words) or self.words[self.at].kind != NAME:
            raise Error("the chat format of this model misses a name")
        self.at += 1
        return self.words[self.at - 1].text

    def ends(self, place: Int) -> Bool:
        if (
            place + 1 >= len(self.words) or self.words[place].kind != OPEN
            or self.words[place + 1].kind != NAME
        ):
            return False
        ref word = self.words[place + 1].text
        return word in ("elif", "else") or (
            word.startswith("end") and word != "endgeneration"
        )

    def seek(self, start: Int) -> Int:
        var depth = 0
        for place in range(start, len(self.words) - 1):
            if self.words[place].kind != OPEN:
                continue
            if self.ends(place):
                if depth == 0:
                    return place
                depth -= Int(self.words[place + 1].text.startswith("end"))
                continue
            ref word = self.words[place + 1].text
            depth += Int(
                word in ("if", "for", "macro")
                or (word == "set" and self.words[place + 3].kind == SHUT)
            )
        return len(self.words)

    def run(mut self) raises:
        self.depth += 1
        if self.depth > DEEPEST:
            raise Error("the chat format of this model never ends")
        while self.at < len(self.words) and not self.ends(self.at):
            ref word = self.words[self.at]
            self.at += 1
            if word.kind == PLAIN:
                self.output += word.text
            elif word.kind == SHOW:
                self.output += self.whole().shown()
                self.expect("", SHUT)
            else:
                self.act()
            if self.output.byte_length() > LARGEST:
                raise Error("the chat format of this model never ends")
            if self.leave:
                break
        self.depth -= 1

    def act(mut self) raises:
        var verb = self.name()
        if verb == "if":
            self.branch()
        elif verb == "for":
            self.loop()
        elif verb == "set":
            self.assign()
        elif verb == "macro":
            self.define()
        elif verb == "break" or verb == "continue":
            self.leave = 1 if verb == "break" else 2
        elif verb == "generation" or verb == "endgeneration":
            self.expect("", SHUT)
        else:
            raise Error("the chat format uses an unknown step: ", verb)

    def branch(mut self) raises:
        var done = False
        var right = self.whole().truth()
        while True:
            self.expect("", SHUT)
            if right and not done:
                done = True
                self.run()
                if self.leave:
                    return
            else:
                self.at = self.seek(self.at)
            self.at += 1
            var word = self.name()
            if word == "endif":
                self.expect("", SHUT)
                return
            right = True
            if word == "elif":
                self.live = not done
                right = self.whole().truth()
                self.live = True

    def loop(mut self) raises:
        var names: List[String] = [self.name()]
        while self.skips(","):
            names.append(self.name())
        self.expect("in", NAME)
        var source = self.either()
        var found = List[Item]()
        if source.kind == MAP:
            for name in source.names:
                found.append(Item(name))
        else:
            found = source.items.copy()
        self.frames.append(Item(MAP))
        var frame = len(self.frames) - 1
        if self.skips("if", NAME):
            var test = self.at
            var kept = List[Item]()
            for item in found:
                self.at = test
                self.bind(frame, names, item)
                if self.whole().truth():
                    kept.append(item.copy())
            if not found:
                self.live = False
                _ = self.whole()
                self.live = True
            found = kept^
        self.expect("", SHUT)
        var body = self.at
        for index in range(len(found)):
            self.at = body
            self.frames[frame] = Item(MAP)
            self.bind(frame, names, found[index])
            var state = Item(MAP)
            state.put("index", Item(NUMBER, index + 1))
            state.put("index0", Item(NUMBER, index))
            state.put("first", Item(FLAG, Int(index == 0)))
            state.put("last", Item(FLAG, Int(index + 1 == len(found))))
            state.put("length", Item(NUMBER, len(found)))
            state.put("revindex0", Item(NUMBER, len(found) - index - 1))
            state.put("revindex", Item(NUMBER, len(found) - index))
            if index > 0:
                state.put("previtem", found[index - 1])
            if index + 1 < len(found):
                state.put("nextitem", found[index + 1])
            self.frames[frame].put("loop", state)
            var depth = self.depth
            self.run()
            self.depth = depth
            var left = self.leave
            self.leave = 0
            if left == 1:
                break
        _ = self.frames.pop()
        self.at = self.seek(body) + 1
        if self.name() == "else":
            self.expect("", SHUT)
            if found:
                self.at = self.seek(self.at)
            else:
                self.run()
                if self.leave:
                    return
            self.at += 2
        self.expect("", SHUT)

    def bind(mut self, frame: Int, names: List[String], item: Item) raises:
        if len(names) == 1:
            self.frames[frame].put(names[0], item)
            return
        if len(item.items) != len(names):
            raise Error("the chat format splits a list into wrong parts")
        for index in range(len(names)):
            self.frames[frame].put(names[index], item.items[index])

    def assign(mut self) raises:
        var name = self.name()
        var field = self.name() if self.skips(".") else String()
        var item: Item
        if self.skips("="):
            item = self.whole()
            if self.sees(","):
                raise Error("the chat format uses an unknown step: set a, b")
            self.expect("", SHUT)
        else:
            self.expect("", SHUT)
            item = self.capture()
            self.at += 2
            self.expect("", SHUT)
        if not field:
            self.frames[len(self.frames) - 1].put(name, item)
            return
        for index in reversed(range(len(self.frames))):
            var place = self.frames[index].place(name)
            if place >= 0:
                self.frames[index].items[place].put(field, item)
                return
        raise Error("the chat format of this model misses ", name)

    def capture(mut self) raises -> Item:
        var before = self.output
        self.output = String()
        self.run()
        var text = self.output
        self.output = before
        return Item(text)

    def define(mut self) raises:
        var name = self.name()
        var macro = Item(MACRO)
        self.expect("(")
        while not self.skips(")"):
            macro.names.append(self.name())
            macro.items.append(
                self.whole() if self.skips("=") else Item()
            )
            _ = self.skips(",")
        self.expect("", SHUT)
        macro.number = self.at
        self.frames[len(self.frames) - 1].put(name, macro)
        self.at = self.seek(self.at) + 2
        self.expect("", SHUT)

    def call(mut self, macro: Item, given: Item) raises -> Item:
        var frame = Item(MAP)
        for index in range(len(macro.names)):
            frame.put(macro.names[index], macro.items[index])
        for index in range(len(given.items)):
            if given.names[index]:
                frame.put(given.names[index], given.items[index])
            elif index < len(macro.names):
                frame.put(macro.names[index], given.items[index])
        var back = self.at
        self.at = macro.number
        self.frames.append(frame^)
        var result = self.capture()
        _ = self.frames.pop()
        self.at = back
        return result^

    def whole(mut self) raises -> Item:
        var start = self.at
        var depth = 0
        var choice = False
        for place in range(start, len(self.words)):
            ref word = self.words[place]
            if word.kind == SHUT:
                break
            if word.kind == MARK:
                if word.text in ("(", "[", "{"):
                    depth += 1
                elif word.text in (")", "]", "}"):
                    depth -= 1
                elif depth == 0 and word.text == ",":
                    break
            if depth < 0:
                break
            choice |= depth == 0 and word.kind == NAME and word.text == "if"
        if not choice:
            return self.either()
        var live = self.live
        self.live = False
        _ = self.either()
        self.live = live
        self.expect("if", NAME)
        var right = self.either().truth()
        var end = self.at
        var item = Item()
        if right and live:
            self.at = start
            item = self.either()
            self.at = end
        if self.skips("else", NAME):
            self.live = live and not right
            var other = self.whole()
            self.live = live
            if not right:
                item = other^
        return item^

    def either(mut self) raises -> Item:
        var left = self.both()
        while self.skips("or", NAME):
            var live = self.live
            var done = left.truth()
            self.live = live and not done
            var right = self.both()
            self.live = live
            if not done:
                left = right^
        return left^

    def both(mut self) raises -> Item:
        var left = self.negate()
        while self.skips("and", NAME):
            var live = self.live
            var going = left.truth()
            self.live = live and going
            var right = self.negate()
            self.live = live
            if going:
                left = right^
        return left^

    def negate(mut self) raises -> Item:
        if self.skips("not", NAME):
            return Item(FLAG, Int(not self.negate().truth()))
        var left = self.sum()
        while True:
            var sign = self.words[self.at].text if self.at < len(
                self.words
            ) and self.words[self.at].kind in (MARK, NAME) else String()
            var flips = False
            if sign == "not" and self.words[self.at + 1].text == "in":
                flips = True
                sign = "in"
                self.at += 1
            if sign not in ("==", "!=", "<", ">", "<=", ">=", "in"):
                return left^
            self.at += 1
            var right = self.sum()
            var result: Bool
            if sign == "==":
                result = left.equals(right)
            elif sign == "!=":
                result = not left.equals(right)
            elif sign == "in":
                result = self.holds(right, left) != flips
            else:
                if left.kind not in (FLAG, NUMBER) or right.kind not in (
                    FLAG, NUMBER
                ):
                    self.fail("compares things that are not numbers")
                result = (
                    left.number < right.number if sign == "<" else (
                        left.number > right.number if sign == ">" else (
                            left.number <= right.number if sign == "<="
                            else left.number >= right.number
                        )
                    )
                )
            left = Item(FLAG, Int(result))

    def holds(self, whole: Item, part: Item) raises -> Bool:
        if whole.kind == TEXT and part.kind == TEXT:
            return part.text in whole.text
        if whole.kind == MAP:
            return part.kind == TEXT and whole.place(part.text) >= 0
        for item in whole.items:
            if item.equals(part):
                return True
        if whole.kind != LIST and whole.kind != MISSING:
            self.fail("searches in something that is not a list")
        return False

    def sum(mut self) raises -> Item:
        var left = self.glue()
        while self.sees("+") or self.sees("-"):
            var adds = self.sees("+")
            self.at += 1
            var right = self.glue()
            if not self.live:
                continue
            if left.kind == TEXT and right.kind == TEXT and adds:
                left.text += right.text
            elif left.kind == LIST and right.kind == LIST and adds:
                for item in right.items:
                    left.items.append(item.copy())
            elif left.kind == NUMBER and right.kind == NUMBER:
                left.number += right.number if adds else -right.number
            else:
                self.fail("adds things that do not fit")
        return left^

    def glue(mut self) raises -> Item:
        var left = self.product()
        while self.skips("~"):
            var right = self.product()
            if self.live:
                left = Item(left.shown() + right.shown())
        return left^

    def product(mut self) raises -> Item:
        var left = self.signed()
        while True:
            var sign = self.words[self.at].text if self.at < len(
                self.words
            ) and self.words[self.at].kind == MARK else String()
            if sign not in ("*", "//", "%"):
                return left^
            self.at += 1
            var right = self.signed()
            if not self.live:
                continue
            if left.kind != NUMBER or right.kind != NUMBER or (
                right.number == 0 and sign != "*"
            ):
                self.fail("multiplies things that do not fit")
            left.number = (
                left.number * right.number if sign == "*" else (
                    left.number // right.number if sign == "//"
                    else left.number % right.number
                )
            )

    def signed(mut self) raises -> Item:
        if self.skips("-"):
            return Item(NUMBER, -self.signed().number)
        var item = self.single()
        while self.at < len(self.words):
            if self.skips("."):
                var name = self.name()
                if self.skips("("):
                    item = self.method(item, name, self.arguments())
                else:
                    item = item.get(name)
            elif self.skips("["):
                item = self.pick(item)
            elif self.skips("|"):
                var name = self.name()
                var given = self.arguments() if self.skips("(") else Item(LIST)
                item = self.filter(item, name, given)
            elif self.skips("is", NAME):
                var flips = self.skips("not", NAME)
                item = Item(FLAG, Int(self.test(item) != flips))
            else:
                break
        return item^

    def single(mut self) raises -> Item:
        if self.at >= len(self.words):
            raise Error("the chat format of this model misses a value")
        var word = self.words[self.at].copy()
        self.at += 1
        if word.kind == QUOTE:
            while (
                self.at < len(self.words) and self.words[self.at].kind == QUOTE
            ):
                word.text += self.words[self.at].text
                self.at += 1
            return Item(word.text)
        if word.kind == DIGITS:
            return Item(NUMBER, Int(word.text))
        if word.kind == NAME:
            return self.named(word.text)
        if word.text == "(":
            var item = self.whole()
            if self.sees(","):
                var items = Item(LIST)
                items.items.append(item^)
                while self.skips(",") and not self.sees(")"):
                    items.items.append(self.whole())
                item = items^
            self.expect(")")
            return item^
        if word.text == "[":
            var items = Item(LIST)
            while not self.skips("]"):
                items.items.append(self.whole())
                if not self.sees("]"):
                    self.expect(",")
            return items^
        if word.text == "{":
            var items = Item(MAP)
            while not self.skips("}"):
                var name = self.whole().text
                self.expect(":")
                items.put(name, self.whole())
                if not self.sees("}"):
                    self.expect(",")
            return items^
        raise Error("the chat format of this model misses a value")

    def named(mut self, name: String) raises -> Item:
        if name in ("true", "True", "false", "False"):
            return Item(FLAG, Int(name in ("true", "True")))
        if name in ("none", "None"):
            return Item(NONE)
        var item = Item()
        for index in reversed(range(len(self.frames))):
            var place = self.frames[index].place(name)
            if place >= 0:
                item = self.frames[index].items[place].copy()
                break
        if not self.skips("("):
            var built_in = name in (
                "strftime_now", "raise_exception", "namespace", "range"
            )
            return Item(MACRO) if item.kind == MISSING and built_in else item^
        var given = self.arguments()
        if not self.live:
            return Item()
        if item.kind == MACRO:
            return self.call(item, given)
        if name == "namespace" or name == "dict":
            given.kind = MAP
            return given^
        if name == "raise_exception":
            raise Error(
                given.items[0].text if given.items else String("wrong messages")
            )
        if name == "strftime_now":
            return Item(self.today)
        if name == "range" and len(given.items) > 0:
            var first = given.items[0].number if len(given.items) > 1 else 0
            var last = given.items[min(1, len(given.items) - 1)].number
            var step = given.items[2].number if len(given.items) > 2 else 1
            if step == 0 or abs(last - first) > LARGEST:
                self.fail("counts without an end")
            var items = Item(LIST)
            for number in range(first, last, step):
                items.items.append(Item(NUMBER, number))
            return items^
        raise Error("the chat format uses an unknown step: ", name)

    def arguments(mut self) raises -> Item:
        var given = Item(LIST)
        while not self.skips(")"):
            var name = String()
            if (
                self.at + 1 < len(self.words)
                and self.words[self.at].kind == NAME
                and self.words[self.at + 1].kind == MARK
                and self.words[self.at + 1].text == "="
            ):
                name = self.name()
                self.at += 1
            given.items.append(self.whole())
            given.names.append(name)
            if not self.sees(")"):
                self.expect(",")
        return given^

    @staticmethod
    def letters(text: String) -> List[Item]:
        var items = List[Item]()
        for letter in text.codepoint_slices():
            items.append(Item(String(letter)))
        return items^

    def pick(mut self, item: Item) raises -> Item:
        var bounds = List[Item]()
        while not self.skips("]"):
            if self.skips(":"):
                while len(bounds) % 2 == 0:
                    bounds.append(Item())
                bounds.append(Item(NONE))
            else:
                bounds.append(self.whole())
        if not self.live:
            return Item()
        if len(bounds) == 1:
            if item.kind == MAP:
                return item.get(bounds[0].text)
            var items = Self.letters(
                item.text
            ) if item.kind == TEXT else item.items.copy()
            var place = bounds[0].number
            if place < 0:
                place += len(items)
            if bounds[0].kind != NUMBER or not 0 <= place < len(items):
                return Item()
            return items[place].copy()
        while len(bounds) < 5:
            bounds.append(Item())
        var items = Self.letters(
            item.text
        ) if item.kind == TEXT else item.items.copy()
        var size = len(items)
        var step = bounds[4].number if bounds[4].kind == NUMBER else 1
        if step == 0:
            self.fail("cuts a list in steps of zero")
        var first = 0 if step > 0 else size - 1
        var last = size if step > 0 else -1
        if bounds[0].kind == NUMBER:
            first = Self.clamp(bounds[0].number, size, step)
        if bounds[2].kind == NUMBER:
            last = Self.clamp(bounds[2].number, size, step)
        var result = Item(item.kind)
        for place in range(first, last, step):
            if item.kind == TEXT:
                result.text += items[place].text
            else:
                result.items.append(items[place].copy())
        return result^

    @staticmethod
    def clamp(place: Int, size: Int, step: Int) -> Int:
        var real = place + size if place < 0 else place
        return max(-1 if step < 0 else 0, min(real, size - Int(step < 0)))

    def test(mut self, item: Item) raises -> Bool:
        var name = self.name()
        if name in ("equalto", "eq", "sameas", "in"):
            var other: Item
            if self.skips("("):
                other = self.whole()
                self.expect(")")
            else:
                other = self.single()
            return (
                self.holds(other, item) if name == "in" else item.equals(other)
            )
        if name == "defined":
            return item.kind != MISSING
        if name == "undefined":
            return item.kind == MISSING
        if name == "none":
            return item.kind == NONE
        if name == "string":
            return item.kind == TEXT
        if name == "mapping":
            return item.kind == MAP
        if name == "number":
            return item.kind in (NUMBER, FLAG)
        if name == "integer":
            return item.kind == NUMBER
        if name == "boolean":
            return item.kind == FLAG
        if name == "iterable" or name == "sequence":
            return item.kind in (TEXT, LIST, MAP) or (
                item.kind == MISSING and name == "iterable"
            )
        if name == "true" or name == "false":
            return item.kind == FLAG and item.number == Int(name == "true")
        if name == "odd" or name == "even":
            return item.number % 2 == Int(name == "odd")
        self.fail("uses an unknown test: " + name)
        return False

    def method(
        mut self, item: Item, name: String, given: Item
    ) raises -> Item:
        if not self.live:
            return Item()
        if item.kind == MAP:
            var own = item.get(name)
            if own.kind == MACRO:
                return self.call(own, given)
            if name == "get" and given.items:
                var found = item.get(given.items[0].text)
                if found.kind == MISSING:
                    return given.items[1].copy() if len(
                        given.items
                    ) > 1 else Item(NONE)
                return found^
        elif item.kind == TEXT:
            if name == "strip" or name == "lstrip" or name == "rstrip":
                return Item(
                    Self.strip(
                        item.text,
                        given.items[0].text if given.items else String(),
                        name != "rstrip", name != "lstrip",
                    )
                )
            if name == "startswith" and given.items:
                return Item(
                    FLAG, Int(item.text.startswith(given.items[0].text))
                )
            if name == "endswith" and given.items:
                return Item(FLAG, Int(item.text.endswith(given.items[0].text)))
            if name == "split":
                return Self.split(item.text, given)
        return self.filter(item, name, given)

    @staticmethod
    def split(text: String, given: Item) -> Item:
        var items = Item(LIST)
        if not given.items or given.items[0].kind != TEXT:
            for part in text.split():
                items.items.append(Item(String(part)))
            return items^
        var most = given.items[1].number if len(given.items) > 1 else -1
        ref gap = given.items[0].text
        var start = 0
        while most != 0:
            var found = text.find(gap, start)
            if not found:
                break
            items.items.append(Item(String(text[byte=start:found.value()])))
            start = found.value() + gap.byte_length()
            most -= 1
        items.items.append(Item(String(text[byte=start:])))
        return items^

    @staticmethod
    def strip(text: String, letters: String, left: Bool, right: Bool) -> String:
        var bytes = text.as_bytes()
        var signs = letters.as_bytes()
        var first = 0
        var last = len(bytes)
        while left and first < last and Self.among(bytes[first], signs):
            first += 1
        while right and last > first and Self.among(bytes[last - 1], signs):
            last -= 1
        return String(text[byte=first:last])

    @staticmethod
    def among(letter: Byte, signs: Span[Byte, _]) -> Bool:
        if len(signs) == 0:
            return Self.blank(letter)
        for sign in signs:
            if sign == letter:
                return True
        return False

    def filter(self, item: Item, name: String, given: Item) raises -> Item:
        if not self.live:
            return Item()
        if name == "trim":
            return Item(
                Self.strip(
                    item.shown(),
                    given.items[0].text if given.items else String(), True, True,
                )
            )
        if name == "safe" or name == "string":
            return Item(item.shown())
        if name == "length" or name == "count":
            return Item(
                NUMBER,
                len(Self.letters(item.text)) if item.kind == TEXT
                else len(item.items),
            )
        if name == "default" or name == "d":
            var empty = item.kind == MISSING or (
                len(given.items) > 1 and given.items[1].truth()
                and not item.truth()
            )
            return given.items[0].copy() if empty and given.items else (
                item.copy()
            )
        if name == "replace" and len(given.items) == 2:
            return Item(
                item.shown().replace(given.items[0].text, given.items[1].text)
            )
        if name == "upper":
            return Item(item.shown().upper())
        if name == "lower":
            return Item(item.shown().lower())
        if name == "capitalize" or name == "title":
            var letters = Self.letters(item.shown().lower())
            var text = String()
            var starts = True
            for letter in letters:
                text += letter.text.upper() if starts else letter.text
                starts = name == "title" and letter.text == " "
            return Item(text)
        if name == "first" or name == "last":
            var items = Self.letters(
                item.text
            ) if item.kind == TEXT else item.items.copy()
            if not items:
                return Item()
            return items[0 if name == "first" else len(items) - 1].copy()
        if name == "join":
            var text = String()
            for index in range(len(item.items)):
                if index > 0 and given.items:
                    text += given.items[0].text
                text += item.items[index].shown()
            return Item(text)
        if name == "list" and item.kind != MAP:
            var items = Item(LIST)
            items.items = Self.letters(
                item.text
            ) if item.kind == TEXT else item.items.copy()
            return items^
        if name == "int":
            return Item(
                NUMBER, Int(item.text) if item.kind == TEXT else item.number
            )
        if item.kind == MAP and name in ("items", "keys", "values", "list"):
            var items = Item(LIST)
            for index in range(len(item.names)):
                var pair = Item(LIST)
                pair.items.append(Item(item.names[index]))
                pair.items.append(item.items[index].copy())
                if name == "items":
                    items.items.append(pair^)
                else:
                    items.items.append(
                        pair.items[1 if name == "values" else 0].copy()
                    )
            return items^
        raise Error("the chat format uses an unknown step: ", name)
