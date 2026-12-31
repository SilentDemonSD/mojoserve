comptime QUOTE = 34
comptime COMMA = 44
comptime COLON = 58
comptime OPEN_LIST = 91
comptime CLOSE_LIST = 93
comptime OPEN_MAP = 123
comptime CLOSE_MAP = 125
comptime DEEPEST = 64


struct Reader(Movable):
    var text: String
    var place: Int

    def __init__(out self, data: Span[Byte, _]) raises:
        try:
            self.text = String(from_utf8=data)
        except:
            raise Error("the request is not valid UTF-8 text")
        self.place = 0

    @inline(.always)
    def byte(self, place: Int) -> Int:
        if place >= self.text.byte_length():
            return -1
        return Int(self.text.as_bytes()[place])

    def fail(self) raises:
        raise Error("the request is not valid JSON")

    def peek(mut self) -> Int:
        while True:
            var byte = self.byte(self.place)
            if byte != 32 and byte != 10 and byte != 13 and byte != 9:
                return byte
            self.place += 1

    def take(mut self, byte: Int) raises:
        if self.peek() != byte:
            self.fail()
        self.place += 1

    def open(mut self, start: Int, stop: Int) raises -> Bool:
        self.take(start)
        if self.peek() != stop:
            return True
        self.place += 1
        return False

    def more(mut self, stop: Int) raises -> Bool:
        if self.peek() == COMMA:
            self.place += 1
            return True
        self.take(stop)
        return False

    def key(mut self) raises -> String:
        var name = self.string()
        self.take(COLON)
        return name^

    def word(mut self, word: StringSpan) -> Bool:
        _ = self.peek()
        var bytes = word.as_bytes()
        for step in range(len(bytes)):
            if self.byte(self.place + step) != Int(bytes[step]):
                return False
        self.place += len(bytes)
        return True

    def flag(mut self, name: String) raises -> Bool:
        if self.word("true"):
            return True
        if self.word("false") or self.word("null"):
            return False
        raise Error(name, " must be true or false")

    def string(mut self) raises -> String:
        self.take(QUOTE)
        var result = List[Byte]()
        while True:
            var start = self.place
            var byte = self.byte(self.place)
            while byte >= 32 and byte != QUOTE and byte != 92:
                self.place += 1
                byte = self.byte(self.place)
            result.extend(self.text.as_bytes()[start : self.place])
            self.place += 1
            if byte == QUOTE:
                return String(unsafe_from_utf8=Span(result))
            if byte != 92:
                self.fail()
            byte = self.byte(self.place)
            self.place += 1
            if byte == 117:
                result.extend(chr(self.point()).as_bytes())
                continue
            var names = '"\\/bfnrt'.as_bytes()
            var step = 0
            while step < len(names) and Int(names[step]) != byte:
                step += 1
            if step == len(names):
                self.fail()
            result.append('"\\/\b\f\n\r\t'.as_bytes()[step])

    def point(mut self) raises -> Int:
        var high = self.hex()
        if 0xD800 <= high < 0xDC00 and self.byte(self.place) == 92:
            if self.byte(self.place + 1) == 117:
                var before = self.place
                self.place += 2
                var low = self.hex()
                if 0xDC00 <= low < 0xE000:
                    return 0x10000 + ((high - 0xD800) << 10) + low - 0xDC00
                self.place = before
        return 0xFFFD if 0xD800 <= high < 0xE000 else high

    def hex(mut self) raises -> Int:
        var value = 0
        for _ in range(4):
            var byte = self.byte(self.place)
            var digit = byte - 48
            if 97 <= byte | 32 <= 102:
                digit = (byte | 32) - 87
            elif not 48 <= byte <= 57:
                self.fail()
            value = value * 16 + digit
            self.place += 1
        return value

    def digits(mut self) raises:
        if not 48 <= self.byte(self.place) <= 57:
            self.fail()
        while 48 <= self.byte(self.place) <= 57:
            self.place += 1

    def number(mut self) raises -> Float64:
        _ = self.peek()
        var start = self.place
        if self.byte(self.place) == 45:
            self.place += 1
        if self.byte(self.place) == 48:
            self.place += 1
        else:
            self.digits()
        if self.byte(self.place) == 46:
            self.place += 1
            self.digits()
        if self.byte(self.place) | 32 == 101:
            self.place += 1
            if self.byte(self.place) == 43 or self.byte(self.place) == 45:
                self.place += 1
            self.digits()
        return atof(
            StringSpan(
                unsafe_from_utf8=self.text.as_bytes()[start : self.place]
            )
        )

    def skip(mut self, depth: Int = 0) raises:
        if depth > DEEPEST:
            self.fail()
        var byte = self.peek()
        if byte == QUOTE:
            _ = self.string()
        elif byte == OPEN_MAP:
            var going = self.open(OPEN_MAP, CLOSE_MAP)
            while going:
                _ = self.key()
                self.skip(depth + 1)
                going = self.more(CLOSE_MAP)
        elif byte == OPEN_LIST:
            var going = self.open(OPEN_LIST, CLOSE_LIST)
            while going:
                self.skip(depth + 1)
                going = self.more(CLOSE_LIST)
        elif not (self.word("true") or self.word("false") or self.word("null")):
            _ = self.number()

    @staticmethod
    def quote(text: Span[Byte, _], mut target: List[Byte]):
        target.append(QUOTE)
        for byte in text:
            if byte == QUOTE or byte == 92:
                target.append(92)
                target.append(byte)
            elif byte == 10:
                target.extend("\\n".as_bytes())
            elif byte < 32:
                target.extend("\\u00".as_bytes())
                var digits = "0123456789abcdef".as_bytes()
                target.append(digits[Int(byte) >> 4])
                target.append(digits[Int(byte) & 15])
            else:
                target.append(byte)
        target.append(QUOTE)
