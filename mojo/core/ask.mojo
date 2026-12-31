from .json import (
    CLOSE_LIST,
    CLOSE_MAP,
    OPEN_LIST,
    OPEN_MAP,
    QUOTE,
    Reader,
)


struct Ask(Movable):
    var roles: List[String]
    var contents: List[String]
    var prompt: String
    var stream: Bool
    var usage: Bool
    var limit: Int
    var heat: Float64
    var top_p: Float64
    var top_k: Int
    var seed: Int
    var stops: List[String]

    def __init__(out self):
        self.roles = List[String]()
        self.contents = List[String]()
        self.prompt = String()
        self.stream = False
        self.usage = False
        self.limit = 0
        self.heat = 0.7
        self.top_p = 0.95
        self.top_k = 40
        self.seed = -1
        self.stops = List[String]()

    def read(mut self, body: Span[Byte, _], chat: Bool) raises:
        var reader = Reader(body)
        var asked = False
        if reader.peek() != OPEN_MAP:
            raise Error("the request must be a JSON object")
        var going = reader.open(OPEN_MAP, CLOSE_MAP)
        while going:
            var name = reader.key()
            if chat and name == "messages":
                self.read_messages(reader)
                asked = len(self.roles) > 0
            elif not chat and name == "prompt":
                if reader.peek() != QUOTE:
                    raise Error("prompt must be text")
                self.prompt = reader.string()
                asked = True
            elif name == "stream":
                self.stream = reader.flag(name)
            elif name == "stream_options" and reader.peek() == OPEN_MAP:
                self.read_options(reader)
            elif name == "max_tokens" or name == "max_completion_tokens":
                self.limit = Self.whole(reader, name, self.limit, 1)
            elif name == "temperature":
                self.heat = Self.number(reader, name, self.heat, 0, 2)
            elif name == "top_p":
                self.top_p = Self.number(reader, name, self.top_p, 0, 1)
            elif name == "top_k":
                self.top_k = Self.whole(reader, name, self.top_k, 0)
            elif name == "seed":
                self.seed = Self.whole(reader, name, self.seed, -(1 << 53))
            elif name == "stop":
                self.read_stops(reader)
            else:
                reader.skip()
            going = reader.more(CLOSE_MAP)
        if reader.peek() != -1:
            reader.fail()
        if not asked:
            raise Error(
                "messages must be a list with at least one message" if chat
                else "prompt must be text"
            )

    def read_options(mut self, mut reader: Reader) raises:
        var going = reader.open(OPEN_MAP, CLOSE_MAP)
        while going:
            var name = reader.key()
            if name == "include_usage":
                self.usage = reader.flag(name)
            else:
                reader.skip()
            going = reader.more(CLOSE_MAP)

    def read_messages(mut self, mut reader: Reader) raises:
        if reader.peek() != OPEN_LIST:
            raise Error("messages must be a list with at least one message")
        self.roles.clear()
        self.contents.clear()
        var going = reader.open(OPEN_LIST, CLOSE_LIST)
        while going:
            if reader.peek() != OPEN_MAP:
                raise Error("every message must be a JSON object")
            self.read_message(reader)
            going = reader.more(CLOSE_LIST)

    def read_message(mut self, mut reader: Reader) raises:
        var role = String()
        var content = Optional[String]()
        var going = reader.open(OPEN_MAP, CLOSE_MAP)
        while going:
            var name = reader.key()
            if name == "role" and reader.peek() == QUOTE:
                role = reader.string()
            elif name == "content":
                content = Self.read_content(reader)
            else:
                reader.skip()
            going = reader.more(CLOSE_MAP)
        if role == "developer":
            role = "system"
        if role != "system" and role != "user" and role != "assistant":
            raise Error("every message needs the role system, user or assistant")
        if not content:
            raise Error("every message needs text content")
        self.roles.append(role^)
        self.contents.append(content.value())

    @staticmethod
    def read_content(mut reader: Reader) raises -> String:
        if reader.peek() == QUOTE:
            return reader.string()
        if reader.peek() != OPEN_LIST:
            raise Error("every message needs text content")
        var result = String()
        var going = reader.open(OPEN_LIST, CLOSE_LIST)
        while going:
            var found = False
            if reader.peek() != OPEN_MAP:
                raise Error("only text messages are supported")
            var inside = reader.open(OPEN_MAP, CLOSE_MAP)
            while inside:
                var name = reader.key()
                if name == "text" and reader.peek() == QUOTE:
                    result += reader.string()
                    found = True
                else:
                    reader.skip()
                inside = reader.more(CLOSE_MAP)
            if not found:
                raise Error("only text messages are supported")
            going = reader.more(CLOSE_LIST)
        return result^

    def read_stops(mut self, mut reader: Reader) raises:
        self.stops.clear()
        if reader.word("null"):
            return
        if reader.peek() == QUOTE:
            self.stops.append(reader.string())
        elif reader.peek() == OPEN_LIST:
            var going = reader.open(OPEN_LIST, CLOSE_LIST)
            while going:
                if reader.peek() != QUOTE:
                    raise Error("stop must be up to 4 short texts")
                self.stops.append(reader.string())
                going = reader.more(CLOSE_LIST)
        else:
            raise Error("stop must be up to 4 short texts")
        if len(self.stops) > 4:
            raise Error("stop must be up to 4 short texts")
        for stop in self.stops:
            if not 0 < stop.byte_length() <= 256:
                raise Error("stop must be up to 4 short texts")

    @staticmethod
    def number(
        mut reader: Reader, name: String, normal: Float64, low: Int, high: Int
    ) raises -> Float64:
        if reader.word("null"):
            return normal
        var first = reader.peek()
        if first != 45 and not 48 <= first <= 57:
            raise Error(name, " must be a number from ", low, " to ", high)
        var value = reader.number()
        if not Float64(low) <= value <= Float64(high):
            raise Error(name, " must be a number from ", low, " to ", high)
        return value

    @staticmethod
    def whole(
        mut reader: Reader, name: String, normal: Int, low: Int
    ) raises -> Int:
        var value = Self.number(reader, name, Float64(normal), low, 1 << 53)
        if value != Float64(Int(value)):
            raise Error(name, " must be a whole number")
        return Int(value)
