from std.ffi import external_call

from .ask import Ask
from .engine import FULL, RUNNING, STOPPED, Engine, Event, Request
from .json import Reader
from .memory import Region, at
from .text import Codec

comptime READING = 0
comptime WAITING = 1
comptime ANSWERING = 2
comptime LARGEST_HEAD = 16 << 10
comptime LARGEST_BODY = 4 << 20
comptime LARGEST_TOKEN = 256
comptime MOST_CONNECTIONS = 1024
comptime MOST_WAITING = 256
comptime QUIET_SECONDS = 75
comptime CHUNK = 64 << 10
comptime CAN_READ = 1
comptime CAN_WRITE = 2
comptime GONE = 4
comptime JSON = "application/json"


def random_number() -> UInt64:
    return external_call["mojoserve_random", UInt64]()


def now() -> Int:
    return external_call["mojoserve_date", Int]()


def clock() -> Int:
    return external_call["mojoserve_clock", Int]()


struct Connection(Movable):
    var socket: Int32
    var inbox: List[Byte]
    var outbox: List[Byte]
    var sent: Int
    var state: Int
    var closing: Bool
    var modern: Bool
    var touched: Int
    var chat: Bool
    var ask: Ask
    var number: Int
    var prompt: List[Int]
    var held: List[Byte]
    var answer: List[Byte]
    var made: Int
    var asked: Int
    var first: Bool
    var cached: Int
    var started: Int
    var spoke: Int

    def __init__(out self, socket: Int32):
        self.socket = socket
        self.inbox = List[Byte]()
        self.outbox = List[Byte]()
        self.sent = 0
        self.state = READING
        self.closing = False
        self.modern = True
        self.touched = now()
        self.chat = True
        self.ask = Ask()
        self.number = 0
        self.prompt = List[Int]()
        self.held = List[Byte]()
        self.answer = List[Byte]()
        self.made = 0
        self.asked = 0
        self.first = True
        self.cached = 0
        self.started = 0
        self.spoke = 0

    def put(mut self, text: StringSpan):
        self.outbox.extend(text.as_bytes())

    def respond(
        mut self, status: String, kind: StringSpan, body: Span[Byte, _]
    ):
        self.put(
            String(
                "HTTP/1.1 ", status, "\r\nContent-Type: ", kind,
                "\r\nContent-Length: ", len(body),
                "\r\nConnection: close" if self.closing else "", "\r\n\r\n",
            )
        )
        self.outbox.extend(body)
        self.state = READING

    def refuse(mut self, status: String, message: String):
        var body = List[Byte]()
        body.extend('{"error": {"message": '.as_bytes())
        Reader.quote(message.as_bytes(), body)
        body.extend(', "type": "'.as_bytes())
        body.extend(
            "server_error"
            .as_bytes() if status.startswith("5") else "invalid_request_error"
            .as_bytes()
        )
        body.extend('"}}'.as_bytes())
        self.respond(status, JSON, Span(body))

    def event(mut self, data: Span[Byte, _]):
        if self.modern:
            self.put(String(hex(len(data) + 8)[byte=2:], "\r\n"))
        self.put("data: ")
        self.outbox.extend(data)
        self.put("\n\n")
        if self.modern:
            self.put("\r\n")


struct Server(Movable):
    var engine: Engine
    var codec: Codec
    var name: String
    var page: Int
    var page_size: Int
    var listener: Int32
    var connections: List[Connection]
    var buffer: Region
    var waiting: Int
    var numbers: Int
    var nap: Int
    var active: Int

    def __init__(
        out self,
        var engine: Engine,
        var codec: Codec,
        name: String,
        page: Int,
        page_size: Int,
        listener: Int32,
        nap: Int,
    ) raises:
        self.engine = engine^
        self.codec = codec^
        self.name = name
        self.page = page
        self.page_size = page_size
        self.listener = listener
        self.connections = List[Connection]()
        self.buffer = Region(CHUNK)
        self.waiting = 0
        self.numbers = 0
        self.nap = nap * 1_000_000
        self.active = clock()

    def run(mut self) raises:
        var events = List[Event]()
        while True:
            self.admit()
            self.engine.start()
            var busy = len(self.engine.flights) > 0
            if busy:
                self.active = clock()
            elif self.nap > 0 and clock() - self.active >= self.nap:
                self.engine.rest()
            for event in events:
                self.deliver(event)
            events.clear()
            self.exchange(busy)
            if busy:
                events = self.engine.finish()

    def exchange(mut self, busy: Bool):
        var sockets = List[Int32](capacity=len(self.connections) + 1)
        var states = List[Int32](capacity=len(self.connections) + 1)
        for index in range(len(self.connections)):
            ref connection = self.connections[index]
            var wishes = 0
            if connection.state == READING and not connection.closing:
                wishes |= CAN_READ
            if len(connection.outbox) > connection.sent:
                wishes |= CAN_WRITE
            sockets.append(connection.socket)
            states.append(Int32(wishes))
        var room = len(self.connections) < MOST_CONNECTIONS
        sockets.append(self.listener)
        states.append(Int32(CAN_READ if room else 0))
        var patience = 1000 if len(self.connections) > 0 else -1
        if busy:
            patience = 0
        elif self.nap > 0 and self.engine.awake:
            var left = (self.active + self.nap - clock()) // 1000 + 1
            left = min(max(left, 0), 1_000_000)
            patience = left if patience < 0 else min(patience, left)
        _ = external_call["mojoserve_poll", Int32](
            sockets.unsafe_ptr(),
            states.unsafe_ptr(),
            Int(len(sockets)),
            Int32(patience),
        )
        var time = now()
        for index in reversed(range(len(self.connections))):
            if not self.serve(index, Int(states[index]), time):
                self.drop(index)
        if Int(states[len(states) - 1]) & CAN_READ:
            self.welcome()

    def welcome(mut self):
        while len(self.connections) < MOST_CONNECTIONS:
            var socket = external_call["mojoserve_accept", Int32](
                self.listener
            )
            if socket < 0:
                return
            self.connections.append(Connection(socket))

    def serve(mut self, index: Int, happened: Int, time: Int) -> Bool:
        ref connection = self.connections[index]
        if happened & CAN_READ:
            while True:
                var count = external_call["mojoserve_receive", Int](
                    connection.socket, self.buffer.address, Int(CHUNK)
                )
                if count < 0:
                    return False
                if count == 0:
                    break
                connection.touched = time
                connection.inbox.extend(
                    Span(unsafe_ptr=at[Byte](self.buffer.address), length=count)
                )
                if len(connection.inbox) > LARGEST_BODY + LARGEST_HEAD:
                    break
        elif happened & GONE:
            return False
        if (
            connection.state == READING
            and not connection.closing
            and len(connection.inbox) > 0
        ):
            self.understand(index)
        return self.send(index, time)

    def send(mut self, index: Int, time: Int) -> Bool:
        ref connection = self.connections[index]
        while connection.sent < len(connection.outbox):
            var count = external_call["mojoserve_send", Int](
                connection.socket,
                Int(connection.outbox.unsafe_ptr()) + connection.sent,
                Int(len(connection.outbox) - connection.sent),
            )
            if count < 0:
                return False
            if count == 0:
                break
            connection.sent += count
            connection.touched = time
        if connection.sent == len(connection.outbox):
            connection.outbox.clear()
            connection.sent = 0
            if connection.closing and connection.state == READING:
                return False
        return (
            connection.state != READING
            and connection.sent == 0
            or time - connection.touched < QUIET_SECONDS
        )

    def drop(mut self, index: Int):
        ref connection = self.connections[index]
        if connection.state == ANSWERING:
            self.engine.cancel(connection.number)
        elif connection.state == WAITING:
            self.waiting -= 1
        external_call["mojoserve_close", NoneType](connection.socket)
        _ = self.connections.pop(index)

    def understand(mut self, index: Int):
        ref connection = self.connections[index]
        var end = Self.find_end(connection.inbox)
        if end < 0:
            if len(connection.inbox) > LARGEST_HEAD:
                connection.closing = True
                connection.refuse("431 Headers Too Large", "too many headers")
            return
        var head = String(from_utf8_lossy=Span(connection.inbox)[:end])
        var lines = head.split("\r\n")
        var words = lines[0].split(" ")
        if len(words) != 3 or not words[2].startswith("HTTP/1."):
            connection.closing = True
            connection.refuse("400 Bad Request", "this is not an HTTP request")
            return
        connection.modern = words[2] != "HTTP/1.0"
        var closing = not connection.modern
        var length = 0
        var known = True
        var patient = False
        for step in range(1, len(lines)):
            var colon = lines[step].find(":")
            if not colon:
                continue
            var name = String(lines[step][byte = : colon.value()]).lower()
            var value = String(
                lines[step][byte = colon.value() + 1 :].strip()
            ).lower()
            if name == "content-length":
                try:
                    length = Int(value)
                except:
                    known = False
                if length < 0:
                    known = False
            elif name == "transfer-encoding":
                known = False
            elif name == "connection" and value == "close":
                closing = True
            elif name == "expect":
                patient = True
        if not known or length > LARGEST_BODY:
            connection.closing = True
            if known:
                connection.refuse(
                    "413 Content Too Large", "the request is too large"
                )
            else:
                connection.refuse(
                    "411 Length Required", "send the request with its length"
                )
            return
        if len(connection.inbox) < end + length:
            if patient and len(connection.inbox) == end:
                if len(connection.outbox) == 0:
                    connection.put("HTTP/1.1 100 Continue\r\n\r\n")
            return
        connection.closing = closing
        var body = List[Byte](Span(connection.inbox)[end : end + length])
        var rest = List[Byte](Span(connection.inbox)[end + length :])
        connection.inbox = rest^
        var method = String(words[0])
        var path = String(words[1].split("?")[0])
        self.route(index, method, path, body)

    @staticmethod
    def find_end(data: List[Byte]) -> Int:
        for place in range(3, min(len(data), LARGEST_HEAD)):
            if (
                data[place] == 10
                and data[place - 1] == 13
                and data[place - 2] == 10
                and data[place - 3] == 13
            ):
                return place + 1
        return -1

    def route(
        mut self, index: Int, method: String, path: String, body: List[Byte]
    ):
        ref connection = self.connections[index]
        if method == "GET" and path == "/" and self.page_size:
            connection.respond(
                "200 OK",
                "text/html; charset=utf-8\r\nContent-Encoding: gzip",
                Span(unsafe_ptr=at[Byte](self.page), length=self.page_size),
            )
        elif method == "GET" and path == "/health":
            self.reply(
                index,
                String(
                    '{"status": "ok", "model": ', self.quoted(self.name),
                    ', "running": ', len(self.engine.running),
                    ', "waiting": ', self.waiting, ', "asleep": ',
                    "false" if self.engine.awake else "true", "}",
                ),
            )
        elif method == "GET" and path == "/v1/models":
            self.reply(
                index,
                String(
                    '{"object": "list", "data": [{"id": ',
                    self.quoted(self.name),
                    ', "object": "model", "created": ', now(),
                    ', "owned_by": "mojoserve", "context": ',
                    self.engine.context, "}]}",
                ),
            )
        elif method == "POST" and path == "/v1/chat/completions":
            self.ask(index, body, True)
        elif method == "POST" and path == "/v1/completions":
            self.ask(index, body, False)
        else:
            connection.refuse(
                "404 Not Found", "there is nothing at this address"
            )

    @staticmethod
    def quoted(text: String) -> String:
        var result = List[Byte]()
        Reader.quote(text.as_bytes(), result)
        return String(from_utf8_lossy=Span(result))

    def reply(mut self, index: Int, body: String):
        self.connections[index].respond("200 OK", JSON, body.as_bytes())

    def ask(mut self, index: Int, body: List[Byte], chat: Bool):
        ref connection = self.connections[index]
        if self.waiting >= MOST_WAITING:
            connection.refuse(
                "503 Service Unavailable", "too many requests are waiting"
            )
            return
        var context = self.engine.context
        try:
            connection.ask = Ask()
            connection.ask.limit = context if chat else 16
            connection.ask.read(Span(body), chat)
            var length = connection.ask.prompt.byte_length()
            for content in connection.ask.contents:
                length += content.byte_length()
            if length > context * LARGEST_TOKEN:
                raise Error("the prompt is too long, the limit is ", context - 1, " tokens")
            if chat:
                connection.prompt = self.codec.chat(
                    self.engine.tokenizer,
                    connection.ask.roles,
                    connection.ask.contents,
                )
            else:
                connection.prompt = List[Int]()
                if self.engine.tokenizer.begin >= 0:
                    connection.prompt.append(self.engine.tokenizer.begin)
                self.codec.splitter.encode(
                    self.engine.tokenizer,
                    connection.ask.prompt,
                    connection.prompt,
                )
            if len(connection.prompt) == 0:
                raise Error("the prompt is empty")
            if len(connection.prompt) >= context:
                raise Error(
                    "the prompt has ", len(connection.prompt),
                    " tokens, the limit is ", context - 1,
                )
        except e:
            connection.refuse("400 Bad Request", String(e))
            return
        self.numbers += 1
        self.waiting += 1
        connection.chat = chat
        connection.number = self.numbers
        connection.state = WAITING
        connection.asked = len(connection.prompt)
        connection.made = 0
        connection.first = True
        connection.held.clear()
        connection.answer.clear()

    def admit(mut self):
        while self.waiting > 0 and len(self.engine.free) > 0:
            var next = -1
            for index in range(len(self.connections)):
                ref connection = self.connections[index]
                if connection.state == WAITING and (
                    next < 0
                    or connection.number < self.connections[next].number
                ):
                    next = index
            ref connection = self.connections[next]
            var seed = random_number()
            if connection.ask.seed >= 0:
                seed = UInt64(connection.ask.seed) * 0x9E3779B97F4A7C15
            var began = clock()
            var request = (
                Request(
                    number=connection.number,
                    slot=0,
                    prompt=connection.prompt.copy(),
                    read=0,
                    begun=False,
                    left=connection.ask.limit,
                    heat=Float32(connection.ask.heat),
                    top_p=Float32(connection.ask.top_p),
                    top_k=connection.ask.top_k,
                    chance=seed | 1,
                    want=-1,
                )
            )
            self.waiting -= 1
            try:
                self.engine.rise()
                self.engine.submit(request^)
            except e:
                connection.state = READING
                connection.refuse("503 Service Unavailable", String(e))
                continue
            connection.cached = self.engine.running[
                len(self.engine.running) - 1
            ].read
            connection.started = began
            connection.prompt = List[Int]()
            connection.state = ANSWERING
            if connection.ask.stream:
                connection.put(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n"
                )
                if connection.modern:
                    connection.put("Transfer-Encoding: chunked\r\n")
                if connection.closing:
                    connection.put("Connection: close\r\n")
                connection.put("\r\n")

    def deliver(mut self, event: Event):
        var index = 0
        while index < len(self.connections):
            if (
                self.connections[index].number == event.request
                and self.connections[index].state == ANSWERING
            ):
                break
            index += 1
        if index == len(self.connections):
            return
        ref connection = self.connections[index]
        if connection.made == 0:
            connection.spoke = clock()
        connection.made += 1
        if event.finish != STOPPED:
            self.engine.tokenizer.decode(event.token, connection.held)
        var cut = Self.stop_at(connection.held, connection.ask.stops)
        var last = event.finish != RUNNING or cut >= 0
        var ready = cut
        if cut < 0:
            ready = len(connection.held)
            if not last:
                ready -= Self.unsure(connection.held, connection.ask.stops)
        if ready > 0:
            var text = String(
                from_utf8_lossy=Span(connection.held)[:ready]
            )
            var rest = List[Byte](Span(connection.held)[ready:])
            connection.held = rest^
            if connection.ask.stream:
                self.write(index, text)
            else:
                connection.answer.extend(text.as_bytes())
        if last:
            if event.finish == RUNNING:
                self.engine.cancel(event.request)
            self.finish(
                index, "length" if event.finish == FULL and cut < 0 else "stop"
            )

    @staticmethod
    def matches(held: List[Byte], start: Int, stop: String, size: Int) -> Bool:
        var bytes = stop.as_bytes()
        for step in range(size):
            if held[start + step] != bytes[step]:
                return False
        return True

    @staticmethod
    def stop_at(held: List[Byte], stops: List[String]) -> Int:
        var best = -1
        for stop in stops:
            for start in range(len(held) - stop.byte_length() + 1):
                if best >= 0 and start >= best:
                    break
                if Self.matches(held, start, stop, stop.byte_length()):
                    best = start
                    break
        return best

    @staticmethod
    def unsure(held: List[Byte], stops: List[String]) -> Int:
        var size = len(held)
        var keep = 0
        for back in range(1, min(size, 3) + 1):
            var byte = Int(held[size - back])
            if byte >= 0xC0:
                var needs = 4 if byte >= 0xF0 else 3 if byte >= 0xE0 else 2
                if needs > back:
                    keep = back
                break
            if byte < 0x80:
                break
        for stop in stops:
            for count in range(1, min(size, stop.byte_length() - 1) + 1):
                if Self.matches(held, size - count, stop, count):
                    keep = max(keep, count)
        return keep

    def envelope(self, index: Int, piece: Bool) -> String:
        ref connection = self.connections[index]
        var kind = "text_completion"
        if connection.chat:
            kind = "chat.completion.chunk" if piece else "chat.completion"
        return String(
            '{"id": "', "chatcmpl-" if connection.chat else "cmpl-",
            connection.number, '", "object": "', kind, '", "created": ', now(),
            ', "model": ', self.quoted(self.name), ', "choices": [',
        )

    def write(mut self, index: Int, text: String):
        var data = List[Byte]()
        data.extend(self.envelope(index, True).as_bytes())
        ref connection = self.connections[index]
        data.extend('{"index": 0, "finish_reason": null, '.as_bytes())
        if connection.chat:
            data.extend('"delta": {'.as_bytes())
            if connection.first:
                data.extend('"role": "assistant", '.as_bytes())
            data.extend('"content": '.as_bytes())
        else:
            data.extend('"text": '.as_bytes())
        connection.first = False
        Reader.quote(text.as_bytes(), data)
        data.extend("}}]}".as_bytes() if connection.chat else "}]}".as_bytes())
        connection.event(Span(data))

    @staticmethod
    def timings(connection: Connection) -> String:
        var fresh = connection.asked - connection.cached
        var reading = max(connection.spoke - connection.started, 1)
        var writing = max(clock() - connection.spoke, 1)
        var written = connection.made - 1
        return String(
            '{"cache_n": ', connection.cached, ', "prompt_n": ', fresh,
            ', "prompt_ms": ', Float64(reading) / 1000,
            ', "prompt_per_second": ', Float64(fresh) * 1e6 / Float64(reading),
            ', "predicted_n": ', connection.made, ', "predicted_ms": ',
            Float64(writing) / 1000, ', "predicted_per_second": ',
            Float64(written) * 1e6 / Float64(writing), "}",
        )

    def finish(mut self, index: Int, reason: String):
        ref connection = self.connections[index]
        var usage = String(
            '{"prompt_tokens": ', connection.asked,
            ', "completion_tokens": ', connection.made,
            ', "total_tokens": ', connection.asked + connection.made,
            ', "prompt_tokens_details": {"cached_tokens": ', connection.cached,
            '}}, "timings": ', Self.timings(connection),
        )
        var opening = String('{"index": 0, "finish_reason": "', reason, '", ')
        var data = List[Byte]()
        data.extend(self.envelope(index, connection.ask.stream).as_bytes())
        data.extend(opening.as_bytes())
        if connection.ask.stream:
            data.extend(
                '"delta": {}}]}'
                .as_bytes() if connection.chat else '"text": ""}]}'
                .as_bytes()
            )
            connection.event(Span(data))
            if connection.ask.usage:
                var extra = String(
                    self.envelope(index, True), '], "usage": ', usage, "}"
                )
                connection.event(extra.as_bytes())
            connection.event("[DONE]".as_bytes())
            if connection.modern:
                connection.put("0\r\n\r\n")
            connection.state = READING
            return
        if connection.chat:
            data.extend(
                '"message": {"role": "assistant", "content": '.as_bytes()
            )
        else:
            data.extend('"text": '.as_bytes())
        Reader.quote(Span(connection.answer), data)
        data.extend("}}".as_bytes() if connection.chat else "}".as_bytes())
        data.extend(String('], "usage": ', usage, "}").as_bytes())
        connection.respond("200 OK", JSON, Span(data))
