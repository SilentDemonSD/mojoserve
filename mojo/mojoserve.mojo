from std.ffi import external_call
from std.sys import stderr

from core.engine import RUNNING, STOPPED, Engine, Plan, Request
from core.gguf import ModelFile
from core.gpu import Gpu
from core.memory import Region, at
from core.model import GUESSES
from core.recipe import Recipe
from core.scout import ROOM, Scout
from core.server import Server, random_number
from core.text import Codec, Splitter
from core.tokenizer import Tokenizer

comptime VERSION = "0.5.0"
comptime HELP = """MojoServe serves a small language model on an ordinary CPU
or an NVIDIA graphics card.

Usage:
  mojoserve chat MODEL [options]          chat in this terminal, no server
  mojoserve serve MODEL [options]         start the API
  mojoserve serve MODEL --web [options]   start the API and the web chat
  mojoserve version

MODEL is a GGUF file (Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0 or F16).

Options:
  --web               add the web chat (off)
  --host ADDRESS      address to listen on (127.0.0.1)
  --port NUMBER       port to listen on (8000)
  --weights SIZE      4-bit or 8-bit (like the file)
  --recipe FILE       how the model thinks, as text (found by itself)
  --users NUMBER      replies running at the same time (8)
  --context NUMBER    most tokens in one chat (2048)
  --gpu               run on an NVIDIA graphics card (off)
  --guess NUMBER      words to guess ahead for a single user, 0 is off (7)
  --threads NUMBER    processor threads (one per core)
  --sleep SECONDS     quiet time before memory is given back, 0 is never (300)
"""


struct CommandLine(Movable):
    var words: List[String]
    var host: String
    var port: Int
    var small: Optional[Bool]
    var users: Int
    var context: Int
    var threads: Int
    var page: Int
    var page_size: Int
    var web: Bool
    var guess: Int
    var recipe: String
    var gpu: Bool
    var nap: Int
    var rules: String

    def __init__(
        out self,
        var words: List[String],
        threads: Int,
        page: Int,
        page_size: Int,
    ):
        self.words = words^
        self.host = "127.0.0.1"
        self.port = 8000
        self.small = None
        self.users = 8
        self.context = 2048
        self.threads = threads
        self.page = page
        self.page_size = page_size
        self.web = False
        self.guess = GUESSES
        self.recipe = String()
        self.gpu = False
        self.nap = 300
        self.rules = String()

    @staticmethod
    def write(text: StringSpan):
        print(text, end="", flush=True)

    @staticmethod
    def whole(name: String, value: String, low: Int, high: Int) raises -> Int:
        var number = low - 1
        try:
            number = Int(value)
        except:
            pass
        if not low <= number <= high:
            raise Error(name, " must be a number from ", low, " to ", high)
        return number

    def read_options(mut self) raises -> String:
        var model = String()
        var place = 2
        while place < len(self.words):
            var word = self.words[place]
            place += 1
            if not word.startswith("--"):
                if model:
                    raise Error("give only one model file")
                model = word
                continue
            if word == "--web":
                self.web = True
                continue
            if word == "--gpu":
                self.gpu = True
                continue
            var value: String
            var equals = word.find("=")
            if equals:
                value = String(word[byte = equals.value() + 1 :])
                var option = String(word[byte = : equals.value()])
                word = option^
            elif place < len(self.words):
                value = self.words[place]
                place += 1
            else:
                raise Error(word, " needs a value")
            if word == "--host":
                self.host = value
            elif word == "--port":
                self.port = Self.whole(word, value, 1, 65535)
            elif word == "--weights":
                if value != "4-bit" and value != "8-bit":
                    raise Error("--weights must be 4-bit or 8-bit")
                self.small = value == "4-bit"
            elif word == "--recipe":
                self.recipe = value
            elif word == "--users":
                self.users = Self.whole(word, value, 1, 128)
            elif word == "--context":
                self.context = Self.whole(word, value, 16, 1 << 20)
            elif word == "--guess":
                self.guess = Self.whole(word, value, 0, GUESSES)
            elif word == "--sleep":
                self.nap = Self.whole(word, value, 0, 1_000_000)
            elif word == "--threads":
                self.threads = Self.whole(word, value, 1, 256)
            else:
                raise Error("unknown option ", word)
        if not model:
            raise Error("give the path of a model file")
        return model^

    def run(mut self) raises:
        var command = self.words[1] if len(self.words) > 1 else "help"
        if command == "version" or command == "--version":
            Self.write(String("mojoserve ", VERSION, "\n"))
        elif command == "help" or command == "--help" or command == "-h":
            Self.write(HELP)
        elif command == "serve" or command == "chat":
            if "--help" in self.words:
                Self.write(HELP)
                return
            var model = self.read_options()
            if command == "serve":
                self.serve(model)
            else:
                self.chat(model)
        else:
            raise Error("unknown command ", command, ", try: mojoserve help")

    def load(mut self, model: String, users: Int, gpu: Bool) raises -> Engine:
        var book: String
        var found = model + ".recipe"
        var learning = False
        if self.recipe:
            book = Self.page_of(self.recipe)
        else:
            try:
                book = Self.page_of(found)
            except:
                book = String()
        if not book:
            book = self.book()
            var file = ModelFile(model)
            var carried = file.texts.get("mojoserve.recipe", "")
            if carried:
                book = carried
            elif not Recipe.knows(book, file) or external_call[
                "mojoserve_learns", Int32
            ]() != 0:
                Scout.check(file)
                book = Scout.draft(file, Scout.pick(file, 0))
                learning = True
        self.rules = Self.noted(book)
        var file = ModelFile(model)
        var named = file.texts.get("tokenizer.ggml.pre", "")
        var unsure = (
            not self.rules
            and file.texts.get("tokenizer.ggml.model", "") == "gpt2"
            and not Splitter.knows(named)
        )
        if gpu and (learning or unsure):
            book = self.think(model, book, learning, unsure)
            learning = False
            unsure = False
        var engine = self.open(
            model, book, users, gpu,
            max(self.context, ROOM) if learning else self.context,
        )
        if learning or unsure:
            engine.plan.book = self.study(engine, model, book, learning, unsure)
        engine.most = 0 if engine.model[].recipe.carries else self.guess
        return engine^

    @staticmethod
    def noted(book: String) -> String:
        for row in book.split("\n"):
            if row.startswith("text "):
                return String(row[byte=5:].strip())
        return String()

    def think(
        mut self, model: String, book: String, learning: Bool, unsure: Bool
    ) raises -> String:
        var engine = self.open(model, book, 1, False, max(self.context, ROOM))
        return self.study(engine, model, book, learning, unsure)

    def study(
        mut self, mut engine: Engine, model: String, book: String,
        learning: Bool, unsure: Bool,
    ) raises -> String:
        var recipe = Scout.study(engine) if learning else book
        if unsure:
            self.rules = Scout.rules(engine)
            recipe = String("text ", self.rules, "\n", recipe)
        var found = model + ".recipe"
        if learning and external_call["mojoserve_save", Int32](
            found.as_c_string_span(), recipe.unsafe_ptr(),
            recipe.byte_length(),
        ) != 0:
            print("Saved its recipe as", found, flush=True)
        return recipe^

    def open(
        self, model: String, book: String, users: Int, gpu: Bool, context: Int
    ) raises -> Engine:
        return Engine(
            model,
            Plan(
                book, self.small, gpu, 1 if gpu else self.threads,
                self.threads, users,
                context, 256 if gpu else 128,
            ),
        )

    @staticmethod
    def page_of(path: String) raises -> String:
        var page = Region(file=path)
        var text = List[Byte](capacity=page.length)
        for step in range(page.length):
            text.append(at[UInt8](page.address).unsafe_load(step))
        return String(from_utf8_lossy=Span(text))

    @staticmethod
    def book() -> String:
        var address = external_call["mojoserve_recipes", Int]()
        return String(
            StringSpan(
                unsafe_from_utf8=Span(
                    unsafe_ptr=at[Byte](address),
                    length=external_call["strlen", Int](address),
                )
            )
        )

    def codec(self, mut engine: Engine) raises -> Codec:
        var rules = engine.file[].texts.get("tokenizer.ggml.pre", "")
        if self.rules:
            rules = self.rules
        engine.tokenizer.begin = Tokenizer.start(engine.file[], rules)
        var codec = Codec(engine.tokenizer, engine.file[], rules)
        for end in codec.ends:
            engine.stops.append(end)
        var end = engine.tokenizer.special("<|endoftext|>")
        if end >= 0:
            engine.stops.append(end)
        return codec^

    def serve(mut self, model: String) raises:
        var host = self.host
        if host == "localhost":
            host = "127.0.0.1"
        var listener = external_call["mojoserve_listen", Int32](
            host.as_c_string_span(), Int32(self.port)
        )
        if listener < 0:
            raise Error("cannot listen on ", self.host, " port ", self.port)
        var engine = self.load(model, self.users, self.gpu)
        var codec = self.codec(engine)
        var parts = model.replace("\\", "/").split("/")
        var name = String(parts[len(parts) - 1])
        if name.endswith(".gguf"):
            var short = String(name.removesuffix(".gguf"))
            name = short^
        var server = Server(
            engine^,
            codec^,
            name,
            self.page,
            self.page_size if self.web else 0,
            listener,
            self.nap,
        )
        Self.write(
            String(
                "MojoServe is ready with ", name, "\n  API   http://",
                self.host, ":", self.port, "/v1\n",
                String(
                    "  Chat  http://", self.host, ":", self.port, "\n"
                ) if self.web else "",
                String("  Card  ", Gpu.name(), "\n") if self.gpu else "",
            )
        )
        server.run()

    def chat(mut self, model: String) raises:
        var engine = self.load(model, 1, self.gpu)
        var codec = self.codec(engine)
        var roles = List[String]()
        var contents = List[String]()
        Self.write("Type a message. Press Ctrl+D to leave.\n")
        while True:
            Self.write("\n> ")
            var line = Self.read_line()
            if not line:
                Self.write("\n")
                return
            var text = String(line.value().strip())
            if not text:
                continue
            roles.append("user")
            contents.append(text^)
            var prompt = codec.chat(engine.tokenizer, roles, contents)
            if len(prompt) >= self.context:
                raise Error("this chat is full, start a new one")
            engine.submit(
                Request(
                    number=1,
                    slot=0,
                    prompt=prompt^,
                    read=0,
                    begun=False,
                    left=self.context,
                    heat=0.7,
                    top_p=0.95,
                    top_k=40,
                    chance=random_number() | 1,
                    want=-1,
                )
            )
            var answer = List[Byte]()
            while len(engine.running) > 0:
                engine.start()
                for event in engine.finish():
                    if event.finish != STOPPED:
                        var start = len(answer)
                        engine.tokenizer.decode(event.token, answer)
                        Self.write(
                            StringSpan(unsafe_from_utf8=Span(answer)[start:])
                        )
            Self.write("\n")
            roles.append("assistant")
            contents.append(String(from_utf8_lossy=Span(answer)))

    @staticmethod
    def read_line() -> Optional[String]:
        var line = List[Byte]()
        while True:
            var byte = Byte(0)
            var count = external_call["mojoserve_read_input", Int](
                Pointer(to=byte), Int(1)
            )
            if count <= 0 and len(line) == 0:
                return None
            if count <= 0 or byte == 10:
                return String(from_utf8_lossy=Span(line))
            line.append(byte)


@export
def mojoserve_main(
    count: Int32, words: Int, threads: Int32, page: Int, page_size: Int
) abi(.c) -> Int32:
    var given = List[String]()
    for index in range(Int(count)):
        var address = at[Int](words).unsafe_load(index)
        given.append(
            String(
                from_utf8_lossy=Span(
                    unsafe_ptr=at[Byte](address),
                    length=external_call["strlen", Int](address),
                )
            )
        )
    try:
        var line = CommandLine(given^, Int(threads), page, page_size)
        line.run()
        return 0
    except e:
        print("mojoserve:", e, file=stderr)
        return 1
