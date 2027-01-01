from std.math import sqrt

from .gguf import ModelFile, Tensor

comptime EMBED = 0
comptime NORM = 1
comptime UNIT = 2
comptime SILU = 3
comptime SIGMOID = 4
comptime SOFTPLUS = 5
comptime ADD = 6
comptime TIMES = 7
comptime TAKE = 8
comptime ROTATE = 9
comptime FILL = 10
comptime STORE = 11
comptime EXP = 12
comptime GATED = 13
comptime SCALE = 14
comptime CROSSING = 32
comptime MULTIPLY = 32
comptime ATTEND = 33
comptime WINDOW = 34
comptime KEEP = 35
comptime CARRY = 36
comptime EXPERTS = 37

comptime INPUTS = 1 << 20
comptime MEMORY = 1 << 21


@fieldwise_init
struct View(Copyable):
    var buffer: Int
    var offset: Int
    var width: Int


@fieldwise_init
struct Step(Copyable):
    var code: Int
    var target: View
    var inputs: List[View]
    var name: String
    var names: List[String]
    var factor: Float32
    var size: Int
    var skip: Int
    var memory: Int
    var gate: Bool

    def __init__(out self, code: Int, var target: View, *inputs: View):
        self.code = code
        self.target = target^
        self.inputs = List[View]()
        for index in range(len(inputs)):
            self.inputs.append(inputs[index].copy())
        self.name = String()
        self.names = List[String]()
        self.factor = 1
        self.size = 0
        self.skip = 0
        self.memory = 0
        self.gate = False


@fieldwise_init
struct Line(Copyable):
    var section: Int
    var targets: List[String]
    var verb: String
    var words: List[String]


struct Recipe(Copyable):
    var family: String
    var sizes: Dict[String, Int]
    var sections: List[String]
    var tests: List[String]
    var lines: List[Line]
    var steps: List[Step]
    var ends: Int
    var values: Dict[String, View]
    var buffers: List[Int]
    var places: List[Int]
    var rooms: List[Int]
    var final: View
    var heads: Int
    var key_heads: Int
    var head_width: Int
    var turn: Int
    var context: Int
    var slot_bytes: Int
    var carries: Bool

    def __init__(out self, file: ModelFile, book: String, context: Int) raises:
        self.family = file.texts.get("general.architecture", "")
        self.sizes = Dict[String, Int]()
        self.sections = List[String]()
        self.tests = List[String]()
        self.lines = List[Line]()
        self.steps = List[Step]()
        self.ends = 0
        self.values = Dict[String, View]()
        self.buffers = List[Int]()
        self.places = List[Int]()
        self.rooms = List[Int]()
        self.final = View(-1, 0, 0)
        self.context = context
        self.slot_bytes = 0
        self.carries = False
        var base = self.family + "."
        self.heads = file.number_of(base + "attention.head_count")
        if (
            base + "attention.head_count_kv" in file.lists
            and base + "attention.head_count_kv" not in file.numbers
        ):
            raise Error("layers with different head counts are not supported")
        self.key_heads = Int(
            file.numbers.get(
                base + "attention.head_count_kv", Float64(self.heads)
            )
        )
        var width = file.number_of(base + "embedding_length")
        self.head_width = Int(
            file.numbers.get(
                base + "attention.key_length", Float64(width // self.heads)
            )
        )
        self.turn = Int(
            file.numbers.get(
                base + "rope.dimension_count", Float64(self.head_width)
            )
        )
        self.read(file, book)
        var layers = file.number_of(base + "block_count") - Int(
            file.numbers.get(base + "nextn_predict_layers", 0.0)
        )
        self.play(file, "start", -1)
        for layer in range(layers):
            self.play(file, "layer", layer)
        self.ends = len(self.steps)
        self.play(file, "end", -1)
        if "h" not in self.values:
            raise Error("the recipe leaves no result in h")
        self.final = self.values["h"].copy()
        for step in self.steps[self.ends :]:
            if step.code in (FILL, STORE) or step.code >= CROSSING:
                raise Error("the recipe ends with a step that cannot be last")
        self.settle()
        self.guard()

    def read(mut self, file: ModelFile, book: String) raises:
        var mine = False
        var found = False
        for row in book.split("\n"):
            var words = List[String]()
            for word in row.split():
                words.append(String(word))
            if len(words) == 0:
                continue
            if words[0] == "for":
                mine = self.family in words[1:]
                found |= mine
            elif not mine:
                continue
            elif words[0] == "let":
                var total = String()
                for word in words[3:]:
                    total += word
                self.sizes[words[1]] = self.count(file, total)
            elif not row.startswith(" "):
                self.sections.append(words[0])
                self.tests.append(words[2] if len(words) > 2 else "")
            else:
                self.lines.append(self.line(words))
        if not found:
            raise Error("no recipe for ", self.family, " models")

    def line(self, words: List[String]) raises -> Line:
        var equals = 0
        while equals < len(words) and words[equals] != "=":
            equals += 1
        if equals == 0 or equals + 1 >= len(words) or not self.sections:
            raise Error("the recipe has a line without a step: ", words[0])
        return Line(
            len(self.sections) - 1,
            List[String](words[:equals]),
            words[equals + 1],
            List[String](words[equals + 2 :]),
        )

    def count(self, file: ModelFile, text: String) raises -> Int:
        var total = 0
        for part in text.split("+"):
            var product = 1
            for piece in part.split("*"):
                var word = String(piece)
                if word in self.sizes:
                    product *= self.sizes[word]
                elif "." in word:
                    product *= file.number_of(self.family + "." + word)
                else:
                    product *= Int(word)
            total += product
        if total <= 0:
            raise Error("the recipe has a wrong size: ", text)
        return total

    def play(mut self, file: ModelFile, section: String, layer: Int) raises:
        for index in range(len(self.lines)):
            var line = self.lines[index].copy()
            if self.sections[line.section] != section:
                continue
            ref test = self.tests[line.section]
            if test and not self.find(file, test, layer):
                continue
            self.add(file, line, layer)

    @staticmethod
    def find(file: ModelFile, word: String, layer: Int) -> String:
        for name in [
            String("blk.", layer, ".", word),
            String("blk.", layer, ".", word, ".weight"),
            String(word, ".weight"),
        ]:
            if name in file.tensors:
                return name
        return String()

    def value(self, line: Line, place: Int) raises -> View:
        if place >= len(line.words) or line.words[place] not in self.values:
            raise Error("the recipe step ", line.verb, " misses a value")
        return self.values[line.words[place]].copy()

    def weight(
        self, file: ModelFile, line: Line, place: Int, layer: Int
    ) raises -> String:
        var name = Self.find(
            file, line.words[place] if place < len(line.words) else "", layer
        )
        if not name:
            raise Error("the model has no weights for the step ", line.verb)
        return name

    def fresh(mut self, width: Int) -> View:
        self.buffers.append((width + 31) // 32 * 32)
        return View(len(self.buffers) - 1, 0, width)

    def expect(self, line: Line, right: Bool) raises:
        if not right:
            raise Error("the sizes do not fit in the recipe step ", line.verb)

    def add(mut self, file: ModelFile, line: Line, layer: Int) raises:
        ref verb = line.verb
        if verb == "embed":
            var name = self.weight(file, line, 0, layer)
            var step = Step(EMBED, self.fresh(file.tensors[name].cols))
            step.name = name
            self.finish(line, step^)
        elif verb == "multiply":
            self.multiply(file, line, layer)
        elif verb == "norm":
            var source = self.value(line, 0)
            var name = self.weight(file, line, 1, layer)
            var cols = file.tensors[name].cols
            self.expect(line, source.width % cols == 0 and cols % 16 == 0)
            var step = Step(NORM, self.fresh(source.width), source)
            step.name = name
            step.size = cols
            self.finish(line, step^)
        elif verb == "unit":
            var source = self.value(line, 0)
            var step = Step(UNIT, self.fresh(source.width), source)
            step.size = self.count(file, line.words[1])
            self.expect(
                line, source.width % step.size == 0 and step.size % 16 == 0
            )
            self.finish(line, step^)
        elif verb in ("silu", "sigmoid", "softplus", "exp"):
            var source = self.value(line, 0)
            var code = SILU if verb == "silu" else (
                SIGMOID if verb == "sigmoid" else (
                    SOFTPLUS if verb == "softplus" else EXP
                )
            )
            self.finish(line, Step(code, self.fresh(source.width), source))
        elif verb == "add" or verb == "times":
            self.pair(file, line, layer)
        elif verb == "split":
            self.split(file, line)
        elif verb == "rotate":
            var source = self.value(line, 0)
            self.expect(
                line,
                source.width % self.head_width == 0 and self.turn % 32 == 0
                and self.turn <= self.head_width,
            )
            var step = Step(ROTATE, self.fresh(source.width), source)
            step.size = 1 if len(line.words) > 1 else 0
            self.expect(
                line, step.size == 0 or line.words[1] == "pairs"
            )
            self.finish(line, step^)
        elif verb == "grow" or verb == "shrink":
            var source = self.value(line, 0)
            var factor = self.factor(file, line, 1)
            self.finish(
                line,
                self.scale(source, factor if verb == "grow" else 1 / factor),
            )
        elif verb == "attend":
            self.attend(file, line)
        elif verb == "experts":
            self.experts(file, line, layer)
        elif verb == "window":
            self.window(file, line, layer)
        elif verb == "carry":
            self.carry(line)
        else:
            raise Error("the recipe uses an unknown step: ", verb)

    def finish(mut self, line: Line, var step: Step) raises:
        self.expect(line, len(line.targets) == 1)
        self.values[line.targets[0]] = step.target.copy()
        self.steps.append(step^)

    def multiply(mut self, file: ModelFile, line: Line, layer: Int) raises:
        var source = self.value(line, 0)
        var name = self.weight(file, line, 1, layer)
        var tensor = file.tensors[name].copy()
        self.expect(line, source.width == tensor.cols and tensor.cols % 32 == 0)
        self.feed(source)
        var step = Step(MULTIPLY, self.fresh(tensor.rows))
        step.name = name
        step.names.append(name)
        step.size = tensor.cols
        var target = step.target.copy()
        var bias = String(name.removesuffix(".weight")) + ".bias"
        self.finish(line, step^)
        if bias in file.tensors:
            self.expect(line, file.tensors[bias].cols == target.width)
            var shift = Step(ADD, self.fresh(target.width), target)
            shift.name = bias
            self.finish(line, shift^)

    def feed(mut self, source: View):
        var filled = False
        for index in reversed(range(len(self.steps))):
            ref step = self.steps[index]
            if step.code == FILL and step.size == source.width:
                filled = (
                    step.inputs[0].buffer == source.buffer
                    and step.inputs[0].offset == source.offset
                )
                break
        if not filled:
            var fill = Step(FILL, View(-1, 0, 0), source)
            fill.size = source.width
            self.steps.append(fill^)

    def factor(self, file: ModelFile, line: Line, place: Int) raises -> Float32:
        self.expect(line, place < len(line.words))
        var key = String(self.family, ".", line.words[place])
        if key not in file.numbers or file.numbers[key] == 0:
            raise Error("the model file has no ", key)
        return Float32(file.numbers[key])

    def scale(mut self, source: View, factor: Float32) -> Step:
        var step = Step(SCALE, self.fresh(source.width), source)
        step.factor = factor
        return step^

    def experts(mut self, file: ModelFile, line: Line, layer: Int) raises:
        var source = self.value(line, 0)
        var router = self.weight(file, line, 1, layer)
        var count = file.tensors[router].rows
        var used = file.number_of(self.family + ".expert_used_count")
        var hidden = file.number_of(self.family + ".feed_forward_length")
        self.feed(source)
        var step = Step(EXPERTS, self.fresh(source.width), source)
        step.name = router
        for place in range(2, 5):
            step.names.append(self.weight(file, line, place, layer))
        ref gate = file.tensors[step.names[0]]
        ref up = file.tensors[step.names[1]]
        ref down = file.tensors[step.names[2]]
        self.expect(
            line,
            0 < used <= count and hidden % 32 == 0 and source.width % 32 == 0
            and file.tensors[router].cols == source.width
            and gate.cols == source.width and up.cols == source.width
            and gate.rows == hidden * count and up.rows == hidden * count
            and down.cols == hidden and down.rows == source.width * count,
        )
        step.size = source.width
        step.skip = count
        step.memory = used
        self.finish(line, step^)

    def pair(mut self, file: ModelFile, line: Line, layer: Int) raises:
        var code = ADD if line.verb == "add" else TIMES
        var left = self.value(line, 0)
        self.expect(line, len(line.words) == 2)
        if line.words[1] in self.values:
            var right = self.value(line, 1)
            self.expect(line, left.width == right.width)
            if code == TIMES and self.join(line, left, right):
                return
            self.finish(line, Step(code, self.fresh(left.width), left, right))
            return
        var step = Step(code, self.fresh(left.width), left)
        step.name = self.weight(file, line, 1, layer)
        self.expect(line, file.tensors[step.name].cols == left.width)
        self.finish(line, step^)

    def join(mut self, line: Line, left: View, right: View) raises -> Bool:
        for turn in range(2):
            var name = line.words[turn]
            var swish = left.copy() if turn == 0 else right.copy()
            var other = right.copy() if turn == 0 else left.copy()
            for index in range(len(self.steps)):
                if (
                    self.steps[index].code == SILU
                    and self.steps[index].target.buffer == swish.buffer
                    and swish.offset == 0
                    and self.idle(line, name, swish.buffer)
                ):
                    var source = self.steps[index].inputs[0].copy()
                    _ = self.steps.pop(index)
                    self.finish(
                        line,
                        Step(GATED, self.fresh(source.width), source, other),
                    )
                    return True
        return False

    def idle(self, line: Line, name: String, buffer: Int) -> Bool:
        for step in self.steps:
            for source in step.inputs:
                if source.buffer == buffer:
                    return False
        if name in line.targets:
            return True
        return self.unused(line, name)

    def unused(self, line: Line, name: String) -> Bool:
        var after = False
        for index in range(2 * len(self.lines)):
            ref other = self.lines[index % len(self.lines)]
            if after and name in other.words:
                return False
            if after and name in other.targets:
                return True
            if (
                other.section == line.section and other.verb == line.verb
                and other.targets == line.targets
                and other.words == line.words
            ):
                after = True
        return True

    def split(mut self, file: ModelFile, line: Line) raises:
        var source = self.value(line, 0)
        self.expect(line, len(line.words) == len(line.targets) + 1)
        var sizes = List[Int]()
        var period = 0
        for word in line.words[1:]:
            sizes.append(self.count(file, word))
            period += sizes[len(sizes) - 1]
        self.expect(line, source.width % period == 0)
        var offset = 0
        for index in range(len(sizes)):
            if period == source.width:
                self.values[line.targets[index]] = View(
                    source.buffer, source.offset + offset, sizes[index]
                )
            else:
                self.expect(line, sizes[index] % 16 == 0)
                var step = Step(
                    TAKE,
                    self.fresh(source.width // period * sizes[index]),
                    View(source.buffer, source.offset + offset, source.width),
                )
                step.size = sizes[index]
                step.skip = period
                self.values[line.targets[index]] = step.target.copy()
                self.steps.append(step^)
            offset += sizes[index]

    def remember(mut self, bytes: Int) -> Int:
        self.slot_bytes += (bytes + 63) // 64 * 64
        return self.slot_bytes - (bytes + 63) // 64 * 64

    def attend(mut self, file: ModelFile, line: Line) raises:
        var query = self.value(line, 0)
        if len(line.words) > 3:
            var scaled = self.scale(
                query,
                self.factor(file, line, 3)
                * sqrt(Float32(self.head_width)),
            )
            query = scaled.target.copy()
            self.steps.append(scaled^)
        var key = self.value(line, 1)
        var value = self.value(line, 2)
        var span = self.key_heads * self.head_width
        self.expect(
            line,
            query.width == self.heads * self.head_width
            and key.width == span and value.width == span
            and self.head_width % 32 == 0,
        )
        var store = Step(STORE, View(-1, 0, 0), key, value)
        store.memory = self.remember(span * self.context * 4)
        var step = Step(ATTEND, self.fresh(query.width), query)
        step.memory = store.memory
        self.steps.append(store^)
        self.finish(line, step^)

    def window(mut self, file: ModelFile, line: Line, layer: Int) raises:
        var source = self.value(line, 0)
        var name = self.weight(file, line, 1, layer)
        ref tensor = file.tensors[name]
        self.expect(line, tensor.rows == source.width and tensor.kind == 0)
        var step = Step(WINDOW, self.fresh(source.width), source)
        step.name = name
        step.size = tensor.cols
        step.memory = self.remember((tensor.cols - 1) * source.width * 4)
        var keep = Step(KEEP, View(-1, 0, 0), source)
        keep.size = step.size
        keep.memory = step.memory
        self.finish(line, step^)
        self.steps.append(keep^)
        self.carries = True

    def carry(mut self, line: Line) raises:
        var query = self.value(line, 0)
        var key = self.value(line, 1)
        var value = self.value(line, 2)
        var fade = self.value(line, 3)
        var gate = self.value(line, 4)
        var heads = fade.width
        var side = value.width // heads
        self.expect(
            line,
            gate.width == heads and side * heads == value.width
            and side % 32 == 0 and query.width == key.width
            and value.width == query.width,
        )
        var step = Step(
            CARRY, self.fresh(value.width), query, key, value, fade, gate
        )
        step.size = side
        step.memory = self.remember(heads * side * side * 4)
        self.finish(line, step^)
        self.carries = True

    def settle(mut self) raises:
        var last = List[Int](length=len(self.buffers), fill=-1)
        for index in range(len(self.steps)):
            for source in self.steps[index].inputs:
                last[source.buffer] = index
            if self.steps[index].target.buffer >= 0:
                last[self.steps[index].target.buffer] = max(
                    index, last[self.steps[index].target.buffer]
                )
        last[self.final.buffer] = len(self.steps)
        self.places = List[Int](length=len(self.buffers), fill=-1)
        var free = List[Int]()
        for index in range(len(self.steps)):
            var step = self.steps[index].copy()
            var crossing = step.code >= CROSSING
            if not crossing:
                self.let_go(step, last, index, free)
            var buffer = step.target.buffer
            if buffer >= 0:
                self.places[buffer] = self.room(self.buffers[buffer], free)
                if last[buffer] == index:
                    free.append(self.places[buffer])
            if crossing:
                self.let_go(step, last, index, free)

    def let_go(
        self, step: Step, last: List[Int], index: Int, mut free: List[Int]
    ):
        for source in step.inputs:
            var place = self.places[source.buffer]
            if last[source.buffer] == index and place not in free:
                free.append(place)

    def room(mut self, size: Int, mut free: List[Int]) -> Int:
        for index in reversed(range(len(free))):
            if self.rooms[free[index]] == size:
                return free.pop(index)
        self.rooms.append(size)
        return len(self.rooms) - 1

    def guard(mut self) raises:
        var read = Dict[Int, Bool]()
        var written = Dict[Int, Bool]()
        for index in range(len(self.steps)):
            var reads = List[Int]()
            var writes = List[Int]()
            var code = self.steps[index].code
            for source in self.steps[index].inputs:
                reads.append(self.places[source.buffer])
            if self.steps[index].target.buffer >= 0:
                writes.append(self.places[self.steps[index].target.buffer])
            if code == FILL:
                writes.append(INPUTS + self.steps[index].size)
            elif code == MULTIPLY or code == EXPERTS:
                reads.append(INPUTS + self.steps[index].size)
            elif code == STORE or code == KEEP:
                writes.append(MEMORY + self.steps[index].memory)
            elif code == ATTEND or code == WINDOW:
                reads.append(MEMORY + self.steps[index].memory)
            var crossing = code >= CROSSING
            var clash = index == self.ends
            for place in reads:
                clash |= place in written and (crossing or written[place])
            for place in writes:
                clash |= place in written and (crossing or written[place])
                clash |= place in read and (crossing or read[place])
            if clash:
                self.steps[index].gate = True
                read.clear()
                written.clear()
            for place in reads:
                read[place] = crossing or (place in read and read[place])
            for place in writes:
                written[place] = crossing or (
                    place in written and written[place]
                )
