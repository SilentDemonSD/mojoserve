from std.ffi import external_call
from std.math import exp, log, sqrt
from std.memory import ArcPointer
from std.memory.alloc import unsafe_alloc

from .gguf import ModelFile
from .gpu import TRAYS, Gpu
from .memory import at
from .model import CHOICES, GUESSES, SCORED, Model
from .team import Team
from .tokenizer import Tokenizer

comptime RUNNING = 0
comptime STOPPED = 1
comptime FULL = 2
comptime CLUE = 3
comptime SURE = 8


@fieldwise_init
struct Event(Copyable):
    var request: Int
    var token: Int
    var finish: Int


@fieldwise_init
struct Request(Copyable):
    var number: Int
    var slot: Int
    var prompt: List[Int]
    var read: Int
    var begun: Bool
    var left: Int
    var heat: Float32
    var top_p: Float32
    var top_k: Int
    var chance: UInt64
    var want: Int

    def roll(mut self):
        self.chance ^= self.chance << 13
        self.chance ^= self.chance >> 7
        self.chance ^= self.chance << 17

    def luck(self) -> Float32:
        return Float32(Float64(self.chance >> 11) / 9007199254740992.0)

    def limit(self) -> Int:
        if self.heat <= 0 or self.top_k <= 0:
            return CHOICES
        return min(self.top_k, CHOICES)


@fieldwise_init
struct Ask(Copyable):
    var number: Int
    var want: Int


@fieldwise_init
struct Flight(Copyable):
    var tray: Int
    var asks: List[Ask]


@fieldwise_init
struct Seat(Copyable):
    var model: Int
    var thread: Int


def labour(address: Int) abi(.c) -> Int:
    var seat = at[Seat](address)[].copy()
    ref model = at[Model](seat.model)[]
    var board = model.team.board.address
    var seen = Int32(0)
    while True:
        seen = Team.wait_for_work(board, seen)
        if model.count < 0:
            return 0
        model.work(seat.thread)


@fieldwise_init
struct Plan(Copyable):
    var book: String
    var small: Optional[Bool]
    var gpu: Bool
    var threads: Int
    var hands: Int
    var slots: Int
    var context: Int
    var batch: Int


struct Engine(Movable):
    var file: ArcPointer[ModelFile]
    var plan: Plan
    var awake: Bool
    var context: Int
    var model: MutPointer[Model, MutUntrackedOrigin]
    var tokenizer: Tokenizer
    var running: List[Request]
    var free: List[Int]
    var known: List[List[Int]]
    var stops: List[Int]
    var keep: Int
    var guesses: List[Int]
    var reach: Int
    var most: Int
    var flights: List[Flight]
    var workers: List[Int]
    var seats: MutPointer[Seat, MutUntrackedOrigin]

    def __init__(
        out self,
        path: String,
        var plan: Plan,
    ) raises:
        self.file = ArcPointer(ModelFile(path))
        self.tokenizer = Tokenizer(self.file[])
        self.model = unsafe_alloc[Model](1)
        self.awake = False
        self.context = 0
        self.running = List[Request]()
        self.free = List[Int]()
        self.known = List[List[Int]]()
        for slot in range(plan.slots):
            self.free.append(slot)
            self.known.append(List[Int]())
        self.stops = List[Int]()
        self.keep = plan.context
        self.guesses = List[Int]()
        self.most = GUESSES
        self.reach = CLUE
        self.flights = List[Flight]()
        self.workers = List[Int]()
        self.seats = unsafe_alloc[Seat](plan.threads)
        self.plan = plan^
        self.rise()
        if self.tokenizer.count < self.model[].vocabulary:
            raise Error("the model file has too few tokens")

    def rise(mut self) raises:
        if self.awake:
            return
        try:
            self.model.unsafe_write(
                Model(
                    self.file, self.plan.book, self.plan.small, self.plan.gpu,
                    self.plan.threads, self.plan.hands, self.plan.slots,
                    self.plan.context, self.plan.batch,
                )
            )
        except e:
            Gpu.close()
            raise e^
        self.awake = True
        self.context = self.model[].context
        for thread in range(1, self.plan.threads):
            var seat = self.seats.unsafe_offset(thread)
            seat.unsafe_write(Seat(Int(self.model), thread))
            var handle = external_call["mojoserve_start_thread", Int](
                labour, Int(seat)
            )
            if handle == 0:
                raise Error("cannot start a worker thread")
            self.workers.append(handle)
        self.model[].balance()
        self.forget_file()

    def rest(mut self):
        if not self.awake:
            return
        self.awake = False
        self.model[].count = -1
        self.model[].team.open()
        for worker in self.workers:
            external_call["mojoserve_join_thread", NoneType](worker)
        self.workers.clear()
        self.model.unsafe_deinit_pointee()
        for slot in range(len(self.known)):
            self.known[slot].clear()
        self.forget_file()

    def forget_file(self):
        ref region = self.file[].region
        region.release(0, region.length)

    def __deinit__(deinit self):
        self.rest()
        self.model.unsafe_free()
        self.seats.unsafe_free()

    def surprise(
        mut self, tokens: List[Int], rival: List[Float64] = []
    ) -> List[Float64]:
        ref model = self.model[]
        var wide = model.pad(model.head.rows)
        var losses = List[Float64]()
        var behind = 0.0
        model.forget(0)
        for start in range(0, len(tokens) - 1, SCORED):
            var end = min(start + SCORED, len(tokens) - 1)
            model.count = 0
            model.wants = 0
            for place in range(start, end):
                _ = model.add(tokens[place], place, 0, True)
            model.team.open()
            model.start(0)
            model.finish(0)
            for place in range(start, end):
                var scores = at[Float32](
                    model.logits.address + (place - start) * wide * 4
                )
                var right = scores[tokens[place + 1]]
                for word in range(model.vocabulary, wide):
                    scores[word] = -1e30
                var mass = SIMD[DType.float32, 16](0)
                for word in range(0, wide, 16):
                    mass += exp(
                        min(scores.unsafe_load[width=16](word) - right, 80)
                    )
                losses.append(Float64(log(mass.reduce_add())))
                if rival:
                    behind += losses[place] - rival[place]
            if behind > 1.5 * sqrt(Float64(end)):
                break
        model.forget(0)
        return losses^

    def submit(mut self, var request: Request) raises:
        if len(self.free) == 0:
            raise Error("busy")
        if len(request.prompt) == 0:
            raise Error("the prompt is empty")
        if len(request.prompt) >= self.context:
            raise Error("the prompt is longer than the context")
        self.seat(request)
        request.left = min(
            request.left, self.context - len(request.prompt)
        )
        self.running.append(request^)
        self.reach = CLUE

    def seat(mut self, mut request: Request) raises:
        var best = 0
        var shared = -1
        var spare = -1
        for index in range(len(self.free)):
            ref known = self.known[self.free[index]]
            var same = 0
            var limit = min(len(known), len(request.prompt) - 1)
            while same < limit and known[same] == request.prompt[same]:
                same += 1
            if self.model[].recipe.carries and same < len(known):
                same = 0
            var held = self.model[].holds(self.free[index])
            if held:
                spare = index
            if same > shared or (
                same == shared and len(known) == 0
                and (held or not self.model[].holds(self.free[best]))
            ):
                best = index
                shared = same
        try:
            self.model[].claim(self.free[best])
        except e:
            if spare < 0:
                raise e^
            best = spare
            shared = 0
        request.slot = self.free.pop(best)
        request.read = shared
        if shared == 0:
            self.model[].forget(request.slot)
        self.known[request.slot].clear()

    def cancel(mut self, number: Int):
        for index in range(len(self.running)):
            if self.running[index].number == number:
                self.leave(index)
                return

    def leave(mut self, index: Int):
        var slot = self.running[index].slot
        self.known[slot] = List[Int](
            self.running[index].prompt[
                : min(
                    self.running[index].read, len(self.running[index].prompt)
                )
            ]
        )
        if (
            self.model[].recipe.carries
            and self.running[index].read > len(self.running[index].prompt)
        ):
            self.known[slot].clear()
        self.free.append(slot)
        _ = self.running.pop(index)
        self.trim()
        if len(self.running) == 0:
            self.forget_file()

    def trim(mut self):
        var total = 0
        for index in reversed(range(len(self.free))):
            var slot = self.free[index]
            total += len(self.known[slot])
            if total > self.keep and len(self.known[slot]) > 0:
                total -= len(self.known[slot])
                self.known[slot].clear()
                self.model[].forget(slot)

    def depth(self) -> Int:
        if not self.model[].gpu or len(self.guesses) > 0:
            return 1
        return 1 if self.most > 0 and len(self.running) == 1 else TRAYS

    def start(mut self):
        while len(self.flights) < self.depth():
            var asks = self.gather()
            if self.model[].count == 0:
                return
            self.model[].tray = (self.model[].tray + 1) % TRAYS
            self.flights.append(Flight(self.model[].tray, asks^))
            self.model[].team.open()
            self.model[].start(0)

    def finish(mut self) -> List[Event]:
        var events = List[Event]()
        if len(self.flights) == 0:
            return events^
        var flight = self.flights.pop(0)
        self.model[].finish(0)
        for ask in flight.asks:
            var index = 0
            while (
                index < len(self.running)
                and self.running[index].number != ask.number
            ):
                index += 1
            if index == len(self.running):
                continue
            ref request = self.running[index]
            var want = ask.want
            var finish = RUNNING
            var right = 0
            while True:
                var token = self.model[].gpu.value().chosen(
                    flight.tray, want
                ) if self.model[].gpu else Self.pick(
                    self.model[], request, want
                )
                request.prompt.append(token)
                request.left -= 1
                if token in self.stops:
                    finish = STOPPED
                elif request.left <= 0:
                    finish = FULL
                events.append(Event(request.number, token, finish))
                if (
                    finish != RUNNING
                    or right == len(self.guesses)
                    or token != self.guesses[right]
                ):
                    break
                right += 1
                request.read += 1
                request.roll()
                want += 1
            if len(self.guesses) > 0:
                self.reach = (
                    min(right * 2 + 1, self.most) if right
                    == len(self.guesses) else right
                )
            if finish != RUNNING:
                self.leave(index)
        self.guesses.clear()
        return events^

    def gather(mut self) -> List[Ask]:
        ref model = self.model[]
        model.count = 0
        model.wants = 0
        var talking = False
        for index in range(len(self.running)):
            ref request = self.running[index]
            var before = request.want
            request.want = -1
            var pending = request.read + 1 - len(request.prompt)
            if request.begun and pending < request.left:
                request.want = model.add(
                    -1 - before if pending
                    > 0 else request.prompt[request.read],
                    request.read,
                    request.slot,
                    True,
                )
                request.read += 1
                talking = True
        self.guess()
        var room = model.batch // 4 if talking else model.batch
        room = min(room, model.batch - model.count)
        for index in range(len(self.running)):
            ref request = self.running[index]
            while room > 0 and request.read < len(request.prompt):
                var final = request.read == len(request.prompt) - 1
                var want = model.add(
                    request.prompt[request.read],
                    request.read,
                    request.slot,
                    final,
                )
                request.read += 1
                room -= 1
                if final:
                    request.want = want
                    request.begun = True
                    break
        var asks = List[Ask]()
        for index in range(len(self.running)):
            ref request = self.running[index]
            if request.want < 0:
                continue
            request.roll()
            asks.append(Ask(request.number, request.want))
            var preview = request.copy()
            for step in range(len(self.guesses) + 1):
                model.wish(
                    request.want + step,
                    preview.heat,
                    preview.top_p,
                    preview.limit(),
                    preview.luck(),
                )
                preview.roll()
        return asks^

    def guess(mut self):
        self.guesses.clear()
        if self.most == 0 or len(self.running) != 1 or not self.running[0].begun:
            return
        ref request = self.running[0]
        ref words = request.prompt
        var size = len(words)
        var clue = CLUE if self.reach > 0 else SURE
        var most = min(max(self.reach, 1), self.most, request.left - 1)
        for end in reversed(range(clue, size)):
            var same = 0
            while same < clue and words[end - 1 - same] == words[size - 1 - same]:
                same += 1
            if same < clue:
                continue
            for place in range(end, min(end + most, size)):
                _ = self.model[].add(
                    words[place], request.read + place - end, request.slot, True
                )
                self.guesses.append(words[place])
            return

    @staticmethod
    def pick(model: Model, request: Request, want: Int) -> Int:
        var scores = at[Float32](
            model.choice_scores.address + want * CHOICES * 4
        )
        var words = at[Int32](
            model.choice_words.address + want * CHOICES * 4
        )
        for step in range(CHOICES):
            var best = step
            for other in range(step + 1, CHOICES):
                if scores.unsafe_load(other) > scores.unsafe_load(best):
                    best = other
            var score = scores.unsafe_load(best)
            var word = words.unsafe_load(best)
            scores.unsafe_store(best, scores.unsafe_load(step))
            words.unsafe_store(best, words.unsafe_load(step))
            scores.unsafe_store(step, score)
            words.unsafe_store(step, word)
            if request.heat <= 0:
                return Int(word)
        var limit = request.limit()
        var peak = scores.unsafe_load(0)
        var mass = Float32(0)
        for step in range(limit):
            var part = exp((scores.unsafe_load(step) - peak) / request.heat)
            scores.unsafe_store(step, part)
            mass += part
        var kept = Float32(0)
        var last = 0
        for step in range(limit):
            kept += scores.unsafe_load(step)
            last = step
            if kept >= mass * request.top_p:
                break
        var target = request.luck() * kept
        for step in range(last):
            target -= scores.unsafe_load(step)
            if target < 0:
                return Int(words.unsafe_load(step))
        return Int(words.unsafe_load(last))
