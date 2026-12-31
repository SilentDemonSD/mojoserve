from std.ffi import external_call
from std.math import exp
from std.memory.alloc import unsafe_alloc

from .memory import at
from .model import CHOICES, GUESSES, Model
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


struct Engine(Movable):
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
    var workers: List[Int]
    var seats: MutPointer[Seat, MutUntrackedOrigin]

    def __init__(
        out self,
        path: String,
        small: Bool,
        gpu: Bool,
        threads: Int,
        slots: Int,
        context: Int,
        batch: Int,
    ) raises:
        self.model = unsafe_alloc[Model](1)
        self.model.unsafe_write(
            Model(path, small, gpu, threads, slots, context, batch)
        )
        self.tokenizer = Tokenizer(self.model[].file)
        if self.tokenizer.count < self.model[].vocabulary:
            raise Error("the model file has too few tokens")
        self.running = List[Request]()
        self.free = List[Int]()
        self.known = List[List[Int]]()
        for slot in range(slots):
            self.free.append(slot)
            self.known.append(List[Int]())
        self.stops = List[Int]()
        self.keep = context
        self.guesses = List[Int]()
        self.most = GUESSES
        self.reach = CLUE
        self.workers = List[Int]()
        self.seats = unsafe_alloc[Seat](threads)
        for thread in range(1, threads):
            var seat = self.seats.unsafe_offset(thread)
            seat.unsafe_write(Seat(Int(self.model), thread))
            var handle = external_call["mojoserve_start_thread", Int](
                labour, Int(seat)
            )
            if handle == 0:
                raise Error("cannot start a worker thread")
            self.workers.append(handle)

    def __deinit__(deinit self):
        self.model[].count = -1
        self.model[].team.open()
        for worker in self.workers:
            external_call["mojoserve_join_thread", NoneType](worker)
        self.model.unsafe_deinit_pointee()
        self.model.unsafe_free()
        self.seats.unsafe_free()

    def submit(mut self, var request: Request) raises:
        if len(self.free) == 0:
            raise Error("busy")
        if len(request.prompt) == 0:
            raise Error("the prompt is empty")
        if len(request.prompt) >= self.model[].context:
            raise Error("the prompt is longer than the context")
        self.seat(request)
        request.left = min(
            request.left, self.model[].context - len(request.prompt)
        )
        self.running.append(request^)
        self.reach = CLUE

    def seat(mut self, mut request: Request):
        var best = 0
        var shared = -1
        for index in range(len(self.free)):
            ref known = self.known[self.free[index]]
            var same = 0
            var limit = min(len(known), len(request.prompt) - 1)
            while same < limit and known[same] == request.prompt[same]:
                same += 1
            if same > shared or (same == shared and len(known) == 0):
                best = index
                shared = same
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
            self.running[index].prompt[: self.running[index].read]
        )
        self.free.append(slot)
        _ = self.running.pop(index)
        self.trim()
        if len(self.running) == 0:
            ref file = self.model[].file.region
            file.release(0, file.length)

    def trim(mut self):
        var total = 0
        for index in reversed(range(len(self.free))):
            var slot = self.free[index]
            total += len(self.known[slot])
            if total > self.keep and len(self.known[slot]) > 0:
                total -= len(self.known[slot])
                self.known[slot].clear()
                self.model[].forget(slot)

    def step(mut self) -> List[Event]:
        var events = List[Event]()
        if len(self.running) == 0:
            return events^
        self.plan()
        self.model[].team.open()
        self.model[].work(0)
        var index = 0
        while index < len(self.running):
            ref request = self.running[index]
            if request.want < 0:
                index += 1
                continue
            var finish = RUNNING
            var right = 0
            while True:
                var token = Self.pick(self.model[], request)
                request.prompt.append(token)
                request.begun = True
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
                request.want += 1
            if len(self.guesses) > 0:
                self.reach = (
                    min(right * 2 + 1, self.most) if right
                    == len(self.guesses) else right
                )
            if finish != RUNNING:
                self.leave(index)
            else:
                index += 1
        return events^

    def plan(mut self):
        ref model = self.model[]
        model.count = 0
        model.wants = 0
        var talking = False
        for index in range(len(self.running)):
            ref request = self.running[index]
            request.want = -1
            if request.begun:
                request.want = model.add(
                    request.prompt[request.read], request.read, request.slot, True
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
                    break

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
    def pick(model: Model, mut request: Request) -> Int:
        var scores = at[Float32](
            model.choice_scores.address + request.want * CHOICES * 4
        )
        var words = at[Int32](
            model.choice_words.address + request.want * CHOICES * 4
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
        var limit = min(request.top_k, CHOICES) if request.top_k > 0 else CHOICES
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
        request.chance ^= request.chance << 13
        request.chance ^= request.chance >> 7
        request.chance ^= request.chance << 17
        var target = Float32(Float64(request.chance >> 11) / 9007199254740992.0) * kept
        for step in range(last):
            target -= scores.unsafe_load(step)
            if target < 0:
                return Int(words.unsafe_load(step))
        return Int(words.unsafe_load(last))
