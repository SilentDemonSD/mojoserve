from std.math import exp, log, sqrt
from std.memory import AddressSpace, bitcast, stack_allocation
from std.sys import get_defined_int

from common import Four, at, four, neighbour, pack, register, settle, tally
from core.codes import (
    ADD, CENTER, EMBED, EXP, FILLS, GATED, GELU, KEEP, LEVELS, RARE, RELU, SCALE, SHAPES, SIGMOID, SILU, SOFTPLUS,
    STORES, TAKE, TIMES, TURNS, UNIT, WINDOW, skill,
)
from exact import exact

comptime KIND = get_defined_int["kind"]()
comptime WARP = 32
comptime PARTS = 4
comptime LANES = WARP * PARTS
comptime LEAP = LANES * 4
comptime CELLS = 16
comptime STEPS = 32
comptime TAPS = 8
comptime Notes = MutPointer[
    Int64, MutUntrackedOrigin, address_space=AddressSpace.shared
]


@inline(.always)
def swish(part: Four) -> Four:
    return part / (1 + exp(-part))


@inline(.always)
def bend(code: Int, part: Four, other: Four, factor: Float32) -> Four:
    if code == ADD:
        return part + other
    if code == TIMES:
        return part * other
    if code == GATED:
        return swish(part) * other
    if code == SCALE:
        return part * factor
    if code == SILU:
        return swish(part)
    if code == GELU:
        return part / (
            1 + exp(part * (part * part * 0.044715 + 1) * -1.5957691216)
        )
    if code == RELU:
        return max(part, Four(0))
    if code == SIGMOID:
        return 1 / (1 + exp(-part))
    if code == EXP:
        return exp(part)
    if code == SOFTPLUS:
        return max(part, Four(0)) + log(1 + exp(-abs(part)))
    return part


struct Player:
    var pad: Notes
    var op: Int
    var first: Int
    var index: Int
    var lane: Int
    var span: Int
    var count: Int
    var epsilon: Float32
    var source: Int
    var target: Int
    var width: Int
    var size: Int
    var melts: Bool

    @inline(.always)
    def __init__(
        out self, board: Int, first: Int, last: Int, span: Int, count: Int,
        epsilon: Float32,
    ):
        self.pad = stack_allocation[
            (STEPS + 1) * CELLS, Int64, address_space=AddressSpace.shared
        ]()
        self.op = 0
        self.first = first
        self.index = register["ctaid.y"]()
        self.lane = register["tid.x"]()
        self.span = span
        self.count = count
        self.epsilon = epsilon
        self.source = 0
        self.target = 0
        self.width = 0
        self.size = 0
        self.melts = False
        for cell in range(self.lane, (last - first + 1) * CELLS, LANES):
            var place = cell if cell < CELLS else cell + first * CELLS
            self.pad.unsafe_store(cell, at[Int64](board).unsafe_load(place))
        settle()

    @inline(.always)
    def fact(self, place: Int) -> Int:
        return Int(self.pad.unsafe_load(place))

    @inline(.always)
    def cell(self, place: Int) -> Int:
        return Int(self.pad.unsafe_load(self.op + place))

    @inline(.always)
    def listed(self, place: Int, index: Int) -> Int:
        return Int(at[Int32](self.fact(place)).unsafe_load(index))

    @inline(.always)
    def turn_to(mut self, number: Int, packed: Bool):
        self.op = (number - self.first + 1) * CELLS
        self.target = self.cell(1) + self.index * self.span
        self.source = self.cell(2) + self.index * self.span
        self.width = self.cell(4)
        self.size = self.cell(5)
        self.melts = packed and self.cell(11) != 0

    @inline(.always)
    def put(self, step: Int, part: Four):
        if self.melts:
            self.send(self.cell(11), self.width, step, part, self.cell(12))
            return
        at[Float32](self.target + step * 4).unsafe_store[alignment=16](0, part)

    @inline(.always)
    def send(
        self, target: Int, size: Int, step: Int, part: Four, weighed: Int
    ):
        pack(target, size // 32, self.index, step, part)
        if weighed != 0:
            tally(
                target + self.fact(14) * size * 2, size // 32, self.index,
                step, part,
            )

    @inline(.always)
    def take(self, step: Int) -> Four:
        return four(self.source + step * 4)

    @inline(.always)
    def sum(self, part: Four, lanes: Int) -> Float32:
        var total = part
        comptime for bit in range(5):
            total += neighbour[1 << bit](total)
        var result = total.reduce_add()
        if lanes == WARP:
            return result
        var shared = stack_allocation[
            PARTS, Float32, address_space=AddressSpace.shared
        ]()
        if self.lane % WARP == 0:
            shared.unsafe_store(self.lane // WARP, result)
        settle()
        result = 0
        comptime for part in range(PARTS):
            result += shared.unsafe_load(part)
        settle()
        return result

    @inline(.always)
    def level(self, code: Int):
        var lanes = WARP if self.size <= WARP * 4 else LANES
        var own = self.lane % lanes * 4
        var gains = self.cell(8)
        for part in range(
            self.lane // lanes * self.size,
            self.width,
            LANES // lanes * self.size,
        ):
            var middle = Float32(0)
            if code == CENTER:
                var total = Four(0)
                for step in range(own, self.size, lanes * 4):
                    total += self.take(part + step)
                middle = self.sum(total, lanes) / Float32(self.size)
            var total = Four(0)
            for step in range(own, self.size, lanes * 4):
                var value = self.take(part + step) - middle
                total = value.fma(value, total)
            var mass = self.sum(total, lanes)
            if code != UNIT:
                mass /= Float32(self.size)
            var scale = 1 / sqrt(mass + self.epsilon)
            for step in range(own, self.size, lanes * 4):
                var value = (self.take(part + step) - middle) * scale
                if code != UNIT:
                    value *= four(gains + step * 4)
                self.put(part + step, value)

    @inline(.always)
    def rotate(self):
        var head_width = self.fact(12)
        var turn = self.fact(13)
        var half = turn // 2
        var angles = (
            self.fact(4)
            + (self.cell(6) * self.fact(14) + self.index) * turn * 4
        )
        for step in range(self.lane * 4, self.width, LEAP):
            var column = step % head_width
            if column >= turn:
                self.put(step, self.take(step))
            elif self.size == 1:
                var part = self.take(step)
                var cosines = at[Float32](angles + column * 2).unsafe_load[
                    width=2, alignment=8
                ]()
                var sines = at[Float32](
                    angles + (half + column // 2) * 4
                ).unsafe_load[width=2, alignment=8]()
                self.put(
                    step,
                    Four(
                        part[0] * cosines[0] - part[1] * sines[0],
                        part[1] * cosines[0] + part[0] * sines[0],
                        part[2] * cosines[1] - part[3] * sines[1],
                        part[3] * cosines[1] + part[2] * sines[1],
                    ),
                )
            elif column < half:
                var left = self.take(step)
                var right = self.take(step + half)
                var cosines = four(angles + column * 4)
                var sines = four(angles + (half + column) * 4)
                self.put(step, left * cosines - right * sines)
                self.put(step + half, right * cosines + left * sines)

    @inline(.always)
    def slot(self, index: Int) -> Int:
        return self.listed(3, index)

    @inline(.always)
    def memory(self) -> Int:
        return self.cell(7) + self.slot(self.index) * self.fact(9)

    @inline(.always)
    def store(self):
        var head_width = self.fact(12)
        var context = self.fact(10)
        var position = self.listed(2, self.index)
        var keys = self.memory()
        var values = keys + self.fact(11) * context * head_width * 2
        var other = self.cell(3) + self.index * self.span
        for step in range(self.lane * 4, self.width, LEAP):
            var place = (
                (step // head_width * context + position) * head_width
                + step % head_width
            ) * 2
            at[Float16](keys + place).unsafe_store[alignment=8](
                0, self.take(step).cast[DType.float16]()
            )
            at[Float16](values + place).unsafe_store[alignment=8](
                0, four(other + step * 4).cast[DType.float16]()
            )

    @inline(.always)
    def past(self, back: Int) -> Int:
        var slot = self.slot(self.index)
        var step = 0
        while (
            step < back
            and self.index > step
            and self.slot(self.index - step - 1) == slot
        ):
            step += 1
        if step == back:
            return self.source - back * self.span
        if self.listed(2, self.index) < back:
            return 0
        return self.memory() + (self.size - 1 - back + step) * self.width * 4

    @inline(.always)
    def window(self):
        var weights = self.cell(8)
        var sources = Array[Int, TAPS](fill=0)
        for turn in range(self.size):
            sources[turn] = self.past(self.size - 1 - turn)
        for step in range(self.lane * 4, self.width, LEAP):
            var total = Four(0)
            comptime for turn in range(TAPS):
                if turn < self.size and sources[turn] != 0:
                    total = four(sources[turn] + step * 4).fma(
                        four(weights + (turn * self.width + step) * 4), total
                    )
            self.put(step, total)

    @inline(.always)
    def keep(self):
        if self.index + 1 < self.count and self.slot(
            self.index + 1
        ) == self.slot(self.index):
            return
        for turn in range(self.size - 1):
            var source = self.past(self.size - 2 - turn)
            var target = self.memory() + turn * self.width * 4
            for step in range(self.lane * 4, self.width, LEAP):
                var part = Four(0)
                if source != 0:
                    part = four(source + step * 4)
                at[Float32](target + step * 4).unsafe_store[alignment=16](
                    0, part
                )

    @inline(.always)
    def embed(self):
        var token = self.listed(0, self.index)
        if token < 0:
            token = self.listed(1, -1 - token)
        for column in range(self.lane, self.width, LANES):
            at[Float32](self.target).unsafe_store(
                column,
                exact(
                    self.fact(5), self.fact(6), self.width, token, column
                ),
            )

    @inline(.always)
    def fill(self, packed: Int):
        if packed == 0 and self.cell(10) != 0:
            return
        var target = self.cell(1)
        for step in range(self.lane * 4, self.size, LEAP):
            var part = self.take(step)
            if packed != 0:
                self.send(target, self.size, step, part, self.cell(12))
            else:
                at[Float32](
                    target + (self.index * self.size + step) * 4
                ).unsafe_store[alignment=16](0, part)

    @inline(.always)
    def reshape(self, code: Int):
        var factor = bitcast[DType.float32](UInt32(self.cell(9)))
        var weights = self.cell(8)
        var other = weights if weights != 0 else self.cell(
            3
        ) + self.index * self.span
        var paired = code == ADD or code == TIMES or code == GATED
        for step in range(self.lane * 4, self.width, LEAP):
            var second = Four(0)
            if paired:
                second = four(other + step * 4)
            self.put(step, bend(code, self.take(step), second, factor))

    @inline(.always)
    def gather(self):
        var skip = self.cell(6)
        for step in range(self.lane * 4, self.width, LEAP):
            self.put(
                step, self.take(step // self.size * skip + step % self.size)
            )


@export
def play(
    board: Int, first: Int, last: Int, span: Int, count: Int, packed: Int,
    epsilon: Float32,
) abi("C"):
    var player = Player(board, first, last, span, count, epsilon)
    for number in range(first, last):
        if player.melts:
            player.melts = False
            continue
        player.turn_to(number, packed != 0)
        var code = player.cell(0)
        var need = skill(code)
        if KIND & LEVELS and need == LEVELS:
            player.level(code)
        elif KIND & FILLS and need == FILLS:
            player.fill(packed)
        elif KIND & TURNS and need == TURNS:
            player.rotate()
        elif KIND & STORES and need == STORES:
            player.store()
        elif KIND & RARE and code == EMBED:
            player.embed()
        elif KIND & RARE and code == TAKE:
            player.gather()
        elif KIND & RARE and code == WINDOW:
            player.window()
        elif KIND & RARE and code == KEEP:
            player.keep()
        elif KIND & SHAPES:
            player.reshape(code)
        if number + 1 < last:
            settle()
