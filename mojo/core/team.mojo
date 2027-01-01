from std.atomic import Atomic
from std.ffi import external_call
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget

from .memory import Region, at

comptime LINE = 128
comptime SPINS = 4000


struct Team(Movable):
    var size: Int
    var board: Region
    var round: Int

    def __init__(out self, size: Int) raises:
        self.size = size
        self.board = Region(LINE * 4)
        self.round = 0

    @staticmethod
    @inline(.always)
    def read(board: Int, cell: Int) -> Int32:
        return Atomic[Int32].load(at[Int32](board + cell * LINE))

    @staticmethod
    @inline(.always)
    def meet(board: Int, size: Int):
        if size == 1:
            return
        var turn = Self.read(board, 1)
        if Atomic[Int32].fetch_add(at[Int32](board), Int32(1)) == Int32(size - 1):
            Atomic[Int32].store(at[Int32](board), Int32(0))
            _ = Atomic[Int32].fetch_add(at[Int32](board + LINE), Int32(1))
            return
        var spins = 0
        while Self.read(board, 1) == turn:
            Self.pause(spins)

    @staticmethod
    @inline(.always)
    def pause(mut spins: Int):
        Self.rest()
        spins += 1
        if spins % SPINS == 0:
            external_call["mojoserve_yield", NoneType]()

    @staticmethod
    @inline(.always)
    def rest():
        comptime if CompilationTarget.is_x86():
            llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()
        else:
            llvm_intrinsic["llvm.aarch64.hint", NoneType](Int32(1))

    @staticmethod
    def wait_for_work(board: Int, seen: Int32) -> Int32:
        var spins = 0
        while spins < SPINS * 8:
            var now = Self.read(board, 2)
            if now != seen:
                return now
            Self.rest()
            spins += 1
        while True:
            var now = Self.read(board, 2)
            if now != seen:
                return now
            external_call["mojoserve_sleep_on", NoneType](
                board + 2 * LINE, seen
            )

    def open(self):
        var cell = self.board.address + 2 * LINE
        _ = Atomic[Int32].fetch_add(at[Int32](cell), Int32(1))
        external_call["mojoserve_wake", NoneType](cell)

    @inline(.always)
    def claim(self, counter: Int, size: Int) -> Int:
        var cell = at[Int64](counter)
        var turn = Int64(Self.read(self.board.address, 2)) << 24
        var seen = Atomic[Int64].load(cell)
        while seen >> 24 << 24 != turn:
            if Atomic[Int64].compare_exchange(cell, seen, turn + Int64(size)):
                return 0
        return Int(Atomic[Int64].fetch_add(cell, Int64(size)) - turn)

    @staticmethod
    @inline(.always)
    def share(count: Int, thread: Int, threads: Int) -> Tuple[Int, Int]:
        return (count * thread // threads, count * (thread + 1) // threads)
