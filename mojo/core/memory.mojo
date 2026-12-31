from std.ffi import external_call

comptime PAGE = 4096
comptime HUGE = 2 << 20


@inline(.always)
def at[T: AnyType](address: Int) -> MutPointer[T, MutUntrackedOrigin]:
    return MutPointer[T, MutUntrackedOrigin](unsafe_from_address=address)


struct Region(Movable):
    var address: Int
    var length: Int
    var file: Bool

    def __init__(out self, length: Int, huge: Bool = False) raises:
        self.file = False
        self.length = (length + HUGE - 1) // HUGE * HUGE if huge else (
            length + PAGE - 1
        ) // PAGE * PAGE
        self.address = external_call["mojoserve_reserve", Int](
            self.length, Int32(1 if huge else 0)
        )
        if self.address == 0:
            raise Error("out of memory")

    def __init__(out self, *, file: String) raises:
        var path = file
        self.file = True
        self.length = 0
        self.address = external_call["mojoserve_map", Int](
            path.as_c_string_span(), Pointer(to=self.length)
        )
        if self.address == 0:
            raise Error("cannot open ", file)

    def __deinit__(deinit self):
        external_call["mojoserve_unmap", NoneType](
            self.address, self.length, Int32(1 if self.file else 0)
        )

    def release(self, offset: Int, length: Int):
        external_call["mojoserve_release", NoneType](
            self.address + offset, length, Int32(1 if self.file else 0)
        )

    def floats(self) -> MutPointer[Float32, MutUntrackedOrigin]:
        return at[Float32](self.address)
