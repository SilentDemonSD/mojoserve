from std.sys import size_of

from .memory import Region, at

comptime F32 = 0
comptime F16 = 1
comptime Q4_0 = 2
comptime Q4_1 = 3
comptime Q5_0 = 6
comptime Q5_1 = 7
comptime Q8_0 = 8
comptime Q4_K = 12
comptime Q5_K = 13
comptime Q6_K = 14
comptime BF16 = 30
comptime LARGEST = 1 << 28


@fieldwise_init
struct Tensor(Copyable):
    var kind: Int
    var rows: Int
    var cols: Int
    var address: Int


@fieldwise_init
struct Items(Copyable):
    var kind: Int
    var count: Int
    var address: Int


struct Cursor(Copyable):
    var address: Int
    var end: Int

    def __init__(out self, address: Int, end: Int):
        self.address = address
        self.end = end

    def take[T: DType](mut self) raises -> Scalar[T]:
        var start = self.address
        self.skip(size_of[Scalar[T]]())
        return at[Scalar[T]](start).unsafe_load[alignment=1]()

    def skip(mut self, count: Int) raises:
        if count < 0 or count > self.end - self.address:
            raise Error("the model file is cut short or damaged")
        self.address += count

    def text(mut self) raises -> String:
        var length = Int(self.take[DType.uint64]())
        var start = self.address
        self.skip(length)
        return String(
            StringSpan(
                unsafe_from_utf8=Span(unsafe_ptr=at[Byte](start), length=length)
            )
        )

    def skip_text(mut self) raises:
        self.skip(Int(self.take[DType.uint64]()))


struct ModelFile(Movable):
    var region: Region
    var numbers: Dict[String, Float64]
    var texts: Dict[String, String]
    var lists: Dict[String, Items]
    var tensors: Dict[String, Tensor]

    def __init__(out self, path: String) raises:
        self.region = Region(file=path)
        self.numbers = Dict[String, Float64]()
        self.texts = Dict[String, String]()
        self.lists = Dict[String, Items]()
        self.tensors = Dict[String, Tensor]()
        var start = self.region.address
        var cursor = Cursor(start, start + self.region.length)
        if cursor.take[DType.uint32]() != 0x46554747:
            raise Error("not a GGUF model file: ", path)
        if cursor.take[DType.uint32]() < 2:
            raise Error("this GGUF version is too old")
        var tensor_count = Int(cursor.take[DType.uint64]())
        var value_count = Int(cursor.take[DType.uint64]())
        for _ in range(value_count):
            var key = cursor.text()
            self.read_value(key, Int(cursor.take[DType.uint32]()), cursor)
        self.read_tensors(tensor_count, cursor)

    def read_value(
        mut self, key: String, kind: Int, mut cursor: Cursor
    ) raises:
        if kind == 8:
            self.texts[key] = cursor.text()
        elif kind == 9:
            var inner = Int(cursor.take[DType.uint32]())
            var count = Int(cursor.take[DType.uint64]())
            if count < 0 or count > cursor.end - cursor.address:
                raise Error("the model file is cut short or damaged")
            self.lists[key] = Items(inner, count, cursor.address)
            if inner in (4, 5) and 0 < count <= 4096:
                self.read_same(key, count, cursor)
            if inner == 8:
                for _ in range(count):
                    cursor.skip_text()
            else:
                cursor.skip(count * Self.width(inner))
        else:
            self.numbers[key] = Self.number(kind, cursor)

    def read_same(mut self, key: String, count: Int, cursor: Cursor) raises:
        if count * 4 > cursor.end - cursor.address:
            raise Error("the model file is cut short or damaged")
        var values = at[Int32](cursor.address)
        var first = Int32(0)
        var gaps = "head_count" in key
        for index in range(count):
            var value = values.unsafe_load[alignment=1](index)
            if gaps and value == 0:
                continue
            if value != first and (first != 0 or (index > 0 and not gaps)):
                return
            first = value
        self.numbers[key] = Float64(first)

    @staticmethod
    def width(kind: Int) raises -> Int:
        if kind in (0, 1, 7):
            return 1
        if kind in (2, 3):
            return 2
        if kind in (4, 5, 6):
            return 4
        if kind in (10, 11, 12):
            return 8
        raise Error("unknown value type in the model file")

    @staticmethod
    def number(kind: Int, mut cursor: Cursor) raises -> Float64:
        if kind == 0 or kind == 7:
            return Float64(cursor.take[DType.uint8]())
        if kind == 1:
            return Float64(cursor.take[DType.int8]())
        if kind == 2:
            return Float64(cursor.take[DType.uint16]())
        if kind == 3:
            return Float64(cursor.take[DType.int16]())
        if kind == 4:
            return Float64(cursor.take[DType.uint32]())
        if kind == 5:
            return Float64(cursor.take[DType.int32]())
        if kind == 6:
            return Float64(cursor.take[DType.float32]())
        if kind == 10:
            return Float64(cursor.take[DType.uint64]())
        if kind == 11:
            return Float64(cursor.take[DType.int64]())
        if kind == 12:
            return cursor.take[DType.float64]()
        raise Error("unknown value type in the model file")

    def read_tensors(mut self, count: Int, mut cursor: Cursor) raises:
        var names = List[String]()
        for _ in range(count):
            var name = cursor.text()
            var dimensions = Int(cursor.take[DType.uint32]())
            var cols = Int(cursor.take[DType.uint64]())
            var rows = 1
            for _ in range(dimensions - 1):
                var size = Int(cursor.take[DType.uint64]())
                if not 0 < size <= LARGEST or not 0 < rows <= LARGEST:
                    raise Error("the model file is damaged: ", name)
                rows *= size
            var kind = Int(cursor.take[DType.uint32]())
            var offset = Int(cursor.take[DType.uint64]())
            if not 0 < cols <= LARGEST or not 0 < rows <= LARGEST:
                raise Error("the model file is damaged: ", name)
            self.tensors[name] = Tensor(kind, rows, cols, offset)
            names.append(name^)
        var alignment = Int(self.numbers.get("general.alignment", 32.0))
        if alignment < 1:
            raise Error("the model file is damaged")
        var base = self.region.address
        var data = (
            (cursor.address - base + alignment - 1) // alignment * alignment
        )
        for name in names:
            var tensor = self.tensors[name].copy()
            var size = Self.row_bytes(tensor.kind, tensor.cols) * tensor.rows
            if (
                not 0 <= tensor.address <= self.region.length
                or data + tensor.address + size > self.region.length
            ):
                raise Error("the model file is cut short: ", name)
            tensor.address += base + data
            self.tensors[name] = tensor^

    @staticmethod
    def row_bytes(kind: Int, cols: Int) raises -> Int:
        if kind == F32:
            return cols * 4
        if kind == F16 or kind == BF16:
            return cols * 2
        if kind == Q4_0:
            return cols // 32 * 18
        if kind == Q8_0:
            return cols // 32 * 34
        if kind == Q4_1:
            return cols // 32 * 20
        if kind == Q5_0:
            return cols // 32 * 22
        if kind == Q5_1:
            return cols // 32 * 24
        if kind == Q4_K:
            return cols // 256 * 144
        if kind == Q5_K:
            return cols // 256 * 176
        if kind == Q6_K:
            return cols // 256 * 210
        raise Error(
            "unsupported weight format ", kind,
            ", use a Q4, Q5, Q6, Q8, F16 or BF16 GGUF file"
        )

    def tensor(self, name: String) raises -> Tensor:
        if name not in self.tensors:
            raise Error("the model file has no ", name)
        return self.tensors[name].copy()

    def number_of(self, key: String) raises -> Int:
        if key not in self.numbers:
            raise Error("the model file has no ", key)
        return Int(self.numbers[key])
