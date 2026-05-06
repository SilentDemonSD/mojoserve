@fieldwise_init
struct MemoryBudget(ImplicitlyCopyable, Movable):
    var arena_bytes: Int
    var max_tensor_bytes: Int

    def can_allocate(self, bytes: Int) -> Bool:
        return bytes <= self.max_tensor_bytes and bytes <= self.arena_bytes

