@fieldwise_init
struct BatchPolicy(ImplicitlyCopyable, Movable):
    var max_batch_size: Int
    var timeout_ms: Float64

    def is_full(self, size: Int) -> Bool:
        return size >= self.max_batch_size


struct BatchQueue(Movable):
    var policy: BatchPolicy
    var size: Int

    def __init__(out self, policy: BatchPolicy):
        self.policy = policy
        self.size = 0

    def push(mut self):
        self.size += 1

    def reset(mut self):
        self.size = 0

    def ready(self) -> Bool:
        return self.policy.is_full(self.size)

