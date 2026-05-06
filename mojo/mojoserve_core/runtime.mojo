@fieldwise_init
struct RuntimeStats(ImplicitlyCopyable, Movable):
    var requests: Int
    var failures: Int
    var total_latency_ms: Float64


struct RuntimeHandle(Movable):
    var stats: RuntimeStats

    def __init__(out self):
        self.stats = RuntimeStats(0, 0, 0.0)

    def record_success(mut self, latency_ms: Float64):
        self.stats.requests += 1
        self.stats.total_latency_ms += latency_ms

    def record_failure(mut self):
        self.stats.requests += 1
        self.stats.failures += 1

    def mean_latency_ms(self) -> Float64:
        if self.stats.requests == 0:
            return 0.0
        return self.stats.total_latency_ms / Float64(self.stats.requests)

