@fieldwise_init
struct ProfileEvent(ImplicitlyCopyable, Movable):
    var latency_ms: Float64
    var batch_size: Int


def throughput_rps(requests: Int, elapsed_ms: Float64) -> Float64:
    if elapsed_ms <= 0.0:
        return 0.0
    return Float64(requests) / (elapsed_ms / 1000.0)

