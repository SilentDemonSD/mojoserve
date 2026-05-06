@fieldwise_init
struct OnnxAdapterConfig(ImplicitlyCopyable, Movable):
    var enable_graph_optimizations: Bool
    var prefer_static_shapes: Bool


struct OnnxAdapter(Movable):
    var config: OnnxAdapterConfig

    def __init__(out self, config: OnnxAdapterConfig):
        self.config = config

    def supports(self, path: String) -> Bool:
        return path.endswith(".onnx")

