@fieldwise_init
struct EngineConfig(ImplicitlyCopyable, Movable):
    var max_batch_size: Int
    var batch_timeout_ms: Float64


struct MojoServeEngine(Movable):
    var model_path: String
    var config: EngineConfig

    def __init__(out self, var model_path: String, config: EngineConfig):
        self.model_path = model_path^
        self.config = config

    def predict_vector(self, values: List[Float64]) -> List[Float64]:
        # MVP placeholder: real model execution lands behind this method.
        return values.copy()

