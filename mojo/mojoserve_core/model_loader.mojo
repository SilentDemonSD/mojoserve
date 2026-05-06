@fieldwise_init
struct ModelMetadata(Copyable, Movable):
    var path: String
    var format: String


def detect_format(path: String) -> String:
    if path.endswith(".onnx"):
        return "onnx"
    if path.endswith(".pt") or path.endswith(".pth"):
        return "pytorch"
    return "custom"


def load_metadata(path: String) -> ModelMetadata:
    return ModelMetadata(path.copy(), detect_format(path))

