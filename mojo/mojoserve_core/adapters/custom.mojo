struct CustomAdapter(Movable):
    def __init__(out self):
        pass

    def supports(self, path: String) -> Bool:
        return not path.endswith(".onnx") and not path.endswith(".pt") and not path.endswith(".pth")

