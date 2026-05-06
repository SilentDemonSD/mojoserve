struct PyTorchAdapter(Movable):
    def __init__(out self):
        pass

    def supports(self, path: String) -> Bool:
        return path.endswith(".pt") or path.endswith(".pth")

