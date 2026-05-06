def invalid_model_error(path: String) -> Error:
    return Error("invalid model: " + path)


def backend_error(message: String) -> Error:
    return Error(message)

