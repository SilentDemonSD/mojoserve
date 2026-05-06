from mojoserve import InferenceServer


def test_python_backend_predict_contract() -> None:
    server = InferenceServer.from_model("model.onnx", backend="python")

    result = server.predict({"input": [1, 2, 3, 4]})

    assert result["output"] == {"input": [1, 2, 3, 4]}
    assert result["latency_ms"] >= 0
    assert result["backend"] == "python"

