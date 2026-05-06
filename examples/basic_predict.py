"""Use MojoServe from Python."""

from mojoserve import InferenceServer


server = InferenceServer.from_model("model.onnx", backend="python")
result = server.predict({"input": [1, 2, 3, 4]})
print(result)

