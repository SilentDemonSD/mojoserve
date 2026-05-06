from pathlib import Path

from mojoserve.config import MojoServeConfig


def test_config_from_model() -> None:
    config = MojoServeConfig.from_model("model.onnx", backend="python", max_batch_size=4)

    assert config.model_path == Path("model.onnx")
    assert config.backend == "python"
    assert config.max_batch_size == 4


def test_config_validation_rejects_invalid_batch_size() -> None:
    config = MojoServeConfig.from_model("model.onnx", max_batch_size=0)

    try:
        config.validate_runtime()
    except ValueError as exc:
        assert "max_batch_size" in str(exc)
    else:
        raise AssertionError("expected ValueError")

