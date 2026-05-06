# MojoServe Architecture

MojoServe should be built as a serious inference platform with a simple public interface and a performance-focused internal runtime. The guiding rule is: Python is the facade, Mojo is the engine.

## 1. System Shape

The request path is intentionally narrow:

```text
Client
  -> Python HTTP or Python local API
  -> validation and request normalization
  -> backend wrapper
  -> Mojo native extension
  -> Mojo runtime scheduler
  -> Mojo batch executor
  -> model adapter
  -> tensor/preprocess/postprocess hot paths
  -> response with output and timing metadata
```

Python should stay responsible for the things it is excellent at: developer ergonomics, ecosystem integration, HTTP handling, schema validation, logging, and packaging. Mojo should own the parts that need predictable latency, low allocation pressure, SIMD, parallelism, and future accelerator support.

## 2. Repository Structure

```text
mojoserve/
  README.md
  LICENSE
  pyproject.toml
  pixi.toml
  .gitignore
  assets/
  benchmarks/
  configs/
  deployment/
  docker/
  docs/
  examples/
  scripts/
  tests/
  mojo/
    mojoserve_core/
      __init__.mojo
      engine.mojo
      runtime.mojo
      batching.mojo
      scheduler.mojo
      tensor_ops.mojo
      preprocess.mojo
      postprocess.mojo
      model_loader.mojo
      memory.mojo
      profiling.mojo
      errors.mojo
      utils.mojo
      adapters/
        __init__.mojo
        onnx.mojo
        pytorch.mojo
        custom.mojo
    mojoserve_pkg/
      __init__.mojo
      public_api.mojo
  src/
    mojoserve/
      __init__.py
      cli.py
      server.py
      client.py
      config.py
      schema.py
      logger.py
      exceptions.py
      middleware.py
      settings.py
      lifecycle.py
      inference.py
      wrappers/
      integrations/
      api/
        routes.py
        models.py
        dependencies.py
        health.py
```

Top-level files exist for packaging and adoption. `pyproject.toml` is the Python package contract. `pixi.toml` is the reproducible Mojo/Python development environment. `docker/` and `deployment/` keep operational artifacts out of application code. `configs/` stores copyable runtime defaults. `benchmarks/` isolates performance tooling from unit tests. `examples/` gives developers immediate usage patterns. `assets/` is reserved for diagrams, logos, and benchmark screenshots. `scripts/` should hold build helpers, especially native extension compilation.

## 3. Python Package Responsibilities

`src/mojoserve/__init__.py` exports the stable public API. Keep it small.

`inference.py` is the local developer facade. `InferenceServer.from_model("model.onnx")` should remain the default mental model.

`cli.py` owns commands:

- `mojoserve serve model.onnx`
- `mojoserve benchmark model.onnx`
- `mojoserve info`

`server.py`, `lifecycle.py`, `middleware.py`, and `api/` own HTTP serving. The app factory should accept a config object so tests, Docker, and CLI can all create the same app.

`schema.py` owns HTTP contracts. Keep these stable and version them before changing response shape.

`config.py` and `settings.py` split explicit runtime configuration from environment-backed settings.

`wrappers/` owns backend selection. This is the isolation point between Python and execution engines:

- `mojo_backend.py`: production target.
- `onnxruntime_backend.py`: practical MVP backend while Mojo-native ONNX support matures.
- `python_backend.py`: contract-test fallback only.

## 4. Mojo Package Responsibilities

`mojoserve_core` is the internal performance package. It should not know about FastAPI, Typer, HTTP, or Pydantic.

`engine.mojo` is the orchestration entrypoint. It owns model handles, runtime config, and calls into batching, scheduler, adapters, and tensor ops.

`runtime.mojo` owns runtime state and execution counters.

`batching.mojo` owns batch policy and queue mechanics. It should eventually support dynamic batching with a small deadline window.

`scheduler.mojo` owns queue admission, worker state, and future priority scheduling.

`tensor_ops.mojo`, `preprocess.mojo`, and `postprocess.mojo` own hot-path operations that should not bounce through Python.

`model_loader.mojo` detects model format and creates adapter-specific metadata.

`memory.mojo` owns memory budgets, arenas, tensor buffers, and future zero-copy boundaries.

`profiling.mojo` owns precise runtime metrics close to the engine rather than relying only on Python timing.

`adapters/` contains model format support. ONNX is the MVP. PyTorch and custom adapters are reserved boundaries, not first-version commitments.

`mojoserve_pkg` is the Python extension package. Its job is to export a narrow native module, likely `mojoserve_native`, that Python can import. Do not put core runtime logic here; it should delegate to `mojoserve_core`.

## 5. Python to Mojo Interaction Strategy

The production target is a compiled Mojo Python extension module:

```text
Python InferenceServer
  -> MojoBackend
  -> import mojoserve_native
  -> mojoserve_native.Engine(model_path)
  -> Engine.predict(payload)
```

In early versions, use `mojo.importer` for development and a compiled shared library for releases. The bridge should expose a small API:

- `Engine(model_path: str, config: dict | object)`
- `predict(payload) -> dict`
- `profile() -> dict`
- `close() -> None`

Avoid a chatty boundary. Python should pass normalized request batches into Mojo and receive outputs plus metadata. Per-token, per-tensor, or per-layer crossing between Python and Mojo will erase performance gains.

## 6. Public API Design

The public API should stay minimal:

```python
from mojoserve import InferenceServer

server = InferenceServer.from_model("model.onnx")
result = server.predict({"input": [1, 2, 3, 4]})
```

Near-term additions should be conservative:

- `InferenceServer.from_config(config)`
- `server.predict_batch([...])`
- `server.profile()`
- `server.close()`

Avoid exposing internal scheduler, memory, or adapter classes in the public API until users need them.

## 7. CLI Design

`serve` should be boring and obvious:

```bash
mojoserve serve model.onnx --host 0.0.0.0 --port 8000
```

`benchmark` should work locally without starting a network server:

```bash
mojoserve benchmark model.onnx --requests 1000 --backend mojo
```

Future CLI commands:

- `mojoserve inspect model.onnx`
- `mojoserve warmup model.onnx`
- `mojoserve profile model.onnx --requests 1000`
- `mojoserve build-native`

Do not add cluster, Kubernetes, or registry commands in the MVP.

## 8. Runtime Execution Flow

For HTTP:

1. FastAPI receives JSON.
2. Pydantic validates the request.
3. Middleware records request-level timing.
4. `InferenceServer.predict()` records facade latency.
5. Backend wrapper forwards payload to Mojo.
6. Mojo scheduler admits the request.
7. Batcher groups compatible requests until full or timeout.
8. Adapter converts the batch into model runtime inputs.
9. Engine executes inference.
10. Postprocess returns JSON-compatible output and metrics.

For local Python usage, the flow skips HTTP but uses the same `InferenceServer` and backend wrapper.

## 9. Batching and Scheduling Strategy

The MVP should implement basic dynamic batching:

- One queue per loaded model.
- Batch deadline measured in milliseconds.
- Flush when `max_batch_size` is reached.
- Flush when oldest request exceeds `batch_timeout_ms`.
- Preserve request ordering in the response future mapping.

Do not overbuild the first scheduler. A single-model FIFO queue is enough. The second version can add priority classes, model-aware queues, CPU core pinning, and backpressure policies.

Backpressure should be explicit:

- Reject when queue is full.
- Return HTTP 429 or 503 with a clear error body.
- Expose queue depth in `/health` or `/metrics`.

## 10. Packaging Strategy

Python packaging should use `pyproject.toml` and a src-based layout. Publish the Python facade as `mojoserve`.

Mojo packaging should be handled by Pixi during development. Release packaging should eventually build the Mojo shared library during wheel creation, but that should wait until the native extension contract is stable.

Recommended release phases:

1. Python package with ONNX Runtime backend and Mojo stubs.
2. Developer-only Mojo extension via `mojo.importer`.
3. Platform-specific wheels bundling compiled native extension.
4. Optional GPU wheels or extras.

## 11. Deployment Strategy

MVP deployment should support:

- Local CLI.
- Docker container.
- Single-process HTTP server.
- Environment variables using `MOJOSERVE_` prefix.
- Read-only mounted model directory.

Avoid Kubernetes controllers, distributed coordination, service meshes, and model registries until the single-node serving story is excellent.

## 12. Docker Strategy

Use a Python runtime image for the first public container, with ONNX Runtime as the backend. Add a separate Mojo build image once native compilation is part of release.

Future Docker stages:

- `builder`: install Pixi, Mojo, compile `mojoserve_native`.
- `runtime`: copy Python package, native shared library, and minimal runtime deps.

The container entrypoint should remain:

```bash
mojoserve serve /models/model.onnx --host 0.0.0.0 --port 8000
```

## 13. Benchmark Strategy

Benchmarks should report:

- mean latency
- p50, p95, p99 latency
- throughput
- cold start load time
- warm inference latency
- batch size
- concurrency
- backend
- CPU model, core count, memory, OS

Keep benchmark scripts reproducible. Store benchmark result JSON under `reports/` locally and keep it gitignored.

Compare:

- Python fallback for contract overhead only.
- ONNX Runtime CPU baseline.
- Mojo native CPU path.
- Future GPU path.

## 14. Logging and Profiling Strategy

Python logs should handle:

- server startup
- model path
- selected backend
- request failures
- queue rejection
- load time

Mojo profiling should handle:

- queue wait time
- batch formation time
- preprocess time
- inference time
- postprocess time
- memory allocation counters

The response should include simple `latency_ms`. Detailed profiling should be opt-in to avoid noisy responses and overhead.

## 15. Testing Strategy

Use layered tests:

- Unit tests for config, schemas, backend selection, and client behavior.
- Contract tests for `InferenceServer.predict()`.
- HTTP tests with FastAPI test client.
- ONNX integration tests with a tiny generated model.
- Mojo unit tests for tensor ops, batching, scheduler, memory, and profiling.
- Benchmark smoke tests that assert output format, not speed.

Performance tests should not be normal CI blockers unless they use very loose regression thresholds on controlled hardware.

## 16. Future Scalability Strategy

Scale in this order:

1. Single model, single process.
2. Single model, multi-worker process strategy.
3. Multi-model local registry.
4. GPU execution backend.
5. Streaming responses for generative models.
6. Shared memory / zero-copy host tensors.
7. Distributed workers.
8. Cluster scheduling.

Distributed inference should not contaminate the MVP API. The local `InferenceServer` abstraction can later point at local or remote runtimes.

## 17. Performance Optimization Opportunities

High-value areas:

- Avoid Python/Mojo boundary crossings inside hot loops.
- Use batch-level calls instead of per-input calls.
- Normalize tensor memory layout once.
- Reuse buffers across requests.
- Add memory arenas for predictable allocation.
- Precompile shape-specialized paths.
- Add SIMD kernels for preprocess and postprocess.
- Track queue wait and inference separately.
- Keep JSON serialization out of runtime internals.

GPU integration should start behind the same engine interface, not as a separate public API.

## 18. Recommended Implementation Order

1. Stabilize Python package, config, CLI, and HTTP API.
2. Add robust ONNX Runtime backend for immediate usefulness.
3. Add tiny ONNX test model generation.
4. Implement local benchmark runner with p50/p95/p99.
5. Build `mojoserve_native` extension with identity prediction.
6. Replace identity path with Mojo batch/tensor primitives.
7. Add Mojo scheduler and batch executor.
8. Add native profiling events.
9. Add Docker image and release workflow.
10. Add GPU experiments only after CPU path is profiled.

## 19. Recommended MVP Scope

Include:

- ONNX support.
- Local inference.
- REST `/predict`.
- `/health`.
- CLI serving.
- CLI benchmark.
- Basic batching design and initial queue implementation.
- Latency measurement.
- Clean logging.
- Docker support.
- Config defaults.

Defer:

- Kubernetes.
- Distributed scheduling.
- Model registry.
- Auth.
- Streaming generation.
- GPU kernels.
- Dashboard.
- Complex plugin system.

## 20. Developer Experience and GitHub Appeal

Make the project attractive by giving developers useful proof quickly:

- One-command local server.
- One-file Python example.
- Clear benchmark output.
- Architecture diagram in README.
- Roadmap with honest status labels.
- Tiny ONNX fixture model for tests.
- Good issue templates.
- Badges only after CI exists.
- A `docs/native-extension.md` guide once Mojo build flow is real.
- Performance claims backed by reproducible benchmark scripts.

The most important trust signal is restraint. The project should not claim GPU or distributed performance before those paths exist. It should clearly state what is production-ready, what is experimental, and what is planned.

