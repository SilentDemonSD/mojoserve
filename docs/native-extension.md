# Native Extension Plan

MojoServe will expose Mojo runtime code to Python through a compiled extension named `mojoserve_native`.

Early development can use:

```python
import mojo.importer
import mojoserve_native
```

Release builds should compile `mojo/mojoserve_pkg/public_api.mojo` into a shared library and package it into the Python wheel. The extension module must keep a narrow API and delegate runtime work to `mojoserve_core`.

Planned bridge:

```python
engine = mojoserve_native.Engine("model.onnx", config)
engine.predict(batch)
engine.profile()
engine.close()
```

The bridge should exchange batch-level payloads, not individual tensor elements, to avoid Python/Mojo boundary overhead.

