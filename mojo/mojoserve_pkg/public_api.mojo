from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder


@export
def PyInit_mojoserve_native() -> PythonObject:
    try:
        var module = PythonModuleBuilder("mojoserve_native")
        module.def_function[predict_identity]("predict_identity")
        return module.finalize()
    except e:
        abort(String("failed to create mojoserve_native module: ", e))


def predict_identity(payload: PythonObject) raises -> PythonObject:
    # Bridge placeholder. The real extension will route into mojoserve_core.Engine.
    return payload

