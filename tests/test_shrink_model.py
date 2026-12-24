import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from tools.shrink_model import shrink


def test_weights_stored_as_float16_compute_unchanged():
    weight = np.linspace(-1, 1, 64, dtype=np.float32).reshape(8, 8)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])],
        initializer=[numpy_helper.from_array(weight, "w")],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    small, converted = shrink(model, min_elements=16)
    assert converted == 1
    assert small.graph.initializer[0].data_type == TensorProto.FLOAT16
    assert small.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT

    x = np.ones((1, 8), np.float32)
    run = lambda m: ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"x": x}
    )[0]
    assert np.allclose(run(model), run(small), atol=1e-3)
    untouched, none = shrink(model, min_elements=1000)
    assert none == 0 and untouched.graph.initializer[0].data_type == TensorProto.FLOAT
    onnx.checker.check_model(small)
