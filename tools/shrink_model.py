"""Halve an exported detector by storing its weights in float16.

Only the storage changes. Each large float32 weight becomes a float16 tensor followed by a Cast
back to float32, so every operation still runs in float32 on the CPU. The cost is rounding each
weight to about three significant digits. Compare the result with the original before shipping it:

    python tools/shrink_model.py model/symbols.onnx model-fp16/symbols.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def shrink(model: onnx.ModelProto, min_elements: int = 256) -> tuple[onnx.ModelProto, int]:
    """Return a copy with float16 weight storage and the number of tensors converted."""
    model = onnx.ModelProto.FromString(model.SerializeToString())
    graph = model.graph
    keep, casts, converted = [], [], 0
    for tensor in graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) < min_elements:
            keep.append(tensor)
            continue
        values = numpy_helper.to_array(tensor)
        if np.abs(values).max(initial=0) > np.finfo(np.float16).max:
            keep.append(tensor)  # would overflow float16
            continue
        stored = numpy_helper.from_array(values.astype(np.float16), tensor.name + "__fp16")
        keep.append(stored)
        casts.append(helper.make_node("Cast", [stored.name], [tensor.name], to=TensorProto.FLOAT))
        converted += 1
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes = casts + list(graph.node)  # casts first keeps the graph topologically sorted
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model, converted


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args(argv)
    model, converted = shrink(onnx.load(args.source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    before, after = args.source.stat().st_size, args.output.stat().st_size
    print(f"{converted} weight tensors stored as float16: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
