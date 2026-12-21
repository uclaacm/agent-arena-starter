"""One competition policy type. Only binary full-grid ONNX crosses the upload boundary."""

from pathlib import Path

from .onnx_policy import decode, encode

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PUBLIC = ("random", "rush", "warden", "house")


def validate_policy(obj):
    encode(obj)
    return obj


def is_onnx_opponent(source):
    """The short name random consistently refers to the uniform legal-action bot."""
    return isinstance(source, (str, Path)) and (
        source in PUBLIC and source != "random" or Path(source).suffix.lower() == ".onnx"
    )


def read_policy(name):
    path = EXAMPLES / f"{name}.onnx" if name in PUBLIC else Path(name)
    from .entry import load_onnx

    return load_onnx(path)[1]


def examples():
    return {name: read_policy(name) for name in PUBLIC}


def variant(policy, lane):
    """Change the x-coordinate weight of a bundled player for event rehearsals."""
    import numpy as np
    import onnx
    from .grid_observation import BOARD

    model = onnx.load_model_from_string(encode(policy))
    (position,) = (t for t in model.graph.initializer if t.name == "position")
    weights = onnx.numpy_helper.to_array(position).copy()
    weights[BOARD.index("x")] = np.float32(lane)
    position.CopyFrom(onnx.numpy_helper.from_array(weights, "position"))
    return decode(model.SerializeToString())
