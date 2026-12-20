"""Portable ONNX scorers for the two hosted policy families."""
from base64 import b64decode
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .policy import FEATURES, NETWORK_SHAPE, validate_policy


@lru_cache(maxsize=1)
def profiles():
    spec = json.loads(Path(__file__).with_name("onnx.json").read_text())
    if tuple(spec["features"]) != FEATURES or spec["hidden"] != NETWORK_SHAPE[1]:
        raise ValueError("Rebuild the ONNX profiles for this feature set")
    return [(b64decode(p["graph"]), p["fields"]) for p in spec["profiles"]]


def encode(policy):
    """Export a directly executable ONNX scorer. The arena owns legal masking and sampling."""
    validate_policy(policy)
    graph, fields = profiles()[policy["version"] - 1]
    if policy["version"] == 1:
        values = dict(weights=[policy["weights"].get(name, 0) for name in FEATURES],
                      temperature=policy["temperature"])
    else:
        values = dict(kernel=policy["network"][:-1], readout=policy["network"][-1], steps=policy["steps"])
    raw = bytearray(graph)
    for name, field in fields.items():
        array = np.asarray(values[name], dtype=field["dtype"])
        if array.size != field["count"]:
            raise ValueError("Unexpected ONNX initializer shape")
        start = field["offset"]
        raw[start:start + array.nbytes] = array.tobytes()
    return bytes(raw)


def decode(raw):
    """Accept only exact SDK graphs. Inspect bounded numeric slots, never execute the model."""
    for graph, fields in profiles():
        if len(raw) != len(graph):
            continue
        clean = bytearray(raw)
        values = {}
        for name, field in fields.items():
            start = field["offset"]
            array = np.frombuffer(raw, field["dtype"], count=field["count"], offset=start)
            values[name] = array
            clean[start:start + array.nbytes] = bytes(array.nbytes)
        if clean != graph:
            continue
        if "weights" in values:
            return validate_policy(dict(version=1, temperature=values["temperature"].item(),
                                        weights=dict(zip(FEATURES, values["weights"].tolist(), strict=True))))
        rows = values["kernel"].reshape(-1, NETWORK_SHAPE[1]).tolist()
        return validate_policy(dict(version=2, steps=values["steps"].item(),
                                    network=rows + [values["readout"].tolist()]))
    raise ValueError("Unsupported ONNX graph. Export a linear or diffusion model with the Arena SDK.")
