"""The grid ONNX wire protocol. Never pass submitted files to an execution provider."""

from base64 import b64encode, b64decode
from functools import lru_cache
import math

import numpy as np
import onnx
from onnx import TensorProto as T, AttributeProto as A

from engine.grid import ACTIONS

LIMIT = 64 * 1024
MAX_MEMORY = 256
MAX_NODES = 256
MAX_ELEMENTS = 131072
MAX_WORK = 2_000_000
TYPES = {T.FLOAT: np.float32, T.INT64: np.int64, T.BOOL: np.bool_}
BINARY = dict(
    Add=np.add,
    Sub=np.subtract,
    Mul=np.multiply,
    Div=np.divide,
    Greater=np.greater,
    Less=np.less,
    Equal=np.equal,
    And=np.logical_and,
    Or=np.logical_or,
)
UNARY = dict(
    Tanh=np.tanh,
    Relu=lambda a: np.maximum(a, np.zeros_like(a)),
    Sigmoid=lambda a: 1 / (1 + np.exp(-a)),
    Abs=np.abs,
    Neg=np.negative,
    Identity=np.asarray,
    Not=np.logical_not,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def size(shape):
    count = math.prod(shape)
    require(
        len(shape) <= 5
        and all(0 <= x <= MAX_ELEMENTS for x in shape)
        and math.prod(max(x, 1) for x in shape) <= MAX_ELEMENTS,
        "Tensor exceeds the grid model budget",
    )
    return count


def tensor(t):
    """Inline numeric constants only. Never resolve a path or allocate from unchecked dimensions."""
    shape = tuple(t.dims)
    count = size(shape)
    require(
        t.data_type in TYPES
        and not t.external_data
        and not t.data_location
        and not t.HasField("segment"),
        "Only inline float32, int64 and bool constants are allowed",
    )
    dtype = TYPES[t.data_type]
    if t.raw_data:
        data = np.frombuffer(t.raw_data, dtype=np.dtype(dtype).newbyteorder("<"))
    else:
        values = {T.FLOAT: t.float_data, T.INT64: t.int64_data, T.BOOL: t.int32_data}
        data = np.asarray(values[t.data_type], dtype=dtype)
    require(data.size == count and np.isfinite(data).all(), "Invalid ONNX constant")
    return data.reshape(shape)


def dims(spec):
    return tuple(d.dim_value for d in spec.type.tensor_type.shape.dim)


def _axis(x, n):
    require(-n <= x < n, "Invalid tensor axis")
    return x % n


def operation(node, values, constants):
    """Compile a fixed-shape, side-effect-free instruction with a bounded output."""
    op = node.op_type
    args = [values[key] for key in node.input]
    attr = {}
    for item in node.attribute:
        require(
            item.name not in attr and item.type in (A.INT, A.INTS, A.FLOAT, A.TENSOR),
            "Unsupported ONNX attribute",
        )
        attr[item.name] = onnx.helper.get_attribute_value(item)

    def fixed(i):
        require(
            node.input[i] in constants and args[i].dtype == np.int64,
            "Supply static integer axes or shape",
        )
        return args[i]

    work = 0
    if op == "Constant":
        require(not args, "Unexpected constant inputs")
        value = tensor(attr.pop("value"))
        fn = lambda: value
    elif op in UNARY:
        require(len(args) == 1, "Expected one input")
        fn = UNARY[op]
    elif op in (*BINARY, "Where"):
        size(np.broadcast_shapes(*(a.shape for a in args)))
        if op == "Where":
            require(
                len(args) == 3
                and args[0].dtype == np.bool_
                and args[1].dtype == args[2].dtype,
                "Where requires a Boolean mask and matching values",
            )
            fn = np.where
        else:
            require(
                len(args) == 2 and args[0].dtype == args[1].dtype,
                "Binary operand types must match",
            )
            if op == "Div":
                require(args[0].dtype == np.float32, "Div requires float32")
            fn = BINARY[op]
    elif op == "Shape":
        shape = np.array(args[0].shape, np.int64)
        shape = shape[attr.pop("start", 0) : attr.pop("end", None)]
        fn = lambda x: shape
    elif op == "Cast":
        dtype = TYPES[attr.pop("to")]
        fn = lambda a: a.astype(dtype)
    elif op in ("MatMul", "Gemm"):
        a, b = args[:2]
        require(
            a.dtype == b.dtype == np.float32 and 1 <= a.ndim <= 5 and 1 <= b.ndim <= 2,
            "Use float32 tensors with a vector or matrix on the right",
        )
        ta = attr.pop("transA", 0)
        tb = attr.pop("transB", 0)
        a, b = (a.T if ta else a), (b.T if tb else b)
        require(a.shape[-1] == b.shape[0], "Matrix dimensions must agree")
        out = a.shape[:-1] + b.shape[1:]
        work = size(out) * a.shape[-1]
        require(work <= MAX_WORK, "Matrix product exceeds the inference budget")
        if op == "Gemm":
            alpha, beta = attr.pop("alpha", 1.0), attr.pop("beta", 1.0)
            require(a.ndim == b.ndim == 2 and len(args) in (2, 3), "Invalid Gemm")
            if len(args) == 3:
                require(
                    np.broadcast_shapes(out, args[2].shape) == out, "Invalid Gemm bias"
                )
            fn = lambda x, y, c=0: (
                alpha * ((x.T if ta else x) @ (y.T if tb else y)) + beta * c
            )
        else:
            require(not ta and not tb, "Invalid MatMul attributes")
            fn = lambda x, y: x @ y
    elif op == "Transpose":
        perm = attr.pop("perm", None)
        fn = lambda x: x.transpose(perm) if perm is not None else x.T
    elif op == "Reshape":
        shape = tuple(map(int, fixed(1).tolist()))
        require(
            attr.pop("allowzero", 0) == 0
            and len(shape) <= 5
            and all(-1 <= n <= MAX_ELEMENTS for n in shape),
            "Invalid reshape",
        )
        shape = tuple(n if n else args[0].shape[i] for i, n in enumerate(shape))
        fn = lambda x, _: x.reshape(shape)
    elif op == "Flatten":
        axis = attr.pop("axis", 1)
        shape = args[0].shape
        require(-len(shape) <= axis <= len(shape), "Invalid flatten axis")
        fn = lambda x: x.reshape(math.prod(shape[:axis]), -1)
    elif op in ("Squeeze", "Unsqueeze"):
        axes = tuple(fixed(1).tolist()) if len(args) == 2 else None
        if op == "Unsqueeze":
            require(axes is not None and len(axes) <= 5, "Invalid axes")
            fn = lambda x, _: np.expand_dims(x, axes)
        else:
            fn = lambda x, *_: np.squeeze(x, axis=axes)
    elif op == "Concat":
        axis = attr.pop("axis")
        require(
            sum(x.size for x in args) <= MAX_ELEMENTS,
            "Concatenation exceeds the model budget",
        )
        fn = lambda *xs: np.concatenate(xs, axis=axis)
    elif op == "Gather":
        require(args[1].dtype == np.int64, "Gather indices must be int64")
        axis = _axis(attr.pop("axis", 0), args[0].ndim)
        size(args[0].shape[:axis] + args[1].shape + args[0].shape[axis + 1 :])
        fn = lambda x, i: np.take(x, i, axis=axis)
    elif op == "Slice":
        starts, ends = fixed(1), fixed(2)
        axes = fixed(3) if len(args) >= 4 else range(len(starts))
        strides = fixed(4) if len(args) == 5 else [1] * len(starts)
        slices = [slice(None)] * args[0].ndim
        for start, end, axis, stride in zip(starts, ends, axes, strides, strict=True):
            slices[axis] = slice(int(start), int(end), int(stride))
        fn = lambda x, *_: x[tuple(slices)]
    elif op in ("ReduceSum", "ReduceMean", "ReduceMax"):
        axes = fixed(1).tolist() if len(args) == 2 else attr.pop("axes", None)
        axes = tuple(axes) if axes else None
        keep = bool(attr.pop("keepdims", 1))
        reduce = dict(ReduceMean=np.mean, ReduceMax=np.max, ReduceSum=np.sum)[op]
        fn = lambda x, *_: reduce(x, axis=axes, keepdims=keep)
    elif op == "Softmax":
        axis = _axis(attr.pop("axis", -1), args[0].ndim)

        def fn(x):
            weights = np.exp(x - x.max(axis=axis, keepdims=True))
            return weights / weights.sum(axis=axis, keepdims=True)
    else:
        raise ValueError(f"Unsupported grid operator {op}")
    require(not attr, f"Unsupported attributes for {op}")
    result = np.asarray(fn(*args))
    work += size(result.shape) + sum(a.size for a in args)
    require(
        result.dtype in TYPES.values() and np.isfinite(result).all(),
        f"Invalid {op} result",
    )
    return fn, result, work


class Program:
    """Immutable instruction sequence. Player memory belongs to each match, never this cache."""

    def __init__(self, raw):
        from .grid_observation import SHAPES

        model = onnx.load_model_from_string(raw)
        g = model.graph
        require(
            len(model.opset_import) == 1
            and not model.opset_import[0].domain
            and model.opset_import[0].version == 17
            and not model.functions
            and not model.training_info
            and not g.sparse_initializer,
            "Use standard ONNX opset 17",
        )
        require(0 < len(g.node) <= MAX_NODES, "Invalid number of ONNX operations")
        inputs = {v.name: v for v in g.input}
        require(
            len(inputs) == len(g.input) and set(inputs) == {*SHAPES, "memory"},
            "Expected board, entities, hand, global, legal and memory. Export a full-grid agent.",
        )
        (m,) = dims(inputs["memory"])
        require(1 <= m <= MAX_MEMORY, f"Use 1 to {MAX_MEMORY} memory values")
        self.memory = m
        self.shapes = {**SHAPES, "memory": (m,)}
        values = {}
        for key, shape in self.shapes.items():
            dtype = T.BOOL if key == "legal" else T.FLOAT
            require(
                inputs[key].type.tensor_type.elem_type == dtype
                and dims(inputs[key]) == shape,
                f"Expected {key} shape {shape}",
            )
            values[key] = np.zeros(shape, TYPES[dtype])
        values["legal"][0] = True
        self.outputs = {"logits": (ACTIONS,), "next_memory": (m,)}
        require(
            len(g.output) == 2
            and {v.name for v in g.output} == self.outputs.keys()
            and all(
                dims(v) == self.outputs[v.name]
                and v.type.tensor_type.elem_type == T.FLOAT
                for v in g.output
            ),
            "Return float32 logits[2561] and next_memory matching memory",
        )
        constants = set()
        work = 0
        for t in g.initializer:
            require(t.name and t.name not in values, "Duplicate tensor")
            values[t.name] = tensor(t)
            constants.add(t.name)
        self.instructions = {}
        self.branches = set()
        self.params = {k: values[k] for k in constants}
        for node in g.node:
            require(
                not node.domain
                and len(node.output) == 1
                and node.output[0]
                and node.output[0] not in values,
                "Expected a single new output per standard operator",
            )
            name = node.output[0]
            fn, result, charge = operation(node, values, constants)
            work += charge
            require(work <= MAX_WORK, "Grid model exceeds per-decision work limit")
            values[name] = result
            if node.op_type == "Shape" or all(k in constants for k in node.input):
                constants.add(name)
                self.params[name] = result
            else:
                self.instructions[name] = (fn, tuple(node.input))
                if (
                    node.op_type == "Where"
                    and values[node.input[0]].ndim == 0
                    and all(values[k].shape == result.shape for k in node.input[1:])
                ):
                    self.branches.add(name)
        self.check(values)
        # Schema checking runs only after the bounded pass has rejected external
        # data, subgraphs and unsupported operations. Never invoke ONNX Runtime.
        onnx.checker.check_model(model)
        self.work = work

    def check(self, values):
        for key, shape in self.outputs.items():
            v = values[key]
            require(
                v.dtype == np.float32 and v.shape == shape and np.isfinite(v).all(),
                f"Invalid or non-finite model output {key}",
            )
        return values["logits"], values["next_memory"]

    def _read(self, key, values):
        # A scalar Where selects an entire plan. Both paths count toward the
        # static graph limits. Reuse dependencies also required by next_memory.
        if key not in values:
            fn, keys = self.instructions[key]
            if key in self.branches:
                chosen = keys[1] if self._read(keys[0], values) else keys[2]
                value = self._read(chosen, values)
            else:
                value = np.asarray(fn(*(self._read(k, values) for k in keys)))
            values[key] = value
        return values[key]

    def __call__(self, inputs):
        with np.errstate(all="ignore"):
            values = {**self.params, **inputs}
            for output in self.outputs:
                self._read(output, values)
            return self.check(values)


@lru_cache(maxsize=32)
def compile_model(raw):
    require(0 < len(raw) <= LIMIT, "Choose a full-grid ONNX model up to 64 KiB")
    try:
        with np.errstate(all="ignore"):
            return Program(raw)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Invalid full-grid ONNX model. Check the SDK export.") from exc


def decode(raw):
    raw = bytes(raw)
    compile_model(raw)
    return {"version": 3, "onnx": b64encode(raw).decode("ascii")}


def encode(policy):
    require(
        type(policy) is dict
        and policy.keys() == {"version", "onnx"}
        and policy["version"] == 3
        and type(policy["onnx"]) is str
        and len(policy["onnx"]) <= 4 * ((LIMIT + 2) // 3),
        "Expected an Arena full-grid ONNX model",
    )
    try:
        raw = b64decode(policy["onnx"], validate=True)
    except (ValueError, TypeError):
        raise ValueError("Invalid model data") from None
    compile_model(raw)
    return raw
