"""Local export and inspection use the same bounded interpreter as the judge."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True)
class ModelReport:
    path: Path
    size_bytes: int
    memory: int
    interval_seconds: float
    max_decisions: int
    work: int
    self_play_ticks: int | None = None

    def __str__(self):
        from training.onnx_policy import LIMIT, MAX_WORK

        status = (
            "Structure checked. Self-play pending."
            if self.self_play_ticks is None
            else f"Local self-play passed in {self.self_play_ticks} ticks."
        )
        return (
            f"{status} {self.path} ({self.size_bytes:,}/{LIMIT:,} bytes, "
            f"{self.work:,}/{MAX_WORK:,} static work units). Full grid, "
            f"{self.memory} memory values, one opportunity every {self.interval_seconds:g} s, "
            f"up to {self.max_decisions} decisions per game."
        )


def _inspect(path):
    """Bind the report and policy to the same bytes, even if the file changes."""
    from training.entry import load_onnx
    from training.onnx_policy import compile_model
    from engine.compute import BUDGET
    from orchestrator.settings import SETTINGS

    path = Path(path)
    raw, policy = load_onnx(path)
    interval = SETTINGS.poll_every_n_ticks / SETTINGS.ticks_per_second
    program = compile_model(raw)
    return ModelReport(path, len(raw), program.memory, interval, BUDGET, program.work), policy


def check_onnx(path):
    """Check the graph and input/output contract without simulating a game."""
    return _inspect(path)[0]


def preflight_onnx(path):
    """Run the same seed-zero self-play as ranked validation, entirely offline."""
    from training import play_match
    from training.decision import InvalidDecision

    report, policy = _inspect(path)
    try:
        _, frames = play_match(policy, policy, 0, combat="grid", final_only=True)
    except InvalidDecision as exc:
        raise ValueError(
            "A decision failed during self-play. Check that logits and memory "
            "stay finite across turns and that every index stays in range."
        ) from exc
    if not frames or not frames[-1].get("game_over") or "forfeit" in frames[-1]:
        raise ValueError("Self-play did not finish normally.")
    return replace(report, self_play_ticks=frames[-1]["tick"])


def serialize(model, *, memory_size=None):
    """Export forward(board, entities, hand, globals, legal, memory) with static dimensions."""
    import io
    from copy import deepcopy
    import numpy as np
    import onnx
    import torch
    from training.grid_observation import SHAPES
    from training.onnx_policy import MAX_MEMORY, compile_model

    length = getattr(model, "memory_size", None) if memory_size is None else memory_size
    if type(length) is not int or not 1 <= length <= MAX_MEMORY:
        raise ValueError(f"Set memory_size to an integer from 1 to {MAX_MEMORY}")
    shapes = {**SHAPES, "memory": (length,)}
    model = deepcopy(model).cpu().eval()
    args = {
        k: torch.zeros(v, dtype=torch.bool if k == "legal" else torch.float32)
        for k, v in shapes.items()
    }
    args["legal"][0] = True
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            model,
            tuple(args.values()),
            buf,
            input_names=list(args),
            output_names=["logits", "next_memory"],
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
    file = onnx.load_model_from_string(buf.getvalue())
    # Exporters may prune a feature the player never reads. Always publish one interface.
    del file.graph.input[:]
    for key, shape in shapes.items():
        dtype = onnx.TensorProto.BOOL if key == "legal" else onnx.TensorProto.FLOAT
        file.graph.input.append(onnx.helper.make_tensor_value_info(key, dtype, shape))
    onnx.checker.check_model(file)
    data = file.SerializeToString()
    program = compile_model(data)
    # Check more than the tracing input, including a nonzero recurrent state.
    with torch.no_grad():
        for n in (0, 1):
            if n:
                for value in args.values():
                    value.fill_(True if value.dtype == torch.bool else 0.25)
            result = program({k: v.numpy() for k, v in args.items()})
            expected = model(*args.values())
            for actual, want in zip(result, expected, strict=True):
                if tuple(want.shape) != actual.shape or not np.allclose(
                    actual, want.numpy(), rtol=1e-4, atol=1e-5
                ):
                    raise ValueError(
                        "Exported outputs differ from PyTorch. Use tensor operations for decisions."
                    )
    return data


def export_onnx(model, path, *, memory_size=None):
    """Check structure and compare PyTorch outputs before replacing the file."""

    path = Path(path)
    if path.suffix.lower() != ".onnx" or path.is_symlink():
        raise ValueError("Choose a regular .onnx file")
    data = serialize(model, memory_size=memory_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".onnx", delete=False) as output:
        temp = Path(output.name)
        try:
            output.write(data)
            output.close()
            report = check_onnx(temp)
            temp.replace(path)
            return replace(report, path=path)
        finally:
            temp.unlink(missing_ok=True)
