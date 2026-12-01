"""The four doors a model leaves by: a torch module, an ONNX graph, a reduced-order model, a closed-form engine.

Every adapter produces the same two things -- the ``adapter`` entry of the payload manifest and the files the FMU
carries next to it -- so :func:`pinneapple_simulation.fmi.export_fmu` has one code path and the generated slave has
one look. What changes between them is the backend the FMU needs at run time:

===============  ====================================  ==============================================
adapter          payload                               what the FMU needs to run
===============  ====================================  ==============================================
``torchscript``  ``model.pt``, a ``torch.jit`` archive  ``torch``
``onnx``         ``model.onnx``, the graph itself         ``onnxruntime`` (and **not** torch)
``rom``          ``model.npz``, the fitted operators      ``numpy``
``python``       ``engine.py``, the captured source       ``numpy``
===============  ====================================  ==============================================

The lowering is done with the library's own exporters where they exist: the TorchScript archive comes from
:meth:`pinneapple_neural.model_provider.PyTorchProvider.export`, which picks ``torch.jit.trace``/``script`` and
refuses a module it cannot lower with the reason, so an FMU and an exported artifact of the same model are the same
file. A closed-form engine is lowered by capturing its source and the module-level constants it reads, and is refused
when its source cannot be read (a lambda typed into a REPL has no file to copy from).
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import tempfile
import textwrap
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .description import Variable

__all__ = ["Payload", "prepare", "ADAPTER_KINDS", "EngineNotCapturable", "capture_engine"]

#: The adapter names a payload may carry.
ADAPTER_KINDS = ("rom", "onnx", "torchscript", "python")


class EngineNotCapturable(TypeError):
    """A closed-form engine whose source cannot be copied into the FMU, with the reason it could not."""


@dataclass
class Payload:
    """What the FMU carries: the adapter entry of ``model.json`` and the files beside it."""

    adapter: dict[str, Any]
    files: dict[str, bytes] = field(default_factory=dict)
    #: How the model was called, so the payload can be checked against the model itself before the package is written.
    reference: Callable[[list[float]], Any] | None = None

    @property
    def kind(self) -> str:
        return str(self.adapter.get("kind"))

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "files": sorted(self.files)}


# ----------------------------------------------------------------------------------------------- backend queries

def _rom_kind(model: Any) -> str | None:
    """``"pod"`` / ``"dmd"`` / ``"opinf"`` for a fitted reduced-order model of this library, else ``None``.

    Cheap first test on the class's module, so exporting a callable never pays for importing torch.
    """
    module = type(model).__module__ or ""
    if not module.startswith("pinneapple_neural.architectures.rom"):
        return None
    from pinneapple_neural.architectures.rom import POD, DynamicModeDecomposition, OperatorInference

    if isinstance(model, POD):
        return "pod"
    if isinstance(model, DynamicModeDecomposition):
        return "dmd"
    if isinstance(model, OperatorInference):
        return "opinf"
    return None


def _onnx_bytes(model: Any) -> bytes | None:
    """The graph, when the model is an ONNX file or ONNX bytes."""
    if isinstance(model, (bytes, bytearray)):
        return bytes(model)
    if isinstance(model, (str, Path)) and Path(model).suffix.lower() == ".onnx":
        return Path(model).read_bytes()
    return None


def _is_torch_module(model: Any) -> bool:
    """An ``nn.Module``, whatever package it was defined in -- a user's own ``__main__`` module included."""
    try:
        import torch
    except ImportError:                                  # pragma: no cover - torch is a core dependency
        return False
    return isinstance(model, torch.nn.Module)


# -------------------------------------------------------------------------------------------------- the adapters

def _prepare_torchscript(model: Any, n_model_inputs: int) -> Payload:
    """Lower an ``nn.Module`` to a ``torch.jit`` archive with the library's own exporter."""
    import torch

    from pinneapple_neural.model_provider import PyTorchProvider

    example = torch.zeros(1, int(n_model_inputs), dtype=torch.float32)
    with tempfile.TemporaryDirectory(prefix="pinneapple-fmu-") as folder:
        path = PyTorchProvider().export(model, "torchscript", Path(folder) / "model.pt", example=example)
        blob = path.read_bytes()

    def reference(values: list[float]) -> Any:
        with torch.no_grad():
            return model(torch.as_tensor(values, dtype=torch.float32).reshape(1, -1))

    return Payload(adapter={"kind": "torchscript", "file": "model.pt", "inputs": int(n_model_inputs)},
                   files={"model.pt": blob}, reference=reference)


def _prepare_onnx(blob: bytes, n_model_inputs: int) -> Payload:
    """The graph as it is, with the name of its single input read from the runtime that will run it."""
    try:
        import onnxruntime  # noqa: F401  -- the import is the check; _session builds the session
    except ImportError as exc:
        raise ImportError(
            "exporting an ONNX graph needs onnxruntime here as well as inside the FMU: the FMU has to know the name "
            "of the graph's input, and reading it from the graph is what onnxruntime does (pip install onnxruntime)"
        ) from exc

    session = _session(blob)
    graph_inputs = session.get_inputs()
    if len(graph_inputs) != 1:
        raise ValueError(
            f"the ONNX graph takes {len(graph_inputs)} inputs {[i.name for i in graph_inputs]}: an FMI interface is a "
            "vector of scalars, so the graph has to be the one that takes that vector as a single input")
    shape = tuple(graph_inputs[0].shape)
    if len(shape) == 2 and isinstance(shape[1], int) and shape[1] != n_model_inputs:
        raise ValueError(
            f"the ONNX graph takes {shape[1]} number(s) per row and the interface declares {n_model_inputs} "
            "(inputs + parameters): the columns of the graph and the variables of the FMU have to be the same")

    def reference(values: list[float]) -> Any:
        return session.run(None, {graph_inputs[0].name: np.asarray(values, dtype=np.float32).reshape(1, -1)})[0]

    return Payload(adapter={"kind": "onnx", "file": "model.onnx", "input": graph_inputs[0].name,
                            "inputs": int(n_model_inputs)},
                   files={"model.onnx": blob}, reference=reference)


def _prepare_rom(model: Any, rom: str, parameters: Sequence[Variable]) -> Payload:
    """The fitted operators of a POD, DMD or OpInf model, as ``model.npz`` plus the entry that says which step to
    take.

    A reduced-order model's input vector *is* its state, so its width is fixed by the model and a parameter has
    nowhere to go: it is refused here rather than ignored at run time.
    """
    import torch

    if parameters:
        raise ValueError(
            "a reduced-order model has no place for an FMI parameter: its input vector is its state, as wide as the "
            "basis (POD/DMD) or the rank (OpInf). Make the quantity an input, or wrap the ROM in a callable that "
            "applies it")
    if not getattr(model, "_fitted", False):
        raise ValueError(f"the {rom.upper()} model is not fitted: fit it before exporting it")

    arrays: dict[str, np.ndarray] = {}
    adapter: dict[str, Any] = {"kind": "rom", "rom": rom, "file": "model.npz"}
    if rom == "pod":
        arrays["mean"] = model.mean_.detach().cpu().double().numpy().reshape(1, -1)
        arrays["basis"] = model.basis_.detach().cpu().double().numpy()
        width = int(arrays["basis"].shape[0])
    elif rom == "dmd":
        mean = model.mean_.detach().cpu().double().numpy()
        arrays["mean"] = mean.reshape(1, -1) if mean.ndim == 1 else mean
        arrays["basis"] = model.basis_.detach().cpu().double().numpy()
        arrays["operator"] = model.A_.detach().cpu().double().numpy()
        width = int(arrays["basis"].shape[0])
    else:
        arrays["mean"] = model.a_mean.detach().cpu().double().numpy().reshape(1, -1)
        arrays["std"] = model.a_std.detach().cpu().double().numpy().reshape(1, -1)
        arrays["weights"] = model.W.detach().cpu().double().numpy()
        adapter["quadratic"] = bool(model.use_quadratic)
        adapter["bias"] = bool(model.use_bias)
        width = int(arrays["mean"].shape[1])
    adapter["width"] = width

    def reference(values: list[float]) -> Any:
        x = torch.as_tensor(values, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            if rom == "pod":
                return model.decode(model.encode(x))
            if rom == "dmd":
                return (x - model.mean_) @ model.basis_ @ model.A_.t() @ model.basis_.t() + model.mean_
            latent = (x - model.a_mean) / model.a_std
            features = [latent]
            if model.use_quadratic:
                features.append(torch.einsum("ni,nj->nij", latent, latent).reshape(1, -1))
            if model.use_bias:
                features.append(torch.ones((1, 1), dtype=latent.dtype))
            return torch.cat(features, dim=-1) @ model.W * model.a_std + model.a_mean

    return Payload(adapter=adapter, files={"model.npz": _npz_bytes(arrays)}, reference=reference)


def _prepare_python(function: Any, inputs: Sequence[Variable], parameters: Sequence[Variable]) -> Payload:
    """The source of a closed-form engine, plus the module-level constants it reads, as ``engine.py``."""
    name, source, constants = capture_engine(function)
    lines = [
        '"""The closed-form engine the FMU of this package calls, captured at export time by PINNeAPPLE.',
        "",
        f"function : {name}",
        "The source below is the function as it was defined, and the constants above it are the module-level values",
        "it read: the FMU carries the arithmetic, not a link back to the process that exported it.",
        '"""',
        "import math",
        "",
        "import numpy as np",
        "",
    ]
    if constants:
        lines.append("# module-level constants the function reads")
        lines.extend(f"{key} = {value!r}" for key, value in constants.items())
        lines.append("")
    lines.append(source.rstrip())
    lines.append("")
    adapter = {"kind": "python", "file": "engine.py", "function": name,
               "arguments": [v.name for v in (*inputs, *parameters)]}

    def reference(values: list[float]) -> Any:
        return function(**dict(zip(adapter["arguments"], values, strict=False)))

    return Payload(adapter=adapter, files={"engine.py": "\n".join(lines).encode("utf-8")}, reference=reference)


# ----------------------------------------------------------------------------------------------- source capture

_SCALARS = (bool, int, float, str)


def _capturable(value: Any) -> bool:
    """Whether ``value`` can be written back as a Python literal. A closed-form engine's constants are numbers,
    strings or containers of them; a module, an array or a file handle is left to the engine's own imports."""
    if value is None or isinstance(value, _SCALARS):
        return True
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return True
    if isinstance(value, (tuple, list, set, frozenset)):
        return all(_capturable(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _capturable(v) for k, v in value.items())
    return False


def _plain(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (tuple, list)):
        return type(value)(_plain(item) for item in value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _global_names(code) -> set[str]:
    names = set(code.co_names)
    for constant in code.co_consts:
        if hasattr(constant, "co_names"):
            names |= _global_names(constant)
    return names


def capture_engine(function: Callable[..., Any]) -> tuple[str, str, dict[str, Any]]:
    """``(name, source, constants)`` for a module-level function, or a lambda assigned to a name."""
    if not callable(function):
        raise EngineNotCapturable(f"{function!r} is not callable")
    try:
        source = textwrap.dedent(inspect.getsource(function))
    except (OSError, TypeError) as exc:
        raise EngineNotCapturable(
            f"the source of {function!r} cannot be read ({exc}): a closed-form engine reaches an FMU by its source, so "
            "define it at module level in a .py file, or wrap the model in a torch module and export that") from exc
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:                          # pragma: no cover - inspect gave us a Python file
        raise EngineNotCapturable(f"the source of {function!r} does not parse: {exc}") from exc
    node = tree.body[0] if tree.body else None
    name = getattr(function, "__name__", "")
    if node is not None and isinstance(node, ast.Assign):
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        name = targets[0] if targets else name
    if node is not None and getattr(node, "decorator_list", None):
        raise EngineNotCapturable(
            f"{name!r} is decorated: the decorator is not part of the captured source, so the engine the FMU would "
            "carry is not the one that was exported. Hand the undecorated function over instead")

    constants: dict[str, Any] = {}
    globals_ = getattr(function, "__globals__", None) or {}
    for key in sorted(_global_names(function.__code__)):
        if key.startswith("__") or key in constants:
            continue
        value = globals_.get(key)
        if value is None or not _capturable(value):
            continue
        constants[key] = _plain(value)
    return name, source, constants


# ----------------------------------------------------------------------------------------------- small helpers

def _session(blob: bytes):
    """An ``onnxruntime`` session over ``blob``, with the temporary file removed as soon as the graph is loaded."""
    import onnxruntime

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as handle:
        handle.write(blob)
        path = handle.name
    try:
        return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    finally:
        with contextlib.suppress(OSError):
            Path(path).unlink(missing_ok=True)


def _npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    import io

    buffer = io.BytesIO()
    np.savez(buffer, **{k: np.ascontiguousarray(v, dtype=np.float64) for k, v in arrays.items()})
    return buffer.getvalue()


# --------------------------------------------------------------------------------------------------- the choice

def prepare(model: Any, inputs: Sequence[Variable], outputs: Sequence[Variable],
            parameters: Sequence[Variable] = (), *, format: str | None = None) -> Payload:
    """The payload for ``model``: pick the adapter that fits it, or refuse naming the four that exist.

    ``format="onnx"`` lowers a torch module to a graph, so that the FMU runs with ``onnxruntime`` and does not need
    torch; it is the one place where a model is exported to a target other than the one it arrived in.
    """
    inputs, outputs, parameters = tuple(inputs), tuple(outputs), tuple(parameters)
    n_model_inputs = len(inputs) + len(parameters)

    rom = _rom_kind(model)
    if rom is not None:
        return _prepare_rom(model, rom, parameters)

    blob = _onnx_bytes(model)
    if blob is not None:
        return _prepare_onnx(blob, n_model_inputs)

    if _is_torch_module(model):
        if format in (None, "auto", "torchscript"):
            return _prepare_torchscript(model, n_model_inputs)
        if format == "onnx":
            return _torch_to_onnx(model, n_model_inputs)
        raise ValueError(f"format {format!r} is not one a torch module can be exported as (torchscript, onnx)")

    if callable(model):
        return _prepare_python(model, inputs, parameters)

    raise TypeError(
        f"{type(model).__name__} is not a model this exporter can lower: pass a torch module (nn.Module), the path to "
        "an .onnx graph or its bytes, a fitted POD/DynamicModeDecomposition/OperatorInference, or a callable")


def _torch_to_onnx(model: Any, n_model_inputs: int) -> Payload:
    """``format="onnx"``: lower a torch module to a graph, so the FMU runs without torch.

    The library's exporter is used, which compares the reloaded graph with the eager module and refuses the export
    when they disagree -- an FMU carrying a silently different model is worse than no FMU.
    """
    import torch

    from pinneapple_neural.model_provider import PyTorchProvider

    example = torch.zeros(1, int(n_model_inputs), dtype=torch.float32)
    with tempfile.TemporaryDirectory(prefix="pinneapple-fmu-") as folder:
        path = PyTorchProvider().export(model, "onnx", Path(folder) / "model.onnx", example=example)
        payload = _prepare_onnx(path.read_bytes(), n_model_inputs)
    payload.adapter["exported_from"] = "torch"
    return payload


@contextlib.contextmanager
def temporary_folder(prefix: str = "pinneapple-fmu-") -> Iterator[Path]:
    """A temporary folder the caller can write the payload into (kept here so the exporter imports one module)."""
    with tempfile.TemporaryDirectory(prefix=prefix) as folder:
        yield Path(folder)
