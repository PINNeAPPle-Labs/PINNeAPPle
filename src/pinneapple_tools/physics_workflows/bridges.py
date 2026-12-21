"""Optional graph, MindSpore and agent interfaces. No model downloads."""
from copy import deepcopy
from pathlib import Path


def darcy_graph(factory, *, nodes, modes, dataset=None, width=32, layers=1, device="cpu"):
    """Build the external piG-Sp2GNO Darcy-star GraphFNO, supplied by the caller."""
    if not 1 <= modes <= nodes or min(width, layers) < 1:
        raise ValueError("Invalid spectral or network dimensions")
    return factory(layers, width, nodes, modes, device, dataset).to(device)


def darcy_forward(model, batch):
    """One upstream Darcy-star graph. Preserve gradients and reject invalid inputs."""
    import torch

    n = model.num_nodes
    if batch.pos.shape != (1, n, 2) or batch.f_bc.ndim != 3 or batch.f_bc.shape[:2] != (1, 456):
        raise ValueError("Expected one 2D mesh and 456 boundary samples")
    if batch.U.shape[:2] != (1, n) or batch.U.shape[-1] < model.no_low_freq:
        raise ValueError("Insufficient Laplacian eigenvectors")
    edges = batch.edge_index
    if (edges.shape[:2] != (1, 2) or edges.ndim != 3 or not edges.numel()
            or edges.min() < 0 or edges.max() >= n or edges.dtype != torch.long):
        raise ValueError("Invalid adjacency")
    if batch.lifshitz_embedding.shape != (1, n, 16) or batch.edge_dist.numel() != edges.shape[-1]:
        raise ValueError("Invalid embeddings or edge distances")
    out = model(batch)
    if out.shape != (n, 1) or not torch.isfinite(out).all():
        raise ValueError("Invalid Darcy field")
    return out


def load_pdeformer(network, checkpoint):
    """Load a local checkpoint into a fresh matching MindSpore network."""
    import mindspore as ms

    path = Path(checkpoint).resolve(strict=True)
    if path.suffix != ".ckpt" or not path.is_file():
        raise ValueError("Expected a local .ckpt file")
    missing, extra = ms.load_param_into_net(network, ms.load_checkpoint(str(path)), strict_load=True)
    if missing or extra:
        raise ValueError(f"Incompatible checkpoint: missing={missing}, extra={extra}")
    network.set_train(False)
    return network


def cartesian(model, dag, t, x, y, z, *, chunk_size=8192):
    """Evaluate PDEformer-2 DAG variables on bounded coordinate chunks."""
    import numpy as np
    from mindspore import Tensor

    if chunk_size < 1 or dag.n_vars < 1:
        raise ValueError("Positive chunk size and variable count required")
    axes = (t, x, y, z)
    shape = tuple(map(len, axes))
    size = int(np.prod(shape))
    result = np.empty((size, dag.n_vars), dtype=np.float32)

    def batched(array):
        return Tensor(np.asarray(array)[None])

    graph = tuple(batched(getattr(dag, field)) for field in
                  ("node_type", "node_scalar", "node_function", "in_degree", "out_degree"))
    for j in range(dag.n_vars):
        pos, bias = dag.get_spatial_pos_attn_bias(j) if j else (dag.spatial_pos, dag.attn_bias)
        attention = batched(bias), batched(pos)
        for start in range(0, size, chunk_size):
            stop = min(size, start + chunk_size)
            indices = np.unravel_index(np.arange(start, stop), shape)
            coords = np.stack([axis[i] for axis, i in zip(axes, indices)], axis=1)
            values = model(*graph, *attention, batched(coords)).asnumpy()
            if values.shape != (1, stop - start, 1):
                raise ValueError("Unexpected PDEformer component shape")
            result[start:stop, j] = values[0, :, 0]
    return result.reshape(*shape, dag.n_vars)


def mcp_sim(prompt, *, clarifier, parser, builder, diagnosis, execute, validate,
            insight=None, language="Portuguese", attempts=3):
    """Drive KAIST agent interfaces. execute must isolate untrusted code and return (result, log).

    The independent validator receives the original prompt, fixed parse and result.
    Operational failures should be returned as (None, log). Unexpected exceptions propagate.
    """
    if not isinstance(attempts, int) or not 1 <= attempts <= 20 or not prompt.strip():
        raise ValueError("Expected a prompt and 1 to 20 attempts")
    clarified = clarifier.clarify(prompt)
    if not clarified or not clarified.strip():
        raise ValueError("Empty clarification")
    spec = parser.parse(clarified)
    if not isinstance(spec, dict) or not spec or "error" in spec:
        raise ValueError("Invalid parsed simulation")
    if isinstance(spec.get("parsed"), dict) and "fallback_text" in spec["parsed"]:
        raise ValueError("Agent could not parse the simulation")
    code = builder.build_code(deepcopy(spec))
    history = []
    seen = set()
    for i in range(attempts):
        if not isinstance(code, str) or not code.strip() or code.strip() in seen:
            break
        seen.add(code.strip())
        result, log = execute(code)
        errors = ["Solver failed"] if result is None else validate(prompt, deepcopy(spec), result)
        if not isinstance(errors, (list, tuple)) or not all(isinstance(e, str) for e in errors):
            raise TypeError("Validator must return a list of finding strings")
        history.append({"attempt": i + 1, "findings": list(errors)})
        if not errors:
            report = insight.generate_report(code, language=language) if insight is not None else None
            return dict(accepted=True, history=history, result=result, report=report)
        if i + 1 < attempts:
            fix = diagnosis.diagnose_and_fix("\n".join(errors), code, str(log), iteration=i + 1)
            code = fix.get("after_code") if isinstance(fix, dict) else None
    return dict(accepted=False, history=history, result=None, report=None)
