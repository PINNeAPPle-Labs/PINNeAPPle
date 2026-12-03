"""Pickle-free save/load for the published FNO checkpoint."""
from pathlib import Path

import numpy as np
import torch

from pinneapple_neural.architectures.neural_operators.fno import FNO2d

ARCHITECTURE = {
    "in_channels":2,"out_channels":2,"width":16,"modes1":8,"modes2":8,"layers":3,
    "use_grid":True,"padding":5,
}


def make_model():
    return FNO2d(**ARCHITECTURE)


def save_weights(model, destination: Path):
    arrays={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
    np.savez_compressed(destination,**arrays)


def load_weights(path: Path):
    model=make_model()
    expected=model.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(expected):
            raise ValueError("checkpoint keys differ from the model")
        state={}
        for k,d in expected.items():
            a=z[k]
            t=torch.from_numpy(a.copy())
            if t.shape!=d.shape or t.dtype!=d.dtype or not np.isfinite(a).all():
                raise ValueError(f"invalid checkpoint tensor: {k}")
            state[k]=t
    model.load_state_dict(state,strict=True)
    return model.eval()


@torch.no_grad()
def predict_physical(model, coarse_input, inlet_m_s):
    """Return [U,V] m/s from prepared [rotor mask, inlet/15] tensors (N,2,50,50)."""
    if coarse_input.ndim!=4 or tuple(coarse_input.shape[1:])!=(2,50,50):
        raise ValueError("expected (N,2,50,50) input")
    inlet=torch.as_tensor(inlet_m_s,dtype=coarse_input.dtype,device=coarse_input.device)
    if inlet.shape!=(len(coarse_input),) or not bool(torch.isfinite(inlet).all()) or not bool((inlet>0).all()):
        raise ValueError("expected one finite positive inlet per sample")
    if not torch.allclose(coarse_input[:,1],(inlet/15)[:,None,None].expand(-1,50,50)):
        raise ValueError("inlet channel does not match supplied speed")
    field=model(coarse_input).y.clone()
    field[:,0]+=1.
    return field*inlet[:,None,None,None]
