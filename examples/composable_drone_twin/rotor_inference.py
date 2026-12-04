from pathlib import Path
import numpy as np
import torch
from pinneapple_physics.potential.surrogate import MLP
class RotorSurrogate:
    def __init__(self,path="artifacts/rotor.pt"):
        data=torch.load(Path(path),map_location="cpu",weights_only=True)
        self.model=MLP(1,2,**data["architecture"]).double()
        self.model.load_state_dict(data["state_dict"]);self.model.eval()
        self.scale=np.asarray(data["scale"]);self.maximum=float(data["omega_max"])
    def __call__(self,omega):
        x=np.asarray(omega,float)
        if not np.isfinite(x).all() or (x<0).any() or (x>self.maximum).any():raise ValueError("Outside surrogate validity domain")
        t=torch.tensor(x.reshape(-1,1)/self.maximum,dtype=torch.float64)
        with torch.no_grad(): y=(t.square()*torch.nn.functional.softplus(self.model(t))).numpy()*self.scale
        return y.reshape(x.shape+(2,))
