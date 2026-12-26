import json
import numpy as np
import pinneapple as pp
from pinneapple_physics.pde_environment.builder import ProblemBuilder
from pinneapple_physics.pinn_conditioning import PhysicalScaling
spec=(ProblemBuilder("scaled_poisson").domain(x=(2.,4.)).fields("u").pde("poisson")
 .bc(field="u",value=300.,on="x_boundary",name="walls").build())
x=np.linspace(2,4,401)[:,None]
y=300+100*(1-(x-3)**2)
source=lambda X, _: -200*np.ones(len(X))
for seed in (123,124,125):
 for scaled in (False,True):
  sol=pp.solve(spec,epochs=500,n_collocation=64,hidden_dim=16,n_layers=2,lr=.005,seed=seed,
    ctx={"source_fn":source},scaling=PhysicalScaling({"u":(200.,400.)},(200.,),{"walls":100.}) if scaled else None)
  pred=sol.predict(x)
  import torch
  from pinneapple_physics.pinn_solver.compiler.compile import pointwise_residual
  p=next(sol.model.parameters()); r=pointwise_residual(spec,ctx={"source_fn":source})(sol.model,torch.as_tensor(x,dtype=p.dtype))
  print(json.dumps(dict(seed=seed,scaling=scaled,rmse=float(np.sqrt(np.mean((pred-y)**2))),
          boundary_max=float(np.max(abs(pred[[0,-1]]-y[[0,-1]]))),pde_rmse=float(r.detach().square().mean().sqrt()),time=sol.wall_time_s)),flush=True)
