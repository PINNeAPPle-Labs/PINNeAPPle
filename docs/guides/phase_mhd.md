# PHASE-MHD in PINNeAPPle

Experimental bridge for periodic 2D incompressible MHD. Install PINNeAPPle normally.
For training and evaluation, install [PHASE](https://github.com/PHASE-MHD/PHASE)
in its own Python 3.11 environment following the upstream README. Use trusted
scripts, YAML and checkpoints only. Record the checkout revision with each run.
No code, weights or datasets from PHASE are bundled.

## Use prepared NumPy trajectories

```python
from pinneapple_data.datasets.phase import Phase, trajectories, from_phase

path = "/data/mhd_data_4channel.npy"
fields = trajectories(path)  # N,C,T,X,Y (memory mapped)
op = from_phase(path, "Bx", samples=[0, 2])
bx = op.targets.reshape(len(op), *fields.shape[2:])
```

Input order is N,T,X,Y,C with channels ux,uy,A or ux,uy,Bx,By.
The scalar OperatorDataset flattens X,Y with Y fastest. Keep fields for 2D models.
Selection uses original trajectory indices. Supply the actual dataset license via
`license=`. Use upstream splits and training-only statistics for comparisons.
See [preprocessing](https://github.com/PHASE-MHD/PHASE/blob/HEAD/docs/preprocessing.md)
for Dedalus conversion and spectral reconstruction from A.

## Run individual stages

```python
runner = Phase("/opt/PHASE", python="/opt/envs/phase/bin/python",
               env={"DATA_ROOT": "/data", "FEATURE_ROOT": "/features",
                    "OUTPUT_ROOT": "/runs"})
runner.train("configs/turbulence/single_re/scot_re1000.yaml", stage="scot")
```

Before diffusion, generate scOT features and fit diffusion statistics following
the upstream [turbulence](https://github.com/PHASE-MHD/PHASE/blob/HEAD/docs/turbulence_residual_diffusion.md)
or [Kelvin–Helmholtz](https://github.com/PHASE-MHD/PHASE/blob/HEAD/docs/kh_residual_diffusion.md)
recipe. Set additional environment variables required by your YAML, including
warm starts where applicable. These preparation steps are external.

```python
config = "configs/turbulence/single_re/phase_re1000.yaml"
runner.train(config)  # optionally pass resume="/runs/last.pt"
report = runner.evaluate(config, "/runs/best.pt", problem="turbulence",
                         re=1000, output="/runs/test-1000")
```

Replace example paths with real artifacts. Configs resolve from the checkout,
checkpoints and output from the caller. Use a new output directory for every
attempt. For multi-regime runs select configs/{turbulence,kh}/multi_re/phase.yaml
and evaluate each Re=Rm separately with the corresponding problem.
Inspect held-out errors, velocity and magnetic divergence and reference fields
before use. This adapter supplies no physics validation or automatic approval.
