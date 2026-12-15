# Colab notebooks

Self-contained notebooks that run top to bottom on a free an external provider Colab GPU runtime (Runtime > Change runtime
type > T4 GPU), or on a CPU (slower). The first cell installs PINNeAPPle from PyPI (`pinneapple>=0.7.0`) and picks the
GPU when there is one; the parameter cell (`SMOKE`, epochs, grid sizes) sets how big each run is.

| Notebook | What it shows | Open |
|---|---|---|
| [01 First PINN: heat in a plate](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/01_first_pinn_heat.ipynb) | a Laplace problem solved with `pp.solve` by a PINN and by FEM, then its trust card: PDE residual, boundary conditions, conservation, maximum principle, reference | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/01_first_pinn_heat.ipynb) |
| [02 Airfoil: geometry, surrogate, validation](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/02_airfoil_surrogate.ipynb) | CST airfoil geometry, Cl / Cd / Cm from a trained ensemble with its spread, validated against stored OpenFOAM runs, XFOIL and thin-airfoil theory | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/02_airfoil_surrogate.ipynb) |
| [03 Equal-budget benchmark](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/03_equal_budget_benchmark.ipynb) | three PINN architectures and FEM with the same epochs, points and seeds; error against budget; trust card of the winners; `pp.benchmark` when installed | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/03_equal_budget_benchmark.ipynb) |
| [04 Lunar rover terramechanics + dashboard](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/04_lunar_rover_dashboard.ipynb) | NASA VIPER on lunar regolith (Wong-Reece wheels, multibody, deformable terrain), the testbed validation, a PINN of the wheel-soil contact and the animated dashboard as a GIF | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/04_lunar_rover_dashboard.ipynb) |
| [05 Verify a model](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/05_verify_a_model.ipynb) | the trust card catching an under-trained PINN, a harmonic field with the wrong boundary, and extrapolation, without a reference solution | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/05_verify_a_model.ipynb) |
| [08 From a folder of simulations to a verified surrogate](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/08_surrogate_from_simulations.ipynb) | the surrogate factory in six calls — `pp.surrogates.SurrogateFactory(...).data(...).architectures(...).training(...).verification(...).run()` — on a folder of simulations that already exists: the `dataset.json` contract and the three formats it reads (CSV, VTK, npz), the architecture table with its the reference operator framework rows, one wall-clock budget for every row, the architectures picked from the catalogue so a row is used only if it builds on the machine, the verdict from the VeriPhysics gates on the saved prediction, the report, the model answering for a case, for arbitrary points and for a shape it never saw (from a DXF), the field in 3-D (matplotlib relief and the interactive three.js viewer the aircraft cases use), and the simulation stage that refuses to pretend it ran; the committed copy carries the outputs of a Colab T4 run (3.4 % for transolver, 47 s for three rows); CPU only, installs the library from a clone of the repository | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/08_surrogate_from_simulations.ipynb) |

Files the notebooks read (the airfoil model and CFD results, the trust-card module on releases older than the one
that ships `pp.trust_card`) come from a local checkout when there is one, otherwise from the repository on GitHub.

## Running them headless

```bash
python scripts/run_colab_notebooks.py --smoke            # every notebook with tiny sizes (what CI runs)
python scripts/run_colab_notebooks.py 02                 # one notebook at full size
python scripts/run_colab_notebooks.py --check-clean      # committed notebooks must carry no outputs
```

The committed notebooks have their outputs cleared; `--clear` strips them after editing. Two opt out with
`metadata.pinneapple.keep_outputs = true`, because the printed numbers are the deliverable: 06 (the tour) and 08
(the surrogate factory, carrying the outputs of a Colab T4 run).

## Coming next

The airfoil and rover notebooks use the model zoo (`pp.zoo`) when it is installed, and fall back to the repository
files or to training on PINNeAPPle 0.7.0. The equal-budget benchmark API (`pp.benchmark`) and the geometry library
(`pp.geometries`) are being merged: the benchmark notebook already has the cell that switches to `pp.benchmark`
(marked **Switch to `pp.benchmark`**) and runs it only when the API is installed.
