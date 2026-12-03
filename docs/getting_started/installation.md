# Installation

## What you need

- Python 3.10 or newer, and PyTorch 2.2 or newer.
- Nothing else to get started: `numpy`, `scipy`, `torch`, `sympy` and `matplotlib` come with the
  package.

The versions this package commits to — Python 3.10 to 3.13, the current and the previous torch line, and Linux,
macOS and Windows — are the [support matrix](support_matrix.md). That page also says which of those combinations
somebody actually ran: a combination it calls *declared* is one nobody has run yet, and is not a promise. To check
this machine against it:

```bash
python scripts/check_matrix.py        # from a checkout; exit code 0 only when the environment is in the matrix
```

## From PyPI

```bash
python -m pip install 'pinneapple[start]'
```

Plain `pip install pinneapple` installs the same base. On a CPU-only Linux
or Windows machine, select PyTorch's CPU wheel before installing PINNeAPPle
to avoid downloading GPU runtimes by accident:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2'
python -m pip install 'pinneapple[start]'
```

Use the normal PyTorch build on macOS. The base does not include CAD packages
or external solver binaries; PyTorch itself remains required.

In one clean Linux/x86-64 Python 3.12 virtual environment built from the
1.0.0 Beta wheel, selecting the CPU PyTorch wheel took 5.8 seconds and
installing the remaining base took 5.6 seconds with a warm package cache.
The final environment was 1.2 GiB by `du -sh`, including PyTorch and
transitive dependencies; that size is not a download estimate. The installed
CLI passed `doctor start`. The other four profiles resolved to wheels on
that platform in a dry run, but this did not execute their optional tools
or verify installation on macOS or Windows.

Then check the machine, not just the import:

```bash
pinneapple doctor start
```

That prints one line per thing it checked and, for each missing item, the command that fixes it.

## Profiles: install for the work you intend to do

Instead of picking among the small extras, install the bundle that matches your work:

| profile | `pip install ...` | for |
|---|---|---|
| `start` | `pinneapple[start]` | the first week: solve a preset, plot a field, train one small network |
| `cfd` | `pinneapple[cfd]` | geometry, meshing, 3-D viewing; OpenFOAM and CalculiX are separate installs |
| `research` | `pinneapple[research]` | PINNs, uncertainty, JAX, publication figures |
| `enterprise` | `pinneapple[enterprise]` | serving, signatures, the CI linter, the hub, the MCP server |
| `all` | `pinneapple[all]` | combined profiles and historical convenience extras; not specialist builds |

`pinneapple doctor <profile>` reports environment readiness, including
external commands where relevant; it is not a list of every installed wheel.
Existing extra names are still accepted. See the complete dependency map below.
The `research` profile now includes numerical and visualization dependencies
in addition to the original paper-reading dependencies.

Two things the Python package cannot install for you, and `doctor cfd` reports:

- **OpenFOAM** for the CFD campaigns: install it (or the ESI build) and source its environment, so
  `blockMesh` and `simpleFoam` are on `PATH`.
- **FEniCS** for the 18 presets whose reference solver is `fenics`: `pip install "pinneapple[fenics]"`.
  Without it those presets train a network instead, and `pp.card(name)` says so.

## From a checkout, for development

```bash
git clone https://github.com/barrosyan/PINNeAPPle.git
cd PINNeAPPle
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -U pip
pip install -e ".[dev]"
```

Verify the checkout:

```bash
python -c "import pinneapple as pp; pp.info()"
pytest tests/test_public_api.py tests/test_onboarding.py -q
```

## Colab

The notebooks in [`notebooks/colab/`](../../notebooks/colab/README.md) install the package in their
first cell; open one from the badge in the README.

## Complete extras reference

Profiles compose existing dependency groups. Advanced extras remain separately
installable, including ones that need a platform-specific wheel or external runtime.

<!-- optional-extras:start -->
| Extra | Role | Direct requirements |
|---|---|---|
| `all` | Profile | `pinneapple[cfd,research,enterprise]`, `cryptography`, `smlibpy`, `mapbox-earcut`, `trimesh`, `meshio`, `gmsh`, `fast-simplification`, `cadquery`, `numba`, `sympy`, `fastapi`, `uvicorn[standard]`, `onnx`, `onnxruntime`, `paho-mqtt`, `kafka-python`, `sentence-transformers`, `statsmodels`, `requests`, `mujoco`, `mujoco`, `fmpy`, `genesis-world`, `emmiai-noether`, `huggingface_hub`, `anthropic`, `openai`, `transformers`, `accelerate` |
| `astro` | Advanced | `astropy`, `yt`, `galpy` |
| `astroml` | Advanced | `astroML` |
| `brep` | Advanced | `smlibpy`, `mapbox-earcut` |
| `cad` | Advanced | `cadquery` |
| `cfd` | Profile | `manifold3d`, `huggingface_hub`, `cadquery`, `gmsh`, `trimesh`, `pyvista`, `plotly`, `meshio`, `h5py` |
| `check` | Advanced | `meshio`, `h5py`, `cryptography`, `pydantic` |
| `cost` | Advanced | `psutil` |
| `dev` | Advanced | `ruff`, `pytest`, `pytest-cov`, `mypy`, `build`, `twine`, `ipykernel`, `httpx`, `jupyter`, `scikit-learn` |
| `digital_twin` | Advanced | `paho-mqtt`, `kafka-python`, `asyncua`, `pymodbus` |
| `distributed` | Advanced | `joblib` |
| `earthdata` | Advanced | `requests`, `earthaccess` |
| `em` | Advanced | `miepython` |
| `enterprise` | Profile | `fastapi`, `uvicorn[standard]`, `cryptography`, `argon2-cffi`, `meshio`, `h5py`, `huggingface_hub`, `pyarrow`, `safetensors`, `mcp` |
| `export` | Advanced | `onnx`, `onnxruntime` |
| `fenics` | Advanced | `fenics-dolfinx`, `mpi4py`, `petsc4py` |
| `finetune` | Advanced | `peft`, `datasets`, `transformers` |
| `fitmesh` | Advanced | `cadquery`, `gmsh`, `trimesh` |
| `flow` | Advanced | `sqlalchemy`, `sympy`, `fastapi`, `uvicorn[standard]`, `httpx`, `pillow` |
| `fmi` | Advanced | `fmpy`, `pythonfmu` |
| `genesis` | Advanced | `genesis-world` |
| `geom` | Advanced | `trimesh`, `meshio`, `gmsh` |
| `geom_simplify` | Advanced | `fast-simplification`, `open3d` |
| `geometry` | Advanced | `manifold3d`, `huggingface_hub` |
| `hub` | Advanced | `huggingface_hub`, `pyarrow`, `safetensors`, `onnx`, `onnxruntime` |
| `jax_cfd` | Advanced | `jax-cfd` |
| `julia` | Advanced | `juliacall` |
| `llm` | Advanced | `anthropic`, `openai` |
| `mcp` | Advanced | `mcp` |
| `mujoco` | Advanced | `mujoco`, `mujoco` |
| `mujoco_mjx` | Advanced | `mujoco`, `mujoco`, `mujoco-mjx`, `jax` |
| `newton` | Advanced | `newton` |
| `noether` | Advanced | `emmiai-noether` |
| `onnx` | Advanced | `onnxruntime` |
| `orchestration` | Advanced | `prefect` |
| `pinn` | Advanced | `sympy` |
| `postgres` | Advanced | `psycopg[binary]` |
| `potential` | Advanced | `sympy`, `CoolProp` |
| `process` | Advanced | `CoolProp` |
| `pyvista` | Advanced | `pyvista`, `matplotlib`, `imageio` |
| `research` | Profile | `pinneapple[pinn,uq,viz3d,jax_cfd]`, `requests`, `pdfminer.six` |
| `retrieval` | Advanced | `sentence-transformers` |
| `security` | Advanced | `cryptography`, `argon2-cffi` |
| `serve` | Advanced | `fastapi`, `uvicorn[standard]` |
| `sky` | Advanced | `sgp4`, `pymsis`, `skyfield-data`, `skyfield` |
| `solvers` | Advanced | `numba` |
| `sports` | Advanced | `scikit-learn` |
| `start` | Profile | Base only |
| `surrogate` | Advanced | `scikit-learn`, `pyarrow`, `h5py`, `onnx`, `onnxruntime` |
| `synth` | Advanced | `sympy`, `trimesh`, `meshio` |
| `timeseries` | Advanced | `statsmodels`, `pmdarima`, `scikit-learn`, `PyWavelets` |
| `tracking` | Advanced | `mlflow`, `wandb` |
| `tuning` | Advanced | `optuna` |
| `twin` | Advanced | `basyx-python-sdk`, `asyncua` |
| `uq` | Advanced | `scipy` |
| `veriphysics` | Advanced | `reportlab` |
| `viz` | Advanced | `matplotlib`, `scipy` |
| `viz3d` | Advanced | `rerun-sdk`, `plotly`, `trame`, `trame-vtk`, `trame-vuetify` |
| `viz_interactive` | Advanced | `plotly`, `kaleido` |
| `vlm_curation` | Advanced | `transformers`, `accelerate` |
| `warp` | Advanced | `warp-lang` |
| `workbench` | Advanced | `fastapi`, `uvicorn`, `requests` |
<!-- optional-extras:end -->
