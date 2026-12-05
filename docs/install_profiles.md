# Installation profiles

Install `pinneapple[start]` for a first study, `cfd` for geometry and meshing, `research` for scientific research, `enterprise` for serving and security, or `all` for the combined convenience bundle (not every specialist backend). External solvers are separate installs. PyTorch remains mandatory pending a core import audit. CPU-only installation requires selecting the appropriate PyTorch wheel/index. Install size and time are not yet measured.

| Extra | Category | Direct requirements |
|---|---|---|
| `start` | Profile | Base only |
| `cfd` | Profile | `manifold3d>=2.4`, `huggingface_hub>=0.20`, `cadquery>=2.4`, `gmsh>=4.11`, `trimesh>=4.0`, `pyvista>=0.43`, `plotly>=5.18`, `meshio>=5.3`, `h5py>=3.8` |
| `enterprise` | Profile | `fastapi>=0.111`, `uvicorn[standard]>=0.29`, `cryptography>=41`, `argon2-cffi>=23.1`, `meshio>=5.3`, `h5py>=3.8`, `huggingface_hub>=0.24`, `pyarrow>=14`, `safetensors>=0.4`, `mcp>=1.10` |
| `mcp` | Advanced | `mcp>=1.10` |
| `security` | Advanced | `cryptography>=41`, `argon2-cffi>=23.1` |
| `check` | Advanced | `meshio>=5.3`, `h5py>=3.8`, `cryptography>=41`, `pydantic>=2.0` |
| `sports` | Advanced | `scikit-learn>=1.3` |
| `potential` | Advanced | `sympy>=1.12`, `CoolProp>=6.6` |
| `em` | Advanced | `miepython>=3.0` |
| `veriphysics` | Advanced | `reportlab>=4.0` |
| `viz3d` | Advanced | `rerun-sdk>=0.20`, `plotly>=5.18`, `trame>=3.0`, `trame-vtk>=2.5`, `trame-vuetify>=2.4` |
| `twin` | Advanced | `basyx-python-sdk>=1.0`, `asyncua>=1.1` |
| `geometry` | Advanced | `manifold3d>=2.4`, `huggingface_hub>=0.20` |
| `fitmesh` | Advanced | `cadquery>=2.4`, `gmsh>=4.11`, `trimesh>=4.0` |
| `warp` | Advanced | `warp-lang>=1.19` |
| `newton` | Advanced | `newton>=1.6` |
| `julia` | Advanced | `juliacall>=0.9.30` |
| `sky` | Advanced | `sgp4>=2.22`, `pymsis>=0.10`, `skyfield-data>=6.0`, `skyfield>=1.48` |
| `astroml` | Advanced | `astroML>=1.0` |
| `fmi` | Advanced | `fmpy>=0.3.20`, `pythonfmu>=0.6` |
| `tracking` | Advanced | `mlflow>=2.9`, `wandb>=0.16` |
| `geom` | Advanced | `trimesh>=4.0.0`, `meshio>=5.3.0`, `gmsh>=4.11` |
| `geom_simplify` | Advanced | `fast-simplification>=0.1.0`, `open3d>=0.18.0` |
| `cad` | Advanced | `cadquery>=2.4.0` |
| `brep` | Advanced | `smlibpy>=0.6.2`, `mapbox-earcut>=1.0` |
| `solvers` | Advanced | `numba>=0.59` |
| `process` | Advanced | `CoolProp>=6.6` |
| `astro` | Advanced | `astropy>=6.0`, `yt>=4.3`, `galpy>=1.9` |
| `jax_cfd` | Advanced | `jax-cfd>=0.2.0` |
| `fenics` | Advanced | `fenics-dolfinx>=0.7.0`, `mpi4py>=3.1`, `petsc4py>=3.20` |
| `mujoco` | Advanced | `mujoco>=3.17,<4; python_version < '3.11'`, `mujoco>=4.0; python_version >= '3.11'` |
| `mujoco_mjx` | Advanced | `mujoco>=3.17,<4; python_version < '3.11'`, `mujoco>=4.0; python_version >= '3.11'`, `mujoco-mjx>=4.0; python_version >= '3.11'`, `jax>=0.4.25` |
| `genesis` | Advanced | `genesis-world>=0.2.0` |
| `noether` | Advanced | `emmiai-noether>=2026.4.0` |
| `pinn` | Base alias | Base only |
| `uq` | Base alias | Base only |
| `serve` | Advanced | `fastapi>=0.111`, `uvicorn[standard]>=0.29` |
| `export` | Advanced | `onnx>=1.16`, `onnxruntime>=1.18` |
| `onnx` | Advanced | `onnxruntime>=1.18` |
| `hub` | Advanced | `huggingface_hub>=0.24`, `pyarrow>=14`, `safetensors>=0.4`, `onnx>=1.16`, `onnxruntime>=1.18` |
| `postgres` | Advanced | `psycopg[binary]>=3.1` |
| `flow` | Advanced | `sqlalchemy>=2.0`, `sympy>=1.12`, `fastapi>=0.111`, `uvicorn[standard]>=0.29`, `httpx>=0.27`, `pillow>=10` |
| `llm` | Advanced | `anthropic>=0.34`, `openai>=1.40` |
| `orchestration` | Advanced | `prefect>=2.19` |
| `distributed` | Advanced | `joblib>=1.3` |
| `tuning` | Advanced | `optuna>=3.6` |
| `workbench` | Advanced | `fastapi>=0.110`, `uvicorn>=0.29`, `requests>=2.31` |
| `finetune` | Advanced | `peft>=0.12`, `datasets>=2.20`, `transformers>=4.44` |
| `vlm_curation` | Advanced | `transformers>=4.45`, `accelerate>=0.30` |
| `digital_twin` | Advanced | `paho-mqtt>=2.0`, `kafka-python>=2.0`, `asyncua>=1.1`, `pymodbus>=3.6` |
| `timeseries` | Advanced | `statsmodels>=0.14`, `pmdarima>=2.0`, `scikit-learn>=1.4`, `PyWavelets>=1.6` |
| `synth` | Advanced | `sympy>=1.12`, `trimesh>=4.0.0`, `meshio>=5.3.0` |
| `earthdata` | Advanced | `requests>=2.31`, `earthaccess>=0.10.0` |
| `research` | Profile | `pinneapple[pinn,uq,viz3d,jax_cfd]`, `requests>=2.31`, `pdfminer.six>=20231228` |
| `retrieval` | Advanced | `sentence-transformers>=3.0` |
| `all` | Profile | `pinneapple[cfd,research,enterprise]`, `cryptography>=41`, `smlibpy>=0.6.2`, `mapbox-earcut>=1.0`, `trimesh>=4.0.0`, `meshio>=5.3.0`, `gmsh>=4.11`, `fast-simplification>=0.1.0`, `cadquery>=2.4.0`, `numba>=0.59`, `sympy>=1.12`, `fastapi>=0.111`, `uvicorn[standard]>=0.29`, `onnx>=1.16`, `onnxruntime>=1.18`, `paho-mqtt>=2.0`, `kafka-python>=2.0`, `sentence-transformers>=3.0`, `statsmodels>=0.14`, `requests>=2.31`, `mujoco>=3.17,<4; python_version < '3.11'`, `mujoco>=4.0; python_version >= '3.11'`, `fmpy>=0.3.20`, `genesis-world>=0.2.0`, `emmiai-noether>=2026.4.0`, `huggingface_hub>=0.24`, `anthropic>=0.34`, `openai>=1.40`, `transformers>=4.45`, `accelerate>=0.30` |
| `viz` | Base alias | Base only |
| `viz_interactive` | Advanced | `plotly>=5.18`, `kaleido>=0.2` |
| `pyvista` | Advanced | `pyvista>=0.43`, `matplotlib>=3.8`, `imageio>=2.34` |
| `cost` | Advanced | `psutil>=5.9` |
| `surrogate` | Advanced | `scikit-learn>=1.4`, `pyarrow>=14`, `h5py>=3.8`, `onnx>=1.15`, `onnxruntime>=1.17` |
| `dev` | Advanced | `ruff>=0.5`, `pytest>=8.0`, `pytest-cov>=4.1`, `mypy>=1.8`, `build>=1.2`, `twine>=5.0`, `ipykernel>=6.0`, `httpx>=0.27`, `jupyter>=1.0`, `scikit-learn>=1.4` |
