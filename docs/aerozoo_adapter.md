# AeroZoo adapter (experimental)
Source: the GPU vendor AeroZoo v1.3, https://huggingface.co/datasets/nvidia/AeroZoo; CC BY 4.0. Preserve NOTICE and third-party attribution.
Use Python 3.12+ with `pip install 'nvidia-physicsnemo>=2.1.0' 'huggingface_hub>=1.7.1'`.
Resolve the v1.3 release to an immutable Hugging Face commit SHA before running.
```python
from pinneapple_data.aerozoo import AeroZoo, interior_batch
ds = AeroZoo("local-aerozoo", revision="<HF commit SHA>")
case = ds.cases("super_scarce", "train")[0]
mesh = ds.load(case)
inputs, targets, weights = interior_batch(mesh, 8192)
```
Only permitted BVP inputs are exposed by the batch helper. Raw mesh returned by load is not an input contract. Download is per case; extraction creates a fresh directory each time, so manage disk space and remove extracted directories only after closing mapped tensors. No data are redistributed.
Not yet qualified: real sample smoke test, boundary batching and scoring, body-free duct test exclusions, full official benchmark, registry and VeriPhysics integration. Do not report canonical benchmark scores until these are implemented. Use stable cases for initial training, keep unstable cases separate. No transient trajectories are supplied. 
