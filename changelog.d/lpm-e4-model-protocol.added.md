- One model protocol for every family. `NeuralOperatorBase`, `GraphModelBase`, `ROMBase`, `ConvModelBase` and
  `TimeSeriesModelBase` now inherit `BaseModel`, as `PINNBase` already did, which gives `predict`, `save_checkpoint`,
  `input_signature` and the constructor-argument recording of #941 to all eleven families at once -- 17 of the 103
  registered classes had them before. `predict` is one door with one return type (the tensor) across families that
  each declared their own `…Output` dataclass; it deliberately keeps autograd and the training mode, because a PINN
  calls `predict` inside its own loss (the XPINN interface term) and a door that silently severs the graph turns a
  training bug into a silent zero gradient. `as_tensor` is the unwrapping rule they all satisfy (`.y`).
- `input_signature()` is the declared signature in one shape: input kind, expected batch keys, predicted fields, and
  whether the family supports a physics loss. A model that is not registered says `"undeclared"` instead of quietly
  having no signature, which is how eleven families came to have three and a half conventions between them.
- **A U-Net that can be built by name.** The plain multi-scale U-Net (`convolutions/unet.py`, `UNet2d`, registered as
  `unet`) returns exactly the `(H, W)` it was given for any size -- odd sizes included, because the decoder crops the
  bilinear upsample to the skip's shape instead of requiring a power of two. The two U-Nets that already existed
  (`SphereUNet` for a geographic sphere, `DuarteUNet` for one paper's forecast) are correct for their domain and were
  not a baseline for anything; a field-prediction comparison now has the line it was missing.
- GINO stays refused, and the refusal is a test: it needs `torch-scatter`/`torch-geometric` (which this repository
  avoids on purpose, writing message passing by hand) or a regridding of our own. That is a dependency decision for
  2027, and `FAMILIES["gino"].implemented is False` with its note is what keeps it honest in the meantime.
