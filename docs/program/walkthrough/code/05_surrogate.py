import tempfile
from pathlib import Path

import torch

import pinneapple as pp

# what the data is, in the terms the capability table is written in
data = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
model = pp.surrogate.build("fno2d", representation=data, in_channels=2, out_channels=1, n_modes=(4, 4))

batch = {"x": torch.zeros(2, 2, 8, 8), "y": torch.zeros(2, 1, 8, 8)}
history = model.train([batch], epochs=2, lr=1e-2)   # one mean loss per epoch
prediction = model.predict(batch)                   # a batch dict, or positional tensors
metrics = model.evaluate([batch])                   # {"loss": 0.0123, "batches": 1.0}

folder = Path(tempfile.mkdtemp())
model.save(folder / "surrogate.pt")                 # the weights and the representation beside them
restored = pp.surrogate.load(folder / "surrogate.pt")   # a file: the interface's checkpoint
scripted = model.export(folder / "surrogate.ptc")   # TorchScript, servable without this package

print([round(value, 6) for value in history], tuple(prediction.shape), metrics["batches"], restored.name,
      scripted.stat().st_size > 0)
