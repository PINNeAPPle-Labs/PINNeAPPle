# Perforated plates, 500 designs

Static displacement and von Mises stress of a steel plate with one, two or three holes, clamped at one end and pulled
and bent in its plane at the other. The geometry changes from design to design: every hole has its own size, position,
orientation and outline. Split 398 / 51 / 51 (train / val / test), with the hole counts balanced in every split.

The data file is not in the repository. This makes it, about 30 minutes with four processes:

```python
from pinneapple_arena.fieldbench import FieldDataset
from pinneapple_simulation.pipelines.perforated_plate import build_perforated_plate_dataset

build_perforated_plate_dataset(500, "runs/plates", parallel=4)
data = FieldDataset.load("runs/plates/perforated_plates.npz")
```

To train and score surrogates on it, from the simulation to the table:

```bash
python benchmarks/perforated_plates.py runs/plates --models ptv3_light serialized_point_regressor transolver
```

The designs, the nodes and the split are the same everywhere. The training is seeded but not deterministic on a GPU, so
expect scores near those in [RESULTS.md](RESULTS.md) and compare the mean over the seeds.

`campaign.json` in this folder records the solver, the settings, the split by sample id and the variables of every
design in SI units; a test checks that the generator still gives those designs and that split. Every design keeps
2,048 nodes drawn at random from its mesh; `max_nodes=None` keeps the full meshes, which have 5,760 to 8,538 nodes
(76 MB).

| Array | Channels |
|---|---|
| `points` | normalised coordinates, without a unit; metres are `points * meta["coord_scale"] + meta["coord_shift"]` |
| `values` | `ux, uy, uz` in metres, von Mises stress in pascals |
| `extra` | flags of the clamped and the loaded face, then the tension and bending parts of the load (cosine and sine of the load angle) |
| `thickness` | plate thickness divided by 10 mm |

Every sample carries these units in the file: `meta["units"]` for the stored arrays, and `meta["coordinate_unit"]` for
the coordinates after that transform.

## Checks

- The peak stress at a round hole is within 5 % of Howland's stress concentration for three hole sizes
  (`tests/test_perforated_plate.py`).
- On three sample designs, halving the element size in the plane changed the displacement by at most 0.35 % and the
  von Mises stress by 1.1 to 2.1 %; doubling the layers through the thickness changed them by at most 0.04 % and 0.8 %
  (relative L2 over the nodes).
- The reactions balance the load in every design (worst relative error 9e-12).
- The largest correlation between two design variables (plate, load and first hole) is 0.10.

## Read before using

- **Score displacement and stress separately.** They do not share a unit, so one relative L2 over the four channels
  measures the stress only.
- **Displacement says little about the geometry here.** A pointwise gradient-boosting model that reads the position,
  the load, the width and the thickness, but not the holes, reaches a relative L2 of 0.104 on the displacement and
  0.321 on the stress (test split). A surrogate has to beat the second number to show that it reads the shape.
- **Leave out the first 20 mm for peak stress.** The corners of the clamp are weakly singular, so the stress beside
  them depends on the mesh.
- One material, small strain, in-plane loads and through holes. No comparison with another solver was made.

Licence: that of the repository.
