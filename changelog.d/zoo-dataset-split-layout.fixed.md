Every dataset in `pp.datasets` is now loadable. The zoo documents one storage layout -- every array in a dataset's
`data.npz` named `<split>__<column>` -- and `pinneapple_hub/zoo/datasets.py`, `pinneapple_hub/zoo/parquet.py` and the
release writer all read it, but the LPM held-out samples, the 1-D solidification reference and the two pre-existing
simulation-evidence datasets were written with bare column names, so `pp.datasets.load` raised
`not enough values to unpack` on all of them. They are rewritten in the documented layout, the adapters that read them
strip the prefix, and `pp.zoo.finetune` accepts a design-space sample in the file `pp.datasets` hands out.

The LPM and solidification dataset cards also describe what they store: the held-out sample carries a `params` matrix
(one row per design, described by the family's parameter order) rather than one column per parameter, and its dtypes
are read back from the arrays that were written instead of being typed by hand.

`tests/test_model_zoo.py` now loads every bundled dataset -- tabular, design-space, industrial and simulation -- and
checks its row counts against the manifest, instead of only the tabular ones.
