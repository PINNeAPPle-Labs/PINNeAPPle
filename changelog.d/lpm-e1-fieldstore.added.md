- `pinneapple_data.fieldstore`: the container becomes a parameter. `FieldStore` is one interface -- `write`, `read`,
  `verify` -- and five backends implement it for a `PhysicsDataBundle`: the native directory (`bundle.json` +
  `arrays.npz`), HDF5, Zarr, VTK and parquet. Every backend round-trips **exactly** and refuses a container edited
  after the fact by recomputing the digest, and a kind it cannot hold raises `StoreLoss` naming the store, the mesh
  kind and the reason instead of writing something poorer. Each backend also declares `interoperable` -- the parts a
  third-party reader sees without this library -- and the conformance suite checks that declaration with `h5py`,
  `zarr`, `meshio`, `pyarrow` and `json`, so a store whose file drifted from its claim fails a test rather than a
  colleague. The HDF5 and Zarr layouts carry `unit`, `location` and `components` as array attributes, which is what
  makes a pressure in Pa and a cell-centred value readable outside PINNeAPPle (`zarr_store` leaves `coords` empty and
  does not write either).
- Two defects the work uncovered, fixed here: `Mesh._coherent` accepted `kind="point-cloud"` with no points, and
  `BundleManifest._fields_on_mesh` only validated grids -- a point cloud now needs its `(n_points, dim)` array and
  every field on it must have one sample per point. And `pinneapple_data.serialization` defined `save_hdf5` twice, the
  first copy building torch blobs and discarding them before writing anything; the dead copy is gone.
