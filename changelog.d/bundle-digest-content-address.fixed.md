- **Behavior:** `PhysicsDataBundle.digest()` is now a content address. It hashed `manifest.canonical_json()`, which
  includes `Provenance.created_at`, so two bundles built from the same arrays at different moments -- in another
  process, or a second later -- carried different digests while nothing about the data had changed. The digest now
  hashes `BundleManifest.content_json()`, the manifest without the fields that record *who* and *when*
  (`PROVENANCE_NOT_CONTENT`, currently `created_at`): content is the arrays with their SHA-256, the schema version,
  the geometry identity (kind, dimension, units, bounding box, the hashed geometry files, the named regions), the
  mesh, the physics, the fields and the checks, plus the provenance facts a consumer trusts (source, licence, the
  inputs with their hashes, the adapter and the solver). `verify()` still refuses a changed array, a changed field, a
  changed licence or a changed geometry, and `__eq__` follows the same rule -- two bundles with one content compare
  equal and share one digest whatever their timestamps say. A bundle saved before this change carries an address
  computed with the timestamp inside it, so its stored digest no longer matches and `load()` refuses it: saving it
  again (`bundle.save(directory)`) writes the reproducible one.
