- `pinneapple_hub.zoo.release`: the zoo's release manifest as library calls instead of code in `scripts/zoo/`.
  `hub_only_entry(name, spec, staged)` builds the manifest entry of a Hub-only dataset from the files its generation
  script wrote (SHA-256 and size of every shard, rows per split, and each column's unit, description, dtype and
  per-row shape, with a documented column the files do not carry raising `ValueError`); `carry_versions(old, new,
  spec)` keeps the previous entry under `superseded` when the version changes -- its files lose `bundled`, since they
  now live only on the Hub under the old tag -- so the old release stays loadable with `pp.zoo.load(name,
  version=...)`, and keeps a republication tag (`v1.0.0.post1`) when the files themselves did not change;
  `write_manifest(models, datasets, path)` writes `manifest.json` with its envelope. `scripts/zoo/build_assets.py`
  only calls them now, and the plan and the checksum verification it feeds are `pinneapple_hub.zoo.publish` (#689).
