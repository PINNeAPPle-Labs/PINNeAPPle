- **A lab dataset can be a chunked store instead of npz shards** (#443). `ctx.dataset(name, format="zarr")` writes
  `datasets/<name>/samples.zarr` chunked by shard, and `read_dataset` streams it one chunk of each field per pass, so a
  run that produces more samples than fit in memory can still be read back on a laptop. The same `samples.jsonl`
  index and the same card describe both formats; the card gains `format` and `shard_size`, and its checksum covers
  the written store. A field that is ragged across samples is refused by the chunked writer, naming the field, and
  stays in the npz format, which stores such samples one by one; extending a store shard by shard needs `zarr>=3`,
  which the writer checks before writing.
