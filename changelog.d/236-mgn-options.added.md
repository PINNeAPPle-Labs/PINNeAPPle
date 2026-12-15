`MeshGraphNet` gains the options the paper and the the reference operator framework implementation carry and this one did not, each behind
a constructor argument whose default is the behaviour that was there before:

- **world-space edges** — `world_edges=True` with `world_radius` adds the paper's second edge type: every pair of
  nodes within the radius, built from the coordinates at every forward, with its own encoder and its own processor
  blocks, so contact between parts the mesh does not connect can be learnt. Positions must agree across the batch,
  since one topology is shared, and a batch that does not is refused rather than silently using the first sample's.
- **separate widths** — `encoder_hidden` and `processor_hidden` give the wide-encoder/narrow-processor arrangement the
  MGN examples use, with the projection in and out of the processor made explicit.
- **aggregation** — `aggregation="mean"` divides the incoming-edge aggregate by the in-degree, with a node that
  receives nothing keeping a zero aggregate instead of a NaN.
- **the concat trick** — `concat_trick=True` splits the edge MLP's first `Linear` into its three input blocks and sums
  them, so the `(B, E, 3H)` tensor never exists. It is exact, not an approximation: the weights are the same view.
- **processor checkpointing** — `checkpoint_processor=True` recomputes the processor blocks' activations in the
  backward pass, during training only.

Per-block `activation` was already there and is unchanged.
