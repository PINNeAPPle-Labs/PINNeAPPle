- **Ten more namespaces resolve**: `pp.twin`, `pp.visualize`, `pp.compute`, `pp.deploy`, `pp.discover`,
  `pp.components`, `pp.multiphysics`, `pp.training`, `pp.equations` and `pp.materials`. Each binds the
  implementation that already existed — the digital-twin runtime, the field renderers, the backend switch,
  the ONNX/TorchScript exporters, the inverse-problem machinery, the 1-D process components, the declared
  couplings, the trainer, the symbolic PDE compiler and the ontology material — as the same objects, with
  a test asserting identity so a second class with the same name cannot appear. What each one does *not*
  claim is written in its docstring: `pp.deploy` has no serving stack, `pp.materials` has no sourced
  materials library, `pp.compute` has no remote backend abstraction.
