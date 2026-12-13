- **`pp.models.capabilities()` answers "can this architecture take my problem".** The registry recorded
  each model's `input_kind` but never said what it meant, so a search for a model that handles a mesh
  graph, or for one that carries a physics loss, meant reading the source of 108 models. The table
  derives the dimensionality and the geometry from the input kind through an explicit map, and
  `pp.models.find(...)` filters on them without ever relaxing a constraint — asking for something no
  model supports returns an empty list and `explain()` names which constraint emptied it. A test
  requires every registered input kind to be classified, so a new architecture fails the suite instead
  of quietly disappearing from every filtered search.
