- **Behavior:** `pp.plugins.find()` returns its matches in plugin-name order regardless of which plugin was loaded or
  inspected first (#1473). It iterated the loader's record dict, so `inspect("z")` before a lookup answered
  `["z", "a"]` where a fresh process answered `["a", "z"]`; the order the contract states is now the order it returns.
