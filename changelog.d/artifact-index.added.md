- **`pinneapple_core.artifact_index`: artifacts addressed by content, and the graph between them.**
  A `.ppx` already refused a member whose sha256 did not match its manifest; what a directory of results
  could not answer was *which of these produced which* and *is this the artifact I validated yesterday*.
  The digest is the sha256 of the file, so two copies of the same run share it and one changed byte
  breaks it; `dependencies()` reads what the manifest says the result was built from; `index()` and
  `graph()` resolve edges only between datasets and models — a problem names no file, so resolving its
  name would draw an edge between two unrelated runs that happen to share it, which is a guessed edge
  and the one thing a provenance graph must never produce. `verify()` loads every artifact so a changed
  member is refused by the registry rather than by a user.
