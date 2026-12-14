The `.ppx` container stops being a container for one thing. `pinneapple_core.artifact` now stores the eight types a
study is made of — `KINDS = ("solution", "model", "geometry", "mesh", "problem", "dataset", "twin", "report")` — with
a constructor for each: `Artifact.from_geometry`, `from_mesh`, `from_problem`, `from_dataset`, `from_twin` and
`from_report`, alongside the existing `from_solution` and `from_model`. `save()` dispatches on what the object
carries (a `points`/`cells` pair is a mesh, `vertices` or `points`+`regions` a geometry, `pde`+`conditions`+`coords`
a problem spec, `manifest`+`arrays` a dataset bundle, `parts` a twin, a path or bytes a report), so a package that
grows its own mesh class does not have to be added to the dispatcher.

A report is the one artifact whose content is not numbers, and storing it by path would leave the registry pointing
at a file that can change underneath it. It is carried as a member under `files/` and digested like every array, so
`verify` refuses an altered PDF the same way it refuses an altered field; `from_report` takes a path, bytes, or
`text=`, and a bare `str` is always read as a path so a title that looks like a filename cannot be stored as one.

A twin is stored as the ids of its parts rather than a copy of them, which is what keeps `artifact_index.graph` an
honest graph: the twin's edges are the artifacts it names. `_as_payload` picks `model_dump(mode="json")` for a
pydantic manifest (the same dump the bundle writes to `bundle.json`, so the artifact and the dataset agree on what
the manifest says), `to_dict()` for a problem spec, and `to_jsonable` for anything else.

`save()`'s dispatch also had to move the report check ahead of the duck-typed ones: `pathlib.Path` carries `.parts`,
so a report path was being taken for a digital twin.
