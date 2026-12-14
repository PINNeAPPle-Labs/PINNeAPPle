- `pp.generate_part(requirements, ...)` turns a description into a real B-rep CAD part without the model ever writing
  geometry: the answer is a geometry IR of fifteen checked operations (`pinneapple_design.generative.ir`), the library
  validates it (every dimension is a number or a named parameter, every constraint reads a measurement a build
  reports), the CadQuery/OpenCASCADE kernel builds and measures it (`compile_spec`: volume, area, envelope, solids,
  interference between components), and `geometry_gate` decides whether it may be called generated. A refusal -- the
  IR's numbered problems, the kernel's message, or the failed checks with their numbers -- goes back to the model as a
  repair request, and every attempt is kept in the result. `sample_variants` walks the declared ranges with a seeded
  Latin hypercube and builds and gates each variant at no further model cost. `pp.generative` exposes the stages
  separately, the exports are a genuine STEP plus an STL of the same solid, and the `mesh_ready` key stays `None`
  because no mesher was asked: `docs/guides/generative_cad.md`.
- `call_llm(provider="anthropic", base_url=...)` now passes the URL to the client, so any endpoint speaking the
  Anthropic Messages API (an internal gateway in front of Claude, a proxy) is reachable through the shared provider
  layer; without it the SDK's own default and `ANTHROPIC_BASE_URL` still apply.
