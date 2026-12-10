# Analyses: the registry as flows

The library's declared analyses as flow nodes (#1696). A node's form is the analysis's own card -- its inputs with their unit and the range the model holds in, prefilled from its example -- its output ports are the outputs it declares, and its step outcome is the status it returns: a case it cannot answer does not run instead of failing. This entry wires two of them, the Darcy friction factor into the Darcy-Weisbach pressure drop, so the number the first one returns and the second one takes is one edge of the flow.

Regenerate with `python -m pinneapple_flow example-flows gallery analyses` (runs every entry, quick and full, and rewrites these files from the runs).

| entry | flow | quick | full |
|---|---|---|---|
| [analysis_chain](analysis_chain/README.md) | `analysis_chain` | done, 1.6 s | done, 0.1 s |
