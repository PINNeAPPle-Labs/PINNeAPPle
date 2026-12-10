The design loop's Pareto set now contains only designs the solver has run. The surrogate's own front members were
being merged into `run.pareto` and printed as candidates; they are now kept in `run.pareto_predicted`, labelled
`source: "surrogate"`, and stated in the Markdown as *not* validated. Each Pareto member carries `source: "solver"`,
and `verified` keeps its established meaning — a verification round re-ran it — with `re_verified` saying the same
thing explicitly, so a DOE row that landed on the front is no longer printed as "predicted" when the solver had in
fact evaluated it. The summary counts `n_pareto_validated` and `n_pareto_predicted` separately.
