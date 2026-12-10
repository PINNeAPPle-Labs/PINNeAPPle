`Experiment.run(directory)` delivers everything #74 asks for in one call: `experiment.json`, `result.json`,
`model.pt`, `report.md` and `card.json`. Before this, delivering them took three calls — `experiment.save(d)`, then
`run().save(d)`, then the hub's card generator — and forgetting the first one made the card refuse with a
`FileNotFoundError` that said nothing about what had been left out. `run()` with no argument still returns the result
and writes nothing.

`ExperimentResult.report()` is new: the run as Markdown, with each metric on its own row and its unit beside it (a
relative L2 is dimensionless, an rmse is not), the reference it was scored against, and a section that says in as many
words that nothing verified the numbers. `ExperimentResult.card()` / `write_card()` delegate to
`pinneapple_hub.experiment_card.card_from_record` rather than reimplementing the card: that generator already refuses a
record with no metric and already carries the licence, citation and validity domain.
