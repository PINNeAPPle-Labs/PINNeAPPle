A `.ppx` file carries a state dict and the recipe to rebuild the model around it. That is enough to load a model and
not enough to trust one, and it is also enough to run code.

**The card.** `pinneapple_core.model_card.ModelCard` names the seven things a stored model has to be able to say:
architecture, weights, preprocessing, schema, training, dataset and validation. `card_from_artifact` fills each from
what the file actually carries and invents nothing — a file written without validation evidence reads `incomplete`,
and `check()` says what a reader cannot do without each missing section rather than returning a bare list. A card that
guessed at its own validation would be worse than one that admits it has none. `Artifact.card()` returns it.

**The loading policy.** Unpickling weights was already confined (`torch.load(..., weights_only=True)`), but a file
also names the **class to instantiate** and the arguments to instantiate it with, and building whatever a file names
is code execution by another route: `build_model` on a manifest naming `os:system` would have called it.
`REBUILD_PACKAGES` confines the rebuild to this library's own modules and `torch.nn`, `require_rebuildable` refuses
anything else by name with the packages that would have been allowed, and `build_model(allow=...)` widens the policy
only when a caller decides to. The match is on a package boundary, so `pinneapplex` is not `pinneapple`.

Two smaller holes closed on the way: `load` now refuses a member whose digest no longer matches the manifest *and* a
state dict that unpickled to something that is not tensors, at the boundary of the file and with the reason, instead
of letting an `AttributeError` escape from further in; and a manifest entry that is a bare string rather than a digest
record is reported as a problem instead of raising.
