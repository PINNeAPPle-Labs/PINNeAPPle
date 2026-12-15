A model behind a serving layer reads an array that somebody else parsed, and parsing is where a wrong unit stops
being an error and becomes a number. Every serving layer in this project grew its own parsing; `pinneapple_tools.
serving` is the one boundary, and it keeps two range checks apart because they answer different questions.

**The schema** is the contract with the caller: which fields exist, in which unit, inside which range. A request
that breaks it is **rejected**, with every problem in one list — a caller fixing them one round trip at a time is a
caller who gives up. Unknown fields are rejected too: a field the model does not read is a field the caller believes
is used. A value sent as `{"value": 2000, "unit": "mm"}` to a field declared in metres is refused, not converted.

**The envelope** is where the model is valid, measured from its training inputs by the `ApplicabilityDomain` the
`GuardedPredictor` already carries. A request inside the schema and outside the envelope is a *valid* question the
model cannot answer: it reaches the attached solver (`fallback`, with the audit line naming the case and the
action) or is **abstained** from with the envelope's own reason and the distance to the nearest training input.

So an `Answer` is one of `answered`, `fallback`, `abstained`, `rejected`, and the last two carry no number at all —
`Answer.__post_init__` refuses one that tries. `ServingBoundary` wraps `GuardedPredictor` rather than re-deciding
what it already decides, and refuses at construction a schema whose fields do not match the envelope's names or
dimension: a column in the wrong place is a wrong answer that looks like a right one.

It is on `pp.deploy`, next to the ONNX and TorchScript exporters. The HTTP layer stays where it is — in the
engineering API — and this module still does not claim to be one.
