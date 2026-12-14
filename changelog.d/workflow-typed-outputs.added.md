A workflow step could already cache by content hash, retry a failure, cancel cleanly, resume where it stopped and
record every event. What it could not do was say what it *produces*. A step returned a dict and the next step read
`outputs["energy"]`, with the key and its type agreed between two pieces of code and checked by neither — a typo in
the second one failed several steps later, in the step that consumed the missing value, which is the wrong place to
learn about it.

`Step.produces` declares the outputs by name and type from `dag.TYPES` (`string`, `number`, `bool`, `list`, `dict`,
`file`). `Workflow.validate()` refuses a type it does not know, and the runner calls `check_outputs()` on what the
adapter returned before the step counts as done: a declared port that is missing, or that came back as the wrong
type, fails that step with the name of the port in the message. A step that declares nothing is not checked, so this
is opt-in and costs nothing on the existing workflows.

`bool` is deliberately not a `number`, because `True` is not a measurement: a step that declares
`produces={"energy": "number"}` and returns a flag is wrong in a way that `isinstance(x, (int, float))` would hide.

`tests/test_workflow_orchestration.py` exercises the whole orchestration contract in one place — typed ports, the
content-hash cache (the second run reuses the first and the command runs once), the input-file hash (editing the
deck makes it run again), checkpoint and resume (the mesh step is not redone and a step whose dependency failed is
cancelled with a reason instead of running on a missing input), retry (fails twice, succeeds on the third attempt,
`attempts=3` in the row and two `step.retry` events), cancellation (the running step finishes, the rest never start)
and reproduction from the record (the definition stored in the run, the same `dag_hash` across runs and through a
JSON round trip, and a fresh runner on the same root rebuilding the same graph).
