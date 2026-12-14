Two gaps closed, both of them about what a thing can *answer* rather than what it can compute.

**A twin has one lifecycle.** The library had two halves that were never the same object: `DigitalTwin` (a runtime
state, fed by sensors, predicting on a coordinate grid) and `TwinPackage` (calibrated from an operating record,
carrying a structure, a validity envelope and the out-of-sample metrics, and able to write itself to `twin.json`).
"What can a twin do" therefore had two answers depending on which half you were holding, and the caller had to know
which. `pinneapple_systems.digital_twin.api.Twin` holds one of each and answers all eight verbs — create, update,
predict, simulate, visualize, validate, save, load — by handing the question to the half that can. There is no
physics, no filter and no fit in it. A verb whose half is absent refuses by name (`"this twin has no package to
validate"`) instead of returning an empty dict that reads like a pass, and a calibrated package is explicitly not
allowed to answer `simulate()`: a fit is not a simulation and will not be presented as one.

A twin needs no CAD and no neural network. The model is any callable taking the coordinate array, the process any
callable taking the controls; nothing in the lifecycle imports a mesh, a scene or torch. `Twin.save` writes both
halves to one named file, and a runtime comes back only when its model is passed in again — a twin file with code in
it is a security problem, not a feature.

**Components compose through typed ports.** A thermal component hands out a heat flux in W/m²; a structural one takes
a temperature in K. Joining them produces no stack trace, only a plausible number. `Port` declares the name, the
quantity, the unit and the direction, and `System.check()` refuses a mismatch with both port names in the message,
along with an out-to-out connection and an input nobody feeds. `System.order()` steps producers before consumers and
refuses a cycle.

Composition must not launder evidence: each component carries the record it was validated on, `System.evidence()`
hands it back untouched and keyed by component, and `System.validated()` makes a component that has none visible
rather than counting the system as validated.

`System.run()` advances on the smallest rate and steps each component when its own interval is due; a consumer whose
producer has not stepped yet keeps its owed time and waits instead of advancing on a value that is not there, and an
input that never arrives is an error rather than a state the run invented. `System.conservation()` measures each
interface through `transfer.check`: conservation to round-off, constant preservation exactly, and the first-order
accuracy reported so a caller can see what the conservation cost.
