"The model agrees with the data to 2 %" is a claim that means one thing when the data came from a calibrated
thermocouple with a stated uncertainty and something else entirely when nobody can say which sensor produced it, when
it was last calibrated, or how much it repeats. And the most common way a credibility claim gets inflated is calling
a numerical agreement an experimental validation.

`pinneapple_veriphysics.metrology` makes the first a schema. `Instrument` carries the model, the serial, the range,
the unit and the resolution; `Calibration` carries the points, the date, the standard it was traced to and the
certificate, and derives the slope, the offset, the scatter left by a straight line through the points, and
`corrected()`; `Repeatability` turns repeated readings into the standard uncertainty of their mean, `s/sqrt(n)`. A
`Measurement` refuses a reading outside its instrument's range, and `record()` writes the value, the corrected value,
the uncertainty and the whole instrument next to it — and refuses a bare number, because a value with no instrument
behind it has nothing to repeat.

The second is a rule with teeth. `SOURCES` names the three claims — experimental, numerical_reference, analytical —
and `classify()` decides from the evidence rather than from a label somebody typed: instrument-backed measurements
are experimental, a second discretisation or a bare residual is numerical, a closed form is analytical.
`require_experimental()` raises `MislabeledEvidence` for a claim labelled experimental that carries no measurements,
and for one whose instruments have no serial or no calibration points. That is the case that actually happens, when
a report is assembled from a directory of plots.

`compare()` puts predictions against measurements normalised by each measurement's own uncertainty, so a comparison
against a precise instrument counts for more than one against a coarse one, and reports how many points fell inside
one sigma.
