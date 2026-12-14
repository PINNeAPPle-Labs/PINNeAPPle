A filter that only agrees with itself has not been checked. The state estimators in
`pinneapple_analysis.state_estimation` were exercised against a truth and against each other, which shows the
recursion runs; it does not show the recursion is right, because a step that is wrong in a way that repeats itself
produces a trajectory that looks internally consistent.

`pinneapple_analysis.state_estimation.reference` supplies the other route. For a linear-Gaussian model the posterior
of the whole trajectory is Gaussian and its information matrix is block tridiagonal — the prior contributes `P0^-1`,
each transition `[-F, I]^T Q^-1 [-F, I]`, each observation `H^T R^-1 H`. Solving that one system gives the exact
posterior means and inverting it the exact marginal covariances, with no prediction, no gain and no Joseph form
anywhere in the path. `trajectory()` returns it in `"filter"` mode (each instant conditioned on the prefix of
observations, which is what a filter produces) or `"smoother"` mode (conditioned on all of them), `filter_trajectory()`
drives the library's own `ExtendedKalmanFilter` through the same data, and `compare()` states the distance. The EKF,
which is the Kalman filter with finite-difference Jacobians here, reproduces the exact posterior to 1.5e-13 over 12
steps; a filter with a wrong `Q` or a wrong `P0` is caught, so the comparison has teeth.

The filtered and the smoothed marginal are two right answers to two different questions, and comparing one against
the other fails. That distinction is a test, not a comment: `mode` is explicit and passing the smoother where the
filter belongs is caught.

Missing observations are a first-class case on both sides — a NaN row is not an observation, so the reference omits
its contribution and the filter predicts without updating, which is the same statement a filter makes for a sensor
that went quiet.

`pinneapple_systems.digital_twin.ingest` answers the three questions that decide whether an estimator is being fed
the plant or a fiction. `align()` puts a stream on a uniform `Grid` and labels every instant `observed`, `filled` or
`gap`: repeated timestamps (the later reading wins), out-of-order arrivals, readings outside the grid and readings
that arrived without a number are counted in the report, `"linear"` interpolates between brackets and never
extrapolates, and `max_gap_s` bounds how far a value may be carried. A gap is NaN with the label saying so, not a
zero.

`detect_drift()` fits `measured - reference` as an offset or as an offset plus a rate, using only instants that were
measured on **both** sides — fitting through a filled value would fold the interpolator's error into the calibration
— and refuses when the model leaves a residual the caller considers too large, because a disagreement that an
offset-plus-rate does not explain is not drift. `correct_drift()` subtracts the fit and keeps every provenance label:
removing a bias does not turn a guess into a measurement.

`capabilities()` probes which ingestion protocols actually work here, with three states rather than two: `ready` needs
both the stream class and its client library, `dependency_missing` is a class whose library is absent (which is
neither working nor absent), and `not_implemented` is a protocol with no class at all. MQTT is exercised end to end —
the embedded `MQTTBroker`, a real `MQTTStream` through paho-mqtt, a JSON payload, an `Observation` — and OPC-UA is
reported `dependency_missing` while `OPCUAStream` exists, rather than being claimed to work.
