- **Model profiles read from the problem, not written by hand** (#455). `ModelProfile.from_problem(problem,
  training_params=..., preset=...)` derives a model card from the case itself: the equations from a new
  `CASE_EQUATIONS` table (preset name, problem name or PDE kind -> an `EQUATIONS` entry, each entry naming the file
  that defines that equation), the assumptions from that entry plus the ones the case type declares, the mechanisms
  from the entry's `represents` side, and the training envelope from `Envelope.from_samples` over the training
  parameters (or `{"nu": (0.005, 0.02)}` ranges). `profile_features(problem)` returns the numbers the audit reads —
  every numeric parameter plus the dimensionless ones from `regime_features` — with the rule that produced each, so
  "Re = 6e4" is always answerable with "U = 1.2 m/s, D = 0.05 m, nu = 1e-6 m2/s". `profile_from_run(run, store=...)`
  does the same for a lab run: family from the run's `architecture`, equations from the `preset` it recorded, and the
  envelope from the physical parameters of every completed run of that experiment (the sweep, not the last point),
  naming the training knobs it left out. A `burgers_1d` PINN gets `advection-diffusion`, `advection_dominated`,
  and `{'nu': (0.005, 0.02)}` from the training set with no manual input; a case the catalogue does not cover gets no
  equations and a note saying so instead of a plausible guess.
- **A knowledge graph per problem, and the decisions it justifies** (#458). `ProblemGraph.from_problem(problem)`
  instantiates the catalogue for one case: its features with their provenance, the phenomena its numbers trigger
  (`turbulence: ACTIVE`, `laminar or transitional flow: ACTIVE`), the status of every assumption (VALID, MARGINAL,
  VIOLATED, UNKNOWN) and of every equation of the catalogue, and the mechanisms the case requires that its equations
  do not represent. It subclasses `PhysicsKnowledgeGraph`, so `unrepresented`, `explain` and the rest keep working, and
  `to_mermaid()` draws only the case's part. On top of it, `justify_decisions(problem)` (or `graph.decisions()`)
  records the simulator, the turbulence model, the mesh and resolution, and the model family as `JustifiedDecision`
  objects — options, chosen option, justification, the graph node ids it rests on, evidence (or its absence),
  confidence, and every rejected alternative with the reason it lost. The exclusions and the scores are
  `pinneapple_decision`'s (constraints, rule backend, `PhysicsDecider` with L0 debiasing), and the rules read the
  graph, so a pipe at Re = 6e4 rejects the laminar model with "its assumption laminar is violated here (Re <= 2.3e+03
  (Re = 6e+04): VIOLATED)", rejects `lbm` for not representing turbulent transport, rejects a correlation because the
  case asks for a field, and lands on OpenFOAM + k-omega SST + a wall-function mesh with a three-grid GCI study.
