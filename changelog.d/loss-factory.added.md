- **`pp.losses`: the terms, the weighting schemes, and a per-term record.** The terms were in
  `pinneapple_core.loss` and the seven balancers in `pinneapple_neural.trainer`, neither reachable by the
  name a user types for "what is my loss made of". Both are re-exported as the same objects, with
  `balancers()` listing the schemes and `balancer(name)` refusing an unknown one by naming the ones that
  exist.

- **`LossTracker` (new).** A combined loss is one number, and one number is what a reader cannot
  diagnose: when training stalls the question is which term and by how much its weight has drifted. The
  tracker records, per step and per term, the value, the weight in force and the **measured** gradient
  norm, plus the drift and a negligible-term flag. A term whose gradient cannot be measured reports
  `None`, never `0.0` — zero would read as "this term trains nothing", a much stronger claim.
