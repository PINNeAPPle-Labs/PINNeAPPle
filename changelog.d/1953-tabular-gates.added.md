`pinneapple_veriphysics.tabular_gates` extends verification to models with no gradient and no field. Five gates --
held-out error, physical bounds, conservation from a supplied observable, domain of validity, and the PDE residual --
each answer **passed**, **failed**, **inconclusive** or **unsupported**, and only the first is a pass. The residual is
`unsupported` by construction for a tabular model, because there is no reconstructed field for a numerical operator to
differentiate; saying so is the point. The evidence is machine-readable and can be sealed into an `EvidenceLedger`.
