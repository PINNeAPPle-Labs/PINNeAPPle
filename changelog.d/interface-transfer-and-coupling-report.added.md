Two solvers coupled at an interface almost never discretise it the same way, and interpolating point values across
the seam is the easy thing to do and the wrong one: the flux that leaves one side does not arrive at the other, so a
coupled run converges to a solution that quietly creates or destroys heat, mass or force at the seam.

`pinneapple_simulation.multiphysics.transfer` moves the field by **overlap** instead. A target cell's value is the
length- (or area-) weighted average of the source cells it covers, so the integral is preserved exactly and a constant
field arrives as the same constant, whatever the two discretisations are — neither has to be a refinement of the
other. `transfer_2d` is the tensor product of the two 1-D transfers, which conserves the area integral a surface flux
needs; a genuinely unstructured interface is out of scope rather than approximated.

`check()` measures the transfer instead of trusting it: `conservation_error` and `constant_error` are at round-off,
`linear_l1` is the accuracy, and it comes out first order over 4/8/16/32 cells — the honest price of conservation
without a mortar space, reported so a caller can see what the conservation cost. A target cell the source does not
reach is zero and `Transfer.uncovered` says how much of the target that was, because a coupling that silently fills a
gap with zero is the failure this reports instead.

`coupling.convergence()` gives the three strategies one report — interface residual, iterations, the residual history
and the measured contraction rate — and `require_converged()` refuses a run that stopped with the seam still moving: a
coupled answer is one when the interface stopped moving, not when the loop stopped. `one_way` used to return an empty
history and `converged: True`; it now reports the defect it leaves, which is the difference between the value the
first participant was solved with and the value the second hands back.
