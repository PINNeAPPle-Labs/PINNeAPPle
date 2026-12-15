The process library is a set of solvers — `steady_state` for an exchanger, `rapid_steady_state_profile` for a pipe,
the IEC 60534 sizing for a valve — and a solver in a module is not a component. A component has a geometry, the
parameters, the equations it actually solves, the ports it connects through and the solvers that are valid for it,
and those were living in the head of whoever wrote the solver.

`pinneapple_systems/process_components/catalog.py` bundles them into `EngineeringComponent`, which refuses to be
built without the parts: no equations, no compatible solver, no input or output port, a port declared twice or a
zero dimension each raise at construction. Three entries wrap what the library already solves — pipe, exchanger,
control valve — with ports that carry a quantity and a unit, so they plug straight into a multiphysics `System`.

The part that matters is `evidence()`, which checks each component **on its own**, against a reference that needs
no system around it. The pipe's friction factor against the laminar closed form `64/Re` exactly and against
Swamee-Jain within the one percent that explicit approximation claims (measured 0.37 %), and its pressure drop
against the Darcy-Weisbach arithmetic on its own outputs. The exchanger's energy balance at three operating points
— 9.0e-16 relative — plus effectiveness inside [0, 1] and no second-law crossing at either end of a counterflow.
The valve against the IEC 60534 sizing worked out by hand, the square-root law of flow against pressure drop, and
the refusal of a reversed pressure difference.

Doing it here rather than in a system test is the point: a component that is wrong is wrong before it is placed
anywhere, and a system test that passes tells you the errors cancelled. A component that carries no check says so
instead of passing.

`System(boundaries=...)` is new alongside it: an input given from outside is a boundary condition, not a wiring
error, and the check now distinguishes the two.
