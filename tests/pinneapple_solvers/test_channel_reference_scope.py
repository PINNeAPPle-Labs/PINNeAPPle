"""Guard #3762: the registered inlet/outlet channel is not a periodic duct."""
import pytest

import pinneapple as pp
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver


def test_channel_reference_refuses_periodic_duct_substitute():
    spec = pp.get_preset("channel_flow_3d")
    assert spec.fields == ("u", "v", "w", "p")
    assert [c.name for c in spec.conditions] == ["inlet", "outlet_dp_dn", "walls"]
    # No native solver in the FDM dispatcher represents this inlet/outlet
    # contract. Returning a scalar or a periodic body-force solution would
    # give incorrect training labels. Remove this guard only when full vector
    # reference support and the outlet/gauge contract are implemented.
    with pytest.raises(NotImplementedError):
        FDMSolver(nx=8, ny=8).solve_from_spec(spec)
    with pytest.raises(pp.MethodNotAvailable):
        pp.solve(spec.name, method="reference")
