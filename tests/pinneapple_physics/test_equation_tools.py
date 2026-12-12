import pytest
from pinneapple_physics.foundation import equation
from pinneapple_physics.equation_tools import compile_residual, add_term, symbolic_residual
from pinneapple_physics.dimensional_checks import check_dimensions

def force():
    return equation("newton", "1", lhs="m*a", rhs="F",
                    variables={"a":"m/s^2","F":"N"}, parameters={"m":"kg"})

def test_force():
    e = force()
    assert compile_residual(e)(m=2,a=3,F=6) == 0
    assert check_dimensions(e) == (1,1,-2,0,0,0)
    new = add_term(e, version="2", term="drag", variables={"drag":"N"})
    assert compile_residual(new)(m=2,a=3,F=5,drag=1) == 0
    assert new.fingerprint() != e.fingerprint()
    assert check_dimensions(new) == check_dimensions(e)

def test_reject():
    with pytest.raises(ValueError):
        add_term(force(), version="2", term="unknown")
    with pytest.raises(ValueError):
        add_term(force(), version="2", term="__import__('os')")
    wrong = add_term(force(), version="2", term="a")
    with pytest.raises(ValueError):
        check_dimensions(wrong)

def test_symbolic():
    pytest.importorskip("sympy")
    assert str(symbolic_residual(force())) == "-F + a*m"

def test_evidence():
    from pinneapple_physics.foundation_verification import verify_equation
    ledger = verify_equation(force())
    assert ledger.status("newton:syntax") == "passed"
    assert ledger.status("newton:dimensions") == "passed"
