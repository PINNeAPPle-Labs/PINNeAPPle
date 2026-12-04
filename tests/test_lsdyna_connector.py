import numpy as np
import pytest
from pinneapple_simulation.external_solvers.lsdyna import check_trajectory, run_case

def test_deformed_coordinates():
    x = np.zeros((2, 3))
    u = np.ones((2, 2, 3))
    np.testing.assert_array_equal(check_trajectory([0, 1], x, u), u)

def test_invalid_time():
    with pytest.raises(ValueError):
        check_trajectory([1, 0], np.zeros((2, 3)), np.zeros((2, 2, 3)))

def test_missing_executable(tmp_path):
    deck = tmp_path / "case.k"
    deck.write_text("*KEYWORD\n*END\n")
    with pytest.raises(FileNotFoundError):
        run_case(deck, str(tmp_path / "missing"))
