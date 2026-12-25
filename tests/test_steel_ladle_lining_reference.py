"""Civil indicative steel ladle geometry, independent columns and floor mapping checks."""

import numpy as np

from pinneapple_twin3d.wear.steel_ladle_lining_reference import case, study, surface


def test_actual_radial_floor_surface():
    s = surface()
    assert set(s["zone"]) == set(range(4))
    assert np.all(s["area"] > 0)
    assert len(s["vertices"]) == 4 * len(s["area"])
    assert len(s["faces"]) == 2 * len(s["area"]) - 36
    floor = s["zone"] == 3
    floor_points = s["centers"][floor]
    assert np.ptp(floor_points[:, 1]) < 1e-12
    assert (
        abs(
            s["exact_zone_area"][3]
            - np.pi
            * (
                np.max(
                    np.hypot(
                        s["vertices"][s["faces"][s["face_cell"] >= np.flatnonzero(floor)[0]]][
                            :, :, 0
                        ],
                        s["vertices"][s["faces"][s["face_cell"] >= np.flatnonzero(floor)[0]]][
                            :, :, 2
                        ],
                    )
                )
            )
            ** 2
        )
        < 1e-10
    )
    tris = s["vertices"][s["faces"]]
    assert np.all(
        np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) > 0
    )
    assert np.all(np.isfinite(s["local_angle"]))


def test_independent_geometry_and_thermal_refinement():
    s = study()
    assert (
        s["geometry"][-1]["total_relative_area_error"]
        < s["geometry"][0]["total_relative_area_error"]
    )
    assert s["steady_outer_error"] < 1e-5
    assert s["equilibrium_error"] < 1e-9
    for key in ("spatial", "temporal"):
        vals = [x["stored"] for x in s[key]]
        assert abs(vals[-1] - vals[-2]) < abs(vals[1] - vals[0])


def test_generic_surface_map_and_energy():
    x = case([1, 1, 1, 500, 0.02, 0.5])
    assert np.all(x["exposure"] > 300)
    assert np.all(x["remaining"] > 0)
    assert np.all(x["wear"] >= 0)
    assert x["residual"].max() < 1e-9
    assert x["max_step_residual"] < 1e-9
    assert x["global_residual"] < 1e-9
    assert x["temperature"].shape == (len(x["area"]), 12)
