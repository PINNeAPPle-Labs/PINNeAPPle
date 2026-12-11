from pinneapple.geometry_applicability import fit_envelope, screen_geometry


def test_geometry_envelope():
    edges = [[0,1],[1,0]]
    points = [[0.,0.],[1.,0.]]
    envelope = fit_envelope([{"coordinates": points, "edges": edges}])
    assert screen_geometry(points, edges, envelope)["status"] == "INSIDE_ENVELOPE"
    result = screen_geometry([[0.,0.],[3.,0.]], edges, envelope)
    assert result["status"] == "OUTSIDE_ENVELOPE"
    assert result["physics_verified"] is False
