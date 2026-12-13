- **`pp.domain.CoordinateSystem`: the three orthogonal frames, with the scale factors an operator needs.**
  Cartesian, cylindrical and spherical, converting both ways and returning `(h_1, h_2, h_3)` as a *function
  of the point* — which is the whole reason it is not a constant: the same pipe is a box in cylindrical
  coordinates and an annulus in Cartesian ones, and a Cartesian Laplacian reused in a cylindrical case is
  silently wrong. `jacobian_determinant` gives the volume element; a negative radius is refused because it
  names no point.

- **`pp.domain.Interface`: the surface between two subdomains, and what has to hold across it.**
  `continuity`, `flux` and `robin`, with the fields exchanged and the tag on each side. It refuses the three
  ways an interface becomes a silent no-op — the same subdomain on both sides, no field exchanged, a tag on a
  side that is not in the interface — and `check()` reports an interface naming a subdomain the problem does
  not declare, or two conditions for one field on one surface.

- A test proves one `pp.domain.Domain` feeds the mesher, the sampler and the problem spec, and that the
  three agree. Three copies of the same two numbers is three chances for them to disagree.
