"""Independent axisymmetric water-to-water conjugate heat transfer reference.

Prescribed fully developed laminar tube/annulus flow, not a momentum solve.
Finite annular control volumes, fitted interfaces, axial conduction, backward
Euler, conservative first-order upwind advection; no phase change or rating.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

LIMITATIONS = (
    "Single-phase constant-property water, prescribed fully developed "
    "laminar axial profiles; no entrance momentum development, buoyancy, "
    "headers, turbulence, fouling or external losses. Axisymmetric reference "
    "is not the original 3D OpenFOAM case or industrial qualification."
)


@dataclass(frozen=True)
class CHTConfig:
    inner_radius_m: float = 0.0215
    wall_thickness_m: float = 0.003
    cold_gap_m: float = 0.016
    length_m: float = 0.55
    hot_mass_kg_s: float = 0.01
    cold_mass_kg_s: float = 0.013
    hot_inlet_k: float = 325.5
    cold_inlet_k: float = 294.0
    wall_conductivity_w_m_k: float = 16.0
    nr_hot: int = 16
    nr_wall: int = 8
    nr_cold: int = 16
    nz: int = 64
    duration_s: float = 40.0
    steps: int = 160

    def __post_init__(self):
        vals = np.array(list(asdict(self).values()), float)
        if not np.isfinite(vals).all():
            raise ValueError("Finite configuration required")
        if not (
            0.015 <= self.inner_radius_m <= 0.035
            and 0.001 <= self.wall_thickness_m <= 0.006
            and 0.008 <= self.cold_gap_m <= 0.03
            and 0.3 <= self.length_m <= 1.0
            and 0 <= self.hot_mass_kg_s <= 0.02
            and 0 <= self.cold_mass_kg_s <= 0.03
            and 280 <= self.cold_inlet_k <= self.hot_inlet_k <= 345
            and 0.5 <= self.wall_conductivity_w_m_k <= 40
            and 0 < self.duration_s <= 200
        ):
            raise ValueError("Outside civil laboratory reference envelope")
        if any(
            not isinstance(v, int) or v < 2
            for v in (self.nr_hot, self.nr_wall, self.nr_cold, self.nz, self.steps)
        ):
            raise ValueError("Integer mesh/time counts >=2 required")
        if (self.nr_hot + self.nr_wall + self.nr_cold) * self.nz > 100000 or self.steps > 4000:
            raise ValueError("Mesh/time budget exceeded")
        reh = 2 * self.hot_mass_kg_s / (np.pi * self.inner_radius_m * 0.001)
        rec = (
            2
            * self.cold_mass_kg_s
            / (
                np.pi
                * (2 * (self.inner_radius_m + self.wall_thickness_m) + self.cold_gap_m)
                * 0.001
            )
        )
        if max(reh, rec) > 500:
            raise ValueError("Outside declared low-Re reference")


def axes(c):
    a = c.inner_radius_m
    b = a + c.wall_thickness_m
    d = b + c.cold_gap_m
    r = np.r_[
        np.linspace(0, a, c.nr_hot + 1),
        np.linspace(a, b, c.nr_wall + 1)[1:],
        np.linspace(b, d, c.nr_cold + 1)[1:],
    ]
    z = np.linspace(0, c.length_m, c.nz + 1)
    return r, z


def radial_profiles(c, r):
    """Exact cell-integrated profile via closed-form primitive, normalized mass."""
    a = c.inner_radius_m
    b = a + c.wall_thickness_m
    d = b + c.cold_gap_m
    h = r[: c.nr_hot + 1]
    x = r[-c.nr_cold - 1 :]
    hp = a * a * h * h / 2 - h**4 / 4
    # integral r*(d²-r²-(d²-b²)*ln(d/r)/ln(d/b)) dr
    ap = (
        d * d * x * x / 2
        - x**4 / 4
        - (d * d - b * b) / np.log(d / b) * (x * x / 2 * np.log(d / x) + x * x / 4)
    )
    mh = c.hot_mass_kg_s * np.diff(hp) / np.diff(hp).sum()
    mc = c.cold_mass_kg_s * np.diff(ap) / np.diff(ap).sum()
    return np.r_[mh, np.zeros(c.nr_wall), -mc]


def mesh(c):
    r, z = axes(c)
    rr = (r[:-1] + r[1:]) / 2
    zz = (z[:-1] + z[1:]) / 2
    area = np.pi * np.diff(r * r)
    vol = area[:, None] * np.diff(z)[None, :]
    region = np.repeat(np.arange(3), [c.nr_hot, c.nr_wall, c.nr_cold])
    capacity = vol * np.where(region == 1, 8000 * 500, 998 * 4180)[:, None]
    k = np.where(region == 1, c.wall_conductivity_w_m_k, 0.6)
    # logarithmic resistance across fitted cylindrical interface exactly sums
    # two half-cell resistances, all faces use physical annular/cylindrical areas.
    gr = (
        2
        * np.pi
        * np.diff(z)[None, :]
        / (
            np.log(r[1:-1] / rr[:-1])[:, None] / k[:-1, None]
            + np.log(rr[1:] / r[1:-1])[:, None] / k[1:, None]
        )
    )
    gz = k * area / (z[1] - z[0])
    gh = 2 * gz
    flow = radial_profiles(c, r)
    ids = np.arange(vol.size).reshape(vol.shape)
    query = np.column_stack((np.repeat(rr, c.nz), np.zeros(vol.size), np.tile(zz, len(rr))))
    return dict(
        r_faces_m=r,
        z_faces_m=z,
        region=region,
        volume_m3=vol,
        capacity_j_k=capacity,
        radial_conductance_w_k=gr,
        axial_conductance_w_k=gz,
        face_mass_kg_s=flow,
        query_m=query,
        ids=ids,
        inlet_conductance_w_k=gh,
    )


def assemble(c, m):
    ids = m["ids"]
    nz = c.nz
    n = ids.size
    rows = []
    cols = []
    vals = []
    b = np.zeros(n)

    def term(i, j, v):
        rows.append(int(i))
        cols.append(int(j))
        vals.append(float(v))

    def conduct(i, j, g):
        term(i, i, g)
        term(i, j, -g)
        term(j, j, g)
        term(j, i, -g)

    for i in range(ids.shape[0] - 1):
        for j in range(nz):
            conduct(ids[i, j], ids[i + 1, j], m["radial_conductance_w_k"][i, j])
    for i in range(ids.shape[0]):
        f = m["face_mass_kg_s"][i] * 4180
        gz = m["axial_conductance_w_k"][i]
        for j in range(nz - 1):
            left, right = ids[i, j], ids[i, j + 1]
            conduct(left, right, gz)
            if f >= 0:
                term(left, left, f)
                term(right, left, -f)
            else:
                term(left, right, f)
                term(right, right, -f)
        # inlet Dirichlet by region even for zero-flow conductive control
        if m["region"][i] != 1:
            hot = m["region"][i] == 0
            inlet = ids[i, 0] if hot else ids[i, -1]
            outlet = ids[i, -1] if hot else ids[i, 0]
            g = m["inlet_conductance_w_k"][i]
            term(inlet, inlet, g)
            term(outlet, outlet, abs(f))
            b[inlet] += (g + abs(f)) * (c.hot_inlet_k if hot else c.cold_inlet_k)
    return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc(), b


def fluxes(c, m, t):
    """Independent oriented face heat fluxes (positive +r/+z), watts."""
    fr = np.zeros((t.shape[0] + 1, t.shape[1]))
    fz = np.zeros((t.shape[0], t.shape[1] + 1))
    fr[1:-1] = m["radial_conductance_w_k"] * (t[:-1] - t[1:])
    f = m["face_mass_kg_s"] * 4180
    fz[:, 1:-1] = m["axial_conductance_w_k"][:, None] * (t[:, :-1] - t[:, 1:]) + f[
        :, None
    ] * np.where(f[:, None] >= 0, t[:, :-1], t[:, 1:])
    h = m["region"] == 0
    k = m["region"] == 2
    g = m["inlet_conductance_w_k"]
    fz[h, 0] = f[h] * c.hot_inlet_k + g[h] * (c.hot_inlet_k - t[h, 0])
    fz[h, -1] = f[h] * t[h, -1]
    fz[k, -1] = f[k] * c.cold_inlet_k + g[k] * (t[k, -1] - c.cold_inlet_k)
    fz[k, 0] = f[k] * t[k, 0]
    return fr, fz


def initial(c, m):
    t = np.array([c.hot_inlet_k, (c.hot_inlet_k + c.cold_inlet_k) / 2, c.cold_inlet_k])
    return np.broadcast_to(t[m["region"], None], m["volume_m3"].shape).copy()


def solve(c):
    m = mesh(c)
    a, b = assemble(c, m)
    dt = c.duration_s / c.steps
    cap = m["capacity_j_k"].ravel() / dt
    lu = splu(a + diags(cap, format="csc"))
    t = initial(c, m)
    history = [t.copy()]
    rflux = []
    zflux = []
    for _ in range(c.steps):
        t = lu.solve(cap * t.ravel() + b).reshape(t.shape)
        fr, fz = fluxes(c, m, t)
        history.append(t.copy())
        rflux.append(fr)
        zflux.append(fz)
    return dict(
        **{k: v for k, v in m.items() if k != "ids"},
        time_s=np.linspace(0, c.duration_s, c.steps + 1),
        temperature_k=np.asarray(history),
        radial_heat_w=np.asarray(rflux),
        axial_heat_w=np.asarray(zflux),
    )


def local_ledger(c, m, old, new):
    fr, fz = fluxes(c, m, new)
    storage = m["capacity_j_k"] * (new - old) / (c.duration_s / c.steps)
    net = fr[:-1] - fr[1:] + fz[:, :-1] - fz[:, 1:]
    scale = max(np.linalg.norm(storage), np.linalg.norm(net), 1.0)
    return float(np.linalg.norm(storage - net) / scale), fr, fz, storage, net


def metrics(c, m, history):
    h = m["region"] == 0
    k = m["region"] == 2
    f = m["face_mass_kg_s"]
    t = history[-1]
    hot_out = float(np.dot(f[h], t[h, -1]) / max(c.hot_mass_kg_s, 1e-30))
    cold_out = float(np.dot(-f[k], t[k, 0]) / max(c.cold_mass_kg_s, 1e-30))
    # These are advective outlet weighted temperatures, not area-temperature estimates.
    return dict(
        hot_outlet_k=hot_out,
        cold_outlet_k=cold_out,
        hot_advective_loss_w=float(c.hot_mass_kg_s * 4180 * (c.hot_inlet_k - hot_out)),
        cold_advective_gain_w=float(c.cold_mass_kg_s * 4180 * (cold_out - c.cold_inlet_k)),
    )


def audit(c, result):
    m = mesh(c)
    for k, v in m.items():
        if k != "ids" and not np.array_equal(result[k], v):
            raise ValueError("Native grid/physics input mismatch: " + k)
    hist = np.asarray(result["temperature_k"])
    time = np.linspace(0, c.duration_s, c.steps + 1)
    if (
        hist.shape != (c.steps + 1, *m["volume_m3"].shape)
        or not np.isfinite(hist).all()
        or not np.array_equal(result["time_s"], time)
        or not np.array_equal(hist[0], initial(c, m))
    ):
        raise ValueError("Incomplete native evolution")
    dt = c.duration_s / c.steps
    d = dict(
        mass_relative=max(
            abs(m["face_mass_kg_s"][m["region"] == 0].sum() - c.hot_mass_kg_s),
            abs(m["face_mass_kg_s"][m["region"] == 2].sum() + c.cold_mass_kg_s),
        )
        / max(c.hot_mass_kg_s, c.cold_mass_kg_s, 1e-10),
        volume_relative=abs(m["volume_m3"].sum() - np.pi * m["r_faces_m"][-1] ** 2 * c.length_m)
        / (np.pi * m["r_faces_m"][-1] ** 2 * c.length_m),
    )
    local = []
    region_sum = np.zeros(3)
    region_abs = np.zeros(3)
    boundary = 0.0
    interface = np.zeros(2)
    for i, (old, new) in enumerate(zip(hist[:-1], hist[1:], strict=False)):
        err, fr, fz, s, n = local_ledger(c, m, old, new)
        if not np.array_equal(fr, result["radial_heat_w"][i]) or not np.array_equal(
            fz, result["axial_heat_w"][i]
        ):
            raise ValueError("Native face flux mismatch")
        local.append(err)
        for j in range(3):
            reg = m["region"] == j
            region_sum[j] += dt * (s[reg] - n[reg]).sum()
            region_abs[j] += dt * (np.abs(s[reg]).sum() + np.abs(n[reg]).sum())
        boundary += dt * (fz[:, 0] - fz[:, -1]).sum()
        interface += dt * np.array([fr[c.nr_hot].sum(), fr[c.nr_hot + c.nr_wall].sum()])
    change = float(np.sum(m["capacity_j_k"] * (hist[-1] - hist[0])))
    d.update(
        local_energy_relative=max(local),
        regional_energy_relative=float(np.max(np.abs(region_sum) / np.maximum(region_abs, 1.0))),
        global_energy_relative=abs(change - boundary) / max(abs(change), abs(boundary), 1.0),
        temperature_bound_k=max(
            float(hist.max() - c.hot_inlet_k), float(c.cold_inlet_k - hist.min()), 0.0
        ),
        stored_energy_change_j=change,
        boundary_heat_in_j=boundary,
        hot_wall_heat_j=float(interface[0]),
        wall_cold_heat_j=float(interface[1]),
        min_temperature_k=float(hist.min()),
        max_temperature_k=float(hist.max()),
    )
    return d | metrics(c, m, hist)


def manufactured_conduction(c):
    """Independent static harmonic-mode forcing, uniform k, zero advection.
    T=T0+sin²(pi z/L)*(1-r²/R²)²; exact zero normal derivatives at
    exterior and ends, exact common inlet Dirichlet at both axial ends.
    Solve the same fitted operator with analytic nonzero source.
    """
    from dataclasses import replace

    cc = replace(
        c,
        hot_mass_kg_s=0.0,
        cold_mass_kg_s=0.0,
        hot_inlet_k=300.0,
        cold_inlet_k=300.0,
        wall_conductivity_w_m_k=0.6,
    )
    m = mesh(cc)
    a, b = assemble(cc, m)
    r = m["query_m"][:, 0]
    z = m["query_m"][:, 2]
    R = m["r_faces_m"][-1]
    L = cc.length_m
    f = (1 - (r / R) ** 2) ** 2
    g = np.sin(np.pi * z / L) ** 2
    lapf = -8 / R**2 + 16 * r * r / R**4
    lapg = 2 * (np.pi / L) ** 2 * np.cos(2 * np.pi * z / L)
    exact = f * g
    source = -0.6 * (lapf * g + f * lapg)
    num = splu(a).solve(b + source * m["volume_m3"].ravel()) - 300.0
    return float(np.linalg.norm(num - exact) / np.linalg.norm(exact))
