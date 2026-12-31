"""HX-101: steady adiabatic water/water counterflow, no phase change.

Illustrative constant cp = 4.18 kJ/(kg K), legacy fixed U calibrated to UA = 5 kW/K at the default geometry.
The fouling input is an imposed reduction in UA, not a measured deposit.
"""
import math

DEFAULTS = {"hot_c": 85, "cold_c": 20, "hot_kg_s": 1, "cold_kg_s": 1.5, "loss_pct": 30,
            "tubes": 19, "diameter_mm": 20, "length_m": 3}


# Illustrative constants, not certified properties for any particular grade.
CONDUCTIVITY = {"inox": 16., "cobre": 390., "titanio": 22.}


def tube_side(p):
    """Water at fixed reference properties, equal flow through smooth parallel tubes.

    Darcy-Weisbach, Petukhov smooth friction and Gnielinski heat transfer.
    Laminar fully developed constant wall temperature. Linear transition is
    a modelling choice and is explicitly flagged in the output.
    """
    od = p["diameter_mm"] / 1000
    di = od - .003
    rho, mu, conductivity = 988., .000547, .643
    velocity = p["hot_kg_s"] / (p["tubes"] * rho * math.pi * di**2 / 4)
    re = rho * velocity * di / mu
    pr = 4180 * mu / conductivity

    def turbulent(r):
        f = (.79 * math.log(r) - 1.64)**-2
        nu = f / 8 * (r - 1000) * pr / (1 + 12.7 * math.sqrt(f / 8) * (pr**(2/3) - 1))
        return f, nu

    if re <= 2300:
        f, nu, regime = 64 / re, 3.66, "laminar"
    elif re < 4000:
        weight = (re - 2300) / 1700
        ft, nt = turbulent(4000)
        f = (1 - weight) * 64 / 2300 + weight * ft
        nu, regime = 3.66 + weight * (nt - 3.66), "transição"
    else:
        f, nu = turbulent(re)
        regime = "turbulento"
    h = nu * conductivity / di
    dp = f * (p["length_m"] / di) * rho * velocity**2 / 2
    return dict(re=re, regime=regime, velocity_m_s=velocity, friction=f, dp_pa=dp,
                h_inner=h, h_outer=1800., nu=nu, hydraulic_w=dp*p["hot_kg_s"]/rho)


def overall(p, flow, material):
    """Return clean U on the outside area in kW/(m² K)."""
    od = p["diameter_mm"] / 1000
    di = od - .003
    wall = od * math.log(od / di) / (2 * CONDUCTIVITY[material])
    return .001 / (od / (di * flow["h_inner"]) + wall + 1 / flow["h_outer"])


def simulate(*, material="fixed", **kwargs) -> dict:
    """Compute clean and derated duty and axial temperatures along the hot flow."""
    if kwargs.keys() - DEFAULTS.keys():
        raise ValueError("Unknown exchanger input")
    p = DEFAULTS | kwargs
    for name, value in p.items():
        if name == "tubes":
            if type(value) is not int or value not in (7, 19, 37):
                raise ValueError(name)
            continue
        low, high = ((12, 32) if name == "diameter_mm" else
                     (1, 6) if name == "length_m" else
                     (0.1, 10) if name.endswith("_kg_s") else
                     (0, 90) if name == "loss_pct" else (1, 95))
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(name)
    hot, cold = p["hot_c"], p["cold_c"]
    if hot <= cold:
        raise ValueError("Hot inlet must be warmer")
    ch, cc = 4.18 * p["hot_kg_s"], 4.18 * p["cold_kg_s"]
    cmin = min(ch, cc)
    gap = 1 - cmin / max(ch, cc)

    area = math.pi * p["diameter_mm"] / 1000 * p["length_m"] * p["tubes"]
    u = 5 / (math.pi * .020 * 3 * 19)

    flow = tube_side(p)
    if not isinstance(material, str) or material not in (*CONDUCTIVITY, "fixed"):
        raise ValueError("material")
    p["material"] = material
    if material != "fixed":
        u = overall(p, flow, material)

    def run(loss, coefficient=u):
        ua = coefficient * area * (1 - loss / 100)
        ntu = ua / cmin
        # Stable epsilon-NTU relation including the equal-capacity limit.
        a = -math.expm1(-ntu * gap) / gap if gap else ntu
        effectiveness = a / (1 + (1 - gap) * a)
        duty = effectiveness * cmin * (hot - cold)
        cold_out = cold + duty / cc
        slope = ua * (1 / cc - 1 / ch)
        profile = []
        for i in range(101):
            x = i / 100
            fraction = math.expm1(slope * x) / math.expm1(slope) if slope else x
            profile.append([hot - duty * fraction / ch, cold + duty * (1 - fraction) / cc])
        return dict(ua=ua, kw=duty, hot_out=hot - duty / ch, cold_out=cold_out,
                    effectiveness=effectiveness, profile=profile)

    comparison = {}
    for name, k in CONDUCTIVITY.items():
        coefficient = overall(p, flow, name)
        comparison[name] = dict(k=k, u=coefficient, kw=run(p["loss_pct"], coefficient)["kw"])
    return dict(flow=flow, materials=comparison, inputs=p, area_m2=area, u_kw_m2k=u, clean=run(0), operating=run(p["loss_pct"]))


def screen(study):
    """Finite design grid, preserving flow rates, inlets, UA loss and material."""
    rows = []
    for count in (7, 19, 37):
        for diameter in (16, 20, 25):
            for length in (2, 3, 4):
                params = dict(study["inputs"], tubes=count, diameter_mm=diameter, length_m=length)
                case = simulate(**params)
                rows.append(dict(tubes=count, diameter=diameter, length=length,
                                 area=case["area_m2"], kw=case["operating"]["kw"],
                                 dp=case["flow"]["dp_pa"], regime=case["flow"]["regime"]))
    return sorted(rows, key=lambda row: (row["area"], row["dp"]))
