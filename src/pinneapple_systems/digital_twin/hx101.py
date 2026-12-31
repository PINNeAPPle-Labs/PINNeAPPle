"""HX-101: steady adiabatic water/water counterflow, no phase change.

Illustrative constant cp = 4.18 kJ/(kg K), fixed U calibrated to UA = 5 kW/K at the default geometry.
The fouling input is an imposed reduction in UA, not a measured deposit.
"""
import math

DEFAULTS = {"hot_c": 85, "cold_c": 20, "hot_kg_s": 1, "cold_kg_s": 1.5, "loss_pct": 30,
            "tubes": 19, "diameter_mm": 20, "length_m": 3}


def simulate(**kwargs) -> dict:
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

    def run(loss):
        ua = u * area * (1 - loss / 100)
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

    return dict(inputs=p, area_m2=area, u_kw_m2k=u, clean=run(0), operating=run(p["loss_pct"]))
