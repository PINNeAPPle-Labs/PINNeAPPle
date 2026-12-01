"""Small runnable illustration of PINNeAPPle's oil-field twin.

Run: python examples/digital_oil_field_pinneapple.py
"""
from pinneapple_simulation.oilfield import demo_field, run_timeline, assess_esp, compare_intervention


def main():
    field = demo_field()
    series = run_timeline(field)
    for state in (series[0], series[len(series) // 2], series[-1]):
        print(f"year={state.year:.1f}, oil={state.oil_stb_day:.1f} STB/day, water={state.water_stb_day:.1f} STB/day")
    print("ESP check (illustrative):", assess_esp("P-04", 7.4))
    print("Hypothetical derating:", compare_intervention(field, 7.0, "P-04"))


if __name__ == "__main__":
    main()
