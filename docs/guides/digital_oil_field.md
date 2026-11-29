# Digital Oil Field: independent PINNeAPPle Python scenario

Source of inspiration: [Matin Shahin's digital-oil-field](https://github.com/MatinShahin/digital-oil-field), MIT licensed (copyright 2026 Matin Shahin). The original is a browser-based Three.js scene with six wells, production history, an artificial ESP warning and interactive component views. **No source code was copied into this Python module.** This independent implementation reproduces only a **small, illustrative analytical-production and condition-monitoring subset** of the reference project's behavior.

## Run

```bash
python examples/digital_oil_field_pinneapple.py
python -m pytest tests/pinneapple_simulation/test_oilfield.py -q
```

```python
from pinneapple_simulation.oilfield import demo_field, run_timeline, assess_esp
field = demo_field()
states = run_timeline(field, years=15, steps=180)
print(states[-1].as_dict())
print(assess_esp("P-04", vibration_mm_s=7.4))
```

## Scope and honest scientific boundaries

- Five production wells (three beam pumps, two ESPs) and one schematic injector.
- Decline: liquid rate `q(t)=q0 exp(-D t)` with time in years; fractions split oil/water and conserve each producer's liquid stream by construction.
- Water cut: illustrative smooth onset after a per-well flood-arrival time. No fluid-flow PDE, saturation equation, reservoir pressure or water-injection mass balance is solved.
- Injectors are represented in the layout but **no injection physics is calculated**.
- ESP check is a user-supplied vibration threshold: **not a trained AI failure classifier, time-to-failure estimator, or validated maintenance recommendation**.
- Comparison derates only one producer; it does not assert avoided downtime, production savings, economics, dynamic allocation or a real pump-speed law.
- The example is **synthetic**, **not an operational digital twin**, and not validated against field data. VeriPhysics acceptance should require measured reference, calibrated operating domain, uncertainty, conservation/flow physics and out-of-domain gating before use for decisions.

## Future integration

To achieve fuller feature parity with the reference demo, future PRs can add: Three.js visualization, equipment hierarchy and 3-D animations; physics-based reservoir/black-oil or OPM Flow solver adapters, SCADA ingestion and provenance; waterflood/production coupling; field-level constrained optimisation; physically calibrated ESP diagnostics and uncertainty; VeriPhysics validation dossiers. Keep browser-facing visualization outside the scientific simulation core.

## Physical reservoir extension

Run `python examples/oilfield_reservoir_demo.py --html reservoir.html` (optional `pip install plotly`). This is a 1-D incompressible Darcy/Corey solver with schematic 3-D visualization, not a full 3-D reservoir. VeriPhysics records internal checks; independent reference and expert approval are still missing. Train synthetic ESP vibration forecasts with `python examples/train_oilfield_esp.py --epochs 30`. Run `python -m pytest tests/pinneapple_simulation/test_oilfield_reservoir.py -q`. Tests and training have not been executed in this integration session.
