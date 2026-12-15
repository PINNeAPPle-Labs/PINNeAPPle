# VeriPhysics trust challenge

Looking right doesn't mean being right: an Ahmed body, two POD-GP surrogates and a contract that decides which prediction the evidence supports.

At the same design, model A is 2.5% off the measured drag coefficient and model B is 22.0% off — while B's velocity field is within a few percent of the reference. One is approved, one is rejected, and the checks say exactly which evidence separated them.

```bash
python examples/end_to_end/veriphysics_trust_challenge/01_reference_campaign.py --workers 3
python examples/end_to_end/veriphysics_trust_challenge/02_models.py
python examples/end_to_end/veriphysics_trust_challenge/03_reference_quality.py
python examples/end_to_end/veriphysics_trust_challenge/04_scenarios.py
python examples/end_to_end/veriphysics_trust_challenge/05_visuals.py
python examples/end_to_end/veriphysics_trust_challenge/08_report.py
```

Results: `results/report.html` (the report), `results/evidence.zip` (the hashed sources), `results/scenarios.json` (the three decisions).
