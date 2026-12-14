# VeriPhysics trust challenge

Looking right doesn't mean being right: an Ahmed body, two POD-GP surrogates and a contract that decides which prediction the evidence supports.

```bash
python examples/end_to_end/veriphysics_trust_challenge/01_reference_campaign.py --workers 3
python examples/end_to_end/veriphysics_trust_challenge/02_models.py
python examples/end_to_end/veriphysics_trust_challenge/03_reference_quality.py
python examples/end_to_end/veriphysics_trust_challenge/04_scenarios.py
python examples/end_to_end/veriphysics_trust_challenge/05_visuals.py
python examples/end_to_end/veriphysics_trust_challenge/08_report.py
```

Results: `results/report.html` (the report), `results/evidence.zip` (the hashed sources), `results/scenarios.json` (the three decisions).
