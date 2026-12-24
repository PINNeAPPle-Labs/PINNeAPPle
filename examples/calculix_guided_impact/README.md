# Native CalculiX automotive safety guided-impact benchmark

A small, conservative component-impact validation exercise for the native solver interface.
Run real explicit structural dynamics with face-to-face penalty contact, initial velocity,
no imposed static push, and measured energy and support reaction histories.

```sh
python examples/calculix_guided_impact/run.py --out run/impact
python examples/calculix_guided_impact/run.py --out run/impact-fine \
    --nx 40 --dt 5e-7 --output-every 20
python examples/calculix_guided_impact/run.py --out run/impact-alt --speed 1 --young-modulus 2e8
```

Requires native `ccx` (verified with 2.20). See the [guide](../../docs/guides/calculix_automotive_impact.md)
for the physical reference, output definitions, tested results and limitations. This is an
elastic coupon with fixed barrier and constrained transverse motion, not a full crash safety assessment.
