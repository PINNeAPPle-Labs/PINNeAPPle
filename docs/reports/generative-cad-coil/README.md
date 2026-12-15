# A complex part, from words to a built solid

`index.html` is one real run of `pp.generate_part`, kept as evidence rather than as a
fixture: the request below was written in Portuguese, the model answered with a
specification of operations, and the CadQuery/OpenCASCADE kernel built, measured and
approved it on the first attempt. The page draws the three solids the kernel exported
(coarse STLs, embedded) next to the measurements and the gate checks it produced.

Open the file in a browser. It needs no server: the STLs are embedded and three.js is
loaded from a pinned CDN, so the page also works from `file://`.

## What was asked

> Trocador de calor de serpentina: carcaça cilíndrica de 300 mm de diâmetro externo,
> 4 mm de parede e 800 mm de altura, fechada nas duas pontas; dentro dela uma
> serpentina helicoidal de tubo de 12 mm de diâmetro externo e 1 mm de parede, com
> 8 voltas, raio de hélice 110 mm, começando 80 mm acima da base; e um bocal lateral
> de 25 mm de diâmetro na carcaça, a 650 mm da base, entrando radialmente.

## What came back

| | |
| --- | --- |
| attempt | approved on the first one |
| components | 3 (shell tube, helical sweep, mated nozzle) |
| volume | 9 134 744 mm³ |
| envelope | 320 × 320 × 880 mm |
| solids / interferences | 3 / 0 |
| variants | 2 approved (9 227 381 and 9 040 456 mm³) |
| wall clock | 174.6 s |

The four things the model recorded as assumed, rather than guessed silently, are listed
on the page under *Assumido pelo modelo*; read them before trusting the part for
anything but a demonstration.

## Reproducing

The run directory (`spec.json`, `report.json`, STEP and STLs at full tolerance) is not
in the repository — it lives with the operator. `report.json` and `spec.json` here are
copies of it. To regenerate the page from a run directory:

```python
from pinneapple_design.generative import export_build, compile_spec, GeometrySpec
```

or, for the whole pipeline, see [the guide](../../guides/generative_cad.md). The STLs
in this page were re-exported at `stl_angular_tolerance=0.3` to keep the file under
3 MB; the shipped defaults are finer.
