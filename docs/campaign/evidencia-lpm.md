# A evidência da campanha, no repositório

Este documento é **gerado** de `benchmarks/lpm_evidencia.py`: os cartões que estão em disco viram tabela, e
a tabela vira texto. Um cartão novo entra na lista e aparece aqui sem ninguém reescrever o Markdown.

**Corte:** 2026-12-01 22:31 UTC · **fontes:** `lpm-campaign`, `2026-11-29`

**89 cartões**, de **69 famílias**. O melhor cartão de cada família fica dentro da
tolerância dela em **11** caso(s), e 2 deles respondem pelo subconjunto **dentro do envelope** de treino; **14** cartões (de qualquer família e de qualquer rodada) passam, e **88** batem o
campo constante — que é a conta que separa "o modelo aprendeu" de "o modelo existe".

**67 família(s) têm cartão anterior ao registro da base** (`tolerance_basis`): nele o
veredicto não diz sobre qual número responde. Para esses, `python -m benchmarks.lpm_tolerance_rebuild`
recalcula o bloco a partir do modelo salvo, sem retreinar.

## O que este índice **não** publica, e por quê

Pesos (`model.pt`), datasets e campos `.npy` **não** entram no repositório para acervo de uso não comercial
(o SHIFT-Wing da a commercial physics-AI platform é CC-BY-NC-4.0). Números, cartões e figuras entram. A regra é executável, não
editorial: `pinneapple_neural/_licencas.py` recusa o resto, e `tests/test_lpm_licencas.py` cobre os dois
lados. Quem quiser o peso de um modelo de acervo livre treina de novo — a receita está em
`benchmarks/lpm_recipes.json` e o cartão diz a semente.

## Todas as rodadas

| família | origem | corpos | épocas | held-out | baseline | tolerância | confere | base | travado | semente | portões | engenharia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pp_aeroelastic` | 2026-11-29 | 120 | 350 | 0.2366 | 0.926 | 0.06 | não | não declarada | 0.25 | — | accuracy:failed, boundary:not run, conservation:not run, residual:failed | 5 |
| `pp_aeroelastic` | 2026-11-29 | 480 | 350 | 0.2721 | 0.950 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:failed | 5 |
| `pp_aircraft` | 2026-11-29 | 120 | 350 | 0.3052 | 0.948 | 0.10 | não | não declarada | — | — | — | 0 |
| `pp_airfoil` | lpm-campaign | 900 | 600 | 0.1076 | 0.977 | 0.13 | sim | envelope (0.1071) | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 2 |
| `pp_airfoil` | 2026-11-29 | 900 | 600 | 0.1235 | 0.977 | 0.05 | não | não declarada | 0.25 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 2 |
| `pp_airfoil_rans` | 2026-11-29 | 100 | 700 | 0.0545 | 0.959 | 0.10 | sim | não declarada | — | — | — | 0 |
| `pp_antenna` | 2026-11-29 | 120 | 350 | 0.0660 | 0.300 | 0.06 | não | não declarada | — | — | — | 0 |
| `pp_aorta` | 2026-11-29 | 120 | 350 | 0.9441 | 0.973 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_battery` | 2026-11-29 | 100 | 350 | 0.0384 | 0.064 | 0.08 | sim | não declarada | 0.00 | — | accuracy:passed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_billet` | 2026-11-29 | 145 | 350 | 0.0741 | 0.219 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_billet` | 2026-11-29 | 148 | 350 | 0.0743 | 0.218 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_bracket` | 2026-11-29 | 200 | 600 | 0.1891 | 0.919 | 0.05 | não | não declarada | — | — | — | 0 |
| `pp_bracket3d` | 2026-11-29 | 150 | 600 | 0.2893 | 0.769 | 0.08 | não | não declarada | — | — | — | 0 |
| `pp_brain` | 2026-11-29 | 120 | 350 | 0.0118 | 0.194 | 0.06 | sim | não declarada | 0.00 | — | accuracy:passed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_buildingwind` | 2026-11-29 | 120 | 350 | 0.2683 | 0.991 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_cantilever` | 2026-11-29 | 150 | 350 | 0.5882 | 1.000 | 0.04 | não | não declarada | 0.30 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_capacitor` | 2026-11-29 | 100 | 350 | 0.2443 | 0.871 | 0.06 | não | não declarada | — | — | — | 0 |
| `pp_car` | lpm-campaign | 44 | 400 | 0.1303 | 0.882 | 0.14 | sim | envelope (0.1335) | 0.00 | — | accuracy:passed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_car` | lpm-campaign | 44 | 400 | 0.2004 | 0.882 | 0.17 | sim | envelope (0.1658) · agregado não | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_car` | lpm-campaign | 44 | 400 | 0.2031 | 0.882 | 0.15 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_car` | 2026-11-29 | 44 | 400 | 0.2032 | 0.882 | 0.15 | não | não declarada | — | — | — | 0 |
| `pp_carcrash` | 2026-11-29 | 120 | 350 | 0.2247 | 0.530 | 0.10 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_cardiac` | 2026-11-29 | 100 | 350 | 0.1176 | 0.436 | 0.10 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_casting` | 2026-11-29 | 100 | 350 | 0.1390 | 0.515 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_cavity_ghia` | lpm-campaign | 160 | 350 | 0.0873 | 0.979 | 0.10 | sim | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 4 |
| `pp_channelbump` | 2026-11-29 | 240 | 350 | 0.0716 | 0.841 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 3 |
| `pp_channelbump` | 2026-11-29 | 60 | 350 | 0.0880 | 0.864 | 0.05 | não | não declarada | 0.25 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 3 |
| `pp_chippackaging` | 2026-11-29 | 120 | 350 | 0.4899 | 0.724 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_cht` | 2026-11-29 | 480 | 350 | 0.0905 | 0.369 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:failed, conservation:failed, residual:failed | 3 |
| `pp_cht` | 2026-11-29 | 120 | 350 | 0.1217 | 0.353 | 0.05 | não | não declarada | 0.25 | — | accuracy:failed, boundary:failed, conservation:failed, residual:failed | 3 |
| `pp_coldplate` | 2026-11-29 | 200 | 350 | 0.2620 | 0.556 | 0.06 | não | não declarada | — | — | — | 0 |
| `pp_composite` | 2026-11-29 | 120 | 350 | 0.4132 | 0.590 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_compressor` | 2026-11-29 | 120 | 350 | 0.4779 | 0.748 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_contact2d` | 2026-11-29 | 120 | 350 | 0.1684 | 0.279 | 0.06 | não | não declarada | 0.25 | — | accuracy:failed, boundary:not run, conservation:failed, residual:not run | 4 |
| `pp_cryotank` | 2026-11-29 | 480 | 350 | 0.0629 | 0.353 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:failed, conservation:failed, residual:failed | 3 |
| `pp_cryotank` | 2026-11-29 | 120 | 350 | 0.0664 | 0.346 | 0.05 | não | não declarada | 0.25 | — | accuracy:failed, boundary:failed, conservation:failed, residual:failed | 3 |
| `pp_datacenter` | 2026-11-29 | 120 | 350 | 0.4858 | 0.676 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_eddycurrent` | 2026-11-29 | 120 | 350 | 0.9536 | 0.989 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_electronics` | 2026-11-29 | 120 | 350 | 0.9176 | 0.975 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_exchanger` | 2026-11-29 | 600 | 600 | 0.0647 | 0.444 | 0.02 | não | não declarada | — | — | — | 0 |
| `pp_exchanger3d` | 2026-11-29 | 280 | 600 | 0.1074 | 0.347 | 0.05 | não | não declarada | — | — | — | 0 |
| `pp_fatigue` | 2026-11-29 | 120 | 350 | 0.3353 | 0.687 | 0.10 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_fin` | 2026-11-29 | 400 | 600 | 0.1900 | 0.585 | 0.05 | não | não declarada | — | — | — | 0 |
| `pp_fin` | lpm-campaign | 400 | 600 | 0.2037 | 0.585 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_fin3d` | 2026-11-29 | 330 | 600 | 0.2024 | 0.461 | 0.05 | não | não declarada | — | — | accuracy:failed, boundary:not run, conservation:failed, residual:not run | 1 |
| `pp_fracture` | 2026-11-29 | 120 | 350 | 0.2736 | 0.853 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_freesurface` | 2026-11-29 | 120 | 350 | 0.4328 | 0.635 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_furnace` | 2026-11-29 | 120 | 350 | 0.1047 | 0.401 | 0.04 | não | não declarada | — | — | — | 0 |
| `pp_granular` | 2026-11-29 | 120 | 350 | 0.2371 | 0.602 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_heatpump` | 2026-11-29 | 120 | 350 | 0.0510 | 0.227 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_hotrolling` | 2026-11-29 | 120 | 350 | 0.2748 | 0.326 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_marine` | 2026-11-29 | 120 | 350 | 0.9999 | 1.000 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_mill` | 2026-11-29 | 120 | 350 | 0.3234 | 0.762 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_motor` | 2026-11-29 | 150 | 350 | 0.2562 | 1.000 | 0.08 | não | não declarada | — | — | — | 0 |
| `pp_nozzle` | lpm-campaign | 400 | 600 | 0.0415 | 0.666 | 0.02 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_nozzle` | 2026-11-29 | 400 | 600 | 0.0443 | 0.666 | 0.02 | não | não declarada | — | — | — | 0 |
| `pp_nozzle3d` | 2026-11-29 | 400 | 600 | 0.0154 | 0.280 | 0.03 | sim | não declarada | 0.25 | — | accuracy:passed, boundary:passed, conservation:not run, residual:not run | 0 |
| `pp_offshore` | 2026-11-29 | 120 | 350 | 0.0184 | 0.661 | 0.06 | sim | não declarada | 0.00 | — | accuracy:passed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_pipeerosion` | 2026-11-29 | 120 | 350 | 0.6417 | 0.901 | 0.15 | não | não declarada | — | — | — | 0 |
| `pp_pipeflow` | 2026-11-29 | 120 | 350 | 0.6097 | 0.820 | 0.05 | não | não declarada | — | — | — | 0 |
| `pp_plate` | 2026-11-29 | 120 | 350 | 0.1323 | 0.737 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_poroelastic` | 2026-11-29 | 120 | 350 | 0.1035 | 0.692 | 0.06 | não | não declarada | 0.25 | — | accuracy:failed, boundary:passed, conservation:failed, residual:not run | 3 |
| `pp_poroelastic` | 2026-11-29 | 480 | 350 | 0.1133 | 0.667 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:failed, conservation:failed, residual:not run | 3 |
| `pp_pump` | 2026-11-29 | 120 | 350 | 0.1715 | 0.776 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_reactor` | 2026-11-29 | 120 | 350 | 0.1074 | 0.205 | 0.06 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_refrigeration` | 2026-11-29 | 120 | 350 | 0.0900 | 0.684 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_reservoir` | 2026-11-29 | 120 | 350 | 2.8892 | 0.765 | 0.05 | não | não declarada | — | — | — | 0 |
| `pp_reservoir_opm` | lpm-campaign | 11 | 500 | 0.1568 | 0.535 | 0.10 | não | não declarada | 0.00 | — | accuracy:passed, boundary:not run, conservation:failed, residual:not run | 3 |
| `pp_semiconductor` | 2026-11-29 | 120 | 350 | 0.0628 | 0.077 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_separator` | 2026-11-29 | 120 | 350 | 0.0349 | 0.540 | 0.10 | sim | não declarada | 0.00 | — | accuracy:passed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_shift_wing` | lpm-campaign | 81 | 1200 | 0.2991 | 0.911 | 0.15 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:passed, residual:not run | 3 |
| `pp_shift_wing` | lpm-campaign | 81 | 2400 | 0.3176 | 0.911 | 0.15 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:failed, residual:not run | 3 |
| `pp_shift_wing` | lpm-campaign | 81 | 600 | 0.3474 | 0.911 | 0.15 | não | envelope (0.3600) · agregado não | 0.00 | — | accuracy:failed, boundary:not run, conservation:passed, residual:not run | 3 |
| `pp_shift_wing` | lpm-campaign | 81 | 600 | 0.3684 | 0.911 | 0.15 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:passed, residual:not run | 3 |
| `pp_slosh` | 2026-11-29 | 480 | 350 | 0.0263 | 1.000 | 0.06 | sim | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:failed | 3 |
| `pp_slosh` | 2026-11-29 | 120 | 350 | 0.0445 | 1.000 | 0.06 | sim | não declarada | 0.25 | — | accuracy:passed, boundary:not run, conservation:not run, residual:failed | 3 |
| `pp_spacethermal` | 2026-11-29 | 480 | 350 | 0.0549 | 0.308 | 0.06 | sim | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:failed, residual:failed | 3 |
| `pp_spacethermal` | 2026-11-29 | 120 | 350 | 0.0558 | 0.310 | 0.06 | sim | não declarada | 0.25 | — | accuracy:passed, boundary:not run, conservation:failed, residual:failed | 3 |
| `pp_thermalshield` | 2026-11-29 | 120 | 350 | 0.1682 | 0.526 | 0.05 | não | não declarada | 0.25 | — | accuracy:failed, boundary:failed, conservation:failed, residual:failed | 4 |
| `pp_thermalshield` | 2026-11-29 | 480 | 350 | 0.1772 | 0.534 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:failed, conservation:failed, residual:failed | 4 |
| `pp_thermalstress` | 2026-11-29 | 480 | 350 | 0.0781 | 1.000 | 0.05 | não | não declarada | 0.00 | — | accuracy:failed, boundary:failed, conservation:failed, residual:not run | 3 |
| `pp_thermalstress` | 2026-11-29 | 150 | 350 | 0.1252 | 1.000 | 0.05 | não | não declarada | 0.25 | — | accuracy:failed, boundary:failed, conservation:failed, residual:not run | 3 |
| `pp_thermalstress` | 2026-11-29 | 150 | 350 | 0.1276 | 1.000 | 0.05 | não | não declarada | 0.25 | — | accuracy:failed, boundary:failed, conservation:failed, residual:not run | 3 |
| `pp_turbine` | 2026-11-29 | 150 | 350 | 0.1940 | 0.954 | 0.12 | não | não declarada | — | — | — | 0 |
| `pp_valve` | 2026-11-29 | 120 | 350 | 0.3458 | 0.672 | 0.08 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_waveguide` | 2026-11-29 | 120 | 350 | 0.1754 | 0.650 | 0.03 | não | não declarada | — | — | — | 0 |
| `pp_welding` | 2026-11-29 | 120 | 350 | 0.3247 | 0.873 | 0.10 | não | não declarada | 0.00 | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 0 |
| `pp_windfarm` | 2026-11-29 | 80 | 300 | 0.9324 | 0.953 | 0.08 | não | não declarada | — | — | — | 0 |
| `pp_wing3d` | 2026-11-29 | 440 | 600 | 0.3447 | 0.953 | 0.10 | não | não declarada | — | — | accuracy:failed, boundary:not run, conservation:not run, residual:not run | 1 |

## Quem cumpre a própria tolerância

- `pp_brain` — held-out **0.0118** contra tolerância 0.06, baseline 0.194, 120 corpos, 350 épocas
- `pp_nozzle3d` — held-out **0.0154** contra tolerância 0.03, baseline 0.280, 400 corpos, 600 épocas
- `pp_offshore` — held-out **0.0184** contra tolerância 0.06, baseline 0.661, 120 corpos, 350 épocas
- `pp_slosh` — held-out **0.0263** contra tolerância 0.06, baseline 1.000, 480 corpos, 350 épocas
- `pp_separator` — held-out **0.0349** contra tolerância 0.10, baseline 0.540, 120 corpos, 350 épocas
- `pp_battery` — held-out **0.0384** contra tolerância 0.08, baseline 0.064, 100 corpos, 350 épocas
- `pp_airfoil_rans` — held-out **0.0545** contra tolerância 0.10, baseline 0.959, 100 corpos, 700 épocas
- `pp_spacethermal` — held-out **0.0549** contra tolerância 0.06, baseline 0.308, 480 corpos, 350 épocas
- `pp_cavity_ghia` — held-out **0.0873** contra tolerância 0.10, baseline 0.979, 160 corpos, 350 épocas
- `pp_airfoil` — held-out **0.1076** contra tolerância 0.13, baseline 0.977, 900 corpos, 600 épocas
- `pp_car` — held-out **0.1303** contra tolerância 0.14, baseline 0.882, 44 corpos, 400 épocas

## Como regenerar

```
python -m benchmarks.lpm_evidencia --from ~/lpm-campaign --from ~/lpm-archive/2026-11-29 --out docs/campaign
```

O índice é dado: `evidencia-lpm.json` carrega as mesmas linhas, com o caminho do cartão de origem, para
outro programa conferir sem reler este texto.
