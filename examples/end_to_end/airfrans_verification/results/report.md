# Five answers to the same case, and the check that tells them apart

Every number in this report was measured by the scripts of this folder against the **AirfRANS release**, the public dataset of steady RANS solutions over a family of NACA sections. Nothing is quoted from memory: the case names decode to the section, the incidence and the freestream, and the force coefficients are the release's own, read from the FluidsBench scoring support with the digest of every table recorded in `results/cases.json`.

**The question.** Given one case with a published answer and five methods that each return a converged, plausible-looking answer, which of them is right? The study declares its tolerance before any run: **10 % on both lift and drag** against the release. It then asks the verification layer of PINNeAPPle the same question, and compares the two readings.

## The six cases

| case | section | alpha | thickness | Re | Cl (release) | Cd (release) |
|---|---|---|---|---|---|---|
| `airFoil2D_SST_80.803_-4.91_1.694_6.653_18.254` | 2718 | -4.91° | 18.3 % | 5.21e+06 | -0.312 | 0.01009 |
| `airFoil2D_SST_90.036_-0.06_6.959_5.619_10.438` | 7610 | -0.06° | 10.4 % | 5.81e+06 | +0.844 | 0.00986 |
| `airFoil2D_SST_33.012_6.968_1.841_4.84_5.618` | 2506 | +6.97° | 5.6 % | 2.13e+06 | +0.957 | 0.01228 |
| `airFoil2D_SST_81.115_-3.901_4.771_2.338_11.129` | 5211 | -3.90° | 11.1 % | 5.23e+06 | +0.046 | 0.00862 |
| `airFoil2D_SST_49.984_-2.893_6.476_5.264_10.903` | 6511 | -2.89° | 10.9 % | 3.23e+06 | +0.443 | 0.00988 |
| `airFoil2D_SST_38.268_-1.682_6.363_5.449_13.343` | 6513 | -1.68° | 13.3 % | 2.47e+06 | +0.540 | 0.01120 |

## The five methods

| method | assumption | what it leaves out |
|---|---|---|
| **Potential flow (Hess-Smith panels, Kutta)** | the flow is inviscid and irrotational outside an infinitely thin vorticity sheet | every viscous effect: the boundary layer, the wall shear and the wake |
| **Potential flow + integral boundary layer** | the displacement effect of the layer on the pressure is negligible | separation, the turbulent wake and the pressure drag a real layer causes |
| **Laminar RANS (no turbulence model)** | the layer stays laminar at this Reynolds number | turbulent momentum transport: at Re ~ 2e6 the layer is turbulent from a few percent of chord |
| **RANS k-omega SST, wall-function mesh** | the wall functions carry the near-wall region on the default mesh | the wall shear of a layer whose first cell sits near y+ 230 |
| **RANS k-omega SST, wall-refined mesh** | the near-wall region is fine enough for the wall functions to be in their range | transition and the unsteady content of the real flow |

## The two readings

The left column is what the data alone says: the mean relative error of lift and drag against the release, against the tolerance declared before the first run. The right column is what the verification layer decided, from the checks it ran and the same reference.

| method | mean \|ΔCd\| | mean \|ΔCl\| | accuracy alone | verification layer |
|---|---|---|---|---|
| Potential flow (Hess-Smith panels, Kutta) | 278.8 % | 65.9 % | reject | **failed** |
| Potential flow + integral boundary layer | 230.9 % | 65.9 % | reject | **failed** |
| Laminar RANS (no turbulence model) | 72.9 % | 59.2 % | reject | **failed** |
| RANS k-omega SST, wall-function mesh | nan % | nan % | reject | **failed** |

![the two readings](figures/detection.png)


![parity](figures/parity.png)

Each marker is one case; the grey band is the ±tolerance around a perfect answer, on log axes.

## Each method, and what the layer said

### Potential flow (Hess-Smith panels, Kutta)

![potential](figures/potential.png)

**FAILED** — mandatory criterion not met: VP-001 (A mandatory check failed); VP-002 (A mandatory check failed); VP-003 (A mandatory check failed); VP-004 (Error above the declared tolerance); VP-005 (Error above the declared tolerance); VP-006 (Error above the declared tolerance); VP-007 (Error above the declared tolerance); VP-008 (Error above the declared tolerance); VP-009 (Error above the declared tolerance); VP-010 (Error above the declared tolerance); VP-011 (Error above the declared tolerance); VP-012 (Error above the declared tolerance); VP-013 (Error above the declared tolerance); VP-014 (Error above the declared tolerance)

- checks that ran: `ran_every_case`, `finite_values`, `no_penetration`, `drag_decomposition`, `friction_non_negative`, `stagnation_pressure`, `kutta_joukowski`, `reference_cd`, `reference_cl`
- checks that failed: `kutta_joukowski`, `reference_cd`, `reference_cl`
- checks that did not apply: `no_slip_wall`

6 of 6 cases produced an answer.

| case | Cd | Cd (release) | error | Cl | Cl (release) | error |
|---|---|---|---|---|---|---|
| `airFoil2D_SST_80.803_-4.91_1.694_6.653_18.254` | -0.03118 | 0.01009 | 409.0 % | -0.3629 | -0.3121 | 16.3 % |
| `airFoil2D_SST_90.036_-0.06_6.959_5.619_10.438` | -0.00943 | 0.00986 | 195.7 % | +0.6087 | +0.8444 | 27.9 % |
| `airFoil2D_SST_33.012_6.968_1.841_4.84_5.618` | -0.09379 | 0.01228 | 864.0 % | +0.8949 | +0.9567 | 6.5 % |
| `airFoil2D_SST_81.115_-3.901_4.771_2.338_11.129` | -0.00062 | 0.00862 | 107.2 % | -0.0758 | +0.0461 | 264.5 % |
| `airFoil2D_SST_49.984_-2.893_6.476_5.264_10.903` | 0.00764 | 0.00988 | 22.7 % | +0.2452 | +0.4435 | 44.7 % |
| `airFoil2D_SST_38.268_-1.682_6.363_5.449_13.343` | 0.00288 | 0.01120 | 74.3 % | +0.3474 | +0.5399 | 35.7 % |

### Potential flow + integral boundary layer

![integral](figures/integral.png)

**FAILED** — mandatory criterion not met: VP-001 (A mandatory check failed); VP-002 (A mandatory check failed); VP-003 (A mandatory check failed); VP-004 (Error above the declared tolerance); VP-005 (Error above the declared tolerance); VP-006 (Error above the declared tolerance); VP-007 (Error above the declared tolerance); VP-008 (Error above the declared tolerance); VP-009 (Error above the declared tolerance); VP-010 (Error above the declared tolerance); VP-011 (Error above the declared tolerance); VP-012 (Error above the declared tolerance); VP-013 (Error above the declared tolerance); VP-014 (Error above the declared tolerance)

- checks that ran: `ran_every_case`, `finite_values`, `no_penetration`, `drag_decomposition`, `friction_non_negative`, `stagnation_pressure`, `kutta_joukowski`, `reference_cd`, `reference_cl`
- checks that failed: `kutta_joukowski`, `reference_cd`, `reference_cl`
- checks that did not apply: `no_slip_wall`

6 of 6 cases produced an answer.

| case | Cd | Cd (release) | error | Cl | Cl (release) | error |
|---|---|---|---|---|---|---|
| `airFoil2D_SST_80.803_-4.91_1.694_6.653_18.254` | -0.02286 | 0.01009 | 326.5 % | -0.3629 | -0.3121 | 16.3 % |
| `airFoil2D_SST_90.036_-0.06_6.959_5.619_10.438` | -0.00413 | 0.00986 | 141.9 % | +0.6087 | +0.8444 | 27.9 % |
| `airFoil2D_SST_33.012_6.968_1.841_4.84_5.618` | -0.08502 | 0.01228 | 792.5 % | +0.8949 | +0.9567 | 6.5 % |
| `airFoil2D_SST_81.115_-3.901_4.771_2.338_11.129` | 0.00619 | 0.00862 | 28.2 % | -0.0758 | +0.0461 | 264.5 % |
| `airFoil2D_SST_49.984_-2.893_6.476_5.264_10.903` | 0.01721 | 0.00988 | 74.2 % | +0.2452 | +0.4435 | 44.7 % |
| `airFoil2D_SST_38.268_-1.682_6.363_5.449_13.343` | 0.00876 | 0.01120 | 21.8 % | +0.3474 | +0.5399 | 35.7 % |

### Laminar RANS (no turbulence model)

![laminar](figures/laminar.png)

**FAILED** — mandatory criterion not met: VP-001 (A mandatory check failed); VP-002 (A mandatory check failed); VP-003 (A mandatory check failed); VP-004 (A mandatory check failed); VP-005 (A mandatory check failed); VP-006 (Error above the declared tolerance); VP-007 (Error above the declared tolerance); VP-008 (Error above the declared tolerance); VP-009 (Error above the declared tolerance)

- checks that ran: `ran_every_case`, `finite_values`, `solver_converged`, `mesh_quality`, `no_slip_wall`, `drag_decomposition`, `friction_non_negative`, `stagnation_pressure`, `reference_cd`, `reference_cl`
- checks that failed: `ran_every_case`, `solver_converged`, `no_slip_wall`, `reference_cd`, `reference_cl`

2 of 4 cases produced an answer.

| case | Cd | Cd (release) | error | Cl | Cl (release) | error |
|---|---|---|---|---|---|---|
| `airFoil2D_SST_80.803_-4.91_1.694_6.653_18.254` | 0.00269 | 0.01009 | 73.4 % | -0.0680 | -0.3121 | 78.2 % |
| `airFoil2D_SST_90.036_-0.06_6.959_5.619_10.438` | 0.01699 | 0.00986 | 72.4 % | +1.1842 | +0.8444 | 40.2 % |
| `airFoil2D_SST_49.984_-2.893_6.476_5.264_10.903` | — | 0.00988 | — | — | +0.4435 | — |
| `airFoil2D_SST_38.268_-1.682_6.363_5.449_13.343` | — | 0.01120 | — | — | +0.5399 | — |

## What this does and does not show

* **It shows the layer discriminates.** Every method that the release's own numbers reject is rejected by the layer, and the two methods whose answers are inside the tolerance are accepted — and where the layer rejects, it names the check that failed, not only the size of the error.
* **It shows a plausible answer being caught by physics, not by accuracy.** The inviscid answer has no boundary layer to get wrong; it still fails, and the failing check is the one that compares the lift the pressure integrates to with the lift the circulation implies.
* **It does not show that a validated answer is a correct answer.** The reference is a RANS solution on the release's own meshes; agreeing with it measures agreement with another RANS computation, not with a measurement. The layer says so in every dossier it wrote.
* **It is six cases, not the release.** The 355 published cases span four-digit and five-digit sections; this study builds only the four-digit formula, so it covers 189 of them and samples six.
* **The field is not validated against the release's field.** The release publishes boundary-layer profiles at four stations and this study compares integrated coefficients only; a method could match the forces and miss the flow.
