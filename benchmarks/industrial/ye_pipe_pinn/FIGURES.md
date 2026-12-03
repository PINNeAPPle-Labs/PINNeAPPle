# Figures

`fig_reference_vs_paper.png` is committed, produced by `make_reference_figure.py`. The four figures
after it are produced by `run.py` into `figures/`; the training pass that would have made them was
stopped before it reported (see `RESULTS.md`), so they are not committed yet — the code that writes
them is.

Each figure compares a reconstruction with the reference it is measured against, states what the axes
are, and says what it shows and what it does not.

## `fig_reference_vs_paper.png` — the published Fig. 3 against the reference regenerated here

Left: the paper's Fig. 3 as published — MOC and the EWC at 1, 3 and 5 elements per pipe, nodes 1 and
4, head in m against time in s. Right: the same two nodes from this reproduction, MOC regenerated
from the published parameters (solid), the EWC with three elements (dash-dot), and, dotted, the same
MOC with the digitised demand opening five times faster.

It is the one figure to look at first, because it separates the two things that differ from the
paper: the shape and phase of the oscillation agree, and the amplitude follows the opening speed of
the demand, which is unpublished. The published curve swings between about 28 and 65 m at node 1;
this reference swings 41–57 m, and 26–72 m with the faster demand. Produced by
`make_reference_figure.py --paper-figure <crop of the paper's Fig. 3>`.

## `fig_head_reconstruction.png` — MOC against the PINN at the unmonitored nodes

Three panels, nodes 2, 3 and 5, head in m against time in s; solid grey is the MOC reference, dashed
orange is the PINN. This is the paper's Fig. 4. It answers the study's question: with sensors at
nodes 1 and 4 only, does the network recover the transient at the nodes nobody measured?

It shows the phase of the oscillation and the size of the peaks. It does not show the field along
the pipes, and it does not separate a phase lag from an amplitude error — that is what the per-node
L2 table in `RESULTS.md` is for.

## `fig_error_by_node.png` — L2 error of the reconstructed head, node by node

One bar per state node: the five junctions and the fourteen element interfaces, ordered by error.
This is the paper's Fig. 5. The pattern the paper reports — small error where the sensors are, larger
further from them — is the thing to look for. Interfaces are labelled `pipe:index`; their error is
measured against the MOC interpolated at the same position.

## `fig_ewc_vs_moc.png` — the EWC model at three discretisations against the MOC

Two panels, nodes 1 and 4, head in m: solid is the MOC, the three dashed styles are the EWC with 1,
3 and 5 elements per pipe. This is the paper's Fig. 3, and it is a check on the physics the PINN
embeds rather than on the PINN: how much of the error is the model, and how much is the network?

The 1-element model cannot represent the wave inside a pipe, so it lags and rounds the peaks; the
3-element model is what the paper trains on. The figure does not say which discretisation the network
used — that is `system.elements_per_pipe` in `results.json`.

## `fig_noise_levels.png` — the reconstruction at three noise levels

Three panels, nodes 2, 3 and 5: the MOC in thick grey, then the PINN trained on clean data, on data
at SNR 36 dB and at SNR 24 dB. This is the paper's Fig. 8. It shows how much the reconstruction
degrades when the sensors are noisy — the robustness claim of §3.1.3 — and whether the peaks survive.

The noise here is additive white Gaussian at the stated SNR on the head signal, not the field
measurement of the paper's Fig. 7, whose trace is not published; the same SNR definition is used so
the levels are comparable, but the colour is not.
