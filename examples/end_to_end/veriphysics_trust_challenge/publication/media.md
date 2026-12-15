# Media index

Everything listed here was rendered from the numbers in `results/` by `05_visuals.py` and `07_video.py`. Nothing is
uploaded, nothing is stock, and no image of a flow that was not computed exists anywhere in the package.

## Film (`~/Downloads/veriphysics-trust/`, by default)

| file | length | size | what it is |
|---|---|---|---|
| `veriphysics_trust_1080p.mp4` | 73 s | 1920×1080, 30 fps | the main cut, the seven scenes of the brief verbatim |
| `veriphysics_trust_short.mp4` | 20 s | 1920×1080 | the feed cut: both look right → which one → A approved / B rejected |
| `veriphysics_trust_9x16.mp4` | 20 s | 1080×1920 | the same cut vertical |
| `veriphysics_trust_1x1.mp4` | 20 s | 1080×1080 | the same cut square |
| `veriphysics_trust.gif` | 20 s | 960×540, 12 fps, 8.5 MB | the looping preview (too heavy to send to LinkedIn as an image) |
| `thumbnail.png` | — | 1920×1080 | the still, with the question and the verdict |

Every background in every cut is a file that `05_visuals.py` wrote: a 3-D still of the reference, of model A, of model
B or of model C, or a figure whose numbers came from the checks. The streamlines are trajectories of a **steady**
solution, drawn once and still; no particle animation pretends to be a time series of a field that has none.

Scenes built on a figure put it in a panel on the right and set the type on a quiet ground on the left: a check matrix
laid edge to edge under a sentence puts its own numbers on top of the words reading them. The eyebrow line is fitted to
the column it is given — shrunk, then shortened — so it cannot run underneath the panel.

The look of the film (`vp_trust/render3d.py`, `vp_trust/video.py`): the page's own ground (`#060910`), a diverging
colour scale with a **dark centre** so a field near zero reads as background instead of a white sheet, the colour bar
in a tight card at the right margin, and the mark `CHORDIQ | PINNeAPPle | VeriPhysics` in the corner of every frame.
The body sits right of centre so the type has the left third. The two section stays — `B_error.png`, the wake plane —
carry an **opacity ramp**: near zero the plane is not drawn, so what shows is where the model is actually wrong and
not a dark slab with a rectangular edge. The stills carry no caption of their own; at 15 px in a 1080p frame it is a
smudge, and what each picture is belongs in the table below. Two figures exist only for the film and carry no
"not run" row:
`checks_matrix_film.png` (the eight required checks, A approved / B rejected) and `domain_film.png` (measured designs
inside one design spacing: A 6, B 6, C 1; the rule asks for 2). The report keeps the full `checks_heatmap.png`,
including the wall check that was not run.

## Stills (`results/stills/`)

| file | view | source |
|---|---|---|
| `reference_cp.png`, `A_cp.png`, `B_cp.png`, `C_cp.png` | body, skin pressure coefficient | solver / model field, one camera, one colour scale |
| `reference_wake.png`, `A_wake.png`, `B_wake.png`, `C_wake.png` | cross-flow plane 0.25 L behind the base, streamwise vorticity | same |
| `reference_flow.png`, `A_flow.png`, `B_flow.png` | steady streamlines coloured by speed | integrated through each model's own velocity |
| `A_error.png`, `B_error.png` | speed error against the reference, symmetry plane | difference of two computed fields |

## Figures (`results/figures/`)

`design_plan.png`, `parity_cd.png`, `errors_held_out.png`, `speed_midplane.png`, `wake_vorticity.png`,
`residual_maps.png`, `checks_heatmap.png`, `fault_detection.png`, `domain_map.png`, `comparison_AB.png`,
`comparison_AB_flow.png`, `checks_matrix_film.png`, `domain_film.png`.

Both comparison figures share the camera, the framing and the colour scale — the scale is the reference's own range,
fixed once and reused — because a comparison with two different bars is not a comparison. `comparison_AB.png` puts the
two skin-pressure stills side by side; `comparison_AB_flow.png` stacks the two streamline stills, because side by side
the pair is 3.3:1 and in a 1080p frame that is a band where the car is forty pixels of grey.

## Posting kit (`~/Downloads/veriphysics-trust/linkedin/`)

Copy-made, not rendered: the four cuts, the thumbnail and the two post texts, with the file names LinkedIn expects.
`README.md` in that folder says which file goes where.

| file | use |
|---|---|
| `veriphysics_trust_1080p.mp4` | the main cut (73 s), the one to post |
| `veriphysics_trust_short.mp4` | the 20 s feed cut, if a longer post is not wanted |
| `veriphysics_trust_9x16.mp4` | stories / reels |
| `veriphysics_trust_1x1.mp4` | square feed |
| `thumbnail.png` | the frame to upload as the video cover |
| `post_pt.md`, `post_en.md` | the text, with the measured numbers already in it |


## Dashboard

`results/dashboard/index.html`, built by `06_dashboard.py`. Serve it with `python 06_dashboard.py --serve`; the query
box reruns both models, the check battery and the contract, and rewrites the 3-D scene from the same evaluation.

## Identity

Everything is set in the CHORDIQ identity, taken from the company site rather than approximated: the ground `#060910`,
the teal accent `--chord #33c8b8`, the amber signal `--signal #e9a23d`, the dim `#8d9aa8` for captions, and **Archivo**
(site font, OFL, static instances of the site's variable file vendored in `fonts/` with its `OFL.txt`). The tokens live
in `vp_trust/brand.py` and are imported by the 3-D renders, the figures, the film, the report and the dashboard, so a
colour cannot drift between the still, the slide and the page. The 3-D colour scales use the two accents around the
ground: amber → black → teal diverging (zero reads as background), and a sequential teal for speed.

The official logo files are not in this repository: the cuts set the wordmark in type and leave the corner for the real
mark rather than redraw it.
