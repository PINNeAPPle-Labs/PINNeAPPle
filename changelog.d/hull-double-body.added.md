- `pinneapple_simulation.naval.ship_double_body.ShipDoubleBody`: the resistance route that fits a surrogate campaign --
  steady single-phase RANS around the hull mirrored about the waterline (`HullForm.surface_double_body`, watertight, no
  deck), referenced to the wetted area so that `Ct` is the ship's coefficient, with the form factor `(1 + k) = Ct / Cf`
  that closes the ITTC-78 breakdown, y+ and skin friction read off the wall, and the checks (wall-function band,
  ITTC-57, forces still moving) that say whether the number may be quoted. Minutes per case instead of hours; no wave
  resistance, which is the trade.
- `pinneapple_simulation.naval.ship_resistance.ShipResistance(damping=..., damping_length=...)`: a wave-absorption zone
  at the outlet (`constant/fvOptions`, `explicitPorositySource` selected geometrically, weighted by the liquid
  fraction), which is what removes the longitudinal seiche that stops `Rt` from settling in a closed tank. Off by
  default, because the coefficient has to be tuned on the mesh in use. The wave band around the hull is also refined at
  the far level over the length the waves occupy, one level coarser beyond it.
- `pinneapple_autolab.domains.ship.ShipHullDoubleBody`: the double-body route as a `Simulator`, so a campaign can be
  filled with it and checked against the VOF reference; `on_template` puts its wall fields on the same hull template
  the reference route uses, and `info()["routes"]` now describes both routes.
- `pinneapple_autolab.domains.ship_figures` and `ship_report`: the pictures of a hull case (Cp, Cf, free-surface
  elevation, resistance history, component split) and the studio scene (hull with Cp/Cf, wave surface), and
  `render_dashboard`, the self-contained page of a run -- figures, the 3-D view, the verification parecer and the next
  steps. The scene is written by `web_viewer(single_file=True)`, so the page opens from `file://` with no server.
- `apps/hull_studio`: a Studio app where the case is built in conversation (a deterministic reader of numbers and
  keywords in Portuguese and English, one question at a time), then run -- either for real (`HULLSTUDIO_LIVE=1`) or
  replayed from a recorded pipeline run -- and shown in three panes: the 3-D scene, the page and the parecer.
- `examples/end_to_end/hull_resistance/02_studio_pipeline.py`: the pipeline as one command -- read the reference case,
  write the screening case, plan the DOE, write the parecer, render the figures, the scene and the dashboard -- without
  starting a solver.
- `ExternalFlow` reports the background box it built (`info["box"]`) and the area of every wall face, so a coefficient
  can be normalised by the wetted area a run actually had.
