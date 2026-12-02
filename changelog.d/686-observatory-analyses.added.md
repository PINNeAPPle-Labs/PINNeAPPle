- `pinneapple_physics.astro` gets the six analyses the observatory app was writing itself: `satellites.load_tles`
  (several CelesTrak groups merged, one entry per NORAD number, plus the local-file path), `astrometry.resolve_target`
  ("body or HR \<n\>" to apparent `ra, dec, alt, az`), `phenomena.body_summary` (one body at one instant: place,
  distance, light time, angular diameter, magnitude, phase geometry, air mass and extinction), and
  `phenomena.observing_window` (the best stretch of a sampled night, from the curves), `phenomena.events` (every
  almanac event merged into one ordered list) and `nbody.compare_integrators` (leapfrog, Yoshida-4 and RK4 side by
  side against the ephemeris). The app now composes them; its responses are unchanged, pinned by
  `tests/test_observatory.py`.
