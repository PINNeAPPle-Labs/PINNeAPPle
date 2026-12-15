- **Notebook 08 ships with its outputs.** The committed copy is the Colab T4 run: the catalogue with `geotransolver`
  skipped (`the reference operator frameworkUnavailable`, printed with the reason), the plan, the leaderboard — transolver 3.4 %, edgeconv
  15.8 %, pointnet 23.8 %, all `stalled=False` — the verdict `APPROVED`, the report, the 3-D relief and the path of the
  interactive viewer page. It opts in with `metadata.pinneapple.keep_outputs`, the mechanism notebook 06 already uses,
  so `--check-clean` accepts it and `--clear` leaves it alone.
- The inline three.js page is written by the cell and printed with its path and size, but its 1.2 MB of generated HTML
  is **not** stored in the notebook: it would be three quarters of the file and it renders nowhere.
