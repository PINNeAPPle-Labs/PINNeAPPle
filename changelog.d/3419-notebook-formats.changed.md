- The Colab notebook on training a surrogate (`notebooks/colab/08_surrogate_from_simulations.ipynb`) now shows the
  three formats the reader takes — one CSV per configuration (`coordinates` as column names), VTK (the mesh carries the
  points) and npz — and rewrites its demonstration cases as CSV to train on that folder, as the cell that answers "my
  data comes from the solver, how does it enter". `INSTALL_PHYSICSNEMO` uses the right PyPI name
  (`nvidia-physicsnemo`) and no longer stops the notebook when the wheel does not fit the image.
