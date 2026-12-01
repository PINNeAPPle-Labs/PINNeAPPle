- **A surrogate can leave PINNeAPPle as an FMU** (#459). `pinneapple_simulation.fmi.export_fmu` packages a torch
  module (TorchScript), an ONNX graph (run with `onnxruntime`, no torch), a fitted POD/DMD/OpInf ROM or a closed-form
  callable as an FMI 2.0 Co-Simulation FMU for Modelica, Simulink and any other system model. Inputs, outputs and
  parameters are written with their causality, units and start values; a `valid` output carries the physics-audit
  domain so the system model can see when the surrogate has left it. The export refuses an interface it cannot
  represent — a unit declared twice and differently, an input with no range to report validity on, an ONNX graph whose
  columns do not match the variables — instead of writing an FMU that answers wrongly. On platforms `pythonfmu` ships
  no binary for (macOS), the archive carries the resources and says so in its report.
