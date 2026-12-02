# Exporting a model as an FMU

PINNeAPPle has imported FMUs since the beginning (`simulate_fmu`, `fmu_to_upd`, through `fmpy`): an external system
model as a source of training and validation data. This is the other direction — a surrogate trained here, used
inside somebody's Modelica model, Simulink diagram or plant simulator.

```python
from pinneapple_simulation.fmi import export_fmu

class Heater(torch.nn.Module):          # one row of inputs + parameters in, outputs out
    def forward(self, x):
        return x[:, 0:1] * x[:, 1:2]

export_fmu(Heater(), ["t_in"], ["t_out"], ["k"], "heater.fmu",
           units={"t_in": "K", "t_out": "K"},
           validity={"t_in": (0.0, 400.0)})
```

The result is an FMI 2.0 Co-Simulation FMU: `modelDescription.xml`, the `binaries/<platform>/` entry and the
`resources/` the slave needs, in one zip.

## What can be exported

| model | how it runs inside the FMU |
|---|---|
| a torch `nn.Module` | TorchScript archive (`format="torchscript"`, the default) or ONNX (`format="onnx"`) |
| an `.onnx` graph, path or bytes | `onnxruntime`, so the FMU needs no torch |
| a fitted POD, DMD or OpInf ROM | its one-step map, in numpy |
| a plain callable (a closed-form engine) | by its captured source, so it must be defined at module level |

The interface is a vector of scalars, because that is what FMI is: a model takes one row of `len(inputs) +
len(parameters)` numbers, inputs first. A torch module and an ONNX graph follow that convention; a callable is called
with the variable names as keyword arguments.

## What the system model is told

- **Causality**: inputs, outputs and parameters are declared as such, so a tool wires them correctly.
- **Units**: from the variable, from a `{name: unit}` mapping, or from a `PhysicalSample`'s `schema["units"]`. A unit
  declared twice and differently stops the export; it does not pick one.
- **Start values and limits**: the value each variable starts at, and the domain the model was validated on.
- **`valid`**: an output that reports whether the current inputs are inside the training envelope, fed by the same
  physics-audit machinery that guards the surrogate in-process. A system model can then fall back or alarm instead
  of trusting a prediction made outside the domain.

## What it refuses

The export stops, with the reason, when it would produce an FMU that answers wrongly rather than not at all: a unit
declared twice and differently, an input without a range to report validity on, an ONNX graph with more than one
input or with a different number of columns than the interface, a ROM asked to take a parameter (a reduced-order
model's input vector is its state), a callable whose source cannot be read.

## Platforms

`pythonfmu` ships binaries for `linux64` and `win64`. On a platform it does not cover — macOS at the time of writing
— the archive is still written, with `resources/` and no binary, and the returned report says so instead of producing
a file that cannot run. Build the FMU on Linux in that case, or ship the ONNX path, which needs no compiled binary of
its own beyond the one `pythonfmu` provides.

## Round trip

`tests/test_fmi_export.py` checks the archive offline (layout, `fmiVersion`, causality, units, the `valid` output,
the refusals) and simulates it with `fmpy` when a binary for the platform is present, comparing against the model
called directly. `tests/test_fmi_runner.py` covers the import direction.
