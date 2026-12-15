# Pinneapple Examples

**First time here?** Start with the [walkthrough and its ten downloadable scripts](../docs/program/walkthrough/README.md), then explore [templates](../templates/README.md) or the [notebooks](../notebooks/README.md).

Run from repo root, e.g.

```bash
python examples/data_pipeline/01_physical_sample_basics.py
```

## Topics with their own guide

- [`meshgraphnet/`](meshgraphnet/README.md): MeshGraphNet on meshes (synthetic diffusion, an external research lab cylinder_flow,
  the reference operator framework parity scripts) and its optional dependencies.
- [`studio/`](studio/): any result in 3D (glTF/USD, Blender renders, browser viewer) and external flow in OpenFOAM;
  guide in [`docs/core_concepts/studio.md`](../docs/core_concepts/studio.md).
- [`mujoco/`](mujoco/README.md): MuJoCo 4.0 — a recorded trajectory and its UPD export, the six analytic checks, a
  batch campaign with domain randomisation, and a robot held by PINNeAPPle's own multibody tree; guide in
  [`docs/guides/mujoco.md`](../docs/guides/mujoco.md).
