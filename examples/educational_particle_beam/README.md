# Low-energy educational electron trajectories

This example exercises the existing Boris integrator in pinneapple_simulation.electromagnetics.particles.push, not a new physical accelerator model. Nine independent classical test electrons move in prescribed uniform parallel electric/magnetic fields; no facility geometry, field-source design, bunch self-fields, particle interactions, material/radiation effects, beamline optics, focusing optimization, field generation or high-energy accelerator is modeled. The chamber rings are artistic guides only; they have no engineering meaning and exert no forces.

From the repository root with project dependencies:

    python examples/educational_particle_beam/run.py --out /tmp/beam
    blender -b --python examples/educational_particle_beam/render_blender.py -- /tmp/beam
    python examples/educational_particle_beam/make_panel.py --out /tmp/beam
    pytest -q examples/educational_particle_beam/test_beam.py tests/test_em_particles.py

The NPZ gives full numerical and analytical positions, velocities, energy, and work histories with explicit SI and eV units. The scene input JSON contains decimated numerical trajectories, uniformly scaled and axis-permuted only in Blender, not invented. The user-facing illustration combines the actual Blender render with numerical energy and convergence plots. The .blend is editable. These outputs do not represent a buildable physical chamber.

Validation against analytical uniform-field Lorentz motion, pure E acceleration, pure B energy invariance, and time refinement: 17 focused tests passed (including existing EM tests). For 1600 steps over 1.2 microseconds, final energies 4.5933–4.7354 eV and max speed/c 0.00431. Maximum position error 0.440 mm; velocity error 0.735 m/s; kinetic-energy error 3.81e-13 eV; numerical displacement-based work/energy discrepancy 0.001979 eV. Observed position order 0.99974, velocity order 1.999995. The existing pusher uses a new-velocity drift after its Boris kick, so synchronized positions exhibit first-order convergence despite second-order magnetic rotation. This is controlled numerical verification, not a calibrated facility or validation against an experiment.
