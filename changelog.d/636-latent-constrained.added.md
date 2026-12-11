- **Conservation-constrained latent ROM** (`pinneapple_neural.architectures.autoencoders.conservation_latent`,
  registry names `conservation_ae` / `conservation_rom`): a latent reduced-order model that keeps a conserved quantity
  instead of drifting with it. The decoder is normalised so the mass of every field it produces is the mass read out
  from the latent, and the linear latent increment is projected onto the constant-mass hyperplane, so the invariant
  holds by construction (Lee & Carlberg, "Deep conservation", AAAI 2021). `ConservationConstrainedAutoencoder`,
  `fit_snapshots` (one- or multi-step supervision at equal budget) and `conservation_checks` (mass drift and field
  error as trust-card checks). Measured on 1-D periodic advection-diffusion over a 500-step rollout: relative mass
  drift 1e-15, against 4e-2 for the unconstrained autoencoder ROM trained with the same architecture, data, budget
  and seed, with the field error smaller as well. Exposed to the trust layer through the checks, not through
  post-hoc clamping.
