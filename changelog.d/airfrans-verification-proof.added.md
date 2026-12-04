- **Verification proof on real data**: `pinneapple_simulation.pipelines.airfrans_benchmark.identity` decodes an
  AirfRANS case name into the section, the incidence and the Reynolds number of the release (and reads the force
  tables and boundary-layer profiles published for it), and `pinneapple_autolab.domains.airfrans_proof` answers one
  case five different ways — potential flow, potential flow plus an integral boundary layer, laminar RANS, and RANS
  on two meshes — so that `pinneapple_veriphysics.validation_case` can decide which of the answers holds, on the
  release's own measurements. Worked example: `examples/end_to_end/airfrans_verification`.
