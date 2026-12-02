- **The work-precision table reports the error of the trajectory, not of its emptiest states** (#506).
  `hairer_wanner._error` was `max_i ||y_i - ref_i|| / ||ref_i||`, which on Robertson is dominated by `y2` (1e-5) and
  `y3` (5e-6): it read about three orders of magnitude larger than the error the solver made and moved with the
  rounding of those two components instead of with the tolerance. It is now the relative L2 norm of the whole
  trajectory, `||y - ref|| / ||ref||`, which is the convention a work-precision diagram uses; the stricter per-state
  figure is kept in every row as `error_per_state`, and the guide says why the two differ. The monotonicity assertion
  in `test_the_benchmark_table_is_measured` was inverted (ascending `rtol` sorts the tightest tolerance first) and is
  corrected, so the test now checks the claim it states.
