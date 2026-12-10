`FeaturePipeline` takes columns declared with their unit and converts to SI, keeping a provenance list with the
factor of each one; `nondimensional` computes Re, Pr, Nu, Bi, Pe, Gr, Ra and Ma and **proves** the result is
dimensionless by applying every exponent to the dimension vector of that input's unit -- a group that does not
cancel raises and names the symbol. `leakage_check` reports the four ways a table leaks: a constant column, a feature
that is the target under another name, a duplicated row across the split, and overlapping time windows.
