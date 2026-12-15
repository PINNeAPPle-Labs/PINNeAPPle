- **Docs:** the usage guide states what the library now does, measured again rather than carried over. Template 09
  shows `calculix` and `su2` as available — the fix that made `available()` ask each backend's own probe, instead of
  searching `PATH`, changed the answer on the machine the guide is measured on — and its paragraph explains why a
  binary outside `PATH` is available to the library's subprocesses. Template 10 states what `digest()` is now: a
  content address whose `created_at` is excluded, so the same arrays a second apart digest the same and compare equal.
  Template 12 carries the counts the audit now returns (100 of 108 build and answer, `export` at 61 with 47 refusals),
  and says why the count is 108 once `pinneapple` is imported against 107 in the neural registry alone.
- **Docs:** two use cases the guide did not cover. Phase 19 gains the model with no dataset and no record behind it
  (`pinneapple_veriphysics.external_model`: a declared input/output schema, a synthesised batch, six checks that
  produced a verdict and four `NOT RUN` with the reason), and phase 20 gains uncertainty for a model the package did
  not train (`external_uq`: conformal on a `torch.nn.Module` written in the block, coverage 0.905 against a nominal
  0.9, verdict rejected because the lower bound is 0.864, and the refusal that names the missing residuals).
