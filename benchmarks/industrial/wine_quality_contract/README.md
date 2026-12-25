# UCI Wine Quality dataset identity & regression audit

The existing Arena `wine_quality` entry described 11 inputs and quality
regression, but no dataset with that ID was registered. The unrelated sklearn
Wine classification dataset has 13 features and class labels; it is NOT a
substitute. This patch adds the actual UCI #186 source (red 1599 rows, white
4898 rows), with explicit new default red because the legacy 1200-row request
does not identify a variant. The old Arena configuration and row sampler are
unchanged. No old labels or official split are invented.

Source: Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
*Wine Quality* [Dataset]. UCI Machine Learning Repository.
[DOI 10.24432/C56S3T](https://doi.org/10.24432/C56S3T).
[Official dataset](https://archive.ics.uci.edu/dataset/186/wine+quality).
Data license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
project code license is separate. Original downloaded ZIP and CSV contents
are preserved separately with attribution; no raw data is checked into Git.

The loader verifies the exact file hashes before reading labels; no synthetic
fallback or label recoding. Optional local official ZIP or selected CSV path.
Known source SHA-256:
* ZIP: 3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4
* red CSV: 4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e
* white CSV: 76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836

```bash
python benchmarks/industrial/wine_quality_contract/run.py --archive /path/to/original.zip --out out/uci186
PINNEAPPLE_TEST_UCI186=/path/to/original.zip python -m unittest discover -s tests -p test_adjacent194_wine_quality.py
```

## Actual results
No canonical split is included with these UCI files. The legacy Arena seed-42
row permutation is reproduced diagnostically, not altered: red 99/399 (24.81%)
evaluation rows and white 100/900 (11.11%) have duplicate features in training.
There are 240 and 937 duplicate rows beyond first respectively, no conflicting
labels in identical feature groups. This fails the leakage diagnostic. The
new explicitly separate experiment groups identical float32 feature vectors
(the Arena representation) with seed 194, 70/15/15 group proportions and
zero intersection. Exact split row counts red 1118/241/240 and white
3401/729/768. Labels and all source rows are retained.

Train-only mean and standardized ridge (fixed alpha 1) actually fit separately.
No tuning on held-out data. Locked RMSE mean/ridge red .79413/.63633; white
.89301/.79159. Ridge MAE .48453/.60605 and R² .35626/.21168, respectively.
These are new statistical baselines, not original authors' scores or independent
production validation. Retain coefficients, normalizers, predictions and
indices in the numerical artifacts. No neural model, no PDE, no simulation,
no physical or experimental approval. VeriPhysics audit: 6 passed, 2 failed
(legacy feature leakage), 1 not applicable and 1 not run; REJECT overall.

Three public registry tests passed, including the genuine official archive
both variants. Default remote loader also actually returned red (1599,11)
with matching hash. Existing other code/style unchanged.
