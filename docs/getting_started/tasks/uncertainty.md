# Quantify uncertainty

Monte Carlo dropout estimates variation from stochastic model evaluations. A nominal interval is not a claim
about coverage on new data; calibrate and measure coverage on an independent set in the intended domain.

~~~python
import torch
from pinneapple_analysis.uncertainty import uq_predict

torch.manual_seed(2)
model = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(),
                            torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
x = torch.linspace(0, 1, 12).reshape(-1, 1)
estimate = uq_predict(model, x, method="mc_dropout", n_samples=16, dropout_p=0.3, seed=2)
lo, hi = estimate.confidence_interval(alpha=0.05)
assert lo.shape == hi.shape == (12, 1)
assert (hi >= lo).all() and (hi > lo).any()
~~~
