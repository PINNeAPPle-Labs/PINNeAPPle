# Train a neural operator

A neural operator learns a mapping between fields, not just a scalar response. Here the target averages
adjacent samples on a uniform periodic grid. Training sanity is not generalisation: a physical application
needs independent held-out geometries or operating conditions, a declared error metric and baselines.

~~~python
import torch
from pinneapple_neural.architectures.neural_operators.fno import FourierNeuralOperator

torch.manual_seed(3)
model = FourierNeuralOperator(in_channels=1, out_channels=1, width=8, modes=4, layers=1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
x = torch.randn(8, 1, 16)
target = (x + x.roll(shifts=1, dims=-1)) / 2

def loss():
    return torch.nn.functional.mse_loss(model(x).y, target)

initial = loss().item()
for _ in range(12):
    optimizer.zero_grad()
    loss().backward()
    optimizer.step()
assert model(x).y.shape == target.shape
assert loss().item() < initial
~~~
