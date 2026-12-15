import numpy as np
import torch
from torch import nn

from pinneapple_analysis.uncertainty.external import MissingIngredient, external_uq


class Net(nn.Module):                      # two hidden layers and dropout, no library base class
    def __init__(self) -> None:
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(3, 16), nn.Linear(16, 16), nn.Linear(16, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.drop(torch.tanh(self.fc2(torch.tanh(self.fc1(x))))))


def truth(X: np.ndarray) -> np.ndarray:
    return np.sin(X[:, :1]) + 0.5 * X[:, 1:2] ** 2


rng = np.random.default_rng(0)
X_train, X_cal = rng.uniform(-1.0, 1.0, (200, 3)), rng.uniform(-1.0, 1.0, (200, 3))
y_train, y_cal = (truth(X) + rng.normal(0.0, 0.15, (200, 1)) for X in (X_train, X_cal))

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=0.02)
Xt, yt = torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.float32)
for _ in range(300):                       # the training the package never sees -- only the weights arrive
    opt.zero_grad()
    torch.mean((net(Xt) - yt) ** 2).backward()
    opt.step()
net.eval()

uq = external_uq(net, method="conformal", X_cal=X_cal, y_cal=y_cal, level=0.9)
out = uq.predict(X_cal)
print(out.value.shape, out.std.shape, round(float(np.mean(out.std)), 4))
report = uq.assess(X_cal, y_cal)
print(report.coverage["nominal"], report.coverage["empirical"], round(report.coverage["lower_bound"], 3))
print(report.verdict["status"], "|", report.verdict["reasons"][0])

try:
    external_uq(net, method="conformal", level=0.9)
except MissingIngredient as refusal:
    print("refused:", str(refusal)[:88])
