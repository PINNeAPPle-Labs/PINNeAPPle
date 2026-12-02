# Boundary observations

`BoundaryObsOperator` maps a field model to measurements at boundary points.
Pass only boundary locations for Dirichlet values, or also pass outward unit
normals to measure Neumann normal derivatives (`grad(u) · n`).

## Example

```python
import torch
import torch.nn as nn

from pinneapple_analysis.inverse_problems import BoundaryObsOperator


class LinearField(nn.Module):
    def forward(self, x):
        return 2.0 * x[:, 0:1] + 3.0 * x[:, 1:2]


model = LinearField()
boundary_points = torch.tensor([[0.0, 0.5], [0.5, 1.0]])

dirichlet = BoundaryObsOperator(boundary_points)
boundary_values = dirichlet(model)

outward_normals = torch.tensor([[-1.0, 0.0], [0.0, 1.0]])
neumann = BoundaryObsOperator(boundary_points, normals=outward_normals)
normal_derivatives = neumann(model)

print(boundary_values)
print(normal_derivatives)
```

The example returns boundary values `[[1.5], [4.0]]` and normal derivatives
`[[-2.0], [3.0]]`. Normals must have the same shape as the evaluated points
and should be outward unit vectors. For multi-output models, use
`output_indices` to select the channels to observe.
