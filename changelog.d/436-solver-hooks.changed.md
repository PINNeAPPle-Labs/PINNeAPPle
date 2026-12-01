**Behavior:** the 2-D finite-difference heat solver now starts from the initial condition a `ProblemSpec` declares
(`kind="initial"`) instead of always from zero, matching what the Burgers solver already did after #942; a problem
with no initial condition keeps the historical zero start. The elliptic solver accepts a callable `source(xx, yy)`
(the right-hand side on the grid) in `pde.params["source"]`, and `SolidFEM.load_body` accepts a callable
`force(points)`; both are what a method-of-manufactured-solutions case needs (#436).
