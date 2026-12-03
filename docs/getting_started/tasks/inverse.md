# Solve an inverse problem

The fin preset has synthetic measurements, a known heat-transfer coefficient and held-out sensors.
Matching those observations is not evidence that an unknown installation is identifiable.

~~~python
import pinneapple_analysis.inverse_problems as inv

case = inv.get_preset("fin_h").build()
problem = inv.InverseProblem(model=case["model"], observations=case["observations"],
                             parameters=case["parameters"], validation=case["validation"],
                             name="fin_h")
result = inv.solve_inverse(problem, "least_squares")
estimate = result["parameters"][0]["estimate"]
assert abs(estimate - 25.0) < 0.5
assert result["truth_recovered"]
print("h:", estimate, "W/m²K")
~~~
