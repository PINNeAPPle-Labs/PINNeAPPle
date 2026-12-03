# Design answers: pass explicit units

A bare answer to a design question uses the unit displayed by the question, rather than the SI unit of
the receiving field. Existing code that sends bare kelvin values to a Celsius prompt can therefore
silently set a different thermal limit.

For the Celsius temperature-limit question, update the answer mapping as follows:

~~~python
# Before: this was intended as kelvin but carries no unit.
old_answers = {"t_limit": 343.15}

# After: both forms express 70 °C.
answers_in_kelvin = {"t_limit": (343.15, "K")}
answers_in_celsius = {"t_limit": "70 degC"}
~~~

Do not convert or reuse historical reports without checking their stored units. Replay a known problem and
inspect the parsed value and the resulting constraints. The conversion is checked by
[the known-bugs tests](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/tests/test_v1_known_bugs.py).
