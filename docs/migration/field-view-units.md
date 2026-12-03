# Field views: declare every field's units

Field rendering now refuses a field specification that does not declare a unit. Existing
field dictionaries passed by applications and notebooks must carry the physical unit of the
numeric array. A field that is truly dimensionless uses the explicit marker shown below.

~~~python
# Before: the field's unit was missing.
old_field = {"name": "temperature", "values": [299.0, 300.0, 301.0]}

# After: use the unit of the data, not the unit you wish to display.
temperature = {**old_field, "unit": "K"}
coefficient = {"name": "coefficient", "values": [0.2, 0.3, 0.4], "unit": "-"}
~~~

Pass the updated mappings to the same field-view call. The renderer does not infer or convert units
from the field name. Check the legend and report against an independently known value.
See [the field-view tests](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/tests/test_field_view.py).
