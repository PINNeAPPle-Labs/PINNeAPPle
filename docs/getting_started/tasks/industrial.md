# Run an industrial preset

Read the preset's defaults and limitations before changing assumptions. This example checks the packaged
water-main reference. It does not certify a particular installation or pipe.

~~~python
import pinneapple as pp

main = pp.presets.load("water_hammer_valve_closure")
print(main.card()["title"])
slow = main.run(t_close=10.0)
fast = main.run(t_close=2.0)
assert slow.decision["verdict"] == "OK"
assert fast.decision["verdict"] == "NOT OK"
assert main.validate()["all_pass"]
~~~
