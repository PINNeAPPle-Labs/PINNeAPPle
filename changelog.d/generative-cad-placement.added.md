- A build now reports where each component sits, not only its own size: `<component>_x_min`/`_x_max`, `_y_min`/`_y_max`,
  `_z_min`/`_z_max` in millimetres, so a constraint can check a placement the request stated ("nozzle_z_min >= 610")
  instead of only the envelope. The engine's system prompt says so and warns that a mate only seats a component on
  the axis of the one it names, so a feature the request puts somewhere has to be translated and constrained, or a
  misplaced component is approved.
