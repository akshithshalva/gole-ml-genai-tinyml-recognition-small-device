# Device deployment status

No physical board or camera is currently available. This directory is a
deployment integration placeholder, not evidence of working firmware.

Before selecting a board:
1. Export the trained model as full-integer INT8.
2. Inspect tensor input/output shapes and operator compatibility.
3. Estimate arena requirements with the target runtime, then measure on-board.
4. Record exact board, MCU, clock, camera module (if used), compiler, runtime
   versions, firmware commit, supply conditions and test procedure.
5. Run the held-out test images on the physical device and compare outputs
   against the host INT8 interpreter.

Do not report a projected RAM or latency value as a measurement.
