# LiBan

LiBan is a fork of [ANUGA](https://github.com/anuga-community/anuga_core) 4.2.0 that adds
GPU back ends for Apple Metal and OpenCL (Intel Arc, AMD Radeon, and any OpenCL CPU driver).
It keeps ANUGA's Python API so existing ANUGA scripts can run on it.

Status: seed. The code here is ANUGA 4.2.0 unchanged; GPU back ends land phase by phase.

## Plan

1. Seed: package `liban` with an `anuga` import shim, NOTICE, CI running ANUGA's fast tests.
2. OpenCL back end: whole RK2 step on the device (extrapolate, fluxes, friction, update,
   protect, common boundaries). Gate: double precision matches ANUGA legacy to 1 mm depth.
3. Single precision with stage stored relative to a local datum. Gate: lake at rest holds
   1 mm / 1 mm/s over 1 h; dam-break max depth within 1 cm of double.
4. Metal back end from the same kernel source.
5. Culvert, inlet and rate operators on the device.
6. Real-dam checks against ANUGA CPU.

Select a back end with `domain.set_compute_mode('opencl')` or `domain.set_compute_mode('metal')`
once those phases land.

## Licence

Apache License 2.0, same as ANUGA. See `LICENSE.txt` and `NOTICE`.
