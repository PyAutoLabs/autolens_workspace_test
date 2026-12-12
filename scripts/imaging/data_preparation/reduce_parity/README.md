# reduce_parity

Downstream checks of PyAutoReduce products with PyAutoLens: "bar 2" in the
PyAutoReduce design docs. A reduction passes bar 1 inside PyAutoReduce (noise,
PSF and astrometry checks on the FITS products). It passes bar 2 when a
PyAutoLens fit to it gives the same science as a fit to a trusted reference.

These scripts came from PyAutoReduce `prototypes/` at commit `dbc6a7a`. They
moved here when PyAutoReduce stopped importing PyAutoLens, PyAutoGalaxy,
PyAutoArray and PyAutoFit (PyAutoReduce#102).

| Script | What it checks |
|---|---|
| `slacs1430_parity_fit.py` | slacs1430+4105: the legacy dataset and the PyAutoReduce reduction, fitted with the same model, give the same lens parameters. |
| `b1938_lens_fit.py` | B1938+666 Keck AO reduction: the fitted Einstein radius matches the published value of about 0.45". |
| `alma_g09v140_spike.py` | ALMA G09v1.40: the visibility branch end to end, then `al.Interferometer.from_fits` and a dirty image of the packaged products. |

They need archive data, a PyAutoReduce checkout (set `PYAUTOREDUCE_ROOT`,
default `~/Code/PyAutoLabs/reduce/PyAutoReduce`) and, for the ALMA script,
`pyautoreduce` plus casatools. None of these is in the test install, so
`config/build/no_run.yaml` skips this folder. Run the scripts by hand.
