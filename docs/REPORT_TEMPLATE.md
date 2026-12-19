# Gole TinyML Recognition — Analysis Report (DRAFT)

## Executive summary
Status: software pipeline under development; no physical device results.

## Dataset and licence
Dataset: Gole Numerals Dataset v1, Kaggle.
Documented size: 140 numbers; 2,520 crops; 1,260 per script.
Documented split: train 56 numbers, validation 42, test 42.
Only `as_captured` is real; the other eight conditions are simulated.
Licence: Gole Number System Community Licence v1.0. Verify assessment and
redistribution rights before publishing weights or derived artefacts.

## Method
Describe preprocessing, crop policy, sequence model, CTC decoding, seed,
hyperparameters, vocabulary and software versions.

## Results
Populate only from reproducible runs. Tag every value MEASURED, CALCULATED,
or ASSUMED. Report exact-match per image, per script, per condition; glyph
accuracy is secondary.

## Quantisation
Document representative dataset source, input/output scales and zero-points,
INT8 operator coverage, float-vs-INT8 accuracy on identical test images.

## Hardware
Device: NOT SELECTED.
Camera: NOT AVAILABLE.
Clock: NOT MEASURED.
Runtime/library versions: NOT SELECTED.
Peak RAM: NOT MEASURED.
Latency: NOT MEASURED.
On-device accuracy: NOT MEASURED.

## Limitations
Only 56 distinct training numbers, one printer and one iPhone X in the
published dataset. Do not generalise to other devices or print conditions.
No bounding boxes are supplied; text crop policy must be documented.
The initial compact CTC model is a baseline and must be validated carefully.

## AI assistance disclosure
AI helped draft project scaffolding, code and documentation. Author review,
execution, debugging and verification are required. Report the exact extent
of assistance honestly.
