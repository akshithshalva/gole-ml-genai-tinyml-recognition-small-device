# Gole TinyML Recognition

**Status: research implementation in progress — not a verified device deployment.**

A compact sequence-recognition pipeline for reading Gole numeral crops from the
Gole Numerals Dataset (v1). The project preserves the supplied page-level
train/validation/test split and reports exact-match sequence accuracy separately
for the Gole and decimal scripts and for each image condition.

## Scope and important constraints

- The Kaggle dataset is not included in this repository. Download it from
  https://www.kaggle.com/datasets/revelly/gole-numerals-dataset and place its
  extracted contents under `data/gole-numerals-dataset/`.
- Read `LICENSE.md` and obtain any required permission before training,
  redistributing model artefacts, or using the work commercially. The dataset
  describes commercial ML training as commercial use. Do not assume this
  recruitment assessment is exempt.
- Preserve the official split: train pages 1–4, validation pages 5, 7, 9,
  test pages 6, 8, 10. Never tune on test.
- The Gole font and number system are governed by the Gole Number System
  Community Licence. Keep font files unmodified and include the required
  attribution when permitted.
- Do not implement or publish an independent Gole digit mapping. The
  `gole_adapter.py` module is an explicit integration boundary. It deliberately
  raises `NotImplementedError` until an official package and its documented
  API/version are verified.
- No hardware is currently available. Host-side training/export can be done
  first; RAM, latency, and on-device accuracy must remain **NOT MEASURED**
  until tested on the named physical device.

Required attribution (subject to licence permissions):

> Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in

Dataset citation:
eSetu Solutions Pvt. Ltd. (2026). *Gole Numerals Dataset (v1).* Kaggle.
https://www.kaggle.com/datasets/esetusolutions/gole-numerals-dataset

Academic citation required by the dataset description:
Revelly, R. (2025). *Rise of the Gole Number System.* Indian Journal of
Advanced Mathematics (IJAM), 5(1). https://doi.org/10.54105/ijam.A1194.05010425

## Dataset layout expected

The dataset README describes:

```text
data/gole-numerals-dataset/
├── images/<split>/<script>/<condition>/<row_id>.png
├── labels.csv
├── metadata.csv
├── LICENSE.md
└── README.md
```

`metadata.csv` columns include `file,script,split,condition,row_id,label,n_glyphs`.
`labels.csv` includes `row_id,page,split,decimal,n_digits,gole_value,gole_glyphs`.

The source describes 140 unique numbers, 2,520 image crops, and nine
conditions (`as_captured` plus eight simulated conditions). These are dataset
documentation values, not model results.

## Environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Validate and inspect the dataset

```bash
python -m src.dataset --root data/gole-numerals-dataset --inspect
```

## Train

```bash
python -m src.train \
  --root data/gole-numerals-dataset \
  --out artifacts \
  --epochs 80 \
  --batch-size 16
```

This is a compact CTC sequence recogniser. The label vocabulary is learned
from the training split's observed Gole glyph tokens; token IDs are only
internal classifier indices, not a Gole-to-decimal mapping. A separate
official-package adapter is required for semantic conversion.

## Evaluate and quantise

```bash
python -m src.evaluate --root data/gole-numerals-dataset \
  --model artifacts/model.keras --vocab artifacts/vocab.json \
  --out results/evaluation.json

python -m src.quantize --root data/gole-numerals-dataset \
  --model artifacts/model.keras --vocab artifacts/vocab.json \
  --out artifacts/model_int8.tflite
```

The quantisation script uses representative training images and verifies
integer input/output tensors. Compare float and INT8 models on the same
untouched test rows. Do not use the test set as representative data.

## Results policy

Every reported value must be tagged `MEASURED`, `CALCULATED`, or `ASSUMED`.
Do not populate benchmark fields with estimates. The dataset has only 56
distinct training numbers from one printer and one iPhone X; generalisation
claims must remain narrow. Report per-condition results and exact-match
accuracy per image. Include glyph-level accuracy as a secondary metric.

`results/benchmark_template.csv` is a blank template. Device, camera,
clock frequency, runtime version, tensor arena/peak RAM, latency and
on-device accuracy are intentionally blank until physical measurements exist.

## Hardware deployment

The `device/` folder contains a deployment checklist and a C++ integration
stub, not a claimed working firmware. Select hardware only after measuring
model input/output tensor requirements and RAM. For the minimum assignment,
stored test-image inference on a physical device is acceptable; camera capture
is optional.

## AI assistance disclosure

AI assistance was used to help draft the repository structure, documentation,
and initial code. All generated code, dataset assumptions, licence conditions,
model outputs, and device measurements must be reviewed and verified by the
author. Do not claim AI-generated work as independently authored without
review.

## Licence

The repository's source code is licensed under the MIT License in `LICENSE`.
This code licence does not grant rights to the Kaggle dataset, Gole glyph
artwork, font files, or Gole Number System. Those materials remain subject to
their respective licences.
