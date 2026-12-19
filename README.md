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
# Gole TinyML – Gole Numeral Recognition

A TensorFlow-based project exploring handwritten/printed Gole numeral recognition using a lightweight CNN and CTC (Connectionist Temporal Classification).

**Project status:** Development and experimentation. Model training and evaluation scripts are available; recognition performance is still being investigated. No physical-device deployment or hardware benchmarks are claimed.

---

## 1. Project structure

```text
gole-ml-genai-tinyml-recognition-small-device/
│
├── data/
│   ├── gole-numerals-dataset/
│   └── synthetic_gole/
│       └── train/
│           ├── images/
│           └── synthetic_labels.csv
│
├── src/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── quantize.py
│   └── gole_adapter.py
│
├── tests/
├── device/
├── docs/
├── results/
├── artifacts_smoke/
├── artifacts_debug10/
├── requirements.txt
└── README.md
```

The dataset and generated model artifacts are not included in the source repository by default.

## 2. Requirements

- Windows 10 or later
- Python 3.14.7 (current development environment)
- Node.js and npm (needed for the official Gole font package and font-rendering utilities)
- Git (optional, for version control)

Python libraries include TensorFlow, NumPy, Pandas, Pillow, scikit-learn, and Matplotlib.

## 3. Open the project

Open PowerShell and navigate to the project folder:

```powershell
cd "$env:USERPROFILE\Downloads\gole-ml-genai-tinyml-recognition-small-device"
```

If your project is in a different location, change the path accordingly.

## 4. Create and activate the virtual environment

Create the environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install project dependencies:

```powershell
pip install -r requirements.txt
```

Verify Python and TensorFlow:

```powershell
python --version
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
```

## 5. Prepare the dataset

Download the Gole Numerals Dataset from Kaggle:

https://www.kaggle.com/datasets/revelly/gole-numerals-dataset

Extract the dataset into:

```text
data/gole-numerals-dataset/
```

Check that the required files and folders exist:

```powershell
Test-Path ".\data\gole-numerals-dataset\labels.csv"
Test-Path ".\data\gole-numerals-dataset\metadata.csv"
Test-Path ".\data\gole-numerals-dataset\images"
```

All three commands should return `True`.

Validate the dataset:

```powershell
python -m src.dataset --root data/gole-numerals-dataset --inspect
```

Check the reported split counts, missing images, and row-ID overlap before training.

## 6. Prepare the official Gole font

Install the official font package:

```powershell
npm init -y
npm install @esetu-solutions/gole-number-system-fonts
```

The official font files are installed under:

```text
node_modules/@esetu-solutions/gole-number-system-fonts/fonts/
```

Use the official Gole font and its documented conversion helper when generating synthetic examples. Do not create or publish an alternative Gole glyph mapping.

## 7. Generate synthetic training examples

The project uses additional synthetic examples for glyphs missing from the original training split.

Synthetic images must be generated using the official Gole font and kept separate from the original dataset.

Expected location:

```text
data/synthetic_gole/train/
```

Expected files:

```text
synthetic_labels.csv
images/
```

Check that the synthetic manifest exists:

```powershell
Test-Path ".\data\synthetic_gole\train\synthetic_labels.csv"
```

Synthetic examples are supplementary training data. They are not real camera photographs and must be disclosed as synthetic in any report.

## 8. Check Python files

Before running the project, compile the Python source files:

```powershell
python -m py_compile .\src\dataset.py
python -m py_compile .\src\preprocessing.py
python -m py_compile .\src\model.py
python -m py_compile .\src\train.py
python -m py_compile .\src\evaluate.py
python -m py_compile .\src\quantize.py
```

No output generally means the files passed Python syntax compilation.

## 9. Train the model

Run a short smoke test first:

```powershell
python -m src.train --epochs 1 --batch-size 8 --out artifacts_smoke
```

This checks whether the training pipeline can run and save model files.

For a longer experiment:

```powershell
python -m src.train --epochs 10 --batch-size 8 --out artifacts_debug10
```

The training script uses the original training split and supplementary synthetic training examples. The validation split is used to monitor training.

Expected output files:

```text
artifacts_debug10/
├── model.keras
└── vocab.json
```

Training completion does not guarantee that the model recognises Gole numerals correctly. Always evaluate the saved model.

## 10. Evaluate the model

Evaluate the smoke-test model:

```powershell
python -m src.evaluate --model artifacts_smoke/model.keras --vocab artifacts_smoke/vocab.json --out results/smoke_evaluation.json
```

Evaluate the longer experiment:

```powershell
python -m src.evaluate --model artifacts_debug10/model.keras --vocab artifacts_debug10/vocab.json --out results/debug10_evaluation.json
```

The evaluator reports exact-match recognition results across the test images and image conditions.

The test split must remain separate from training and model selection.

## 11. Quantise the model

The project includes:

```text
src/quantize.py
```

First inspect its supported arguments:

```powershell
python -m src.quantize --help
```

Use the model produced by training as the input and follow the command-line options shown by the script.

The intended output is a fully integer-quantised TensorFlow Lite model with INT8 input and output. Verify the generated model and its tensor types before reporting quantisation as successful.

Do not report a model-size reduction, latency, RAM usage, or accuracy change until those values have actually been measured.

## 12. Inspect project results

Open the results directory:

```powershell
explorer.exe .\results
```

Open the model artifacts directory:

```powershell
explorer.exe .\artifacts_debug10
```

Keep evaluation JSON files, diagnostic images, and benchmark records in `results/`.

## 13. Troubleshooting

### Python is not recognised

Check:

```powershell
python --version
```

If Python is installed but not recognised, verify its installation and PATH configuration.

### Virtual environment is not activated

Run:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Dataset files are missing

Check:

```powershell
Test-Path ".\data\gole-numerals-dataset\labels.csv"
Test-Path ".\data\gole-numerals-dataset\metadata.csv"
```

### Model evaluation reports empty predictions

Check the following:

1. Confirm that the training labels are encoded correctly.
2. Confirm that the CTC blank class is configured correctly.
3. Inspect preprocessed training images.
4. Compare image content with the expected Gole labels.
5. Inspect training loss and model output probabilities.
6. Do not treat decreasing loss alone as proof of successful recognition.

### TensorFlow prints informational messages

Some oneDNN and TensorFlow initialization messages are informational. Check whether the command finishes and whether the expected output files are created.

## 14. Current development limitations

- Recognition performance is still under investigation.
- Synthetic font-rendered images are supplementary training examples.
- The project has not been demonstrated on a physical embedded device.
- No camera-based live inference is claimed.
- RAM usage, hardware latency, and on-device accuracy remain to be measured.
- Results must distinguish measurements from calculated or assumed values.

## 15. References and attribution

**Dataset:**  
eSetu Solutions Pvt. Ltd. (2026). *Gole Numerals Dataset (v1).*  
https://www.kaggle.com/datasets/revelly/gole-numerals-dataset

**Official Gole font package:**  
https://github.com/esetu-solutions/gole-number-system-fonts

**Gole Number System licence:**  
https://www.esetu.in/gole-number-system/licence

**Academic reference:**  
Revelly, R. (2025). *Rise of the Gole Number System.* Indian Journal of Advanced Mathematics, 5(1).  
https://doi.org/10.54105/ijam.A1194.05010425

Required attribution:

> Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in

Check the applicable licence before commercial use or redistribution of dataset and font assets.

## 16. AI assistance disclosure

AI tools were used to assist with project scaffolding, code development, debugging, and documentation. The implementation, experimental results, and any reported measurements should be independently verified.

---

**Project status:** Experimental TinyML recognition pipeline. Training, evaluation, quantisation, and physical-device validation should be reported separately according to what has actually been completed.