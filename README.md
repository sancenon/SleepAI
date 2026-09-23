# SleepAI

SleepAI takes a patient's PSG recording plus an existing auto-scoring software
export, predicts sleep stages, respiratory events and arousals, and writes an XML
file that can be imported back into the auto-scoring software for clinician review.

## Repository layout

```
SleepAI/
├── Deployment/   the application: code, models, and its output directory
└── env/          conda environment definitions for Windows and Linux
```

Start by setting up the environment — see `env/README.md`, summarised under
[Environment setup](#environment-setup) below.

**The remainder of this document describes the contents of `Deployment/`**, which is
where the application lives and runs from. Unless stated otherwise, paths in the
tables and sections below are relative to `Deployment/`.

**As the app uses relative paths, please maintain the folder structure present in
the `Deployment` folder.**

---

## The `Deployment/` folder

```
Deployment/
├── Main/                        application code (run the app from here)
│   └── .streamlit/config.toml   raises the Streamlit upload limit to 1500 MB
├── XML/                         output; one subfolder per processed case
└── models/                      trained models loaded at prediction time
```

`XML/` is an **output** directory only. Nothing is read from it — the app creates
`XML/<case_id>/` on demand via `os.makedirs(..., exist_ok=True)`. It is present in
the repository as an empty folder to preserve the documented structure.

---

## Modules

The application code, in `Deployment/Main/`:

| Module | Role |
|---|---|
| `app.py` | Main workflow. Streamlit UI, input validation, process orchestration, XML generation. |
| `model_sleep.py` | `SSModelTwo` — sleep stage prediction (transformer over 30 s epochs). |
| `model_resp.py` | `RespModel` — respiratory event detection (two-stage, see below). |
| `model_arousal.py` | `ArousalModel` — binary arousal detection. |
| `desat_algo.py` | SpO2 desaturation detection (algorithmic, not a model). |
| `resp_post_processing.py` | `RespPost` — hypopnea confirmation using desaturation and arousal evidence. |
| `arousal_postprocessing.py` | `ArousalPost` — subcategorises binary arousals into respiratory / limb / spontaneous. |
| `errors.py` | Custom exceptions: `FileError`, `UserInputError`, `PredictionError`, `NotAutoscore`. |
| `utils.py` | Shared helpers (e.g. `get_patient_date`). |
| `.streamlit/config.toml` | Required. Increases the upload size limit, as EDF files are large. Maintain this structure so Streamlit can find the configuration. |

---

## Models

Trained models, in `Deployment/models/`, loaded at prediction time:

| File | Used by | Purpose |
|---|---|---|
| `models/ssmodeltwo/` | `model_sleep.py` | Sleep staging, 5 classes, TensorFlow SavedModel. Requires the custom `TransformerEncoder`, `PositionalEmbeddingEncoder` and `multiHeadAttention` classes, passed as `custom_objects` at load time. |
| `models/event_type_model.keras` | `model_resp.py` | Stage 1 — no event / hypopnea / apnea. |
| `models/apnea_type_model.keras` | `model_resp.py` | Stage 2 — obstructive vs central apnea. |
| `models/arousal/arousal_model_v1.keras` | `model_arousal.py` | Binary arousal detection (`PREDICTION_THRESHOLD = 0.262`). |

There is **no limb movement model**. Limb events are imported from the uploaded
autoscore XML (see below).

---

## Inputs

The app takes **three files**, all uploaded through the browser. There is no
server-side input directory — the operator selects them from their own machine.

| Input | Purpose |
|---|---|
| **Display EDF** | Sleep staging, arousal detection, desaturation detection. |
| **All EDF** | Respiratory event detection. |
| **Autoscored Events XML** | Auto-scoring software export. Supplies limb movement events, provides provenance validation, and its non-predicted events are passed through into the output. |

Both EDFs are written to OS temp files, and it is those temp paths the models read.
All three inputs are archived into `XML/<case_id>/` once validation passes — the
autoscore XML is stored as uploaded, byte-for-byte — so a completed run can be
reproduced from its case folder. The temp files are removed when processing ends,
including on the validation error paths.

### Required channels

| Consumer | Source file | Channels |
|---|---|---|
| `model_sleep.py` | display | `F3-M2`, `F4-M1`, `C3-M2`, `C4-M1`, `O1-M2`, `O2-M1`, `E1-M2`, `E2-M1`, `ECG`, and a chin channel matched by the regex `^Chin` |
| `model_resp.py` | all | `Nasal Pressure`, `Airflow`, `SpO2`, `Thor`, `Abdo`, `Pulse` |
| `model_arousal.py` | display | `F3-M2`, `F4-M1`, `C3-M2`, `C4-M1`, `Chin Emg 1-Chin` |
| `desat_algo.py` | display | `SpO2` |

A missing or mis-sampled channel raises `FileError`, surfaced to the user in the UI.

### Input validation

Processing starts only once all three files and a username are supplied. Before
prediction the app checks that:

- both EDFs come from the same study date, else `UserInputError`;
- the autoscore XML's `AUTHOR` and `LASTMODIFIEDBY` are both `sleep`, confirming it
  was produced by the auto-scoring software, else `NotAutoscore`.

---

## Processing pipeline

One patient per submission. `case_id` is `{study_date}_{submission_timestamp}`, so
repeat submissions of the same patient do not collide.

1. **Validate and stage inputs** — same-patient check, autoscore provenance check,
   EDFs written to temp files and archived.
2. **Predict, in three parallel child processes** — sleep stages, respiratory
   events, binary arousals. Each returns a status code (`SUCCESS`, `ERROR_FILE`,
   `ERROR_SYSTEM`) through a queue; errors are re-raised in the parent so the user
   sees a meaningful message.
3. **Detect desaturations** from the SpO2 channel.
4. **Post-process respiratory events** — `RespPost.process`.
5. **Post-process arousals** — `ArousalPost.to_multiclass_arousal`.
6. **Generate XML** — merge predictions with pass-through autoscore events and write
   the output.

**Steps 4 and 5 are order-dependent.** Respiratory filtering consumes the *binary*
arousals; arousal subcategorisation then consumes the *filtered* respiratory events.
A hypopnea retained because an arousal overlapped it will, in turn, cause that
arousal to be labelled `Arousal 1 ARO RES`. Do not reorder these steps.

---

## Scoring behaviour

### Respiratory events

`model_resp.py` predicts in two stages: first no event / hypopnea / apnea, then for
apneas, obstructive vs central. Internal class indices are `29: Hypopnea`,
`2: Obstructive Apnea`, `1: Central Apnea`.

`RespPost.process` then applies an AASM-style confirmation rule. **Only hypopneas
are filtered**; every other respiratory event type is passed through unchanged. A
predicted hypopnea is retained only if accompanied by either:

- a **desaturation** occurring within the event or the following 30 s, or
- an **arousal** overlapping the event or beginning within 10 s of its end.

These windows are defined as `_DESAT_WINDOW_SEC` and `_AROUSAL_WINDOW_SEC` in
`resp_post_processing.py`.

### Desaturations

`desat_algo.py` detects desaturations algorithmically from SpO2:

1. Smooth with a 3 s centred rolling mean.
2. Compute a 30 s trailing rolling median as baseline.
3. Flag a drop of ≥ 2.8 (percentage points of SpO2) below baseline within an 8 s
   comparison window.
4. Clean the flags: discard events shorter than 5 s, bridge gaps of 2 s or less.

Detected desaturations are written to the output as `SpO2 Desat` events and are also
used for hypopnea confirmation above.

**The SpO2 channel is assumed to be sampled at 16 Hz.** Every window length above is
derived from that rate, as is the index arithmetic in `resp_post_processing.py` that
matches desaturations to hypopneas. The file's actual sampling rate is not checked,
so an EDF whose SpO2 channel is recorded at a different rate would produce
misaligned desaturation timing without raising an error.

### Arousals

`model_arousal.py` makes a **binary** prediction (arousal present / absent) at
threshold `0.262`. `ArousalPost.to_multiclass_arousal` then subcategorises each
detected arousal, defaulting to spontaneous:

| Output label | Assigned when |
|---|---|
| `Arousal 3 ARO SPONT` | Default — no qualifying overlap. |
| `Arousal 2 ARO Limb` | Overlaps a `Limb movement (Left)` or `Limb movement (Right)` event **from the uploaded autoscore XML**. |
| `Arousal 1 ARO RES` | Overlaps a (post-processed) respiratory event. |

Overlap is approximate, with a 5 s tolerance (`check_overlap`, default
`tolerance=5`). Limb classification is applied first and respiratory second, so an
arousal overlapping **both** is labelled `Arousal 1 ARO RES`.

Limb movements are never predicted by SleepAI — they come only from the autoscore
XML. If that file contains no limb events, no arousal will be classified as
`Arousal 2 ARO Limb`.

---

## Logs and output

**`main.log`** — generated in `Deployment/Main/` when EDF files are first processed.
It records:

- successful processing: details of the processed patient, user records, and
  processing time;
- failed processing: errors with specific reasons. Errors with `ERROR_SYSTEM = 2`
  indicate critical issues in the code that need to be addressed, and the entire
  callstack is logged.

**`Deployment/XML/<case_id>/`** — one subfolder per submission:

| File | Written when |
|---|---|
| `<case_id>_Import.scoredata.xml` | success — import this into the auto-scoring software |
| `y_pred_sleep.pkl`, `y_pred_resp.pkl`, `y_pred_arousal.pkl` | success — predictions retained for analysis |
| `display.edf`, `all.edf`, `autoscore.xml` | always — the three inputs, archived as submitted |

On failure only the three archived inputs remain.

`main.log` and the contents of `Deployment/XML/` are excluded from version control
by `.gitignore`, as they contain patient data.

---

## Environment setup

Conda environment definitions for Windows and Linux are in `env/` at the repository
root. Follow `env/README.md` for the full instructions — in short, from the
repository root, in a shell where conda is available:

```
cd env/Windows
conda env create -f deployment_streamlit.yml
```

On Linux use `cd env/Linux` instead.

This creates an environment named `deployment_streamlit`. Key pinned versions:

| Package | Version |
|---|---|
| Python | 3.9.7 |
| TensorFlow | 2.10.0 |
| Streamlit | 1.12.0 |
| MNE | 1.7.1 |
| NumPy | 1.26.4 |
| pandas | 1.5.2 |

The TensorFlow version matters: `models/ssmodeltwo/` is a TF SavedModel with custom
layers, and loading it under a newer TensorFlow is not guaranteed to
work.

## Run the app

First open a shell in which conda is available:

- **Windows** — use the **Anaconda Prompt** installed alongside conda. Plain
  PowerShell or Command Prompt also work, but only after running `conda init`
  once, otherwise `conda activate` will not be recognised.
- **Linux or macOS** — any terminal.

The commands themselves are identical on all platforms. From the repository root:

1. Activate the environment:
   ```
   conda activate deployment_streamlit
   ```
2. Move into the app directory and start the app:
   ```
   cd Deployment/Main
   streamlit run app.py
   ```
3. If successful, the app is available at <http://localhost:8501/>

On Windows, both `Deployment/Main` and `Deployment\Main` are accepted.

To stop the app, press `Ctrl+C` in the shell it is running in.

The working directory matters — the app resolves `../models/` and `../XML/`
relative to `Main/`.

---

**For more detailed explanations of the processing logic, refer to the docstrings in
the relevant modules.**
