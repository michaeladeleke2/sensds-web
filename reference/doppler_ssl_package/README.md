# Doppler-only radar gesture model — pretrained encoder, fine-tuning and real-time inference

This package holds a **pretrained ResNet-18 encoder** for 60 GHz radar Doppler spectrograms, plus all the code to
turn your own labelled recordings into a gesture classifier and run it in real time.

- The encoder was trained **without labels** (SimCLR) on SensDS clips (Infineon 60 GHz radar). It knows what
  hand motion looks like in a Doppler spectrogram, but it has **no gesture classes** yet.
- You give it a few labelled clips per gesture (15–30 is enough), run `finetune`, and get a model folder with
  `model.safetensors`, `config.json` (labels in `id2label`) and `preprocessor_config.json`. This is the same layout
  as the SensDS reference export, but it loads with plain PyTorch instead of `transformers`.
- Input can be **raw data** or **range-Doppler maps (RDM)** in the `compute_rdm` format. Both give exactly
  the same model input.

---------------------------------------------------------------------------------------------------------------

## Contents

1. [Install](#1-install)
2. [What is in the folder](#2-what-is-in-the-folder)
3. [Your data](#3-your-data): raw vs RDM, clip length, folder layout, finding `max_speed`
4. [Use cases](#4-use-cases)
   - [A. Command line: prepare → fine-tune → evaluate → predict](#a-command-line-prepare--fine-tune--evaluate--predict)
   - [B. From your own Python script, data in folders](#b-from-your-own-python-script-data-in-folders)
   - [C. From your own Python script, clips already in memory](#c-from-your-own-python-script-clips-already-in-memory-eg-compute_rdm-output)
   - [D. Check accuracy before training the final model](#d-check-accuracy-before-training-the-final-model)
   - [E. Combine several recordings or sessions](#e-combine-several-recordings-or-sessions)
   - [F. Predict one clip](#f-predict-one-clip)
   - [G. Real-time streaming](#g-real-time-streaming-frame-by-frame)
   - [H. Score a saved model on a new test set](#h-score-a-saved-model-on-a-new-test-set)
   - [I. Make lab-format RDMs from raw data](#i-make-lab-format-rdms-from-raw-data)
   - [J. A different radar configuration](#j-a-different-radar-configuration)
5. [Argument reference: which values to use](#5-argument-reference-which-values-to-use)
6. [How the input is built](#6-how-the-input-is-built)
7. [Recording advice and expected accuracy](#7-recording-advice-and-expected-accuracy)
8. [Speed](#8-speed)
9. [Troubleshooting](#9-troubleshooting)

---------------------------------------------------------------------------------------------------------------

## 1. Install

```bash
pip install -r requirements.txt        # torch, torchvision, numpy, scipy, safetensors
```

Tested with Python 3.10, torch 2.6, torchvision 0.21, numpy 2.2, scipy 1.15, safetensors 0.8.

- A GPU is optional. Fine-tuning on 366 clips takes about 25 s on 16 CPU cores, and less on a GPU.
- Run the scripts from this folder, or add this folder to `PYTHONPATH` so that `import radar_gesture` works.

## 2. What is in the folder

| Path | What it is |
|---|---|
| `encoder/model.safetensors` | Pretrained encoder weights (ResNet-18, 1 input channel, 11.2 M parameters, 45 MB) |
| `encoder/config.json` | Architecture, how it was pretrained, recommended fine-tune settings |
| `encoder/preprocessor_config.json` | Radar and spectrogram constants (documentation; the code holds the same values) |
| `radar_gesture/` | The Python package: `preprocess.py`, `data.py`, `model.py`, `train.py`, `infer.py` |
| `prepare_data.py` | CLI: folder of clips → cached dataset `.npz` |
| `finetune.py` | CLI: dataset → fine-tuned model folder |
| `evaluate.py` | CLI: score a model folder on a dataset |
| `load_model_example.py` | CLI: load a model folder and predict one clip, optionally frame by frame |

Functions available after `from radar_gesture import ...`:

| Function | Purpose |
|---|---|
| `prepare_dataset(data_dir, ...)` | Folder of class sub-folders → `Dataset` |
| `prepare_arrays(clips, labels, ...)` | List of arrays in memory → `Dataset` |
| `Dataset.save / Dataset.load / Dataset.concat / ds.subset` | Store, reload, join and split datasets |
| `finetune(dataset, ...)` | Train the classifier → `(model, report)`, optionally saves the folder |
| `evaluate(model, dataset)` | Accuracy, per-class accuracy, confusion matrix |
| `save_model / load_model / load_encoder` | Model folders |
| `predict_clip(model, clip, ...)` | One clip → `(label, confidence)` |
| `predict_proba(model, images)` | Prepared images → probabilities |
| `StreamingPredictor(model, ...)` | Real-time, frame by frame |
| `clip_to_image(clip, ...)` | One clip → the `(1, 128, 128)` model input |
| `raw_to_rdm_db(raw, antenna)` | Raw cube → RDM in the lab `compute_rdm` format |

## 3. Your data

### Raw or RDM: both work

| `input=` | Array per clip | Notes |
|---|---|---|
| `"raw"` | `(frames, RX, chirps, samples)`, e.g. `(52, 3, 128, 256)` | Straight from the Infineon recorder `.npy`. Only receiver `antenna` (default 0) is used. |
| `"rdm"` | `(frames, range, Doppler)`, e.g. `(52, 512, 512)` | Output of the lab's `compute_rdm(data, antenna=0)`: dB power, Doppler axis fftshifted (zero speed in the middle). |
| `"auto"` | either | 4-D → raw, 3-D → RDM. This is the default. |

RDM requirements:
- **Use receiver 0.** The encoder was trained on rx0.
- **Values in dB** (`rdm_scale="db"`, as `compute_rdm` gives them). For other units, set `rdm_scale` to
  `"power"` (|X|²), `"magnitude"` (|X|) or `"complex"`.
- **Same FFT recipe** as `compute_rdm` (windows, 4× zero padding, mean removal). The absolute level matters,
  because the magnitude floor is fixed at −26.8 dB. Any number of range or Doppler bins is fine.

An RDM from `compute_rdm` gives the identical model input as the raw clip it came from. This was checked on
Infineon test clips: maximum difference 0.

### Clip length

One clip = one gesture ≈ **2 seconds**, which is the length the encoder was trained on.
- At 26 frames/s that is 52 frames; at 10 frames/s it is 20 frames.
- Any number of frames works, because time is resized to 128 columns. But a 4 s clip squeezes the gesture to half
  its width, which the model has not seen.
- Keep the gesture roughly centred in the clip.

### Folder layout for `prepare_dataset` / `prepare_data.py`

```
data/
  push/          any_name.npy  any_name2.npy ...
  swipe_left/    ...
  idle/          ...
```

- Every `.npy` file under a class folder is one clip. The search is recursive, so `data/push/session1/0001/x.npy` also works.
- **Class names are the folder names.** Label order is alphabetical unless you pass `classes=[...]`.
- **Put useful information in the file name**, such as person, position and session, e.g.
  `push/Sultan_E_20261129_7.npy`. You can then hold out by position or session later
  (see [D](#d-check-accuracy-before-training-the-final-model)).

### `max_speed`: the radar's maximum unambiguous speed

It is the ± span of the Doppler axis, `max_speed = wavelength / (4 * chirp_repetition_time)`.

| Radar setting | `max_speed` |
|---|---|
| Infineon test recordings (`test_datatset`, 2026-11-29), 0.3 ms chirps | **4.112** (default) |
| Anything else | compute it with the formula above |

A wrong `max_speed` stretches or squeezes the velocity axis, which hurts accuracy without any error message.

## 4. Use cases

### A. Command line: prepare → fine-tune → evaluate → predict

```bash
# 1) preprocess once (raw .npy files; use --input rdm for RDM files)
python prepare_data.py --data data/ --out cache/train.npz --input raw --max-speed 4.112

# 2) fine-tune (check on 20% first, then train the final model on everything)
python finetune.py --cache cache/train.npz --out models/my_gestures --holdout 0.2 --device cuda:0

# 3) score on a separate test set (prepared the same way)
python prepare_data.py --data test_data/ --out cache/test.npz --input raw
python evaluate.py --model models/my_gestures --cache cache/test.npz

# 4) predict one clip; --stream also runs it frame by frame
python load_model_example.py --model models/my_gestures --clip some_clip.npy --stream
```

### B. From your own Python script, data in folders

```python
import sys; sys.path.insert(0, "/path/to/doppler_ssl_package")
from radar_gesture import prepare_dataset, finetune, evaluate, load_model, predict_clip

ds = prepare_dataset("data/", input="raw", max_speed=4.112, out="cache/train.npz")   # out is optional
model, report = finetune(ds, encoder="/path/to/doppler_ssl_package/encoder",
                         device="cuda:0", holdout=0.2, out="models/my_gestures")
print(report["heldout"]["acc"], report["heldout"]["per_class"])
```

### C. From your own Python script, clips already in memory (e.g. `compute_rdm` output)

```python
import numpy as np
from radar_gesture import prepare_arrays, finetune

clips, labels = [], []
for path, gesture in my_recordings:                      # your own list
    rdm, *_ = compute_rdm(np.load(path), antenna=0)      # lab function -> (F, 512, 512) dB
    clips.append(rdm)
    labels.append(gesture)                               # "push", "swipe_left", ...

ds = prepare_arrays(clips, labels, input="rdm", max_speed=4.112,
                    meta={"session": my_session_names})  # meta is optional, used for holdout below
model, report = finetune(ds, encoder="encoder", device="cuda:0", out="models/my_gestures")
```

- Labels can be names (strings), or integers together with `class_names=[...]`.
- Raw cubes work the same way with `input="raw"`.
- A 52-frame RDM is about 100 MB in float64, so you don't need to keep a whole set in memory. Convert clip by clip with
  `clip_to_image(rdm, "rdm")` and build `Dataset(X, y, class_names)` yourself:

```python
import numpy as np, torch
from radar_gesture import Dataset, clip_to_image
X = np.stack([clip_to_image(compute_rdm(np.load(p), 0)[0], "rdm", max_speed=4.112) for p in paths])
ds = Dataset(torch.from_numpy(X), np.array(label_ids), class_names,
             prep={"input": "rdm", "max_speed": 4.112, "antenna": 0, "rdm_scale": "db"})
```

A `Dataset` built this way has no file names, so for `holdout` use a fraction, a mask or indices, not a file-name function.

### D. Check accuracy before training the final model

Pass `holdout` or `val`. `finetune` then:
1. trains on the rest and reports held-out accuracy in `report["heldout"]`;
2. **retrains on all clips** for the returned and saved model (`refit=True`, the default).

| You want to hold out | Python | CLI |
|---|---|---|
| 20 % of clips per class, at random | `holdout=0.2` | `--holdout 0.2` |
| One position / session / person (by file name) | `holdout=lambda f: "_E_" in f` | `--holdout-match _E_` |
| By a `meta` field | `holdout=np.array(ds.meta["session"]) == "day2"` | – |
| Exact clips | `holdout=np.array([...indices...])` or a boolean mask | – |
| A separate recording set | `val=val_ds` or `val="cache/val.npz"` | `--val cache/val.npz` |

- **Holding out a position or session is the honest test.** A random 20 % mixes clips of the same position into
  train and test, which flatters accuracy (see [section 7](#7-recording-advice-and-expected-accuracy)).
- `refit=False` (CLI `--no-refit`) keeps the model trained without the held-out clips. Use it when you want to
  score that exact model again later.

`report` contents: `n_clips`, `clips_per_class`, `device`, `hyperparameters`, and with a check
`heldout = {acc, n, n_train, per_class, confusion, class_names}`. The report is also written into the saved
`config.json` under `"finetune"`.

### E. Combine several recordings or sessions

```python
import numpy as np
from radar_gesture import Dataset, prepare_dataset, finetune
a = prepare_dataset("day1_raw/", input="raw")
b = prepare_dataset("day2_rdm/", input="rdm")            # raw and RDM data can be mixed
ds = Dataset.concat([a, b])                               # classes matched by name
is_day2 = np.r_[np.zeros(len(a), bool), np.ones(len(b), bool)]   # concat keeps the order: a then b
model, rep = finetune(ds, encoder="encoder", holdout=is_day2)     # check: train day 1, test day 2
```

To **add a new gesture or a new user later**, combine the old cached `.npz` with the new data and run `finetune`
again from the encoder. Fine-tuning always starts from the pretrained encoder, not from an earlier fine-tuned model.

### F. Predict one clip

```python
import numpy as np
from radar_gesture import load_model, predict_clip
model = load_model("models/my_gestures", device="cpu")          # or "cuda:0"
label, conf = predict_clip(model, np.load("clip.npy"))          # raw or RDM, detected from the shape
label, conf, probs = predict_clip(model, rdm, input="rdm", return_probs=True)
```

`max_speed`, `antenna` and `rdm_scale` default to the values the model was fine-tuned with (stored in its
`preprocessor_config.json`). Pass them only if the new data differs.

For many clips at once:

```python
from radar_gesture import clip_to_image, predict_proba
P = predict_proba(model, np.stack([clip_to_image(c) for c in clips]))   # (N, n_classes)
```

### G. Real-time streaming (frame by frame)

```python
from radar_gesture import load_model, StreamingPredictor
model = load_model("models/my_gestures", device="cpu")
sp = StreamingPredictor(model, input="raw", frame_rate=26, hop=13, smooth=2)

for frame in radar_frames():          # raw frame (RX, chirps, samples)  or  RDM frame (range, Doppler) with input="rdm"
    r = sp.push(frame)                # None until a full 2 s window and `hop` new frames have arrived
    if r and r["confidence"] > 0.6:
        print(r["label"], r["confidence"], r["probs"])
```

- Each frame's Doppler profile is computed once, when it arrives, so the per-frame cost is about 9 ms on one CPU
  core. Each prediction adds about 10 ms on the CPU.
- `window` defaults to 2 s × `frame_rate` and `hop` to a quarter window. `smooth=k` averages the last k predictions.
- Call `sp.reset()` when the radar restarts.
- The model always answers with one of its classes. **Include an `idle` / no-gesture class** in training, and use
  a confidence threshold, to avoid false triggers.

### H. Score a saved model on a new test set

```python
from radar_gesture import load_model, prepare_dataset, evaluate
r = evaluate(load_model("models/my_gestures"), prepare_dataset("new_person/", input="raw"))
print(r["acc"], r["per_class"]); print(r["confusion"])          # rows = true, columns = predicted
```

Classes are matched by name. Test classes the model does not know are skipped.

### I. Make lab-format RDMs from raw data

```python
import numpy as np
from radar_gesture import raw_to_rdm_db
rdm = raw_to_rdm_db(np.load("raw_clip.npy"), antenna=0)   # (F, 512, 512), identical to compute_rdm (max diff 1e-8 dB)
```

This is a vectorised `compute_rdm`: about 0.8 s per 52-frame clip, against 1.2 s for the notebook loops.

### J. A different radar configuration

- **Different chirp timing:** set `max_speed` (see [section 3](#max_speed-the-radars-maximum-unambiguous-speed)).
  Speeds above ±2.1 m/s are cropped away anyway, so any `max_speed ≥ 2.1` works.
- **Different frame rate:** keep clips ≈ 2 s; set `frame_rate` in `StreamingPredictor`.
- **Different chirps or samples per frame:** fine; the FFT sizes follow the data.
- **Different radar model or transmit power:** the −26.8 dB floor was calibrated for the Infineon 60 GHz boards.
  If spectrograms look much darker or noisier than the training data, contact the authors. The floor is
  `FLOOR_DB` in `radar_gesture/preprocess.py`, but the encoder saw data at this level.

## 5. Argument reference: which values to use

### `prepare_dataset(data_dir, input, max_speed, antenna, rdm_scale, classes, pattern, workers, out, verbose)`

| Argument | Default | Use |
|---|---|---|
| `data_dir` | – | Folder with one sub-folder per gesture |
| `input` | `"auto"` | `"raw"` or `"rdm"`. Set it explicitly if your files might be ambiguous. |
| `max_speed` | `4.112` | m/s; **must match your radar** (4.112 Infineon test setup, 6.19 SensDS) |
| `antenna` | `0` | Raw input only. Keep 0 (the encoder was trained on rx0). |
| `rdm_scale` | `"db"` | `"db"` for `compute_rdm`; else `"power"`, `"magnitude"`, `"complex"` |
| `classes` | `None` | List of folder names to use, in label order; `None` = all, alphabetical |
| `pattern` | `"*.npy"` | File pattern (searched recursively) |
| `workers` | `8` | Processes for preprocessing; set about the number of CPU cores; `0` = none |
| `out` | `None` | Path to also save the dataset `.npz` |

### `prepare_arrays(clips, labels, input, max_speed, antenna, rdm_scale, class_names, meta)`

Same settings as above, plus:

| Argument | Use |
|---|---|
| `clips` | List of arrays, one per clip |
| `labels` | List of names, or ints with `class_names` |
| `class_names` | Order of classes; required for int labels |
| `meta` | Optional `{"session": [...], "person": [...]}`, one string per clip |

### `finetune(dataset, encoder, steps, lr, head_lr, batch, weight_decay, label_smoothing, device, seed, val, holdout, refit, out, verbose)`

| Argument | Default | Recommended / notes |
|---|---|---|
| `dataset` | – | `Dataset` or path to a `.npz` |
| `encoder` | `"encoder"` | Path to this package's `encoder/` folder |
| `steps` | `150` | **Keep 150 for up to about 400 clips** (the tested recipe). For much larger sets, try about 15 passes over the data: `steps ≈ 15 × n_clips / 32`. That is untested here, so check with `holdout`. |
| `lr` | `3e-4` | Backbone learning rate. Keep it. |
| `head_lr` | `1e-3` | Classifier head learning rate. Keep it. |
| `batch` | `32` | Keep it. It falls back to the dataset size when that is smaller. |
| `weight_decay` | `0.05` | Keep it |
| `label_smoothing` | `0.1` | Keep it |
| `device` | `"auto"` | `"cuda:0"`, `"cuda:1"`, `"cpu"`; `"auto"` = first GPU if any |
| `seed` | `0` | Change it to see run-to-run spread (typically ±0.02) |
| `val` | `None` | Separate `Dataset` or `.npz` for the check |
| `holdout` | `None` | Fraction, `lambda filename: bool`, mask or indices ([D](#d-check-accuracy-before-training-the-final-model)) |
| `refit` | `True` | After the check, retrain on all clips (recommended for the final model) |
| `out` | `None` | Model folder to write |

### `predict_clip(model, clip, input, max_speed, antenna, rdm_scale, return_probs)`

| Argument | Default | Use |
|---|---|---|
| `input` | `"auto"` | `"raw"` / `"rdm"` |
| `max_speed`, `antenna`, `rdm_scale` | from the model folder | Override only if this clip comes from a differently configured radar |
| `return_probs` | `False` | `True` adds a `{class: probability}` dict |

### `StreamingPredictor(model, input, frame_rate, window, hop, max_speed, antenna, rdm_scale, smooth)`

| Argument | Default | Use |
|---|---|---|
| `input` | `"raw"` | `"raw"`: frames `(RX, chirps, samples)`; `"rdm"`: frames `(range, Doppler)` |
| `frame_rate` | `26.0` | Frames per second of your radar (sets the 2 s window) |
| `window` | 2 s of frames | Leave it at 2 s |
| `hop` | window / 4 | Frames between predictions, e.g. 13 (0.5 s) at 26 fps; 1 = every frame |
| `smooth` | `1` | Average of the last k predictions; 2–3 makes the output steadier |

## 6. How the input is built

Identical to how the encoder was pretrained and tested:

1. **Raw → RDM** (lab `compute_rdm` recipe, one receiver): remove the mean per chirp, Blackman-Harris window,
   4× zero-padded range FFT (first half kept), remove the mean over chirps per range bin, Chebyshev 100 dB window
   (normalised to sum 1), 4× zero-padded Doppler FFT, fftshift.
2. **Doppler profile per frame:** power summed over all range bins.
3. **Velocity regrid** onto the training grid (512 bins over ±6.19 m/s); zero beyond ±`max_speed`.
4. **dB and normalisation:** `clip((dB − (−26.8)) / (clip peak dB − (−26.8)), 0, 1)`.
5. **Image:** area-resize to 128 × 128 (velocity × time), crop the rows covering ±2.1 m/s (rows 42–86),
   bilinear resize back to 128 × 128. Model input `(1, 128, 128)`.

Checked on Infineon test clips:
- package raw path vs the arrays used in the experiments: max difference 0
- `compute_rdm` output vs `raw_to_rdm_db`: max 4e-9 dB
- RDM path vs raw path: max difference 0

## 7. Recording advice

- **Record every gesture at every distance you will use.** Range shift is the largest source of error; a few clips
  per range fix most of it.
- Record several angles and sessions. **Put position and session in the file names** so you can test with
  `holdout` by position.
- **Include an idle / no-gesture class.**
- 15–30 clips per gesture are enough to start. More positions help more than more clips at one position.

## 8. Speed

Measured on an Intel Xeon w9-3595X CPU.

| Step | Time |
|---|---|
| Network, per clip | 11.5 ms (1 thread), 5.3 ms (4 threads) |
| Raw clip (52 frames) → model input | about 0.55 s (1 thread), about 9 ms per frame when streaming |
| RDM clip → model input | about 0.17 s per clip; the RDM is already computed |
| Fine-tune, 150 steps | about 25 s on 16 CPU cores; a few seconds on a GPU |
| `prepare_data.py`, 366 raw clips, 16 workers | about 40 s |

## 9. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `cannot tell raw (4-D) from RDM (3-D)` | The array has another shape. Squeeze extra axes, or pass `input=`. |
| Everything predicted as one class | Wrong `max_speed`; an RDM from another receiver or in linear units with `rdm_scale="db"`; clips much longer than 2 s |
| Good held-out accuracy, poor in use | The check mixed positions or sessions. Hold out by position or session, and record at the distances you use. |
| `has no labels (id2label)` | You passed the `encoder/` folder to `load_model`. Fine-tune first. |
| `no *.npy files under ...` | A class folder is empty, or the files have another extension. Use `pattern=`. |
| Out of GPU memory | It should not happen (the model is small). Use `device="cpu"` or a smaller `batch`. |
