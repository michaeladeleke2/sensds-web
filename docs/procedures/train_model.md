# Train a gesture model (Train tab)

The Train tab fine-tunes the team's pretrained **Doppler SSL encoder** into a gesture model, exactly as
the team's package does it (`doppler_ssl_package`, radar_gesture 1.0.0, kept unchanged in
`reference/doppler_ssl_package/`). The desktop runs the package itself; this page runs a line-for-line
port of it (`src/ssl/`), checked against the package (see below). The Vision Transformer training is gone;
ViT models trained before still load in the Test tab.

The encoder is a ResNet-18 the team trained without labels (SimCLR) on 3,343 SensDS recordings. It knows
what hand motion looks like in a Doppler spectrogram; fine-tuning teaches it the students' gestures.

Needs Chrome or Edge on a computer. Training uses the graphics processor (WebGPU) when the browser has it;
on the CPU alone it is very slow. The first training (or **Download Encoder**) needs internet to fetch the
encoder from this site (45 MB, `assets/models/doppler_ssl_encoder/`, checked against `manifest.json`);
after that it is kept in the browser.

## Steps

1. Open the site and click the **Train** tab.
2. If it says "Choose the folder your samples are saved in", click **Choose Data Folder** and pick the
   folder the Collect tab saves into (for example `SensDSv2_data`), then **Refresh** and allow access.
3. Under **Dataset**, keep **All students** or choose **Select students** and tick the ones to use.
4. Check **Dataset Status**: at least 3 gestures and 20 recordings are needed. Training uses the raw
   recordings (`sample_NNN_raw.npy`) the Collect tab saves with every sample.
5. **Held-out students** (default 1): how many students are kept out of a first check run and used only to
   score it. The model you keep is then trained on everyone. With one student, 20% of each gesture's
   recordings are held out instead; 0 skips the check.
6. Click **Start Training**. The log shows the device, the classes, the recordings and their speed range,
   the held-out students, then the check run, its held-out accuracy (per gesture, with a confusion
   table), and the final run. The two charts show the loss of each run, step by step.
7. When it finishes, the model is in `<data folder>/models/<students>_vN/`: `model.safetensors`,
   `config.json`, `preprocessor_config.json`, exactly the folder the package's `save_model` writes (its
   `load_model` reads it; so do the desktop and the Test tab).
8. **Stop** ends training after the current step; nothing is saved.

## The recipe (the package's `finetune()` defaults, unchanged)

- Each recording is one clip (about 2 s: 52 frames, or 20 for recordings made before frames lasted their
  chirps). The model input is the package's `clip_to_image` (raw input, antenna 0): the lab FFT recipe,
  power summed over range, regridded onto the training velocity grid (512 bins over ±6.19 m/s, zero
  beyond the radar's max_speed), dB normalised to the clip's peak above a -26.8 dB floor, resized to
  128 x 128, cropped to ±2.1 m/s. max_speed comes from each folder's chirp (`capture_info.json`):
  4.112 m/s for the 0.3 ms chirp, 6.169 m/s for the earlier 0.2 ms one.
- Cosine head initialised to the class means of the encoder's normalised features.
- 150 steps of AdamW over the whole network: encoder lr 0.0003, head lr 0.001, weight decay 0.05, cosine
  schedule; batches of 32 clips drawn at random; augmentation (time roll up to ±12 columns, one time band
  and one speed band masked, gain 0.8 to 1.2); cross-entropy with label smoothing 0.1; seed 0.
- Held-out students: the package's `holdout` (a mask of their recordings), then `refit` on everything.
  One student: `holdout=0.2`.

## How the port was checked (`tests/ssl.test.js`, fixtures from `reference/python/make_ssl_fixtures.py`)

- Model input: bit for bit the package's (all 16,384 values, 20- and 52-frame clips, both chirps).
- Encoder: features and cosine-head logits within 1e-5 of PyTorch.
- Random draws: PyTorch's CPU generator (mt19937 and its randint / rand / uniform) and numpy's
  `default_rng().choice` are ported, so the batches, the augmentation and the held-out clips are the
  ones the package draws on a CPU; `augment()` gives identical output.
- Three real training steps (`SSL_TRAIN_TEST=1 npm test`, about 10 minutes on the CPU): parameters and
  batch-norm statistics within 2e-5 of PyTorch's.
- Saved folders load with the package's `load_model` (strict) and give the same predictions.
- The whole recipe (check run, held-out score, final run) on 12 synthetic clips, this page on WebGPU
  against the package's own `finetune(holdout=0.2)` on a CPU (2026-12-01): the same held-out clips,
  the same held-out accuracy and confusion table, the same prediction for all 12 clips; logits within
  0.06 (of about 3 to 8), probabilities within 0.017.
- What cannot match bit for bit: the GPU computes in float32 in a different order than PyTorch, so over
  150 steps the weights drift apart slightly; predictions agree, the last digits do not.

## Timing

On a laptop with WebGPU, a check run plus a final run on 12 clips took 94 s. With full batches of 32
clips expect a few minutes per run.
