# Test a trained model (Test tab)

The Test tab works like the SensDSv2 desktop Test tab: the same three modes, the
same timings, thresholds and messages, and the same input to the model (the
training image of the last 3 seconds of radar, as the Collect tab saves it).
Chrome or Edge on a computer, with the radar connected.

## Steps

1. Open the site, click **Connect Radar**, then the **Test** tab.
2. The **starter model** loads by itself: a three-gesture model (idle, push, swipe left) that
   comes with SensDS, so students can play before training their own. It uses the Train tab's
   backbone: the team's Doppler SSL encoder fine-tuned with its recipe.
   The first time it downloads (about 45 MB, progress under the buttons); after that it loads from
   the browser, without internet. **Use Starter Model** loads it again after another model.
   To use your own, click **Load Model** and choose a trained model folder: `models/<students>_vN`
   in your data folder. Two kinds load: the Train tab's models (the team's Doppler SSL package,
   `GestureModel`, from the web or the desktop, and the starter model), and Vision Transformer models
   (trained before the change; their `model` folder also works, if saved as `model.safetensors`).
   A Doppler SSL model is shown the package's own input (`clip_to_image` of the last 52 frames, at the
   speed range of the chirp the radar runs), and predicts as the package's `predict_clip`; the
   **Previous spectrogram** option is hidden for it, since it belongs to the older ViT models' drawing.
3. The classes appear under the model name.
4. Pick a mode:
   - **Try a Gesture**: set the capture duration (the same as the Collect samples, 3 s by default), click
     **Capture & Predict**, do the gesture. The prediction, its confidence and every class's bar
     appear; the robot moves; answer "What gesture did you actually perform?".
   - **RoboSoccer**: set the confidence threshold (0.6), click **Start RoboSoccer**. The robot drives
     on its own; swipe left / right to turn 30°, push for a speed burst. The bar above the bottom
     panels says when to gesture (green), when the model is reading (blue) and when to wait (orange).
   - **Maze Game**: under **Gesture Controls**, choose what each gesture of the model does: Move
     forward, Turn left, Turn right, Turn around or Do nothing. They start as swipe left / right
     turn, push and swipe up move forward, swipe down turns around, idle does nothing; the browser
     remembers changes for that model's set of gestures. Pick a difficulty, set the minimum
     confidence (0.55), click **Start Maze**, and reach the star. Each move starts with a countdown
     (3, 2, 1, shown big over the maze and in the bar); at **GO!** do one gesture: the next 52 frames
     (2 s) are captured, the model reads them, the robot moves, and the next countdown starts.
5. Leaving the Test tab stops a running game.

## What matches the desktop

- Model input: reference spectrogram, 400 x 300 training image, the model's own image processor
  settings, softmax. Changed with the desktop (team feedback): the model sees as many frames as the
  Collect tab records for a sample (52 for "3 s", 2 s of radar at 38.4 ms a frame; 20 at the
  earlier 0.1 s a frame), where both used to take the last 30.
- RoboSoccer: a prediction every 20 ticks (33 ms); 4 s cooldown after a gesture, 3 s after idle or
  low confidence; the frame buffer is cleared after each; a confident result (80%+) is reused for
  2 ticks. Maze (changed with the desktop, team feedback): a 3 s countdown, then the next 52 frames
  from GO!, instead of a check every 45 ticks on whatever the last 3 s held.
- Minimum gap between predictions: 0.3 s with a GPU, 1.5 s on CPU.
- The difficulty buttons read 4×5 / 5×7 / 7×9 but build 3×4 / 4×5 / 5×7 mazes; this is the desktop's
  own behaviour and is kept as it is.

## What differs

- The image is resized with Pillow's bilinear filter, as the training images were. transformers 5
  resizes with torchvision, which can differ by 1/255 on some pixels (and between computers);
  confidences agree to within about 0.002.
- Models saved in the older PyTorch `.bin` format cannot be read in the browser; retrain them.
- The gamification badges of the desktop are not ported yet.

## The starter model

- `assets/models/ssl_starter/` (since 2026-12-01): `Michael_v5`, the team's Doppler SSL encoder
  fine-tuned by the web Train tab with the package's recipe on 142 recordings (idle 45, push 52,
  swipe_left 45). Held-out check: 96.4% (27 of 28; one idle read as swipe left); the package's own
  `finetune()` on the same recordings gives the same held-out clips, score and confusion table. Tried in
  the Maze by the team: accurate. A `GestureModel` folder exactly as the package saves it, weights
  float32 (one part, under GitHub's file size limit), listed with size and checksum in `manifest.json`.
- Its gestures: idle, push, swipe left. The Maze starts as push moves forward, swipe left turns left
  (three lefts make a right), idle does nothing; RoboSoccer turns left on a swipe left and bursts on a push.
- Most of its recordings were made with the earlier 0.2 ms chirp, but their folders did not record it, so
  they were read at the current chirp's ±4.11 m/s; it was kept as it is (it works well in the Maze).
- It keeps its own browser cache (`sensds-starter-model-<id>`), outside the site's offline cache, so a
  new deploy does not download it again. A new starter model has a new id: the browser downloads it
  once and removes the old one.
- Earlier starter models, both Vision Transformers trained on spectrograms drawn the way SensDS drew them
  before the October change note (the **Previous spectrogram** and **Previous radar chirp** options were
  made for them): `three_class/` (idle, push, swipe right, 2026-11-30 to 2026-12-01) and `six_class/`
  (until 2026-11-30). They stay on the site for desktop builds from before the change, which download them.

## Options for the older ViT models

- **Previous spectrogram (older ViT models)**, under the classes: the earlier starter models were trained
  on spectrograms drawn before the October change note, so with it on the model is shown that drawing:
  the previous range bin rule, the previous colour scale (floor -20 dB, or 40 dB below the loudest
  cell), and each column stretched by 1.5 back onto the speed range of the previous 0.2 ms chirp
  (speeds the 0.3 ms chirp cannot see are filled with the column's background level). The radar
  settings and the other tabs do not change. Hidden for Doppler SSL models (the Train tab's and the
  starter model), which always see the package's own input (`src/test/previous_picture.js`; the
  desktop's `core/previous_picture.py` draws the same picture byte for byte).
- **Previous radar chirp (0.2 ms)**, under Previous spectrogram: reprograms the radar with the chirp
  used before the change note (0.2 ms, 2 MHz, high-pass 80 kHz; `src/avian/registers_tr13c_previous.js`,
  re-exported 2026-12-01 with frames of 128 x 0.2 ms). The acquisition restarts between two frames.
  Every tab gets these frames: an orange "Previous chirp 0.2 ms" chip shows at the top (click it to
  switch back), Visualize and Curve Fit show the previous speed range (+/-6.17 m/s), Collect saves the
  chirp in `capture_info.json` and warns before mixing chirps in one folder, and Analysis draws each
  recording with its own chirp's speed range. A Doppler SSL model reads these frames at their own speed
  range too. It is off again after a reload.

## What the model sees

As many frames as a Collect sample of the same duration (52 for "3 s", 2 s of radar at 38.4 ms a
frame, 1.3 s with the previous chirp's 25.6 ms frames). **Try a Gesture** captures that many after the
click; the **Maze** counts down and captures 52 from GO!, so the whole gesture is in the picture;
RoboSoccer reads the last 52.
