#!/usr/bin/env python
"""Load a fine-tuned model folder and predict, the same way as the SensDS reference example.

    python load_model_example.py --model models/my_gestures --clip some_clip.npy            # raw or RDM, auto
    python load_model_example.py --model models/my_gestures --clip some_clip.npy --stream   # frame-by-frame demo
"""
import argparse
import time

import numpy as np

from radar_gesture import StreamingPredictor, load_model, predict_clip

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--clip", required=True, help=".npy: raw (F, RX, chirps, samples) or RDM (F, range, Doppler)")
ap.add_argument("--input", default="auto", choices=["auto", "raw", "rdm"])
ap.add_argument("--device", default="cpu")
ap.add_argument("--stream", action="store_true", help="feed the clip frame by frame through StreamingPredictor")
ap.add_argument("--frame-rate", type=float, default=26.0)
a = ap.parse_args()

model = load_model(a.model, a.device)
clip = np.load(a.clip)
print("classes:", model.class_names)

t = time.perf_counter()
label, conf, probs = predict_clip(model, clip, input=a.input, return_probs=True)
print(f"predict_clip: {label} ({conf:.2f}) in {1e3 * (time.perf_counter() - t):.0f} ms")
print("  " + ", ".join(f"{k} {v:.2f}" for k, v in probs.items()))

if a.stream:
    kind = a.input if a.input != "auto" else ("raw" if clip.ndim == 4 else "rdm")
    sp = StreamingPredictor(model, input=kind, frame_rate=a.frame_rate, hop=1)
    for i, frame in enumerate(clip):
        r = sp.push(frame)
        if r:
            print(f"frame {i}: {r['label']} ({r['confidence']:.2f})")
