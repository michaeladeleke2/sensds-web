#!/usr/bin/env python
"""Score a fine-tuned model folder on a prepared Dataset (.npz).

    python evaluate.py --model models/my_gestures --cache cache/test.npz
"""
import argparse
import json

from radar_gesture import Dataset, evaluate, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
r = evaluate(load_model(a.model, a.device), Dataset.load(a.cache))
print(f"accuracy {r['acc']:.3f} on {r['n']} clips")
print(json.dumps(r["per_class"], indent=2))
print("confusion (rows = true, columns = predicted):", r["class_names"])
for name, row in zip(r["class_names"], r["confusion"]):
    print(f"  {name:>16s}", row)
