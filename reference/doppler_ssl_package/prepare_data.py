#!/usr/bin/env python
"""Folder of clips (one sub-folder per gesture) -> cached Dataset (.npz) for finetune.py.

    python prepare_data.py --data data/ --out cache/train.npz --input raw --max-speed 4.112
    python prepare_data.py --data rdm_data/ --out cache/train.npz --input rdm --rdm-scale db
"""
import argparse

from radar_gesture import prepare_dataset

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder with one sub-folder per gesture")
ap.add_argument("--out", required=True, help="output .npz")
ap.add_argument("--input", default="auto", choices=["auto", "raw", "rdm"], help="auto: 4-D = raw, 3-D = RDM")
ap.add_argument("--max-speed", type=float, default=4.112, help="radar max unambiguous speed, m/s")
ap.add_argument("--antenna", type=int, default=0, help="receiver for raw input (model trained on rx0)")
ap.add_argument("--rdm-scale", default="db", choices=["db", "power", "magnitude", "complex"])
ap.add_argument("--classes", default=None, help="comma-separated sub-folders to use, in label order")
ap.add_argument("--pattern", default="*.npy", help="file pattern searched recursively in each class folder")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
prepare_dataset(a.data, input=a.input, max_speed=a.max_speed, antenna=a.antenna, rdm_scale=a.rdm_scale,
                classes=a.classes.split(",") if a.classes else None, pattern=a.pattern, workers=a.workers, out=a.out)
