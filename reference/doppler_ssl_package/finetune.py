#!/usr/bin/env python
"""Fine-tune the pretrained encoder on a prepared Dataset and save a ready-to-use model folder.

    python finetune.py --cache cache/train.npz --out models/my_gestures --device cuda:0
    python finetune.py --cache cache/train.npz --out models/my_gestures --holdout 0.2         # check on 20% first
    python finetune.py --cache cache/train.npz --out models/my_gestures --holdout-match _E/   # hold out files containing "_E/"
    python finetune.py --cache cache/train.npz --val cache/val.npz --out models/my_gestures
"""
import argparse
import json

from radar_gesture import finetune

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--cache", required=True, help=".npz from prepare_data.py")
ap.add_argument("--out", required=True, help="output model folder")
ap.add_argument("--encoder", default="encoder", help="pretrained encoder folder")
ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, cuda:1, ...")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=3e-4, help="backbone learning rate")
ap.add_argument("--head-lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
g = ap.add_mutually_exclusive_group()
g.add_argument("--val", default=None, help="separate validation .npz")
g.add_argument("--holdout", type=float, default=None, help="fraction of clips per class held out for the check")
g.add_argument("--holdout-match", default=None, help="hold out clips whose file path contains this text")
ap.add_argument("--no-refit", action="store_true", help="keep the check model instead of retraining on all clips")
a = ap.parse_args()
holdout = a.holdout if a.holdout is not None else ((lambda f: a.holdout_match in f) if a.holdout_match else None)
model, report = finetune(a.cache, encoder=a.encoder, steps=a.steps, lr=a.lr, head_lr=a.head_lr, batch=a.batch,
                         device=a.device, seed=a.seed, val=a.val, holdout=holdout, refit=not a.no_refit, out=a.out)
if "heldout" in report:
    print(json.dumps({k: report["heldout"][k] for k in ("acc", "n", "per_class")}, indent=2))
