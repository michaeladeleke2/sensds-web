"""
Dev-time oracle for the web port of the team's Doppler SSL package
(reference/doppler_ssl_package, radar_gesture 1.0.0). Not part of the web app.

Runs the package's own code on synthetic radar clips (the integer-only frames
of make_viz_fixtures.py / tests/synthetic.js) and saves what the JavaScript
port must reproduce:
  - preprocessing: Doppler profile, regridded profile, area-resized image,
    model input, for the current (0.3 ms) and previous (0.2 ms) chirp speeds,
  - the pretrained encoder (assets/models/doppler_ssl_encoder) in eval mode:
    features and cosine-head logits,
  - augment() on a known input, with the random draws it made,
  - the package's _train() for 3 steps on 4 clips (augmentation switched off
    so both sides see the same batches), the batch indices its generator drew,
    and the parameters and batch-norm statistics after it.

    python3 reference/python/make_ssl_fixtures.py
"""
import sys
sys.dont_write_bytecode = True

import json
import pathlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference" / "doppler_ssl_package"))
sys.path.insert(0, str(ROOT / "reference" / "python"))

import radar_gesture                                    # noqa: E402
from radar_gesture import preprocess as P               # noqa: E402
from radar_gesture import train as T                    # noqa: E402
from radar_gesture.model import load_encoder           # noqa: E402
from make_viz_fixtures import synthetic_raw, sdk_scale  # noqa: E402
from make_analysis_fixtures import synthetic_raw_variant  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "ssl"
ENCODER = ROOT / "assets" / "models" / "doppler_ssl_encoder"
SPEEDS = {"current": 4.112380411522634, "previous": 6.168570617283951}


def f32(path, a):
    np.ascontiguousarray(a, dtype=np.float32).tofile(OUT / path)


def f64(path, a):
    np.ascontiguousarray(a, dtype=np.float64).tofile(OUT / path)


def clip(n_frames):
    """(F, 1, 128, 256) raw cube, antenna 0 only, from synthetic_raw."""
    return np.stack([sdk_scale(synthetic_raw(f))[None] for f in range(n_frames)])


def variant_clip(variant, n_frames=20):
    return np.stack([sdk_scale(synthetic_raw_variant(f, 0, variant))[None] for f in range(n_frames)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    meta = {"version": radar_gesture.__version__, "speeds": SPEEDS, "cases": []}

    # ── preprocessing ──
    for n in (20, 52):
        raw = clip(n)
        prof = P.raw_to_profile(raw, 0)
        f64(f"profile_{n}.f64", prof)
        for name, ms in SPEEDS.items():
            reg = P.regrid(prof, ms)
            img = P.clip_to_image(raw, "raw", ms, 0)
            f64(f"regrid_{n}_{name}.f64", reg)
            f32(f"image_{n}_{name}.f32", img)
            meta["cases"].append({"frames": n, "speed": name})

    # ── encoder (eval mode) ──
    enc = load_encoder(ENCODER)
    imgs = np.stack([P.clip_to_image(clip(n), "raw", SPEEDS["current"], 0) for n in (20, 52)])
    with torch.no_grad():
        feats = enc.features(torch.from_numpy(imgs)).numpy()
    f32("features.f32", feats)
    enc.set_classes(["idle", "push", "swipe_left"])
    with torch.no_grad():
        torch.manual_seed(3)
        enc.head.w.copy_(torch.randn(3, 512))
        logits = enc(torch.from_numpy(imgs)).numpy()
    f32("head_w.f32", enc.head.w.detach().numpy())
    f32("logits.f32", logits)

    # ── augment ──
    x = torch.from_numpy(np.stack([P.clip_to_image(variant_clip(v), "raw", SPEEDS["current"], 0) for v in range(3)]))
    torch.manual_seed(7)
    y = T.augment(x.clone())
    torch.manual_seed(7)                                 # the same draws, in augment()'s order
    B = x.shape[0]
    s = torch.randint(-12, 13, (B,))
    draws = {"roll": s.tolist()}
    for dim, maxw, key in ((3, 16, "time"), (2, 12, "velocity")):
        w = torch.randint(0, maxw + 1, (B,))
        st = (torch.rand(B) * (128 - w)).long()
        draws[key] = {"width": w.tolist(), "start": st.tolist()}
    draws["gain"] = torch.empty(B, 1, 1, 1).uniform_(0.8, 1.2).flatten().tolist()
    f32("augment_in.f32", x.numpy())
    f32("augment_out.f32", y.numpy())
    meta["augment_draws"] = draws

    # ── _train: 3 steps on 4 clips, no augmentation ──
    X = torch.from_numpy(np.stack([P.clip_to_image(variant_clip(v), "raw", SPEEDS["current"], 0) for v in range(4)]))
    labels = np.array([0, 1, 2, 0])
    ds = radar_gesture.Dataset(X, labels, ["idle", "push", "swipe_left"])
    model = load_encoder(ENCODER)
    model.set_classes(ds.class_names)
    T.augment = lambda t: t
    steps, seed = 3, 0
    g = torch.Generator().manual_seed(seed)
    meta["train"] = {"steps": steps, "total_steps": 150, "seed": seed, "labels": labels.tolist(),
                     "batches": [torch.randint(0, 4, (4,), generator=g).tolist() for _ in range(steps)]}
    # The schedule runs over `steps`; fixtures use 150 like the real recipe, so
    # the learning rates are the first three of a 150-step run.
    sched_cls = torch.optim.lr_scheduler.CosineAnnealingLR
    torch.optim.lr_scheduler.CosineAnnealingLR = lambda opt, _t: sched_cls(opt, 150)
    trained = T._train(model, ds, steps=steps, lr=3e-4, head_lr=1e-3, batch=32, weight_decay=0.05,
                       label_smoothing=0.1, seed=seed, verbose=False)
    torch.optim.lr_scheduler.CosineAnnealingLR = sched_cls
    f32("train_in.f32", X.numpy())
    sd = trained.state_dict()
    keys = ["head.w", "net.conv1.weight", "net.bn1.weight", "net.bn1.bias", "net.bn1.running_mean", "net.bn1.running_var",
            "net.layer4.1.bn2.running_var", "net.layer4.1.bn2.weight", "net.layer1.0.conv1.weight",
            "net.layer2.0.downsample.0.weight"]
    for k in keys:
        f32(f"trained_{k}.f32", sd[k].numpy())
    meta["train"]["keys"] = keys
    meta["train"]["num_batches_tracked"] = int(sd["net.bn1.num_batches_tracked"])
    with torch.no_grad():
        meta["train"]["eval_logits"] = trained(X).tolist()

    # ── predict_clip with the starter model (assets/models/ssl_starter, one part) ──
    import shutil, tempfile
    from radar_gesture import load_model, predict_clip
    tmp = pathlib.Path(tempfile.mkdtemp())
    starter = ROOT / "assets" / "models" / "ssl_starter"
    for f in ("config.json", "preprocessor_config.json"):
        shutil.copy(starter / f, tmp / f)
    shutil.copy(starter / "model.safetensors.part00", tmp / "model.safetensors")
    sm = load_model(tmp)
    meta["starter_predict"] = []
    for n, ms in ((20, SPEEDS["current"]), (52, SPEEDS["previous"])):
        _, _, probs = predict_clip(sm, clip(n), input="raw", max_speed=ms, return_probs=True)
        meta["starter_predict"].append({"frames": n, "max_speed": ms, "probs": probs})

    (OUT / "meta.json").write_text(json.dumps(meta))
    print("wrote", OUT, "features", feats.shape, "logits", logits.round(3).tolist())


if __name__ == "__main__":
    main()
