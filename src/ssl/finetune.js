// Fine-tuning of the team's Doppler SSL package (radar_gesture 1.0.0,
// reference/doppler_ssl_package/radar_gesture/train.py), ported line for line:
//   1. cosine head initialised to the class means of the frozen encoder's
//      normalised features (eval mode),
//   2. the whole network trained with AdamW (backbone lr 3e-4, head lr 1e-3,
//      weight decay 0.05 on both), a cosine schedule over the steps, batches
//      of 32 clips drawn at random (with replacement) by a generator seeded
//      with `seed`, augmentation (time roll +/-12 columns, one time band and
//      one velocity band masked, gain 0.8-1.2) from torch.manual_seed(seed),
//      cross-entropy with label smoothing 0.1, 150 steps,
//   3. optionally a check first (holdout: train on the rest, score the held-out
//      clips), then the final model trained on all clips (refit).
// The random draws are PyTorch's CPU generator (torch_random.js) and numpy's
// default_rng (holdout fractions), so a run draws the same batches,
// augmentations and held-out clips as the package on a CPU. The arithmetic is
// float32 on the GPU, so the trained weights agree with PyTorch's to float32
// rounding, not bit for bit.
// tf is passed in, so this runs in a Web Worker and in Node tests.

import { TorchGenerator } from './torch_random.js';
import { defaultRng } from '../train/numpy_random.js';
import { loadNetwork, disposeNetwork, features, logits, headLogits, applyBnUpdates, stateDict, BACKBONE_PARAMS, HEAD_SCALE } from './resnet.js';
import { writeSafetensors } from '../io/safetensors.js';
import { parseKeepNumbers, dumps, float, int } from '../io/pyjson.js';

export const RECIPE = Object.freeze({ steps: 150, lr: 3e-4, head_lr: 1e-3, batch: 32, weight_decay: 0.05, label_smoothing: 0.1, seed: 0 });
const PIX = 128 * 128, BETA1 = 0.9, BETA2 = 0.999, EPS = 1e-8;

// augment() on a batch (B x 128 x 128, row-major: velocity rows, time
// columns), with torch's draws in augment()'s order
export function augment(x, B, gen) {
  const H = 128, W = 128;
  const roll = gen.randint(-12, 13, B);
  const bands = [];
  for (const [L, maxw] of [[W, 16], [H, 12]]) {                         // one time band, then one velocity band
    const w = gen.randint(0, maxw + 1, B), r = gen.rand(B);
    bands.push({ w, st: w.map((wi, i) => Math.trunc(Math.fround(r[i] * (L - wi)))) });
  }
  const gain = gen.uniform(B, 0.8, 1.2);
  const out = new Float32Array(B * PIX);
  for (let b = 0; b < B; b++) {
    const s = roll[b], t = bands[0], v = bands[1];
    for (let h = 0; h < H; h++) {
      const vMasked = h >= v.st[b] && h < v.st[b] + v.w[b];
      for (let j = 0; j < W; j++) {
        const src = (((j - s) % W) + W) % W;                              // (arange(W) - s) % W
        const masked = vMasked || (j >= t.st[b] && j < t.st[b] + t.w[b]);
        out[b * PIX + h * W + j] = masked ? 0 : Math.fround(x[b * PIX + h * W + src] * gain[b]);
      }
    }
  }
  return { out, draws: { roll, time: { width: bands[0].w, start: bands[0].st }, velocity: { width: bands[1].w, start: bands[1].st }, gain: [...gain] } };
}

// CosineAnnealingLR (eta_min 0), stepped once per optimiser step, in its
// recursive form: the learning rate used at each step
export function cosineSchedule(base, steps) {
  const lrs = [base];
  for (let k = 1; k < steps; k++) lrs.push((1 + Math.cos(Math.PI * k / steps)) / (1 + Math.cos(Math.PI * (k - 1) / steps)) * lrs[k - 1]);
  return lrs;
}

const gather = (X, idx) => { const out = new Float32Array(idx.length * PIX); idx.forEach((i, k) => out.set(X.subarray(i * PIX, (i + 1) * PIX), k * PIX)); return out; };
const nhwc = (tf, data, B) => tf.tensor4d(data, [B, 128, 128, 1]);

// _features in eval mode, batches of 256
async function allFeatures(tf, net, X, n) {
  const out = new Float32Array(n * 512);
  for (let i = 0; i < n; i += 256) {
    const b = Math.min(256, n - i);
    const f = tf.tidy(() => features(tf, net, nhwc(tf, X.subarray(i * PIX, (i + b) * PIX), b)));
    out.set(await f.data(), i * 512);
    f.dispose();
  }
  return out;
}

// predict_logits in eval mode
export async function predictLogits(tf, net, X, n) {
  const k = net.classes.length, out = new Float32Array(n * k);
  for (let i = 0; i < n; i += 256) {
    const b = Math.min(256, n - i);
    const l = tf.tidy(() => logits(tf, net, nhwc(tf, X.subarray(i * PIX, (i + b) * PIX), b)));
    out.set(await l.data(), i * k);
    l.dispose();
  }
  return out;
}

// torch.optim.AdamW (single-tensor form), one parameter group per lr
class AdamW {
  constructor(tf, groups, weightDecay) {
    Object.assign(this, { tf, groups, weightDecay, t: 0 });
    this.m = new Map(); this.v = new Map();
    for (const g of groups) for (const [name, p] of g.params) { this.m.set(name, tf.variable(tf.zerosLike(p), false)); this.v.set(name, tf.variable(tf.zerosLike(p), false)); }
  }
  step(grads, lrs) {
    const { tf } = this;
    this.t += 1;
    const bc1 = 1 - BETA1 ** this.t, bc2Sqrt = Math.sqrt(1 - BETA2 ** this.t);
    this.groups.forEach((g, gi) => {
      const lr = lrs[gi], stepSize = lr / bc1;
      tf.tidy(() => {
        for (const [name, p] of g.params) {
          const grad = grads[name], m = this.m.get(name), v = this.v.get(name);
          const decayed = tf.mul(p, 1 - lr * this.weightDecay);                        // param.mul_(1 - lr * wd)
          m.assign(tf.add(m, tf.mul(tf.sub(grad, m), 1 - BETA1)));                     // exp_avg.lerp_(grad, 1 - beta1)
          v.assign(tf.add(tf.mul(v, BETA2), tf.mul(tf.square(grad), 1 - BETA2)));      // mul_(beta2).addcmul_(grad, grad, 1 - beta2)
          const denom = tf.add(tf.div(tf.sqrt(v), bc2Sqrt), EPS);
          p.assign(tf.sub(decayed, tf.mul(tf.div(m, denom), stepSize)));               // addcdiv_(exp_avg, denom, -step_size)
        }
      });
    });
  }
  dispose() { for (const t of [...this.m.values(), ...this.v.values()]) t.dispose(); }
}

// F.cross_entropy(logits, y, label_smoothing=eps), mean over the batch
function smoothedCrossEntropy(tf, lg, y, eps) {
  const k = lg.shape[1], logp = tf.logSoftmax(lg);
  const nll = tf.neg(tf.sum(tf.mul(logp, tf.oneHot(tf.tensor1d(y, 'int32'), k)), 1));
  const smooth = tf.neg(tf.sum(logp, 1));
  return tf.mean(tf.add(tf.mul(nll, 1 - eps), tf.mul(smooth, eps / k)));
}

// _train: X (Float32Array n x 128 x 128), y (labels). Returns the network.
// onStep({ step, steps, loss }) after each logged step; shouldStop() between steps.
// Tests only: augmentOff (the fixtures run the package with augment() as the
// identity), scheduleSteps (a 150-step schedule over a shorter run).
export async function trainNetwork(tf, net, X, y, hp, { onStep = () => {}, shouldStop = () => false, batchesOut = null, augmentOff = false, scheduleSteps = hp.steps } = {}) {
  const n = y.length, k = net.classes.length;
  const gBatch = new TorchGenerator(hp.seed), gAug = new TorchGenerator(hp.seed);   // Generator().manual_seed, torch.manual_seed
  // prototype init of the head: class means of the normalised eval features
  const f = await allFeatures(tf, net, X, n);
  const w = new Float32Array(k * 512);
  for (let c = 0; c < k; c++) {
    const rows = [];
    for (let i = 0; i < n; i++) if (y[i] === c) rows.push(i);
    if (!rows.length) continue;
    const t = tf.tidy(() => {
      const fc = tf.tensor2d(gather512(f, rows), [rows.length, 512]);
      return tf.mean(tf.div(fc, tf.maximum(tf.norm(fc, 2, 1, true), 1e-12)), 0);
    });
    w.set(await t.data(), c * 512); t.dispose();
  }
  const head = net.vars.get('head.w');
  tf.tidy(() => head.assign(tf.tensor2d(w, [k, 512])));
  const groups = [
    { params: BACKBONE_PARAMS.map(nm => [nm, net.vars.get(nm)]) },
    { params: [['head.w', head]] },
  ];
  const opt = new AdamW(tf, groups, hp.weight_decay);
  const lrs = [cosineSchedule(hp.lr, scheduleSteps), cosineSchedule(hp.head_lr, scheduleSteps)];
  const varList = groups.flatMap(g => g.params.map(([, p]) => p));
  const nameOf = new Map(groups.flatMap(g => g.params.map(([nm, p]) => [p.name, nm])));
  try {
    for (let step = 0; step < hp.steps; step++) {
      if (shouldStop()) return { stopped: true };
      const bs = Math.min(hp.batch, n);
      const b = gBatch.randint(0, n, bs);
      if (batchesOut) batchesOut.push(b);
      const out = augmentOff ? gather(X, b) : augment(gather(X, b), bs, gAug).out;
      const yb = b.map(i => y[i]);
      const updates = [];
      const x = nhwc(tf, out, bs);
      const { value, grads } = tf.variableGrads(() => smoothedCrossEntropy(tf, logits(tf, net, x, true, updates), yb, hp.label_smoothing), varList);
      const named = Object.fromEntries(Object.entries(grads).map(([vn, g]) => [nameOf.get(vn), g]));
      opt.step(named, [lrs[0][step], lrs[1][step]]);
      applyBnUpdates(tf, net, updates);
      const loss = (await value.data())[0];
      tf.dispose([x, value, ...Object.values(grads)]);
      onStep({ step: step + 1, steps: hp.steps, loss });
      await new Promise(r => setTimeout(r, 0));
    }
  } finally { opt.dispose(); }
  return { stopped: false };
}
const gather512 = (f, rows) => { const out = new Float32Array(rows.length * 512); rows.forEach((r, i) => out.set(f.subarray(r * 512, (r + 1) * 512), i * 512)); return out; };

// evaluate(): accuracy, per-class accuracy, confusion (rows true, columns predicted)
export async function evaluate(tf, net, X, y, classNames) {
  const names = net.classes, remap = classNames.map(nm => names.indexOf(nm));
  const yy = y.map(c => remap[c]);
  const lg = await predictLogits(tf, net, X, y.length), k = names.length;
  const pred = yy.map((_, i) => { let best = 0; for (let c = 1; c < k; c++) if (lg[i * k + c] > lg[i * k + best]) best = c; return best; });
  const conf = names.map(() => names.map(() => 0));
  let ok = 0, n = 0;
  const perOk = new Array(k).fill(0), perN = new Array(k).fill(0);
  yy.forEach((t, i) => { if (t < 0) return; conf[t][pred[i]]++; n++; perN[t]++; if (pred[i] === t) { ok++; perOk[t]++; } });
  const perClass = {};
  names.forEach((nm, c) => { if (perN[c]) perClass[nm] = perOk[c] / perN[c]; });
  return { acc: n ? ok / n : NaN, n, per_class: perClass, confusion: conf, class_names: [...names] };
}

// split_holdout: a fraction (stratified per class, numpy default_rng(seed)),
// or a boolean mask
export function splitHoldout(y, holdout, seed) {
  if (typeof holdout === 'number') {
    const rng = defaultRng(seed), mask = new Array(y.length).fill(false);
    for (const c of [...new Set(y)].sort((a, b) => a - b)) {
      const idx = y.flatMap((v, i) => (v === c ? [i] : []));
      const n = Math.max(1, roundHalfEven(holdout * idx.length));
      for (const i of rng.choice(idx, n)) mask[i] = true;
    }
    return mask;
  }
  return [...holdout];
}
const roundHalfEven = x => { const f = Math.floor(x), d = x - f; return d > 0.5 || (d === 0.5 && f % 2 === 1) ? f + 1 : f; };

// finetune(): dataset { X, y, classNames, prep }, encoder { tensors, configText,
// preprocessorText, path }, holdout (fraction, mask or null), refit.
// Returns { files (the package's model folder), report }.
export async function finetune(tf, dataset, encoder, { holdout = null, refit = true, hp = RECIPE, device = 'cpu', log = () => {}, onStep = () => {}, shouldStop = () => false } = {}) {
  const { X, y, classNames } = dataset;
  const report = { n_clips: y.length, clips_per_class: Object.fromEntries(classNames.map((nm, c) => [nm, y.filter(v => v === c).length])), device,
    hyperparameters: { steps: hp.steps, lr: hp.lr, head_lr: hp.head_lr, batch: hp.batch, weight_decay: hp.weight_decay, label_smoothing: hp.label_smoothing, seed: hp.seed } };
  const fresh = () => loadNetwork(tf, encoder.tensors, classNames);
  const subset = mask => { const idx = mask.flatMap((m, i) => (m ? [i] : [])); return { X: gather(X, idx), y: idx.map(i => y[i]) }; };
  let model = null;
  if (holdout !== null) {
    const mask = splitHoldout(y, holdout, hp.seed), held = mask.filter(Boolean).length;
    if (!held || held === mask.length) throw new Error(`holdout selects ${held} of ${mask.length} clips; need some on each side`);
    const tr = subset(mask.map(m => !m)), va = subset(mask);
    log(`check run: train ${tr.y.length} clips, held out ${va.y.length}`);
    const m = fresh();
    const r = await trainNetwork(tf, m, tr.X, tr.y, hp, { onStep: s => onStep({ ...s, run: 'check' }), shouldStop });
    if (r.stopped) { disposeNetwork(m); return { stopped: true }; }
    report.heldout = await evaluate(tf, m, va.X, va.y, classNames);
    report.heldout.n_train = tr.y.length;
    const h = report.heldout;
    log(`held-out accuracy ${h.acc.toFixed(3)} on ${h.n} clips; per class ${Object.entries(h.per_class).map(([kk, v]) => `${kk} ${v.toFixed(2)}`).join(', ')}`);
    if (!refit) model = m;
    else { disposeNetwork(m); log(`final run on all ${y.length} clips`); }
  } else log(`training on ${y.length} clips`);
  if (!model) {
    model = fresh();
    const r = await trainNetwork(tf, model, X, y, hp, { onStep: s => onStep({ ...s, run: 'final' }), shouldStop });
    if (r.stopped) { disposeNetwork(model); return { stopped: true }; }
  }
  const files = await modelFiles(tf, model, encoder, dataset.prep, report);
  disposeNetwork(model);
  return { files, report, stopped: false };
}

// save_model: model.safetensors, config.json, preprocessor_config.json as
// the package writes them (json.dumps(indent=2), keys in its order)
async function modelFiles(tf, net, encoder, prep, report) {
  const pyNum = v => (Number.isInteger(v) ? int(v) : float(v));
  const fl = v => float(v);
  const rep = {
    n_clips: int(report.n_clips), clips_per_class: Object.fromEntries(Object.entries(report.clips_per_class).map(([kk, v]) => [kk, int(v)])), device: report.device,
    hyperparameters: { steps: int(report.hyperparameters.steps), lr: fl(report.hyperparameters.lr), head_lr: fl(report.hyperparameters.head_lr), batch: int(report.hyperparameters.batch),
      weight_decay: fl(report.hyperparameters.weight_decay), label_smoothing: fl(report.hyperparameters.label_smoothing), seed: int(report.hyperparameters.seed) },
  };
  if (report.heldout) {
    const h = report.heldout;
    rep.heldout = { acc: fl(h.acc), n: int(h.n), per_class: Object.fromEntries(Object.entries(h.per_class).map(([kk, v]) => [kk, fl(v)])),
      confusion: h.confusion.map(r => r.map(int)), class_names: h.class_names, n_train: int(h.n_train) };
  }
  const cfg = parseKeepNumbers(encoder.configText);
  Object.assign(cfg, { source_encoder: encoder.path, finetune: rep });
  Object.assign(cfg, {
    architectures: ['GestureModel'], backbone: 'resnet18', num_channels: int(1), image_size: [int(128), int(128)], head: 'cosine', head_scale: float(HEAD_SCALE),
    id2label: Object.fromEntries(net.classes.map((nm, i) => [String(i), nm])), label2id: Object.fromEntries(net.classes.map((nm, i) => [nm, int(i)])),
  });
  const pre = parseKeepNumbers(encoder.preprocessorText);
  Object.assign(pre, { max_speed: pyNum(prep.max_speed), antenna: int(prep.antenna), rdm_scale: prep.rdm_scale });
  pre.training_input = prep.input ?? 'unknown';
  return {
    'model.safetensors': writeSafetensors(await stateDict(tf, net)),
    'config.json': dumps(cfg, { sortKeys: false }),
    'preprocessor_config.json': dumps(pre, { sortKeys: false }),
  };
}

export { headLogits };
