// The web port of the team's Doppler SSL package (src/ssl/) against the
// package itself (reference/python/make_ssl_fixtures.py runs radar_gesture
// 1.0.0 on the same synthetic clips).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as tf from '@tensorflow/tfjs';

import { syntheticRaw, sdkScale, syntheticRawVariant } from './synthetic.js';
import { frameProfile, regridProfile, clipToImage } from '../src/ssl/preprocess.js';

const FIX = new URL('./fixtures/ssl/', import.meta.url);
const meta = JSON.parse(readFileSync(new URL('meta.json', FIX)));
const buf = name => { const b = readFileSync(new URL(name, FIX)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const f32 = name => new Float32Array(buf(name));
const f64 = name => new Float64Array(buf(name));
const clip = n => Array.from({ length: n }, (_, f) => sdkScale(syntheticRaw(f)));
const relMax = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]) / Math.max(Math.abs(b[i]), 1e-300)); return m; };
const absMax = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

await tf.setBackend('cpu');

test('SSL preprocessing: Doppler profile, regrid and model input match radar_gesture', () => {
  for (const n of [20, 52]) {
    const frames = clip(n);
    const prof = frames.map(f => frameProfile(f, 128, 256));
    const refProf = f64(`profile_${n}.f64`);
    const flat = new Float64Array(n * 512);
    prof.forEach((p, i) => flat.set(p, i * 512));
    assert.ok(relMax(flat, refProf) < 1e-9, `profile ${n}: ${relMax(flat, refProf)}`);
    for (const [name, ms] of Object.entries(meta.speeds)) {
      const reg = new Float64Array(n * 512);
      prof.forEach((p, i) => reg.set(regridProfile(p, ms), i * 512));
      const refReg = f64(`regrid_${n}_${name}.f64`);
      assert.ok(relMax(reg.map((v, i) => (refReg[i] === 0 ? v + 1e-300 : v)), refReg.map(v => v || 1e-300)) < 1e-9, `regrid ${n} ${name}`);
      const img = clipToImage(frames, 128, 256, ms), ref = f32(`image_${n}_${name}.f32`);
      assert.equal(img.length, 128 * 128);
      // bit for bit what the package gives
      assert.equal(absMax(img, ref), 0, `image ${n} ${name}`);
    }
  }
});

// ── the network ──
import { readSafetensors } from '../src/io/safetensors.js';
import { loadNetwork, features, logits, disposeNetwork } from '../src/ssl/resnet.js';

const ENCODER = new URL('../assets/models/doppler_ssl_encoder/', import.meta.url);
const encoderTensors = () => { const b = readFileSync(new URL('model.safetensors', ENCODER)); return readSafetensors(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).tensors; };
const imagesNhwc = names => tf.tensor4d(Float32Array.from(names.flatMap(n => [...f32(n)])), [names.length, 128, 128, 1]);

test('SSL encoder: ResNet-18 features and cosine-head logits match radar_gesture (eval mode)', async () => {
  const net = loadNetwork(tf, encoderTensors(), ['idle', 'push', 'swipe_left']);
  const x = imagesNhwc(['image_20_current.f32', 'image_52_current.f32']);
  const feats = await features(tf, net, x).data();
  const ref = f32('features.f32');
  const scale = ref.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  assert.ok(absMax(feats, ref) / scale < 1e-5, `features: max diff ${absMax(feats, ref)} (scale ${scale})`);
  net.vars.get('head.w').assign(tf.tensor(f32('head_w.f32'), [3, 512]));
  const lg = await logits(tf, net, x).data();
  assert.ok(absMax(lg, f32('logits.f32')) < 1e-5, `logits: ${absMax(lg, f32('logits.f32'))}`);
  x.dispose(); disposeNetwork(net);
});

// ── fine-tuning ──
import { augment, trainNetwork, cosineSchedule, RECIPE } from '../src/ssl/finetune.js';
import { TorchGenerator } from '../src/ssl/torch_random.js';

test('SSL augment: the same draws and the same output as radar_gesture.train.augment', () => {
  const x = f32('augment_in.f32');
  const { out, draws } = augment(x, 3, new TorchGenerator(7));
  const d = meta.augment_draws;
  assert.deepEqual(draws.roll, d.roll);
  assert.deepEqual(draws.time, d.time);
  assert.deepEqual(draws.velocity, d.velocity);
  draws.gain.forEach((g, i) => assert.equal(Math.fround(g), Math.fround(d.gain[i])));
  assert.equal(absMax(out, f32('augment_out.f32')), 0);
});

test('SSL learning rates: CosineAnnealingLR over 150 steps', () => {
  const lrs = cosineSchedule(RECIPE.lr, RECIPE.steps);
  assert.equal(lrs.length, 150);
  assert.equal(lrs[0], 3e-4);
  for (const k of [1, 37, 75, 149]) assert.ok(Math.abs(lrs[k] - 3e-4 * (1 + Math.cos(Math.PI * k / 150)) / 2) < 1e-15, `step ${k}`);
});

// About 10 minutes on the CPU backend (the ResNet's backward pass), so it runs
// on request: SSL_TRAIN_TEST=1 npm test
test('SSL _train: 3 steps on 4 clips give the parameters and batch-norm statistics PyTorch gives',
  { skip: !process.env.SSL_TRAIN_TEST && 'slow; set SSL_TRAIN_TEST=1 to run it' }, async () => {
  const t = meta.train;
  const net = loadNetwork(tf, encoderTensors(), ['idle', 'push', 'swipe_left']);
  const batches = [];
  await trainNetwork(tf, net, f32('train_in.f32'), t.labels, { ...RECIPE, steps: t.steps, seed: t.seed },
    { augmentOff: true, scheduleSteps: t.total_steps, batchesOut: batches });
  assert.deepEqual(batches, t.batches);                       // the generator's draws
  const { stateDict } = await import('../src/ssl/resnet.js');
  const sd = await stateDict(tf, net);
  assert.equal(Number(sd.get('net.bn1.num_batches_tracked').data[0]), t.num_batches_tracked);
  for (const k of t.keys) {
    const ref = f32(`trained_${k}.f32`), got = sd.get(k).data;
    const scale = ref.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    // three AdamW steps of at most lr (3e-4 / 1e-3) each: float32 differences
    // between the two implementations stay far below one step
    assert.ok(absMax(got, ref) < 2e-5 * Math.max(1, scale), `${k}: max diff ${absMax(got, ref)} (scale ${scale})`);
  }
  disposeNetwork(net);
});

// ── prediction (Test tab) with the starter model ──
import { loadModel, predictSsl, disposeModel } from '../src/test/inference.js';

test('SSL predict_clip: the starter model gives the probabilities the package gives', async () => {
  const dir = new URL('../assets/models/ssl_starter/', import.meta.url);
  const b = readFileSync(new URL('model.safetensors.part00', dir));
  const model = loadModel(tf, { configText: readFileSync(new URL('config.json', dir), 'utf8'), preprocessorText: readFileSync(new URL('preprocessor_config.json', dir), 'utf8'),
    weights: b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) });
  assert.equal(model.kind, 'ssl');
  assert.deepEqual(model.classes, ['idle', 'push', 'swipe_left']);
  for (const c of meta.starter_predict) {
    const chirpS = 0.0003 * 4.112380411522634 / c.max_speed;
    const { probs, image } = await predictSsl(tf, model, clip(c.frames), 128, 256, c.frames, chirpS);
    for (const k of model.classes) assert.ok(Math.abs(probs[k] - c.probs[k]) < 1e-5, `${c.frames} frames ${k}: ${probs[k]} vs ${c.probs[k]}`);
    assert.equal(image.rgb.length, 128 * 128 * 3);
  }
  disposeModel(model);
});
