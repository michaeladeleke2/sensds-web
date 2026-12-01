// The Test tab's inference path (SensDSv2 ui/test_tab.py InferenceWorker and
// _frames_to_pil, Infineon SDK method):
//   frames -> last 30 (at least 10) -> reference_spectrogram (compute_recorded,
//   antenna 0) -> training_image (the reference drawing, 400 x 300) ->
//   the model's image processor -> ViTForImageClassification -> softmax.
//
// The image processor is the one in the model folder's preprocessor_config.json
// (ViTImageProcessor): resize with Pillow BILINEAR (resample 2), rescale
// (x * rescale_factor), normalise ((x - mean) / std), in float32 as
// transformers does. transformers 5 resizes with torchvision instead, which can
// differ from Pillow by 1/255 on some pixels (and between machines); Pillow is
// what the training images went through.

import { computeRecorded } from '../dsp/recorded.js';
import { trainingImage } from '../collect/training_image.js';
import { resizeBilinear } from '../io/resize.js';
import { readSafetensors } from '../io/safetensors.js';
import { configFromHf, loadParams, forward } from '../train/vit.js';
import { previousImage, speedRatio } from './previous_picture.js';
import { loadNetwork, disposeNetwork, logits as sslLogits } from '../ssl/resnet.js';
import { clipToImage } from '../ssl/preprocess.js';
import { JET_LUT_BYTES } from '../viz/jet.js';

export const EPOCH_FRAMES = 30;          // core.processing.EPOCH_FRAMES
export const MIN_FRAMES = 10;

// _frames_to_pil: frames are antenna-0 arrays (nChirp x nSample). Returns the
// training image { rgb, width, height } or null when there are too few frames.
// picture 'previous' draws it as SensDS did before the change note, for the
// starter model (src/test/previous_picture.js).
// epochFrames: how many of the last frames are drawn (the Test tab passes 20,
// a Collect sample of "3 s"; the desktop's own default is 30).
// chirpS: the chirp the frames were recorded with (the previous drawing
// stretches the 0.3 ms chirp's speeds, not the 0.2 ms chirp's).
export function framesToImage(frames, nChirp, nSample, jetVmin, picture = 'current', epochFrames = EPOCH_FRAMES, chirpS = undefined) {
  if (frames.length < MIN_FRAMES) return null;
  const epoch = frames.slice(-epochFrames);
  if (picture === 'previous') return previousImage(epoch, nChirp, nSample, speedRatio(chirpS));
  const { spectrogram, dopplerBins } = computeRecorded(epoch, nChirp, nSample);
  return trainingImage(spectrogram, epoch.length, dopplerBins, jetVmin);
}

// files: { configText, preprocessorText, weights (ArrayBuffer) }
// Two kinds of model folder: the team's Doppler SSL package (GestureModel,
// what the Train tab makes now) and ViTForImageClassification (the starter
// model and models trained before the change).
export function loadModel(tf, files) {
  const config = JSON.parse(files.configText);
  const arch = (config.architectures || [])[0];
  if (arch === 'GestureModel') return loadSslModel(tf, config, files);
  if (arch && arch !== 'ViTForImageClassification')
    throw new Error(`Unsupported model type ${arch}; this app runs GestureModel (Doppler SSL) and ViTForImageClassification models`);
  const pre = JSON.parse(files.preprocessorText);
  const id2label = Object.fromEntries(Object.entries(config.id2label).map(([k, v]) => [Number(k), v]));
  const classes = Object.keys(id2label).map(Number).sort((a, b) => a - b).map(i => id2label[i]);
  const size = typeof pre.size === 'number' ? { height: pre.size, width: pre.size }
    : pre.size?.height ? pre.size : { height: pre.size?.shortest_edge ?? 224, width: pre.size?.shortest_edge ?? 224 };
  const preprocessor = {
    doResize: pre.do_resize !== false, size,
    doRescale: pre.do_rescale !== false, rescaleFactor: pre.rescale_factor ?? 1 / 255,
    doNormalize: pre.do_normalize !== false, mean: pre.image_mean ?? [0.5, 0.5, 0.5], std: pre.image_std ?? [0.5, 0.5, 0.5],
  };
  const params = loadParams(tf, readSafetensors(files.weights).tensors);
  return { kind: 'vit', params, cfg: configFromHf(config), id2label, classes, preprocessor };
}

// The package's load_model: classes from id2label, head_scale from the config,
// max_speed etc. from preprocessor_config.json
function loadSslModel(tf, config, files) {
  if (!config.id2label) throw new Error('This folder has no gesture labels (id2label): it is the encoder itself. Train a model first.');
  const classes = Object.keys(config.id2label).map(Number).sort((a, b) => a - b).map(i => config.id2label[String(i)]);
  const net = loadNetwork(tf, readSafetensors(files.weights).tensors, classes);
  net.headScale = Number(config.head_scale ?? 10.0);
  const pre = JSON.parse(files.preprocessorText);
  return { kind: 'ssl', net, classes, maxSpeed: Number(pre.max_speed ?? 4.112), antenna: Number(pre.antenna ?? 0) };
}

// predict_clip for a Doppler SSL model: the last epochFrames antenna-0 frames
// (52, about 2 s) -> clip_to_image at the speed range of the chirp they were
// recorded with (the model's own max_speed when not given) -> softmax.
// Returns { probs, image } with the model input drawn in jet for the panel.
export async function predictSsl(tf, model, frames, nChirp, nSample, epochFrames, chirpS) {
  const epoch = frames.slice(-epochFrames);
  const maxSpeed = chirpS ? 4.112380411522634 * 0.0003 / chirpS : model.maxSpeed;
  const img = clipToImage(epoch, nChirp, nSample, maxSpeed);
  const p = tf.tidy(() => tf.reshape(tf.softmax(sslLogits(tf, model.net, tf.tensor4d(img, [1, 128, 128, 1]))), [-1]));
  const probs = await p.data();
  p.dispose();
  // rows run from -2.1 m/s to +2.1 m/s; drawn with +2.1 m/s at the top
  const rgb = new Uint8Array(128 * 128 * 3);
  for (let r = 0; r < 128; r++) for (let c = 0; c < 128; c++) {
    const k = Math.min(255, Math.max(0, Math.round(img[(127 - r) * 128 + c] * 255))) * 3, o = (r * 128 + c) * 3;
    rgb[o] = JET_LUT_BYTES[k]; rgb[o + 1] = JET_LUT_BYTES[k + 1]; rgb[o + 2] = JET_LUT_BYTES[k + 2];
  }
  return { probs: Object.fromEntries(model.classes.map((c, i) => [c, probs[i]])), image: { rgb, width: 128, height: 128 } };
}

// ViTImageProcessor on an RGB image -> NHWC float32 pixels
export function preprocess(img, p) {
  let { rgb, width: w, height: h } = img;
  if (p.doResize && (w !== p.size.width || h !== p.size.height)) { rgb = resizeBilinear(rgb, w, h, p.size.width, p.size.height); w = p.size.width; h = p.size.height; }
  const out = new Float32Array(w * h * 3), t = new Float32Array(1);
  const mean = Float32Array.from(p.mean), std = Float32Array.from(p.std);
  for (let i = 0; i < w * h; i++)
    for (let c = 0; c < 3; c++) {
      t[0] = p.doRescale ? rgb[i * 3 + c] * p.rescaleFactor : rgb[i * 3 + c];   // rescale: float64 multiply, cast to float32
      if (p.doNormalize) { t[0] = t[0] - mean[c]; t[0] = t[0] / std[c]; }
      out[i * 3 + c] = t[0];
    }
  return { pixels: out, width: w, height: h };
}

// Returns { label: probability } in class order, as InferenceWorker
export async function predict(tf, model, img) {
  const { pixels, width, height } = preprocess(img, model.preprocessor);
  const probs = tf.tidy(() => tf.reshape(tf.softmax(forward(tf, model.params, model.cfg, tf.tensor4d(pixels, [1, height, width, 3]))), [-1]));
  const p = await probs.data();
  probs.dispose();
  return Object.fromEntries(model.classes.map((c, i) => [c, p[i]]));
}

export function disposeModel(model) {
  if (!model) return;
  if (model.kind === 'ssl') disposeNetwork(model.net);
  else for (const v of model.params.values()) v.dispose();
}
