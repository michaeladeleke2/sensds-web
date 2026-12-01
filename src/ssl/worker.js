// Fine-tuning of the team's Doppler SSL encoder, off the page, on the GPU when
// the browser offers one (src/ssl/finetune.js: the package's finetune()).
//
// in:  { type: 'train', encoder: { configText, preprocessorText, weights, path },
//        clips: [{ file (File, sample_NNN_raw.npy), label, maxSpeed }],
//        classNames, holdout: null | fraction | boolean mask }
//      { type: 'stop' }
// out: { type: 'log', msg } | { type: 'progress', phase: 'loading', done, total }
//      { type: 'step', run, step, steps, loss } | { type: 'done', files, report, stopped }
//      { type: 'error', message }

import { tf, pickBackend } from '../tf/browser.js';
import { readSafetensors } from '../io/safetensors.js';
import { parseNpy, framesFromNpy } from '../io/npy.js';
import { clipToImage } from './preprocess.js';
import { finetune } from './finetune.js';

let stop = false;
const log = msg => self.postMessage({ type: 'log', msg });

self.onmessage = async ({ data }) => {
  if (data.type === 'stop') { stop = true; return; }
  if (data.type !== 'train') return;
  stop = false;
  try {
    const backend = await pickBackend();
    log(`Device: ${backend.label}`);
    // prepare_arrays(input="raw", antenna=0): each recording -> the 1 x 128 x 128 model input
    const n = data.clips.length, X = new Float32Array(n * 128 * 128), y = [];
    for (let i = 0; i < n; i++) {
      if (stop) { self.postMessage({ type: 'done', stopped: true }); return; }
      const c = data.clips[i];
      let rec;
      try { rec = framesFromNpy(parseNpy(await c.file.arrayBuffer())); } catch (e) { throw new Error(`Could not read ${c.file.name}: ${e.message}`); }
      const frames = Array.from({ length: rec.nFrame }, (_, f) => rec.antenna0(f));
      X.set(clipToImage(frames, rec.nChirp, rec.nSample, c.maxSpeed), i * 128 * 128);
      y.push(c.label);
      if ((i + 1) % 5 === 0 || i + 1 === n) self.postMessage({ type: 'progress', phase: 'loading', done: i + 1, total: n });
    }
    const prep = { input: 'raw', max_speed: data.clips[0].maxSpeed, antenna: 0, rdm_scale: 'db' };
    const encoder = { tensors: readSafetensors(data.encoder.weights).tensors, configText: data.encoder.configText, preprocessorText: data.encoder.preprocessorText, path: data.encoder.path };
    const result = await finetune(tf, { X, y, classNames: data.classNames, prep }, encoder, {
      holdout: data.holdout, refit: true, device: backend.name, log,
      onStep: s => self.postMessage({ type: 'step', ...s }), shouldStop: () => stop,
    });
    self.postMessage({ type: 'done', files: result.files, report: result.report, stopped: result.stopped });
  } catch (e) {
    self.postMessage({ type: 'error', message: `${e.message}\n${e.stack || ''}` });
  }
};
