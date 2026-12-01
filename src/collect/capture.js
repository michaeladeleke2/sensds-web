// Capture rules from SensDSv2 ui/collect_tab.py (CollectTab, CaptureWorker),
// the Infineon SDK method.

import { roundHalfEven } from '../dsp/doppler_live.js';
import { CHIRP_REP_S } from '../analysis/physical_features.js';
import { SENSDS_CONFIG } from '../config.js';

export const GESTURES = ['push', 'swipe_left', 'swipe_right', 'swipe_up', 'swipe_down', 'idle'];
export const DEFAULTS = { numSamples: 10, duration: 3.0, delay: 3 };
export const LIMITS = { numSamples: [1, 100], duration: [1.0, 10.0], delay: [1, 10] };

// num_frames = max(1, round(duration_s / 0.15 * 0.1 / 0.0384)), Python's round
// (half to even). With 0.1 s frames SensDSv2 took round(duration_s / 0.15):
// a "3 s" sample was 20 frames, about 2 s of radar. Frames are 38.4 ms now
// (src/config.js), so the same 2 s is 52 frames (team: "52 frames instead of
// 20"). The count does not change with the chirp: with the previous chirp's
// 25.6 ms frames 52 frames are 1.3 s. Web and desktop samples match.
export const numFramesFor = durationS => Math.max(1, roundHalfEven(durationS / 0.15 * 0.1 / SENSDS_CONFIG.frame_repetition_time_s));

// CaptureWorker gives up on a sample after duration_s * 3 seconds.
export const captureTimeoutMs = durationS => durationS * 3 * 1000;

// _is_sample_file: sample_NNN.npy counts as a sample, sample_NNN_raw.npy does not.
export const isSampleFile = name => name.endsWith('.npy') && !name.endsWith('_raw.npy');

// re.match(r'sample_(\d+)\.npy', fname): numbering continues from the highest.
export function nextSampleNumber(fileNames) {
  let max = 0;
  for (const f of fileNames) {
    const m = /^sample_(\d+)\.npy/.exec(f);
    if (m) max = Math.max(max, parseInt(m[1], 10));
  }
  return max;
}

export const sampleStem = n => `sample_${String(n).padStart(3, '0')}`;

// time.strftime("%Y-%m-%d %H:%M:%S")
const pad = v => String(v).padStart(2, '0');
export const timestamp = (d = new Date()) =>
  `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;

// write_capture_info for the Infineon method: json.dump(info, f, indent=2).
// Python writes floats with a decimal point (-20.0), so jet_vmin is formatted by hand.
// chirp_repetition_time_s is the radar's chirp spacing, so the Analysis tab
// reads the raw samples' Doppler velocities on the right scale.
// frame_repetition_time_s: seconds per frame, for the Analysis tab's times
// and speeds (folders without it were recorded at 0.1 s).
export function captureInfoJson(jetVmin, when = new Date(), chirpRepS = CHIRP_REP_S, frameS = SENSDS_CONFIG.frame_repetition_time_s) {
  const f = v => (Number.isInteger(v) ? v.toFixed(1) : String(v));
  return '{\n' +
    '  "spectrogram_method": "infineon",\n' +
    '  "renderer": "reference",\n' +
    '  "velocity_flipped": true,\n' +
    `  "updated": "${timestamp(when)}",\n` +
    `  "chirp_repetition_time_s": ${f(chirpRepS)},\n` +
    `  "frame_repetition_time_s": ${f(frameS)},\n` +
    `  "jet_vmin": ${f(jetVmin)}\n` +
    '}';
}

// capture_mismatch for the Infineon method: "" when the folder agrees.
// chirpS: the radar's chirp now; samples recorded with another chirp are
// flagged (the Test tab can switch the radar to the previous chirp).
export function captureMismatch(hasSamples, info, jetVmin, chirpS) {
  if (!hasSamples) return '';
  if (!info) return 'This folder has samples from before SensDS recorded these settings. If they were collected differently, the mix will confuse the model.';
  const oldRenderer = info.renderer ?? 'sensds';
  const sameMethod = info.spectrogram_method === 'infineon';
  const diffs = [];
  if (!sameMethod) diffs.push(`method was ${info.spectrogram_method}`);
  else if (oldRenderer !== 'reference') diffs.push("they were drawn with the app's own coloring");
  else if (Number(info.jet_vmin ?? -20.0) !== jetVmin) diffs.push('the Reduce noise setting was different');
  if (chirpS !== undefined && info.chirp_repetition_time_s !== undefined && Math.abs(Number(info.chirp_repetition_time_s) - chirpS) > 1e-9)
    diffs.push(`they were recorded with the ${(Number(info.chirp_repetition_time_s) * 1000).toFixed(1)} ms chirp and the radar is on the ${(chirpS * 1000).toFixed(1)} ms chirp now`);
  if (!diffs.length) return '';
  const fix = sameMethod && oldRenderer !== 'reference' ? 'Delete them first' : 'Delete them or switch back';
  return `Existing samples here do not match: ${diffs.join(', ')}. ${fix}, or the model will be trained on two different kinds of picture.`;
}
