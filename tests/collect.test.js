import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { computeRecorded, medianFilter1d } from '../src/dsp/recorded.js';
import { referenceRgb, trainingImage } from '../src/collect/training_image.js';
import { resizeBilinear } from '../src/io/resize.js';
import { encodePngRgb } from '../src/io/png.js';
import { writeNpy, parseNpy } from '../src/io/npy.js';
import { numFramesFor, nextSampleNumber, isSampleFile, sampleStem, captureInfoJson, captureMismatch } from '../src/collect/capture.js';
import { syntheticRaw, sdkScale } from './synthetic.js';

const FIX = new URL('./fixtures/collect/', import.meta.url);
const meta = JSON.parse(readFileSync(new URL('meta.json', FIX)));
const bytes = name => new Uint8Array(readFileSync(new URL(name, FIX)));
const f64 = name => { const b = readFileSync(new URL(name, FIX)); return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8); };
const ref = f64('spectrogram_20x512.f64');

test('frame count per duration: round(duration / 0.15 * 0.1 / 0.0384), 52 for "3 s"', () => {
  // The same seconds of radar as SensDSv2's round(duration / 0.15) at 0.1 s a
  // frame (meta.json), at 38.4 ms a frame. Values from Python's round (half to
  // even), as SensDSv2 computes them.
  const expected = { '1.0': 17, '1.5': 26, '2.0': 35, '2.5': 43, '3.0': 52, '3.5': 61, '4.0': 69, '4.5': 78, '5.0': 87, '5.5': 95, '6.0': 104, '6.5': 113, '7.0': 122, '7.5': 130, '8.0': 139, '8.5': 148, '9.0': 156, '9.5': 165, '10.0': 174, '2.3': 40, '2.25': 39, '0.2': 3 };
  assert.deepEqual(Object.keys(expected).sort(), Object.keys(meta.num_frames).sort());
  for (const [d, n] of Object.entries(expected)) assert.equal(numFramesFor(Number(d)), n, `duration ${d}`);
  // the same time span as before, to within the rounding of each (half a frame)
  for (const [d, n] of Object.entries(meta.num_frames)) assert.ok(Math.abs(expected[d] * 0.0384 - n * 0.1) <= 0.05 + 0.0192 + 1e-9, `duration ${d}`);
});

test('compute_recorded on a 20-frame capture matches the reference', () => {
  const frames = Array.from({ length: meta.n }, (_, f) => sdkScale(syntheticRaw(f)));
  const { spectrogram } = computeRecorded(frames, 128, 256);
  let d = 0;
  for (let i = 0; i < ref.length; i++) d = Math.max(d, Math.abs(spectrogram[i] - ref[i]));
  assert.ok(d < 1e-8, `max |dB difference| ${d}`);
});

test('median_filter mode=reflect over a whole sequence', () => {
  assert.deepEqual([...medianFilter1d(Float64Array.of(1, 9, 2, 8, 3, 7), 5)], [2, 2, 3, 7, 7, 7]);
});

test('reference_rgb is byte-identical for both colour floors', () => {
  for (const floor of [20, 50]) assert.deepEqual(referenceRgb(ref, meta.n, 512, -floor), bytes(`reference_rgb_${floor}.u8`), `jet_vmin -${floor}`);
});

test('Pillow BILINEAR resize is byte-identical on a probe image', () => {
  const src = Uint8Array.from(meta.resize_probe_in.flat(2));
  assert.deepEqual([...resizeBilinear(src, 5, 7, 11, 4)], meta.resize_probe_out.flat(2));
});

test('training image (400x300) is byte-identical to SensDSv2 training_image()', () => {
  for (const floor of [20, 50]) {
    const img = trainingImage(ref, meta.n, 512, -floor);
    assert.equal(img.width, 400); assert.equal(img.height, 300);
    assert.deepEqual(img.rgb, bytes(`training_${floor}.u8`), `jet_vmin -${floor}`);
  }
});

test('PNG writer produces an RGB PNG whose pixels decode back exactly', async () => {
  const rgb = bytes('training_20.u8');
  const png = await encodePngRgb(rgb, 400, 300);
  assert.deepEqual([...png.subarray(0, 8)], [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
  assert.equal(png[25], 2);                      // colour type RGB
  // Inflate the IDAT and strip the filter bytes.
  const dv = new DataView(png.buffer, png.byteOffset);
  let o = 8, idat = [];
  while (o < png.length) {
    const len = dv.getUint32(o), type = new TextDecoder().decode(png.subarray(o + 4, o + 8));
    if (type === 'IDAT') idat.push(png.subarray(o + 8, o + 8 + len));
    o += 12 + len;
  }
  const raw = new Uint8Array(await new Response(new Blob(idat).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
  const px = new Uint8Array(400 * 300 * 3);
  for (let y = 0; y < 300; y++) px.set(raw.subarray(y * 1201 + 1, (y + 1) * 1201), y * 1200);
  assert.deepEqual(px, rgb);
});

test('npy writer round-trips float64 and float32', () => {
  const a = Float64Array.of(1.5, -2.25, 3e-9), b = Float32Array.of(0.5, -1);
  const pa = parseNpy(writeNpy(a, [3]).buffer), pb = parseNpy(writeNpy(b, [2, 1]).buffer);
  assert.equal(pa.descr, '<f8'); assert.deepEqual([...pa.data], [...a]); assert.deepEqual(pa.shape, [3]);
  assert.equal(pb.descr, '<f4'); assert.deepEqual(pb.shape, [2, 1]);
});

test('sample numbering, counting and file names follow the desktop', () => {
  const files = ['sample_001.npy', 'sample_001_raw.npy', 'sample_001.png', 'sample_012.npy', 'capture_info.json', 'notes.txt'];
  assert.equal(nextSampleNumber(files), 12);
  assert.equal(files.filter(isSampleFile).length, 2);
  assert.equal(sampleStem(13), 'sample_013');
  assert.equal(sampleStem(1234), 'sample_1234');
});

test('capture_info.json matches json.dump(indent=2) and mismatch messages', () => {
  const json = captureInfoJson(-20, new Date(2026, 9, 5, 9, 4, 7));
  assert.equal(json, '{\n  "spectrogram_method": "infineon",\n  "renderer": "reference",\n  "velocity_flipped": true,\n  "updated": "2026-10-05 09:04:07",\n  "chirp_repetition_time_s": 0.0003,\n  "frame_repetition_time_s": 0.0384,\n  "jet_vmin": -20.0\n}');
  assert.equal(JSON.parse(captureInfoJson(-20, new Date(), 0.0002, 0.0256)).frame_repetition_time_s, 0.0256);
  const info = JSON.parse(json);
  assert.equal(captureMismatch(true, info, -20), '');
  assert.match(captureMismatch(true, info, -50), /Reduce noise setting was different/);
  assert.match(captureMismatch(true, { spectrogram_method: 'stft', renderer: 'sensds' }, -20), /method was stft/);
  assert.match(captureMismatch(true, null, -20), /before SensDS recorded/);
  assert.equal(captureMismatch(false, null, -20), '');
});

test('capture_mismatch warns before mixing samples from two radar chirps', () => {
  const info = JSON.parse(captureInfoJson(-50, new Date(2026, 10, 17), 0.0003));
  assert.equal(captureMismatch(true, info, -50, 0.0003), '');
  assert.match(captureMismatch(true, info, -50, 0.0002), /recorded with the 0\.3 ms chirp and the radar is on the 0\.2 ms chirp now/);
  assert.equal(captureMismatch(true, { ...info, chirp_repetition_time_s: undefined }, -50, 0.0002), '');   // older folders: unknown
});
