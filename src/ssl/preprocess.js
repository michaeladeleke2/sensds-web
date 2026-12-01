// The model input of the team's Doppler SSL package (radar_gesture 1.0.0,
// reference/doppler_ssl_package/radar_gesture/preprocess.py), ported step for
// step. One clip of antenna-0 radar frames -> a 1 x 128 x 128 image:
//   raw frame --lab FFT recipe--> range-Doppler map --power summed over range-->
//   Doppler profile (one per frame) --interpolated onto the training velocity
//   grid (512 bins over +/-6.19 m/s, zero beyond +/-max_speed)--> dB,
//   clip((dB - floor) / (clip peak - floor), 0, 1) with floor -26.8 dB -->
//   area resize to 128 x 128 (velocity x time), stored as float16 as in
//   training, rows 42-86 (+/-2.1 m/s) cropped, bilinear back to 128 x 128.
// Float64 where numpy works in float64, float32 (Math.fround) where torch works
// in float32. tests/ssl.test.js compares every stage with the package's output
// (reference/python/make_ssl_fixtures.py).

import { fft, pairwiseSum } from '../dsp/fft.js';
import { blackmanharris, chebwin } from '../dsp/windows.js';

// Fixed by how the encoder was trained (preprocess.py)
export const TRAIN_V_MAX = 6.19;
export const TRAIN_BINS = 512;
export const FLOOR_DB = -26.8;
export const IMG = 128;
export const CROP = [42, 86];

// V_REF = (np.arange(512) - 256) / 256 * 6.19
export const V_REF = Float64Array.from({ length: TRAIN_BINS }, (_, k) => (k - TRAIN_BINS / 2) / (TRAIN_BINS / 2) * TRAIN_V_MAX);

const windowCache = new Map();
function windows(nChirp, nSample) {
  const key = `${nChirp}x${nSample}`;
  if (!windowCache.has(key)) {
    const bh = blackmanharris(nSample);
    const cw = chebwin(nChirp, 100.0);
    const sum = pairwiseSum(cw, 0, cw.length);
    windowCache.set(key, { bh, cw: cw.map(v => v / sum) });
  }
  return windowCache.get(key);
}

// raw_to_profile for one frame: antenna-0 samples (nChirp x nSample, float32)
// -> Doppler power profile (4 * nChirp bins, fftshifted), power summed over range
export function frameProfile(frame, nChirp, nSample) {
  const { bh, cw } = windows(nChirp, nSample);
  const nR = nSample * 2, nFft = nSample * 4, nD = nChirp * 4;
  const rngRe = new Float64Array(nChirp * nR), rngIm = new Float64Array(nChirp * nR);
  const re = new Float64Array(nFft), im = new Float64Array(nFft), row = new Float64Array(nSample);
  for (let c = 0; c < nChirp; c++) {
    for (let s = 0; s < nSample; s++) row[s] = frame[c * nSample + s];
    const mean = pairwiseSum(row, 0, nSample) / nSample;                  // x - x.mean(-1)
    re.fill(0); im.fill(0);
    for (let s = 0; s < nSample; s++) re[s] = (row[s] - mean) * bh[s];
    fft(re, im);                                                           // n = 4 x samples
    rngRe.set(re.subarray(0, nR), c * nR); rngIm.set(im.subarray(0, nR), c * nR);   // first half
  }
  // rng - rng.mean(1): mean over chirps per range bin, then the Chebyshev window
  const mRe = new Float64Array(nR), mIm = new Float64Array(nR);
  for (let c = 0; c < nChirp; c++) for (let r = 0; r < nR; r++) { mRe[r] += rngRe[c * nR + r]; mIm[r] += rngIm[c * nR + r]; }
  for (let r = 0; r < nR; r++) { mRe[r] /= nChirp; mIm[r] /= nChirp; }
  // Doppler FFT per range bin (n = 4 x chirps), power, fftshift
  const power = new Float64Array(nD * nR);                                 // [doppler][range]
  const dRe = new Float64Array(nD), dIm = new Float64Array(nD), half = nD / 2;
  for (let r = 0; r < nR; r++) {
    dRe.fill(0); dIm.fill(0);
    for (let c = 0; c < nChirp; c++) {
      dRe[c] = (rngRe[c * nR + r] - mRe[r]) * cw[c];
      dIm[c] = (rngIm[c * nR + r] - mIm[r]) * cw[c];
    }
    fft(dRe, dIm);
    for (let k = 0; k < nD; k++) {
      const d = (k + half) % nD;                                           // fftshift
      power[d * nR + r] = dRe[k] * dRe[k] + dIm[k] * dIm[k];
    }
  }
  const prof = new Float64Array(nD);
  for (let d = 0; d < nD; d++) prof[d] = pairwiseSum(power, d * nR, nR);  // .sum(1) over range
  return prof;
}

// regrid: one profile on this radar's velocity grid -> the training grid
export function regridProfile(profile, maxSpeed) {
  const d = profile.length, h = Math.floor(d / 2);
  const v0 = (0 - h) / h * maxSpeed, v1 = (1 - h) / h * maxSpeed;
  const out = new Float64Array(TRAIN_BINS);
  for (let k = 0; k < TRAIN_BINS; k++) {
    const pos = (V_REF[k] - v0) / (v1 - v0);
    if (!(pos >= 0 && pos <= d - 1)) continue;                             // * valid
    const i0 = Math.min(Math.max(Math.floor(pos), 0), d - 1), i1 = Math.min(i0 + 1, d - 1);
    const f = Math.min(Math.max(pos - i0, 0), 1);
    out[k] = profile[i0] * (1 - f) + profile[i1] * f;
  }
  return out;
}

// float32 -> float16 (round to nearest even) -> float32, as tensor.half().float()
const F = new Float32Array(1), U = new Uint32Array(F.buffer);
export function roundHalf(x) {
  F[0] = x;
  const u = U[0], sign = u & 0x80000000, exp = (u >>> 23) & 0xff, man = u & 0x7fffff;
  if (exp === 0xff) return x;                                              // inf, NaN
  const e = exp - 127;
  if (e > 15) { U[0] = sign | 0x7f800000; return F[0]; }                   // overflow to inf
  if (e < -24) { if (e === -25 && man) { U[0] = sign; return (sign ? -1 : 1) * 2 ** -24; } U[0] = sign; return F[0]; }
  const shift = e >= -14 ? 13 : 13 + (-14 - e);                            // normal: 10 mantissa bits; subnormal: fewer
  const full = man | 0x800000, keep = full >>> shift, rem = full & ((1 << shift) - 1), halfway = 1 << (shift - 1);
  let k = keep;
  if (rem > halfway || (rem === halfway && (keep & 1))) k += 1;
  return (sign ? -1 : 1) * k * 2 ** (e - 23 + shift);
}

// profile_to_image: regridded profiles of one clip (F x 512) -> Float32Array 128 x 128
export function profilesToImage(profiles, maxSpeed) {
  const nF = profiles.length;
  const inside = V_REF.map(v => (Math.abs(v) <= maxSpeed ? 1 : 0));
  const db = profiles.map(p => p.map(v => 10 * Math.log10(Math.max(v, 1e-30))));
  let peak = -Infinity;
  for (const row of db) for (let k = 0; k < TRAIN_BINS; k++) if (inside[k] && row[k] > peak) peak = row[k];
  const denom = Math.max(peak - FLOOR_DB, 1e-6);
  // t = mag.T as float32: (512 velocity) x (F time)
  const t = new Float32Array(TRAIN_BINS * nF);
  for (let f = 0; f < nF; f++)
    for (let k = 0; k < TRAIN_BINS; k++) t[k * nF + f] = Math.min(Math.max((db[f][k] - FLOOR_DB) / denom, 0), 1) * inside[k];
  // F.interpolate(mode="area") = adaptive_avg_pool2d to 128 x 128, float32 sums
  const area = new Float32Array(IMG * IMG), fr = Math.fround;
  for (let oh = 0; oh < IMG; oh++) {
    const h0 = Math.floor(oh * TRAIN_BINS / IMG), h1 = Math.floor(((oh + 1) * TRAIN_BINS + IMG - 1) / IMG);
    for (let ow = 0; ow < IMG; ow++) {
      const w0 = Math.floor(ow * nF / IMG), w1 = Math.floor(((ow + 1) * nF + IMG - 1) / IMG);
      let sum = 0;
      for (let ih = h0; ih < h1; ih++) for (let iw = w0; iw < w1; iw++) sum = fr(sum + t[ih * nF + iw]);
      area[oh * IMG + ow] = roundHalf(fr(fr(sum / (h1 - h0)) / (w1 - w0)));   // .half().float()
    }
  }
  // crop rows 42..85, bilinear (align_corners=False) back to 128 x 128
  const inH = CROP[1] - CROP[0], scale = fr(inH / IMG), out = new Float32Array(IMG * IMG);
  for (let oh = 0; oh < IMG; oh++) {
    let src = fr(fr(scale * fr(oh + 0.5)) - 0.5);
    if (src < 0) src = 0;
    const i0 = Math.min(Math.floor(src), inH - 1), i1 = i0 + (i0 < inH - 1 ? 1 : 0);
    const l1 = Math.min(Math.max(fr(src - i0), 0), 1), l0 = fr(1 - l1);
    const r0 = (CROP[0] + i0) * IMG, r1 = (CROP[0] + i1) * IMG;
    for (let ow = 0; ow < IMG; ow++) out[oh * IMG + ow] = fr(fr(area[r0 + ow] * l0) + fr(area[r1 + ow] * l1));   // width: scale 1, weight 1 / 0
  }
  return out;
}

// clip_to_image for raw input: antenna-0 frames (Float32Array nChirp x nSample
// each) of one ~2 s clip -> Float32Array (1 x) 128 x 128
export function clipToImage(frames, nChirp, nSample, maxSpeed) {
  return profilesToImage(frames.map(f => regridProfile(frameProfile(f, nChirp, nSample), maxSpeed)), maxSpeed);
}
