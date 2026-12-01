// The Train tab's dataset for the Doppler SSL package: every raw recording the
// Collect tab saved (<student>/<gesture>/sample_NNN_raw.npy) is one clip, as
// the package's prepare_dataset takes one .npy per clip from a folder per
// gesture. Each gesture folder's chirp (capture_info.json) sets its max_speed,
// the +/- span of its Doppler axis: 4.112 m/s for the 0.3 ms chirp, 6.169 m/s
// for the earlier 0.2 ms one.

import { listNames } from '../io/folder.js';
import { EXCLUDE_DIRS, timingForFolder } from '../analysis/dataset.js';

const RAW = /^sample_.*_raw\.npy$/;
const byName = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

// max_speed = wavelength / (4 * chirp_repetition_time): 4.112380411522634 m/s at 0.3 ms
export const maxSpeedForChirp = chirpS => 4.112380411522634 * 0.0003 / (Number(chirpS) || 0.0003);

// Returns [{ name, gestures: [{ gesture, dir, raws: [file names], maxSpeed }] }], sorted
export async function discoverRawSubjects(root) {
  const out = [];
  if (!root) return out;
  const { dirs } = await listNames(root);
  for (const name of dirs.sort(byName)) {
    if (name.startsWith('.') || EXCLUDE_DIRS.has(name)) continue;
    const sdir = await root.getDirectoryHandle(name);
    const gestures = [];
    for (const g of (await listNames(sdir)).dirs.sort(byName)) {
      if (g.startsWith('.')) continue;
      const gdir = await sdir.getDirectoryHandle(g);
      const { files } = await listNames(gdir);
      const raws = files.filter(f => RAW.test(f)).sort(byName);
      if (!raws.length) continue;
      const { chirpRepS } = await timingForFolder(gdir, new Set(files));
      gestures.push({ gesture: g, dir: gdir, raws, maxSpeed: maxSpeedForChirp(chirpRepS) });
    }
    if (gestures.length) out.push({ name, gestures });
  }
  return out;
}

// Clips per gesture over the chosen students
export function rawCounts(subjects, filter) {
  const counts = {};
  for (const s of subjects) {
    if (filter && !filter.includes(s.name)) continue;
    for (const g of s.gestures) counts[g.gesture] = (counts[g.gesture] || 0) + g.raws.length;
  }
  return counts;
}
