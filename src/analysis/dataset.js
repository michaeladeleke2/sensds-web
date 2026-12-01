// scan_samples / scan_dataset from SensDSv2 (core/physical_features.py,
// core/pca_analysis.py): every sample_*_raw.npy under the data folder, as
// <student>/<gesture>/sample_*_raw.npy, sorted, skipping hidden entries and the
// desktop's non-data folders.

import { listNames } from '../io/folder.js';
import { CHIRP_REP_S, FRAME_S } from './physical_features.js';

export const EXCLUDE_DIRS = new Set(['models', 'model', 'predict_temp', 'temp', 'test', 'checkpoints']);
const RAW = /^sample_.*_raw\.npy$/;
const byName = (a, b) => (a < b ? -1 : a > b ? 1 : 0);   // Python sorted() on str

// The chirp spacing and frame time a gesture folder was recorded with
// (chirp_for_folder, frame_for_folder): capture_info.json's
// chirp_repetition_time_s, or the radar's current spacing; its
// frame_repetition_time_s, or 0.1 s (folders from before 2026-12-01)
export async function timingForFolder(gdir, names) {
  const out = { chirpRepS: CHIRP_REP_S, frameS: FRAME_S };
  if (!names.has('capture_info.json')) return out;
  try {
    const info = JSON.parse(await (await (await gdir.getFileHandle('capture_info.json')).getFile()).text());
    const c = Number(info.chirp_repetition_time_s ?? CHIRP_REP_S), f = Number(info.frame_repetition_time_s ?? FRAME_S);
    if (c > 0) out.chirpRepS = c;
    if (f > 0) out.frameS = f;
  } catch { /* unreadable: the defaults */ }
  return out;
}

// Returns [{ student, gesture, name, file (FileSystemFileHandle), png (handle or null), chirpRepS, frameS }]
export async function scanSamples(root) {
  const out = [];
  if (!root) return out;
  const { dirs: students } = await listNames(root);
  for (const student of students.sort(byName)) {
    if (EXCLUDE_DIRS.has(student) || student.startsWith('.')) continue;
    const sdir = await root.getDirectoryHandle(student);
    const { dirs: gestures } = await listNames(sdir);
    for (const gesture of gestures.sort(byName)) {
      if (gesture.startsWith('.')) continue;
      const gdir = await sdir.getDirectoryHandle(gesture);
      const { files } = await listNames(gdir);
      const names = new Set(files);
      const { chirpRepS, frameS } = await timingForFolder(gdir, names);
      for (const name of files.filter(f => RAW.test(f)).sort(byName)) {
        const pngName = name.slice(0, -'_raw.npy'.length) + '.png';     // png_for_sample
        out.push({
          student, gesture, name,
          file: await gdir.getFileHandle(name),
          png: names.has(pngName) ? await gdir.getFileHandle(pngName) : null,
          chirpRepS, frameS,
        });
      }
    }
  }
  return out;
}
