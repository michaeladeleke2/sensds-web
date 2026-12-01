// The team's pretrained Doppler SSL encoder (assets/models/doppler_ssl_encoder/,
// the package's encoder/ folder, unchanged), downloaded once, checked against
// manifest.json (sizes and SHA-256) and kept in its own browser cache, so
// training works offline afterwards and a new deploy does not download it
// again. The desktop downloads the same files (core/ssl_encoder.py).

const BASE = new URL('../../assets/models/doppler_ssl_encoder/', import.meta.url);
const CACHE_PREFIX = 'sensds-ssl-encoder-';
export const ENCODER_PATH = 'assets/models/doppler_ssl_encoder';

async function sha256(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return [...d].map(b => b.toString(16).padStart(2, '0')).join('');
}

async function manifest() {
  const url = new URL('manifest.json', BASE).href;
  try {
    const res = await fetch(url, { cache: 'no-cache' });
    if (res.ok) return { data: await res.clone().json(), res };
  } catch { /* offline */ }
  for (const key of await caches.keys()) {
    if (!key.startsWith(CACHE_PREFIX)) continue;
    const hit = await (await caches.open(key)).match(url);
    if (hit) return { data: await hit.json(), res: null };
  }
  throw new Error('The encoder needs internet the first time it is used.');
}

export async function encoderCached() {
  try {
    const { data } = await manifest();
    const cache = await caches.open(CACHE_PREFIX + data.id);
    for (const f of data.files) if (!(await cache.match(new URL(f.file, BASE).href))) return false;
    return true;
  } catch { return false; }
}

// Returns { configText, preprocessorText, weights (ArrayBuffer), path }.
// onProgress(text) reports the download.
export async function loadEncoder(onProgress = () => {}) {
  const { data, res } = await manifest();
  const cache = await caches.open(CACHE_PREFIX + data.id);
  for (const key of await caches.keys()) if (key.startsWith(CACHE_PREFIX) && key !== CACHE_PREFIX + data.id) await caches.delete(key);
  if (res) await cache.put(new URL('manifest.json', BASE).href, res);
  const out = {};
  for (const f of data.files) {
    const url = new URL(f.file, BASE).href;
    let buf;
    const hit = await cache.match(url);
    if (hit) buf = await hit.arrayBuffer();
    else {
      const r = await fetch(url, { cache: 'no-cache' });
      if (!r.ok) throw new Error(`Could not download the encoder (${f.file}: HTTP ${r.status}).`);
      const reader = r.body.getReader(), chunks = [];
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value); got += value.length;
        if (f.bytes > 1e6) onProgress(`Encoder: ${(got / 1e6).toFixed(0)} of ${(f.bytes / 1e6).toFixed(0)} MB…`);
      }
      buf = await new Blob(chunks).arrayBuffer();
      if (buf.byteLength !== f.bytes || (await sha256(buf)) !== f.sha256) throw new Error(`The encoder download was damaged (${f.file}). Try again.`);
      await cache.put(url, new Response(buf));
    }
    out[f.file] = buf;
  }
  const text = b => new TextDecoder().decode(b);
  return { configText: text(out['config.json']), preprocessorText: text(out['preprocessor_config.json']), weights: out['model.safetensors'], path: ENCODER_PATH };
}
