// The Train tab: fine-tunes the team's pretrained Doppler SSL encoder
// (ResNet-18, reference/doppler_ssl_package) into a gesture model, exactly as
// the package's finetune() does (src/ssl/finetune.js), in a Web Worker.
// Pick students, check the dataset (3 gestures and 20 recordings needed),
// download the encoder once, then train. With held-out students the package's
// check runs first (train on the others, score the held-out students), then
// the final model is trained on everyone (refit). The model is saved to
// <data folder>/models/<students>_vN/ as the package saves it, the same folder
// the desktop writes and the package's load_model reads.

import { discoverRawSubjects, rawCounts } from '../ssl/dataset.js';
import { encoderCached, loadEncoder } from '../ssl/encoder_store.js';
import { RECIPE } from '../ssl/finetune.js';
import { splitSubjects, pyList, fmtDur } from '../train/trainer.js';
import { LineChart } from '../viz/line_chart.js';
import { currentFolder, setCurrentFolder, onFolderChange, chooseFolder, ensureWritable, canRead, canChooseFolder, subfolder, writeFile, listNames } from '../io/folder.js';

const MIN_SAMPLES = 20, MIN_CLASSES = 3, SEED = 42;
const HINTS = [
  'The encoder already knows what hand motion looks like in radar: the team trained it on thousands of SensDS recordings without labels. Training teaches it your gestures.',
  'Each recording becomes a 128 x 128 picture of speed over about 2 seconds. Keep each gesture in the middle of its recording.',
  'Held-out students: the model is first trained without them and tested on them. That is the honest score: how well it works for someone it has never seen.',
  'The model you keep is then trained on everyone, held-out students included.',
  'Record every gesture at every distance you will use, and include idle, so the model has a "no gesture" answer.',
  '15 to 30 recordings per gesture are enough to start. More positions help more than more recordings at one position.',
  'The loss going down means the model is getting better at the training recordings.',
];

const $ = id => document.getElementById(id);
const state = { subjects: [], worker: null, start: null, timer: null, phase: '', check: [], final: [], runs: 1 };
let checkChart, finalChart;

const log = msg => { const el = $('trainLog'); el.textContent += (el.textContent ? '\n' : '') + msg; el.scrollTop = el.scrollHeight; };
const statusLine = (id, cls, text) => { const el = $(id); el.className = cls; el.textContent = text; };
const selectedStudents = () => ($('allStudents').checked ? null : [...document.querySelectorAll('#studentList input:checked')].map(c => c.value));

// ---------- encoder ----------
async function refreshModelStatus() {
  if (await encoderCached()) {
    statusLine('modelStatus', 'status-ok', '✓  Encoder ready (browser cache)');
    $('downloadBtn').disabled = true; $('downloadBtn').textContent = '✓  Encoder ready';
  } else {
    statusLine('modelStatus', 'status-warn', '⚠  Not downloaded (45 MB). Training downloads it the first time.');
    $('downloadBtn').disabled = false; $('downloadBtn').textContent = '⬇  Download Encoder (once)';
  }
}

async function startDownload() {
  $('downloadBtn').disabled = true; $('downloadBtn').textContent = 'Downloading…';
  try { await loadEncoder(t => { $('modelStatus').textContent = t; }); }
  catch (e) { statusLine('modelStatus', 'status-err', `✗  Download failed: ${e.message}`); $('downloadBtn').disabled = false; $('downloadBtn').textContent = '⬇  Download Encoder (once)'; return; }
  refreshModelStatus();
}

// ---------- dataset ----------
async function refresh(ask = false) {
  refreshModelStatus();
  const folder = currentFolder();
  $('trainFolderBtn').textContent = folder ? `📂  ${folder.name}` : '📂  Choose Data Folder';
  let readable = folder && (await canRead(folder));
  if (folder && !readable && ask) readable = await ensureWritable(folder);
  state.subjects = readable ? await discoverRawSubjects(folder) : [];
  const list = $('studentList');
  list.replaceChildren(...state.subjects.map(s => {
    const label = document.createElement('label'); label.className = 'check';
    const cb = Object.assign(document.createElement('input'), { type: 'checkbox', value: s.name, checked: true });
    cb.onchange = updateStatus;
    label.append(cb, ` ${s.name}`);
    return label;
  }));
  if (!folder) $('trainMsg').textContent = 'Choose the folder your samples are saved in (the same one the Collect tab uses).';
  else if (!readable) $('trainMsg').textContent = 'Click Refresh to allow this page to read the data folder.';
  else $('trainMsg').textContent = 'Training uses the raw recordings (sample_NNN_raw.npy) the Collect tab saves with each sample.';
  updateStatus();
}

function updateStatus() {
  const counts = rawCounts(state.subjects, selectedStudents());
  const nClasses = Object.keys(counts).length, nSamples = Object.values(counts).reduce((a, b) => a + b, 0);
  const ready = nClasses >= MIN_CLASSES && nSamples >= MIN_SAMPLES;
  statusLine('trainClasses', nClasses >= MIN_CLASSES ? 'status-ok' : 'status-err',
    nClasses >= MIN_CLASSES ? `✓  ${nClasses} gesture classes: ${Object.keys(counts).sort().join(', ')}` : `✗  ${nClasses} gesture classes (need ${MIN_CLASSES})`);
  statusLine('trainSamples', nSamples >= MIN_SAMPLES ? 'status-ok' : 'status-err',
    nSamples >= MIN_SAMPLES ? `✓  ${nSamples} recordings` : `✗  ${nSamples} recordings (need ${MIN_SAMPLES})`);
  statusLine('trainReady', ready ? 'status-ok' : 'status-warn', ready ? '✓  Ready to train' : 'Collect more data to unlock training');
  $('trainBtn').disabled = !ready || Boolean(state.worker);
}

// ---------- training ----------
async function startTraining() {
  const folder = currentFolder();
  if (!folder || !(await ensureWritable(folder))) { log('✗ Allow access to the data folder first.'); return; }
  const filter = selectedStudents();
  const subjects = state.subjects.filter(s => !filter || filter.includes(s.name));
  const names = subjects.map(s => s.name).sort();
  let baseName = names.length ? names.join('_') : 'all_students';
  if (baseName.length > 60) baseName = baseName.slice(0, 60);
  const models = await subfolder(folder, ['models'], true);
  const existing = new Set((await listNames(models)).dirs);
  let version = 1;
  while (existing.has(`${baseName}_v${version}`)) version++;
  const outName = `${baseName}_v${version}`;

  state.check = []; state.final = []; state.phase = '';
  checkChart.clear(); finalChart.clear();
  checkChart.setTitle('Check run loss'); finalChart.setTitle('Final run loss');
  $('trainLog').textContent = '';
  log('Starting training...');
  state.start = performance.now();
  $('trainTimer').textContent = '⏱  0s elapsed   ·   starting…';
  state.timer = setInterval(tickElapsed, 1000);
  $('trainBtn').hidden = true; $('stopTrainBtn').hidden = false;

  try {
    if (!subjects.length) throw new Error('None of the selected students have any recordings.');
    const encoder = await loadEncoder(t => { $('modelStatus').textContent = t; });
    refreshModelStatus();
    log(`Encoder: ${encoder.path} (ResNet-18, Doppler SSL)`);

    const classNames = [...new Set(subjects.flatMap(s => s.gestures.map(g => g.gesture)))].sort();
    log(`Classes (${classNames.length}): ${pyList(classNames)}`);
    const clips = [], student = [];
    for (const s of subjects) for (const g of s.gestures) for (const r of g.raws) {
      clips.push({ file: await (await g.dir.getFileHandle(r)).getFile(), label: classNames.indexOf(g.gesture), maxSpeed: g.maxSpeed });
      student.push(s.name);
    }
    const speeds = [...new Set(clips.map(c => c.maxSpeed.toFixed(3)))];
    log(`Recordings: ${clips.length}  ·  speed range ±${speeds.join(' / ±')} m/s (from each folder's chirp)`);

    // holdout: held-out students (the package's mask), one student: 20% per gesture, 0: none
    const nVal = Number($('valSubjects').value) || 0;
    let holdout = null;
    state.runs = 1;
    if (nVal > 0 && names.length >= 2) {
      const split = splitSubjects(names, nVal, SEED);
      log(`Held-out students: ${pyList(split.val)}  ·  training students: ${pyList(split.train)}`);
      holdout = student.map(n => split.val.includes(n));
      const missing = classNames.filter(c => !clips.some((cl, i) => holdout[i] && classNames[cl.label] === c));
      if (missing.length) log(`⚠  The held-out students have no recordings of ${pyList(missing)}; the check does not score those.`);
      state.runs = 2;
    } else if (nVal > 0) {
      log('One student: 20% of each gesture\'s recordings are held out for the check.');
      holdout = 0.2;
      state.runs = 2;
    } else log('No check run (held-out students: 0).');
    log(`Recipe: ${RECIPE.steps} steps, AdamW (encoder lr ${RECIPE.lr}, head lr ${RECIPE.head_lr}), batch ${RECIPE.batch}, weight decay ${RECIPE.weight_decay}, label smoothing ${RECIPE.label_smoothing}, seed ${RECIPE.seed}`);

    const worker = new Worker(new URL('../ssl/worker.js', import.meta.url), { type: 'module' });
    state.worker = worker;
    worker.onmessage = async ({ data }) => {
      if (data.type === 'log') log(data.msg);
      else if (data.type === 'progress') { state.phase = `preparing recordings ${data.done}/${data.total}`; tickElapsed(); }
      else if (data.type === 'step') onStep(data);
      else if (data.type === 'error') finish(`\n✗ Error: ${explainError(data.message.split('\n')[0])}`, '✗  Failed after ');
      else if (data.type === 'done') {
        if (data.stopped) { finish('\nStopped. Nothing was saved.', '■  Stopped after '); return; }
        try {
          showReport(data.report);
          const out = await subfolder(models, [outName], true);
          for (const [name, content] of Object.entries(data.files)) await writeFile(out, name, content);
          const where = `${folder.name}/models/${outName}`;
          log(`Model saved to: ${where}`);
          log(`Total time: ${fmtDur((performance.now() - state.start) / 1000)}`);
          finish(`\n✓ Training complete. Model saved to:\n${where}`, '✓  Trained in ');
        } catch (e) { finish(`\n✗ Error: could not save the model: ${e.message}`, '✗  Failed after '); }
      }
    };
    worker.onerror = e => finish(`\n✗ Error: ${e.message || 'the training worker failed to start'}`, '✗  Failed after ');
    worker.postMessage({ type: 'train', encoder, clips, classNames, holdout }, [encoder.weights]);
  } catch (e) {
    finish(`\n✗ Error: ${e.message}`, '✗  Failed after ');
  }
}

function onStep({ run, step, steps, loss }) {
  const series = run === 'check' ? state.check : state.final;
  series.push(loss);
  const chart = run === 'check' ? checkChart : finalChart;
  chart.set(0, series);
  chart.setTitle(`${run === 'check' ? 'Check run' : 'Final run'} loss   ·   step ${step}/${steps}   ·   ${loss.toFixed(3)}`);
  if (step % Math.max(1, Math.floor(steps / 5)) === 0) log(`  ${run} step ${step}/${steps} loss ${loss.toFixed(3)}`);
  state.phase = `${run === 'check' ? 'check run' : 'final run'}: step ${step}/${steps}`;
  tickElapsed();
}

function showReport(report) {
  const h = report?.heldout;
  if (!h) return;
  log(`\nHeld-out accuracy: ${(h.acc * 100).toFixed(1)}% on ${h.n} recordings (trained on ${h.n_train})`);
  for (const [g, a] of Object.entries(h.per_class)) log(`  ${g.padEnd(14)} ${(a * 100).toFixed(0)}%`);
  log('Confusion (rows: true gesture, columns: predicted):');
  const w = Math.max(...h.class_names.map(c => c.length), 5);
  log(`  ${''.padEnd(w)} ${h.class_names.map(c => c.slice(0, 6).padStart(6)).join(' ')}`);
  h.confusion.forEach((row, i) => log(`  ${h.class_names[i].padEnd(w)} ${row.map(v => String(v).padStart(6)).join(' ')}`));
}

function tickElapsed() {
  if (state.start === null) return;
  const elapsed = (performance.now() - state.start) / 1000;
  const done = state.check.length + state.final.length, total = RECIPE.steps * state.runs;
  const left = done > 0 ? `   ·   ~${fmtDur(elapsed / done * (total - done))} left` : '';
  $('trainTimer').textContent = `⏱  ${fmtDur(elapsed)} elapsed${left}${state.phase ? `   ·   ${state.phase}` : ''}`;
}

// A lost GPU (out of graphics memory, or the GPU process restarted) shows up
// as a WebGPU error that means nothing to a student; say what happened.
function explainError(msg) {
  if (/mapAsync|Instance reference|device (was |is )?lost|Device lost|out of memory|OOM/i.test(msg))
    return `The graphics processor ran out of memory and stopped (${msg}).\nClose other tabs and try again.`;
  return msg;
}

function finish(message, timerNote) {
  clearInterval(state.timer);
  if (state.start !== null) $('trainTimer').textContent = `${timerNote}${fmtDur((performance.now() - state.start) / 1000)}`;
  state.start = null;
  state.worker?.terminate(); state.worker = null;
  log(message);
  $('trainBtn').hidden = false; $('stopTrainBtn').hidden = true;
  updateStatus();
}

// ---------- wiring ----------
export function initTrain() {
  $('downloadBtn').onclick = startDownload;
  $('allStudents').onchange = $('selectStudents').onchange = () => { $('studentList').hidden = $('allStudents').checked; updateStatus(); };
  $('trainRefreshBtn').onclick = () => refresh(true);
  $('trainFolderBtn').onclick = async () => { if (!canChooseFolder()) return; try { setCurrentFolder(await chooseFolder()); } catch { /* closed */ } };
  $('trainBtn').onclick = startTraining;
  $('stopTrainBtn').onclick = () => { state.worker?.postMessage({ type: 'stop' }); log('Stopping after the current step...'); };
  checkChart = new LineChart($('scoreChart'), { title: 'Check run loss', xLabel: 'Step', series: [{ name: 'Loss (without the held-out students)', color: '#f39c12', marker: 'none' }] });
  finalChart = new LineChart($('lossChart'), { title: 'Final run loss', xLabel: 'Step', series: [{ name: 'Loss (all recordings)', color: '#2ecc71', marker: 'none' }] });
  let hint = 0;
  $('trainHint').textContent = HINTS[0];
  setInterval(() => { hint = (hint + 1) % HINTS.length; $('trainHint').textContent = HINTS[hint]; }, 6000);
  onFolderChange(() => refresh().catch(() => {}));
}

export function showTrain() { refresh().catch(() => {}); checkChart.draw(); finalChart.draw(); }
