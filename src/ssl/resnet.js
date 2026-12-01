// The network of the team's Doppler SSL package (radar_gesture 1.0.0,
// reference/doppler_ssl_package/radar_gesture/model.py) in TensorFlow.js:
// torchvision's ResNet-18 with a 1-channel 7x7 first convolution and no fc
// layer (512 features), and the cosine classifier head
//   logits = scale * normalize(features) @ normalize(w).T   (scale 10).
// Weights keep PyTorch's names (net.*, head.w) and come from / go to the same
// safetensors files the package reads and writes, batch-norm running
// statistics and num_batches_tracked included. Layout: NHWC inside, so
// convolution weights are transposed from PyTorch's OIHW to HWIO.
// Batch norm (eps 1e-5, momentum 0.1) as torch.nn.BatchNorm2d: in training it
// normalises with the batch's biased variance and updates the running
// variance with the unbiased one.

export const BN_EPS = 1e-5, BN_MOMENTUM = 0.1, FEATURE_DIM = 512, HEAD_SCALE = 10.0;

// torchvision resnet18: [name, in, out, stride, downsample]
const BLOCKS = [];
for (const [layer, cin, cout, stride] of [[1, 64, 64, 1], [2, 64, 128, 2], [3, 128, 256, 2], [4, 256, 512, 2]])
  for (const b of [0, 1]) BLOCKS.push({ name: `net.layer${layer}.${b}`, stride: b === 0 ? stride : 1, down: b === 0 && (stride !== 1 || cin !== cout) });

const BN_NAMES = ['net.bn1', ...BLOCKS.flatMap(b => [`${b.name}.bn1`, `${b.name}.bn2`, ...(b.down ? [`${b.name}.downsample.1`] : [])])];
const CONV_NAMES = ['net.conv1', ...BLOCKS.flatMap(b => [`${b.name}.conv1`, `${b.name}.conv2`, ...(b.down ? [`${b.name}.downsample.0`] : [])])];

// Trainable parameters in the order of PyTorch's model.net.parameters() (the
// order does not change the result; it keeps logs and checks readable)
export const BACKBONE_PARAMS = [];
{
  const push = (...n) => BACKBONE_PARAMS.push(...n);
  push('net.conv1.weight', 'net.bn1.weight', 'net.bn1.bias');
  for (const b of BLOCKS) {
    push(`${b.name}.conv1.weight`, `${b.name}.bn1.weight`, `${b.name}.bn1.bias`, `${b.name}.conv2.weight`, `${b.name}.bn2.weight`, `${b.name}.bn2.bias`);
    if (b.down) push(`${b.name}.downsample.0.weight`, `${b.name}.downsample.1.weight`, `${b.name}.downsample.1.bias`);
  }
}

const oihwToHwio = (tf, t) => tf.transpose(tf.tensor(t.data, t.shape), [2, 3, 1, 0]);

// tensors: Map from readSafetensors (an encoder folder: net.* only; a
// fine-tuned folder: net.* and head.w). classes: the gesture names (the head
// is zeros until finetune sets it, as GestureModel.set_classes does).
export function loadNetwork(tf, tensors, classes) {
  const get = n => { const t = tensors.get(n); if (!t) throw new Error(`The model file has no ${n}`); return t; };
  const vars = new Map(), stats = new Map();
  for (const c of CONV_NAMES) vars.set(`${c}.weight`, tf.variable(oihwToHwio(tf, get(`${c}.weight`)), true, `${c}.weight`));
  for (const b of BN_NAMES) {
    vars.set(`${b}.weight`, tf.variable(tf.tensor(get(`${b}.weight`).data), true, `${b}.weight`));
    vars.set(`${b}.bias`, tf.variable(tf.tensor(get(`${b}.bias`).data), true, `${b}.bias`));
    const nbt = tensors.get(`${b}.num_batches_tracked`);
    stats.set(b, {
      mean: tf.variable(tf.tensor(get(`${b}.running_mean`).data), false, `${b}.running_mean`),
      var: tf.variable(tf.tensor(get(`${b}.running_var`).data), false, `${b}.running_var`),
      tracked: nbt ? Number(nbt.data[0]) : 0,
    });
  }
  const headT = tensors.get('head.w');
  const head = headT ? tf.tensor(headT.data, headT.shape) : tf.zeros([Math.max(classes.length, 1), FEATURE_DIM]);
  vars.set('head.w', tf.variable(head, true, 'head.w'));
  return { vars, stats, classes: [...classes], headScale: HEAD_SCALE };
}

export function disposeNetwork(net) {
  if (!net) return;
  for (const v of net.vars.values()) v.dispose();
  for (const s of net.stats.values()) { s.mean.dispose(); s.var.dispose(); }
}

// Batch norm. training: batch statistics, recorded in `updates` for the
// running statistics; otherwise the running statistics.
function batchNorm(tf, net, name, x, training, updates) {
  const w = net.vars.get(`${name}.weight`), b = net.vars.get(`${name}.bias`);
  if (!training) {
    const s = net.stats.get(name);
    return tf.add(tf.mul(tf.sub(x, s.mean), tf.mul(tf.rsqrt(tf.add(s.var, BN_EPS)), w)), b);
  }
  const { mean, variance } = tf.moments(x, [0, 1, 2]);
  updates.push({ name, mean: tf.keep(mean), variance: tf.keep(variance), n: x.shape[0] * x.shape[1] * x.shape[2] });
  return tf.add(tf.mul(tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, BN_EPS))), w), b);
}

const conv = (tf, net, name, x, stride, pad) => tf.conv2d(x, net.vars.get(`${name}.weight`), stride, pad);

// x: NHWC [B, 128, 128, 1] -> features [B, 512]
export function features(tf, net, x, training = false, updates = []) {
  let h = conv(tf, net, 'net.conv1', x, 2, 3);
  h = tf.relu(batchNorm(tf, net, 'net.bn1', h, training, updates));
  h = tf.maxPool(h, 3, 2, 1);
  for (const blk of BLOCKS) {
    let out = tf.relu(batchNorm(tf, net, `${blk.name}.bn1`, conv(tf, net, `${blk.name}.conv1`, h, blk.stride, 1), training, updates));
    out = batchNorm(tf, net, `${blk.name}.bn2`, conv(tf, net, `${blk.name}.conv2`, out, 1, 1), training, updates);
    const identity = blk.down ? batchNorm(tf, net, `${blk.name}.downsample.1`, conv(tf, net, `${blk.name}.downsample.0`, h, blk.stride, 0), training, updates) : h;
    h = tf.relu(tf.add(out, identity));
  }
  return tf.mean(h, [1, 2]);                                   // adaptive average pool to 1 x 1, flatten
}

// F.normalize(x, dim=1): x / max(||x||, 1e-12)
const l2normalize = (tf, x) => tf.div(x, tf.maximum(tf.norm(x, 2, 1, true), 1e-12));

// CosHead
export function headLogits(tf, net, f) {
  return tf.mul(net.headScale, tf.matMul(l2normalize(tf, f), l2normalize(tf, net.vars.get('head.w')), false, true));
}

export function logits(tf, net, x, training = false, updates = []) {
  return headLogits(tf, net, features(tf, net, x, training, updates));
}

// After a training forward pass: running = (1 - momentum) * running +
// momentum * batch statistic (unbiased variance), num_batches_tracked + 1
export function applyBnUpdates(tf, net, updates) {
  for (const u of updates) {
    const s = net.stats.get(u.name);
    tf.tidy(() => {
      s.mean.assign(tf.add(tf.mul(s.mean, 1 - BN_MOMENTUM), tf.mul(u.mean, BN_MOMENTUM)));
      s.var.assign(tf.add(tf.mul(s.var, 1 - BN_MOMENTUM), tf.mul(tf.mul(u.variance, u.n / (u.n - 1)), BN_MOMENTUM)));
    });
    s.tracked += 1;
    u.mean.dispose(); u.variance.dispose();
  }
}

// model.state_dict() as PyTorch names it, PyTorch layout: Map name -> { shape, data }
export async function stateDict(tf, net) {
  const out = new Map();
  const put = async (name, t, toTorch) => {
    const v = toTorch ? tf.transpose(t, [3, 2, 0, 1]) : t;
    out.set(name, { shape: v.shape, data: Float32Array.from(await v.data()) });
    if (toTorch) v.dispose();
  };
  for (const c of CONV_NAMES) await put(`${c}.weight`, net.vars.get(`${c}.weight`), true);
  for (const b of BN_NAMES) {
    const s = net.stats.get(b);
    await put(`${b}.weight`, net.vars.get(`${b}.weight`));
    await put(`${b}.bias`, net.vars.get(`${b}.bias`));
    await put(`${b}.running_mean`, s.mean);
    await put(`${b}.running_var`, s.var);
    out.set(`${b}.num_batches_tracked`, { shape: [], data: BigInt64Array.of(BigInt(s.tracked)) });
  }
  await put('head.w', net.vars.get('head.w'));
  return out;
}
