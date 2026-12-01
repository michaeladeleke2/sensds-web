// PyTorch's CPU random number generator (at::CPUGeneratorImpl: mt19937 seeded
// with torch.manual_seed / Generator().manual_seed) and the draws the Doppler
// SSL package's fine-tuning makes with it (ATen DistributionsHelper.h,
// TransformationHelper.h, serial CPU kernels):
//   randint(low, high, n): (random() % range) + low, 32-bit draws
//   rand(n), uniform_(from, to) for float32: 24 random bits * 2**-24 in
//     double, x * (to - from) + from with from / to as float32
// With these the web draws the same batches and augmentations as the package
// does on a CPU (tests/ssl.test.js checks them against PyTorch).

export class TorchGenerator {
  constructor(seed = 0) {
    this.mt = new Uint32Array(624);
    this.mt[0] = Number(BigInt(seed) & 0xFFFFFFFFn);
    for (let i = 1; i < 624; i++) {
      const prev = this.mt[i - 1] ^ (this.mt[i - 1] >>> 30);
      this.mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
    }
    this.index = 624;
  }

  // mt19937 32-bit output
  random() {
    const mt = this.mt;
    if (this.index >= 624) {
      for (let i = 0; i < 624; i++) {
        const y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7fffffff);
        mt[i] = mt[(i + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.index = 0;
    }
    let y = mt[this.index++];
    y ^= y >>> 11;
    y = (y ^ ((y << 7) & 0x9d2c5680)) >>> 0;
    y = (y ^ ((y << 15) & 0xefc60000)) >>> 0;
    y ^= y >>> 18;
    return y >>> 0;
  }

  // torch.randint(low, high, (n,)) for int64 with a range below 2**32
  randint(low, high, n) {
    const range = high - low, out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = (this.random() % range) + low;
    return out;
  }

  // float32 uniform on [from, to): torch.rand(n) is uniform(n, 0, 1)
  uniform(n, from = 0, to = 1) {
    const f = Math.fround(from), t = Math.fround(to), span = Math.fround(t - f), out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = ((this.random() & 0xFFFFFF) * 2 ** -24) * span + f;
    return out;
  }

  rand(n) { return this.uniform(n, 0, 1); }
}
