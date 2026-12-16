// LimegemRaptor - inference worker: runs the KV-cache ONNX graphs off the main
// thread so the UI can never wedge, no matter how heavy a session.run is.
// Classic worker + importScripts (ort.min.js is UMD).
importScripts('../vendor/ort.min.js');

let prefillSession = null;
let decodeSession = null;
const L = 8, H = 8, DH = 56;
const MAX_CTX = 1216;  // match fine-tuned pos_emb (v0.4.0); was 512 — full games need the room

function causalMask(T, P) {
  const total = P + T;
  const data = new Float32Array(T * total);
  for (let i = 0; i < T; i++) {
    for (let j = 0; j < total; j++) {
      data[i * total + j] = j > P + i ? -1e9 : 0;
    }
  }
  return new ort.Tensor('float32', data, [1, 1, T, total]);
}

function trimCache(tensor, newLen) {
  const [l2, two, b, h, p, dh] = tensor.dims;
  const src = tensor.data;
  const out = new Float32Array(l2 * two * b * h * newLen * dh);
  let o = 0;
  for (let l = 0; l < l2; l++) {
    for (let k = 0; k < two; k++) {
      for (let bb = 0; bb < b; bb++) {
        for (let hh = 0; hh < h; hh++) {
          const start = ((((l * two + k) * b + bb) * h + hh) * p + (p - newLen)) * dh;
          out.set(src.subarray(start, start + dh), o);
          o += dh;
        }
      }
    }
  }
  return new ort.Tensor('float32', out, [l2, two, b, h, newLen, dh]);
}

function sampleLogits(logits, temperature, topK) {
  const n = logits.length;
  const t = Math.max(temperature, 1e-6);
  const scaled = new Float64Array(n);
  let maxv = -Infinity;
  for (let i = 0; i < n; i++) {
    scaled[i] = logits[i] / t;
    if (scaled[i] > maxv) maxv = scaled[i];
  }
  const idx = [...Array(n).keys()];
  idx.sort((a, b) => scaled[b] - scaled[a]);
  const keep = Math.min(topK, n);
  const probs = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < keep; i++) {
    probs[idx[i]] = Math.exp(scaled[idx[i]] - maxv);
    sum += probs[idx[i]];
  }
  let r = Math.random() * sum;
  for (let i = 0; i < keep; i++) {
    r -= probs[idx[i]];
    if (r <= 0) return idx[i];
  }
  return idx[0];
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'load' || msg.type === 'loadBuffers') {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = msg.wasmPaths;
      const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
      postMessage({ type: 'status', msg: 'creating prefill session...' });
      prefillSession = msg.type === 'loadBuffers'
        ? await ort.InferenceSession.create(new Uint8Array(msg.prefillBuf), opts)
        : await ort.InferenceSession.create(msg.prefillUrl, opts);
      postMessage({ type: 'status', msg: 'creating decode session...' });
      decodeSession = msg.type === 'loadBuffers'
        ? await ort.InferenceSession.create(new Uint8Array(msg.decodeBuf), opts)
        : await ort.InferenceSession.create(msg.decodeUrl, opts);
      postMessage({ type: 'loaded' });
      return;
    }
    if (msg.type === 'generate') {
      const { ids, maxNew, temperature, topK } = msg;
      const T = ids.length;
      const t0 = Date.now();
      const pre = await prefillSession.run({
        input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, T]),
        pos_ids: new ort.Tensor('int64', BigInt64Array.from({ length: T }, (_, i) => BigInt(i)), [1, T]),
        attn_mask: causalMask(T, 0),
      });
      let cache = pre.present;
      const vocab = pre.logits.dims[2];
      let next = sampleLogits(lastRow(pre.logits.data, vocab), temperature, topK);
      const generated = [];
      for (let step = 0; step < maxNew; step++) {
        if (next === 2) break; // <eos>
        generated.push(next);
        // repetition-spiral guard: two consecutive identical 12-grams means the
        // model has entered a death loop — cut there. (12-gram, not 8: legitimate
        // LimeScript repeats ~8-token windows all the time — blocks of similar
        // entities like sprite/size declarations — and the old 8-gram guard was
        // chopping valid programs after their 2nd-3rd entity block.)
        if (generated.length >= 24) {
          const n = generated.length;
          let loop = true;
          for (let i = 0; i < 12; i++) {
            if (generated[n - 24 + i] !== generated[n - 12 + i]) { loop = false; break; }
          }
          if (loop) { generated.length = n - 12; break; }
        }
        // progress every 2 tokens, carrying the ids generated so far — the main
        // thread decodes them incrementally to show the code in real time.
        if (generated.length % 2 === 0) {
          postMessage({ type: 'progress', tokens: generated.length, elapsed: Date.now() - t0, ids: generated.slice() });
        }
        const P = cache.dims[4];
        if (P + 1 >= MAX_CTX) break; // hard training-context bound: pos_ids 0..MAX_CTX-1
        let r = await decodeSession.run({
          input_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(next)]), [1, 1]),
          pos_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(P)]), [1, 1]),
          attn_mask: new ort.Tensor('float32', new Float32Array(P + 1), [1, 1, 1, P + 1]),
          cache: cache,
        });
        cache = r.present;
        if (cache.dims[4] > MAX_CTX) cache = trimCache(cache, MAX_CTX - 64);
        next = sampleLogits(lastRow(r.logits.data, vocab), temperature, topK);
      }
      postMessage({ type: 'tokens', tokens: generated, elapsed: Date.now() - t0 });
      return;
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message || e) });
  }
};

function lastRow(data, vocab) {
  return data.subarray(data.length - vocab);
}
