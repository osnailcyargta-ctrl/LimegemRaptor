// LimegemRaptor - ONNX model session + autoregressive sampling (onnxruntime-web)
// Uses a KV-cache ONNX graph: one prefill pass over the prompt, then cheap
// single-token decode steps. All inference is in-browser (WASM EP).

import { LimeTokenizer } from "./tokenizer.js";

export class ModelRunner {
  constructor(statusCb) {
    this.statusCb = statusCb || (() => {});
    this.session = null;
    this.tok = null;
    this.ready = false;
    this.maxCtx = 320; // matches the trained positional window
  }

  async load(modelUrl, tokenizerUrl) {
    const ort = window.ort;
    this.statusCb({ stage: "model", msg: "fetching tokenizer..." });
    const tokData = await (await fetch(tokenizerUrl)).json();
    this.tok = new LimeTokenizer(tokData);
    this.statusCb({ stage: "model", msg: "tokenizer ready (vocab " + this.tok.vocab.size + ")" });

    ort.env.wasm.numThreads = 1; // no COOP/COEP on Pages: single-threaded wasm
    ort.env.wasm.simd = true;
    this.statusCb({ stage: "model", msg: "creating inference session (KV-cache graph)..." });
    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    // matches the exported config: 8 layers, 8 heads, d_model 448
    this.layers = 8;
    this.heads = 8;
    this.headDim = 56;
    this.inputNames = this.session.inputNames;
    this.ready = true;
    this.statusCb({ stage: "model", msg: "model ready (int8 KV-cache graph, WASM EP)" });
  }

  buildPromptIds(prompt) {
    return this.tok.encodeWithMarkers("<bos><prompt> " + prompt + " <eos><code>");
  }
  buildFixIds(errText, code) {
    return this.tok.encodeWithMarkers("<bos><prompt> Fix this LimeScript program. It fails with error: " + errText + "\n\n" + code + " <eos><code>");
  }

  causalMask(T, P) {
    // [1,1,T,P+T] float; future positions blocked when T>1
    const total = P + T;
    const data = new Float32Array(T * total);
    for (let i = 0; i < T; i++) {
      for (let j = 0; j < total; j++) {
        data[i * total + j] = j > P + i ? -1e9 : 0;
      }
    }
    return new window.ort.Tensor("float32", data, [1, 1, T, total]);
  }

  emptyCache() {
    const ort = window.ort;
    // [L, 2, B, H, P, dh] with P=0 — but zero-size tensors can be finicky:
    // use P=0 shape with empty buffer; ORT handles it for Concat.
    const L = this.layers, H = this.heads, dh = this.headDim;
    return new ort.Tensor("float32", new Float32Array(0), [L, 2, 1, H, 0, dh]);
  }

  async generate(ids, { maxNew = 230, temperature = 0.4, topK = 25, onToken } = {}) {
    const ort = window.ort;
    const eos = this.tok.specialIds["<eos>"];
    const L = this.layers, H = this.heads, dh = this.headDim;
    let ctx = ids.slice();
    const generated = [];
    // prefill
    const T = ctx.length;
    const pos = new ort.Tensor("int64", BigInt64Array.from({ length: T }, (_, i) => BigInt(i)), [1, T]);
    const out = await this.session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ctx, BigInt), [1, T]),
      pos_ids: pos,
      attn_mask: this.causalMask(T, 0),
      cache: this.emptyCache(),
    });
    let cache = out.present;
    let logits = out.logits;
    let next = sampleLogits(lastRow(logits.data, this.tok.vocab.size), temperature, topK);
    let started = false;
    const t0 = performance.now();
    for (let step = 0; step < maxNew; step++) {
      if (next === eos) break;
      ctx.push(next);
      generated.push(next);
      if (onToken && generated.length % 3 === 0) {
        onToken("", this.tok.decode(generated), false);
      }
      const P = cache.dims[4];
      const r = await this.session.run({
        input_ids: new ort.Tensor("int64", BigInt64Array.from([BigInt(next)]), [1, 1]),
        pos_ids: new ort.Tensor("int64", BigInt64Array.from([BigInt(P)]), [1, 1]),
        attn_mask: this.allOnes(P + 1),
        cache: cache,
      });
      cache = r.present;
      // keep the cache bounded to the trained window by dropping old positions
      if (P > this.maxCtx) {
        const trimmed = trimCache(r.present, this.maxCtx - 64);
        cache = trimmed;
      }
      next = sampleLogits(lastRow(r.logits.data, this.tok.vocab.size), temperature, topK);
      if (!started && performance.now() - t0 > 3000) started = true;
    }
    let text = this.tok.decode(generated);
    text = text.replace(/<eos>|<pad>/g, "").trim();
    if (onToken) onToken("", text, true);
    return text;
  }

  allOnes(total) {
    return new window.ort.Tensor("float32", new Float32Array(total), [1, 1, 1, total]);
  }
}

function lastRow(data, vocab) {
  return data.subarray(data.length - vocab);
}

function trimCache(tensor, newLen) {
  // tensor dims [L,2,1,H,P,dh]; keep the LAST newLen positions
  const ort = window.ort;
  const [L, two, B, H, P, dh] = tensor.dims;
  const src = tensor.data;
  const out = new Float32Array(L * two * B * H * newLen * dh);
  const block = H * dh;
  let o = 0;
  for (let l = 0; l < L; l++) {
    for (let k = 0; k < two; k++) {
      for (let b = 0; b < B; b++) {
        for (let h = 0; h < H; h++) {
          const start = (((l * two + k) * B + b) * H + h) * P * dh + (P - newLen) * dh;
          out.set(src.subarray(start, start + dh), o);
          o += dh;
        }
      }
    }
  }
  return new ort.Tensor("float32", out, [L, 2, B, H, newLen, dh]);
}

function sampleLogits(logits, temperature, topK) {
  const n = logits.length;
  const t = Math.max(temperature, 1e-6);
  let maxv = -Infinity;
  const scaled = new Float64Array(n);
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
    const id = idx[i];
    probs[id] = Math.exp(scaled[id] - maxv);
    sum += probs[id];
  }
  let r = Math.random() * sum;
  for (let i = 0; i < keep; i++) {
    const id = idx[i];
    r -= probs[id];
    if (r <= 0) return id;
  }
  return idx[0];
}
