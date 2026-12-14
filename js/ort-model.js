// LimegemRaptor - ONNX model session + autoregressive sampling (onnxruntime-web)
// The Transformer runs fully in the browser via WebAssembly. No server, no paid API.

import { LimeTokenizer } from "./tokenizer.js";

export class ModelRunner {
  constructor(statusCb) {
    this.statusCb = statusCb || (() => {});
    this.session = null;
    this.tok = null;
    this.ready = false;
    this.maxSeq = 512;
  }

  async load(modelUrl, tokenizerUrl) {
    const ort = window.ort;
    this.statusCb({ stage: "model", msg: "fetching tokenizer..." });
    const tokData = await (await fetch(tokenizerUrl)).json();
    this.tok = new LimeTokenizer(tokData);
    this.statusCb({ stage: "model", msg: "tokenizer ready (vocab " + this.tok.vocab.size + ")" });

    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
    ort.env.wasm.simd = true;
    this.statusCb({ stage: "model", msg: "creating inference session..." });
    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    this.ready = true;
    this.statusCb({ stage: "model", msg: "model ready (int8 quantized, WASM EP)" });
  }

  buildPromptIds(prompt) {
    return this.tok.encodeWithMarkers("<bos><prompt> " + prompt + " <code>");
  }
  buildFixIds(errText, code) {
    return this.tok.encodeWithMarkers("<bos><prompt> Fix this LimeScript program. It fails with error: " + errText + "\n\n" + code + " <code>");
  }

  // stream tokens; onToken(pieceText, fullText, done)
  async generate(ids, { maxNew = 300, temperature = 0.55, topK = 30, onToken } = {}) {
    const ort = window.ort;
    const eos = this.tok.specialIds["<eos>"];
    let ctx = ids.slice();
    const generated = [];
    for (let step = 0; step < maxNew; step++) {
      const crop = ctx.length > this.maxSeq ? ctx.slice(ctx.length - this.maxSeq) : ctx;
      const feeds = { input_ids: new ort.Tensor("int64", BigInt64Array.from(crop, BigInt), [1, crop.length]) };
      const results = await this.session.run(feeds);
      const logits = results.logits.data; // [1, seq, vocab]
      const vocab = this.tok.vocab.size;
      const last = logits.length - vocab;
      let next = sampleLogits(logits.subarray(last), temperature, topK);
      if (next === eos) break;
      ctx.push(next);
      generated.push(next);
      if (onToken) {
        const piece = this.tok.decode([next]);
        onToken(piece, this.tok.decode(generated), false);
      }
    }
    let text = this.tok.decode(generated);
    text = text.replace(/<eos>|<pad>/g, "").trim();
    if (onToken) onToken("", text, true);
    return text;
  }
}

function sampleLogits(logits, temperature, topK) {
  const n = logits.length;
  const scaled = new Float64Array(n);
  const t = Math.max(temperature, 1e-6);
  let maxv = -Infinity;
  for (let i = 0; i < n; i++) {
    scaled[i] = logits[i] / t;
    if (scaled[i] > maxv) maxv = scaled[i];
  }
  // top-k
  const idx = [...Array(n).keys()];
  idx.sort((a, b) => scaled[b] - scaled[a]);
  const keep = Math.min(topK, n);
  const allowed = new Set(idx.slice(0, keep));
  const probs = new Float64Array(n);
  let sum = 0;
  for (const i of allowed) {
    probs[i] = Math.exp(scaled[i] - maxv);
    sum += probs[i];
  }
  let r = Math.random() * sum;
  for (const i of allowed) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return idx[0];
}
