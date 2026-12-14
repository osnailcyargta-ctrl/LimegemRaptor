// LimegemRaptor - main-thread facade for the inference worker.
// The heavy ONNX graphs (prefill + KV-cache decode) run inside a Web Worker so
// the UI can never block. Tokenization stays on the main thread (fast, cached).

import { LimeTokenizer } from "./tokenizer.js";

export class ModelRunner {
  constructor(statusCb) {
    this.statusCb = statusCb || (() => {});
    this.tok = null;
    this.ready = false;
    this.worker = null;
    this.genId = 0;
    this.pending = null;
  }

  async load(prefillUrl, decodeUrl, tokenizerUrl, wasmPaths) {
    this.statusCb({ stage: "model", msg: "fetching tokenizer..." });
    const tokData = await (await fetch(tokenizerUrl)).json();
    this.tok = new LimeTokenizer(tokData);
    this.statusCb({ stage: "model", msg: "tokenizer ready (vocab " + this.tok.vocab.size + ")" });

    this.worker = new Worker("js/worker.js");
    this.statusCb({ stage: "model", msg: "creating inference sessions..." });
    const done = new Promise((resolve, reject) => { this.pendingResolve = resolve; this.pendingReject = reject; });
    this.worker.onmessage = (ev) => {
      const msg = ev.data;
      if (msg.type === "status") {
        this.statusCb({ stage: "model", msg: msg.msg });
      } else if (msg.type === "loaded") {
        this.ready = true;
        this.statusCb({ stage: "model", msg: "model ready (int8 KV-cache graphs, WASM EP in worker)" });
        if (this.pendingResolve) this.pendingResolve();
      } else if (msg.type === "error") {
        this.statusCb({ stage: "model", msg: "error: " + msg.message });
        if (this.pendingReject) this.pendingReject(new Error(msg.message));
      } else if (msg.type === "tokens" && this.pending) {
        const p = this.pending;
        this.pending = null;
        const text = this.tok.decode(msg.tokens).replace(/<eos>|<pad>/g, "").trim();
        p.resolve(text);
      }
    };
    this.worker.postMessage({ type: "load", prefillUrl, decodeUrl, wasmPaths });
    await done;
  }

  buildPromptIds(prompt) {
    return this.tok.encodeWithMarkers("<bos><prompt> " + prompt + " <eos><code>");
  }
  buildFixIds(errText, code) {
    return this.tok.encodeWithMarkers("<bos><prompt> Fix this LimeScript program. It fails with error: " + errText + "\n\n" + code + " <eos><code>");
  }

  generate(ids, { maxNew = 230, temperature = 0.4, topK = 25, onToken } = {}) {
    const genId = ++this.genId;
    const handler = (ev) => {
      const msg = ev.data;
      if (msg.type === "progress" && onToken) {
        // incremental preview is decoded on the fly via token count only
        onToken("", "", false, msg.tokens, msg.elapsed);
      } else if (msg.type === "tokens") {
        this.worker.removeEventListener("message", handler);
        const text = this.tok.decode(msg.tokens).replace(/<eos>|<pad>/g, "").trim();
        if (onToken) onToken("", text, true, msg.tokens, msg.elapsed);
        if (this.pending) { const p = this.pending; this.pending = null; p.resolve(text); }
      } else if (msg.type === "error") {
        this.worker.removeEventListener("message", handler);
        if (this.pending) { const p = this.pending; this.pending = null; p.reject(new Error(msg.message)); }
      }
    };
    this.worker.addEventListener("message", handler);
    const promise = new Promise((resolve, reject) => { this.pending = { resolve, reject }; });
    this.worker.postMessage({ type: "generate", ids, maxNew, temperature, topK });
    return promise;
  }
}
