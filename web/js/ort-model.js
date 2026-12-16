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
    return this.loadFromBuffers(tokData, null, null, prefillUrl, decodeUrl, wasmPaths);
  }

  // Loads a tokenizer from a parsed object and the two ONNX graphs either from
  // URLs (bundled / remote model) or from ArrayBuffers (uploaded zip model).
  async loadFromBuffers(tokData, prefillBuf, decodeBuf, prefillUrl, decodeUrl, wasmPaths) {
    if (!tokData || !Array.isArray(tokData.vocab)) {
      throw new Error("invalid tokenizer.json: missing vocab array");
    }
    this.tok = new LimeTokenizer(tokData);
    this.statusCb({ stage: "model", msg: "tokenizer ready (vocab " + this.tok.vocab.size + ")" });

    if (this.worker) this.worker.terminate();
    this.worker = new Worker("js/worker.js");
    this.statusCb({ stage: "model", msg: "creating inference sessions..." });
    this._handlers = new Set();
    this.worker.onmessage = (ev) => {
      const msg = ev.data;
      if (msg.type === "status") {
        this.statusCb({ stage: "model", msg: msg.msg });
      } else if (msg.type === "loaded") {
        this.ready = true;
        this.statusCb({ stage: "model", msg: "model ready (int8 KV-cache graphs, WASM EP in worker)" });
        const r = this._loadResolve;
        this._loadResolve = null;
        if (r) r();
      } else if (msg.type === "error") {
        if (!this.ready) {
          this.statusCb({ stage: "model", msg: "error: " + msg.message });
          const r = this._loadReject;
          this._loadReject = null;
          if (r) r(new Error(msg.message));
        } else {
          for (const h of this._handlers) h(ev);
        }
      }
    };
    // The worker answers with {type:"loaded"} (resolved) or {type:"error"}
    // (rejected). v0.2.0 regressed here with an `await done` on an undefined
    // identifier — fixed in v0.3.0 by awaiting a real promise wired to the
    // message handlers below.
    const done = new Promise((resolve, reject) => {
      this._loadResolve = resolve;
      this._loadReject = reject;
    });
    if (prefillBuf && decodeBuf) {
      this.worker.postMessage({ type: "loadBuffers", prefillBuf, decodeBuf, wasmPaths });
    } else {
      this.worker.postMessage({ type: "load", prefillUrl, decodeUrl, wasmPaths });
    }
    await done;
    return this.tok;
  }

  async loadUploaded(tokData, prefillBuf, decodeBuf, wasmPaths, label) {
    this.ready = false;
    await this.loadFromBuffers(tokData, prefillBuf, decodeBuf, null, null, wasmPaths);
    this.statusCb({ stage: "model", msg: "model ready — uploaded model: " + (label || "custom zip") });
  }

  buildPromptIds(prompt) {
    // exact training format: <bos> <prompt> prompt <eos> <code> (no extra
    // trailing space tokens — the model never saw them)
    return this.tok.encodeWithMarkers("<bos><prompt> " + prompt + "<eos><code>");
  }
  buildFixIds(errText, code) {
    // keep the whole context inside max_pos=512 so the error stays visible:
    // training fix pairs used codes up to ~900 chars; cap here too.
    if (code && code.length > 1200) code = code.slice(0, 1200) + "\n// ... (truncated)";
    return this.tok.encodeWithMarkers("<bos><prompt> Fix this LimeScript program. It fails with error: " + errText + "\n\n" + code + "<eos><code>");
  }

  generate(ids, { maxNew = 230, temperature = 0.4, topK = 25, onToken } = {}) {
    return new Promise((resolve, reject) => {
      const handler = (ev) => {
        const msg = ev.data;
        if (msg.type === "progress" && onToken) {
          onToken("", "", false, msg.tokens, msg.elapsed);
        } else if (msg.type === "tokens") {
          this._handlers.delete(handler);
          const text = this.tok.decode(msg.tokens).replace(/<eos>|<pad>/g, "").trim();
          if (onToken) onToken("", text, true, msg.tokens, msg.elapsed);
          resolve(text);
        } else if (msg.type === "error") {
          this._handlers.delete(handler);
          reject(new Error(msg.message));
        }
      };
      this._handlers.add(handler);
      this.worker.postMessage({ type: "generate", ids, maxNew, temperature, topK });
    });
  }

}
