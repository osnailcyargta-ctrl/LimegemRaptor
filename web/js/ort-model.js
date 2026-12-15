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
    this.worker.postMessage({ type: "load", prefillUrl, decodeUrl, wasmPaths });
    await done;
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
