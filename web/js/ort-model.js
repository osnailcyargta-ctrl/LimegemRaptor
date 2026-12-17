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

  // Hard-stop: terminate the worker and reject everything pending. Used by the
  // UI watchdog when a generation wedges instead of progressing.
  abort(reason) {
    const msg = reason || "aborted by watchdog";
    if (this.worker) { try { this.worker.terminate(); } catch (e) {} this.worker = null; }
    this.ready = false;
    if (this._loadReject) { const r = this._loadReject; this._loadReject = null; r(new Error(msg)); }
    if (this._handlers) for (const h of [...this._handlers]) {
      this._handlers.delete(h);
      h({ data: { type: "error", message: msg } });
    }
    this.statusCb({ stage: "model", msg: "generation aborted: " + msg });
  }

  async load(prefillUrl, decodeUrl, tokenizerUrl, wasmPaths) {
    this.statusCb({ stage: "model", msg: "fetching tokenizer..." });
    const tokData = await (await fetch(tokenizerUrl)).json();
    // The WORKER fetches the graph URLs itself. Relative URLs would resolve
    // against the worker script (js/worker.js) instead of the page, turning
    // "model/x.onnx" into "js/model/x.onnx" → 404 → session never created.
    // Absolutize against the page so both local and Pages hosting work.
    const abs = (u) => { try { return new URL(u, location.href).href; } catch (e) { return u; } };
    return this.loadFromBuffers(tokData, null, null, abs(prefillUrl), abs(decodeUrl), wasmPaths);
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
        this.statusCb({ stage: "model", msg: "model ready (fp16 KV-cache graphs, WASM EP in worker)" });
        const r = this._loadResolve;
        this._loadResolve = null;
        if (r) r();
      } else if (msg.type === "progress" || msg.type === "tokens") {
        // forward generation events to the pending generate() handler. Before
        // v0.3.1 these were silently dropped here — the worker finished the
        // whole generation but the UI never received it ("generating…" forever).
        for (const h of this._handlers) h(ev);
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
    // exact training format: <bos> <prompt> prompt <eos> <code>.
    // v0.5.0: prompts cap at 96 tokens — the v3 corpus prompts average 79
    // tokens, so 96 keeps essentially every prompt intact, and 96 + 1080
    // generated stays inside pos_emb 1216 with margin.
    let text = String(prompt);
    let ids = this.tok.encodeWithMarkers("<bos><prompt> " + text + "<eos><code>");
    if (ids.length > 96) {
      const words = text.split(/\s+/);
      while (words.length > 3) {
        words.pop();
        text = words.join(" ");
        ids = this.tok.encodeWithMarkers("<bos><prompt> " + text + "<eos><code>");
        if (ids.length <= 96) break;
      }
    }
    return ids;
  }
  buildFixIds(errText, code) {
    // v0.5.0 repair format: error + a SHORT program head (~550 chars in
    // training). The old 2000-char head overflowed pos_emb 1216 once the
    // 1120-token reply was added, so repairs came back truncated mid-program.
    if (code && code.length > 600) code = code.slice(0, 600) + "\n// ... (truncated)";
    return this.tok.encodeWithMarkers("<bos><prompt> Fix this LimeScript program. It fails with error: " + errText + "\n\n" + code + "<eos><code>");
  }

  generate(ids, { maxNew = 230, temperature = 0.4, topK = 25, onToken } = {}) {
    return new Promise((resolve, reject) => {
      const handler = (ev) => {
        const msg = ev.data;
        if (msg.type === "progress" && onToken) {
          onToken("", "", false, msg.tokens, msg.elapsed, msg.ids || null);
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
