// LimegemRaptor - bring-your-own-model (zip upload) manager.
//
// Accepts a .zip containing:
//   tokenizer.json            (required)
//   model_prefill_*.onnx      (required) prefill graph
//   model_decode_*.onnx       (required) decode graph
//   config.json               (optional, validated when present)
//
// The bundle is validated, stored in IndexedDB (survives reloads) and loaded
// into the inference worker from in-memory buffers — nothing is uploaded to
// any server; the model never leaves the browser.

const DB_NAME = "limegemraptor";
const STORE = "models";
const KEY = "custom";

const REQUIRED_SPECIALS = ["<pad>", "<bos>", "<eos>", "<prompt>", "<code>", "<error>"];

function basename(path) {
  return path.split("/").pop().toLowerCase();
}

function isZip(buf) {
  const u8 = new Uint8Array(buf.slice(0, 2));
  return u8[0] === 0x50 && u8[1] === 0x4b;
}

function onnxHeaderOk(u8) {
  // ONNX is protobuf; every exported graph here starts with 0x08 (field 1 varint)
  return u8.length > 1024 * 1024 && u8[0] === 0x08;
}

export class ModelZipError extends Error {}

export class ModelZipStore {
  static openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(STORE)) req.result.createObjectStore(STORE);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  static async save(record) {
    const db = await this.openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, "readwrite");
      tx.objectStore(STORE).put(record, KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  }

  static async load() {
    const db = await this.openDb();
    const rec = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, "readonly");
      const r = tx.objectStore(STORE).get(KEY);
      r.onsuccess = () => resolve(r.result || null);
      r.onerror = () => reject(r.error);
    });
    db.close();
    return rec;
  }

  static async clear() {
    const db = await this.openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, "readwrite");
      tx.objectStore(STORE).delete(KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  }

  // Parse + validate a model zip from a File/Blob. Returns the record that can
  // be passed to ModelRunner.loadUploaded() and persisted with save().
  static async fromFile(file) {
    if (typeof JSZip === "undefined") throw new ModelZipError("jszip vendor script not loaded");
    const buf = await file.arrayBuffer();
    if (!isZip(buf)) throw new ModelZipError("not a zip archive (missing PK header)");
    let zip;
    try {
      zip = await JSZip.loadAsync(buf);
    } catch (e) {
      // JSZip throws a raw Error when the central directory is missing — the
      // classic signature of a truncated or corrupted download.
      throw new ModelZipError(
        "zip is corrupted or truncated (download probably did not finish) — re-download the file and try again"
      );
    }
    const entries = Object.values(zip.files).filter((e) => !e.dir);

    const tokEntry = entries.find((e) => basename(e.name) === "tokenizer.json");
    if (!tokEntry) throw new ModelZipError("tokenizer.json not found in zip");
    const prefillEntry = entries.find((e) => /^model_prefill.*\.onnx$/.test(basename(e.name)));
    const decodeEntry = entries.find((e) => /^model_decode.*\.onnx$/.test(basename(e.name)));
    if (!prefillEntry) throw new ModelZipError("prefill graph not found (expected a model_prefill_*.onnx entry)");
    if (!decodeEntry) throw new ModelZipError("decode graph not found (expected a model_decode_*.onnx entry)");

    const tokenizer = JSON.parse(await tokEntry.async("string"));
    if (!Array.isArray(tokenizer.vocab)) throw new ModelZipError("tokenizer.json: missing vocab array");
    if (!tokenizer.merges) throw new ModelZipError("tokenizer.json: missing merges");
    const vocab = tokenizer.vocab.map((p) => String(p));
    for (const s of REQUIRED_SPECIALS) {
      if (!vocab.includes(s)) throw new ModelZipError("tokenizer.json: missing special token " + s);
    }

    const prefill = new Uint8Array(await prefillEntry.async("arraybuffer"));
    const decode = new Uint8Array(await decodeEntry.async("arraybuffer"));
    if (!onnxHeaderOk(prefill)) throw new ModelZipError("prefill graph is not a valid ONNX file (too small or bad header)");
    if (!onnxHeaderOk(decode)) throw new ModelZipError("decode graph is not a valid ONNX file (too small or bad header)");

    let config = null;
    const cfgEntry = entries.find((e) => basename(e.name) === "config.json");
    if (cfgEntry) {
      config = JSON.parse(await cfgEntry.async("string"));
      if (config.vocab_size !== undefined && config.vocab_size !== vocab.length) {
        throw new ModelZipError("config.json vocab_size (" + config.vocab_size + ") does not match tokenizer vocab (" + vocab.length + ")");
      }
    }

    return {
      name: file.name,
      size: buf.byteLength,
      savedAt: new Date().toISOString(),
      tokenizer: { vocab, merges: tokenizer.merges },
      prefill: prefill.buffer,
      decode: decode.buffer,
      config,
    };
  }
}
