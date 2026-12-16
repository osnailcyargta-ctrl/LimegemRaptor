// Local validation harness for the model release zip (mirrors the browser's
// Upload model (.zip) checks). Run with: node tests/model_zip_test.mjs <zip>
// Requires: npm i jszip (dev-only, not needed by the app itself).
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const JSZip = require("jszip");
const fs = require("node:fs");

const file = process.argv[2];
if (!file) { console.error("usage: node tests/model_zip_test.mjs <zip>"); process.exit(2); }

const REQUIRED_SPECIALS = ["<pad>", "<bos>", "<eos>", "<prompt>", "<code>", "<error>"];
let failures = 0;
const check = (ok, label) => {
  console.log((ok ? "PASS " : "FAIL ") + label);
  if (!ok) failures++;
};

const buf = fs.readFileSync(file);
check(buf[0] === 0x50 && buf[1] === 0x4b, "zip PK header");
const zip = await JSZip.loadAsync(buf);
const names = Object.keys(zip.files).filter((n) => !zip.files[n].dir);
console.log("entries:", names.join(", "));

const tokEntry = names.find((n) => n.split("/").pop() === "tokenizer.json");
check(!!tokEntry, "tokenizer.json present");
const prefill = names.find((n) => /^model_prefill.*\.onnx$/.test(n.split("/").pop().toLowerCase()));
const decode = names.find((n) => /^model_decode.*\.onnx$/.test(n.split("/").pop().toLowerCase()));
check(!!prefill, "prefill graph present");
check(!!decode, "decode graph present");

const tokenizer = JSON.parse(await zip.file(tokEntry).async("string"));
check(Array.isArray(tokenizer.vocab) && tokenizer.vocab.length > 1000, `vocab array (${tokenizer.vocab ? tokenizer.vocab.length : 0} pieces)`);
check(Array.isArray(tokenizer.merges) && tokenizer.merges.length > 100, `merges (${tokenizer.merges ? tokenizer.merges.length : 0})`);
check(REQUIRED_SPECIALS.every((s) => tokenizer.vocab.includes(s)), "special tokens present");

for (const [label, name] of [["prefill", prefill], ["decode", decode]]) {
  const u8 = new Uint8Array(await zip.file(name).async("arraybuffer"));
  check(u8.length > 1024 * 1024, `${label} graph size ${(u8.length / 1048576).toFixed(1)} MB`);
  check(u8[0] === 0x08, `${label} ONNX protobuf header`);
}

const cfgEntry = names.find((n) => n.split("/").pop() === "config.json");
if (cfgEntry) {
  const cfg = JSON.parse(await zip.file(cfgEntry).async("string"));
  check(cfg.vocab_size === tokenizer.vocab.length, "config vocab_size matches tokenizer");
  check(cfg.params >= 20e6 && cfg.params <= 30e6, `params in 20-30M range (${cfg.params})`);
}
const sums = names.find((n) => n === "SHA256SUMS.txt");
check(!!sums, "SHA256SUMS.txt present");

// byte-identity: zip graphs must equal the bundled web/model graphs
const repoRoot = new URL("../", import.meta.url).pathname;
for (const [name, bundled] of [[prefill, "web/model/model_prefill_int8.onnx"], [decode, "web/model/model_decode_int8.onnx"]]) {
  const inZip = Buffer.from(await zip.file(name).async("uint8array"));
  const onDisk = fs.readFileSync(repoRoot + bundled);
  check(inZip.equals(onDisk), `${name} identical to bundled ${bundled}`);
}

console.log(failures === 0 ? "ALL CHECKS PASSED" : failures + " CHECKS FAILED");
process.exit(failures === 0 ? 0 : 1);
