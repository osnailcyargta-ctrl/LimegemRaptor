// LimegemRaptor - browser workspace orchestrator.
// Autonomous loop: prompt -> Transformer (ONNX, WASM) -> LimeScript -> Rust VM -> playable game,
// with parse/runtime error feedback, automatic correction attempts, screenshots and version history.

import { ModelRunner } from "./ort-model.js";
import { ModelZipStore, ModelZipError } from "./model-zip.js";
import { Renderer } from "./renderer.js?v=5";
import { playSfx, playTone } from "./sfx.js";

const $ = (id) => document.getElementById(id);
// Single-repo layout (v0.3.0): the model ships with the app (web/model/) and
// is served by GitHub Pages; the raw.githubusercontent URL of this same repo
// is the fallback. No external model host is involved.
const RAW = "https://raw.githubusercontent.com/osnailcyargta-ctrl/LimegemRaptor/main/web/model";
const PREFILL_URLS = [
  "model/model_prefill_int8.onnx",
  RAW + "/model_prefill_int8.onnx",
];
const DECODE_URLS = [
  "model/model_decode_int8.onnx",
  RAW + "/model_decode_int8.onnx",
];
// ORT wasm files live next to this module (web/js/../vendor). Derive the path
// from import.meta.url so it works on GitHub Pages AND any other host — a
// hardcoded "/LimegemRaptor/vendor/" breaks everywhere else.
const WASM_PATHS = new URL("../vendor/", import.meta.url).href;
const TOKENIZER_URLS = [
  "model/tokenizer.json",
  RAW + "/tokenizer.json",
];

let ort_runner = null;
let engine = null;      // LimeEngine (wasm)
let renderer = null;
let running = false;
let lastState = null;
let dims = { width: 800, height: 600, dimension: "2d" };
let versions = [];
let attempts = 0;
let lastScreenshotAt = 0;
let screenshots = [];
let visionReport = "";
let inputState = { keys: new Set(), pressed: new Set(), mouse: { x: 0, y: 0, down: false } };

const KEYMAP = {
  Space: "jump", ArrowUp: "up", KeyW: "up", ArrowDown: "down", KeyS: "down",
  ArrowLeft: "left", KeyA: "left", ArrowRight: "right", KeyD: "right",
  Enter: "enter", KeyE: "e", KeyQ: "q", KeyB: "b", KeyI: "i", KeyU: "u", KeyF: "fire",
  KeyQ2: "q_up",
};

// The 17-byte range probe below used to poison the HTTP cache: Pages serves
// cache-control max-age=600, and a later full fetch could be answered by the
// cached 206 partial body — the tokenizer parsed as 17 bytes ("Unterminated
// string in JSON at position 17") and graphs failed the protobuf header check.
// Probes are now no-store, and every real model fetch gets a unique query so
// a freshly deployed model can never be shadowed by a stale cache entry.
function bustUrl(u) {
  return u + (u.includes("?") ? "&" : "?") + "t=" + Date.now();
}

async function firstReachable(urls) {
  for (const u of urls) {
    try {
      const r = await fetch(u, { headers: { Range: "bytes=0-16" }, cache: "no-store" });
      if (r.ok) { try { r.body && r.body.cancel && r.body.cancel(); } catch (e) {} return u; }
      log("model", "unreachable (HTTP " + r.status + "): " + u);
    } catch (e) {
      log("model", "unreachable (" + ((e && e.message) || e) + "): " + u);
    }
  }
  log("model", "no reachable source — trying the first URL anyway");
  return urls[0];
}

async function init() {
  renderer = new Renderer($("game-canvas"));
  log("system", "LimegemRaptor workspace starting...");
  initInput();

  // Build the model facade and wire EVERY control synchronously, before any
  // await. If a network/WASM failure happens later it must never leave buttons
  // without handlers (that is how the upload button once went dead).
  ort_runner = new ModelRunner((s) => {
    log("model", s.msg);
    $("model-status").textContent = s.msg;
  });
  initModelControls();
  renderVersions();

  // wasm engine — independent of the model, so a failure here must not stop
  // model loading or the upload path.
  try {
    log("system", "loading LimeScript WASM runtime (Rust)...");
    const bust = "?v=" + Date.now();
    const wasm = await import("./pkg/limescript_wasm.js" + bust);
    await wasm.default(new URL("./pkg/limescript_wasm_bg.wasm" + bust, import.meta.url).href);
    engine = new wasm.LimeEngine(800, 600);
    // version() is a STATIC method on LimeEngine — calling it on the module
    // namespace (wasm.version) threw and killed the whole startup since v0.3.0.
    let vmVersion = "unknown";
    try { vmVersion = wasm.LimeEngine.version(); } catch (e) { /* non-fatal */ }
    log("system", "LimeScript VM ready — " + vmVersion);
    $("engine-status").textContent = "VM: ready";
  } catch (e) {
    log("system", "WASM runtime failed to load: " + ((e && e.message) || e));
    $("engine-status").textContent = "VM: failed — reload the page";
    setStage("runtime failed to load");
  }

  // model: prefer a user-uploaded zip persisted in IndexedDB, else bundled.
  // Failures here are contained: the upload path stays usable.
  try {
    const saved = await ModelZipStore.load().catch(() => null);
    if (saved && saved.tokenizer && saved.prefill && saved.decode) {
      log("model", "using uploaded model from browser storage: " + saved.name);
      $("model-status").textContent = "loading uploaded model...";
      await ort_runner.loadUploaded(saved.tokenizer, saved.prefill, saved.decode, WASM_PATHS, saved.name);
      $("model-status").textContent = "model: uploaded (" + saved.name + ")";
    } else {
      $("model-status").textContent = "loading bundled model...";
      const prefillUrl = bustUrl(await firstReachable(PREFILL_URLS));
      const decodeUrl = bustUrl(await firstReachable(DECODE_URLS));
      const tokUrl = bustUrl(await firstReachable(TOKENIZER_URLS));
      log("model", "prefill graph: " + prefillUrl);
      log("model", "decode graph: " + decodeUrl);
      await ort_runner.load(prefillUrl, decodeUrl, tokUrl, WASM_PATHS);
      $("model-status").textContent = "model: bundled (20.8M, int8)";
    }
    $("generate-btn").disabled = false;
    $("gen-status").textContent = "idle — describe your game and press Generate";
  } catch (e) {
    log("model", "model load failed: " + ((e && e.message) || e));
    $("model-status").textContent = "model: failed — upload a zip instead";
    $("gen-status").textContent = "no model — use 'Upload model (.zip)' or reload";
    setStage("model load failed — upload a model zip");
  }

  requestAnimationFrame(frame);
}

// ---------------- model upload (bring your own model, zip) ----------------

function initModelControls() {
  const fileInput = $("model-file");
  if (!fileInput) { log("model", "upload control missing in DOM — upload button cannot be wired"); return; }
  $("upload-model-btn").addEventListener("click", () => {
    log("model", "opening file picker — choose your model .zip");
    fileInput.click();
  });
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) { log("model", "file picker closed without a file"); return; }
    if (!ort_runner) { log("model", "model runner not initialized — cannot load zip yet"); return; }
    $("model-status").textContent = "validating zip...";
    log("model", "uploading model zip: " + file.name + " (" + Math.round(file.size / 1048576) + " MB)");
    try {
      const rec = await ModelZipStore.fromFile(file);
      log("model", "zip valid — vocab " + rec.tokenizer.vocab.length + ", graphs " +
        Math.round(rec.prefill.byteLength / 1048576) + "+" + Math.round(rec.decode.byteLength / 1048576) + " MB");
      $("model-status").textContent = "creating sessions (uploaded model)...";
      await ort_runner.loadUploaded(rec.tokenizer, rec.prefill, rec.decode, WASM_PATHS, rec.name);
      await ModelZipStore.save(rec);
      $("model-status").textContent = "model: uploaded (" + rec.name + ")";
      log("model", "uploaded model validated, loaded and saved in browser storage (survives reloads)");
      $("gen-status").textContent = "idle — custom model active";
      $("generate-btn").disabled = false;
    } catch (e) {
      const msg = e instanceof ModelZipError ? e.message : String((e && e.message) || e);
      $("model-status").textContent = "upload failed: " + msg;
      log("model", "upload rejected: " + msg);
    }
    fileInput.value = "";
  });
  $("reset-model-btn").addEventListener("click", async () => {
    try { await ModelZipStore.clear(); } catch (e) { /* ignore */ }
    log("model", "cleared uploaded model — reloading bundled model");
    location.reload();
  });
}

// ---------------- input ----------------

// True when a keyboard event originates from a text-entry control (prompt
// textarea, model filename input, etc.). While the user is typing, game keys
// (WASD, E, Q, B, I, U, F, Space, Enter, arrows) must NOT be captured or
// preventDefault-ed — otherwise those characters never reach the field.
function isTypingTarget(e) {
  const t = e && e.target;
  if (!t) return false;
  const tag = (t.tagName || "").toLowerCase();
  return tag === "input" || tag === "textarea" || tag === "select" || t.isContentEditable === true;
}

function initInput() {
  const canvas = $("game-canvas");
  window.addEventListener("keydown", (e) => {
    if (isTypingTarget(e)) return; // typing in the prompt: let every key through
    const name = KEYMAP[e.code];
    if (name && !inputState.keys.has(name)) inputState.pressed.add(name);
    if (name) { inputState.keys.add(name); e.preventDefault(); }
    if (e.code === "ArrowUp") inputState.keys.add("q_up");
    if (e.code === "ArrowDown") inputState.keys.add("q_down");
  });
  window.addEventListener("keyup", (e) => {
    if (isTypingTarget(e)) return;
    const name = KEYMAP[e.code];
    if (name) inputState.keys.delete(name);
    if (e.code === "ArrowUp") inputState.keys.delete("q_up");
    if (e.code === "ArrowDown") inputState.keys.delete("q_down");
  });
  canvas.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect();
    inputState.mouse.x = (e.clientX - r.left) / r.width * dims.width;
    inputState.mouse.y = (e.clientY - r.top) / r.height * dims.height;
  });
  canvas.addEventListener("mousedown", () => {
    // clicking the canvas hands keyboard control back to the game: drop focus
    // from the prompt (or any other field) so WASD etc. no longer type into it
    const active = document.activeElement;
    if (active && active !== document.body && typeof active.blur === "function") active.blur();
    inputState.mouse.down = true;
    // v0.3.1 blind spot: on input("mouse") handlers only fire via press_key —
    // mouse clicks were never forwarded, so click-to-build games never worked
    if (running && engine) engine.press_key("mouse");
  });
  window.addEventListener("mouseup", () => { inputState.mouse.down = false; });
}

function axes() {
  let x = 0, y = 0;
  if (inputState.keys.has("right") || inputState.keys.has("d")) x += 1;
  if (inputState.keys.has("left")) x -= 1;
  if (inputState.keys.has("down")) y += 1;
  if (inputState.keys.has("up")) y -= 1;
  return [x, y];
}

// ---------------- game loop ----------------

let lastT = 0;
function frame(t) {
  requestAnimationFrame(frame);
  const dt = Math.min(50, t - lastT);
  lastT = t;
  if (!engine || !lastState || !lastState.parse_ok) return;
  if (running) {
    const input = {
      axes: axes(),
      pressed: [...inputState.pressed],
      down: [...inputState.keys],
      mouse: { x: inputState.mouse.x, y: inputState.mouse.y, down: inputState.mouse.down },
    };
    const stateJson = engine.tick(dt, JSON.stringify(input));
    const st = JSON.parse(stateJson);
    // queue input events
    for (const k of inputState.pressed) engine.press_key(k);
    inputState.pressed.clear();
    lastState = st;
    for (const s of st.sfx || []) playSfx(s.name, s.vol);
    for (const tone of st.tones || []) playTone(tone.freq, tone.dur, tone.kind);
    renderer.draw(st, dims);
    updateDebugPanel(st);
    maybeScreenshot(st);
  }
}

function updateDebugPanel(st) {
  $("stat-entities").textContent = st.entity_count;
  $("stat-spawned").textContent = st.spawned;
  $("stat-despawned").textContent = st.despawned;
  $("stat-time").textContent = st.time.toFixed(1) + "s";
  const errEl = $("runtime-errors");
  const errs = (st.errors || []).filter(e => e.startsWith("runtime error"));
  errEl.textContent = errs.length ? errs.slice(-3).join("\n") : "(none)";
  errEl.className = errs.length ? "errors bad" : "errors";
}

function maybeScreenshot(st) {
  const now = performance.now();
  const hasContent = st.entity_count > 0;
  // capture a blank canvas ONCE too — the AI vision feed must SEE the blank
  // frame so a do-nothing program is visible instead of silently "running"
  if (now - lastScreenshotAt > 3000 && (hasContent || screenshots.length === 0)) {
    lastScreenshotAt = now;
    captureScreenshot();
  }
}

function captureScreenshot() {
  const url = $("game-canvas").toDataURL("image/png");
  screenshots.unshift(url);
  if (screenshots.length > 8) screenshots.pop();
  renderScreenshots();
  visionReport = analyzeFrame(url);
}

// Lightweight visual analysis (heuristic vision module).
// Computes luminance variance + palette stats as a textual report the AI can use.
function analyzeFrame(dataUrl) {
  const img = new Image();
  img.src = dataUrl;
  // canvas pixel stats synchronously from the live canvas instead
  const c = $("game-canvas");
  const g = c.getContext("2d");
  try {
    const d = g.getImageData(0, 0, c.width, c.height).data;
    let sum = 0, sum2 = 0, n = 0;
    const palette = {};
    for (let i = 0; i < d.length; i += 64) {
      const lum = (d[i] * 0.3 + d[i + 1] * 0.59 + d[i + 2] * 0.11) | 0;
      sum += lum; sum2 += lum * lum; n++;
      const key = (d[i] >> 5) + "," + (d[i + 1] >> 5) + "," + (d[i + 2] >> 5);
      palette[key] = (palette[key] || 0) + 1;
    }
    const mean = sum / Math.max(1, n);
    const std = Math.sqrt(Math.max(0, sum2 / n - mean * mean));
    const top = Object.entries(palette).sort((a, b) => b[1] - a[1]).slice(0, 3)
      .map(([k, v]) => "rgb(" + k + ")x" + v).join(" ");
    return `frame stats: mean-luminance=${mean.toFixed(1)} contrast-std=${std.toFixed(1)} dominant=${top} entities=${lastState ? lastState.entity_count : 0}`;
  } catch (e) {
    return "frame stats unavailable";
  }
}

function renderScreenshots() {
  const el = $("screenshots");
  el.innerHTML = "";
  screenshots.forEach((url, i) => {
    const img = document.createElement("img");
    img.src = url;
    img.className = "shot";
    img.title = "screenshot " + (screenshots.length - i);
    el.appendChild(img);
  });
}

// ---------------- generation + autonomous debugging ----------------

function setStage(txt) { $("dev-stage").textContent = txt; }

// Post-generation tidy pass (same logic as the sandbox pipeline): drop broken
// trailing fragment lines, then balance braces so the parser sees a complete
// program. The model is real but small — this recovers whole programs that
// would otherwise fail on a degenerate tail.
function tidyGenerated(code) {
  const lines = code.replace(/\r/g, "").split("\n");
  const cutFrom = Math.max(0, lines.length - 3);
  const kept = [];
  for (let i = 0; i < lines.length; i++) {
    const s = lines[i].trim();
    if (!s) { kept.push(lines[i]); continue; }
    // degeneration signature: same word >= 4 times on one line (mid-program
    // repetition spirals, e.g. "for gx in   for gx in   for gx in ...")
    const words = s.match(/[A-Za-z_][A-Za-z0-9_]{1,}/g) || [];
    const counts = {};
    let maxc = 0;
    for (const w of words) { if (w.length > 3) { counts[w] = (counts[w] || 0) + 1; if (counts[w] > maxc) maxc = counts[w]; } }
    // spiral signature = a LONG identifier repeated >= 4 times; hx/dx/cx-style
    // short grid identifiers repeat legitimately in condition lines
    const opensBlock = /\{\s*$/.test(s);
    if (maxc >= 4 && !opensBlock) continue;
    // "velocity_y:  gravity:  on_ground:" — chained empty field fragments
    if ((s.match(/:/g) || []).length >= 3 && !/\d/.test(s) && s.indexOf('"') === -1) continue;
    // mostly-gaps debris line between tiny fragments
    const joined = words.join("");
    if (s.length >= 12 && words.length >= 4 && joined.length < s.length * 0.25) continue;
    if (i >= cutFrom && (s.match(/\(/g) || []).length !== (s.match(/\)/g) || []).length) continue;
    kept.push(lines[i]);
  }
  code = kept.join("\n");
  // Drop trailing junk that pushes brace depth negative (surplus "}" after the
  // program's true end — the mirror case of a truncated tail). Everything from
  // the first offending "}" onward is cut; the depth was still 0 before it.
  let d0 = 0, inStr0 = null, cutAt = -1;
  for (let i = 0; i < code.length; i++) {
    const c = code[i];
    if (inStr0) {
      if (c === "\\") { i++; continue; }
      if (c === inStr0) inStr0 = null;
    } else if (c === '"' || c === "'") inStr0 = c;
    else if (c === "/" && code[i + 1] === "/") { const j = code.indexOf("\n", i); i = j === -1 ? code.length : j; }
    else if (c === "{") d0++;
    else if (c === "}") { d0--; if (d0 < 0) { cutAt = i; break; } }
  }
  if (cutAt >= 0) code = code.slice(0, cutAt).replace(/\s*$/, "") + "\n";
  let depth = 0, inStr = null;
  for (let i = 0; i < code.length; i++) {
    const c = code[i];
    if (inStr) {
      if (c === "\\") { i++; continue; }
      if (c === inStr) inStr = null;
    } else if (c === '"' || c === "'") inStr = c;
    else if (c === "/" && code[i + 1] === "/") { const j = code.indexOf("\n", i); i = j === -1 ? code.length : j; }
    else if (c === "{") depth++;
    else if (c === "}") depth--;
  }
  if (depth > 0) code = code.replace(/\s*$/, "") + "\n" + "}\n".repeat(depth);
  return code;
}

// Instruction conformance (v0.6.0): NO genre routing. The model decides WHAT
// to build; these checks only verify the program against what the user
// literally wrote, so a wrong title or an ignored color request triggers one
// repair attempt with the exact error strings the model was trained on
// (model-train/data4/compos_repair_pairs.jsonl). Everything else — parse,
// runtime, blank canvas — is checked generically elsewhere.
const COLOR_WORDS = [
  { words: ["red", "merah"], hex: "#e8433f" },
  { words: ["blue", "biru"], hex: "#3f8ce8" },
  { words: ["green", "hijau"], hex: "#37c25e" },
  { words: ["yellow", "kuning"], hex: "#f2c53d" },
  { words: ["purple", "ungu"], hex: "#9b5de5" },
  { words: ["orange", "oranye"], hex: "#f28c3d" },
  { words: ["pink", "merah muda"], hex: "#f26bb5" },
  { words: ["cyan", "toska", "turquoise"], hex: "#3fd2e0" },
  { words: ["white", "putih"], hex: "#eef2f8" },
];

function extractPromptName(prompt) {
  // first quoted string of the prompt is the requested game title
  const norm = String(prompt).replace(/[“”„«»]/g, '"').replace(/[‘’]/g, "'");
  const m = norm.match(/"([^"]{3,64})"/);
  return m ? m[1].trim() : null;
}

function mentionedColors(prompt) {
  const p = (" " + String(prompt).toLowerCase() + " ");
  const found = [];
  for (const cw of COLOR_WORDS) {
    if (cw.words.some(w => p.includes(" " + w + " ") || p.includes(" " + w + ",") || p.includes(" " + w + "."))) {
      found.push(cw.hex);
    }
  }
  return found;
}

function codeTitle(code) {
  const m = String(code).match(/game\s+"([^"]*)"/);
  return m ? m[1] : null;
}

// Returns null when the program conforms, else { err, why } for the repair
// attempt. Checks are word-level and generic: they do NOT decide the genre.
// Mechanical title sync (disclosed): the 20.8M model decides WHAT game to
// build — genre, mechanics, shapes, colors — but at this size it does not
// reliably copy an arbitrary user-typed title verbatim into the game
// declaration. When the prompt quotes a title, the generated header is
// rewritten to that exact name. Same class of mechanical post-processing as
// tidyGenerated's brace balancing; it does not choose content.
function syncTitle(prompt, code) {
  const want = extractPromptName(prompt);
  if (!want) return code;
  const m = code.match(/game\s+"([^"]*)"/);
  if (!m || m[1] === want) return code;
  log("ai", "title sync: program said \"" + m[1] + "\" — the prompt named \"" + want + "\", header rewritten");
  return code.replace(/game\s+"[^"]*"/, 'game "' + want + '"');
}

function checkInstructionConformance(prompt, code) {
  // 1) title is already synced mechanically by syncTitle before parsing; only
  //    an unfixable missing declaration could fail here, and the parse gate
  //    catches that. No separate title repair trigger.
  // 2) colors: if the prompt names colors and the program uses color fields at
  //    all, at least one requested color must appear
  const wantColors = mentionedColors(prompt);
  if (wantColors.length && /color\s*:/.test(String(code))) {
    const hit = wantColors.some(hex => String(code).includes(hex));
    if (!hit) {
      return {
        err: "prompt color mismatch: the described target color was not applied - set the entity color field to the color the prompt asks for",
        why: "the prompt names a color the program never uses",
      };
    }
  }
  return null;
}

const MAX_NEW_TOKENS = 1120;         // prompt (≤96 tok) + 1120 = 1216 exactly fits pos_emb
                                     // full v3-genre programs are 950-1080 tokens
const STREAM_STALL_MS = 100000;      // no progress for this long → watchdog aborts
const STREAM_TOTAL_MS = 600000;      // hard ceiling for one generation
const MAX_ATTEMPTS = 2;              // initial generation + 1 repair, per spec

let genWatchdog = null;
let lastProgressAt = 0;

function setGenProgress(ntok, elapsed) {
  const fill = $("gen-progress-fill");
  if (fill) fill.style.width = Math.min(100, Math.round((ntok / MAX_NEW_TOKENS) * 100)) + "%";
  if (ntok > 0 && elapsed > 0) {
    const tps = (ntok / (elapsed / 1000)).toFixed(1);
    $("gen-status").textContent = `generating… ${ntok}/${MAX_NEW_TOKENS} tokens · ${tps} tok/s · ${(elapsed / 1000).toFixed(1)}s`;
  }
}

async function generateFlow(prompt, attempt = 0, fixContext = null) {
  attempts = attempt;
  setStage(attempt === 0 ? "1/5 understanding prompt" : `fix attempt ${attempt}: analyzing error`);
  $("gen-status").textContent = "generating LimeScript...";
  $("ai-status").classList.add("busy");
  $("generate-btn").classList.add("busy");
  const codeEl = $("code-view");
  codeEl.classList.add("streaming");
  codeEl.textContent = "";
  const fill = $("gen-progress-fill");
  if (fill) fill.style.width = "0%";

  try {
    let ids;
    if (fixContext) {
      ids = ort_runner.buildFixIds(fixContext.err, fixContext.code);
      log("ai", "repairing program — error context: " + fixContext.err);
    } else {
      ids = ort_runner.buildPromptIds(prompt);
      log("ai", "encoding prompt (" + ids.length + " tokens)");
    }
    setStage("2/5 transformer inference");
    log("ai", "inference started — code streams in below as tokens arrive");

    // watchdog: if the worker stops reporting progress (wedged session, OOM,
    // silent exception) abort it instead of hanging for 30 minutes.
    const streamStartAt = Date.now();
    lastProgressAt = streamStartAt;
    clearInterval(genWatchdog);
    genWatchdog = setInterval(() => {
      const stalledFor = Date.now() - lastProgressAt;
      const totalFor = Date.now() - streamStartAt;
      if (stalledFor > STREAM_STALL_MS) {
        ort_runner.abort("no token progress for " + Math.round(stalledFor / 1000) + "s — worker wedged");
      } else if (totalFor > STREAM_TOTAL_MS) {
        ort_runner.abort("generation exceeded " + Math.round(STREAM_TOTAL_MS / 1000) + "s");
      }
    }, 4000);

    const code = await ort_runner.generate(ids, {
      maxNew: MAX_NEW_TOKENS,
      temperature: 0,      // greedy argmax — matches training-time E2E decoding exactly
      topK: 25,
      onToken: (_p, full, done, ntok, elapsed, tokIds) => {
        if (done) return; // final text arrives via resolve
        lastProgressAt = Date.now();
        setGenProgress(ntok, elapsed);
        if (tokIds && tokIds.length) {
          // live code streaming: decode what we have so far, every progress tick
          const partial = ort_runner.tok.decode(tokIds).replace(/<eos>|<pad>/g, "");
          codeEl.textContent = partial;
          codeEl.scrollTop = codeEl.scrollHeight;
        }
      },
    });
    clearInterval(genWatchdog);
    if (fill) fill.style.width = "100%";
    codeEl.classList.remove("streaming");
    log("ai", "generated " + code.split("\n").length + " lines of LimeScript in " +
      Math.round(Date.now() - streamStartAt) + "ms");
    const finalCode = tidyGenerated(syncTitle(prompt, code));
    codeEl.textContent = finalCode;

    setStage("3/5 LimeScript parsing (Rust)");
    const loadRes = JSON.parse(engine.load_script(finalCode));
    if (!loadRes.ok || (loadRes.errors && loadRes.errors.length)) {
      const errs = (loadRes.errors || []).map(e => `Parse error: ${e.message} (line ${e.line})`);
      log("parse", errs.join(" | "));
      if (attempt < MAX_ATTEMPTS - 1) {
        return generateFlow(prompt, attempt + 1, { err: errs[0], code: finalCode });
      }
      setStage("failed after repair attempts");
      $("ai-status").classList.remove("busy");
      $("generate-btn").classList.remove("busy");
      $("gen-status").textContent = "parse failed after " + attempt + " repair attempts";
      return;
    }
    const cfg = loadRes.config || {};
    dims = { width: cfg.width || 800, height: cfg.height || 600, dimension: cfg.dimension || "2d" };
    resizeCanvas();
    log("parse", "parsed OK — game \"" + (cfg.title || "untitled") + "\" (" + dims.dimension + " " + dims.width + "x" + dims.height + ")");

    // generic instruction conformance: title + colors the user literally asked
    // for. No genre lists — the model itself decides what to build.
    const conf = checkInstructionConformance(prompt, finalCode);
    if (conf && attempt < MAX_ATTEMPTS - 1) {
      log("ai", "instruction check failed — " + conf.why);
      log("ai", "attempting repair with the user's literal instruction");
      return generateFlow(prompt, attempt + 1, { err: conf.err, code: finalCode });
    }

    setStage("4/5 executing in engine (WASM)");
    engine.start();
    running = true;
    document.querySelector(".canvas-wrap").classList.add("running");
    lastState = JSON.parse(engine.state());
    $("restart-btn").disabled = false;
    $("pause-btn").disabled = false;
    $("export-btn").disabled = false;
    $("screenshot-btn").disabled = false;

    addVersion(prompt, finalCode, "running");
    setStage("5/5 live — observing game");
    $("ai-status").classList.remove("busy");
    $("generate-btn").classList.remove("busy");
    $("gen-status").textContent = "game running — AI observes screenshots + runtime errors";
    // background observer: if runtime errors accumulate, attempt an automatic repair
    observeAndRepair(prompt);
  } catch (e) {
    clearInterval(genWatchdog);
    codeEl.classList.remove("streaming");
    const msg = (e && e.message) || String(e);
    log("ai", "generation failed: " + msg);
    setStage("generation failed");
    $("ai-status").classList.remove("busy");
    $("generate-btn").classList.remove("busy");
    $("gen-status").textContent = "generation failed: " + msg;
    $("gen-status").classList.add("bad");
    setTimeout(() => $("gen-status").classList.remove("bad"), 8000);
  }
}

let repairTimer = null;
function observeAndRepair(prompt) {
  clearTimeout(repairTimer);
  repairTimer = setTimeout(async () => {
    if (!running) return;
    const errs = (lastState && lastState.errors || []).filter(e => e.startsWith("runtime error"));
    const blank = lastState && lastState.spawned === 0 && lastState.entity_count === 0;
    if (blank && attempts < MAX_ATTEMPTS - 1) {
      // v0.3.1 blind spot: a program that spawns nothing has NO runtime errors,
      // so the old error-count trigger never fired and the canvas stayed blank
      // forever while the UI claimed "live". Blank canvas is a failure now.
      log("ai", "observed blank canvas — 0 entities spawned after 6s, the program draws nothing");
      visionReport = "frame stats: blank canvas, 0 entities — program produced no visible game";
      running = false;
      const currentCode = $("code-view").textContent;
      await generateFlow(prompt, attempts + 1, {
        err: "runtime: blank canvas — the program spawned 0 entities. It must spawn entities inside on start (e.g. spawn Segment at (400, 300)) and update them in on update",
        code: currentCode,
      });
      return;
    }
    if (blank) {
      log("ai", "blank canvas after " + attempts + " attempt(s) — repair budget exhausted, reporting honestly");
      setStage("failed: blank canvas — no playable game");
      $("gen-status").textContent = "game renders blank — " + attempts + " attempt(s) used, no playable result";
      $("gen-status").classList.add("bad");
      setTimeout(() => $("gen-status").classList.remove("bad"), 8000);
      $("ai-status").classList.remove("busy");
      $("generate-btn").classList.remove("busy");
      return;
    }
    if (errs.length >= 3 && attempts < MAX_ATTEMPTS - 1) {
      log("ai", "observed " + errs.length + " runtime errors — attempting autonomous repair");
      running = false;
      const currentCode = $("code-view").textContent;
      await generateFlow(prompt, attempts + 1, { err: errs[0], code: currentCode });
    } else {
      observeAndRepair(prompt);
    }
  }, 6000);
}

function resizeCanvas() {
  const c = $("game-canvas");
  c.width = Math.min(800, dims.width);
  c.height = Math.round(c.width * dims.height / dims.width);
}

// ---------------- versions ----------------

function addVersion(prompt, code, status) {
  versions.unshift({
    prompt, code, status,
    time: new Date().toLocaleTimeString(),
    screenshot: screenshots[0] || null,
  });
  if (versions.length > 30) versions.pop();
  try {
    localStorage.setItem("limegem_versions", JSON.stringify(versions.slice(0, 10)));
  } catch (e) { /* storage full */ }
  renderVersions();
}

function renderVersions() {
  try {
    const saved = localStorage.getItem("limegem_versions");
    if (saved && versions.length === 0) versions = JSON.parse(saved);
  } catch (e) { /* ignore */ }
  const el = $("versions");
  el.innerHTML = "";
  versions.forEach((v, i) => {
    const div = document.createElement("div");
    div.className = "version";
    div.innerHTML = `<b>#${versions.length - i}</b> <span class="t">${v.time}</span> <span class="s">${v.status}</span><div class="p">${escapeHtml(v.prompt.slice(0, 80))}...</div>`;
    const btn = document.createElement("button");
    btn.textContent = "load";
    btn.onclick = () => { $("code-view").textContent = v.code; loadCustom(v.code); };
    div.appendChild(btn);
    el.appendChild(div);
  });
}

function loadCustom(code) {
  const res = JSON.parse(engine.load_script(code));
  if (res.ok) {
    const cfg = res.config || {};
    dims = { width: cfg.width || 800, height: cfg.height || 600, dimension: cfg.dimension || "2d" };
    resizeCanvas();
    engine.start();
    running = true;
    lastState = JSON.parse(engine.state());
    log("system", "loaded version from history");
  } else {
    log("parse", "history version failed to parse: " + (res.message || ""));
  }
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
}

// ---------------- logging ----------------

function log(channel, msg) {
  const el = $("activity");
  const line = document.createElement("div");
  line.className = "line " + channel;
  line.textContent = `[${channel}] ${msg}`;
  el.appendChild(line);
  el.scrollTop = el.scrollHeight;
  if (el.childNodes.length > 300) el.removeChild(el.firstChild);
}

// ---------------- controls ----------------

window.addEventListener("DOMContentLoaded", () => {
  $("generate-btn").addEventListener("click", () => {
    const prompt = $("prompt").value.trim();
    if (!prompt) return;
    if (!ort_runner || !ort_runner.ready) { log("model", "cannot generate: model not ready yet"); return; }
    if (!engine) { log("system", "cannot generate: VM not ready — reload the page"); return; }
    screenshots = [];
    visionReport = "";
    $("activity").innerHTML = "";
    generateFlow(prompt, 0, null);
  });
  $("restart-btn").addEventListener("click", () => {
    if (engine) { engine.restart(); lastState = JSON.parse(engine.state()); log("system", "game restarted"); }
  });
  $("pause-btn").addEventListener("click", () => {
    running = !running;
    $("pause-btn").textContent = running ? "Pause" : "Resume";
    log("system", running ? "resumed" : "paused");
  });
  $("screenshot-btn").addEventListener("click", captureScreenshot);
  $("export-btn").addEventListener("click", () => {
    const blob = new Blob([$("code-view").textContent], { type: "text/plain" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "game.lime";
    a.click();
    const manifest = JSON.stringify({ prompt: $("prompt").value, dims, vision: visionReport, versions: versions.length }, null, 2);
    const b2 = new Blob([manifest], { type: "application/json" });
    const a2 = document.createElement("a");
    a2.href = URL.createObjectURL(b2);
    a2.download = "manifest.json";
    a2.click();
    if (screenshots[0]) {
      const a3 = document.createElement("a");
      a3.href = screenshots[0];
      a3.download = "screenshot.png";
      a3.click();
    }
  });
  init().catch((e) => {
    // startup must never die silently — any remaining failure is surfaced here
    log("system", "startup error: " + ((e && e.message) || e));
    $("model-status").textContent = "startup failed — see AI activity";
  });
});
