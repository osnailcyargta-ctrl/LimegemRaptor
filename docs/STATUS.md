# LimegemRaptor — Implementation Status

Last updated: 2026-12-16 (v0.3.0: single-repo consolidation, bring-your-own-model
zip upload, model-load bugfix). This file is the single source of truth for what is
implemented, what is tested, what is partial, and what is planned.

## v0.3.0 changes

- **Single repository.** `LimegemRaptor-Model` was consolidated into this repo
  under `model-train/` (corpus pipeline, trainer, exporter, eval reports,
  data + artifacts). The browser graphs are bundled in `web/model/` and served
  by GitHub Pages — the app no longer fetches from a second repository.
- **Bring-your-own-model (zip upload).** New `web/js/model-zip.js` + UI controls:
  upload a zip with `tokenizer.json` + `model_prefill_*.onnx` + `model_decode_*.onnx`
  (+ optional `config.json`); the bundle is validated (vocab/specials, ONNX size and
  header, config consistency), loaded into the inference worker from in-memory
  buffers and persisted in IndexedDB. "Reset to bundled model" restores the shipped
  graphs. Nothing is uploaded to any server.
- **Bugfix (regression found in v0.2.0):** `ModelRunner.load()` ended with
  `await done` on an undefined identifier, which rejected model loading with a
  ReferenceError. Replaced with a real promise wired to the worker's
  `loaded`/`error` messages, and the URL→buffer load paths were unified in
  `loadFromBuffers()`. Honest note: this regression was present in the deployed
  v0.2.0 build; the fix is verified by `node --check` plus the local harness
  run described below.

## Verified end-to-end

1. Natural-language prompt understood → trained Transformer generates LimeScript
   (see `model-train/eval/E2E_REPORT.md`; 100% torch↔ONNX agreement).
2. Generated LimeScript parses with the project's own Rust parser
   (`cargo test -p limescript-core`, 10 tests + 8 archetype samples).
3. Programs execute in the Rust interpreter + reference engine host:
   physics integration, collision events, timers, input, UI, storage.
4. The same VM runs in the browser via WebAssembly (526 KB optimized module).
5. The browser app performs in-browser ONNX inference and drives the full loop:
   generate → parse → run → screenshot → detect errors → automatic repair → reload.

## Implemented (tested)

- LimeScript: lexer, parser (recursive descent, Pratt expressions), AST,
  tree-walking interpreter, value system (int/float/bool/str/vec2/vec3/list/map/
  entity/fn), scope chain, control flow, try/catch, match, list iteration,
  entity property auto-vivification, seeded random, full stdlib.
- Reference engine host: spawn/despawn, bodies + gravity + ground, AABB collide
  events with elevation planes, every-timers, input axes/edges/mouse, camera
  follow, ui text/bars/messages, sfx/tone events, storage, explosions,
  scene restart/load, JSON state export.
- CI-grade tests: `engine_tests.rs` (spawn, collision+despawn, gravity ground,
  timers, functions+storage, try/catch, parse-error reporting, runtime-error
  non-fatality, input events, 8 corpus archetypes under fuzzed input).
- Model: 20,827,520-param decoder-only Transformer, custom type-aware BPE
  tokenizer (exact roundtrip), synthetic corpus (3,174 docs), chunked CPU
  training with checkpoints, ONNX int8 export with 100% agreement check.
- App: workspace UI (prompt editor, live preview, AI activity, stage indicator,
  screenshot viewer, debug panel, version history with rollback, export),
  ORT-Web inference, procedural sprite renderer, procedural WebAudio SFX.

## Partially implemented

- **Bevy backend**: full integration crate (plugin, VM resource, input feed,
  render sync, camera follow) compiles via `cargo check`; running it requires
  a windowed platform (the sandbox is headless). The browser uses the
  reference host, not Bevy, for now.
- **Vision component**: heuristic frame analyzer (Python + JS parity) is live
  in the loop; the patch-encoder CNN is an experimental architecture with a
  synthetic training stub, not a trained screenshot-understanding model.
- **Training budget**: 2,600 steps (~0.5 epoch). The trainer is resumable;
  longer runs improve paraphrase robustness.

## Planned

- Bytecode compilation of LimeScript AST (currently tree-walking).
- Bevy WASM build (winit/wgpu on web) as a second engine backend.
- Real vision-language integration (frame tokens into the LM prefix).
- Networked multiplayer architecture on top of the event/entity model.
- Asset import pipeline (external sprite/audio files) alongside procedural
  generation.
- GitHub Actions workflow for CI + Pages rebuilds.

## Known limitations (honesty first)

- Generation quality is bounded by the synthetic corpus family; novel mechanic
  combinations outside the covered archetypes degrade gracefully but are not
  guaranteed.
- The autonomous repair loop attempts 2 fixes; persistent failures are reported
  transparently instead of being hidden.
- No paid external AI API is used anywhere; inference is local (ONNX in
  browser).
