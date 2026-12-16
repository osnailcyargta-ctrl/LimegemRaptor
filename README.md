# LimegemRaptor

[![CI](https://github.com/osnailcyargta-ctrl/LimegemRaptor/actions/workflows/ci.yml/badge.svg)](https://github.com/osnailcyargta-ctrl/LimegemRaptor/actions/workflows/ci.yml)
[![Deploy to GitHub Pages](https://github.com/osnailcyargta-ctrl/LimegemRaptor/actions/workflows/deploy.yml/badge.svg)](https://github.com/osnailcyargta-ctrl/LimegemRaptor/actions/workflows/deploy.yml)

Autonomous AI game development platform. You describe a game in natural
language; a **genuinely trained 20.8M-parameter Transformer** generates
**LimeScript** — the platform's own programming language — which is parsed and
executed by a **Rust interpreter inside a WASM game engine**, all running in
your browser with no server and no paid AI API.

Live app: https://osnailcyargta-ctrl.github.io/LimegemRaptor/

**Single repository (v0.3.0).** Engine, language, model artifacts (`web/model/`)
and the full training pipeline (`model-train/`) live in this repo. The workspace
also supports **bring-your-own-model**: upload a model zip in the UI and it runs
entirely in your browser (see [web/model/README.md](web/model/README.md)).

## Execution pipeline

```
natural-language prompt
  → Transformer 20.8M (ONNX int8, in-browser inference)
  → LimeScript source
  → Rust lexer + parser (limescript-core)
  → Rust tree-walking interpreter (limescript-core)
  → engine host: physics, collisions, timers, input (limescript-host, WASM)
  → canvas presentation layer
  → playable game
```

All game logic runs inside the Rust/WASM VM. JavaScript is used only for the
browser integration layer (UI, input plumbing, rendering of VM state,
model session). LimeScript is not transpiled to JavaScript and the game is not
a configuration file — see [docs/LANG_SPEC.md](docs/LANG_SPEC.md).

## What is implemented and tested (honest status)

| Feature | Status |
| --- | --- |
| LimeScript language: lexer, parser, AST, interpreter, stdlib, diagnostics | **implemented** — 10 Rust tests + 8 corpus archetype programs run headless |
| Reference engine host: entity store, body integration, AABB collision events, timers, camera, UI, sfx, storage | **implemented** and unit-tested |
| WASM browser runtime (wasm-bindgen) | **implemented** — 526 KB optimized module |
| Bevy integration (rendering + input bridge + game loop) | **implemented, compiles** — `cargo check -p limescript-engine` verified fresh with bevy 0.14; running needs a windowed platform; WASM build of Bevy is future work (the browser uses the reference host) |
| Transformer LM trained on LimeScript corpus (20,827,520 params) | **trained** — 4200 steps; artifacts bundled in `web/model/` (release v0.2.0), training pipeline in `model-train/` |
| In-browser inference (onnxruntime-web, WASM EP, int8) | **implemented** — 100% greedy agreement with PyTorch on sampled tokens |
| Bring-your-own-model: zip upload + validation + IndexedDB persistence | **implemented** (v0.3.0) — zip format documented in `web/model/README.md`; loaded into the worker from memory, no server involved |
| Autonomous loop: generate → parse → execute → observe → repair → re-execute | **implemented** in the UI (2 repair attempts, version history, rollback) |
| Decoding hardening (repetition-spiral guard in the inference worker + tidy pass: degenerate-line cleanup, brace balance) | **implemented** — mirrors the sandbox pipeline in `model-train/generate.py` |
| Exact training-format prompt builders (`<eos>` before `<code>`, fix-context capped inside max_pos) | **implemented** in `js/ort-model.js` |
| Screenshot capture + heuristic visual analysis | **implemented** (frame luminance/contrast/palette stats feed the AI context; the trained vision encoder is experimental) |
| Asset pipeline: procedural sprites + WebAudio synth SFX | **implemented** (no external assets needed) |
| Game export (.lime + manifest + screenshot) | **implemented** |
| Game dimensions | 2D + 3D-coordinate logic (elevation planes); the canvas preview renders 2D / top-down with elevation shadows |
| Networked multiplayer / MMORPG | **planned** — the event-driven entity model is designed to support future netcode |

## Development

```bash
# language + engine tests
cargo test -p limescript-core
# headless harness: run any .lime program
cargo run -p engine-native -- path/to/game.lime 2.0
# rebuild the WASM runtime
cargo build -p limescript-wasm --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir web/js/pkg target/wasm32-unknown-unknown/release/limescript_wasm.wasm
# serve the app locally
python3 -m http.server -d web 8000
```

CI runs the Rust tests, a wasm32 build with pinned `wasm-bindgen-cli`, and node
syntax checks on every push. The `Deploy to GitHub Pages` workflow rebuilds
the WASM runtime from source in CI and publishes `web/` — the site always
matches `main`.

## License

MIT
