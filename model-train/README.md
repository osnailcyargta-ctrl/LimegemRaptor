# LimegemRaptor (model-train/)

[![CI](https://github.com/osnailcyargta-ctrl/LimegemRaptor (model-train/)/actions/workflows/ci.yml/badge.svg)](https://github.com/osnailcyargta-ctrl/LimegemRaptor (model-train/)/actions/workflows/ci.yml)

The AI model infrastructure for [LimegemRaptor](https://github.com/osnailcyargta-ctrl/LimegemRaptor):
a genuine Transformer language model trained to understand natural-language game
descriptions and emit **LimeScript** — the custom game programming language of the
LimegemRaptor engine.

## What is actually implemented and tested

| Component | Status |
| --- | --- |
| Transformer LM (decoder-only, 20,827,520 params) | trained — 4200 steps, final train loss 0.074, val loss 0.105 |
| Custom LimeScript tokenizer (type-aware pre-tokenization + BPE, vocab 2864) | implemented; exact roundtrip verified on 80/80 corpus samples |
| Synthetic corpus generator (10 game archetypes x randomized systems x mods) | 3,174 validated samples (instruction pairs, fix pairs, modify pairs, LM samples) |
| Training pipeline (PyTorch, CPU, checkpoint/resume, time-budget chunking) | implemented and used for the real training run |
| ONNX export + dynamic int8 quantization | exported; 100% greedy top-1 agreement torch vs int8-ONNX on sampled tokens |
| Browser KV-cache graphs (prefill + decode) | exported via `scripts/export_browser_graphs.py`; 100% greedy agreement across a prefill + decode-chain rollout |
| End-to-end pipeline test (prompt → ONNX → tidy → Rust engine) | `scripts/run_e2e.py` — see `eval/E2E_REPORT.md`; 5/5 prompts parse + execute cleanly after decoding hardening |
| Decoding hardening (repetition-spiral truncation, degenerate-line cleanup, brace balance) | implemented in `generate.py` and mirrored in the browser (`web/js/app.js` tidy pass + worker spiral guard) |
| CI + optional CI training (`workflow_dispatch`) | workflows in `.github/workflows/` |
| Browser inference (onnxruntime-web, WASM EP) | integrated in the app repo |
| Vision module (heuristic frame analyzer; experimental patch-encoder CNN) | analyzer implemented (Python + JS parity); CNN architecture present, **experimental — not integrated into the generation loop** |

The model is *not* a keyword matcher, n-gram model or hardcoded response table:
it is a standard decoder-only Transformer (8 layers, d_model 448, 8 heads,
GELU MLP, tied embeddings, learned positional embeddings) trained with
next-token prediction over prompt→code, code-only, error→fix and
base+instruction→modified sequences.

## Model artifacts

- `artifacts/model_int8.onnx` — quantized single-graph inference model (~20 MB)
- `artifacts/model_prefill_int8.onnx` + `artifacts/model_decode_int8.onnx` — KV-cache graphs used by the browser worker (prefill T tokens, then 1-token decode steps)
- `artifacts/model_fp16.safetensors` — fp16 weight reference
- `artifacts/tokenizer.json` — vocabulary + BPE merges (shared with the JS runtime; python↔JS token-id parity verified)
- `artifacts/train_log.jsonl` — full training curve (loss every 10 steps, val every 100)
- `artifacts/browser_graphs_meta.json` — graph interface + agreement numbers
- GitHub release `v0.2.0` additionally carries `ckpt.pt` (full fp32 training checkpoint, ~250 MB with optimizer state)

## Repository layout

```
limescript_lm/       tokenizer + model implementation
encode_corpus.py     renders jsonl datasets into the flat token stream (train.bin/val.bin)
train.py             CPU-friendly trainer (time-budget chunks, resume, cosine LR)
generate.py          prompt -> LimeScript generation (torch or ONNX backend) + decoding hardening
export_onnx.py       ONNX export + int8 quantization + torch/ONNX agreement check
scripts/export_browser_graphs.py  prefill/decode KV graphs for the browser worker
scripts/run_e2e.py   full-pipeline E2E test (5 prompts, repair loop, engine execution)
scripts/             tokenizer training entry point
data/                the synthetic corpus (jsonl)
vision/              frame analyzer + experimental vision encoder
tests/               parameter count, forward shape, tokenizer roundtrip
.github/workflows/   CI + optional continue-training (workflow_dispatch)
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/train_tokenizer.py          # train BPE on the corpus
python encode_corpus.py                    # tokenize corpus -> train.bin
python train.py --time-budget 540 --resume # repeat chunks until --max-steps
python export_onnx.py                      # ONNX + int8 + equivalence check
python generate.py --prompt "Create a 2D platformer with coins and one enemy." --ort
```

## Honest limitations

- The corpus is synthetic (compositional templates with randomized systems,
  values, entities and prompt paraphrases). The model generalizes within the
  archetype/system family it saw; truly novel mechanic combinations are
  bounded by corpus coverage. It does not possess open-ended game-design
  intelligence.
- Generation quality: the model reliably produces valid game headers, entity
  declarations, state and event scaffolding, and complete small programs, but
  **deep gameplay logic (nested loop bodies, long handler chains) still
  exceeds what 20.8M params over a 5.5M-token corpus can reliably generate**.
  The E2E report shows 5/5 prompts producing parse-clean, executing programs
  after decoding hardening; program depth (how much real gameplay the output
  contains) is the current quality frontier. Levers already wired up: more
  corpus diversity (`data/`, `encode_corpus.py`), continued training via the
  `Continue training` workflow, and the autonomous repair loop in the app.
- The v0.1.0 → v0.2.0 checkpoint comparison (5 prompts, greedy, identical
  pipeline) went from 2/5 to 4/5 parse-clean before the tidy pass; 5/5 after.
- The vision encoder is an architecture + synthetic-shape trainer stub, not a
  trained screenshot-understanding model. The autonomous loop uses the
  heuristic frame analyzer plus VM state instead.
