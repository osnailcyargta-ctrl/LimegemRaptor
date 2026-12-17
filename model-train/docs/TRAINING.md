# Training Report — LimegemRaptor Model

## v0.5.0 "general genres" fine-tune (v3 pipeline)

The v0.2.0 base (20.8M-param decoder-only Transformer) was fine-tuned twice:

| Run | Corpus | What changed |
| --- | --- | --- |
| v0.4.0 (v2) | snake / minesweeper / tower defense variants only | genre fine-tune, pos_emb 512→1216 |
| **v0.5.0 (v3)** | **19 genres**, VM-validated corpus `data3/` | generalization across genres; repair pairs that actually fit the window |

### Why v0.5.0 exists

The v0.4.0 model could only build the three games its corpus contained — a
20M model faithfully reproduces its training distribution, nothing more. The
v3 pipeline replaces the genre bias with broad coverage:

- **16 new genres** (pong, breakout, flappy, space invaders, catcher, dodger,
  runner, maze coins, memory pairs, tic tac toe, whack-a-mole, stacker,
  balloon pop, reaction test, rhythm lanes, fish feeding) — 112 pairs, each
  variant **executed by the real browser WASM VM** (`scripts/lime_harness.mjs`)
  before entering the corpus: 112/112 pass, zero runtime errors.
- **44 repair pairs** built by mutating validated games with realistic model
  mistakes (unknown function, typo'd builtin) and capturing the **actual VM
  error strings** — the same format the app's repair prompt sends.
- **43 modify pairs** (parameter-tweak requests on validated games).
- New-genre data weighted 6x vs 1x for the old corpora, so the mixture shifts
  genre priors instead of merely replaying them.
- Indentation normalized to 1 space per level (4-space indent cost ~4 tokens
  per line and pushed half the corpus past the 1180-token training window).
- Repair prompts use a 550-char broken-code head; the previous 2000-char head
  overflowed pos_emb 1216 once the 1120-token reply was added, and long retry
  pairs were silently dropped by the seq filter — the model never actually
  learned repairs until v3.

### v0.5.0 run facts (real numbers from this repo's logs)

| Item | Value |
| --- | --- |
| Base weights | v0.4.0 checkpoint (pos_emb 1216) |
| Model | decoder-only Transformer, 8 layers, d_model 448, 8 heads, d_ff 1792, tied embeddings |
| Parameters | **20,827,520** |
| Mixture | 2,591 seqs (1,587 kept within 1180 tokens), 1,455,740 train + 29,493 val tokens |
| Optimizer | AdamW lr 1e-4, betas 0.9/0.95, wd 0.01, warmup 60, batch 1 |
| Hardware | CPU only (2 cores), fp32, time-budgeted resumable chunks |
| Loss/val logs | `artifacts/train_log_ft.jsonl` |

### Browser graphs

int8 dynamic quantization (QInt8 weights, fp32 activations/IO), exported by
`scripts/export_int8_v3.py` with a **greedy-agreement gate**: the graph
pipeline (prefill + KV-cache decode + trim) must match PyTorch greedy
decoding on sampled tokens before artifacts ship. v0.5.0 agreement: **41/41
(100%)**. int8 also runs ~10x faster in the browser than the fp16 graphs of
v0.4.0 (26 tok/s on 2 cores vs ~1-2 tok/s).

## Honest assessment

The corpus is templated with heavy parameter/structure variation, all executed
in the real VM. The model reliably maps described genres to working programs
*inside the covered family*; truly novel mechanics (e.g. physics-based puzzles
with rotation, multiplayer, audio-driven gameplay) are outside its training
distribution and will produce the nearest covered genre. The app's repair loop
(2 attempts: initial + error-context rebuild) recovers most parse/runtime
failures. Loss numbers are not comparable across runs because the corpus
changed; the deployment gate is end-to-end VM-validated generation, not loss.
