# Training Report — LimegemRaptor Model

## Run summary (real numbers from this repository's logs)

| Item | Value |
| --- | --- |
| Architecture | decoder-only Transformer, 8 layers, d_model 448, 8 heads, d_ff 1792, GELU MLP, tied embeddings, learned positional embeddings (max 512) |
| Parameters | **20,827,520** (within the 20–30M target) |
| Tokenizer | custom type-aware BPE, vocab **2,864**, exact roundtrip verified |
| Corpus | 3,174 validated synthetic LimeScript documents (instruction pairs, fix pairs, modify pairs, LM samples) |
| Training tokens | 5,491,104 train + 109,889 val |
| Optimizer | AdamW (lr 3e-4 peak, betas 0.9/0.95, wd 0.01), warmup 60, cosine decay to 0.1x |
| Hardware | CPU only (2 cores), fp32, time-budgeted checkpointed chunks |
| Steps trained | 2,600 (training loop resumable; can continue with `--resume`) |
| Final train loss | **0.094** (nats/token) |
| Final val loss | **0.0735** |
| Export | ONNX opset 14, dynamic axes, dynamic int8 quantization |
| torch ↔ int8-ONNX greedy agreement | **100%** (90/90 sampled steps over 3 prompts) |

Training curve: `artifacts/train_log.jsonl` (loss every 10 steps, val every 100).

## What the model learned

- LimeScript syntax and structure (game/entity/handler scaffolding, indentation, braces)
- prompt→code mapping for 10 game archetypes composed with randomized systems
- error→fix mapping (parse + runtime error repair pairs)
- base+instruction→modified program mapping (incremental game editing)

## Honest assessment

The corpus is compositional and templated with heavy randomization (entity
names, values, counts, colors, optional systems and modification modules), so a
low loss reflects both genuine learning of the mapping and the regularity of
the corpus. Generalization within the covered archetype/system family is
reliable; truly novel mechanic combinations are bounded by corpus coverage.
The training script is fully resumable — raising `--max-steps` and continuing
training improves robustness further.
