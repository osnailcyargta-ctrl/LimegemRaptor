# LimegemRaptor model bundle (bundled v0.2.0)

This directory holds the model served with the app by default (GitHub Pages
static hosting, no server, no external API).

## Bring your own model (zip upload)

The workspace UI has an **Upload model (.zip)** button. A valid model zip has
this layout (paths inside the zip do not matter, file names do):

```
tokenizer.json              required — {"vocab": ["<pad>", ...], "merges": [["a","b"], ...]}
model_prefill_int8.onnx     required — prefill graph (full prompt -> logits + present cache)
model_decode_int8.onnx      required — decode graph (1 token + cache -> logits + present cache)
config.json                 optional — hyperparameters / metadata (validated if present)
```

Rules the upload validator enforces:

- `tokenizer.json` must parse and contain a `vocab` array; specials
  `<pad> <bos> <eos> <prompt> <code> <error>` must exist in it.
- Both ONNX graphs must exist, be > 1 MB and start with the ONNX protobuf
  marker (`0x08`).
- If `config.json` exists, `vocab_size` (when present) must match the
  tokenizer length.
- The two graphs must expose the KV-cache interface used by the inference
  worker: inputs `input_ids`, `pos_ids`, `attn_mask`, `cache` (decode) and
  outputs `logits`, `present`, with cache layout `[8, 2, 1, 8, p_len, 56]`
  (8 layers x K/V x batch x heads x position x head_dim 56).

Uploaded models are stored in IndexedDB and survive page reloads; use
**Reset to bundled model** to go back to the model shipped in this directory.

You can reproduce this exact bundle from `model-train/` (see
`model-train/README.md` and `model-train/docs/TRAINING.md`).
