#!/usr/bin/env python3
# Regenerate config.json + export_meta.json for the v0.5.0 general release.
# Reads the final training stats from the ft log so the shipped metadata is
# honest and current.
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "model-train/artifacts")

import torch
ck = torch.load(os.path.join(ART, "ckpt_ft.pt"), map_location="cpu", weights_only=False)
final_step = ck["step"]
log = open(os.path.join(ART, "train_log_ft.jsonl")).read().strip().split("\n")
recs = [json.loads(l) for l in log if l.strip()]
losses = [r["loss"] for r in recs if "loss" in r and r["step"] <= final_step]
vals = [r["val_loss"] for r in recs if "val_loss" in r and r["step"] <= final_step]
avg_last = sum(losses[-10:]) / min(10, len(losses))
best_val = min(vals) if vals else None

corpus = json.load(open(os.path.join(ART, "corpus_meta.json")))

config = {
    "format": "limegemraptor-model-zip/1",
    "name": "LimegemRaptor LM",
    "version": "0.5.0",
    "arch": "decoder-only-transformer",
    "vocab_size": corpus["vocab_size"],
    "d_model": 448,
    "n_layers": 8,
    "n_heads": 8,
    "d_ff": 1792,
    "max_pos": corpus["max_pos"],
    "params": 20827520,
    "quant": "int8 dynamic",
    "cache_layout": [8, 2, 1, 8, "p_len", 56],
    "graphs": {
        "prefill": "model_prefill_int8.onnx",
        "decode": "model_decode_int8.onnx",
    },
    "tokenizer": "tokenizer.json",
    "specials": ["<pad>", "<bos>", "<eos>", "<prompt>", "<code>", "<error>"],
    "prompt_format": "<bos><prompt> {natural language} <eos><code>",
    "repair_format": "<bos><prompt> Fix this LimeScript program. It fails with error: {err}\\n\\n{broken head ~550 chars}<eos><code>",
    "genres": ["snake", "minesweeper", "tower defense", "pong", "breakout", "flappy",
               "space invaders", "catcher", "dodger", "runner", "maze coins", "memory pairs",
               "tic tac toe", "whack-a-mole", "stacker", "balloon pop", "reaction test",
               "rhythm lanes", "fish feeding"],
    "training": {
        "step": final_step,
        "train_loss_avg_last10": round(avg_last, 4),
        "val_loss_best": best_val,
        "train_tokens": corpus["train_tokens"],
        "val_tokens": corpus["val_tokens"],
        "n_seqs": corpus["n_seqs"],
        "seq": corpus["seq"],
    },
}
with open(os.path.join(ROOT, "web/model/config.json"), "w") as f:
    json.dump(config, f, indent=2)

meta = {
    "step": final_step,
    "vocab_size": corpus["vocab_size"],
    "params": 20827520,
    "max_seq": corpus["seq"],
    "quant": "int8 dynamic",
    "genres": len(config["genres"]),
}
with open(os.path.join(ROOT, "web/model/export_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
os.remove(os.path.join(ART, "export_meta.json")) if os.path.exists(os.path.join(ART, "export_meta.json")) else None
with open(os.path.join(ART, "export_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("config + export_meta written for v0.5.0 at step", final_step)
