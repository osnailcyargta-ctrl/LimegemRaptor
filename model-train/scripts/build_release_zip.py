#!/usr/bin/env python3
"""Build the LimegemRaptor model release zip.

Collects the browser graphs (bundled in web/model/), the training-time
artifacts (model-train/artifacts/), reports and docs into one zip that is:
  1. the artifact handed to users ("current model data"), and
  2. a valid "bring your own model" bundle for the app's Upload model (.zip)
     feature (tokenizer.json + model_prefill_*.onnx + model_decode_*.onnx).

Usage: python model-train/scripts/build_release_zip.py <output.zip>
Pure stdlib; deterministic entry order; writes SHA256SUMS.txt inside the zip.
"""
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (script is model-train/scripts/)

# v0.5.0: lean browser zip — the two int8 inference graphs, tokenizer, config,
# docs and metas. The fp16 safetensors ship in the separate training bundle.
ENTRIES = [
    (ROOT / "web/model/config.json", "config.json"),
    (ROOT / "web/model/tokenizer.json", "tokenizer.json"),
    (ROOT / "web/model/model_prefill_int8.onnx", "model_prefill_int8.onnx"),
    (ROOT / "web/model/model_decode_int8.onnx", "model_decode_int8.onnx"),
    (ROOT / "web/model/README.md", "README-MODEL.md"),
    (ROOT / "model-train/artifacts/train_log_ft.jsonl", "meta/train_log_ft.jsonl"),
    (ROOT / "model-train/artifacts/corpus_meta.json", "meta/corpus_meta.json"),
    (ROOT / "model-train/artifacts/export_meta.json", "meta/export_meta.json"),
    (ROOT / "model-train/artifacts/browser_graphs_meta.json", "meta/browser_graphs_meta.json"),
    (ROOT / "model-train/docs/TRAINING.md", "docs/TRAINING.md"),
    (ROOT / "model-train/eval/E2E_REPORT.md", "docs/E2E_REPORT.md"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(out_path: str) -> int:
    missing = [p for p, _ in ENTRIES if not p.is_file()]
    if missing:
        print("ERROR: missing required entries:")
        for p in missing:
            print("  -", p)
        return 1

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        # Stored (no compression): ONNX int8 and fp16 weights are incompressible
        # and this keeps browser-side unzipping fast.
        for src, arc in ENTRIES:
            z.write(src, arc)
        sums = "\n".join(f"{sha256(src)}  {arc}" for src, arc in ENTRIES)
        z.writestr("SHA256SUMS.txt", sums + "\n")

    total = out.stat().st_size
    print(f"built {out} ({total / 1048576:.1f} MB, {len(ENTRIES) + 1} entries)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
