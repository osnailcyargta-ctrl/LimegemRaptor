# LimegemRaptor - heuristic visual frame analyzer (offline parity with the JS analyzer)
# Produces a textual "visual report" from a screenshot that the autonomous loop can use.
import numpy as np


def analyze_frame(rgb_array):
    """rgb_array: HxWx3 uint8. Returns a text summary of the frame."""
    a = np.asarray(rgb_array, dtype=np.float32)
    lum = a[..., 0] * 0.3 + a[..., 1] * 0.59 + a[..., 2] * 0.11
    mean = float(lum.mean())
    std = float(lum.std())
    # coarse palette histogram (5 bits/channel)
    q = (a[..., 0] >> 5).astype(np.int32) * 64 + (a[..., 1] >> 5).astype(np.int32) * 8 + (a[..., 2] >> 5)
    vals, counts = np.unique(q, return_counts=True)
    order = np.argsort(-counts)[:3]
    dominant = " ".join("rgb%dx%d" % (int(vals[i]), int(counts[i])) for i in order)
    # edge density (gradient magnitude proxy)
    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    density = float(gx + gy)
    return ("frame stats: mean-luminance=%.1f contrast-std=%.1f edge-density=%.2f dominant=%s"
            % (mean, std, density, dominant))


def analyze_pair(prev, cur):
    """Motion delta between two frames (simple change detector)."""
    a = np.asarray(prev, dtype=np.int16)
    b = np.asarray(cur, dtype=np.int16)
    delta = np.abs(a - b).mean()
    return "frame delta=%.2f (%s)" % (delta, "moving" if delta > 2.0 else "static")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    print(analyze_frame(frame))
    print(analyze_pair(frame, frame))
