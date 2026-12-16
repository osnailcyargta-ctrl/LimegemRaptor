# LimegemRaptor - experimental vision encoder (patch-embedding CNN producing
# soft tokens for the LM). ARCHITECTURE ONLY: it is trained on synthetic shape
# scenes as a feasibility demo and is NOT integrated into the production
# generation loop. Kept modular per the LimegemRaptor design requirements.
import torch
import torch.nn as nn


class PatchEncoder(nn.Module):
    """Splits a frame into 16x16 patches, encodes each with a small CNN and
    projects to the language model's embedding dimension."""

    def __init__(self, d_model=448, patch=16, in_ch=3):
        super().__init__()
        self.patch = patch
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(64, d_model)
        self.pos = nn.Parameter(torch.randn(1, 1024, d_model) * 0.02)

    def forward(self, frames):
        # frames: B x 3 x H x W
        B, C, H, W = frames.shape
        p = self.patch
        patches = frames.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(-1, C, p, p)
        feats = self.conv(patches).flatten(1)
        tokens = self.proj(feats).reshape(B, -1, self.proj.out_features)
        n = tokens.size(1)
        return tokens + self.pos[:, :n]


def synthetic_scene(n=64, size=64):
    """Feasibility-training stub: renders colored shapes on a background."""
    frames = torch.zeros(n, 3, size, size)
    labels = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        bg = torch.rand(3) * 0.3
        frames[i] = bg.view(3, 1, 1)
        cx, cy = torch.randint(8, size - 8, (2,))
        r = int(torch.randint(6, 14, (1,)))
        color = torch.rand(3) * 0.6 + 0.4
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r * r
        for c in range(3):
            frames[i, c][mask] = color[c]
        labels[i] = int(torch.randint(0, 3, (1,)))
    return frames, labels


def train_demo(steps=200):
    enc = PatchEncoder()
    head = nn.Linear(448, 3)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3)
    frames, labels = synthetic_scene(128)
    for step in range(steps):
        idx = torch.randint(0, 128, (16,))
        tokens = enc(frames[idx]).mean(1)
        logits = head(tokens)
        loss = nn.functional.cross_entropy(logits, labels[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print("vision-encoder demo step", step, "loss", float(loss))
    return enc


if __name__ == "__main__":
    train_demo(steps=100)
    print("vision encoder demo complete (experimental, not production)")
