# LimegemRaptor - decoder-only Transformer LM (PyTorch)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelConfig:
    def __init__(self, vocab_size=6000, d_model=448, n_layers=8, n_heads=8,
                 d_ff=1792, max_pos=512, dropout=0.0):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_pos = max_pos
        self.dropout = dropout


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.n_heads = cfg.n_heads
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(att))
        h = self.ln2(x)
        h = self.fc2(F.gelu(self.fc1(h)))
        return x + self.drop(h)


class TransformerLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_pos, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # tied
        self.apply(self._init)
        sdpa_available = hasattr(F, "scaled_dot_product_attention")

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel()
        return n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.max_pos, "sequence too long"
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        if targets is not None:
            logits = self.head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=0)
            return logits, loss
        logits = self.head(x[:, -1:, :])
        return logits, None

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=200, temperature=0.85, top_k=40,
                 eos_id=None, device="cpu"):
        self.eval()
        out = idx
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_pos:]
            logits, _ = self.forward(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            out = torch.cat([out, nxt], dim=1)
            if eos_id is not None and nxt.item() == eos_id:
                break
        return out


def build_model(vocab_size, d_model=448, n_layers=8, n_heads=8, d_ff=1792, max_pos=512):
    cfg = ModelConfig(vocab_size, d_model, n_layers, n_heads, d_ff, max_pos)
    return TransformerLM(cfg)
