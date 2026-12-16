// LimegemRaptor - canvas presentation layer.
// PRESENTATION ONLY: every frame it renders the authoritative state exported by
// the LimeScript WASM VM (Rust). Sprites are generated procedurally from the
// entity kind; no external assets required.

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.bg = "#101418";
    this.camera = { x: 400, y: 300, zoom: 1 };
    this.spriteCache = new Map();
  }

  draw(state, dims) {
    const ctx = this.ctx;
    const W = this.canvas.width, H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (state.background) this.bg = state.background;
    // dimension backdrop
    ctx.fillStyle = this.bg;
    ctx.fillRect(0, 0, W, H);
    if (state.scene) {
      ctx.fillStyle = "rgba(255,255,255,0.05)";
      ctx.font = "bold 11px monospace";
      ctx.fillText(state.scene.toUpperCase(), 10, 18);
    }
    const cfgW = dims.width, cfgH = dims.height;
    const zoom = state.camera.zoom || 1;
    // engine camera defaults to (0,0) — treat 0 as "unset" so cameraless games
    // render 1:1 instead of shifting +cfgW/2,+cfgH/2 off the canvas.
    const cx = (state.camera.x || cfgW / 2) - cfgW / 2;
    const cy = (state.camera.y || cfgH / 2) - cfgH / 2;
    const is3d = (dims.dimension === "3d");
    for (const e of state.entities) {
      let sx = (e.x - cx) * zoom;
      let sy = (e.y - cy) * zoom;
      const scale = zoom;
      const size = Math.max(6, (e.size ? parseFloat(e.size) : 24)) * scale;
      const z = e.z || 0;
      if (is3d && z > 0) {
        // elevation shadow
        ctx.fillStyle = "rgba(0,0,0,0.35)";
        ctx.beginPath();
        ctx.ellipse(sx, sy, size * 0.6, size * 0.28, 0, 0, Math.PI * 2);
        ctx.fill();
        sy -= z * scale * 0.8;
      }
      const sprite = this.sprite(e.sprite, size);
      ctx.drawImage(sprite, sx - size / 2, sy - size / 2, size, size);
    }
    this.drawHud(state);
  }

  sprite(name, size) {
    const key = name + "@" + Math.round(size / 4);
    if (this.spriteCache.has(key)) return this.spriteCache.get(key);
    const c = document.createElement("canvas");
    c.width = 32; c.height = 32;
    const g = c.getContext("2d");
    let h = 5381;
    for (const ch of name) h = (h * 33 + ch.charCodeAt(0)) >>> 0;
    const hue = h % 360;
    const kind = name.toLowerCase();
    g.fillStyle = `hsl(${hue}, 65%, 55%)`;
    if (kind.includes("coin") || kind.includes("gem") || kind.includes("gold") || kind.includes("shard") || kind.includes("crystal") || kind.includes("token") || kind.includes("chip")) {
      g.beginPath(); g.arc(16, 16, 11, 0, Math.PI * 2); g.fill();
      g.fillStyle = `hsl(${hue}, 80%, 75%)`;
      g.beginPath(); g.arc(16, 16, 6, 0, Math.PI * 2); g.fill();
    } else if (kind.includes("flag") || kind.includes("goal") || kind.includes("gate") || kind.includes("stairs") || kind.includes("socket")) {
      g.fillStyle = `hsl(${hue}, 70%, 45%)`;
      g.fillRect(6, 24, 4, 6);
      g.fillStyle = `hsl(${hue}, 85%, 62%)`;
      g.beginPath(); g.moveTo(10, 24); g.lineTo(26, 18); g.lineTo(10, 12); g.fill();
    } else if (kind.includes("wall") || kind.includes("block") || kind.includes("crate") || kind.includes("floor")) {
      g.fillStyle = kind.includes("floor") ? `hsl(${hue}, 18%, 24%)` : `hsl(${hue}, 30%, 40%)`;
      g.fillRect(2, 2, 28, 28);
      g.strokeStyle = "rgba(255,255,255,0.15)";
      g.strokeRect(2.5, 2.5, 27, 27);
    } else if (kind.includes("hero") || kind.includes("player") || kind.includes("ship") || kind.includes("car") || kind.includes("paddle") || kind.includes("survivor")) {
      g.fillRect(8, 6, 16, 20);
      g.fillStyle = `hsl(${hue}, 70%, 75%)`;
      g.fillRect(11, 9, 4, 4); g.fillRect(18, 9, 4, 4);
      g.fillStyle = `hsl(${hue}, 60%, 35%)`;
      g.fillRect(8, 22, 16, 6);
    } else if (kind.includes("rain") || kind.includes("drop") || kind.includes("spark") || kind.includes("shot") || kind.includes("bullet")) {
      g.fillStyle = `hsl(${hue}, 70%, 65%)`;
      g.fillRect(14, 4, 4, 24);
    } else {
      // generic entity: rounded body + eye
      g.beginPath();
      g.roundRect ? g.roundRect(5, 7, 22, 20, 6) : g.rect(5, 7, 22, 20);
      g.fill();
      g.fillStyle = "#fff";
      g.beginPath(); g.arc(20, 13, 3.2, 0, Math.PI * 2); g.fill();
      g.fillStyle = "#111";
      g.beginPath(); g.arc(21, 13, 1.6, 0, Math.PI * 2); g.fill();
    }
    this.spriteCache.set(key, c);
    return c;
  }

  drawHud(state) {
    const ctx = this.ctx;
    let y = 30;
    for (const [id, text] of Object.entries(state.ui || {})) {
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      const w = ctx.measureText(text).width + 12;
      ctx.font = "bold 13px monospace";
      ctx.fillRect(10, y - 13, Math.max(w, 60), 20);
      ctx.fillStyle = "#e8f0ff";
      ctx.fillText(text, 16, y + 1);
      y += 24;
    }
    for (const bar of state.bars || []) {
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      ctx.fillRect(10, y - 10, 140, 12);
      const color = (bar.color && /^#[0-9a-f]{6}$/i.test(bar.color)) ? bar.color : "#5fd97e";
      ctx.fillStyle = color;
      ctx.fillRect(12, y - 8, Math.max(0, Math.min(1, bar.value)) * 136, 8);
      ctx.fillStyle = "#9fb0c8";
      ctx.font = "10px monospace";
      ctx.fillText(bar.id, 155, y);
      y += 18;
    }
    if (state.messages && state.messages.length) {
      ctx.fillStyle = "rgba(20,26,40,0.85)";
      ctx.fillRect(10, this.canvas.height - 34, this.canvas.width - 20, 24);
      ctx.fillStyle = "#ffd97e";
      ctx.font = "bold 12px monospace";
      ctx.fillText(state.messages[state.messages.length - 1], 18, this.canvas.height - 17);
    }
    if (state.errors && state.errors.length) {
      ctx.fillStyle = "#ff6b6b";
      ctx.font = "11px monospace";
      ctx.fillText("runtime errors: " + state.errors.length + " (see AI panel)", 12, this.canvas.height - 40);
    }
  }
}
