// LimegemRaptor - procedural WebAudio SFX (no external audio assets)

let actx = null;
export function audio() {
  if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
  return actx;
}

const NAMED = {
  jump: [520, 760, 0.09, "square", 0.25],
  pickup: [880, 1320, 0.08, "sine", 0.3],
  hurt: [220, 90, 0.14, "sawtooth", 0.3],
  laser: [900, 300, 0.08, "square", 0.22],
  boom: [140, 40, 0.22, "sawtooth", 0.35],
  hit: [300, 120, 0.1, "square", 0.3],
  score: [660, 990, 0.1, "sine", 0.3],
  bounce: [440, 520, 0.06, "sine", 0.25],
  build: [330, 440, 0.09, "square", 0.25],
  upgrade: [523, 784, 0.12, "sine", 0.3],
  eat: [392, 523, 0.08, "sine", 0.25],
  push: [180, 160, 0.06, "square", 0.2],
};

export function playSfx(name, vol) {
  try {
    const a = audio();
    const n = NAMED[name] || [440, 440, 0.07, "sine", 0.2];
    const [f0, f1, dur, type, v] = n;
    const o = a.createOscillator();
    const g = a.createGain();
    o.type = type;
    o.frequency.setValueAtTime(f0, a.currentTime);
    o.frequency.exponentialRampToValueAtTime(Math.max(30, f1), a.currentTime + dur);
    const vol = Math.min(0.5, (vol ?? 1) * v);
    g.gain.setValueAtTime(vol, a.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, a.currentTime + dur);
    o.connect(g).connect(a.destination);
    o.start();
    o.stop(a.currentTime + dur + 0.02);
  } catch (e) { /* audio unavailable */ }
}

export function playTone(freq, dur, kind) {
  try {
    const a = audio();
    const o = a.createOscillator();
    const g = a.createGain();
    o.type = ["sine", "square", "sawtooth", "triangle"].includes(kind) ? kind : "sine";
    o.frequency.setValueAtTime(Math.max(30, Math.min(4000, freq)), a.currentTime);
    const d = Math.max(0.02, Math.min(0.5, dur));
    g.gain.setValueAtTime(0.18, a.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, a.currentTime + d);
    o.connect(g).connect(a.destination);
    o.start();
    o.stop(a.currentTime + d + 0.02);
  } catch (e) { /* audio unavailable */ }
}
