//! Reference game host implementing the full engine semantics behind LimeScript:
//! entity store, transform + body integration, AABB collision events, timer
//! scheduling, input state, camera, UI, audio events and JSON state export.
//! Used by the WASM browser build and the native test harness; the Bevy
//! backend implements the same `GameHost` trait with real ECS rendering.

use limescript_core::ast::GameConfig;
use limescript_core::host::GameHost;
use limescript_core::interp::Interpreter;
use limescript_core::value::{MapRef, Scope, Value};
use limescript_core::{parse_program, Severity};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

#[derive(Clone)]
pub struct EntityRec {
    pub kind: String,
    pub props: MapRef,
    pub uses: Vec<String>,
    pub alive: bool,
}

#[derive(Default, Clone)]
pub struct InputState {
    pub axis_x: f64,
    pub axis_y: f64,
    pub pressed: HashSet<String>,
    pub down: HashSet<String>,
    pub mouse_x: f64,
    pub mouse_y: f64,
    pub mouse_down: bool,
}

#[derive(Default)]
pub struct WasmHost {
    pub entities: HashMap<u32, EntityRec>,
    pub next_id: u32,
    pub logs: Vec<String>,
    pub ui_texts: HashMap<String, String>,
    pub ui_bars: HashMap<String, (f64, Option<String>)>,
    pub messages: Vec<String>,
    pub sfx: Vec<(String, f64)>,
    pub tones: Vec<(f64, f64, String)>,
    pub camera_follow: Option<u32>,
    pub camera_x: f64,
    pub camera_y: f64,
    pub camera_zoom: f64,
    pub background: Option<String>,
    pub gravity: f64,
    pub ground_y: f64,
    pub storage: HashMap<String, Value>,
    pub input: InputState,
    pub now: f64,
    pub scene: String,
    pub restart_requested: bool,
    pub load_scene: Option<String>,
    pub errors: Vec<String>,
    pub spawned: u64,
    pub despawned: u64,
    pub exploding: Vec<(f64, f64, f64, f64)>,
    pub pairs: HashSet<(u32, u32)>,
    pub collide_events: Vec<(u32, u32, String, String)>,
}

impl WasmHost {
    pub fn new(width: f64, height: f64) -> Self {
        WasmHost {
            ground_y: height - 40.0,
            camera_zoom: 1.0,
            ..Default::default()
        }
    }

    pub fn reset_entities(&mut self) {
        self.entities.clear();
        self.pairs.clear();
        self.ui_texts.clear();
        self.ui_bars.clear();
        self.messages.clear();
        self.spawned = 0;
        self.despawned = 0;
    }

    pub fn solid_size(rec: &EntityRec) -> (f64, f64) {
        let p = rec.props.borrow();
        let sx = p.get("size_x").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let sy = p.get("size_y").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if sx > 0.0 && sy > 0.0 {
            return (sx, sy);
        }
        let s = p.get("size").and_then(|v| v.as_f64()).unwrap_or(24.0);
        (s, s)
    }

    /// Integrate velocity/gravity and detect collision pairs.
    pub fn integrate(&mut self, dt: f64, gravity_default: f64) {
        let ids: Vec<u32> = self.entities.keys().cloned().collect();
        for id in ids {
            let rec = match self.entities.get(&id) {
                Some(r) if r.alive => r.clone(),
                _ => continue,
            };
            let has_body = rec.props.borrow().contains_key("body");
            if !has_body {
                continue;
            }
            let body = match rec.props.borrow().get("body").cloned() {
                Some(Value::Map(b)) => b,
                _ => continue,
            };
            let mut b = body.borrow_mut();
            let mut vx = b.get("velocity_x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let mut vy = b.get("velocity_y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let use_gravity = b.get("gravity").map(|v| v.truthy()).unwrap_or(false);
            drop(b);
            if use_gravity {
                let g = if self.gravity != 0.0 { self.gravity } else { gravity_default };
                vy += g * dt;
            }
            let mut props = rec.props.borrow_mut();
            let mut x = props.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let mut y = props.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            x += vx * dt;
            y += vy * dt;
            let mut on_ground = false;
            if use_gravity && y >= self.ground_y {
                y = self.ground_y;
                vy = 0.0;
                on_ground = true;
            }
            props.insert("x".into(), Value::Float(x));
            props.insert("y".into(), Value::Float(y));
            let body_map = props.get("body").cloned();
            if let Some(Value::Map(bm)) = body_map {
                bm.borrow_mut().insert("velocity_x".into(), Value::Float(vx));
                bm.borrow_mut().insert("velocity_y".into(), Value::Float(vy));
                bm.borrow_mut().insert("on_ground".into(), Value::Bool(on_ground));
            }
        }
        self.detect_collisions();
    }

    fn detect_collisions(&mut self) {
        let ids: Vec<u32> = self.entities.keys().cloned().collect();
        let mut live = Vec::new();
        for id in &ids {
            if let Some(r) = self.entities.get(id) {
                if r.alive {
                    live.push((*id, r.clone()));
                }
            }
        }
        let mut current: HashSet<(u32, u32)> = HashSet::new();
        let mut events = Vec::new();
        for i in 0..live.len() {
            for j in (i + 1)..live.len() {
                let (ida, ra) = &live[i];
                let (idb, rb) = &live[j];
                let (sax, say) = WasmHost::solid_size(ra);
                let (sbx, sby) = WasmHost::solid_size(rb);
                let pa = ra.props.borrow();
                let pb = rb.props.borrow();
                let ax = pa.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let ay = pa.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let bx = pb.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let by = pb.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let az = pa.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let bz = pb.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0);
                drop(pa);
                drop(pb);
                if (az - bz).abs() > 40.0 {
                    continue; // different elevation planes (3d arena semantics)
                }
                let overlap = (ax - bx).abs() < (sax + sbx) * 0.5 && (ay - by).abs() < (say + sby) * 0.5;
                let key = if ida < idb { (*ida, *idb) } else { (*idb, *ida) };
                if overlap {
                    if self.pairs.insert(key) {
                        if ida < idb {
                            events.push((*ida, *idb, ra.kind.clone(), rb.kind.clone()));
                        } else {
                            events.push((*idb, *ida, rb.kind.clone(), ra.kind.clone()));
                        }
                    }
                    current.insert(key);
                }
            }
        }
        self.pairs = current;
        self.collide_events = events;
    }

    pub fn apply_explosions(&mut self) {
        let ex = std::mem::take(&mut self.exploding);
        for (x, y, radius, power) in ex {
            for rec in self.entities.values_mut() {
                if !rec.alive {
                    continue;
                }
                let px = rec.props.borrow().get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let py = rec.props.borrow().get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let dx = px - x;
                let dy = py - y;
                let d = (dx * dx + dy * dy).sqrt();
                if d < radius && d > 0.001 {
                    if let Some(Value::Map(b)) = rec.props.borrow().get("body").cloned() {
                        let mut b = b.borrow_mut();
                        let vx = b.get("velocity_x").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let vy = b.get("velocity_y").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        b.insert("velocity_x".into(), Value::Float(vx + dx / d * power * 60.0));
                        b.insert("velocity_y".into(), Value::Float(vy + dy / d * power * 60.0));
                    }
                }
            }
        }
    }

    pub fn state_json(&self, interp_errors: &[String], parse_ok: bool) -> String {
        let mut entities = Vec::new();
        for (id, rec) in &self.entities {
            if !rec.alive {
                continue;
            }
            let p = rec.props.borrow();
            let mut obj = serde_json::Map::new();
            obj.insert("id".into(), serde_json::json!(id));
            obj.insert("kind".into(), serde_json::json!(rec.kind));
            obj.insert("x".into(), serde_json::json!(p.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0)));
            obj.insert("y".into(), serde_json::json!(p.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0)));
            obj.insert("z".into(), serde_json::json!(p.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0)));
            obj.insert("sprite".into(), serde_json::json!(p.get("sprite").map(|v| v.to_output_string()).unwrap_or_else(|| rec.kind.clone())));
            for (k, v) in p.iter() {
                if matches!(k.as_str(), "x" | "y" | "z" | "sprite" | "kind" | "body" | "uses" | "transform") {
                    continue;
                }
                match v {
                    Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Str(_) => {
                        obj.insert(k.clone(), serde_json::json!(v.to_output_string()));
                    }
                    _ => {}
                }
            }
            entities.push(serde_json::Value::Object(obj));
        }
        let ui: serde_json::Map<String, serde_json::Value> = self
            .ui_texts
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::json!(v)))
            .collect();
        let bars: Vec<serde_json::Value> = self
            .ui_bars
            .iter()
            .map(|(k, (v, c))| serde_json::json!({"id": k, "value": v, "color": c}))
            .collect();
        let follow = self
            .camera_follow
            .and_then(|id| self.entities.get(&id))
            .map(|r| {
                let p = r.props.borrow();
                serde_json::json!([p.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0),
                                   p.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0)])
            });
        let cam = match follow {
            Some(v) => serde_json::json!({"x": v[0], "y": v[1], "zoom": self.camera_zoom}),
            None => serde_json::json!({"x": self.camera_x, "y": self.camera_y, "zoom": self.camera_zoom}),
        };
        let state = serde_json::json!({
            "entities": entities,
            "entity_count": entities.len(),
            "ui": ui,
            "bars": bars,
            "messages": self.messages,
            "sfx": self.sfx.iter().map(|(n, v)| serde_json::json!({"name": n, "vol": v})).collect::<Vec<_>>(),
            "tones": self.tones.iter().map(|(f, d, k)| serde_json::json!({"freq": f, "dur": d, "kind": k})).collect::<Vec<_>>(),
            "camera": cam,
            "background": self.background,
            "scene": self.scene,
            "logs": self.logs,
            "errors": interp_errors,
            "parse_ok": parse_ok,
            "spawned": self.spawned,
            "despawned": self.despawned,
            "explosions": self.exploding.iter().map(|(x, y, r, p)| serde_json::json!([x, y, r, p])).collect::<Vec<_>>(),
            "time": self.now,
        });
        state.to_string()
    }
}

/// Wrapper so the shared host can satisfy `GameHost` (orphan rule).
pub struct HostRc(pub Rc<RefCell<WasmHost>>);

impl GameHost for HostRc {
    fn spawn_entity(&mut self, kind: &str, x: f64, y: f64, z: f64, props: Value) -> u32 {
        let mut h = self.0.borrow_mut();
        let id = h.next_id;
        h.next_id += 1;
        let mut uses = Vec::new();
        if let Value::Map(m) = &props {
            if let Some(Value::List(l)) = m.borrow().get("uses").cloned() {
                for v in l.borrow().iter() {
                    uses.push(v.to_output_string());
                }
            }
        }
        h.entities.insert(id, EntityRec { kind: kind.to_string(), props: to_map(props), uses, alive: true });
        h.spawned += 1;
        id
    }
    fn despawn_entity(&mut self, id: u32) {
        let mut h = self.0.borrow_mut();
        if let Some(r) = h.entities.get_mut(&id) {
            if r.alive {
                r.alive = false;
                h.despawned += 1;
            }
        }
        h.pairs.retain(|(a, b)| *a != id && *b != id);
    }
    fn get_prop(&self, id: u32, path: &[String]) -> Option<Value> {
        let h = self.0.borrow();
        let rec = h.entities.get(&id)?;
        if path.len() == 1 && path[0] == "kind" {
            return Some(Value::Str(Rc::new(rec.kind.clone())));
        }
        let mut cur = Value::Map(rec.props.clone());
        for (i, seg) in path.iter().enumerate() {
            match cur {
                Value::Map(m) => {
                    let next = m.borrow().get(seg).cloned();
                    match next {
                        Some(v) if i == path.len() - 1 => return Some(v),
                        Some(v) => cur = v,
                        None => return None,
                    }
                }
                _ => return None,
            }
        }
        None
    }
    fn set_prop(&mut self, id: u32, path: &[String], v: Value) {
        let mut h = self.0.borrow_mut();
        if let Some(rec) = h.entities.get_mut(&id) {
            let mut cur = rec.props.clone();
            for (i, seg) in path.iter().enumerate() {
                let is_last = i == path.len() - 1;
                let existing = cur.borrow().get(seg).cloned();
                match (existing, is_last) {
                    (Some(Value::Map(m)), false) => cur = m,
                    (Some(Value::Map(m)), true) => {
                        m.borrow_mut().insert(seg.clone(), v);
                        return;
                    }
                    (_, true) => {
                        cur.borrow_mut().insert(seg.clone(), v);
                        return;
                    }
                    (_, false) => {
                        let m: MapRef = Rc::new(RefCell::new(HashMap::new()));
                        cur.borrow_mut().insert(seg.clone(), Value::Map(m.clone()));
                        cur = m;
                    }
                }
            }
        }
    }
    fn entity_kind(&self, id: u32) -> Option<String> {
        self.0.borrow().entities.get(&id).map(|r| r.kind.clone())
    }
    fn has_component(&self, id: u32, comp: &str) -> bool {
        let h = self.0.borrow();
        match h.entities.get(&id) {
            Some(r) => r.uses.iter().any(|u| u == comp),
            None => false,
        }
    }
    fn first_of_kind(&self, kind: &str) -> Option<u32> {
        let h = self.0.borrow();
        h.entities
            .iter()
            .filter(|(_, r)| r.alive && r.kind == kind)
            .map(|(id, _)| *id)
            .min()
    }
    fn entities_of_kind(&self, kind: &str) -> Vec<u32> {
        let h = self.0.borrow();
        let mut out: Vec<u32> = h
            .entities
            .iter()
            .filter(|(_, r)| r.alive && r.kind == kind)
            .map(|(id, _)| *id)
            .collect();
        out.sort();
        out
    }
    fn nearest_of_kind(&self, kind: &str, x: f64, y: f64) -> Option<u32> {
        let h = self.0.borrow();
        let mut best: Option<(u32, f64)> = None;
        for (id, r) in &h.entities {
            if !r.alive || r.kind != kind {
                continue;
            }
            let p = r.props.borrow();
            let ex = p.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let ey = p.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let d = (ex - x) * (ex - x) + (ey - y) * (ey - y);
            if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((*id, d));
            }
        }
        best.map(|(id, _)| id)
    }
    fn nearest_enemy_of(&self, id: u32) -> Option<u32> {
        let h = self.0.borrow();
        let me = h.entities.get(&id)?;
        let my_team = me.props.borrow().get("team").map(|v| v.to_output_string());
        let mut best: Option<(u32, f64)> = None;
        for (oid, r) in &h.entities {
            if !r.alive || oid == &id {
                continue;
            }
            let other_team = r.props.borrow().get("team").map(|v| v.to_output_string());
            if my_team == other_team {
                continue;
            }
            let p = r.props.borrow();
            let ex = p.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let ey = p.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let mx = me.props.borrow().get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let my = me.props.borrow().get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let d = (ex - mx) * (ex - mx) + (ey - my) * (ey - my);
            if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((*oid, d));
            }
        }
        best.map(|(id, _)| id)
    }
    fn occupied(&self, x: f64, y: f64, kind: &str, radius: f64) -> bool {
        let h = self.0.borrow();
        h.entities.values().any(|r| {
            if !r.alive || r.kind != kind {
                return false;
            }
            let p = r.props.borrow();
            let ex = p.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let ey = p.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            (ex - x).abs() < radius && (ey - y).abs() < radius
        })
    }
    fn log(&mut self, msg: String) {
        let mut h = self.0.borrow_mut();
        if h.logs.len() > 400 {
            h.logs.drain(0..200);
        }
        h.logs.push(msg);
    }
    fn ui_text(&mut self, id: &str, content: &str) {
        self.0.borrow_mut().ui_texts.insert(id.to_string(), content.to_string());
    }
    fn ui_bar(&mut self, id: &str, v: f64, color: Option<String>) {
        self.0.borrow_mut().ui_bars.insert(id.to_string(), (v.clamp(0.0, 1.0), color));
    }
    fn ui_message(&mut self, msg: &str) {
        let mut h = self.0.borrow_mut();
        if h.messages.len() < 20 {
            h.messages.push(msg.to_string());
        }
    }
    fn play_sfx(&mut self, name: &str, vol: f64) {
        let mut h = self.0.borrow_mut();
        if h.sfx.len() < 40 {
            h.sfx.push((name.to_string(), vol));
        }
    }
    fn play_tone(&mut self, freq: f64, dur: f64, kind: &str) {
        let mut h = self.0.borrow_mut();
        if h.tones.len() < 40 {
            h.tones.push((freq, dur, kind.to_string()));
        }
    }
    fn camera_follow(&mut self, id: u32) {
        self.0.borrow_mut().camera_follow = Some(id);
    }
    fn camera_set(&mut self, x: f64, y: f64) {
        let mut h = self.0.borrow_mut();
        h.camera_follow = None;
        h.camera_x = x;
        h.camera_y = y;
    }
    fn camera_zoom(&mut self, z: f64) {
        self.0.borrow_mut().camera_zoom = z;
    }
    fn scene_load(&mut self, name: &str) {
        let mut h = self.0.borrow_mut();
        h.load_scene = Some(name.to_string());
        h.restart_requested = true;
    }
    fn scene_restart(&mut self) {
        self.0.borrow_mut().restart_requested = true;
    }
    fn scene_background(&mut self, hex: &str) {
        self.0.borrow_mut().background = Some(hex.to_string());
    }
    fn scene_name(&self) -> String {
        self.0.borrow().scene.clone()
    }
    fn set_gravity(&mut self, g: f64) {
        self.0.borrow_mut().gravity = g;
    }
    fn apply_force(&mut self, id: u32, fx: f64, fy: f64) {
        let mut h = self.0.borrow_mut();
        if let Some(r) = h.entities.get_mut(&id) {
            if let Some(Value::Map(b)) = r.props.borrow().get("body").cloned() {
                let mut b = b.borrow_mut();
                let vx = b.get("velocity_x").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let vy = b.get("velocity_y").and_then(|v| v.as_f64()).unwrap_or(0.0);
                b.insert("velocity_x".into(), Value::Float(vx + fx));
                b.insert("velocity_y".into(), Value::Float(vy + fy));
            }
        }
    }
    fn explode(&mut self, x: f64, y: f64, radius: f64, power: f64) {
        let mut h = self.0.borrow_mut();
        h.exploding.push((x, y, radius, power));
    }
    fn storage_get(&self, key: &str) -> Option<Value> {
        self.0.borrow().storage.get(key).cloned()
    }
    fn storage_set(&mut self, key: &str, v: Value) {
        self.0.borrow_mut().storage.insert(key.to_string(), v);
    }
    fn now(&self) -> f64 {
        self.0.borrow().now
    }
    fn input_axis_x(&self) -> f64 {
        self.0.borrow().input.axis_x
    }
    fn input_axis_y(&self) -> f64 {
        self.0.borrow().input.axis_y
    }
    fn input_pressed(&self, key: &str) -> bool {
        self.0.borrow().input.pressed.contains(key)
    }
    fn input_down(&self, key: &str) -> bool {
        self.0.borrow().input.down.contains(key)
    }
    fn mouse_x(&self) -> f64 {
        self.0.borrow().input.mouse_x
    }
    fn mouse_y(&self) -> f64 {
        self.0.borrow().input.mouse_y
    }
    fn mouse_down(&self) -> bool {
        self.0.borrow().input.mouse_down
    }
}

fn to_map(v: Value) -> MapRef {
    match v {
        Value::Map(m) => m,
        _ => Rc::new(RefCell::new(HashMap::new())),
    }
}

/// High-level engine handle: parse -> load -> run loop -> state export.
pub struct Engine {
    pub interp: Option<Rc<RefCell<Interpreter>>>,
    pub host: HostRc,
    pub parse_errors: Vec<limescript_core::Diagnostic>,
    pub config: Option<GameConfig>,
    pub source: String,
}

impl Engine {
    pub fn new(width: f64, height: f64) -> Engine {
        Engine {
            interp: None,
            host: HostRc(Rc::new(RefCell::new(WasmHost::new(width, height)))),
            parse_errors: Vec::new(),
            config: None,
            source: String::new(),
        }
    }

    pub fn load_script(&mut self, src: &str) -> Result<(), String> {
        self.source = src.to_string();
        let prog = parse_program(src).map_err(|d| {
            self.parse_errors = d.clone();
            d.iter()
                .map(|x| format!("Parse error: {} (line {})", x.message, x.line))
                .collect::<Vec<_>>()
                .join("; ")
        })?;
        self.parse_errors = Vec::new();
        self.config = prog.game.clone();
        let mut host = WasmHost::new(
            prog.game.as_ref().map(|g| g.width as f64).unwrap_or(800.0),
            prog.game.as_ref().map(|g| g.height as f64).unwrap_or(600.0),
        );
        host.background = prog.game.as_ref().and_then(|g| g.background.clone());
        host.gravity = prog.game.as_ref().and_then(|g| g.gravity).unwrap_or(0.0);
        self.host = HostRc(Rc::new(RefCell::new(host)));
        let interp = Interpreter::new(prog, Box::new(HostRc(self.host.0.clone())));
        let diags = interp.borrow_mut().load();
        if diags.iter().any(|d| d.severity == Severity::Error) {
            self.parse_errors = diags;
        }
        self.interp = Some(interp);
        Ok(())
    }

    pub fn start(&mut self) {
        self.host.0.borrow_mut().reset_entities();
        if let Some(i) = &self.interp {
            i.borrow_mut().fire_start();
            let errs = i.borrow_mut().take_errors();
            if !errs.is_empty() {
                self.host.0.borrow_mut().errors.extend(errs);
            }
        }
    }

    pub fn reset(&mut self) {
        self.host.0.borrow_mut().reset_entities();
        self.start();
    }

    pub fn tick(&mut self, dt: f64) {
        let dt = dt.clamp(0.0, 0.1);
        {
            let mut h = self.host.0.borrow_mut();
            h.now += dt;
            h.messages.clear();
            h.sfx.clear();
            h.tones.clear();
            h.collide_events.clear();
        }
        if let Some(i) = &self.interp {
            {
                let mut interp = i.borrow_mut();
                interp.fire_update(dt);
                let g = self.host.0.borrow().gravity;
                {
                    let mut h = self.host.0.borrow_mut();
                    h.apply_explosions();
                    h.integrate(dt, g);
                }
                let events = std::mem::take(&mut self.host.0.borrow_mut().collide_events);
                for (ida, idb, ka, kb) in &events {
                    interp.fire_collide(ka, *ida, kb, *idb);
                }
                interp.tick_timers(dt);
            }
            let errs = i.borrow_mut().take_errors();
            if !errs.is_empty() {
                let mut h = self.host.0.borrow_mut();
                for e in errs {
                    h.logs.push(e);
                }
            }
        }
        let restart = self.host.0.borrow().restart_requested;
        if restart {
            let scene = self.host.0.borrow().load_scene.clone();
            let mut h = self.host.0.borrow_mut();
            h.restart_requested = false;
            h.load_scene = None;
            if let Some(s) = scene {
                h.scene = s;
            }
            drop(h);
            self.reset();
        }
    }

    pub fn set_input(&mut self, json: &str) -> Result<(), String> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let mut h = self.host.0.borrow_mut();
        let ax = v.get("axes").and_then(|a| a.get(0)).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let ay = v.get("axes").and_then(|a| a.get(1)).and_then(|x| x.as_f64()).unwrap_or(0.0);
        h.input.axis_x = ax.clamp(-1.0, 1.0);
        h.input.axis_y = ay.clamp(-1.0, 1.0);
        let arr = |key: &str| -> Vec<String> {
            v.get(key)
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
                .unwrap_or_default()
        };
        h.input.pressed = arr("pressed").into_iter().collect();
        h.input.down = arr("down").into_iter().collect();
        h.input.mouse_x = v.get("mouse").and_then(|m| m.get("x")).and_then(|x| x.as_f64()).unwrap_or(0.0);
        h.input.mouse_y = v.get("mouse").and_then(|m| m.get("y")).and_then(|x| x.as_f64()).unwrap_or(0.0);
        h.input.mouse_down = v.get("mouse").and_then(|m| m.get("down")).and_then(|x| x.as_bool()).unwrap_or(false);
        Ok(())
    }

    pub fn fire_pressed_inputs(&mut self, keys: &[String]) {
        if let Some(i) = &self.interp {
            let mut interp = i.borrow_mut();
            for k in keys {
                interp.fire_input(k);
            }
        }
    }

    pub fn fire_input_key(&mut self, key: &str) {
        if let Some(i) = &self.interp {
            i.borrow_mut().fire_input(key);
        }
    }

    pub fn state(&self) -> String {
        let mut errs = self.host.0.borrow().errors.clone();
        for d in &self.parse_errors {
            errs.push(format!("Parse error: {} (line {})", d.message, d.line));
        }
        let parse_ok = self.parse_errors.is_empty();
        self.host.0.borrow().state_json(&errs, parse_ok)
    }
}
