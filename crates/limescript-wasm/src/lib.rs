//! WASM surface of the LimeScript engine. All game logic (parsing, event
//! execution, physics) runs inside this module; JavaScript only feeds input
//! and renders the exported state.

use limescript_host::Engine;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct LimeEngine {
    engine: Engine,
    input_keys: Vec<String>,
}

#[wasm_bindgen]
impl LimeEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(width: f64, height: f64) -> LimeEngine {
        LimeEngine { engine: Engine::new(width, height), input_keys: Vec::new() }
    }

    /// Parse a LimeScript program. Returns JSON:
    /// { ok, errors: [{line, message}], config: {title, dimension, width, height, background} }
    pub fn load_script(&mut self, src: &str) -> String {
        let mut resp = serde_json::Map::new();
        match self.engine.load_script(src) {
            Ok(_) => {
                resp.insert("ok".into(), serde_json::json!(true));
            }
            Err(e) => {
                resp.insert("ok".into(), serde_json::json!(false));
                resp.insert("message".into(), serde_json::json!(e));
            }
        }
        let errs: Vec<serde_json::Value> = self
            .engine
            .parse_errors
            .iter()
            .map(|d| serde_json::json!({"line": d.line, "message": d.message}))
            .collect();
        resp.insert("errors".into(), serde_json::json!(errs));
        if let Some(cfg) = &self.engine.config {
            resp.insert(
                "config".into(),
                serde_json::json!({
                    "title": cfg.title,
                    "dimension": cfg.dimension,
                    "width": cfg.width,
                    "height": cfg.height,
                    "background": cfg.background,
                }),
            );
        }
        serde_json::Value::Object(resp).to_string()
    }

    pub fn start(&mut self) {
        self.engine.start();
    }

    pub fn restart(&mut self) {
        self.engine.reset();
    }

    /// Advance the simulation. input_json:
    /// { "axes": [x, y], "pressed": ["jump", ...], "down": ["up", ...],
    ///   "mouse": {"x": 0, "y": 0, "down": false} }
    /// Returns the full game state as JSON.
    pub fn tick(&mut self, dt_ms: f64, input_json: &str) -> String {
        let _ = self.engine.set_input(input_json);
        let keys = std::mem::take(&mut self.input_keys);
        self.engine.fire_pressed_inputs(&keys);
        self.engine.tick(dt_ms / 1000.0);
        self.engine.state()
    }

    /// Queue an input key (e.g. "jump", "mouse") for the next tick.
    pub fn press_key(&mut self, key: &str) {
        self.input_keys.push(key.to_string());
    }

    pub fn state(&self) -> String {
        self.engine.state()
    }

    pub fn version() -> String {
        "LimeScript WASM runtime v0.1.0".into()
    }
}
