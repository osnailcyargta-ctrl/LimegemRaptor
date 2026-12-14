//! Engine-facing host interface. LimeScript semantics live in the interpreter;
//! engine backends (Bevy native, WASM browser host, headless test host)
//! implement this trait so the language runtime stays modular.

use crate::value::Value;

pub trait GameHost {
    // ---- entities ----
    fn spawn_entity(&mut self, kind: &str, x: f64, y: f64, z: f64, props: Value) -> u32;
    fn despawn_entity(&mut self, id: u32);
    fn get_prop(&self, id: u32, path: &[String]) -> Option<Value>;
    fn set_prop(&mut self, id: u32, path: &[String], v: Value);
    fn entity_kind(&self, id: u32) -> Option<String>;
    fn has_component(&self, id: u32, comp: &str) -> bool;
    fn first_of_kind(&self, kind: &str) -> Option<u32>;
    fn entities_of_kind(&self, kind: &str) -> Vec<u32>;
    fn nearest_of_kind(&self, kind: &str, x: f64, y: f64) -> Option<u32>;
    /// nearest live entity whose `team` prop differs from this entity's team
    fn nearest_enemy_of(&self, id: u32) -> Option<u32>;
    fn occupied(&self, x: f64, y: f64, kind: &str, radius: f64) -> bool;

    // ---- presentation ----
    fn log(&mut self, msg: String);
    fn ui_text(&mut self, id: &str, content: &str);
    fn ui_bar(&mut self, id: &str, v: f64, color: Option<String>);
    fn ui_message(&mut self, msg: &str);
    fn play_sfx(&mut self, name: &str, vol: f64);
    fn play_tone(&mut self, freq: f64, dur: f64, kind: &str);
    fn camera_follow(&mut self, id: u32);
    fn camera_set(&mut self, x: f64, y: f64);
    fn camera_zoom(&mut self, z: f64);

    // ---- scene ----
    fn scene_load(&mut self, name: &str);
    fn scene_restart(&mut self);
    fn scene_background(&mut self, hex: &str);
    fn scene_name(&self) -> String;

    // ---- world ----
    fn set_gravity(&mut self, g: f64);
    fn apply_force(&mut self, id: u32, fx: f64, fy: f64);
    fn explode(&mut self, x: f64, y: f64, radius: f64, power: f64);
    fn storage_get(&self, key: &str) -> Option<Value>;
    fn storage_set(&mut self, key: &str, v: Value);
    fn now(&self) -> f64;

    // ---- input ----
    fn input_axis_x(&self) -> f64;
    fn input_axis_y(&self) -> f64;
    fn input_pressed(&self, key: &str) -> bool;
    fn input_down(&self, key: &str) -> bool;
    fn mouse_x(&self) -> f64;
    fn mouse_y(&self) -> f64;
    fn mouse_down(&self) -> bool;
}
