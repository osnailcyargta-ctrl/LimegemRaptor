//! Bevy integration for LimeScript.
//!
//! Architecture: the LimeScript VM (parser + interpreter in `limescript-core`)
//! executes all game logic and owns the authoritative entity store
//! (`limescript-host`). Bevy owns the game loop, input, rendering and the
//! window. A bridge system mirrors VM entity state into Bevy entities each
//! frame, feeds keyboard/mouse input into the VM, and dispatches update /
//! collide / timer / input events. Future backends can reuse the same VM with
//! different presentation layers.

use bevy::asset::Handle;
use bevy::ecs::system::{NonSend, NonSendMut, Res, ResMut, Resource};
use bevy::log::info;
use bevy::math::Vec3;
use bevy::prelude::*;
use limescript_host::Engine;
use std::collections::HashMap;

/// Marker for entities that visualize a LimeScript VM entity.
#[derive(Component, Clone, Copy, Debug)]
pub struct VmEntity(pub u32);

// SAFETY: LimeVm intentionally wraps the thread-local LimeScript VM
// (Rc/RefCell based, thread_local PENDING tables). It must only ever be
// touched from main-thread systems; Bevy's NonSend/NonSendMut params
// guarantee exactly that. The unsafe Send/Sync impls satisfy the
// `Resource` supertrait without changing where the VM may run.
unsafe impl Send for LimeVm {}
unsafe impl Sync for LimeVm {}

#[derive(Resource)]
pub struct LimeVm {
    pub engine: Engine,
    pub pressed: Vec<String>,
    pub down: std::collections::HashSet<String>,
    pub mouse: (f64, f64, bool),
    pub axes: (f64, f64),
}

impl LimeVm {
    pub fn from_source(src: &str) -> Result<LimeVm, String> {
        let mut engine = Engine::new(800.0, 600.0);
        engine.load_script(src)?;
        Ok(LimeVm {
            engine,
            pressed: Vec::new(),
            down: Default::default(),
            mouse: (0.0, 0.0, false),
            axes: (0.0, 0.0),
        })
    }
}

#[derive(Resource, Default)]
pub struct BevyBridge {
    /// VM entity id -> Bevy entity
    pub map: HashMap<u32, Entity>,
    pub background: Option<Color>,
    pub follow: Option<u32>,
}

fn parse_hex(hex: &str) -> Option<Color> {
    let h = hex.trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()? as f32 / 255.0;
    let g = u8::from_str_radix(&h[2..4], 16).ok()? as f32 / 255.0;
    let b = u8::from_str_radix(&h[4..6], 16).ok()? as f32 / 255.0;
    Some(Color::rgb(r, g, b))
}

pub struct LimeScriptPlugin {
    pub source: String,
}

impl Plugin for LimeScriptPlugin {
    fn build(&self, app: &mut App) {
        let mut vm = LimeVm::from_source(&self.source)
            .unwrap_or_else(|e| panic!("LimeScript failed to parse: {}", e));
        let cfg = vm.engine.config.clone();
        vm.engine.start();
        app.insert_non_send_resource(vm)
            .insert_resource(BevyBridge::default())
            .insert_resource(ClearColor(
                cfg.as_ref()
                    .and_then(|c| c.background.as_deref())
                    .and_then(parse_hex)
                    .unwrap_or(Color::rgb(0.06, 0.08, 0.12)),
            ))
            .add_systems(
                Update,
                (
                    feed_input.before(run_vm),
                    run_vm,
                    sync_render.after(run_vm),
                ),
            );
        if let Some(cfg) = cfg {
            info!(
                "LimeScript game loaded: {} ({} {}x{})",
                cfg.title, cfg.dimension, cfg.width, cfg.height
            );
        }
    }
}

fn key_axis(kb: &Res<ButtonInput<KeyCode>>) -> (f64, f64) {
    let mut x = 0.0;
    let mut y = 0.0;
    if kb.any_pressed([KeyCode::ArrowRight, KeyCode::KeyD]) {
        x += 1.0;
    }
    if kb.any_pressed([KeyCode::ArrowLeft, KeyCode::KeyA]) {
        x -= 1.0;
    }
    if kb.any_pressed([KeyCode::ArrowUp, KeyCode::KeyW]) {
        y -= 1.0;
    }
    if kb.any_pressed([KeyCode::ArrowDown, KeyCode::KeyS]) {
        y += 1.0;
    }
    (x, y)
}

fn key_name(k: KeyCode) -> Option<&'static str> {
    Some(match k {
        KeyCode::Space => "jump",
        KeyCode::ArrowUp | KeyCode::KeyW => "up",
        KeyCode::ArrowDown | KeyCode::KeyS => "down",
        KeyCode::ArrowLeft | KeyCode::KeyA => "left",
        KeyCode::ArrowRight | KeyCode::KeyD => "right",
        KeyCode::Enter => "enter",
        KeyCode::KeyE => "e",
        KeyCode::KeyQ => "q",
        KeyCode::KeyB => "b",
        KeyCode::KeyI => "i",
        KeyCode::KeyU => "u",
        KeyCode::KeyF => "fire",
        _ => return None,
    })
}

fn feed_input(keys: Res<ButtonInput<KeyCode>>, mouse: Res<ButtonInput<MouseButton>>, mut vm: NonSendMut<LimeVm>) {
    vm.pressed.clear();
    let (ax, ay) = key_axis(&keys);
    vm.axes = (ax, ay);
    vm.down.clear();
    for k in keys.get_pressed() {
        if let Some(n) = key_name(*k) {
            vm.down.insert(n.to_string());
        }
    }
    for k in keys.get_just_pressed() {
        if let Some(n) = key_name(*k) {
            vm.pressed.push(n.to_string());
        }
    }
    if mouse.just_pressed(MouseButton::Left) {
        vm.pressed.push("mouse".to_string());
    }
    vm.mouse.2 = mouse.pressed(MouseButton::Left);
}

fn run_vm(time: Res<Time>, mut vm: NonSendMut<LimeVm>) {
    let dt = time.delta_seconds();
    // feed input into the host
    let input = serde_json::json!({
        "axes": [vm.axes.0, vm.axes.1],
        "pressed": vm.pressed,
        "down": vm.down.iter().cloned().collect::<Vec<_>>(),
        "mouse": {"x": vm.mouse.0, "y": vm.mouse.1, "down": vm.mouse.2},
    });
    let _ = vm.engine.set_input(&input.to_string());
    let pressed = vm.pressed.clone();
    for k in &pressed {
        vm.engine.fire_input_key(k);
    }
    vm.pressed.clear();
    vm.engine.tick(dt as f64);
}

fn sync_render(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut bridge: ResMut<BevyBridge>,
    vm: NonSend<LimeVm>,
    mut clear: ResMut<ClearColor>,
    q: Query<(Entity, &VmEntity)>,
    mut camera_q: Query<(&mut Transform), With<Camera2d>>,
) {
    let state: serde_json::Value =
        serde_json::from_str(&vm.engine.state()).expect("engine state json");
    if let Some(bg) = state.get("background").and_then(|b| b.as_str()) {
        if let Some(c) = parse_hex(bg) {
            clear.0 = c;
        }
    }
    // remove dead entities
    let live: HashMap<u32, &serde_json::Value> = state
        .get("entities")
        .and_then(|e| e.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| e.get("id").and_then(|i| i.as_u64()).map(|i| (i as u32, e)))
                .collect()
        })
        .unwrap_or_default();
    for (be, marker) in q.iter() {
        if !live.contains_key(&marker.0) {
            commands.entity(be).despawn_recursive();
            bridge.map.remove(&marker.0);
        }
    }
    // spawn/update
    for (id, ent) in &live {
        let x = ent.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let y = ent.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let z = ent.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let size = ent
            .get("size")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(24.0)
            .max(8.0);
        let hue = vm_color(&ent.get("kind").and_then(|k| k.as_str()).unwrap_or("Default"));
        let pos = Vec3::new(x - 400.0, 300.0 - y, 10.0 - z);
        match bridge.map.get(id) {
            Some(be) => {
                commands.entity(*be).insert(Transform::from_translation(pos));
            }
            None => {
                let mesh = meshes.add(Mesh::from(bevy::math::primitives::Rectangle::default()));
                let mat = materials.add(ColorMaterial::from(hue));
                let be = commands
                    .spawn((
                        ColorMesh2dBundle {
                            mesh: bevy::sprite::Mesh2dHandle(mesh.clone()),
                            material: mat,
                            transform: Transform::from_translation(pos),
                            ..default()
                        },
                        VmEntity(*id),
                    ))
                    .id();
                bridge.map.insert(*id, be);
            }
        }
    }
    // camera follow
    if let Some(cam) = state.get("camera") {
        let cx = cam.get("x").and_then(|v| v.as_f64()).unwrap_or(400.0) as f32;
        let cy = cam.get("y").and_then(|v| v.as_f64()).unwrap_or(300.0) as f32;
        if let Ok(mut t) = camera_q.get_single_mut() {
            t.translation = Vec3::new(cx - 400.0, 300.0 - cy, 999.0);
        }
    }
}

fn vm_color(kind: &str) -> Color {
    let mut h: u64 = 5381;
    for b in kind.bytes() {
        h = h.wrapping_mul(33).wrapping_add(b as u64);
    }
    let r = ((h >> 16) & 0x7f) as f32 / 255.0 + 0.25;
    let g = ((h >> 8) & 0x7f) as f32 / 255.0 + 0.25;
    let b = (h & 0x7f) as f32 / 255.0 + 0.25;
    Color::rgb(r, g, b)
}
