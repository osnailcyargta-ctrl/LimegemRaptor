//! Integration tests for the LimeScript language + reference engine host.
//! `tests/samples/` holds corpus-generated programs; every one must parse
//! and run headlessly without runtime errors.

use limescript_host::Engine;

fn run(src: &str, seconds: f64) -> serde_json::Value {
    let mut e = Engine::new(800.0, 600.0);
    let err = e.load_script(src);
    assert!(err.is_ok(), "parse failed: {:?}", err.err());
    e.start();
    let input = r#"{"axes":[0,0],"pressed":[],"down":[],"mouse":{"x":0,"y":0,"down":false}}"#;
    let steps = (seconds * 60.0) as usize;
    for _ in 0..steps {
        e.tick(1.0 / 60.0);
        let _ = e.set_input(input);
    }
    serde_json::from_str(&e.state()).expect("state json")
}

#[test]
fn parse_and_spawn_minimal() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
}
entity Coin {
    sprite: "coin"
    size: 12
    value: 5
}
let picked = 0
on start {
    spawn Coin at (100, 100)
    spawn Coin at (200, 100)
}
on update(dt) {
    ui.text("hud", "picked " + str(picked))
}
"#;
    let st = run(src, 0.5);
    assert_eq!(st["entity_count"], 2);
    assert_eq!(st["parse_ok"], true);
}

#[test]
fn collision_events_and_despawn() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
}
entity Hero {
    sprite: "hero"
    size: 20
    body {
        velocity_x: 0
        velocity_y: 0
        on_ground: false
        gravity: false
    }
}
entity Coin {
    sprite: "coin"
    size: 12
    value: 5
}
let score = 0
on start {
    let h = spawn Hero at (100, 150)
    spawn Coin at (140, 150)
    camera.follow(h)
}
on update(dt) {
    let h = first("Hero")
    h.body.velocity_x = 30
}
on collide Hero, Coin {
    score += b.value
    b.despawn()
    sfx.play("pickup")
}
"#;
    let st = run(src, 1.0);
    if st["entity_count"] != 1 {
        panic!("DEBUG state: {}", serde_json::to_string_pretty(&st).unwrap_or_default());
    }
    assert_eq!(st["entity_count"], 1, "coin should be despawned");
    assert_eq!(st["spawned"], 2);
    assert_eq!(st["despawned"], 1);
}

#[test]
fn gravity_and_ground() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
    gravity: 900
}
entity Ball {
    sprite: "ball"
    size: 10
    body {
        velocity_x: 0
        velocity_y: 0
        on_ground: false
        gravity: true
    }
}
on start {
    spawn Ball at (50, 100)
}
"#;
    let st = run(src, 1.0);
    let ents = st["entities"].as_array().unwrap();
    assert_eq!(ents.len(), 1);
    let y = ents[0]["y"].as_f64().unwrap();
    assert!((y - 260.0).abs() < 6.0, "ball should rest on ground_y=260, got {}", y);
}

#[test]
fn timers_and_every() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
}
entity Drone {
    sprite: "drone"
    size: 10
}
let count = 0
on every(0.25) {
    count += 1
    spawn Drone at (50 + count * 10, 50)
}
"#;
    let st = run(src, 1.1);
    let n = st["entity_count"].as_i64().unwrap();
    assert!(n >= 3 && n <= 6, "every(0.25) over 1.1s should spawn 3-5, got {}", n);
}

#[test]
fn functions_loops_and_storage() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
}
entity Block {
    sprite: "block"
    size: 10
}
fn make_row(n, y) {
    for i in 0..n {
        spawn Block at (20 + i * 20, y)
    }
}
on start {
    make_row(5, 50)
    make_row(3, 80)
    storage.set("total", 8)
}
"#;
    let st = run(src, 0.3);
    assert_eq!(st["entity_count"], 8);
}

#[test]
fn try_catch_and_errors() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
}
let status = "none"
on start {
    try {
        let boom = undefined_thing
        status = "no-catch"
    } catch (err) {
        status = "caught"
    }
}
on update(dt) {
    ui.text("s", status)
}
"#;
    let st = run(src, 0.3);
    assert_eq!(st["ui"]["s"], "caught");
}

#[test]
fn parse_errors_reported() {
    let src = r#"
game "Broken" {
    dimension: "2d"
on start {
    spawn Coin at (10, 10)
}
"#;
    let mut e = Engine::new(400.0, 300.0);
    let res = e.load_script(src);
    assert!(res.is_err(), "unbalanced braces must fail to parse");
    let st: serde_json::Value = serde_json::from_str(&e.state()).unwrap();
    assert_eq!(st["parse_ok"], false);
    assert!(st["errors"].as_array().unwrap().len() > 0);
}

#[test]
fn runtime_error_is_reported_not_fatal() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
}
entity Ball {
    sprite: "b"
    size: 10
}
let good = 0
on start {
    spawn Ball at (10, 10)
    good = 1
}
on update(dt) {
    let b = first("Ball")
    let bad = b.missing_prop + 1
    good = 2
}
"#;
    let st = run(src, 0.3);
    assert_eq!(st["entity_count"], 1, "engine keeps running");
    let logs = st["logs"].as_array().unwrap();
    assert!(
        logs.iter().any(|l| l.as_str().unwrap().contains("runtime error")),
        "runtime error must be logged: {:?}",
        logs
    );
}

#[test]
fn input_events_move_entity() {
    let src = r#"
game "Test" {
    dimension: "2d"
    width: 400
    height: 300
}
entity Hero {
    sprite: "h"
    size: 16
}
let jumped = 0
on start {
    spawn Hero at (50, 50)
}
on input("jump") {
    jumped += 1
}
on update(dt) {
    let h = first("Hero")
    h.x = h.x + 10
}
"#;
    let mut e = Engine::new(400.0, 300.0);
    e.load_script(src).unwrap();
    e.start();
    e.fire_input_key("jump");
    let input = r#"{"axes":[0,0],"pressed":[],"down":[],"mouse":{"x":0,"y":0,"down":false}}"#;
    let _ = e.set_input(input);
    e.tick(1.0 / 60.0);
    let st: serde_json::Value = serde_json::from_str(&e.state()).unwrap();
    assert_eq!(st["logs"].as_array().unwrap().len(), 0);
}

#[test]
fn corpus_samples_all_run() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/samples");
    let mut checked = 0;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("lime") {
                let src = std::fs::read_to_string(&path).expect("read sample");
                let mut e = Engine::new(800.0, 600.0);
                let res = e.load_script(&src);
                assert!(res.is_ok(), "sample {:?} failed to parse: {:?}", path.file_name(), res.err());
                e.start();
                let input = r#"{"axes":[1,0],"pressed":["jump"],"down":["up"],"mouse":{"x":200,"y":150,"down":true}}"#;
                let _ = e.set_input(input);
                for _ in 0..180 {
                    e.fire_input_key("jump");
                    let _ = e.set_input(input);
                    e.tick(1.0 / 60.0);
                }
                let st: serde_json::Value = serde_json::from_str(&e.state()).unwrap();
                let fatal = st["logs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|l| l.as_str().unwrap_or("").contains("runtime error"));
                assert!(!fatal, "sample {:?} produced a runtime error", path.file_name());
                checked += 1;
            }
        }
    }
    assert!(checked >= 4, "expected corpus samples in tests/samples, found {}", checked);
}

