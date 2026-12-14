//! Headless engine harness: loads a .lime program, simulates N seconds,
//! prints the resulting game state. Used by CI and the end-to-end tests.

use limescript_host::Engine;
use std::io::Read;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut src = String::new();
    if args.len() > 1 {
        src = std::fs::read_to_string(&args[1]).expect("cannot read script file");
    } else {
        std::io::stdin().read_to_string(&mut src).expect("cannot read stdin");
    }
    let seconds: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let mut engine = Engine::new(800.0, 600.0);
    if let Err(e) = engine.load_script(&src) {
        eprintln!("parse failed: {}", e);
        std::process::exit(1);
    }
    engine.start();
    let steps = (seconds * 60.0) as usize;
    let input = r#"{"axes":[0,0],"pressed":[],"down":[],"mouse":{"x":0,"y":0,"down":false}}"#;
    for _ in 0..steps {
        engine.tick(1.0 / 60.0);
        let _ = engine.set_input(input);
    }
    println!("{}", engine.state());
    let errors = engine.parse_errors.len();
    if errors > 0 {
        eprintln!("program had parse errors: {}", errors);
        std::process::exit(2);
    }
}
