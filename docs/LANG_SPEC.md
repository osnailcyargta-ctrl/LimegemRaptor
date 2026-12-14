# LimeScript Language Specification v0.1

LimeScript is a small, AI-friendly game programming language designed for
LimegemRaptor. It is a genuine programming language with its own lexer,
grammar, parser, AST, execution semantics and runtime — implemented in Rust
(`crates/limescript-core`) and executed by its own interpreter inside the
game engine host. It is not transpiled to JavaScript and not a configuration
format.

## 1. Lexical structure

- Comments: `// line` and `/* block */`.
- Identifiers: `[A-Za-z_][A-Za-z0-9_]*`.
- Keywords: `game entity component scene fn on let if else for in while match
  return break continue try catch spawn despawn emit true false nil and or not
  uses at every collide start update fixed_update`. (`scene` and `input` are
  also usable as builtin module identifiers.)
- Numbers: integers `42`, floats `1.5`. Strings: `"text"` with `\n \t \" \\`.
- Operators: `+ - * / % == != < <= > >= = += -= *= /= .. => . , : ; ( ) [ ] { }`.
- Newlines separate statements; braces delimit blocks.

## 2. Declarations

```
game "Title" {
    dimension: "2d"          // "2d" | "3d"
    width: 800
    height: 600
    background: "#101828"
    gravity: 1350            // optional, units/s^2
}

entity Hero {
    sprite: "hero"
    size: 26
    uses: [hostile]          // component attachments
    transform { x: 80  y: 480 }     // block fields; x/y/z are lifted to top level
    body { velocity_x: 0  velocity_y: 0  on_ground: false  gravity: true }
    speed: 230
    health: 3
}

component hostile {
    aggressive: true
}

fn spawn_wave(n) {
    for i in 0..n {
        let e = spawn Runner at (-30, 90 + i * 20)
        e.body.velocity_x = e.speed
    }
}
```

Global variables are declared with `let` at top level:

```
let score = 0
let is_night = false
```

## 3. Events

```
on start { ... }                    // fired once when the scene starts
on update(dt) { ... }               // every frame
on collide(A, B) { ... }            // entity kinds or component names; binds `a` and `b`
on every(2.5) { ... }               // scheduled every 2.5 seconds
on input("jump") { ... }            // key edge events; "mouse" for clicks
on wave_cleared(n) { ... }          // custom events fired with `emit`
```

`on collide` binds `a` (first kind) and `b` (second kind) to the concrete
entities. The parenthesized form is canonical; the space form
`on collide A, B { }` is also accepted.

## 4. Statements

```
let name = expr                      let name: Type = expr   // annotation parsed, ignored
name = expr        name += -= *= /= expr
if cond { } else if cond { } else { }
for i in 0..10 { }                   // exclusive integer range
for e in all("Coin") { }             // list iteration
while cond { }
match x { 1 => { }  _ => { } }
return expr?      break      continue
try { } catch (err) { }              // err is a string message
spawn Kind at (x, y)                 // z optional: at (x, y, z); returns the entity
despawn expr
emit name(arg, ...)
expr                                  // e.g. calls, ui.text(...)
```

## 5. Expressions

- Literals: `42`, `1.5`, `"str"`, `true`, `false`, `nil`, lists `[1, 2]`, maps `{k: v}`.
- Operators (loosest to tightest): `or`, `and`, `not`, comparisons,
  `+ -`, `* / %`, unary `-`, postfix `.name` `[idx]` `(args)`.
- `+` on strings concatenates (numbers are converted).
- Integer `/` division yields a float.
- Member access on entities reads host-backed properties:
  `hero.health`, `hero.body.velocity_x`. Entity property paths auto-vivify on
  assignment. Kind access (`Player.speed`) resolves to the first live entity
  of that kind.

## 6. Built-in modules

- `input`: `axis_x() axis_y() pressed(key) down(key) mouse_x() mouse_y() mouse_down()`
- `math`: `sin cos tan sqrt abs min max floor ceil round pow atan2 clamp lerp`, constants `pi tau`
- `random`: `int(a,b) float(a,b) chance(p) seed(n) pick(list)` — seeded xorshift
- `time`: `delta() now()`
- `ui`: `text(id, content) bar(id, 0..1, color?) message(str)`
- `sfx`: `play(name, vol?) tone(freq, dur, kind?)`
- `camera`: `follow(entity) set(x, y) zoom(z)`
- `scene`: `load(name) restart() background(hex) name()`
- `physics`: `set_gravity(g) apply_force(e, fx, fy) explode(x, y, radius, power)`
- `storage`: `get(key) set(key, value)` — persistent per session
- core: `str int float len type vec2 vec3 first(kind) all(kind)
  nearest(kind, x, y) nearest_enemy(entity) blocked(x, y, kind)`
- entity methods: `.despawn()` `.has(component)`; lists: `.len() .push(v) .pop() .contains(v)`

## 7. Engine semantics (reference host)

The reference engine host (`crates/limescript-host`) defines the runtime
semantics shared by the WASM browser backend and the native harness:

1. **Entities** are records with a kind, component list and a property map
   (nested maps allowed; `x`, `y`, `z` are the canonical transform).
2. **Bodies**: entities with a `body` map integrate velocity each frame;
   `gravity: true` applies the game gravity and lands entities on the ground
   plane (`height - 40`), setting `body.on_ground`.
3. **Collisions**: AABB overlap (using `size` or `size_x/size_y`) fires
   `on collide` events on overlap-entry. Entities at different `z` planes
   (delta > 40) do not collide — the 3D elevation semantics.
4. **Timers**: `on every(t)` handlers accumulate dt and fire on due.
5. **Scene restart / load** clears entities and re-fires `on start`.
6. **Errors**: runtime errors are reported per handler (with line numbers),
   logged, and do not crash the engine.

## 8. Error handling and diagnostics

- Parse errors: reported with line numbers as diagnostics, never thrown as
  host exceptions.
- Runtime errors: `LangError { message, line }`; `try/catch` captures them;
  uncaught errors are logged and the engine continues.

## 9. Design rationale for AI generation

- One statement per line, brace-delimited blocks: easy for small Transformers
  to emit valid structure.
- Keywords are atomic tokens in the custom tokenizer; the type-aware
  pre-tokenizer keeps `game`, `entity`, operators and strings stable.
- Event-driven architecture makes composition natural: adding a system means
  adding entities + handlers, which is what the autonomous loop does when
  modifying existing games.
