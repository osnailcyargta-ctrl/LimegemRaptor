//! LimeScript tree-walking interpreter: the language's execution semantics.

use crate::ast::*;
use crate::ast::ForSource;
use crate::host::GameHost;
use crate::value::{ListRef, MapRef, Scope, Value};
use crate::{LangError, LsResult};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

const BUILTIN_MODULES: &[&str] = &[
    "math", "random", "input", "ui", "sfx", "camera", "scene", "physics", "storage", "time",
];

pub struct XorShift(u64);

impl XorShift {
    pub fn new(seed: u64) -> Self {
        XorShift(seed.max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, a: f64, b: f64) -> f64 {
        a + self.next_f64() * (b - a)
    }
}

enum Signal {
    Normal,
    Return(Value),
    Break,
    Continue,
}

#[derive(Clone)]
struct FnDef {
    params: Vec<String>,
    body: Rc<Vec<Stmt>>,
}

pub struct Interpreter {
    pub program: Rc<Program>,
    host: Box<dyn GameHost>,
    globals: Rc<RefCell<Scope>>,
    kind_defaults: Rc<HashMap<String, MapRef>>,
    components: Rc<HashMap<String, Vec<(String, Expr)>>>,
    fns: Rc<HashMap<String, FnDef>>,
    handlers: Vec<(HandlerKind, Rc<Vec<Stmt>>)>,
    timers: Vec<(f64, f64)>, // (interval, accumulator)
    rng: XorShift,
    last_dt: f64,
    depth: usize,
    pub errors: Vec<String>,
    pub started: bool,
}

impl Interpreter {
    pub fn new(program: Program, host: Box<dyn GameHost>) -> Rc<RefCell<Interpreter>> {
        let mut kind_defaults = HashMap::new();
        let mut components = HashMap::new();
        for c in &program.components {
            components.insert(c.name.clone(), c.fields.clone());
        }
        for e in &program.entities {
            let mut m: HashMap<String, Value> = HashMap::new();
            if let Some(sp) = &e.sprite {
                m.insert("sprite".into(), Value::Str(Rc::new(sp.clone())));
            }
            for (k, v) in &e.fields {
                m.insert(k.clone(), Value::Nil); // filled below via eval after construction
            }
            // evaluate field expressions later (needs interpreter); store raw exprs
            let raw: Vec<(String, Expr)> = e.fields.clone();
            let mut blocks: HashMap<String, Vec<(String, Expr)>> = HashMap::new();
            for (b, fields) in &e.blocks {
                blocks.insert(b.clone(), fields.clone());
            }
            let map = Rc::new(RefCell::new(m));
            kind_defaults.insert(e.name.clone(), map);
            // stash raw exprs in side tables consumed by load()
            PENDING.with(|p| {
                p.borrow_mut().insert(e.name.clone(), (raw, blocks, e.uses.clone()));
            });
        }
        let mut handlers = Vec::new();
        for h in &program.handlers {
            handlers.push((h.kind.clone(), Rc::new(h.body.clone())));
        }
        let mut fns_map = HashMap::new();
        for f in &program.fns {
            fns_map.insert(
                f.name.clone(),
                FnDef { params: f.params.clone(), body: Rc::new(f.body.clone()) },
            );
        }
        let mut timers = Vec::new();
        for (k, _) in &handlers {
            if let HandlerKind::Every(secs) = k {
                timers.push((*secs, 0.0));
            }
        }
        Rc::new(RefCell::new(Interpreter {
            program: Rc::new(program),
            host,
            globals: Scope::root(),
            kind_defaults: Rc::new(kind_defaults),
            components: Rc::new(components),
            fns: Rc::new(fns_map),
            handlers,
            timers,
            rng: XorShift::new(424242),
            last_dt: 0.0,
            depth: 0,
            errors: Vec::new(),
            started: false,
        }))
    }

    /// Evaluate entity default field expressions and push defaults into the host.
    pub fn load(&mut self) -> Vec<crate::Diagnostic> {
        let mut diags = Vec::new();
        // entity defaults
        let names: Vec<String> = PENDING.with(|p| p.borrow().keys().cloned().collect());
        for name in names {
            let (raw, blocks, uses) =
                PENDING.with(|p| p.borrow_mut().remove(&name).unwrap());
            if let Some(map) = self.kind_defaults.get(&name).cloned() {
                for (k, expr) in raw {
                    let genv = self.globals.clone();
                    match self.eval(&expr, &genv) {
                        Ok(v) => {
                            map.borrow_mut().insert(k, v);
                        }
                        Err(e) => diags.push(crate::Diagnostic {
                            line: expr.line,
                            col: 1,
                            message: e.message,
                            severity: crate::Severity::Error,
                        }),
                    }
                }
                for (bname, fields) in blocks {
                    let mut bm: HashMap<String, Value> = HashMap::new();
                    let mut lift: HashMap<String, Value> = HashMap::new();
                    for (k, expr) in fields {
                        let genv = self.globals.clone();
                        match self.eval(&expr, &genv) {
                            Ok(v) => {
                                if bname == "transform" && matches!(k.as_str(), "x" | "y" | "z") {
                                    lift.insert(k, v);
                                } else {
                                    bm.insert(k, v);
                                }
                            }
                            Err(e) => diags.push(crate::Diagnostic {
                                line: expr.line,
                                col: 1,
                                message: e.message,
                                severity: crate::Severity::Error,
                            }),
                        }
                    }
                    if !bm.is_empty() {
                        map.borrow_mut().insert(bname, Value::Map(Rc::new(RefCell::new(bm))));
                    }
                    for (k, v) in lift {
                        map.borrow_mut().insert(k, v);
                    }
                }
                map.borrow_mut().insert(
                    "uses".into(),
                    Value::List(Rc::new(RefCell::new(
                        uses.into_iter().map(|u| Value::Str(Rc::new(u))).collect(),
                    ))),
                );
            }
        }
        // component defaults evaluated lazily on spawn; but validate now
        // global variables
        let globals_exprs: Vec<GlobalDecl> = self.program.globals.clone();
        for g in &globals_exprs {
            let genv = self.globals.clone();
            match self.eval(&g.expr, &genv) {
                Ok(v) => {
                    Scope::assign(&self.globals, &g.name, v);
                }
                Err(e) => diags.push(crate::Diagnostic {
                    line: g.line,
                    col: 1,
                    message: e.message,
                    severity: crate::Severity::Error,
                }),
            }
        }
        diags
    }

    pub fn game_config(&self) -> Option<&GameConfig> {
        self.program.game.as_ref()
    }

    // ---------------- event firing ----------------

    pub fn fire_start(&mut self) {
        self.started = true;
        for (k, body) in self.handlers.clone() {
            if matches!(k, HandlerKind::Start) {
                self.run_handler(&k, body, vec![]);
            }
        }
    }

    pub fn fire_update(&mut self, dt: f64) {
        self.last_dt = dt;
        for (k, body) in self.handlers.clone() {
            if matches!(k, HandlerKind::Update) {
                self.run_handler(&k, body, vec![("dt", Value::Float(dt))]);
            }
        }
    }

    pub fn fire_collide(&mut self, ka: &str, ida: u32, kb: &str, idb: u32) {
        for (k, body) in self.handlers.clone() {
            if let HandlerKind::Collide(ha, hb) = &k {
                let direct = ha == ka && hb == kb;
                let crossed = ha == kb && hb == ka;
                let comp_a = self.host.has_component(ida, ha) && hb == kb;
                let comp_b = self.host.has_component(idb, ha) && hb == ka;
                if direct || crossed || comp_a || comp_b {
                    self.run_handler(
                        &k,
                        body,
                        vec![("a", Value::Entity(ida)), ("b", Value::Entity(idb))],
                    );
                }
            }
        }
    }

    pub fn fire_input(&mut self, key: &str) {
        for (k, body) in self.handlers.clone() {
            if let HandlerKind::InputKey(hk) = &k {
                if hk == key {
                    self.run_handler(&k, body, vec![]);
                }
            }
        }
    }

    pub fn fire_custom(&mut self, name: &str, args: Vec<Value>) {
        for (k, body) in self.handlers.clone() {
            if let HandlerKind::Custom(hn, params) = &k {
                if hn == name {
                    let mut binds = Vec::new();
                    for (i, p) in params.iter().enumerate() {
                        binds.push((p.as_str(), args.get(i).cloned().unwrap_or(Value::Nil)));
                    }
                    self.run_handler(&k, body, binds);
                }
            }
        }
    }

    pub fn tick_timers(&mut self, dt: f64) {
        let mut due: Vec<(usize, Rc<Vec<Stmt>>)> = Vec::new();
        for (i, (interval, acc)) in self.timers.iter_mut().enumerate() {
            *acc += dt;
            while *acc >= *interval {
                *acc -= *interval;
                if let Some((k, body)) = self.handlers.get(i) {
                    due.push((i, body.clone()));
                }
            }
        }
        let mut idx = 0;
        for (i, (k, body)) in self.handlers.clone().iter().enumerate() {
            if matches!(k, HandlerKind::Every(_)) {
                if due.iter().any(|(di, _)| *di == idx) {
                    self.run_handler(k, body.clone(), vec![]);
                }
                idx += 1;
            }
        }
    }

    fn run_handler(&mut self, kind: &HandlerKind, body: Rc<Vec<Stmt>>, binds: Vec<(&str, Value)>) {
        let env = Scope::child(&self.globals);
        for (k, v) in binds {
            Scope::assign(&env, k, v);
        }
        match self.exec_block(&body, &env) {
            Ok(_) => {}
            Err(e) => {
                let tag = match kind {
                    HandlerKind::Start => "start".to_string(),
                    HandlerKind::Update => "update".to_string(),
                    HandlerKind::Collide(a, b) => format!("collide {}, {}", a, b),
                    HandlerKind::Every(t) => format!("every({})", t),
                    HandlerKind::InputKey(k2) => format!("input({})", k2),
                    HandlerKind::Custom(n, _) => format!("event {}", n),
                };
                self.errors
                    .push(format!("runtime error in {}: {} (line {})", tag, e.message, e.line));
                self.host.log(format!("[error] {} (line {})", e.message, e.line));
            }
        }
    }

    pub fn take_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.errors)
    }

    pub fn every_intervals(&self) -> Vec<f64> {
        self.timers.iter().map(|(i, _)| *i).collect()
    }

    // ---------------- statements ----------------

    fn exec_block(&mut self, stmts: &[Stmt], env: &Rc<RefCell<Scope>>) -> LsResult<Signal> {
        for s in stmts {
            match self.exec_stmt(s, env)? {
                Signal::Normal => {}
                other => return Ok(other),
            }
        }
        Ok(Signal::Normal)
    }

    fn exec_stmt(&mut self, s: &Stmt, env: &Rc<RefCell<Scope>>) -> LsResult<Signal> {
        match &s.kind {
            StmtKind::Let { name, expr } => {
                let v = self.eval(expr, env)?;
                env.borrow_mut().vars.borrow_mut().insert(name.clone(), v);
                Ok(Signal::Normal)
            }
            StmtKind::Assign { target, op, value } => {
                let rhs = self.eval(value, env)?;
                let rhs = match op {
                    AssignOp::Assign => rhs,
                    _ => {
                        let cur = self.eval(target, env)?;
                        match op {
                            AssignOp::PlusAssign => bin_op(BinOp::Add, cur, rhs, s.line)?,
                            AssignOp::MinusAssign => bin_op(BinOp::Sub, cur, rhs, s.line)?,
                            AssignOp::StarAssign => bin_op(BinOp::Mul, cur, rhs, s.line)?,
                            AssignOp::SlashAssign => bin_op(BinOp::Div, cur, rhs, s.line)?,
                            AssignOp::Assign => unreachable!(),
                        }
                    }
                };
                self.assign_to(target, rhs, env, s.line)?;
                Ok(Signal::Normal)
            }
            StmtKind::If { cond, then, elifs, els } => {
                if self.eval(cond, env)?.truthy() {
                    return self.exec_block(then, env);
                }
                for (c, b) in elifs {
                    if self.eval(c, env)?.truthy() {
                        return self.exec_block(b, env);
                    }
                }
                if let Some(b) = els {
                    return self.exec_block(b, env);
                }
                Ok(Signal::Normal)
            }
            StmtKind::For { var, src, body } => {
                match src {
                    ForSource::Range(start, end) => {
                        let a = self.eval(start, env)?.as_f64().unwrap_or(0.0).floor() as i64;
                        let b = self.eval(end, env)?.as_f64().unwrap_or(0.0).floor() as i64;
                        for i in a..b {
                            env.borrow_mut().vars.borrow_mut().insert(var.clone(), Value::Int(i));
                            match self.exec_block(body, env)? {
                                Signal::Break => break,
                                Signal::Return(v) => return Ok(Signal::Return(v)),
                                _ => {}
                            }
                        }
                    }
                    ForSource::List(expr) => {
                        let iterated = self.eval(expr, env)?;
                        let items: Vec<Value> = match iterated {
                            Value::List(l) => l.borrow().clone(),
                            other => vec![other],
                        };
                        for item in items {
                            env.borrow_mut().vars.borrow_mut().insert(var.clone(), item);
                            match self.exec_block(body, env)? {
                                Signal::Break => break,
                                Signal::Return(v) => return Ok(Signal::Return(v)),
                                _ => {}
                            }
                        }
                    }
                }
                Ok(Signal::Normal)
            }
            StmtKind::While { cond, body } => {
                let mut guard = 0u32;
                while self.eval(cond, env)?.truthy() {
                    guard += 1;
                    if guard > 200_000 {
                        return Err(LangError::new("while loop exceeded 200000 iterations", s.line));
                    }
                    match self.exec_block(body, env)? {
                        Signal::Break => break,
                        Signal::Return(v) => return Ok(Signal::Return(v)),
                        _ => {}
                    }
                }
                Ok(Signal::Normal)
            }
            StmtKind::Match { expr, arms } => {
                let subject = self.eval(expr, env)?;
                for (pat, b) in arms {
                    let hit = match pat {
                        Some(p) => values_equal(&self.eval(p, env)?, &subject),
                        None => true,
                    };
                    if hit {
                        return self.exec_block(b, env);
                    }
                }
                Ok(Signal::Normal)
            }
            StmtKind::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(e, env)?,
                    None => Value::Nil,
                };
                Ok(Signal::Return(v))
            }
            StmtKind::Break => Ok(Signal::Break),
            StmtKind::Continue => Ok(Signal::Continue),
            StmtKind::Try { body, catch_var, handler } => match self.exec_block(body, env) {
                Ok(sig) => Ok(sig),
                Err(e) => {
                    let henv = Scope::child(env);
                    henv.borrow_mut()
                        .vars
                        .borrow_mut()
                        .insert(catch_var.clone(), Value::Str(Rc::new(e.message.clone())));
                    match self.exec_block(handler, &henv) {
                        Ok(sig) => Ok(sig),
                        Err(_) => Ok(Signal::Normal),
                    }
                }
            },
            StmtKind::Emit { name, args } => {
                let mut vals = Vec::new();
                for a in args {
                    vals.push(self.eval(a, env)?);
                }
                self.fire_custom(name, vals);
                Ok(Signal::Normal)
            }
            StmtKind::Expr(e) => {
                self.eval(e, env)?;
                Ok(Signal::Normal)
            }
        }
    }

    fn entity_path(&self, e: &Expr, env: &Rc<RefCell<Scope>>) -> Option<(u32, Vec<String>)> {
        match &e.kind {
            ExprKind::Ident(name) => {
                if let Some(Value::Entity(id)) = Scope::lookup(env, name) {
                    return Some((id, Vec::new()));
                }
                if self.kind_defaults.contains_key(name) {
                    return self.host.first_of_kind(name).map(|id| (id, Vec::new()));
                }
                None
            }
            ExprKind::Member { obj, name } => {
                let (id, mut path) = self.entity_path(obj, env)?;
                path.push(name.clone());
                Some((id, path))
            }
            _ => None,
        }
    }

    fn assign_to(&mut self, target: &Expr, v: Value, env: &Rc<RefCell<Scope>>, line: usize) -> LsResult<()> {
        match &target.kind {
            ExprKind::Ident(name) => {
                Scope::assign(env, name, v);
                Ok(())
            }
            ExprKind::Member { obj, name } => {
                // entity property paths auto-vivify on assignment
                if let Some((id, mut path)) = self.entity_path(obj, env) {
                    path.push(name.clone());
                    self.host.set_prop(id, &path, v);
                    return Ok(());
                }
                match self.eval(obj, env)? {
                    Value::Entity(id) => {
                        self.host.set_prop(id, &[name.clone()], v);
                        Ok(())
                    }
                    Value::Map(m) => {
                        m.borrow_mut().insert(name.clone(), v);
                        Ok(())
                    }
                    other => Err(LangError::new(
                        format!("cannot assign property '{}' on {}", name, other.type_name()),
                        line,
                    )),
                }
            }
            ExprKind::Index { obj, idx } => {
                let o = self.eval(obj, env)?;
                let i = self.eval(idx, env)?;
                match o {
                    Value::List(l) => {
                        let n = i.as_f64().unwrap_or(0.0) as usize;
                        let mut b = l.borrow_mut();
                        if n < b.len() {
                            b[n] = v;
                            Ok(())
                        } else {
                            Err(LangError::new("list index out of range", line))
                        }
                    }
                    Value::Map(m) => {
                        m.borrow_mut().insert(i.to_output_string(), v);
                        Ok(())
                    }
                    other => Err(LangError::new(
                        format!("cannot index {}", other.type_name()),
                        line,
                    )),
                }
            }
            _ => Err(LangError::new("invalid assignment target", line)),
        }
    }

    // ---------------- expressions ----------------

    fn eval(&mut self, e: &Expr, env: &Rc<RefCell<Scope>>) -> LsResult<Value> {
        match &e.kind {
            ExprKind::Int(v) => Ok(Value::Int(*v)),
            ExprKind::Float(v) => Ok(Value::Float(*v)),
            ExprKind::Bool(v) => Ok(Value::Bool(*v)),
            ExprKind::Str(s) => Ok(Value::Str(Rc::new(s.clone()))),
            ExprKind::Nil => Ok(Value::Nil),
            ExprKind::Ident(name) => {
                if let Some(v) = Scope::lookup(env, name) {
                    return Ok(v);
                }
                // kind reference (e.g. Player.speed)
                if self.kind_defaults.contains_key(name) {
                    if let Some(id) = self.host.first_of_kind(name) {
                        return Ok(Value::Entity(id));
                    }
                    return Ok(Value::Nil);
                }
                Err(LangError::new(format!("Undefined variable '{}'", name), e.line))
            }
            ExprKind::Bin { op, left, right } => {
                match op {
                    BinOp::And => {
                        let l = self.eval(left, env)?;
                        if !l.truthy() {
                            return Ok(Value::Bool(false));
                        }
                        Ok(Value::Bool(self.eval(right, env)?.truthy()))
                    }
                    BinOp::Or => {
                        let l = self.eval(left, env)?;
                        if l.truthy() {
                            return Ok(Value::Bool(true));
                        }
                        Ok(Value::Bool(self.eval(right, env)?.truthy()))
                    }
                    _ => {
                        let l = self.eval(left, env)?;
                        let r = self.eval(right, env)?;
                        bin_op(*op, l, r, e.line)
                    }
                }
            }
            ExprKind::Un { op, expr } => {
                let v = self.eval(expr, env)?;
                match op {
                    UnOp::Neg => match v {
                        Value::Int(i) => Ok(Value::Int(-i)),
                        Value::Float(f) => Ok(Value::Float(-f)),
                        other => Err(LangError::new(
                            format!("cannot negate {}", other.type_name()),
                            e.line,
                        )),
                    },
                    UnOp::Not => Ok(Value::Bool(!v.truthy())),
                }
            }
            ExprKind::List(items) => {
                let mut out = Vec::new();
                for it in items {
                    out.push(self.eval(it, env)?);
                }
                Ok(Value::List(Rc::new(RefCell::new(out))))
            }
            ExprKind::Map(entries) => {
                let mut m = HashMap::new();
                for (k, v) in entries {
                    m.insert(k.clone(), self.eval(v, env)?);
                }
                Ok(Value::Map(Rc::new(RefCell::new(m))))
            }
            ExprKind::Spawn { kind, x, y, z } => {
                if !self.kind_defaults.contains_key(kind) {
                    return Err(LangError::new(format!("Unknown entity kind '{}'", kind), e.line));
                }
                let px = match x {
                    Some(ex) => self.eval(ex, env)?.as_f64().unwrap_or(0.0),
                    None => 0.0,
                };
                let py = match y {
                    Some(ex) => self.eval(ex, env)?.as_f64().unwrap_or(0.0),
                    None => 0.0,
                };
                let pz = match z {
                    Some(ex) => self.eval(ex, env)?.as_f64().unwrap_or(0.0),
                    None => 0.0,
                };
                let defaults = self.kind_defaults.get(kind).unwrap().clone();
                self.spawn_entity_with_defaults(kind, px, py, pz, defaults)
            }
            ExprKind::Call { name, args } => self.call_named(name, args, env, e.line),
            ExprKind::Method { obj, name, args } => {
                // module call: math.sin(...) etc.
                if let ExprKind::Ident(m) = &obj.kind {
                    if BUILTIN_MODULES.contains(&m.as_str()) && !Scope::lookup(env, m).is_some() {
                        let vals = self.eval_args(args, env)?;
                        return self.call_module(m, name, vals, e.line);
                    }
                }
                let target = self.eval(obj, env)?;
                let vals = self.eval_args(args, env)?;
                self.call_method(target, name, vals, e.line)
            }
            ExprKind::Member { obj, name } => {
                // module constants: math.pi
                if let ExprKind::Ident(m) = &obj.kind {
                    if BUILTIN_MODULES.contains(&m.as_str())
                        && Scope::lookup(env, m).is_none()
                    {
                        return self.module_const(m, name, e.line);
                    }
                }
                let target = self.eval(obj, env)?;
                self.read_member(target, name, e.line)
            }
            ExprKind::Index { obj, idx } => {
                let o = self.eval(obj, env)?;
                let i = self.eval(idx, env)?;
                match o {
                    Value::List(l) => {
                        let n = i.as_f64().unwrap_or(-1.0);
                        let b = l.borrow();
                        let iu = if n < 0.0 {
                            b.len().saturating_sub((-n) as usize)
                        } else {
                            n as usize
                        };
                        if iu < b.len() {
                            Ok(b[iu].clone())
                        } else {
                            Err(LangError::new("list index out of range", e.line))
                        }
                    }
                    Value::Map(m) => {
                        let key = i.to_output_string();
                        Ok(m.borrow().get(&key).cloned().unwrap_or(Value::Nil))
                    }
                    Value::Str(s) => {
                        let n = i.as_f64().unwrap_or(0.0) as usize;
                        let ch = s.chars().nth(n).map(|c| c.to_string());
                        Ok(Value::Str(Rc::new(ch.unwrap_or_default())))
                    }
                    other => Err(LangError::new(
                        format!("cannot index {}", other.type_name()),
                        e.line,
                    )),
                }
            }
        }
    }

    fn eval_args(&mut self, args: &[Expr], env: &Rc<RefCell<Scope>>) -> LsResult<Vec<Value>> {
        let mut out = Vec::new();
        for a in args {
            out.push(self.eval(a, env)?);
        }
        Ok(out)
    }

    fn spawn_entity_with_defaults(
        &mut self,
        kind: &str,
        x: f64,
        y: f64,
        z: f64,
        defaults: MapRef,
    ) -> LsResult<Value> {
        // deep copy defaults
        let copy = deep_copy(&Value::Map(defaults));
        if let Value::Map(m) = &copy {
            let mut b = m.borrow_mut();
            b.insert("x".into(), Value::Float(x));
            b.insert("y".into(), Value::Float(y));
            b.insert("z".into(), Value::Float(z));
            b.insert("kind".into(), Value::Str(Rc::new(kind.to_string())));
        }
        let id = self.host.spawn_entity(kind, x, y, z, copy.clone());
        Ok(Value::Entity(id))
    }

    fn call_named(&mut self, name: &str, args: &[Expr], env: &Rc<RefCell<Scope>>, line: usize) -> LsResult<Value> {
        let vals = self.eval_args(args, env)?;
        // user function
        if let Some(def) = self.fns.get(name).cloned() {
            return self.call_user_fn(name, &def, vals, line);
        }
        // core builtins
        match name {
            "str" => Ok(Value::Str(Rc::new(vals
                .first()
                .map(|v| v.to_output_string())
                .unwrap_or_default()))),
            "int" => {
                let v = vals.first().cloned().unwrap_or(Value::Nil);
                match v.as_f64() {
                    Some(f) => Ok(Value::Int(f.trunc() as i64)),
                    None => Err(LangError::new(format!("int() cannot convert {}", v.type_name()), line)),
                }
            }
            "float" => {
                let v = vals.first().cloned().unwrap_or(Value::Nil);
                match v.as_f64() {
                    Some(f) => Ok(Value::Float(f)),
                    None => Err(LangError::new(format!("float() cannot convert {}", v.type_name()), line)),
                }
            }
            "len" => {
                let v = vals.first().cloned().unwrap_or(Value::Nil);
                match v {
                    Value::List(l) => Ok(Value::Int(l.borrow().len() as i64)),
                    Value::Map(m) => Ok(Value::Int(m.borrow().len() as i64)),
                    Value::Str(s) => Ok(Value::Int(s.chars().count() as i64)),
                    other => Err(LangError::new(format!("len() not supported on {}", other.type_name()), line)),
                }
            }
            "type" => Ok(Value::Str(Rc::new(
                vals.first().map(|v| v.type_name().to_string()).unwrap_or_default(),
            ))),
            "first" => {
                let kind = want_str(&vals, 0, "first(kind)", line)?;
                Ok(self
                    .host
                    .first_of_kind(&kind)
                    .map(Value::Entity)
                    .unwrap_or(Value::Nil))
            }
            "all" => {
                let kind = want_str(&vals, 0, "all(kind)", line)?;
                Ok(Value::List(Rc::new(RefCell::new(
                    self.host.entities_of_kind(&kind).into_iter().map(Value::Entity).collect(),
                ))))
            }
            "nearest" => {
                let kind = want_str(&vals, 0, "nearest(kind, x, y)", line)?;
                let x = want_f64(&vals, 1, line)?;
                let y = want_f64(&vals, 2, line)?;
                Ok(self
                    .host
                    .nearest_of_kind(&kind, x, y)
                    .map(Value::Entity)
                    .unwrap_or(Value::Nil))
            }
            "nearest_enemy" => {
                if let Some(Value::Entity(id)) = vals.first() {
                    Ok(self.host.nearest_enemy_of(*id).map(Value::Entity).unwrap_or(Value::Nil))
                } else {
                    Err(LangError::new("nearest_enemy(entity) expects an entity", line))
                }
            }
            "blocked" => {
                let x = want_f64(&vals, 0, line)?;
                let y = want_f64(&vals, 1, line)?;
                let kind = want_str(&vals, 2, "blocked(x, y, kind)", line)?;
                Ok(Value::Bool(self.host.occupied(x, y, &kind, 24.0)))
            }
            "vec2" => Ok(Value::Vec2(
                vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0),
                vals.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
            )),
            "vec3" => Ok(Value::Vec3(
                vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0),
                vals.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
                vals.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
            )),
            "__despawn" => {
                if let Some(Value::Entity(id)) = vals.first() {
                    self.host.despawn_entity(*id);
                    Ok(Value::Nil)
                } else {
                    Err(LangError::new("despawn(entity) expects an entity", line))
                }
            }
            other => Err(LangError::new(format!("Unknown function '{}'", other), line)),
        }
    }

    fn call_user_fn(&mut self, name: &str, def: &FnDef, vals: Vec<Value>, line: usize) -> LsResult<Value> {
        if self.depth > 48 {
            return Err(LangError::new("maximum recursion depth exceeded", line));
        }
        self.depth += 1;
        let env = Scope::child(&self.globals);
        for (i, p) in def.params.iter().enumerate() {
            let v = vals.get(i).cloned().unwrap_or(Value::Nil);
            env.borrow_mut().vars.borrow_mut().insert(p.clone(), v);
        }
        let result = match self.exec_block(&def.body, &env) {
            Ok(Signal::Return(v)) => Ok(v),
            Ok(_) => Ok(Value::Nil),
            Err(e) => Err(e),
        };
        self.depth -= 1;
        result
    }

    fn call_module(&mut self, m: &str, name: &str, vals: Vec<Value>, line: usize) -> LsResult<Value> {
        match (m, name) {
            ("math", "sin") => Ok(Value::Float(vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0).sin())),
            ("math", "cos") => Ok(Value::Float(vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0).cos())),
            ("math", "tan") => Ok(Value::Float(vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0).tan())),
            ("math", "sqrt") => {
                let v = vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0);
                Ok(Value::Float(v.sqrt()))
            }
            ("math", "abs") => {
                let v = vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0);
                Ok(Value::Float(v.abs()))
            }
            ("math", "min") => {
                let a = want_f64(&vals, 0, line)?;
                let b = want_f64(&vals, 1, line)?;
                Ok(Value::Float(a.min(b)))
            }
            ("math", "max") => {
                let a = want_f64(&vals, 0, line)?;
                let b = want_f64(&vals, 1, line)?;
                Ok(Value::Float(a.max(b)))
            }
            ("math", "floor") => Ok(Value::Int(vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0).floor() as i64)),
            ("math", "ceil") => Ok(Value::Int(vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0).ceil() as i64)),
            ("math", "round") => Ok(Value::Int(vals.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0).round() as i64)),
            ("math", "pow") => {
                let a = want_f64(&vals, 0, line)?;
                let b = want_f64(&vals, 1, line)?;
                Ok(Value::Float(a.powf(b)))
            }
            ("math", "atan2") => {
                let a = want_f64(&vals, 0, line)?;
                let b = want_f64(&vals, 1, line)?;
                Ok(Value::Float(a.atan2(b)))
            }
            ("math", "clamp") => {
                let v = want_f64(&vals, 0, line)?;
                let a = want_f64(&vals, 1, line)?;
                let b = want_f64(&vals, 2, line)?;
                Ok(Value::Float(v.max(a).min(b)))
            }
            ("math", "lerp") => {
                let a = want_f64(&vals, 0, line)?;
                let b = want_f64(&vals, 1, line)?;
                let t = want_f64(&vals, 2, line)?;
                Ok(Value::Float(a + (b - a) * t))
            }
            ("random", "int") => {
                let a = want_f64(&vals, 0, line)? as i64;
                let b = want_f64(&vals, 1, line)? as i64;
                let (lo, hi) = (a.min(b), a.max(b));
                Ok(Value::Int(lo + (self.rng.next_f64() * (hi - lo + 1).max(1) as f64) as i64))
            }
            ("random", "float") => {
                let a = want_f64(&vals, 0, line)?;
                let b = want_f64(&vals, 1, line)?;
                Ok(Value::Float(self.rng.range(a, b)))
            }
            ("random", "chance") => {
                let p = want_f64(&vals, 0, line)?;
                Ok(Value::Bool(self.rng.next_f64() < p))
            }
            ("random", "seed") => {
                let s = want_f64(&vals, 0, line)? as u64;
                self.rng = XorShift::new(s);
                Ok(Value::Nil)
            }
            ("random", "pick") => {
                if let Some(Value::List(l)) = vals.first().cloned() {
                    let b = l.borrow();
                    if b.is_empty() {
                        return Ok(Value::Nil);
                    }
                    let i = (self.rng.next_f64() * b.len() as f64) as usize;
                    Ok(b[i.min(b.len() - 1)].clone())
                } else {
                    Err(LangError::new("random.pick(list) expects a list", line))
                }
            }
            ("input", "axis_x") => Ok(Value::Float(self.host.input_axis_x())),
            ("input", "axis_y") => Ok(Value::Float(self.host.input_axis_y())),
            ("input", "pressed") => {
                let k = want_str(&vals, 0, "input.pressed(key)", line)?;
                Ok(Value::Bool(self.host.input_pressed(&k)))
            }
            ("input", "down") => {
                let k = want_str(&vals, 0, "input.down(key)", line)?;
                Ok(Value::Bool(self.host.input_down(&k)))
            }
            ("input", "mouse_x") => Ok(Value::Float(self.host.mouse_x())),
            ("input", "mouse_y") => Ok(Value::Float(self.host.mouse_y())),
            ("input", "mouse_down") => Ok(Value::Bool(self.host.mouse_down())),
            ("ui", "text") => {
                let id = want_str(&vals, 0, "ui.text(id, ...)", line)?;
                let content = vals.get(1).map(|v| v.to_output_string()).unwrap_or_default();
                self.host.ui_text(&id, &content);
                Ok(Value::Nil)
            }
            ("ui", "bar") => {
                let id = want_str(&vals, 0, "ui.bar(id, ...)", line)?;
                let v = want_f64(&vals, 1, line)?;
                let color = vals.get(2).map(|v| v.to_output_string());
                self.host.ui_bar(&id, v, color);
                Ok(Value::Nil)
            }
            ("ui", "message") => {
                let msg = vals.get(0).map(|v| v.to_output_string()).unwrap_or_default();
                self.host.ui_message(&msg);
                Ok(Value::Nil)
            }
            ("sfx", "play") => {
                let n = want_str(&vals, 0, "sfx.play(name, ...)", line)?;
                let vol = vals.get(1).and_then(|v| v.as_f64()).unwrap_or(1.0);
                self.host.play_sfx(&n, vol);
                Ok(Value::Nil)
            }
            ("sfx", "tone") => {
                let f = want_f64(&vals, 0, line)?;
                let d = want_f64(&vals, 1, line)?;
                let k = vals.get(2).map(|v| v.to_output_string()).unwrap_or_else(|| "sine".into());
                self.host.play_tone(f, d, &k);
                Ok(Value::Nil)
            }
            ("camera", "follow") => {
                if let Some(Value::Entity(id)) = vals.first() {
                    self.host.camera_follow(*id);
                    Ok(Value::Nil)
                } else {
                    Ok(Value::Nil)
                }
            }
            ("camera", "set") => {
                let x = want_f64(&vals, 0, line)?;
                let y = want_f64(&vals, 1, line)?;
                self.host.camera_set(x, y);
                Ok(Value::Nil)
            }
            ("camera", "zoom") => {
                let z = want_f64(&vals, 0, line)?;
                self.host.camera_zoom(z);
                Ok(Value::Nil)
            }
            ("scene", "load") => {
                let n = want_str(&vals, 0, "scene.load(name)", line)?;
                self.host.scene_load(&n);
                Ok(Value::Nil)
            }
            ("scene", "restart") => {
                self.host.scene_restart();
                Ok(Value::Nil)
            }
            ("scene", "background") => {
                let h = want_str(&vals, 0, "scene.background(hex)", line)?;
                self.host.scene_background(&h);
                Ok(Value::Nil)
            }
            ("scene", "name") => Ok(Value::Str(Rc::new(self.host.scene_name()))),
            ("physics", "set_gravity") => {
                let g = want_f64(&vals, 0, line)?;
                self.host.set_gravity(g);
                Ok(Value::Nil)
            }
            ("physics", "apply_force") => {
                if let Some(Value::Entity(id)) = vals.first() {
                    let fx = want_f64(&vals, 1, line)?;
                    let fy = want_f64(&vals, 2, line)?;
                    self.host.apply_force(*id, fx, fy);
                    Ok(Value::Nil)
                } else {
                    Err(LangError::new("physics.apply_force(entity, fx, fy)", line))
                }
            }
            ("physics", "explode") => {
                let x = want_f64(&vals, 0, line)?;
                let y = want_f64(&vals, 1, line)?;
                let r = want_f64(&vals, 2, line)?;
                let p = want_f64(&vals, 3, line)?;
                self.host.explode(x, y, r, p);
                Ok(Value::Nil)
            }
            ("storage", "get") => {
                let k = want_str(&vals, 0, "storage.get(key)", line)?;
                Ok(self.host.storage_get(&k).unwrap_or(Value::Nil))
            }
            ("storage", "set") => {
                let k = want_str(&vals, 0, "storage.get(key)", line)?;
                let v = vals.get(1).cloned().unwrap_or(Value::Nil);
                self.host.storage_set(&k, v);
                Ok(Value::Nil)
            }
            ("time", "delta") => Ok(Value::Float(self.last_dt)),
            ("time", "now") => Ok(Value::Float(self.host.now())),
            _ => Err(LangError::new(format!("Unknown function '{}.{}'", m, name), line)),
        }
    }

    fn module_const(&self, m: &str, name: &str, line: usize) -> LsResult<Value> {
        match (m, name) {
            ("math", "pi") => Ok(Value::Float(std::f64::consts::PI)),
            ("math", "tau") => Ok(Value::Float(std::f64::consts::TAU)),
            _ => Err(LangError::new(format!("Unknown constant '{}.{}'", m, name), line)),
        }
    }

    fn call_method(&mut self, target: Value, name: &str, vals: Vec<Value>, line: usize) -> LsResult<Value> {
        match &target {
            Value::Entity(id) => match name {
                "despawn" => {
                    let id = *id;
                    self.host.despawn_entity(id);
                    Ok(Value::Nil)
                }
                "has" => {
                    let c = want_str(&vals, 0, "entity.has(component)", line)?;
                    Ok(Value::Bool(self.host.has_component(*id, &c)))
                }
                other => Err(LangError::new(format!("Unknown entity method '{}'", other), line)),
            },
            Value::List(l) => match name {
                "len" => Ok(Value::Int(l.borrow().len() as i64)),
                "push" => {
                    let v = vals.first().cloned().unwrap_or(Value::Nil);
                    l.borrow_mut().push(v);
                    Ok(Value::Nil)
                }
                "pop" => Ok(l.borrow_mut().pop().unwrap_or(Value::Nil)),
                "contains" => {
                    let v = vals.first().cloned().unwrap_or(Value::Nil);
                    Ok(Value::Bool(l.borrow().iter().any(|x| values_equal(x, &v))))
                }
                other => Err(LangError::new(format!("Unknown list method '{}'", other), line)),
            },
            Value::Str(s) => match name {
                "len" => Ok(Value::Int(s.chars().count() as i64)),
                "upper" => Ok(Value::Str(Rc::new(s.to_uppercase()))),
                "lower" => Ok(Value::Str(Rc::new(s.to_lowercase()))),
                other => Err(LangError::new(format!("Unknown string method '{}'", other), line)),
            },
            Value::Vec2(x, y) => match name {
                "len" => Ok(Value::Float((x * x + y * y).sqrt())),
                other => Err(LangError::new(format!("Unknown vec2 method '{}'", other), line)),
            },
            _ => Err(LangError::new(
                format!("cannot call method '{}' on {}", name, target.type_name()),
                line,
            )),
        }
    }

    fn read_member(&mut self, target: Value, name: &str, line: usize) -> LsResult<Value> {
        match &target {
            Value::Entity(id) => {
                let id = *id;
                if name == "kind" {
                    return Ok(self
                        .host
                        .entity_kind(id)
                        .map(|k| Value::Str(Rc::new(k)))
                        .unwrap_or(Value::Nil));
                }
                let path = [name.to_string()];
                Ok(self.host.get_prop(id, &path).unwrap_or(Value::Nil))
            }
            Value::Map(m) => Ok(m.borrow().get(name).cloned().unwrap_or(Value::Nil)),
            Value::Vec2(x, y) => match name {
                "x" => Ok(Value::Float(*x)),
                "y" => Ok(Value::Float(*y)),
                _ => Err(LangError::new(format!("Unknown vec2 member '{}'", name), line)),
            },
            Value::Vec3(x, y, z) => match name {
                "x" => Ok(Value::Float(*x)),
                "y" => Ok(Value::Float(*y)),
                "z" => Ok(Value::Float(*z)),
                _ => Err(LangError::new(format!("Unknown vec3 member '{}'", name), line)),
            },
            Value::Str(_) => {
                if name == "len" {
                    if let Value::Str(s) = &target {
                        return Ok(Value::Int(s.chars().count() as i64));
                    }
                }
                Err(LangError::new(format!("Unknown string member '{}'", name), line))
            }
            Value::Nil => Ok(Value::Nil),
            _ => Err(LangError::new(
                format!("cannot read member '{}' on {}", name, target.type_name()),
                line,
            )),
        }
    }
}

thread_local! {
    static PENDING: RefCell<HashMap<String, (Vec<(String, Expr)>, HashMap<String, Vec<(String, Expr)>>, Vec<String>)>> =
        RefCell::new(HashMap::new());
}

fn deep_copy(v: &Value) -> Value {
    match v {
        Value::Map(m) => {
            let mut out = HashMap::new();
            for (k, val) in m.borrow().iter() {
                out.insert(k.clone(), deep_copy(val));
            }
            Value::Map(Rc::new(RefCell::new(out)))
        }
        Value::List(l) => Value::List(Rc::new(RefCell::new(
            l.borrow().iter().map(deep_copy).collect(),
        ))),
        other => other.clone(),
    }
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Nil, Value::Nil) => true,
        (Value::Nil, _) | (_, Value::Nil) => false,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Int(x), Value::Float(y)) | (Value::Float(y), Value::Int(x)) => (*x as f64) == *y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Entity(x), Value::Entity(y)) => x == y,
        (Value::List(x), Value::List(y)) => {
            let xb = x.borrow();
            let yb = y.borrow();
            xb.len() == yb.len() && xb.iter().zip(yb.iter()).all(|(p, q)| values_equal(p, q))
        }
        _ => false,
    }
}

fn bin_op(op: BinOp, l: Value, r: Value, line: usize) -> LsResult<Value> {
    use BinOp::*;
    // string concatenation
    if op == Add {
        if let Value::Str(_) = l {
            return Ok(Value::Str(Rc::new(format!("{}{}", l.to_output_string(), r.to_output_string()))));
        }
        if let Value::Str(_) = r {
            if l.is_number() || matches!(l, Value::Bool(_)) {
                return Ok(Value::Str(Rc::new(format!("{}{}", l.to_output_string(), r.to_output_string()))));
            }
        }
    }
    let numeric = |v: &Value| -> Option<f64> { v.as_f64() };
    match op {
        Add | Sub | Mul | Div | Mod => {
            let (a, b) = match (numeric(&l), numeric(&r)) {
                (Some(a), Some(b)) => (a, b),
                _ => {
                    return Err(LangError::new(
                        format!("arithmetic on {} and {} requires numbers", l.type_name(), r.type_name()),
                        line,
                    ))
                }
            };
            let is_int = matches!(l, Value::Int(_)) && matches!(r, Value::Int(_));
            match op {
                Add => Ok(num_out(a + b, is_int)),
                Sub => Ok(num_out(a - b, is_int)),
                Mul => Ok(num_out(a * b, is_int)),
                Div => Ok(Value::Float(a / b)),
                Mod => {
                    if is_int {
                        let bi = b as i64;
                        if bi == 0 {
                            Err(LangError::new("modulo by zero", line))
                        } else {
                            Ok(Value::Int((a as i64) % bi))
                        }
                    } else {
                        Ok(Value::Float(a % b))
                    }
                }
                _ => unreachable!(),
            }
        }
        Eq => Ok(Value::Bool(values_equal(&l, &r))),
        NotEq => Ok(Value::Bool(!values_equal(&l, &r))),
        Lt | Le | Gt | Ge => {
            if let (Value::Str(a), Value::Str(b)) = (&l, &r) {
                return Ok(Value::Bool(match op {
                    Lt => a < b,
                    Le => a <= b,
                    Gt => a > b,
                    Ge => a >= b,
                    _ => unreachable!(),
                }));
            }
            let (a, b) = match (numeric(&l), numeric(&r)) {
                (Some(a), Some(b)) => (a, b),
                _ => {
                    return Err(LangError::new(
                        format!("cannot compare {} with {}", l.type_name(), r.type_name()),
                        line,
                    ))
                }
            };
            Ok(Value::Bool(match op {
                Lt => a < b,
                Le => a <= b,
                Gt => a > b,
                Ge => a >= b,
                _ => unreachable!(),
            }))
        }
        And | Or => Ok(Value::Bool(if matches!(op, And) {
            l.truthy() && r.truthy()
        } else {
            l.truthy() || r.truthy()
        })),
    }
}

fn num_out(v: f64, is_int: bool) -> Value {
    if is_int && v.fract() == 0.0 && v.is_finite() && v.abs() < 9e15 {
        Value::Int(v as i64)
    } else {
        Value::Float(v)
    }
}

fn want_str(vals: &[Value], i: usize, what: &str, line: usize) -> LsResult<String> {
    match vals.get(i) {
        Some(Value::Str(s)) => Ok(s.to_string()),
        Some(other) => Err(LangError::new(format!("{} expects a string, got {}", what, other.type_name()), line)),
        None => Err(LangError::new(format!("{} missing argument {}", what, i + 1), line)),
    }
}

fn want_f64(vals: &[Value], i: usize, line: usize) -> LsResult<f64> {
    match vals.get(i).and_then(|v| v.as_f64()) {
        Some(f) => Ok(f),
        None => Err(LangError::new(format!("expected number for argument {}", i + 1), line)),
    }
}
