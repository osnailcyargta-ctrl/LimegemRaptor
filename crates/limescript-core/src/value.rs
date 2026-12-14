//! LimeScript runtime values.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

pub type MapRef = Rc<RefCell<HashMap<String, Value>>>;
pub type ListRef = Rc<RefCell<Vec<Value>>>;

#[derive(Clone)]
pub enum Value {
    Nil,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Rc<String>),
    Vec2(f64, f64),
    Vec3(f64, f64, f64),
    List(ListRef),
    Map(MapRef),
    Entity(u32),
    Func { name: String, closure: Rc<Scope> },
}

#[derive(Clone, Default)]
pub struct Scope {
    pub vars: RefCell<HashMap<String, Value>>,
    pub parent: Option<Rc<RefCell<Scope>>>,
}

impl Scope {
    pub fn root() -> Rc<RefCell<Scope>> {
        Rc::new(RefCell::new(Scope { vars: RefCell::new(HashMap::new()), parent: None }))
    }
    pub fn child(parent: &Rc<RefCell<Scope>>) -> Rc<RefCell<Scope>> {
        Rc::new(RefCell::new(Scope { vars: RefCell::new(HashMap::new()), parent: Some(parent.clone()) }))
    }
    pub fn lookup(scope: &Rc<RefCell<Scope>>, name: &str) -> Option<Value> {
        let s = scope.borrow();
        if let Some(v) = s.vars.borrow().get(name) {
            return Some(v.clone());
        }
        if let Some(p) = &s.parent {
            return Scope::lookup(p, name);
        }
        None
    }
    pub fn assign(scope: &Rc<RefCell<Scope>>, name: &str, v: Value) -> bool {
        {
            let s = scope.borrow();
            if s.vars.borrow().contains_key(name) {
                s.vars.borrow_mut().insert(name.to_string(), v);
                return true;
            }
        }
        let parent = scope.borrow().parent.clone();
        if let Some(p) = parent {
            return Scope::assign(&p, name, v);
        }
        scope.borrow_mut().vars.borrow_mut().insert(name.to_string(), v);
        true
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Nil => write!(f, "nil"),
            Value::Int(v) => write!(f, "{}", v),
            Value::Float(v) => {
                if v.fract() == 0.0 && v.is_finite() {
                    write!(f, "{:.1}", v)
                } else {
                    write!(f, "{}", v)
                }
            }
            Value::Bool(v) => write!(f, "{}", v),
            Value::Str(s) => write!(f, "{}", s),
            Value::Vec2(x, y) => write!(f, "({}, {})", x, y),
            Value::Vec3(x, y, z) => write!(f, "({}, {}, {})", x, y, z),
            Value::List(l) => {
                write!(f, "[")?;
                let items = l.borrow();
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", v)?;
                }
                write!(f, "]")
            }
            Value::Map(_) => write!(f, "<map>"),
            Value::Entity(id) => write!(f, "<entity {}>", id),
            Value::Func { name, .. } => write!(f, "<fn {}>", name),
        }
    }
}

impl Value {
    pub fn truthy(&self) -> bool {
        match self {
            Value::Nil => false,
            Value::Bool(b) => *b,
            _ => true,
        }
    }
    pub fn is_number(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_))
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            _ => None,
        }
    }
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Nil => "nil",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Bool(_) => "bool",
            Value::Str(_) => "str",
            Value::Vec2(_, _) => "vec2",
            Value::Vec3(_, _, _) => "vec3",
            Value::List(_) => "list",
            Value::Map(_) => "map",
            Value::Entity(_) => "entity",
            Value::Func { .. } => "fn",
        }
    }
    pub fn to_output_string(&self) -> String {
        match self {
            Value::Str(s) => s.to_string(),
            other => other.to_string(),
        }
    }
}
