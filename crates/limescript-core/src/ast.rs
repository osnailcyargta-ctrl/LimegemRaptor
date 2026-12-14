//! LimeScript abstract syntax tree.

#[derive(Debug, Clone)]
pub struct Program {
    pub game: Option<GameConfig>,
    pub entities: Vec<EntityDecl>,
    pub components: Vec<ComponentDecl>,
    pub fns: Vec<FnDecl>,
    pub handlers: Vec<HandlerDecl>,
    pub globals: Vec<GlobalDecl>,
}

#[derive(Debug, Clone)]
pub struct GameConfig {
    pub title: String,
    pub dimension: String,
    pub width: i64,
    pub height: i64,
    pub background: Option<String>,
    pub gravity: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct EntityDecl {
    pub name: String,
    pub sprite: Option<String>,
    pub uses: Vec<String>,
    pub fields: Vec<(String, Expr)>,
    pub blocks: Vec<(String, Vec<(String, Expr)>)>,
}

#[derive(Debug, Clone)]
pub struct ComponentDecl {
    pub name: String,
    pub fields: Vec<(String, Expr)>,
}

#[derive(Debug, Clone)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub enum HandlerKind {
    Start,
    Update,
    Collide(String, String),
    Every(f64),
    InputKey(String),
    Custom(String, Vec<String>),
}

#[derive(Debug, Clone)]
pub struct HandlerDecl {
    pub kind: HandlerKind,
    pub body: Vec<Stmt>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct GlobalDecl {
    pub name: String,
    pub expr: Expr,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct Stmt {
    pub kind: StmtKind,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub enum StmtKind {
    Let { name: String, expr: Expr },
    Assign { target: Expr, op: AssignOp, value: Expr },
    If { cond: Expr, then: Vec<Stmt>, elifs: Vec<(Expr, Vec<Stmt>)>, els: Option<Vec<Stmt>> },
    For { var: String, src: ForSource, body: Vec<Stmt> },
    While { cond: Expr, body: Vec<Stmt> },
    Match { expr: Expr, arms: Vec<(Option<Expr>, Vec<Stmt>)> },
    Return(Option<Expr>),
    Break,
    Continue,
    Try { body: Vec<Stmt>, catch_var: String, handler: Vec<Stmt> },
    Emit { name: String, args: Vec<Expr> },
    Expr(Expr),
}

#[derive(Debug, Clone)]
pub enum ForSource {
    Range(Expr, Expr),
    List(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Nil,
    Ident(String),
    Bin { op: BinOp, left: Box<Expr>, right: Box<Expr> },
    Un { op: UnOp, expr: Box<Expr> },
    Call { name: String, args: Vec<Expr> },
    Method { obj: Box<Expr>, name: String, args: Vec<Expr> },
    Member { obj: Box<Expr>, name: String },
    Index { obj: Box<Expr>, idx: Box<Expr> },
    List(Vec<Expr>),
    Map(Vec<(String, Expr)>),
    Spawn { kind: String, x: Option<Box<Expr>>, y: Option<Box<Expr>>, z: Option<Box<Expr>> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add, Sub, Mul, Div, Mod,
    Eq, NotEq, Lt, Le, Gt, Ge,
    And, Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}
