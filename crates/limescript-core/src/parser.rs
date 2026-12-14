//! LimeScript recursive-descent parser.

use crate::ast::*;
use crate::lexer::{Keyword, Op, Tok, Token};
use crate::{Diagnostic, Severity};

pub fn parse(tokens: Vec<Token>) -> Result<Program, Vec<Diagnostic>> {
    let mut p = Parser { toks: tokens, pos: 0, errors: Vec::new() };
    let prog = p.program();
    if p.errors.is_empty() {
        Ok(prog)
    } else {
        Err(p.errors)
    }
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
    errors: Vec<Diagnostic>,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos.min(self.toks.len() - 1)].tok
    }
    fn peek_at(&self, off: usize) -> &Tok {
        &self.toks[(self.pos + off).min(self.toks.len() - 1)].tok
    }
    fn line(&self) -> usize {
        self.toks[self.pos.min(self.toks.len() - 1)].line
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.pos.min(self.toks.len() - 1)].clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t.tok
    }
    fn err(&mut self, msg: impl Into<String>) {
        self.errors.push(Diagnostic {
            line: self.line(),
            col: 1,
            message: msg.into(),
            severity: Severity::Error,
        });
    }
    fn skip_newlines(&mut self) {
        while matches!(self.peek(), Tok::Newline) {
            self.next();
        }
    }
    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect(&mut self, t: Tok, what: &str) {
        if !self.eat(&t) {
            self.err(format!("expected {}, found {:?}", what, self.peek()));
        }
    }
    fn expect_ident(&mut self, what: &str) -> String {
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.next();
                s
            }
            other => {
                self.err(format!("expected {} (identifier), found {:?}", what, other));
                String::new()
            }
        }
    }

    // ---------------- program ----------------

    fn program(&mut self) -> Program {
        let mut prog = Program {
            game: None,
            entities: Vec::new(),
            components: Vec::new(),
            fns: Vec::new(),
            handlers: Vec::new(),
            globals: Vec::new(),
        };
        loop {
            self.skip_newlines();
            match self.peek().clone() {
                Tok::Eof => break,
                Tok::Keyword(Keyword::Game) => {
                    if let Some(g) = self.game_decl() {
                        prog.game = Some(g);
                    }
                }
                Tok::Keyword(Keyword::Entity) => {
                    if let Some(e) = self.entity_decl() {
                        prog.entities.push(e);
                    }
                }
                Tok::Keyword(Keyword::Component) => {
                    if let Some(c) = self.component_decl() {
                        prog.components.push(c);
                    }
                }
                Tok::Keyword(Keyword::Fn) => {
                    if let Some(f) = self.fn_decl() {
                        prog.fns.push(f);
                    }
                }
                Tok::Keyword(Keyword::On) => {
                    if let Some(h) = self.handler_decl() {
                        prog.handlers.push(h);
                    }
                }
                Tok::Keyword(Keyword::Let) => {
                    let line = self.line();
                    self.next();
                    let name = self.expect_ident("variable name");
                    // optional type annotation
                    if matches!(self.peek(), Tok::Op(Op::Colon)) {
                        self.next();
                        let _ = self.expect_ident("type");
                    }
                    self.expect(Tok::Op(Op::Assign), "'='");
                    let expr = self.expr();
                    prog.globals.push(GlobalDecl { name, expr, line });
                }
                other => {
                    self.err(format!("unexpected {:?} at top level", other));
                    self.next();
                }
            }
        }
        prog
    }

    fn game_decl(&mut self) -> Option<GameConfig> {
        self.next(); // game
        let title = match self.peek().clone() {
            Tok::Str(s) => {
                self.next();
                s
            }
            _ => {
                self.err("expected game title string");
                return None;
            }
        };
        let mut cfg = GameConfig {
            title,
            dimension: "2d".into(),
            width: 800,
            height: 600,
            background: None,
            gravity: None,
        };
        self.expect(Tok::Op(Op::LBrace), "'{'");
        loop {
            self.skip_newlines();
            match self.peek().clone() {
                Tok::Op(Op::RBrace) => {
                    self.next();
                    break;
                }
                Tok::Eof => break,
                Tok::Ident(field) => {
                    self.next();
                    self.expect(Tok::Op(Op::Colon), "':'");
                    match field.as_str() {
                        "dimension" => {
                            if let Tok::Str(s) = self.peek().clone() {
                                self.next();
                                cfg.dimension = s;
                            }
                        }
                        "background" => {
                            if let Tok::Str(s) = self.peek().clone() {
                                self.next();
                                cfg.background = Some(s);
                            }
                        }
                        "width" => {
                            if let Tok::Int(v) = self.peek().clone() {
                                self.next();
                                cfg.width = v;
                            }
                        }
                        "height" => {
                            if let Tok::Int(v) = self.peek().clone() {
                                self.next();
                                cfg.height = v;
                            }
                        }
                        "gravity" => {
                            let e = self.expr();
                            if let Some(v) = as_number(&e) {
                                cfg.gravity = Some(v);
                            }
                        }
                        _ => {
                            let _ = self.expr();
                        }
                    }
                }
                other => {
                    self.err(format!("unexpected {:?} in game declaration", other));
                    self.next();
                }
            }
        }
        Some(cfg)
    }

    fn entity_decl(&mut self) -> Option<EntityDecl> {
        self.next(); // entity
        let name = self.expect_ident("entity kind");
        let mut decl = EntityDecl {
            name,
            sprite: None,
            uses: Vec::new(),
            fields: Vec::new(),
            blocks: Vec::new(),
        };
        self.expect(Tok::Op(Op::LBrace), "'{'");
        loop {
            self.skip_newlines();
            match self.peek().clone() {
                Tok::Op(Op::RBrace) => {
                    self.next();
                    break;
                }
                Tok::Eof => break,
                Tok::Keyword(Keyword::Uses) => {
                    self.next();
                    self.expect(Tok::Op(Op::Colon), "':'");
                    self.expect(Tok::Op(Op::LBracket), "'['");
                    loop {
                        self.skip_newlines();
                        if matches!(self.peek(), Tok::Op(Op::RBracket)) {
                            self.next();
                            break;
                        }
                        let c = self.expect_ident("component name");
                        decl.uses.push(c);
                        if !self.eat(&Tok::Op(Op::Comma)) {
                            self.expect(Tok::Op(Op::RBracket), "']'");
                            break;
                        }
                    }
                }
                Tok::Ident(field) => {
                    self.next();
                    if self.eat(&Tok::Op(Op::LBrace)) {
                        let mut sub = Vec::new();
                        loop {
                            self.skip_newlines();
                            match self.peek().clone() {
                                Tok::Op(Op::RBrace) => {
                                    self.next();
                                    break;
                                }
                                Tok::Ident(k) => {
                                    self.next();
                                    self.expect(Tok::Op(Op::Colon), "':'");
                                    let v = self.expr();
                                    sub.push((k, v));
                                }
                                other => {
                                    self.err(format!("unexpected {:?} in block field", other));
                                    self.next();
                                }
                            }
                        }
                        decl.blocks.push((field, sub));
                    } else {
                        self.expect(Tok::Op(Op::Colon), "':'");
                        let v = self.expr();
                        if field == "sprite" {
                            if let ExprKind::Str(s) = &v.kind {
                                decl.sprite = Some(s.clone());
                            }
                        }
                        decl.fields.push((field, v));
                    }
                }
                other => {
                    self.err(format!("unexpected {:?} in entity declaration", other));
                    self.next();
                }
            }
        }
        Some(decl)
    }

    fn component_decl(&mut self) -> Option<ComponentDecl> {
        self.next();
        let name = self.expect_ident("component name");
        let mut fields = Vec::new();
        self.expect(Tok::Op(Op::LBrace), "'{'");
        loop {
            self.skip_newlines();
            match self.peek().clone() {
                Tok::Op(Op::RBrace) => {
                    self.next();
                    break;
                }
                Tok::Ident(k) => {
                    self.next();
                    self.expect(Tok::Op(Op::Colon), "':'");
                    let v = self.expr();
                    fields.push((k, v));
                }
                other => {
                    self.err(format!("unexpected {:?} in component declaration", other));
                    self.next();
                }
            }
        }
        Some(ComponentDecl { name, fields })
    }

    fn fn_decl(&mut self) -> Option<FnDecl> {
        self.next();
        let name = self.expect_ident("function name");
        self.expect(Tok::Op(Op::LParen), "'('");
        let mut params = Vec::new();
        loop {
            self.skip_newlines();
            match self.peek().clone() {
                Tok::Op(Op::RParen) => {
                    self.next();
                    break;
                }
                Tok::Ident(p) => {
                    self.next();
                    params.push(p);
                    if !self.eat(&Tok::Op(Op::Comma)) {
                        self.expect(Tok::Op(Op::RParen), "')'");
                        break;
                    }
                }
                other => {
                    self.err(format!("unexpected {:?} in parameter list", other));
                    self.next();
                }
            }
        }
        let body = self.block();
        Some(FnDecl { name, params, body })
    }

    fn handler_decl(&mut self) -> Option<HandlerDecl> {
        self.next(); // on
        let line = self.line();
        let kind = match self.peek().clone() {
            Tok::Keyword(Keyword::Start) => {
                self.next();
                HandlerKind::Start
            }
            Tok::Keyword(Keyword::Update) | Tok::Keyword(Keyword::FixedUpdate) => {
                self.next();
                self.expect(Tok::Op(Op::LParen), "'('");
                let _ = self.expect_ident("dt");
                self.expect(Tok::Op(Op::RParen), "')'");
                HandlerKind::Update
            }
            Tok::Keyword(Keyword::Collide) => {
                self.next();
                let paren = self.eat(&Tok::Op(Op::LParen));
                let a = self.expect_ident("first kind");
                self.expect(Tok::Op(Op::Comma), "','");
                let b = self.expect_ident("second kind");
                if paren {
                    self.expect(Tok::Op(Op::RParen), "')'");
                }
                HandlerKind::Collide(a, b)
            }
            Tok::Keyword(Keyword::Every) => {
                self.next();
                self.expect(Tok::Op(Op::LParen), "'('");
                let e = self.expr();
                self.expect(Tok::Op(Op::RParen), "')'");
                let secs = as_number(&e).unwrap_or(1.0);
                HandlerKind::Every(secs)
            }
            Tok::Keyword(Keyword::Input) => {
                self.next();
                self.expect(Tok::Op(Op::LParen), "'('");
                let key = match self.peek().clone() {
                    Tok::Str(s) => {
                        self.next();
                        s
                    }
                    Tok::Ident(s) => {
                        self.next();
                        s
                    }
                    other => {
                        self.err(format!("expected input key, found {:?}", other));
                        String::new()
                    }
                };
                self.expect(Tok::Op(Op::RParen), "')'");
                HandlerKind::InputKey(key)
            }
            Tok::Ident(name) if name == "input" => {
                // `input` doubles as a builtin module identifier, so the
                // input-event declaration accepts it as a plain identifier.
                self.next();
                self.expect(Tok::Op(Op::LParen), "'('");
                let key = match self.peek().clone() {
                    Tok::Str(s) => {
                        self.next();
                        s
                    }
                    Tok::Ident(s) => {
                        self.next();
                        s
                    }
                    other => {
                        self.err(format!("expected input key, found {:?}", other));
                        String::new()
                    }
                };
                self.expect(Tok::Op(Op::RParen), "')'");
                HandlerKind::InputKey(key)
            }
            Tok::Ident(name) => {
                self.next();
                let mut params = Vec::new();
                if self.eat(&Tok::Op(Op::LParen)) {
                    loop {
                        self.skip_newlines();
                        match self.peek().clone() {
                            Tok::Op(Op::RParen) => {
                                self.next();
                                break;
                            }
                            Tok::Ident(p) => {
                                self.next();
                                params.push(p);
                                if !self.eat(&Tok::Op(Op::Comma)) {
                                    self.expect(Tok::Op(Op::RParen), "')'");
                                    break;
                                }
                            }
                            other => {
                                self.err(format!("unexpected {:?} in event params", other));
                                self.next();
                            }
                        }
                    }
                }
                HandlerKind::Custom(name, params)
            }
            other => {
                self.err(format!("unexpected {:?} after 'on'", other));
                return None;
            }
        };
        let body = self.block();
        Some(HandlerDecl { kind, body, line })
    }

    fn block(&mut self) -> Vec<Stmt> {
        self.expect(Tok::Op(Op::LBrace), "'{'");
        let mut out = Vec::new();
        loop {
            self.skip_newlines();
            match self.peek().clone() {
                Tok::Op(Op::RBrace) => {
                    self.next();
                    break;
                }
                Tok::Eof => {
                    self.err("unexpected end of input, missing closing brace");
                    break;
                }
                _ => {
                    if let Some(s) = self.stmt() {
                        out.push(s);
                    }
                }
            }
        }
        out
    }

    // ---------------- statements ----------------

    fn stmt(&mut self) -> Option<Stmt> {
        let line = self.line();
        match self.peek().clone() {
            Tok::Keyword(Keyword::Let) => {
                self.next();
                let name = self.expect_ident("variable name");
                if matches!(self.peek(), Tok::Op(Op::Colon)) {
                    self.next();
                    let _ = self.expect_ident("type");
                }
                self.expect(Tok::Op(Op::Assign), "'='");
                let expr = self.expr();
                Some(Stmt { kind: StmtKind::Let { name, expr }, line })
            }
            Tok::Keyword(Keyword::If) => self.if_stmt(),
            Tok::Keyword(Keyword::For) => {
                self.next();
                let var = self.expect_ident("loop variable");
                self.expect_kw(Keyword::In, "'in'");
                let first = self.expr();
                let src = if self.eat(&Tok::Op(Op::DotDot)) {
                    let end = self.expr();
                    ForSource::Range(first, end)
                } else {
                    ForSource::List(first)
                };
                let body = self.block();
                Some(Stmt { kind: StmtKind::For { var, src, body }, line })
            }
            Tok::Keyword(Keyword::While) => {
                self.next();
                let cond = self.expr();
                let body = self.block();
                Some(Stmt { kind: StmtKind::While { cond, body }, line })
            }
            Tok::Keyword(Keyword::Match) => self.match_stmt(),
            Tok::Keyword(Keyword::Return) => {
                self.next();
                let expr = if matches!(self.peek(), Tok::Newline | Tok::Op(Op::RBrace)) {
                    None
                } else {
                    Some(self.expr())
                };
                Some(Stmt { kind: StmtKind::Return(expr), line })
            }
            Tok::Keyword(Keyword::Break) => {
                self.next();
                Some(Stmt { kind: StmtKind::Break, line })
            }
            Tok::Keyword(Keyword::Continue) => {
                self.next();
                Some(Stmt { kind: StmtKind::Continue, line })
            }
            Tok::Keyword(Keyword::Try) => {
                self.next();
                let body = self.block();
                self.skip_newlines();
                self.expect_kw(Keyword::Catch, "'catch'");
                self.expect(Tok::Op(Op::LParen), "'('");
                let catch_var = self.expect_ident("error variable");
                self.expect(Tok::Op(Op::RParen), "')'");
                let handler = self.block();
                Some(Stmt { kind: StmtKind::Try { body, catch_var, handler }, line })
            }
            Tok::Keyword(Keyword::Emit) => {
                self.next();
                let name = self.expect_ident("event name");
                let mut args = Vec::new();
                if self.eat(&Tok::Op(Op::LParen)) {
                    loop {
                        self.skip_newlines();
                        if matches!(self.peek(), Tok::Op(Op::RParen)) {
                            self.next();
                            break;
                        }
                        args.push(self.expr());
                        if !self.eat(&Tok::Op(Op::Comma)) {
                            self.expect(Tok::Op(Op::RParen), "')'");
                            break;
                        }
                    }
                }
                Some(Stmt { kind: StmtKind::Emit { name, args }, line })
            }
            Tok::Keyword(Keyword::Despawn) => {
                self.next();
                let e = self.expr();
                Some(Stmt {
                    kind: StmtKind::Expr(Expr {
                        kind: ExprKind::Call { name: "__despawn".into(), args: vec![e] },
                        line,
                    }),
                    line,
                })
            }
            Tok::Keyword(Keyword::Spawn) => {
                let e = self.expr();
                Some(Stmt { kind: StmtKind::Expr(e), line })
            }
            Tok::Newline => None,
            _ => {
                let e = self.expr();
                // assignment?
                let aop = match self.peek() {
                    Tok::Op(Op::Assign) => Some(AssignOp::Assign),
                    Tok::Op(Op::PlusAssign) => Some(AssignOp::PlusAssign),
                    Tok::Op(Op::MinusAssign) => Some(AssignOp::MinusAssign),
                    Tok::Op(Op::StarAssign) => Some(AssignOp::StarAssign),
                    Tok::Op(Op::SlashAssign) => Some(AssignOp::SlashAssign),
                    _ => None,
                };
                if let Some(op) = aop {
                    self.next();
                    let value = self.expr();
                    match e.kind {
                        ExprKind::Ident(_) | ExprKind::Member { .. } | ExprKind::Index { .. } => {
                            Some(Stmt { kind: StmtKind::Assign { target: e, op, value }, line })
                        }
                        _ => {
                            self.err("invalid assignment target");
                            None
                        }
                    }
                } else {
                    Some(Stmt { kind: StmtKind::Expr(e), line })
                }
            }
        }
    }

    fn expect_kw(&mut self, k: Keyword, what: &str) {
        if matches!(self.peek(), Tok::Keyword(kw) if *kw == k) {
            self.next();
        } else {
            self.err(format!("expected {}", what));
        }
    }

    fn if_stmt(&mut self) -> Option<Stmt> {
        let line = self.line();
        self.next(); // if
        let cond = self.expr();
        let then = self.block();
        let mut elifs = Vec::new();
        let mut els = None;
        loop {
            self.skip_newlines();
            if matches!(self.peek(), Tok::Keyword(Keyword::Else)) {
                self.next();
                if matches!(self.peek(), Tok::Keyword(Keyword::If)) {
                    self.next();
                    let c = self.expr();
                    let b = self.block();
                    elifs.push((c, b));
                    continue;
                }
                els = Some(self.block());
            }
            break;
        }
        Some(Stmt { kind: StmtKind::If { cond, then, elifs, els }, line })
    }

    fn match_stmt(&mut self) -> Option<Stmt> {
        let line = self.line();
        self.next();
        let expr = self.expr();
        self.expect(Tok::Op(Op::LBrace), "'{'");
        let mut arms = Vec::new();
        loop {
            self.skip_newlines();
            match self.peek().clone() {
                Tok::Op(Op::RBrace) => {
                    self.next();
                    break;
                }
                Tok::Ident(u) if u == "_" => {
                    self.next();
                    self.expect(Tok::Op(Op::Arrow), "'=>'");
                    let b = self.block();
                    arms.push((None, b));
                }
                _ => {
                    let pat = self.expr();
                    self.expect(Tok::Op(Op::Arrow), "'=>'");
                    let b = self.block();
                    arms.push((Some(pat), b));
                }
            }
            self.eat(&Tok::Op(Op::Comma));
        }
        Some(Stmt { kind: StmtKind::Match { expr, arms }, line })
    }

    // ---------------- expressions ----------------

    fn expr(&mut self) -> Expr {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Expr {
        let mut left = self.parse_and();
        loop {
            if matches!(self.peek(), Tok::Keyword(Keyword::Or)) {
                let line = self.line();
                self.next();
                let right = self.parse_and();
                left = Expr {
                    kind: ExprKind::Bin { op: BinOp::Or, left: Box::new(left), right: Box::new(right) },
                    line,
                };
            } else {
                break;
            }
        }
        left
    }

    fn parse_and(&mut self) -> Expr {
        let mut left = self.parse_not();
        loop {
            if matches!(self.peek(), Tok::Keyword(Keyword::And)) {
                let line = self.line();
                self.next();
                let right = self.parse_not();
                left = Expr {
                    kind: ExprKind::Bin { op: BinOp::And, left: Box::new(left), right: Box::new(right) },
                    line,
                };
            } else {
                break;
            }
        }
        left
    }

    fn parse_not(&mut self) -> Expr {
        if matches!(self.peek(), Tok::Keyword(Keyword::Not)) {
            let line = self.line();
            self.next();
            let e = self.parse_not();
            Expr { kind: ExprKind::Un { op: UnOp::Not, expr: Box::new(e) }, line }
        } else {
            self.parse_cmp()
        }
    }

    fn parse_cmp(&mut self) -> Expr {
        let mut left = self.parse_add();
        loop {
            let op = match self.peek() {
                Tok::Op(Op::Eq) => Some(BinOp::Eq),
                Tok::Op(Op::NotEq) => Some(BinOp::NotEq),
                Tok::Op(Op::Lt) => Some(BinOp::Lt),
                Tok::Op(Op::Le) => Some(BinOp::Le),
                Tok::Op(Op::Gt) => Some(BinOp::Gt),
                Tok::Op(Op::Ge) => Some(BinOp::Ge),
                _ => None,
            };
            if let Some(op) = op {
                let line = self.line();
                self.next();
                let right = self.parse_add();
                left = Expr { kind: ExprKind::Bin { op, left: Box::new(left), right: Box::new(right) }, line };
            } else {
                break;
            }
        }
        left
    }

    fn parse_add(&mut self) -> Expr {
        let mut left = self.parse_mul();
        loop {
            let op = match self.peek() {
                Tok::Op(Op::Plus) => Some(BinOp::Add),
                Tok::Op(Op::Minus) => Some(BinOp::Sub),
                _ => None,
            };
            if let Some(op) = op {
                let line = self.line();
                self.next();
                let right = self.parse_mul();
                left = Expr { kind: ExprKind::Bin { op, left: Box::new(left), right: Box::new(right) }, line };
            } else {
                break;
            }
        }
        left
    }

    fn parse_mul(&mut self) -> Expr {
        let mut left = self.parse_unary();
        loop {
            let op = match self.peek() {
                Tok::Op(Op::Star) => Some(BinOp::Mul),
                Tok::Op(Op::Slash) => Some(BinOp::Div),
                Tok::Op(Op::Percent) => Some(BinOp::Mod),
                _ => None,
            };
            if let Some(op) = op {
                let line = self.line();
                self.next();
                let right = self.parse_unary();
                left = Expr { kind: ExprKind::Bin { op, left: Box::new(left), right: Box::new(right) }, line };
            } else {
                break;
            }
        }
        left
    }

    fn parse_unary(&mut self) -> Expr {
        if matches!(self.peek(), Tok::Op(Op::Minus)) {
            let line = self.line();
            self.next();
            let e = self.parse_unary();
            Expr { kind: ExprKind::Un { op: UnOp::Neg, expr: Box::new(e) }, line }
        } else {
            self.parse_postfix()
        }
    }

    fn parse_postfix(&mut self) -> Expr {
        let mut e = self.parse_primary();
        loop {
            match self.peek().clone() {
                Tok::Op(Op::Dot) => {
                    let line = self.line();
                    self.next();
                    let name = match self.peek().clone() {
                        Tok::Ident(n) => {
                            self.next();
                            n
                        }
                        Tok::Keyword(kw) => {
                            // keywords that double as method/property names (e.g. e.despawn())
                            self.next();
                            keyword_name(kw).to_string()
                        }
                        other => {
                            self.err(format!("expected property name, found {:?}", other));
                            String::new()
                        }
                    };
                    if matches!(self.peek(), Tok::Op(Op::LParen)) {
                        let args = self.args();
                        e = Expr {
                            kind: ExprKind::Method { obj: Box::new(e), name, args },
                            line,
                        };
                    } else {
                        e = Expr { kind: ExprKind::Member { obj: Box::new(e), name }, line };
                    }
                }
                Tok::Op(Op::LBracket) => {
                    let line = self.line();
                    self.next();
                    let idx = self.expr();
                    self.expect(Tok::Op(Op::RBracket), "']'");
                    e = Expr { kind: ExprKind::Index { obj: Box::new(e), idx: Box::new(idx) }, line };
                }
                _ => break,
            }
        }
        e
    }

    fn args(&mut self) -> Vec<Expr> {
        self.expect(Tok::Op(Op::LParen), "'('");
        let mut args = Vec::new();
        loop {
            self.skip_newlines();
            match self.peek() {
                Tok::Op(Op::RParen) => {
                    self.next();
                    break;
                }
                _ => {
                    args.push(self.expr());
                    if !self.eat(&Tok::Op(Op::Comma)) {
                        self.expect(Tok::Op(Op::RParen), "')'");
                        break;
                    }
                }
            }
        }
        args
    }

    fn parse_primary(&mut self) -> Expr {
        let line = self.line();
        match self.peek().clone() {
            Tok::Int(v) => {
                self.next();
                Expr { kind: ExprKind::Int(v), line }
            }
            Tok::Float(v) => {
                self.next();
                Expr { kind: ExprKind::Float(v), line }
            }
            Tok::Str(s) => {
                self.next();
                Expr { kind: ExprKind::Str(s), line }
            }
            Tok::Keyword(Keyword::True) => {
                self.next();
                Expr { kind: ExprKind::Bool(true), line }
            }
            Tok::Keyword(Keyword::False) => {
                self.next();
                Expr { kind: ExprKind::Bool(false), line }
            }
            Tok::Keyword(Keyword::Nil) => {
                self.next();
                Expr { kind: ExprKind::Nil, line }
            }
            Tok::Keyword(Keyword::Spawn) => {
                self.next();
                let kind = self.expect_ident("entity kind");
                let (mut x, mut y, mut z) = (None, None, None);
                if matches!(self.peek(), Tok::Keyword(Keyword::At)) {
                    self.next();
                    self.expect(Tok::Op(Op::LParen), "'('");
                    x = Some(Box::new(self.expr()));
                    if self.eat(&Tok::Op(Op::Comma)) {
                        y = Some(Box::new(self.expr()));
                    }
                    if self.eat(&Tok::Op(Op::Comma)) {
                        z = Some(Box::new(self.expr()));
                    }
                    self.expect(Tok::Op(Op::RParen), "')'");
                }
                Expr { kind: ExprKind::Spawn { kind, x, y, z }, line }
            }
            Tok::Ident(name) => {
                self.next();
                if matches!(self.peek(), Tok::Op(Op::LParen)) {
                    let args = self.args();
                    Expr { kind: ExprKind::Call { name, args }, line }
                } else {
                    Expr { kind: ExprKind::Ident(name), line }
                }
            }
            Tok::Op(Op::LParen) => {
                self.next();
                let e = self.expr();
                self.expect(Tok::Op(Op::RParen), "')'");
                e
            }
            Tok::Op(Op::LBracket) => {
                self.next();
                let mut items = Vec::new();
                loop {
                    self.skip_newlines();
                    if matches!(self.peek(), Tok::Op(Op::RBracket)) {
                        self.next();
                        break;
                    }
                    items.push(self.expr());
                    if !self.eat(&Tok::Op(Op::Comma)) {
                        self.expect(Tok::Op(Op::RBracket), "']'");
                        break;
                    }
                }
                Expr { kind: ExprKind::List(items), line }
            }
            Tok::Op(Op::LBrace) => {
                self.next();
                let mut entries = Vec::new();
                loop {
                    self.skip_newlines();
                    match self.peek().clone() {
                        Tok::Op(Op::RBrace) => {
                            self.next();
                            break;
                        }
                        Tok::Ident(k) => {
                            self.next();
                            self.expect(Tok::Op(Op::Colon), "':'");
                            let v = self.expr();
                            entries.push((k, v));
                            self.eat(&Tok::Op(Op::Comma));
                        }
                        other => {
                            self.err(format!("unexpected {:?} in map literal", other));
                            self.next();
                        }
                    }
                }
                Expr { kind: ExprKind::Map(entries), line }
            }
            other => {
                self.err(format!("unexpected {:?} in expression", other));
                self.next();
                Expr { kind: ExprKind::Nil, line }
            }
        }
    }
}

fn as_number(e: &Expr) -> Option<f64> {
    match &e.kind {
        ExprKind::Int(v) => Some(*v as f64),
        ExprKind::Float(v) => Some(*v),
        _ => None,
    }
}

fn keyword_name(k: crate::lexer::Keyword) -> &'static str {
    use crate::lexer::Keyword::*;
    match k {
        Game => "game", Entity => "entity", Component => "component", Scene => "scene",
        Fn => "fn", On => "on", Let => "let", If => "if", Else => "else", For => "for",
        In => "in", While => "while", Match => "match", Return => "return", Break => "break",
        Continue => "continue", Try => "try", Catch => "catch", Spawn => "spawn",
        Despawn => "despawn", Emit => "emit", True => "true", False => "false", Nil => "nil",
        And => "and", Or => "or", Not => "not", Uses => "uses", At => "at", Every => "every",
        Collide => "collide", Start => "start", Update => "update", Input => "input",
        FixedUpdate => "fixed_update",
    }
}
