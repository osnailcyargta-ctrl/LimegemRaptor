//! LimeScript lexer: turns source text into a token stream with line/col info.

use crate::LangError;

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Ident(String),
    Keyword(Keyword),
    Int(i64),
    Float(f64),
    Str(String),
    Op(Op),
    Newline,
    Eof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keyword {
    Game, Entity, Component, Scene, Fn, On, Let, If, Else, For, In, While, Match,
    Return, Break, Continue, Try, Catch, Spawn, Despawn, Emit, True, False, Nil,
    And, Or, Not, Uses, At, Every, Collide, Start, Update, Input, FixedUpdate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Plus, Minus, Star, Slash, Percent,
    Eq, NotEq, Lt, Le, Gt, Ge,
    Assign, PlusAssign, MinusAssign, StarAssign, SlashAssign,
    DotDot, Arrow, Dot, Comma, Colon, Semi,
    LParen, RParen, LBracket, RBracket, LBrace, RBrace,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub tok: Tok,
    pub line: usize,
    pub col: usize,
}

fn keyword_of(s: &str) -> Option<Keyword> {
    use Keyword::*;
    Some(match s {
        "game" => Game, "entity" => Entity, "component" => Component,
        "fn" => Fn, "on" => On, "let" => Let, "if" => If, "else" => Else, "for" => For,
        "in" => In, "while" => While, "match" => Match, "return" => Return, "break" => Break,
        "continue" => Continue, "try" => Try, "catch" => Catch, "spawn" => Spawn,
        "despawn" => Despawn, "emit" => Emit, "true" => True, "false" => False, "nil" => Nil,
        "and" => And, "or" => Or, "not" => Not, "uses" => Uses, "at" => At, "every" => Every,
        "collide" => Collide, "start" => Start, "update" => Update,
        "fixed_update" => FixedUpdate,
        _ => return None,
    })
}

pub fn lex(src: &str) -> Result<Vec<Token>, Vec<crate::Diagnostic>> {
    let mut out = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let (mut i, mut line, mut col) = (0usize, 1usize, 1usize);
    let mut errors: Vec<crate::Diagnostic> = Vec::new();

    macro_rules! push {
        ($t:expr) => {
            out.push(Token { tok: $t, line, col })
        };
    }

    while i < chars.len() {
        let c = chars[i];
        match c {
            '\n' => { push!(Tok::Newline); i += 1; line += 1; col = 1; }
            ' ' | '\t' | '\r' => { i += 1; col += 1; }
            '/' if i + 1 < chars.len() && chars[i + 1] == '/' => {
                while i < chars.len() && chars[i] != '\n' { i += 1; col += 1; }
            }
            '/' if i + 1 < chars.len() && chars[i + 1] == '*' => {
                let (sl, sc) = (line, col);
                i += 2; col += 2;
                let mut closed = false;
                while i < chars.len() {
                    if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                        i += 2; col += 2; closed = true; break;
                    }
                    if chars[i] == '\n' { line += 1; col = 1; } else { col += 1; }
                    i += 1;
                }
                if !closed {
                    errors.push(crate::Diagnostic { line: sl, col: sc, message: "unterminated block comment".into(), severity: crate::Severity::Error });
                }
            }
            '"' => {
                let (sl, sc) = (line, col);
                i += 1; col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let ch = chars[i];
                    if ch == '"' { closed = true; i += 1; col += 1; break; }
                    if ch == '\n' { break; }
                    if ch == '\\' && i + 1 < chars.len() {
                        let e = chars[i + 1];
                        s.push(match e {
                            'n' => '\n', 't' => '\t', '"' => '"', '\\' => '\\',
                            other => other,
                        });
                        i += 2; col += 2; continue;
                    }
                    s.push(ch);
                    i += 1; col += 1;
                }
                if !closed {
                    errors.push(crate::Diagnostic { line: sl, col: sc, message: "unterminated string literal".into(), severity: crate::Severity::Error });
                    continue;
                }
                push!(Tok::Str(s));
            }
            '0'..='9' => {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() { i += 1; col += 1; }
                let mut is_float = false;
                if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                    is_float = true;
                    i += 1; col += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() { i += 1; col += 1; }
                }
                let text: String = chars[start..i].iter().collect();
                if is_float {
                    push!(Tok::Float(text.parse().unwrap_or(0.0)));
                } else {
                    push!(Tok::Int(text.parse().unwrap_or(0)));
                }
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1; col += 1;
                }
                let text: String = chars[start..i].iter().collect();
                match keyword_of(&text) {
                    Some(k) => push!(Tok::Keyword(k)),
                    None => push!(Tok::Ident(text)),
                }
            }
            _ => {
                let two: String = chars[i..(i + 2).min(chars.len())].iter().collect();
                let op = match two.as_str() {
                    "==" => Some(Op::Eq), "!=" => Some(Op::NotEq), "<=" => Some(Op::Le),
                    ">=" => Some(Op::Ge), ".." => Some(Op::DotDot), "+=" => Some(Op::PlusAssign),
                    "-=" => Some(Op::MinusAssign), "*=" => Some(Op::StarAssign),
                    "/=" => Some(Op::SlashAssign), "=>" => Some(Op::Arrow),
                    _ => None,
                };
                if let Some(op) = op {
                    push!(Tok::Op(op));
                    i += 2; col += 2;
                    continue;
                }
                let op = match c {
                    '+' => Op::Plus, '-' => Op::Minus, '*' => Op::Star, '/' => Op::Slash,
                    '%' => Op::Percent, '=' => Op::Assign, '<' => Op::Lt, '>' => Op::Gt,
                    '.' => Op::Dot, ',' => Op::Comma, ':' => Op::Colon, ';' => Op::Semi,
                    '(' => Op::LParen, ')' => Op::RParen, '[' => Op::LBracket,
                    ']' => Op::RBracket, '{' => Op::LBrace, '}' => Op::RBrace,
                    _ => {
                        errors.push(crate::Diagnostic {
                            line, col,
                            message: format!("unexpected character '{}'", c),
                            severity: crate::Severity::Error,
                        });
                        i += 1; col += 1;
                        continue;
                    }
                };
                push!(Tok::Op(op));
                i += 1; col += 1;
            }
        }
    }
    out.push(Token { tok: Tok::Eof, line, col });
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(errors)
    }
}
