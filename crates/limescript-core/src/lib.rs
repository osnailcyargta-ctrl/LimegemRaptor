//! LimeScript core: lexer, parser, AST and tree-walking interpreter.
//! The language is executed by its own dedicated runtime; engine backends
//! plug in through the [`host::GameHost`] trait.

pub mod ast;
pub mod host;
pub mod interp;
pub mod lexer;
pub mod parser;
pub mod value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub line: usize,
    pub col: usize,
    pub message: String,
    pub severity: Severity,
}

#[derive(Debug, Clone)]
pub struct LangError {
    pub message: String,
    pub line: usize,
}

impl LangError {
    pub fn new(message: impl Into<String>, line: usize) -> Self {
        Self { message: message.into(), line }
    }
}

impl std::fmt::Display for LangError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (line {})", self.message, self.line)
    }
}

pub type LsResult<T> = Result<T, LangError>;

pub fn parse_program(src: &str) -> Result<ast::Program, Vec<Diagnostic>> {
    let toks = lexer::lex(src)?;
    parser::parse(toks)
}

pub fn parse_diagnostics(src: &str) -> Vec<Diagnostic> {
    match parse_program(src) {
        Ok(_) => Vec::new(),
        Err(d) => d,
    }
}
