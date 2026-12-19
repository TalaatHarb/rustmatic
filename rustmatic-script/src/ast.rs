//! Abstract syntax tree shared by the interpreter and the transpiler.

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp {
    Add, Sub, Mul, Div, LDiv, Pow, EMul, EDiv, ELDiv, EPow,
    Eq, Ne, Lt, Le, Gt, Ge, And, Or, AndAnd, OrOr,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnOp {
    Neg,
    Plus,
    Not,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    /// Imaginary literal `<n>i`.
    Imag(f64),
    Str(String),
    Ident(String),
    /// Bare `:` inside an index.
    Colon,
    /// `end` inside an index.
    End,
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// Transpose; the flag is true for the conjugate transpose `'` and false for `.'`.
    Transpose(Box<Expr>, bool),
    Range(Box<Expr>, Option<Box<Expr>>, Box<Expr>),
    /// `f(args)` or `a(idx)`.
    Index(Box<Expr>, Vec<Expr>),
    Field(Box<Expr>, String),
    Matrix(Vec<Vec<Expr>>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LValue {
    pub name: String,
    pub indices: Option<Vec<Expr>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FuncDef {
    pub name: String,
    pub params: Vec<String>,
    pub outputs: Vec<String>,
    pub body: Vec<Stmt>,
    /// 1-based source line range (inclusive) of the definition.
    pub lines: (usize, usize),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Expr { expr: Expr, print: bool },
    Assign { targets: Vec<LValue>, value: Expr, print: bool },
    If { branches: Vec<(Expr, Vec<Stmt>)>, otherwise: Vec<Stmt> },
    While { cond: Expr, body: Vec<Stmt> },
    DoUntil { body: Vec<Stmt>, cond: Expr },
    For { var: LValue, range: Expr, body: Vec<Stmt> },
    Switch { subject: Expr, cases: Vec<(Vec<Expr>, Vec<Stmt>)>, otherwise: Vec<Stmt> },
    Try { body: Vec<Stmt>, var: Option<String>, handler: Vec<Stmt> },
    Break,
    Continue,
    Return,
    Function(FuncDef),
    /// Command syntax such as `hold on` or `close all`.
    Command { name: String, args: Vec<String> },
}
