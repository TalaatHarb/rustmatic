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
    /// Dynamic field access `s.(expr)`.
    DynField(Box<Expr>, Box<Expr>),
    /// Cell content indexing `c{args}`, which yields a comma-separated list.
    CellIndex(Box<Expr>, Vec<Expr>),
    Matrix(Vec<Vec<Expr>>),
    /// Cell array literal `{a, b; c, d}`.
    Cell(Vec<Vec<Expr>>),
    /// Named function handle `@name`.
    FuncHandle(String),
    /// Anonymous function `@(params) body`.
    AnonFn(Vec<String>, Box<Expr>),
}

impl BinOp {
    /// Source spelling of the operator.
    pub fn symbol(self) -> &'static str {
        use BinOp::*;
        match self {
            Add => "+", Sub => "-", Mul => "*", Div => "/", LDiv => "\\", Pow => "^", EMul => ".*", EDiv => "./", ELDiv => ".\\", EPow => ".^",
            Eq => "==", Ne => "!=", Lt => "<", Le => "<=", Gt => ">", Ge => ">=", And => "&", Or => "|", AndAnd => "&&", OrOr => "||",
        }
    }

    fn precedence(self) -> u8 {
        use BinOp::*;
        match self {
            OrOr => 0,
            AndAnd => 1,
            Or => 2,
            And => 3,
            Eq | Ne | Lt | Le | Gt | Ge => 4,
            Add | Sub => 6,
            Mul | Div | LDiv | EMul | EDiv | ELDiv => 7,
            Pow | EPow => 9,
        }
    }
}

impl Expr {
    fn precedence(&self) -> u8 {
        match self {
            Expr::Binary(op, ..) => op.precedence(),
            Expr::Range(..) => 5,
            Expr::Unary(..) => 8,
            Expr::AnonFn(..) => 0,
            _ => 10,
        }
    }

    fn write_child(&self, child: &Expr, min: u8, out: &mut String) {
        if child.precedence() < min {
            out.push('(');
            child.write_source(out);
            out.push(')');
        } else {
            child.write_source(out);
        }
    }

    fn write_list(items: &[Expr], out: &mut String) {
        for (i, a) in items.iter().enumerate() {
            if i > 0 { out.push_str(", "); }
            a.write_source(out);
        }
    }

    /// Appends Octave-style source text for the expression, inserting the parentheses
    /// needed to preserve its structure. Binary operators are spaced and calls are written
    /// as `name (args)`, matching Octave's `func2str` formatting.
    pub fn write_source(&self, out: &mut String) {
        match self {
            Expr::Num(n) => out.push_str(&format_number(*n)),
            Expr::Imag(n) => { out.push_str(&format_number(*n)); out.push('i'); }
            Expr::Str(s) => { out.push('\''); out.push_str(&s.replace('\'', "''")); out.push('\''); }
            Expr::Ident(n) => out.push_str(n),
            Expr::Colon => out.push(':'),
            Expr::End => out.push_str("end"),
            Expr::Unary(op, e) => {
                out.push_str(match op { UnOp::Neg => "-", UnOp::Plus => "+", UnOp::Not => "!" });
                self.write_child(e, 8, out);
            }
            Expr::Binary(op, a, b) => {
                let p = op.precedence();
                self.write_child(a, p, out);
                out.push(' ');
                out.push_str(op.symbol());
                out.push(' ');
                self.write_child(b, p + 1, out);
            }
            Expr::Transpose(e, conj) => {
                self.write_child(e, 10, out);
                out.push_str(if *conj { "'" } else { ".'" });
            }
            Expr::Range(a, step, b) => {
                self.write_child(a, 6, out);
                out.push(':');
                if let Some(s) = step { self.write_child(s, 6, out); out.push(':'); }
                self.write_child(b, 6, out);
            }
            Expr::Index(base, args) => {
                self.write_child(base, 10, out);
                out.push_str(" (");
                Self::write_list(args, out);
                out.push(')');
            }
            Expr::Field(base, name) => {
                self.write_child(base, 10, out);
                out.push('.');
                out.push_str(name);
            }
            Expr::DynField(base, name) => {
                self.write_child(base, 10, out);
                out.push_str(".(");
                name.write_source(out);
                out.push(')');
            }
            Expr::CellIndex(base, args) => {
                self.write_child(base, 10, out);
                out.push('{');
                Self::write_list(args, out);
                out.push('}');
            }
            Expr::Matrix(rows) | Expr::Cell(rows) => {
                let cell = matches!(self, Expr::Cell(_));
                out.push(if cell { '{' } else { '[' });
                for (i, r) in rows.iter().enumerate() {
                    if i > 0 { out.push_str("; "); }
                    Self::write_list(r, out);
                }
                out.push(if cell { '}' } else { ']' });
            }
            Expr::FuncHandle(n) => { out.push('@'); out.push_str(n); }
            Expr::AnonFn(params, body) => {
                out.push_str("@(");
                out.push_str(&params.join(", "));
                out.push_str(") ");
                body.write_source(out);
            }
        }
    }

    /// Octave-style source text for the expression (see [`Expr::write_source`]).
    pub fn to_source(&self) -> String {
        let mut s = String::new();
        self.write_source(&mut s);
        s
    }
}

fn format_number(n: f64) -> String {
    if n.is_infinite() { return if n > 0.0 { "Inf".into() } else { "-Inf".into() }; }
    if n.is_nan() { return "NaN".into(); }
    format!("{n}")
}

#[derive(Debug, Clone, PartialEq)]
pub struct LValue {
    pub name: String,
    /// Arguments of a plain `name(args) = ...` target.
    pub indices: Option<Vec<Expr>>,
    /// Access path of a nested target such as `s.a(2) = ...` or `c{3} = ...`; empty for
    /// plain and simply indexed targets.
    pub chain: Vec<LIndex>,
}

impl LValue {
    /// A plain variable target.
    pub fn var(name: impl Into<String>) -> LValue {
        LValue { name: name.into(), indices: None, chain: vec![] }
    }
}

/// One step of a nested assignment target.
#[derive(Debug, Clone, PartialEq)]
pub enum LIndex {
    Paren(Vec<Expr>),
    Brace(Vec<Expr>),
    Field(String),
    DynField(Expr),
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
