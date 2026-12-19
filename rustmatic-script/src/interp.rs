//! Tree-walking interpreter for the supported Octave subset.

use crate::ScriptError;
use crate::ast::*;
use rustmatic::format::{self, FmtArg};
use rustmatic::index::{self, Arg};
use rustmatic::{Matrix, builtin, ops, plot};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::rc::Rc;
use std::time::Instant;

/// Builtins implemented in this crate rather than in the core `rustmatic::builtin`.
const INTERP_BUILTINS: &[&str] = &[
    "disp", "display", "printf", "fprintf", "puts", "fputs", "fdisp", "sprintf", "error", "warning", "input", "exit", "quit",
    "tic", "toc", "time", "now", "clc", "more", "format", "fflush", "fclose", "pause", "drawnow", "axis", "subplot", "xlim",
    "ylim", "pkg", "clear", "close", "stdout", "stderr", "gcf", "gca", "figure", "hold", "grid", "plot", "scatter", "bar",
    "title", "xlabel", "ylabel", "legend", "print", "saveas", "ischar", "isnumeric", "isreal", "islogical", "iscell",
    "isstruct", "num2str", "int2str", "mat2str", "str2double", "str2num", "strcmp", "strcmpi", "strcat", "strrep", "strtrim",
    "upper", "toupper", "lower", "tolower", "blanks", "repmat", "char", "double", "type",
];

type RResult<T> = Result<T, ScriptError>;

/// A runtime value: a numeric matrix or a character row vector.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Num(Matrix),
    Str(String),
}

impl Value {
    pub fn num(x: f64) -> Value {
        Value::Num(rustmatic::scalar(x))
    }

    fn matrix(&self) -> Matrix {
        match self {
            Value::Num(m) => m.clone(),
            Value::Str(s) => rustmatic::row(s.chars().map(|c| c as u32 as f64).collect()),
        }
    }

    fn text(&self) -> RResult<String> {
        match self {
            Value::Str(s) => Ok(s.clone()),
            Value::Num(m) => Ok(m.iter().map(|&c| char::from_u32(c as u32).unwrap_or('?')).collect()),
        }
    }
}

enum Flow {
    Normal,
    Break,
    Continue,
    Return,
}

struct Frame {
    vars: HashMap<String, Value>,
}

/// Executes parsed programs. Output and input streams are injectable.
pub struct Interpreter {
    frames: Vec<Frame>,
    functions: HashMap<String, Rc<FuncDef>>,
    /// Source text of user functions, as shown by `type`.
    func_src: HashMap<String, String>,
    out: Box<dyn Write>,
    input: Box<dyn BufRead>,
    timer: Instant,
    figure_count: usize,
    /// Set by `exit`/`quit`.
    pub exit_requested: Option<i32>,
}

impl Interpreter {
    /// Interpreter wired to stdin/stdout.
    pub fn new() -> Self {
        Self::with_io(Box::new(std::io::stdout()), Box::new(std::io::BufReader::new(std::io::stdin())))
    }

    pub fn with_io(out: Box<dyn Write>, input: Box<dyn BufRead>) -> Self {
        Interpreter {
            frames: vec![Frame { vars: HashMap::new() }],
            functions: HashMap::new(),
            func_src: HashMap::new(),
            out,
            input,
            timer: Instant::now(),
            figure_count: 0,
            exit_requested: None,
        }
    }

    /// Looks up a variable in the global (script) frame.
    pub fn get_var(&self, name: &str) -> Option<&Value> {
        self.frames[0].vars.get(name)
    }

    /// Global variables as `(name, "RxC class")` pairs, sorted by name.
    pub fn workspace(&self) -> Vec<(String, String)> {
        let mut v: Vec<_> = self.frames[0]
            .vars
            .iter()
            .map(|(k, val)| {
                let desc = match val {
                    Value::Num(m) => format!("{}x{} double", m.nrows(), m.ncols()),
                    Value::Str(s) => format!("1x{} char", s.chars().count()),
                };
                (k.clone(), desc)
            })
            .collect();
        v.sort();
        v
    }

    pub fn run_source(&mut self, src: &str) -> RResult<()> {
        let program = crate::parse(src)?;
        let lines: Vec<&str> = src.lines().collect();
        for s in &program {
            if let Stmt::Function(f) = s {
                let (a, b) = f.lines;
                let text = lines.get(a - 1..b.min(lines.len())).unwrap_or_default().join("\n");
                self.func_src.insert(f.name.clone(), text.trim_end().to_string());
            }
        }
        self.run(&program)
    }

    /// Runs a program (function definitions are hoisted first).
    pub fn run(&mut self, program: &[Stmt]) -> RResult<()> {
        for s in program {
            if let Stmt::Function(f) = s {
                self.functions.insert(f.name.clone(), Rc::new(f.clone()));
            }
        }
        self.exec_block(program)?;
        self.out.flush().ok();
        Ok(())
    }

    fn vars(&mut self) -> &mut HashMap<String, Value> {
        &mut self.frames.last_mut().unwrap().vars
    }

    fn lookup(&self, name: &str) -> Option<&Value> {
        self.frames.last().unwrap().vars.get(name)
    }

    fn exec_block(&mut self, stmts: &[Stmt]) -> RResult<Flow> {
        for s in stmts {
            match self.exec(s)? {
                Flow::Normal => {}
                other => return Ok(other),
            }
            if self.exit_requested.is_some() { return Ok(Flow::Return); }
        }
        Ok(Flow::Normal)
    }

    fn truthy(&self, v: &Value) -> bool {
        rustmatic::is_true(&v.matrix())
    }

    fn print_var(&mut self, name: &str) -> RResult<()> {
        let text = match self.lookup(name) {
            Some(Value::Num(m)) => format::display_matrix(name, m),
            Some(Value::Str(s)) => format!("{name} = {s}\n"),
            None => return Ok(()),
        };
        self.write(&text)
    }

    fn write(&mut self, s: &str) -> RResult<()> {
        self.out.write_all(s.as_bytes()).map_err(|e| ScriptError::runtime(e.to_string()))
    }

    fn exec(&mut self, stmt: &Stmt) -> RResult<Flow> {
        match stmt {
            Stmt::Expr { expr, print } => {
                let is_var = matches!(expr, Expr::Ident(n) if self.lookup(n).is_some());
                let vals = self.eval_multi(expr, 0)?;
                if let Some(v) = vals.into_iter().next() {
                    if is_var {
                        if let Expr::Ident(n) = expr { if *print { self.print_var(n)?; } }
                    } else {
                        self.vars().insert("ans".into(), v);
                        if *print { self.print_var("ans")?; }
                    }
                }
            }
            Stmt::Assign { targets, value, print } => {
                let vals = self.eval_multi(value, targets.len())?;
                if vals.len() < targets.iter().filter(|t| t.name != "~").count().min(targets.len()) && targets.len() > 1 {
                    return Err(ScriptError::runtime("element number 2 undefined in return list"));
                }
                if vals.is_empty() {
                    return Err(ScriptError::runtime("value on the right hand side of the assignment not defined"));
                }
                for (t, v) in targets.iter().zip(vals) {
                    if t.name == "~" { continue; }
                    self.assign(t, v)?;
                    if *print { self.print_var(&t.name)?; }
                }
            }
            Stmt::If { branches, otherwise } => {
                for (cond, body) in branches {
                    let c = self.eval(cond)?;
                    if self.truthy(&c) { return self.exec_block(body); }
                }
                return self.exec_block(otherwise);
            }
            Stmt::While { cond, body } => loop {
                let c = self.eval(cond)?;
                if !self.truthy(&c) { break; }
                match self.exec_block(body)? {
                    Flow::Break => break,
                    Flow::Return => return Ok(Flow::Return),
                    _ => {}
                }
            },
            Stmt::DoUntil { body, cond } => loop {
                match self.exec_block(body)? {
                    Flow::Break => break,
                    Flow::Return => return Ok(Flow::Return),
                    _ => {}
                }
                let c = self.eval(cond)?;
                if self.truthy(&c) { break; }
            },
            Stmt::For { var, range, body } => {
                let r = self.eval(range)?;
                let is_str = matches!(r, Value::Str(_));
                let m = r.matrix();
                let cols = if m.is_empty() { 0 } else { m.ncols() };
                for j in 0..cols {
                    let col = rustmatic::column(&m, j);
                    let v = if is_str { Value::Str(Value::Num(col).text()?) } else { Value::Num(col) };
                    self.assign(var, v)?;
                    match self.exec_block(body)? {
                        Flow::Break => break,
                        Flow::Return => return Ok(Flow::Return),
                        _ => {}
                    }
                }
            }
            Stmt::Switch { subject, cases, otherwise } => {
                let s = self.eval(subject)?;
                for (labels, body) in cases {
                    for l in labels {
                        let lv = self.eval(l)?;
                        if self.switch_matches(&s, &lv) { return self.exec_block(body); }
                    }
                }
                return self.exec_block(otherwise);
            }
            Stmt::Try { body, var, handler } => match self.exec_block(body) {
                Ok(flow) => return Ok(flow),
                Err(e) => {
                    if let Some(v) = var { self.vars().insert(v.clone(), Value::Str(e.message)); }
                    return self.exec_block(handler);
                }
            },
            Stmt::Break => return Ok(Flow::Break),
            Stmt::Continue => return Ok(Flow::Continue),
            Stmt::Return => return Ok(Flow::Return),
            Stmt::Function(f) => {
                self.functions.insert(f.name.clone(), Rc::new(f.clone()));
            }
            Stmt::Command { name, args } => self.command(name, args)?,
        }
        Ok(Flow::Normal)
    }

    fn switch_matches(&self, subject: &Value, label: &Value) -> bool {
        match (subject, label) {
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Num(a), Value::Num(b)) => a.len() == 1 && b.len() == 1 && a[[0, 0]] == b[[0, 0]],
            _ => false,
        }
    }

    fn command(&mut self, name: &str, args: &[String]) -> RResult<()> {
        let arg = args.first().map(String::as_str).unwrap_or("");
        match name {
            "hold" => plot::hold(arg != "off"),
            "grid" => plot::grid(arg != "off"),
            "close" => plot::reset(),
            "clear" => self.vars().clear(),
            "type" => {
                for a in args {
                    let text = self.type_text(a)?;
                    self.write(&text)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Octave-style description of a name for `type`.
    fn type_text(&self, name: &str) -> RResult<String> {
        if let Some(v) = self.lookup(name) {
            let shown = match v {
                Value::Num(m) => format::display_matrix(name, m),
                Value::Str(s) => format!("{name} = {s}\n"),
            };
            return Ok(format!("{name} is a variable\n\n{shown}\n"));
        }
        if let Some(f) = self.functions.get(name) {
            let src = self.func_src.get(name).cloned().unwrap_or_else(|| format!("function {}", f.name));
            return Ok(format!("{name} is the command-line function:\n\n{src}\n\n"));
        }
        if INTERP_BUILTINS.contains(&name) || !matches!(builtin::call(name, &[], 0), Ok(None)) {
            return Ok(format!("{name} is a built-in function\n"));
        }
        Err(ScriptError::runtime(format!("type: '{name}' undefined")))
    }

    fn assign(&mut self, target: &LValue, value: Value) -> RResult<()> {
        let Some(indices) = &target.indices else {
            self.vars().insert(target.name.clone(), value);
            return Ok(());
        };
        let base = self.lookup(&target.name).cloned().unwrap_or(Value::Num(Matrix::zeros((0, 0))));
        let base_is_str = matches!(base, Value::Str(_));
        let base_m = base.matrix();
        let idx_vals = self.eval_indices(indices, &base_m)?;
        let args: Vec<Arg> = idx_vals.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
        let result = index::set(&base_m, &args, &value.matrix())?;
        let new = if base_is_str && matches!(value, Value::Str(_)) { Value::Str(Value::Num(result).text()?) } else { Value::Num(result) };
        self.vars().insert(target.name.clone(), new);
        Ok(())
    }

    /// Evaluates index arguments (`None` for a bare colon), resolving `end` against `base`.
    fn eval_indices(&mut self, args: &[Expr], base: &Matrix) -> RResult<Vec<Option<Matrix>>> {
        let n = args.len();
        args.iter()
            .enumerate()
            .map(|(pos, a)| match a {
                Expr::Colon => Ok(None),
                _ => Ok(Some(self.eval_with_end(a, base, pos, n)?.matrix())),
            })
            .collect()
    }

    fn eval_with_end(&mut self, e: &Expr, base: &Matrix, pos: usize, n: usize) -> RResult<Value> {
        let vars = &self.frames.last().unwrap().vars;
        let resolved = substitute_end(e, index::end_value(base, pos, n), &|name| vars.contains_key(name));
        self.eval(&resolved)
    }

    pub fn eval(&mut self, e: &Expr) -> RResult<Value> {
        let mut vals = self.eval_multi(e, 1)?;
        if vals.is_empty() {
            return Err(ScriptError::runtime("value on the right hand side of the assignment not defined"));
        }
        Ok(vals.remove(0))
    }

    /// Evaluates an expression that may produce several values (function calls with `nargout > 1`).
    fn eval_multi(&mut self, e: &Expr, nargout: usize) -> RResult<Vec<Value>> {
        match e {
            Expr::Ident(name) => {
                if let Some(v) = self.lookup(name) { return Ok(vec![v.clone()]); }
                self.call(name, vec![], nargout)
            }
            Expr::Index(base, args) => {
                if let Expr::Ident(name) = &**base {
                    if let Some(v) = self.lookup(name).cloned() { return Ok(vec![self.index_value(&v, args)?]); }
                    let mut vals = Vec::with_capacity(args.len());
                    for a in args {
                        vals.push(self.eval(a)?);
                    }
                    return self.call(name, vals, nargout);
                }
                let v = self.eval(base)?;
                Ok(vec![self.index_value(&v, args)?])
            }
            _ => Ok(vec![self.eval_single(e)?]),
        }
    }

    fn index_value(&mut self, v: &Value, args: &[Expr]) -> RResult<Value> {
        let m = v.matrix();
        let idx = self.eval_indices(args, &m)?;
        let a: Vec<Arg> = idx.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
        let r = index::get(&m, &a)?;
        Ok(if matches!(v, Value::Str(_)) { Value::Str(Value::Num(r).text()?) } else { Value::Num(r) })
    }

    fn eval_single(&mut self, e: &Expr) -> RResult<Value> {
        Ok(match e {
            Expr::Num(n) => Value::num(*n),
            Expr::Str(s) => Value::Str(s.clone()),
            Expr::Colon => Value::Str(":".into()),
            Expr::End => return Err(ScriptError::runtime("'end': nonconformant arguments")),
            Expr::Unary(op, inner) => {
                let m = self.eval(inner)?.matrix();
                Value::Num(match op {
                    UnOp::Neg => ops::neg(&m),
                    UnOp::Plus => m,
                    UnOp::Not => ops::not(&m),
                })
            }
            Expr::Binary(BinOp::AndAnd, a, b) => {
                let av = self.eval(a)?;
                let r = self.truthy(&av) && { let bv = self.eval(b)?; self.truthy(&bv) };
                Value::num(r as u8 as f64)
            }
            Expr::Binary(BinOp::OrOr, a, b) => {
                let av = self.eval(a)?;
                let r = self.truthy(&av) || { let bv = self.eval(b)?; self.truthy(&bv) };
                Value::num(r as u8 as f64)
            }
            Expr::Binary(op, a, b) => {
                let (av, bv) = (self.eval(a)?, self.eval(b)?);
                if let (BinOp::Eq | BinOp::Ne, Value::Str(x), Value::Str(y)) = (op, &av, &bv) {
                    if x.chars().count() != y.chars().count() {
                        return Err(ScriptError::runtime(format!(
                            "nonconformant arguments (op1 is 1x{}, op2 is 1x{})", x.chars().count(), y.chars().count()
                        )));
                    }
                }
                Value::Num(binary(*op, &av.matrix(), &bv.matrix())?)
            }
            Expr::Transpose(inner) => match self.eval(inner)? {
                Value::Num(m) => Value::Num(ops::transpose(&m)),
                s => Value::Num(ops::transpose(&s.matrix())),
            },
            Expr::Range(a, step, b) => {
                let start = rustmatic::as_scalar(&self.eval(a)?.matrix())?;
                let step = match step { Some(s) => rustmatic::as_scalar(&self.eval(s)?.matrix())?, None => 1.0 };
                let stop = rustmatic::as_scalar(&self.eval(b)?.matrix())?;
                Value::Num(rustmatic::range(start, step, stop))
            }
            Expr::Field(base, field) => {
                let v = self.eval(base)?;
                match (v, field.as_str()) {
                    (Value::Str(s), "message") => Value::Str(s),
                    (Value::Str(_), "identifier") => Value::Str(String::new()),
                    _ => return Err(ScriptError::runtime(format!("invalid use of a field access '.{field}'"))),
                }
            }
            Expr::Matrix(rows) => self.matrix_literal(rows)?,
            Expr::Ident(_) | Expr::Index(..) => unreachable!("handled by eval_multi"),
        })
    }

    fn matrix_literal(&mut self, rows: &[Vec<Expr>]) -> RResult<Value> {
        let mut row_vals: Vec<Vec<Value>> = vec![];
        for r in rows {
            row_vals.push(r.iter().map(|e| self.eval(e)).collect::<RResult<_>>()?);
        }
        let any_str = row_vals.iter().flatten().any(|v| matches!(v, Value::Str(_)));
        if any_str && row_vals.len() <= 1 {
            let parts = row_vals.into_iter().flatten().map(|v| v.text()).collect::<RResult<Vec<_>>>()?;
            return Ok(Value::Str(parts.concat()));
        }
        let rows_m: Vec<Matrix> = row_vals
            .iter()
            .map(|r| rustmatic::hcat(&r.iter().map(Value::matrix).collect::<Vec<_>>()))
            .collect::<Result<_, _>>()?;
        Ok(Value::Num(rustmatic::vcat(&rows_m)?))
    }
}

/// Replaces `end` with `end` value, but leaves arguments of indexed variables alone (they bind their own `end`).
fn substitute_end(e: &Expr, end: f64, is_var: &dyn Fn(&str) -> bool) -> Expr {
    let sub = |x: &Expr| Box::new(substitute_end(x, end, is_var));
    match e {
        Expr::End => Expr::Num(end),
        Expr::Unary(o, a) => Expr::Unary(*o, sub(a)),
        Expr::Binary(o, a, b) => Expr::Binary(*o, sub(a), sub(b)),
        Expr::Transpose(a) => Expr::Transpose(sub(a)),
        Expr::Range(a, s, b) => Expr::Range(sub(a), s.as_ref().map(|s| sub(s)), sub(b)),
        Expr::Index(base, args) if !matches!(&**base, Expr::Ident(n) if is_var(n)) => {
            Expr::Index(sub(base), args.iter().map(|a| substitute_end(a, end, is_var)).collect())
        }
        Expr::Matrix(rows) => Expr::Matrix(rows.iter().map(|r| r.iter().map(|x| substitute_end(x, end, is_var)).collect()).collect()),
        other => other.clone(),
    }
}

fn binary(op: BinOp, a: &Matrix, b: &Matrix) -> RResult<Matrix> {
    Ok(match op {
        BinOp::Add => ops::add(a, b)?,
        BinOp::Sub => ops::sub(a, b)?,
        BinOp::Mul => ops::mul(a, b)?,
        BinOp::Div => ops::div(a, b)?,
        BinOp::LDiv => ops::ldiv(a, b)?,
        BinOp::Pow => ops::mpow(a, b)?,
        BinOp::EMul => ops::emul(a, b)?,
        BinOp::EDiv => ops::ediv(a, b)?,
        BinOp::ELDiv => ops::ediv(b, a)?,
        BinOp::EPow => ops::epow(a, b)?,
        BinOp::Eq => ops::eq(a, b)?,
        BinOp::Ne => ops::ne(a, b)?,
        BinOp::Lt => ops::lt(a, b)?,
        BinOp::Le => ops::le(a, b)?,
        BinOp::Gt => ops::gt(a, b)?,
        BinOp::Ge => ops::ge(a, b)?,
        BinOp::And | BinOp::AndAnd => ops::and(a, b)?,
        BinOp::Or | BinOp::OrOr => ops::or(a, b)?,
    })
}

const MAX_DEPTH: usize = 256;

fn text_of(args: &[Value], i: usize, fname: &str) -> RResult<String> {
    args.get(i).ok_or_else(|| ScriptError::runtime(format!("Invalid call to {fname}")))?.text()
}

fn fmt_args(args: &[Value]) -> Vec<FmtArg> {
    args.iter()
        .flat_map(|a| match a {
            Value::Str(s) => vec![FmtArg::Str(s.clone())],
            Value::Num(m) => format::matrix_args(m),
        })
        .collect()
}

fn is_spec(s: &str) -> bool {
    !s.is_empty() && s.len() <= 4 && s.chars().all(|c| "rgbkmcyw-:.o*+x^v<>sdph".contains(c))
}

fn num2str(v: &Value, extra: Option<&Value>) -> RResult<String> {
    let m = match v {
        Value::Str(s) => return Ok(s.clone()),
        Value::Num(m) => m,
    };
    let one = |x: f64| -> String {
        match extra {
            Some(Value::Str(f)) => format::sprintf(f, &[FmtArg::Num(x)]),
            Some(Value::Num(p)) => format::fmt_g(x, p.iter().next().copied().unwrap_or(5.0) as usize, false),
            None if x.fract() == 0.0 && x.is_finite() => format!("{}", x as i64),
            None if !x.is_finite() => format::fmt_g(x, 5, false),
            None => {
                let digits = if x == 0.0 { 0 } else { x.abs().log10().floor() as i32 };
                format::fmt_g(x, (digits + 5).clamp(5, 16) as usize, false)
            }
        }
    };
    let rows: Vec<String> = m.rows().into_iter().map(|r| r.iter().map(|&x| one(x)).collect::<Vec<_>>().join("  ")).collect();
    Ok(rows.join("\n"))
}

fn mat2str(m: &Matrix) -> String {
    let cell = |x: f64| format::fmt_g(x, 15, false);
    if m.len() == 1 { return cell(m[[0, 0]]); }
    let rows: Vec<String> = m.rows().into_iter().map(|r| r.iter().map(|&x| cell(x)).collect::<Vec<_>>().join(" ")).collect();
    format!("[{}]", rows.join(";"))
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpreter {
    fn call(&mut self, name: &str, args: Vec<Value>, nargout: usize) -> RResult<Vec<Value>> {
        if let Some(f) = self.functions.get(name).cloned() {
            return self.call_user(&f, args, nargout);
        }
        if let Some(r) = self.call_builtin(name, &args, nargout)? {
            return Ok(r);
        }
        let mats: Vec<Matrix> = args.iter().map(Value::matrix).collect();
        match builtin::call(name, &mats, nargout)? {
            Some(vals) => Ok(vals.into_iter().map(Value::Num).collect()),
            None => Err(ScriptError::runtime(format!("'{name}' undefined"))),
        }
    }

    fn call_user(&mut self, f: &FuncDef, args: Vec<Value>, nargout: usize) -> RResult<Vec<Value>> {
        if args.len() > f.params.len() {
            return Err(ScriptError::runtime(format!("{}: function called with too many inputs", f.name)));
        }
        if nargout > f.outputs.len().max(1) {
            return Err(ScriptError::runtime(format!("{}: function called with too many outputs", f.name)));
        }
        if self.frames.len() >= MAX_DEPTH {
            return Err(ScriptError::runtime("max_recursion_depth exceeded"));
        }
        let mut vars = HashMap::new();
        let nargin = args.len();
        for (p, a) in f.params.iter().zip(args) {
            vars.insert(p.clone(), a);
        }
        vars.insert("nargin".into(), Value::num(nargin as f64));
        vars.insert("nargout".into(), Value::num(nargout as f64));
        self.frames.push(Frame { vars });
        let res = self.exec_block(&f.body);
        let frame = self.frames.pop().unwrap();
        res?;
        let wanted = nargout.max(1).min(f.outputs.len());
        let mut out = vec![];
        for o in &f.outputs[..wanted] {
            match frame.vars.get(o) {
                Some(v) => out.push(v.clone()),
                None if nargout == 0 => break,
                None => return Err(ScriptError::runtime(format!("'{o}' undefined"))),
            }
        }
        Ok(out)
    }

    fn read_line(&mut self) -> RResult<String> {
        let mut line = String::new();
        let n = self.input.read_line(&mut line).map_err(|e| ScriptError::runtime(e.to_string()))?;
        if n == 0 {
            return Err(ScriptError::runtime("input: reading user-input failed!"));
        }
        Ok(line.trim_end_matches(['\n', '\r']).to_string())
    }

    fn ensure_nonempty(args: &[Value], fname: &str) -> RResult<()> {
        if args.is_empty() { Err(ScriptError::runtime(format!("Invalid call to {fname}"))) } else { Ok(()) }
    }

    /// I/O, string and plotting builtins. Returns `None` if `name` is not one of them.
    fn call_builtin(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let none = Ok(Some(vec![]));
        let one = |v: Value| Ok(Some(vec![v]));
        let boolean = |b: bool| Ok(Some(vec![Value::num(b as u8 as f64)]));
        match name {
            "disp" | "display" => {
                Self::ensure_nonempty(args, name)?;
                let text = match &args[0] {
                    Value::Str(s) => format!("{s}\n"),
                    Value::Num(m) => format::disp_matrix(m),
                };
                self.write(&text)?;
                none
            }
            "printf" | "fprintf" | "puts" | "fputs" | "fdisp" => {
                let mut rest = args;
                let mut fid = 1.0;
                if let (Some(Value::Num(m)), true) = (rest.first(), name != "printf" && name != "puts") {
                    if m.len() == 1 && (rest.len() > 1 || name == "fdisp") { fid = m[[0, 0]]; rest = &rest[1..]; }
                }
                Self::ensure_nonempty(rest, name)?;
                let text = match name {
                    "fdisp" => match &rest[0] { Value::Str(s) => format!("{s}\n"), Value::Num(m) => format::disp_matrix(m) },
                    "puts" | "fputs" => rest[0].text()?,
                    _ => match &rest[0] {
                        Value::Str(f) => format::sprintf(f, &fmt_args(&rest[1..])),
                        Value::Num(m) => format::sprintf("%g\n", &format::matrix_args(m)),
                    },
                };
                if fid == 2.0 { eprint!("{text}"); } else { self.write(&text)?; }
                none
            }
            "sprintf" => {
                Self::ensure_nonempty(args, name)?;
                one(Value::Str(format::sprintf(&args[0].text()?, &fmt_args(&args[1..]))))
            }
            "error" => {
                Self::ensure_nonempty(args, name)?;
                let mut a = args;
                let id_like = |s: &str| s.contains(':') && !s.contains(char::is_whitespace);
                if a.len() > 1 && matches!(&a[0], Value::Str(s) if id_like(s)) { a = &a[1..]; }
                Err(ScriptError::runtime(format::sprintf(&a[0].text()?, &fmt_args(&a[1..]))))
            }
            "warning" => {
                if let Some(Value::Str(f)) = args.first() {
                    if matches!(f.as_str(), "off" | "on") { return none; }
                    eprintln!("warning: {}", format::sprintf(f, &fmt_args(&args[1..])));
                }
                none
            }
            "input" => {
                let prompt = text_of(args, 0, name)?;
                self.write(&prompt)?;
                self.out.flush().ok();
                let line = self.read_line()?;
                if matches!(args.get(1), Some(Value::Str(s)) if s == "s") { return one(Value::Str(line)); }
                if line.trim().is_empty() { return one(Value::Num(Matrix::zeros((0, 0)))); }
                let prog = crate::parse(&line)?;
                match prog.first() {
                    Some(Stmt::Expr { expr, .. }) => one(self.eval(expr)?),
                    _ => Err(ScriptError::runtime("input: invalid expression")),
                }
            }
            "exit" | "quit" => {
                self.exit_requested = Some(args.first().map_or(Ok(0), |a| rustmatic::as_scalar(&a.matrix()).map(|v| v as i32))?);
                none
            }
            "type" => {
                let names = args.iter().map(|a| a.text()).collect::<RResult<Vec<_>>>()?;
                if names.is_empty() { return Err(ScriptError::runtime("Invalid call to type")); }
                let text = names.iter().map(|n| self.type_text(n)).collect::<RResult<Vec<_>>>()?.concat();
                if nargout > 0 { return one(Value::Str(text)); }
                self.write(&text)?;
                none
            }
            "tic" => { self.timer = Instant::now(); none }
            "toc" => {
                let secs = self.timer.elapsed().as_secs_f64();
                if nargout > 0 { one(Value::num(secs)) } else { self.write(&format!("Elapsed time is {secs:.4} seconds\n"))?; none }
            }
            "time" | "now" => one(Value::num(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()))),
            "clc" | "more" | "format" | "fflush" | "fclose" | "pause" | "drawnow" | "axis" | "subplot" | "xlim" | "ylim" | "pkg" | "clear" | "close" => none,
            "stdout" => one(Value::num(1.0)),
            "stderr" => one(Value::num(2.0)),
            "gcf" | "gca" => one(Value::num(1.0)),
            "figure" => {
                self.save_pending_figure();
                plot::reset();
                none
            }
            "hold" | "grid" => { self.command(name, &[text_of(args, 0, name).unwrap_or_else(|_| "on".into())])?; none }
            "plot" | "scatter" | "bar" => { self.plot_call(name, args)?; none }
            "title" => { plot::title(&text_of(args, 0, name)?); none }
            "xlabel" => { plot::xlabel(&text_of(args, 0, name)?); none }
            "ylabel" => { plot::ylabel(&text_of(args, 0, name)?); none }
            "legend" => {
                let labels = args.iter().take_while(|a| !matches!(a, Value::Str(s) if s.eq_ignore_ascii_case("location"))).filter_map(|a| a.text().ok()).collect();
                plot::legend(labels);
                none
            }
            "print" | "saveas" => {
                let file = args.iter().rev().find_map(|a| match a { Value::Str(s) if !s.starts_with('-') => Some(s.clone()), _ => None });
                let Some(file) = file else { return Err(ScriptError::runtime(format!("{name}: a filename is required"))) };
                if !file.ends_with(".svg") {
                    return Err(ScriptError::runtime(format!("{name}: only SVG output is supported (use a .svg file name)")));
                }
                plot::save_svg(&file)?;
                none
            }
            "ischar" => boolean(matches!(args.first(), Some(Value::Str(_)))),
            "isnumeric" | "isreal" => boolean(matches!(args.first(), Some(Value::Num(_)))),
            "islogical" | "iscell" | "isstruct" => boolean(false),
            "num2str" => { Self::ensure_nonempty(args, name)?; one(Value::Str(num2str(&args[0], args.get(1))?)) }
            "int2str" => { Self::ensure_nonempty(args, name)?; one(Value::Str(num2str(&Value::Num(args[0].matrix().mapv(f64::round)), None)?)) }
            "mat2str" => { Self::ensure_nonempty(args, name)?; one(Value::Str(mat2str(&args[0].matrix()))) }
            "str2double" | "str2num" => {
                let s = text_of(args, 0, name)?;
                one(Value::num(s.trim().parse::<f64>().unwrap_or(f64::NAN)))
            }
            "strcmp" | "strcmpi" => {
                let (a, b) = (args.first(), args.get(1));
                let eq = match (a, b) {
                    (Some(Value::Str(x)), Some(Value::Str(y))) => if name == "strcmp" { x == y } else { x.to_lowercase() == y.to_lowercase() },
                    _ => false,
                };
                boolean(eq)
            }
            "strcat" => one(Value::Str(args.iter().map(|a| a.text()).collect::<RResult<Vec<_>>>()?.concat())),
            "strrep" => one(Value::Str(text_of(args, 0, name)?.replace(&text_of(args, 1, name)?, &text_of(args, 2, name)?))),
            "strtrim" => one(Value::Str(text_of(args, 0, name)?.trim().to_string())),
            "upper" | "toupper" => one(Value::Str(text_of(args, 0, name)?.to_uppercase())),
            "lower" | "tolower" => one(Value::Str(text_of(args, 0, name)?.to_lowercase())),
            "blanks" => one(Value::Str(" ".repeat(args.first().map_or(0.0, |a| a.matrix()[[0, 0]]) as usize))),
            "repmat" if matches!(args.first(), Some(Value::Str(_))) => {
                let n = rustmatic::as_scalar(&args.get(2).or(args.get(1)).map_or(Matrix::zeros((1, 1)), Value::matrix))?.max(0.0) as usize;
                one(Value::Str(text_of(args, 0, name)?.repeat(n)))
            }
            "char" => one(Value::Str(args.first().map_or(Ok(String::new()), |a| a.text())?)),
            "double" => one(Value::Num(args.first().map_or(Matrix::zeros((0, 0)), Value::matrix))),
            _ => Ok(None),
        }
    }

    fn plot_call(&mut self, name: &str, args: &[Value]) -> RResult<()> {
        let mut i = 0;
        while i < args.len() {
            let Value::Num(first) = &args[i] else { break };
            let (x, y) = match args.get(i + 1) {
                Some(Value::Num(second)) => { i += 2; (first.clone(), second.clone()) }
                _ => {
                    i += 1;
                    let n = if first.nrows() == 1 || first.ncols() == 1 { first.len() } else { first.nrows() };
                    (rustmatic::range(1.0, 1.0, n as f64), first.clone())
                }
            };
            let mut spec = String::new();
            if let Some(Value::Str(s)) = args.get(i) {
                if is_spec(s) { spec = s.clone(); i += 1; }
            }
            while matches!(args.get(i), Some(Value::Str(_))) { i += 2; }
            match name {
                "scatter" => plot::scatter(&x, &y)?,
                "bar" => plot::bar(&x, &y)?,
                _ => plot::plot(&x, &y, &spec)?,
            }
        }
        if i == 0 { return Err(ScriptError::runtime(format!("{name}: invalid arguments"))); }
        Ok(())
    }

    /// Writes the current figure, if it has data, to `figureN.svg` and starts a fresh figure.
    pub fn save_pending_figure(&mut self) -> Option<String> {
        if !plot::has_data() { return None; }
        self.figure_count += 1;
        let path = format!("figure{}.svg", self.figure_count);
        plot::save_svg(&path).ok()?;
        plot::reset();
        Some(path)
    }
}
