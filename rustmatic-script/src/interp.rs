//! Tree-walking interpreter for the supported Octave subset.

use crate::ScriptError;
use crate::ast::*;
use rustmatic::format::{self, FmtArg};
use rustmatic::index::{self, Arg};
use rustmatic::complex::{self as cx, CMatrix};
use rustmatic::decomp;
use rustmatic::{Matrix, builtin, ops, plot};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::rc::Rc;
use std::time::Instant;

#[path = "interp_functional.rs"]
mod functional;
#[path = "interp_cells.rs"]
mod cells;
#[path = "interp_strings.rs"]
mod strings;
#[path = "interp_numeric_ext.rs"]
mod numeric_ext;
#[path = "interp_io.rs"]
mod io_ext;
#[path = "interp_mat.rs"]
mod mat;
#[path = "interp_plot.rs"]
mod plot_ext;
#[path = "interp_sets.rs"]
mod sets;
#[path = "interp_common.rs"]
mod common;
#[path = "interp_linalg_more.rs"]
mod linalg_more;
#[path = "interp_signal_more.rs"]
mod signal_more;
#[path = "interp_array_more.rs"]
mod array_more;
#[path = "interp_numeric_more.rs"]
mod numeric_more;
#[path = "interp_stats.rs"]
mod stats;
#[path = "interp_runtime.rs"]
pub mod runtime;
pub use cells::{CellArray, StructArray};

/// Builtins implemented in this crate rather than in the core `rustmatic::builtin`.
const INTERP_BUILTINS: &[&str] = &[
    "disp", "display", "printf", "fprintf", "puts", "fputs", "fdisp", "sprintf", "error", "warning", "input", "exit", "quit",
    "tic", "toc", "time", "now", "clc", "more", "format", "fflush", "fclose", "pause", "drawnow", "axis",
    "pkg", "clear", "close", "stdout", "stderr", "gcf", "gca", "figure", "subplot", "xlim", "ylim", "hold", "grid", "plot", "scatter", "bar",
    "title", "xlabel", "ylabel", "legend", "print", "saveas", "ischar", "isnumeric", "isreal", "islogical", "iscell",
    "isstruct", "num2str", "int2str", "mat2str", "str2double", "str2num", "strcmp", "strcmpi", "strcat", "strrep", "strtrim",
    "upper", "toupper", "lower", "tolower", "blanks", "repmat", "char", "double", "type", "who", "whos", "exist", "isvarname", "clearvars",
    "strfind", "strncmp", "strncmpi", "startsWith", "endsWith", "isspace", "isdigit", "isalpha", "isletter", "isalnum",
    "islower", "isupper", "isxdigit", "isascii", "iscntrl", "isgraph", "isprint", "ispunct",
    "fft", "ifft", "real", "imag", "conj", "angle", "arg", "complex", "iscomplex", "i", "j", "I", "J",
    "eig", "lu", "qr", "chol", "svd", "rank", "pinv", "null", "orth", "expm", "cond",
];

/// Builtins of the `*_more` modules that never reach core dispatch.
fn more_builtin(name: &str) -> bool {
    [linalg_more::BUILTINS, signal_more::BUILTINS, array_more::BUILTINS, numeric_more::BUILTINS].iter().any(|l| l.contains(&name))
}

pub(crate) fn builtin_names() -> Vec<&'static str> {
    [
        INTERP_BUILTINS, functional::FUNCTIONAL_BUILTINS, strings::STRING_BUILTINS,
        numeric_ext::NUMERIC_EXT_BUILTINS, cells::CELL_BUILTINS, io_ext::IO_BUILTINS,
        io_ext::IO_COMMANDS, plot_ext::PLOT_BUILTINS, sets::SETS_BUILTINS,
        stats::STATS_BUILTINS, common::COMMON_BUILTINS,
        linalg_more::BUILTINS, linalg_more::MIXED, linalg_more::REAL_ONLY,
        signal_more::BUILTINS, signal_more::MIXED, signal_more::REAL_ONLY,
        array_more::BUILTINS, array_more::MIXED, array_more::REAL_ONLY,
        numeric_more::BUILTINS, numeric_more::MIXED, numeric_more::REAL_ONLY,
        rustmatic::plot::FUNCTIONS,
    ].into_iter().flatten().copied().collect()
}

/// True when calling builtin `name` on real matrices may behave differently in the interpreter
/// than in plain `rustmatic::builtin` dispatch (interpreter-level implementations, complex
/// results, decompositions, ...). The numeric transpiler backend only emits calls for which this
/// is false and which core dispatch recognizes.
pub(crate) fn intercepted_builtin(name: &str) -> bool {
    INTERP_BUILTINS.contains(&name)
        || functional::FUNCTIONAL_BUILTINS.contains(&name)
        || strings::STRING_BUILTINS.contains(&name)
        || numeric_ext::NUMERIC_EXT_BUILTINS.contains(&name)
        || cells::CELL_BUILTINS.contains(&name)
        || io_ext::IO_BUILTINS.contains(&name)
        || io_ext::IO_COMMANDS.contains(&name)
        || plot_ext::PLOT_BUILTINS.contains(&name)
        || sets::SETS_BUILTINS.contains(&name)
        || stats::STATS_BUILTINS.contains(&name)
        || common::COMMON_BUILTINS.contains(&name)
        || more_builtin(name)
        || DECOMP.contains(&name)
        || matches!(name, "sqrt" | "log")
}

/// Builtins that act independently on the real and imaginary parts (they are linear in the first argument).
const LINEAR: &[&str] = &[
    "sum", "mean", "cumsum", "reshape", "repmat", "diag", "trace", "circshift", "fliplr", "flipud", "flip", "triu", "tril",
    "fftshift", "ifftshift",
];

/// Builtins whose result depends only on the shape of the first argument.
const SHAPE: &[&str] = &[
    "numel", "length", "rows", "columns", "size", "ndims", "isempty", "isscalar", "isvector", "isrow", "iscolumn", "ismatrix", "issquare",
];

type RResult<T> = Result<T, ScriptError>;

/// A runtime value: a numeric matrix, a complex matrix, a character row vector, a
/// function handle, a cell array or a struct array.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Num(Matrix),
    Cx(CMatrix),
    Str(String),
    Func(Rc<Handle>),
    Cell(CellArray),
    Struct(StructArray),
}

/// The target of a function handle.
#[derive(Debug, Clone, PartialEq)]
pub enum Handle {
    /// `@name`: resolved when called, so user functions shadow builtins as in direct calls.
    Named(String),
    /// `@(params) body`, with the variables it referenced captured at creation time.
    /// `compiled` is set for handles created by transpiled programs: the body then runs as
    /// generated Rust code, while `body` still describes it (for `func2str` and captures).
    Anon { params: Vec<String>, body: Expr, captured: Vec<(String, Value)>, compiled: Option<runtime::AnonCode> },
}

impl Handle {
    /// Octave `func2str` text: `name` for named handles, `@(x) body` for anonymous ones.
    pub fn text(&self) -> String {
        match self {
            Handle::Named(n) => n.clone(),
            Handle::Anon { params, body, .. } => Expr::AnonFn(params.clone(), Box::new(body.clone())).to_source(),
        }
    }
}

impl Value {
    /// Creates a real 1x1 runtime scalar.
    pub fn num(x: f64) -> Value {
        Value::Num(rustmatic::scalar(x))
    }

    /// Wraps a complex result, narrowing it to a real matrix when every imaginary part is zero.
    fn from_complex(c: CMatrix) -> Value {
        if c.is_real() { Value::Num(c.re) } else { Value::Cx(c) }
    }

    fn complex(&self) -> CMatrix {
        match self {
            Value::Cx(c) => c.clone(),
            other => CMatrix::from_real(other.matrix()),
        }
    }

    /// The real part (or the matrix itself for real values).
    fn matrix(&self) -> Matrix {
        match self {
            Value::Num(m) => m.clone(),
            Value::Cx(c) => c.re.clone(),
            // Strings carry no shape; Octave's empty strings are nearly always 0x0.
            Value::Str(s) if s.is_empty() => Matrix::zeros((0, 0)),
            Value::Str(s) => rustmatic::row(s.chars().map(|c| c as u32 as f64).collect()),
            Value::Func(_) => Matrix::zeros((0, 0)),
            Value::Cell(c) => Matrix::zeros((c.rows, c.cols)),
            Value::Struct(s) => Matrix::zeros((s.rows, s.cols)),
        }
    }

    fn text(&self) -> RResult<String> {
        match self {
            Value::Str(s) => Ok(s.clone()),
            Value::Num(m) => Ok(m.iter().map(|&c| char::from_u32(c as u32).unwrap_or('?')).collect()),
            Value::Cx(_) => Err(ScriptError::runtime("complex values cannot be used as text")),
            Value::Func(_) => Err(ScriptError::runtime("function handles cannot be used as text")),
            Value::Cell(_) | Value::Struct(_) => Err(ScriptError::runtime(format!("wrong type argument '{}'", cells::type_desc(self)))),
        }
    }
}

/// Octave display of a handle variable: inline for named handles, blank-line framed for anonymous ones.
fn display_handle(name: &str, h: &Handle) -> String {
    match h {
        Handle::Named(n) => format!("{name} = @{n}\n"),
        anon => format!("{name} =\n\n{}\n\n", anon.text()),
    }
}

/// Display text of a handle: `@name` or the anonymous function source.
fn format_handle(h: &Handle) -> String {
    match h {
        Handle::Named(n) => format!("@{n}"),
        anon => anon.text(),
    }
}

enum Flow {
    Normal,
    Break,
    Continue,
    Return,
}

/// Short single-line description of a value for workspace panes.
fn preview(v: &Value) -> String {
    match v {
        Value::Num(m) if m.len() == 1 => format::display_matrix("", m).trim().trim_start_matches('=').trim().to_string(),
        Value::Num(m) if m.len() <= 6 => {
            let rows: Vec<String> = m.rows().into_iter().map(|r| r.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(" ")).collect();
            format!("[{}]", rows.join("; "))
        }
        Value::Str(s) => format!("'{}'", s.chars().take(20).collect::<String>()),
        Value::Func(h) => format_handle(h),
        other => cells::preview_container(other).unwrap_or_default(),
    }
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
    /// Set by `clc`; front ends reset it after clearing their console.
    pub clear_requested: bool,
    /// Open files, search path and environment overrides (see `interp_io.rs`).
    io: io_ext::IoState,
    /// Transpiled function bodies, keyed by name with the definition they implement.
    compiled: HashMap<String, (Rc<FuncDef>, runtime::BodyCode)>,
    /// Original call arguments for `note_call_args` when a transpiled program evaluates a
    /// call whose arguments were precomputed (see `interp_runtime.rs`).
    note_override: Option<(usize, Vec<Expr>)>,
    /// Ignored outputs (`~`) of the call currently being dispatched, consumed by `call_user`.
    pending_ignored: Option<Vec<bool>>,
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
            clear_requested: false,
            io: io_ext::IoState::default(),
            compiled: HashMap::new(),
            note_override: None,
            pending_ignored: None,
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
            .filter(|(k, _)| !runtime::is_temp(k))
            .map(|(k, val)| {
                let desc = match val {
                    Value::Num(m) => format!("{}x{} double", m.nrows(), m.ncols()),
                    Value::Cx(c) => format!("{}x{} complex", c.dim().0, c.dim().1),
                    Value::Str(s) => format!("1x{} char", s.chars().count()),
                    Value::Func(_) => "1x1 function_handle".to_string(),
                    Value::Cell(c) => format!("{}x{} cell", c.rows, c.cols),
                    Value::Struct(s) => format!("{}x{} struct", s.rows, s.cols),
                };
                (k.clone(), desc)
            })
            .collect();
        v.sort();
        v
    }

    /// Global variables as `(name, short value preview)` pairs, sorted by name.
    pub fn workspace_values(&self) -> Vec<(String, String)> {
        let mut v: Vec<_> = self.frames[0].vars.iter().filter(|(k, _)| !runtime::is_temp(k)).map(|(k, val)| (k.clone(), preview(val))).collect();
        v.sort();
        v
    }

    fn who_text(&self, long: bool) -> String {
        let ws = self.workspace();
        if ws.is_empty() { return String::new(); }
        if !long {
            return format!("Variables visible from the current scope:\n\n{}\n\n", ws.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join("  "));
        }
        let mut out = String::from("Variables visible from the current scope:\n\n  Name        Size        Bytes  Class\n  ====        ====        =====  =====\n");
        for (n, d) in &ws {
            let val = &self.frames[0].vars[n];
            let (size, class) = d.split_once(' ').unwrap_or((d, ""));
            let bytes = cells::byte_size(val);
            out.push_str(&format!("  {n:<10}  {size:<10}  {bytes:>6}  {class}\n"));
        }
        out.push('\n');
        out
    }

    /// `clear` with names removes those variables; without names (or with `all`) everything goes.
    fn clear_vars(&mut self, names: &[String]) {
        if names.is_empty() || names.iter().any(|n| matches!(n.as_str(), "all" | "-all" | "variables" | "-v")) {
            self.vars().clear();
            if names.iter().any(|n| matches!(n.as_str(), "all" | "-all")) { self.functions.clear(); self.func_src.clear(); }
        } else {
            for n in names { self.vars().remove(n); }
        }
    }

    fn exist_code(&self, name: &str) -> f64 {
        if self.lookup(name).is_some() { 1.0 }
        else if self.functions.contains_key(name) { if self.function_from_file(name) { 2.0 } else { 103.0 } }
        else if more_builtin(name) || INTERP_BUILTINS.contains(&name) || functional::FUNCTIONAL_BUILTINS.contains(&name) || strings::STRING_BUILTINS.contains(&name) || numeric_ext::NUMERIC_EXT_BUILTINS.contains(&name) || cells::CELL_BUILTINS.contains(&name) || io_ext::IO_BUILTINS.contains(&name) || plot_ext::PLOT_BUILTINS.contains(&name) || sets::SETS_BUILTINS.contains(&name) || stats::STATS_BUILTINS.contains(&name) || common::COMMON_BUILTINS.contains(&name) || !matches!(builtin::call(name, &[], 0), Ok(None)) { 5.0 }
        else { self.exist_file(name) }
    }

    /// Parses and executes source text in the current interpreter state.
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
        match v {
            Value::Cx(c) => rustmatic::is_true(&c.nonzero()),
            other => rustmatic::is_true(&other.matrix()),
        }
    }

    fn print_var(&mut self, name: &str) -> RResult<()> {
        let text = match self.lookup(name) {
            Some(v) => cells::display_value(name, v),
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
                let ignored: Vec<bool> = targets.iter().map(|t| t.name == "~").collect();
                let vals = self.eval_multi_ignored(value, targets.len(), Some(&ignored))?;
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
                // A loop that never runs leaves the whole empty value in its variable.
                if r.matrix().is_empty() {
                    self.assign(var, r)?;
                    return Ok(Flow::Normal);
                }
                if let Value::Cell(_) | Value::Struct(_) = &r {
                    let cols = r.matrix().ncols();
                    for j in 0..cols {
                        let v = self.index_container(&r, &[Expr::Colon, Expr::Num((j + 1) as f64)])?;
                        self.assign(var, v)?;
                        match self.exec_block(body)? {
                            Flow::Break => break,
                            Flow::Return => return Ok(Flow::Return),
                            _ => {}
                        }
                    }
                    return Ok(Flow::Normal);
                }
                let is_str = matches!(r, Value::Str(_));
                let m = r.matrix();
                let im = if let Value::Cx(c) = &r { Some(c.im.clone()) } else { None };
                for j in 0..m.ncols() {
                    let col = rustmatic::column(&m, j);
                    let v = match &im {
                        Some(im) => Value::from_complex(CMatrix { re: col, im: rustmatic::column(im, j) }),
                        None if is_str => Value::Str(Value::Num(col).text()?),
                        None => Value::Num(col),
                    };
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
                    self.bind_caught_error(var.as_deref(), &e);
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
            (_, Value::Cell(c)) => c.data.iter().any(|l| self.switch_matches(subject, l)),
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Num(a), Value::Num(b)) => a.len() == 1 && b.len() == 1 && a[[0, 0]] == b[[0, 0]],
            _ => false,
        }
    }

    fn command(&mut self, name: &str, args: &[String]) -> RResult<()> {
        let arg = args.first().map(String::as_str).unwrap_or("");
        match name {
            "hold" | "grid" | "axis" | "close" | "which" => {
                let vals: Vec<Value> = args.iter().map(|a| Value::Str(a.clone())).collect();
                self.call(name, vals, 0)?;
            }
            "clear" | "clearvars" => self.clear_vars(args),
            "clc" => self.clear_requested = true,
            "who" => { let t = self.who_text(false); self.write(&t)?; }
            "whos" => { let t = self.who_text(true); self.write(&t)?; }
            "exist" => {
                let code = self.exist_code(arg);
                self.write(&format!("ans = {code}\n"))?;
            }
            "type" => {
                for a in args {
                    let text = self.type_text(a)?;
                    self.write(&text)?;
                }
            }
            n if io_ext::IO_COMMANDS.contains(&n) => {
                let vals: Vec<Value> = args.iter().map(|a| Value::Str(a.clone())).collect();
                self.call(n, vals, 0)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Octave-style description of a name for `type`.
    fn type_text(&self, name: &str) -> RResult<String> {
        if let Some(v) = self.lookup(name) {
            let shown = cells::display_value(name, v);
            return Ok(format!("{name} is a variable\n\n{shown}\n"));
        }
        if let Some(f) = self.functions.get(name) {
            let src = self.func_src.get(name).cloned().unwrap_or_else(|| format!("function {}", f.name));
            return Ok(format!("{name} is the command-line function:\n\n{src}\n\n"));
        }
        if more_builtin(name) || INTERP_BUILTINS.contains(&name) || functional::FUNCTIONAL_BUILTINS.contains(&name) || strings::STRING_BUILTINS.contains(&name) || numeric_ext::NUMERIC_EXT_BUILTINS.contains(&name) || cells::CELL_BUILTINS.contains(&name) || io_ext::IO_BUILTINS.contains(&name) || plot_ext::PLOT_BUILTINS.contains(&name) || sets::SETS_BUILTINS.contains(&name) || stats::STATS_BUILTINS.contains(&name) || common::COMMON_BUILTINS.contains(&name) || !matches!(builtin::call(name, &[], 0), Ok(None)) {
            return Ok(format!("{name} is a built-in function\n"));
        }
        Err(ScriptError::runtime(format!("type: '{name}' undefined")))
    }

    fn assign(&mut self, target: &LValue, value: Value) -> RResult<()> {
        if !target.chain.is_empty() {
            let base = self.lookup(&target.name).cloned();
            let new = self.assign_path(base, &target.chain, value)?;
            self.vars().insert(target.name.clone(), new);
            return Ok(());
        }
        let Some(indices) = &target.indices else {
            self.vars().insert(target.name.clone(), value);
            return Ok(());
        };
        let base = self.lookup(&target.name).cloned();
        let new = if matches!(base, Some(Value::Cell(_) | Value::Struct(_))) || matches!(value, Value::Cell(_) | Value::Struct(_)) {
            self.assign_path(base, &[LIndex::Paren(indices.clone())], value)?
        } else {
            self.assign_numeric(base, indices, value)?
        };
        self.vars().insert(target.name.clone(), new);
        Ok(())
    }

    /// `base(indices) = value` for numeric, complex and character values.
    fn assign_numeric(&mut self, base: Option<Value>, indices: &[Expr], value: Value) -> RResult<Value> {
        let base = base.unwrap_or(Value::Num(Matrix::zeros((0, 0))));
        if matches!(base, Value::Func(_)) || matches!(value, Value::Func(_)) {
            return Err(ScriptError::runtime("operator = undefined for indexed function handle assignment"));
        }
        let base_is_str = matches!(base, Value::Str(_));
        let base_m = base.matrix();
        let idx_vals = self.eval_indices(indices, &base_m)?;
        let args: Vec<Arg> = idx_vals.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
        if matches!(base, Value::Cx(_)) || matches!(value, Value::Cx(_)) {
            let (b, v) = (base.complex(), value.complex());
            let (re, im) = (index::set(&b.re, &args, &v.re)?, index::set(&b.im, &args, &v.im)?);
            return Ok(Value::from_complex(CMatrix { re, im }));
        }
        let result = index::set(&base_m, &args, &value.matrix())?;
        Ok(if base_is_str && matches!(value, Value::Str(_)) { Value::Str(Value::Num(result).text()?) } else { Value::Num(result) })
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

    /// Evaluates one expression and returns its first runtime value.
    pub fn eval(&mut self, e: &Expr) -> RResult<Value> {
        let mut vals = self.eval_multi(e, 1)?;
        if vals.is_empty() {
            return Err(ScriptError::runtime("value on the right hand side of the assignment not defined"));
        }
        Ok(vals.remove(0))
    }

    /// Evaluates an expression that may produce several values (function calls with `nargout > 1`).
    fn eval_multi(&mut self, e: &Expr, nargout: usize) -> RResult<Vec<Value>> {
        self.eval_multi_ignored(e, nargout, None)
    }

    fn eval_multi_ignored(&mut self, e: &Expr, nargout: usize, ignored: Option<&[bool]>) -> RResult<Vec<Value>> {
        match e {
            Expr::Ident(name) => {
                if let Some(v) = self.lookup(name) { return Ok(vec![v.clone()]); }
                self.call_with_ignored(name, vec![], nargout, ignored)
            }
            Expr::Index(base, args) => {
                if let Expr::Ident(name) = &**base {
                    if let Some(v) = self.lookup(name).cloned() {
                        if let Value::Func(h) = v {
                            let vals = self.eval_args(args)?;
                            return self.call_handle_with_ignored(&h, vals, nargout, ignored);
                        }
                        return Ok(vec![self.index_value(&v, args)?]);
                    }
                    let vals = self.eval_args(args)?;
                    self.note_call_args(name, args);
                    return self.call_with_ignored(name, vals, nargout, ignored);
                }
                let v = self.eval(base)?;
                if let Value::Func(h) = v {
                    let vals = self.eval_args(args)?;
                    return self.call_handle_with_ignored(&h, vals, nargout, ignored);
                }
                Ok(vec![self.index_value(&v, args)?])
            }
            Expr::CellIndex(..) | Expr::Field(..) | Expr::DynField(..) => self.eval_access(e),
            _ => Ok(vec![self.eval_single(e)?]),
        }
    }

    fn call_with_ignored(&mut self, name: &str, args: Vec<Value>, nargout: usize, ignored: Option<&[bool]>) -> RResult<Vec<Value>> {
        let previous = std::mem::replace(&mut self.pending_ignored, ignored.map(|v| v.to_vec()));
        let result = self.call(name, args, nargout);
        self.pending_ignored = previous;
        result
    }

    fn call_handle_with_ignored(&mut self, h: &Handle, args: Vec<Value>, nargout: usize, ignored: Option<&[bool]>) -> RResult<Vec<Value>> {
        match h {
            Handle::Named(name) => self.call_with_ignored(name, args, nargout, ignored),
            _ => self.call_handle(h, args, nargout),
        }
    }

    fn eval_args(&mut self, args: &[Expr]) -> RResult<Vec<Value>> {
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            if matches!(a, Expr::Colon) {
                vals.push(Value::Str(":".into()));
            } else {
                vals.extend(self.eval_list(a)?);
            }
        }
        Ok(vals)
    }

    /// Creates an anonymous function value, capturing the current values of the variables
    /// its body references (other than its own parameters).
    fn make_anon(&mut self, params: &[String], body: &Expr) -> Value {
        let mut names = vec![];
        collect_idents(body, &mut names);
        let mut captured = vec![];
        for n in names {
            if params.contains(&n) || captured.iter().any(|(c, _): &(String, Value)| *c == n) { continue; }
            if let Some(v) = self.lookup(&n) { captured.push((n, v.clone())); }
        }
        Value::Func(Rc::new(Handle::Anon { params: params.to_vec(), body: body.clone(), captured, compiled: None }))
    }

    /// Calls a function handle with already-evaluated arguments.
    pub fn call_handle(&mut self, h: &Handle, args: Vec<Value>, nargout: usize) -> RResult<Vec<Value>> {
        match h {
            Handle::Named(name) => self.call(name, args, nargout),
            Handle::Anon { params, body, captured, compiled } => {
                let variadic = params.last().is_some_and(|p| p == "varargin");
                if args.len() > params.len() && !variadic {
                    return Err(ScriptError::runtime("@<anonymous>: function called with too many inputs"));
                }
                if self.frames.len() >= MAX_DEPTH {
                    return Err(ScriptError::runtime("max_recursion_depth exceeded"));
                }
                let mut vars: HashMap<String, Value> = captured.iter().cloned().collect();
                let mut args = args;
                if variadic {
                    let fixed = params.len() - 1;
                    let rest = if args.len() > fixed { args.split_off(fixed) } else { vec![] };
                    vars.insert("varargin".into(), Value::Cell(CellArray::row(rest)));
                }
                for (p, a) in params.iter().zip(args) {
                    if p != "~" { vars.insert(p.clone(), a); }
                }
                self.frames.push(Frame { vars });
                let res = match compiled {
                    Some(code) => (code.0)(self, nargout),
                    None => self.eval_multi(body, nargout),
                };
                self.frames.pop();
                res
            }
        }
    }

    /// Calls a handle expecting one value, as numeric functionals do.
    fn call_handle1(&mut self, h: &Handle, args: Vec<Value>) -> RResult<Value> {
        let mut r = self.call_handle(h, args, 1)?;
        if r.is_empty() {
            return Err(ScriptError::runtime(format!("{}: function returned no value", format_handle(h))));
        }
        Ok(r.remove(0))
    }

    fn index_value(&mut self, v: &Value, args: &[Expr]) -> RResult<Value> {
        if matches!(v, Value::Cell(_) | Value::Struct(_)) {
            return self.index_container(v, args);
        }
        let m = v.matrix();
        let idx = self.eval_indices(args, &m)?;
        let a: Vec<Arg> = idx.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
        if let Value::Cx(c) = v {
            return Ok(Value::from_complex(CMatrix { re: index::get(&c.re, &a)?, im: index::get(&c.im, &a)? }));
        }
        let r = index::get(&m, &a)?;
        Ok(if matches!(v, Value::Str(_)) { Value::Str(Value::Num(r).text()?) } else { Value::Num(r) })
    }

    fn eval_single(&mut self, e: &Expr) -> RResult<Value> {
        Ok(match e {
            Expr::Num(n) => Value::num(*n),
            Expr::Imag(n) => Value::Cx(CMatrix::scalar(0.0, *n)),
            Expr::Str(s) => Value::Str(s.clone()),
            Expr::Colon => Value::Str(":".into()),
            Expr::End => return Err(ScriptError::runtime("'end': nonconformant arguments")),
            Expr::Unary(op, inner) => {
                let v = self.eval(inner)?;
                no_func(&v, "unary operator")?;
                if let Value::Cx(c) = &v {
                    return Ok(match op {
                        UnOp::Neg => Value::Cx(c.neg()),
                        UnOp::Plus => v,
                        UnOp::Not => Value::Num(ops::not(&c.nonzero())),
                    });
                }
                let m = v.matrix();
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
                no_func(&av, &format!("binary operator '{}'", op.symbol()))?;
                no_func(&bv, &format!("binary operator '{}'", op.symbol()))?;
                if let (BinOp::Eq | BinOp::Ne, Value::Str(x), Value::Str(y)) = (op, &av, &bv) {
                    if x.chars().count() != y.chars().count() {
                        return Err(ScriptError::runtime(format!(
                            "nonconformant arguments (op1 is 1x{}, op2 is 1x{})", x.chars().count(), y.chars().count()
                        )));
                    }
                }
                if matches!(av, Value::Cx(_)) || matches!(bv, Value::Cx(_)) || needs_complex(*op, &av.matrix(), &bv.matrix()) {
                    return complex_binary(*op, &av.complex(), &bv.complex());
                }
                Value::Num(binary(*op, &av.matrix(), &bv.matrix())?)
            }
            Expr::Transpose(inner, conj) => match self.eval(inner)? {
                Value::Cx(c) => Value::Cx(if *conj { c.ctranspose() } else { c.transpose() }),
                Value::Func(_) => return Err(ScriptError::runtime("transpose not defined for function handle")),
                v @ (Value::Cell(_) | Value::Struct(_)) => cells::transpose_container(&v).unwrap(),
                s => Value::Num(ops::transpose(&s.matrix())),
            },
            Expr::Range(a, step, b) => {
                let start = rustmatic::as_scalar(&self.eval(a)?.matrix())?;
                let step = match step { Some(s) => rustmatic::as_scalar(&self.eval(s)?.matrix())?, None => 1.0 };
                let stop = rustmatic::as_scalar(&self.eval(b)?.matrix())?;
                Value::Num(rustmatic::range(start, step, stop))
            }
            Expr::Matrix(rows) => self.matrix_literal(rows)?,
            Expr::Cell(rows) => self.cell_literal(rows)?,
            Expr::FuncHandle(name) => Value::Func(Rc::new(Handle::Named(name.clone()))),
            Expr::AnonFn(params, body) => self.make_anon(params, body),
            Expr::Ident(_) | Expr::Index(..) | Expr::Field(..) | Expr::DynField(..) | Expr::CellIndex(..) => unreachable!("handled by eval_multi"),
        })
    }

    fn matrix_literal(&mut self, rows: &[Vec<Expr>]) -> RResult<Value> {
        let mut row_vals: Vec<Vec<Value>> = vec![];
        for r in rows {
            let mut vals = vec![];
            for e in r { vals.extend(self.eval_list(e)?); }
            row_vals.push(vals);
        }
        if row_vals.iter().flatten().any(|v| matches!(v, Value::Cell(_) | Value::Struct(_))) {
            return self.concat_containers(row_vals);
        }
        for v in row_vals.iter().flatten() {
            no_func(v, "concatenation")?;
        }
        let any_str = row_vals.iter().flatten().any(|v| matches!(v, Value::Str(_)));
        if any_str && row_vals.len() <= 1 {
            let parts = row_vals.into_iter().flatten().map(|v| v.text()).collect::<RResult<Vec<_>>>()?;
            return Ok(Value::Str(parts.concat()));
        }
        if row_vals.iter().flatten().any(|v| matches!(v, Value::Cx(_))) {
            let rows_c: Vec<CMatrix> = row_vals
                .iter()
                .map(|r| cx::cat(&r.iter().map(Value::complex).collect::<Vec<_>>(), true))
                .collect::<Result<_, _>>()?;
            return Ok(Value::from_complex(cx::cat(&rows_c, false)?));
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
        Expr::Transpose(a, c) => Expr::Transpose(sub(a), *c),
        Expr::Range(a, s, b) => Expr::Range(sub(a), s.as_ref().map(|s| sub(s)), sub(b)),
        Expr::Index(base, args) if matches!(&**base, Expr::Ident(n) if !is_var(n)) => {
            Expr::Index(sub(base), args.iter().map(|a| substitute_end(a, end, is_var)).collect())
        }
        Expr::Matrix(rows) => Expr::Matrix(rows.iter().map(|r| r.iter().map(|x| substitute_end(x, end, is_var)).collect()).collect()),
        other => other.clone(),
    }
}

fn no_func(v: &Value, what: &str) -> RResult<()> {
    if matches!(v, Value::Func(_) | Value::Cell(_) | Value::Struct(_)) {
        let desc = if matches!(v, Value::Func(_)) { "function handle" } else { functional::class_name(v) };
        return Err(ScriptError::runtime(format!("{what} not implemented for '{desc}' operations")));
    }
    Ok(())
}

/// Collects every identifier referenced by an expression (used for anonymous-function captures).
fn collect_idents(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Ident(n) => out.push(n.clone()),
        Expr::Unary(_, a) | Expr::Transpose(a, _) | Expr::Field(a, _) => collect_idents(a, out),
        Expr::Binary(_, a, b) => { collect_idents(a, out); collect_idents(b, out); }
        Expr::Range(a, s, b) => {
            collect_idents(a, out);
            if let Some(s) = s { collect_idents(s, out); }
            collect_idents(b, out);
        }
        Expr::Index(base, args) | Expr::CellIndex(base, args) => {
            collect_idents(base, out);
            args.iter().for_each(|a| collect_idents(a, out));
        }
        Expr::DynField(base, name) => { collect_idents(base, out); collect_idents(name, out); }
        Expr::Matrix(rows) | Expr::Cell(rows) => rows.iter().flatten().for_each(|a| collect_idents(a, out)),
        Expr::AnonFn(params, body) => {
            let mut inner = vec![];
            collect_idents(body, &mut inner);
            out.extend(inner.into_iter().filter(|n| !params.contains(n)));
        }
        _ => {}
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

/// Real operands that still produce a complex result (negative base with a fractional exponent).
fn needs_complex(op: BinOp, a: &Matrix, b: &Matrix) -> bool {
    let fractional = b.iter().any(|x| x.fract() != 0.0);
    match op {
        BinOp::EPow | BinOp::Pow if a.len() == 1 => a.iter().any(|&x| x < 0.0) && fractional,
        BinOp::Pow => a.nrows() == a.ncols() && b.len() == 1 && fractional,
        _ => false,
    }
}

fn complex_binary(op: BinOp, a: &CMatrix, b: &CMatrix) -> RResult<Value> {
    let real = |m: Matrix| Ok(Value::Num(m));
    let nonzero = |c: &CMatrix| c.nonzero();
    let by_abs = |f: fn(&Matrix, &Matrix) -> rustmatic::Result<Matrix>| f(&a.abs(), &b.abs());
    let scalar_only = |what: &str| ScriptError::runtime(format!("operator {what}: only scalar complex operands are supported"));
    let c = match op {
        BinOp::Add => cx::add(a, b)?,
        BinOp::Sub => cx::sub(a, b)?,
        BinOp::Mul => cx::mul(a, b)?,
        BinOp::EMul => cx::emul(a, b)?,
        BinOp::EDiv => cx::ediv(a, b)?,
        BinOp::Div if b.re.len() == 1 => cx::ediv(a, b)?,
        BinOp::LDiv if a.re.len() == 1 => cx::ediv(b, a)?,
        BinOp::ELDiv => cx::ediv(b, a)?,
        BinOp::EPow => a.epow(b)?,
        BinOp::Pow if a.re.len() == 1 && b.re.len() == 1 => a.epow(b)?,
        BinOp::Div => decomp::rdivide(a, b)?,
        BinOp::LDiv => decomp::solve(a, b)?,
        BinOp::Pow if b.re.len() == 1 && a.dim().0 == a.dim().1 => decomp::mpower(a, (b.re[[0, 0]], b.im[[0, 0]]))?,
        BinOp::Pow => return Err(scalar_only("^")),
        BinOp::Eq => return real(cx::eq(a, b, false)?),
        BinOp::Ne => return real(cx::eq(a, b, true)?),
        BinOp::Lt => return real(by_abs(ops::lt)?),
        BinOp::Le => return real(by_abs(ops::le)?),
        BinOp::Gt => return real(by_abs(ops::gt)?),
        BinOp::Ge => return real(by_abs(ops::ge)?),
        BinOp::And | BinOp::AndAnd => return real(ops::and(&nonzero(a), &nonzero(b))?),
        BinOp::Or | BinOp::OrOr => return real(ops::or(&nonzero(a), &nonzero(b))?),
    };
    Ok(Value::from_complex(c))
}

const DECOMP: &[&str] = &["eig", "lu", "qr", "chol", "svd", "rank", "pinv", "null", "orth", "expm", "cond"];

/// Matrix decompositions and related functions; they accept real and complex arguments alike.
fn call_decomp(name: &str, args: &[Value], nargout: usize, any_cx: bool) -> RResult<Option<Vec<Value>>> {
    if !(DECOMP.contains(&name) || (any_cx && matches!(name, "det" | "inv"))) {
        return Ok(None);
    }
    let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
    let a = args.first().ok_or_else(bad)?.complex();
    let optional = |k: usize| -> RResult<Option<f64>> {
        match args.get(k) {
            Some(Value::Num(m)) => Ok(Some(rustmatic::as_scalar(m)?)),
            Some(_) => Err(bad()),
            None => Ok(None),
        }
    };
    let cx = Value::from_complex;
    let out = match name {
        "det" => vec![cx(decomp::det(&a)?)],
        "inv" => vec![cx(decomp::inv(&a)?)],
        "expm" => vec![cx(decomp::expm(&a)?)],
        "pinv" => vec![cx(decomp::pinv(&a, optional(1)?)?)],
        "null" => vec![cx(decomp::null(&a)?)],
        "orth" => vec![cx(decomp::orth(&a)?)],
        "rank" => vec![Value::num(decomp::rank(&a, optional(1)?)? as f64)],
        "cond" => vec![Value::num(decomp::cond(&a)?)],
        "eig" if nargout <= 1 => vec![cx(decomp::eigenvalues(&a)?)],
        "eig" => {
            let (v, d) = decomp::eig(&a)?;
            vec![cx(v), cx(d)]
        }
        "svd" if nargout <= 1 => vec![Value::Num(decomp::singular_values(&a)?)],
        "svd" => {
            let (u, s, v) = decomp::svd(&a, args.len() > 1)?;
            vec![cx(u), cx(s), cx(v)]
        }
        "lu" => match nargout {
            0 | 1 => vec![cx(decomp::lu_packed(&a))],
            2 => {
                let (l, u, p) = decomp::lu(&a);
                vec![cx(cx_mul(&p.ctranspose(), &l)?), cx(u)]
            }
            _ => {
                let (l, u, p) = decomp::lu(&a);
                vec![cx(l), cx(u), cx(p)]
            }
        },
        "qr" => {
            let (q, r) = decomp::qr(&a, args.len() > 1);
            if nargout <= 1 { vec![cx(r)] } else { vec![cx(q), cx(r)] }
        }
        _ => {
            let (r, p) = decomp::chol(&a)?;
            if p != 0 && nargout < 2 {
                return Err(ScriptError::runtime("chol: input matrix must be positive definite"));
            }
            vec![cx(r), Value::num(p as f64)]
        }
    };
    Ok(Some(out))
}

fn cx_mul(a: &CMatrix, b: &CMatrix) -> RResult<CMatrix> {
    Ok(cx::mul(a, b)?)
}

const MAX_DEPTH: usize = 256;

fn builtin_len(m: &Matrix, fname: &str) -> RResult<usize> {
    let v = rustmatic::as_scalar(m)?;
    if v < 0.0 || v.fract() != 0.0 {
        return Err(ScriptError::runtime(format!("{fname}: N must be a non-negative integer")));
    }
    Ok(v as usize)
}

fn text_of(args: &[Value], i: usize, fname: &str) -> RResult<String> {
    args.get(i).ok_or_else(|| ScriptError::runtime(format!("Invalid call to {fname}")))?.text()
}

fn string_arg<'a>(args: &'a [Value], i: usize, name: &str) -> RResult<&'a str> {
    match args.get(i) {
        Some(Value::Str(s)) => Ok(s),
        _ => Err(ScriptError::runtime(format!("{name}: expected a character row vector"))),
    }
}

fn string_flag(value: &Value, name: &str) -> RResult<bool> {
    if let Value::Num(m) = value {
        let n = rustmatic::as_scalar(m)?;
        if n == 0.0 || n == 1.0 {
            return Ok(n != 0.0);
        }
    }
    Err(ScriptError::runtime(format!("{name}: option must be a scalar 0 or 1")))
}

fn fmt_args(args: &[Value]) -> Vec<FmtArg> {
    args.iter()
        .flat_map(|a| match a {
            Value::Str(s) => vec![FmtArg::Str(s.clone())],
            Value::Num(m) => format::matrix_args(m),
            Value::Cx(c) => format::cmatrix_args(c),
            Value::Func(h) => vec![FmtArg::Str(format_handle(h))],
            Value::Cell(_) | Value::Struct(_) => vec![],
        })
        .collect()
}

fn is_spec(s: &str) -> bool {
    !s.is_empty() && s.len() <= 4 && s.chars().all(|c| "rgbkmcyw-:.o*+x^v<>sdph".contains(c))
}

fn num2str(v: &Value, extra: Option<&Value>) -> RResult<String> {
    match v {
        Value::Str(s) => Ok(s.clone()),
        Value::Num(m) => num2str_real(m, extra),
        Value::Cx(c) if c.re.len() == 1 => {
            let (r, i) = (c.re[[0, 0]], c.im[[0, 0]]);
            let sign = if i.is_sign_negative() { '-' } else { '+' };
            Ok(format!("{}{sign}{}i", num2str_real(&rustmatic::scalar(r), extra)?, num2str_real(&rustmatic::scalar(i.abs()), extra)?))
        }
        Value::Cx(_) => Err(ScriptError::runtime("num2str: only scalar complex values are supported")),
        _ => Err(ScriptError::runtime("num2str: X must be a numeric, logical, or character array")),
    }
}

fn num2str_real(m: &Matrix, extra: Option<&Value>) -> RResult<String> {
    let one = |x: f64| -> String {
        match extra {
            Some(Value::Str(f)) => format::sprintf(f, &[FmtArg::Num(x)]),
            Some(Value::Num(p)) => format::fmt_g(x, p.iter().next().copied().unwrap_or(5.0) as usize, false),
            Some(_) => format::fmt_g(x, 5, false),
            None if x.fract() == 0.0 && x.is_finite() => format!("{}", x as i64),
            None if !x.is_finite() => format::fmt_g(x, 5, false),
            None => {
                let digits = if x == 0.0 { 0 } else { x.abs().log10().floor() as i32 };
                format::fmt_g(x, (digits + 5).clamp(5, 16) as usize, false)
            }
        }
    };
    if m.len() > 1 && !matches!(extra, Some(Value::Str(_))) {
        let prec = match extra { Some(Value::Num(p)) => p.iter().next().map(|&p| p.max(1.0) as usize), _ => None };
        return Ok(common::num2str_matrix(m, prec));
    }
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
    /// Dispatches to the `*_more` modules; `None` continues with the other builtins.
    fn call_more(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        type Call = fn(&mut Interpreter, &str, &[Value], usize) -> RResult<Option<Vec<Value>>>;
        type Names = &'static [&'static str];
        const MODULES: [(Names, Names, Names, Call); 4] = [
            (linalg_more::BUILTINS, linalg_more::MIXED, linalg_more::REAL_ONLY, Interpreter::call_linalg_more),
            (signal_more::BUILTINS, signal_more::MIXED, signal_more::REAL_ONLY, Interpreter::call_signal_more),
            (array_more::BUILTINS, array_more::MIXED, array_more::REAL_ONLY, Interpreter::call_array_more),
            (numeric_more::BUILTINS, numeric_more::MIXED, numeric_more::REAL_ONLY, Interpreter::call_numeric_more),
        ];
        // The third output of `mode` is a cell array, which the core cannot represent.
        if name == "mode" && nargout > 2 {
            return self.call_numeric_more(name, args, nargout);
        }
        let other = args.iter().find(|a| !matches!(a, Value::Num(_)));
        for (always, mixed, real_only, call) in MODULES {
            if let Some(v) = other.filter(|_| real_only.contains(&name)) {
                return Err(ScriptError::runtime(match v {
                    Value::Cx(_) => format!("{name}: complex arguments are not supported"),
                    Value::Str(_) => format!("{name}: string arguments are not supported"),
                    v => format!("{name}: wrong type argument '{}'", cells::type_desc(v)),
                }));
            }
            if always.contains(&name) || (other.is_some() && mixed.contains(&name)) {
                return call(self, name, args, nargout);
            }
        }
        Ok(None)
    }

    fn call(&mut self, name: &str, args: Vec<Value>, nargout: usize) -> RResult<Vec<Value>> {
        let ignored = self.pending_ignored.take();
        if let Some(f) = self.functions.get(name).cloned() {
            return self.call_user(&f, args, nargout, ignored);
        }
        if let Some(r) = self.call_more(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_common(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_io(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_plot(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_sets(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_strings(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_numeric_ext(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_cells(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_functional(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_stats(name, &args, nargout)? {
            return Ok(r);
        }
        if name == "conv" && args.len() == 3 {
            if nargout > 1 { return Err(ScriptError::runtime("Invalid call to conv")); }
            if let (Value::Num(a), Value::Num(b), Value::Str(shape)) = (&args[0], &args[1], &args[2]) {
                return Ok(vec![Value::Num(rustmatic::polynomial_options::conv_shape(a, b, shape)?)]);
            }
            return Err(ScriptError::runtime("conv: expected two real vectors and a shape string"));
        }
        if matches!(name, "polyval" | "polyder" | "polyint" | "conv" | "compan" | "deconv" | "polyvalm" | "polyreduce" | "polyaffine" | "hilb" | "vander" | "rot90" | "toeplitz" | "hankel" | "reallog" | "realsqrt" | "bandwidth" | "isdiag" | "istril" | "istriu" | "isbanded" | "logspace" | "meshgrid" | "ndgrid" | "unique" | "union" | "intersect" | "setdiff" | "setxor" | "ismember" | "cumtrapz" | "cov" | "corr" | "cart2pol" | "pol2cart" | "cart2sph" | "sph2cart" | "sech" | "csch" | "coth" | "acot" | "atand" | "acotd" | "secd" | "cscd" | "cotd" | "atan2d" | "polyarea" | "rectint" | "interp1" | "polyfit" | "sinc" | "unwrap" | "bartlett" | "blackman" | "hamming" | "hanning" | "sortrows" | "vec" | "vech" | "blkdiag" | "mode" | "histc" | "meansq" | "filter" | "detrend" | "resize" | "shift" | "prepad" | "postpad" | "quantile" | "prctile") {
            for arg in &args {
                match arg {
                    Value::Num(_) => {}
                    Value::Cx(_) => return Err(ScriptError::runtime(format!("{name}: complex arguments are not supported"))),
                    Value::Str(_) => return Err(ScriptError::runtime(format!("{name}: string arguments are not supported"))),
                    Value::Func(_) => return Err(ScriptError::runtime(format!("{name}: wrong type argument 'function handle'"))),
                    other => return Err(ScriptError::runtime(format!("{name}: wrong type argument '{}'", cells::type_desc(other)))),
                }
            }
        }
        if let Some(r) = self.call_complex(name, &args, nargout)? {
            return Ok(r);
        }
        if let Some(r) = self.call_builtin(name, &args, nargout)? {
            return Ok(r);
        }
        let mats: Vec<Matrix> = args.iter().map(Value::matrix).collect();
        match builtin::call(name, &mats, nargout)? {
            Some(vals) => Ok(vals.into_iter().map(Value::Num).collect()),
            None => match self.call_from_path(name, args, nargout, ignored)? {
                Some(r) => Ok(r),
                None => Err(ScriptError::runtime(format!("'{name}' undefined"))),
            },
        }
    }

    /// Builtins that produce or consume complex values. Returns `None` when `name` is handled elsewhere.
    fn call_complex(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let any_cx = args.iter().any(|a| matches!(a, Value::Cx(_)));
        let first = args.first();
        let one = |v: Value| Ok(Some(vec![v]));
        let real = |m: Matrix| Ok(Some(vec![Value::Num(m)]));
        let bad = |what: &str| ScriptError::runtime(format!("Invalid call to {what}"));
        if let Some(r) = call_decomp(name, args, nargout, any_cx)? {
            return Ok(Some(r));
        }
        match name {
            "i" | "j" | "I" | "J" if args.is_empty() => return one(Value::Cx(CMatrix::scalar(0.0, 1.0))),
            "fft" | "ifft" => {
                let x = first.ok_or_else(|| bad(name))?.complex();
                let n = match args.get(1) {
                    Some(v) => Some(builtin_len(&v.matrix(), name)?),
                    None => None,
                };
                let r = if name == "fft" { rustmatic::fft::fft(&x, n)? } else { rustmatic::fft::ifft(&x, n)? };
                return one(Value::from_complex(r));
            }
            "complex" => {
                let (a, b) = (args.first().ok_or_else(|| bad(name))?, args.get(1));
                let c = match b {
                    Some(b) => CMatrix::new(a.matrix(), b.matrix())?,
                    None => a.complex(),
                };
                // complex() keeps the complex type even when the imaginary part is zero in Octave; narrowing is the closest we get.
                return one(Value::from_complex(c));
            }
            "real" | "imag" | "conj" | "angle" | "arg" | "iscomplex" => {
                let v = first.ok_or_else(|| bad(name))?;
                let c = v.complex();
                return match name {
                    "real" => real(c.re),
                    "imag" => real(c.im),
                    "conj" => one(Value::from_complex(c.conj())),
                    "iscomplex" => real(ops::from_bool(matches!(v, Value::Cx(_)))),
                    _ => real(c.angle()),
                };
            }
            "isreal" if matches!(first, Some(Value::Cx(_))) => return real(ops::from_bool(false)),
            "isnumeric" if matches!(first, Some(Value::Cx(_))) => return real(ops::from_bool(true)),
            "double" if matches!(first, Some(Value::Cx(_))) => return one(args[0].clone()),
            "norm" if any_cx || matches!(args.get(1), Some(Value::Str(_))) => {
                use rustmatic::decomp::NormType;
                if args.is_empty() || args.len() > 2 {
                    return Err(ScriptError::runtime("Invalid call to norm"));
                }
                let p = match args.get(1) {
                    None => NormType::P(2.0),
                    Some(Value::Str(s)) => match s.to_ascii_lowercase().as_str() {
                        "fro" => NormType::Fro,
                        "inf" => NormType::P(f64::INFINITY),
                        "-inf" => NormType::P(f64::NEG_INFINITY),
                        _ => return Err(ScriptError::runtime(format!("norm: unrecognized option: {s}"))),
                    },
                    Some(v) => NormType::P(rustmatic::as_scalar(&v.matrix())?),
                };
                return one(Value::num(decomp::norm(&args[0].complex(), p)?));
            }
            "abs" if any_cx => return real(args[0].complex().abs()),
            "exp" | "log" | "sqrt" => {
                let Some(v) = first else { return Ok(None) };
                let c = v.complex();
                let negative = matches!(v, Value::Num(m) if (name == "sqrt" && m.iter().any(|&x| x < 0.0)) || (name == "log" && m.iter().any(|&x| x < 0.0)));
                if matches!(v, Value::Cx(_)) || negative {
                    let r = match name {
                        "exp" => c.exp(),
                        "log" => c.log(),
                        _ => c.sqrt(),
                    };
                    return one(Value::from_complex(r));
                }
                return Ok(None);
            }
            _ => {}
        }
        if !matches!(first, Some(Value::Cx(_))) {
            if any_cx && !matches!(name, "plot" | "scatter" | "bar" | "printf" | "fprintf" | "sprintf" | "disp" | "display" | "fdisp" | "num2str" | "int2str" | "mat2str" | "isnumeric" | "isreal" | "ischar" | "islogical" | "iscell" | "isstruct" | "error" | "warning") {
                return Err(ScriptError::runtime(format!("{name}: complex arguments are not supported")));
            }
            return Ok(None);
        }
        let c = args[0].complex();
        if SHAPE.contains(&name) {
            let mut a: Vec<Matrix> = vec![c.re];
            a.extend(args[1..].iter().map(Value::matrix));
            return Ok(builtin::call(name, &a, nargout)?.map(|v| v.into_iter().map(Value::Num).collect()));
        }
        if LINEAR.contains(&name) && args[1..].iter().all(|a| matches!(a, Value::Num(_))) {
            let rest: Vec<Matrix> = args[1..].iter().map(Value::matrix).collect();
            let part = |m: Matrix| -> RResult<Matrix> {
                let mut a = vec![m];
                a.extend(rest.iter().cloned());
                let mut r = builtin::call(name, &a, 1)?.ok_or_else(|| ScriptError::runtime(format!("'{name}' undefined")))?;
                Ok(r.remove(0))
            };
            return one(Value::from_complex(CMatrix { re: part(c.re)?, im: part(c.im)? }));
        }
        if matches!(name, "plot" | "scatter" | "bar" | "printf" | "fprintf" | "sprintf" | "disp" | "display" | "fdisp" | "num2str" | "int2str" | "mat2str" | "isnumeric" | "isreal" | "ischar" | "islogical" | "iscell" | "isstruct" | "error" | "warning" | "double") {
            return Ok(None);
        }
        Err(ScriptError::runtime(format!("{name}: complex arguments are not supported")))
    }

    fn call_user(&mut self, f: &FuncDef, mut args: Vec<Value>, nargout: usize, ignored: Option<Vec<bool>>) -> RResult<Vec<Value>> {
        let variadic_in = f.params.last().is_some_and(|p| p == "varargin");
        let variadic_out = f.outputs.last().is_some_and(|p| p == "varargout");
        if args.len() > f.params.len() && !variadic_in {
            return Err(ScriptError::runtime(format!("{}: function called with too many inputs", f.name)));
        }
        if nargout > f.outputs.len().max(1) && !variadic_out {
            return Err(ScriptError::runtime(format!("{}: function called with too many outputs", f.name)));
        }
        if self.frames.len() >= MAX_DEPTH {
            return Err(ScriptError::runtime("max_recursion_depth exceeded"));
        }
        let mut vars = HashMap::new();
        let nargin = args.len();
        if variadic_in {
            let fixed = f.params.len() - 1;
            let rest = if args.len() > fixed { args.split_off(fixed) } else { vec![] };
            vars.insert("varargin".to_string(), Value::Cell(CellArray::row(rest)));
        }
        for (p, a) in f.params.iter().zip(args) {
            vars.insert(p.clone(), a);
        }
        vars.insert("nargin".into(), Value::num(nargin as f64));
        vars.insert("nargout".into(), Value::num(nargout as f64));
        self.frames.push(Frame { vars });
        common::enter_function(&f.name, nargout, ignored.as_deref());
        let res = match self.compiled_body(f) {
            Some(code) => code(self).map(|_| Flow::Normal),
            None => self.exec_block(&f.body),
        };
        common::leave_function();
        let frame = self.frames.pop().unwrap();
        res?;
        let fixed_outs = if variadic_out { f.outputs.len() - 1 } else { f.outputs.len() };
        let wanted = nargout.max(1).min(fixed_outs);
        let mut out = vec![];
        for o in &f.outputs[..wanted] {
            match frame.vars.get(o) {
                Some(v) => out.push(v.clone()),
                None if nargout == 0 => break,
                None => return Err(ScriptError::runtime(format!("'{o}' undefined"))),
            }
        }
        if variadic_out && out.len() == wanted && nargout.max(1) > wanted {
            match frame.vars.get("varargout") {
                Some(Value::Cell(c)) => {
                    let need = nargout.max(1) - wanted;
                    if c.data.len() < need && nargout > 0 {
                        return Err(ScriptError::runtime(format!("{}: some elements undefined in return list", f.name)));
                    }
                    out.extend(c.data.iter().take(need).cloned());
                }
                Some(_) => return Err(ScriptError::runtime("varargout must be a cell array object")),
                None if nargout <= wanted.max(1) => {}
                None => return Err(ScriptError::runtime("'varargout' undefined")),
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
                    Value::Cx(c) => format::disp_cmatrix(c),
                    Value::Func(h) => format!("{}\n", format_handle(h)),
                    other => cells::disp_container(other).unwrap_or_default(),
                };
                if name == "disp" && nargout > 0 { return Ok(Some(vec![Value::Str(text)])); }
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
                    "fdisp" => match &rest[0] { Value::Str(s) => format!("{s}\n"), Value::Num(m) => format::disp_matrix(m), Value::Cx(c) => format::disp_cmatrix(c), Value::Func(h) => format!("{}\n", format_handle(h)), other => cells::disp_container(other).unwrap_or_default() },
                    "puts" | "fputs" => rest[0].text()?,
                    _ => match &rest[0] {
                        Value::Str(f) => format::sprintf(f, &fmt_args(&rest[1..])),
                        Value::Num(m) => format::sprintf("%g\n", &format::matrix_args(m)),
                        Value::Cx(c) => format::sprintf("%g\n", &format::cmatrix_args(c)),
                        _ => return Err(ScriptError::runtime(format!("{name}: format TEMPLATE must be a string"))),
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
            "clear" | "clearvars" => {
                let names = args.iter().map(|a| a.text()).collect::<RResult<Vec<_>>>()?;
                self.clear_vars(&names);
                none
            }
            "clc" => { self.clear_requested = true; none }
            "who" | "whos" => {
                let text = self.who_text(name == "whos");
                self.write(&text)?;
                none
            }
            "exist" => {
                let n = text_of(args, 0, name)?;
                one(Value::num(self.exist_code(&n)))
            }
            "isvarname" => {
                let n = text_of(args, 0, name)?;
                let ok = n.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_')
                    && n.chars().all(|c| c.is_alphanumeric() || c == '_')
                    && !matches!(n.as_str(), "if" | "else" | "elseif" | "end" | "for" | "while" | "do" | "until" | "switch" | "case" | "otherwise" | "function" | "return" | "break" | "continue" | "try" | "catch");
                one(Value::num(if ok { 1.0 } else { 0.0 }))
            }
            "more" | "format" | "fflush" | "fclose" | "pause" | "drawnow" | "axis" | "pkg" | "close" => none,
            "subplot" => {
                // Accepts subplot(r, c, k) and the compact subplot(rck) form.
                let nums: Vec<f64> = args.iter().map(|a| rustmatic::as_scalar(&a.matrix())).collect::<Result<_, _>>()?;
                let (r, c, k) = match nums[..] {
                    [r, c, k] => (r, c, k),
                    [v] if (111.0..=999.0).contains(&v) => ((v / 100.0).floor(), ((v / 10.0).floor() % 10.0), v % 10.0),
                    _ => return Err(ScriptError::runtime("Invalid call to subplot")),
                };
                plot::subplot(r as usize, c as usize, k as usize)?;
                none
            }
            "xlim" | "ylim" => {
                let m = args.first().map(Value::matrix).filter(|m| m.len() == 2);
                let Some(m) = m else { return Err(ScriptError::runtime(format!("{name}: limits must be a 2-element vector"))) };
                let (lo, hi) = (m.iter().next().copied().unwrap(), m.iter().nth(1).copied().unwrap());
                if name == "xlim" { plot::xlim(lo, hi) } else { plot::ylim(lo, hi) }
                none
            }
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
            "strncmp" | "strncmpi" => {
                if args.len() != 3 || nargout > 1 { return Err(ScriptError::runtime(format!("Invalid call to {name}"))); }
                let a = string_arg(args, 0, name)?;
                let b = string_arg(args, 1, name)?;
                let Value::Num(length) = &args[2] else { return Err(ScriptError::runtime(format!("{name}: N must be numeric"))); };
                let n = builtin_len(length, name)?;
                let a = a.chars().take(n);
                let b = b.chars().take(n);
                boolean(if name == "strncmpi" {
                    a.map(|c| c.to_ascii_lowercase()).eq(b.map(|c| c.to_ascii_lowercase()))
                } else { a.eq(b) })
            }
            "strfind" => {
                if !matches!(args.len(), 2 | 4) || nargout > 1 { return Err(ScriptError::runtime("Invalid call to strfind")); }
                let text: Vec<char> = string_arg(args, 0, name)?.chars().collect();
                let pattern: Vec<char> = string_arg(args, 1, name)?.chars().collect();
                let overlap = if args.len() == 4 {
                    if !string_arg(args, 2, name)?.eq_ignore_ascii_case("overlaps") {
                        return Err(ScriptError::runtime("strfind: only the overlaps option is supported"));
                    }
                    string_flag(&args[3], name)?
                } else { true };
                let mut matches = Vec::new();
                if !pattern.is_empty() && pattern.len() <= text.len() {
                    let mut i = 0;
                    while i <= text.len() - pattern.len() {
                        if text[i..i + pattern.len()] == pattern {
                            matches.push((i + 1) as f64);
                            i += if overlap { 1 } else { pattern.len() };
                        } else { i += 1; }
                    }
                }
                one(Value::Num(rustmatic::row(matches)))
            }
            "startsWith" | "endsWith" => {
                if !matches!(args.len(), 2 | 4) || nargout > 1 { return Err(ScriptError::runtime(format!("Invalid call to {name}"))); }
                let mut text = string_arg(args, 0, name)?.to_owned();
                let mut pattern = string_arg(args, 1, name)?.to_owned();
                if args.len() == 4 {
                    if !string_arg(args, 2, name)?.eq_ignore_ascii_case("IgnoreCase") {
                        return Err(ScriptError::runtime(format!("{name}: only IgnoreCase is supported")));
                    }
                    if string_flag(&args[3], name)? {
                        text.make_ascii_lowercase();
                        pattern.make_ascii_lowercase();
                    }
                }
                boolean(if name == "startsWith" { text.starts_with(&pattern) } else { text.ends_with(&pattern) })
            }
            "isspace" | "isdigit" | "isalpha" | "isletter" | "isalnum" | "islower" | "isupper" |
            "isxdigit" | "isascii" | "iscntrl" | "isgraph" | "isprint" | "ispunct" => {
                if args.len() != 1 || nargout > 1 { return Err(ScriptError::runtime(format!("Invalid call to {name}"))); }
                let text = string_arg(args, 0, name)?;
                let values = text.chars().map(|c| {
                    let yes = match name {
                        "isspace" => matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{000b}' | '\u{000c}'),
                        "isdigit" => c.is_ascii_digit(),
                        "isalpha" | "isletter" => c.is_ascii_alphabetic(),
                        "isalnum" => c.is_ascii_alphanumeric(),
                        "islower" => c.is_ascii_lowercase(),
                        "isupper" => c.is_ascii_uppercase(),
                        "isxdigit" => c.is_ascii_hexdigit(),
                        "isascii" => c.is_ascii(),
                        "iscntrl" => c.is_ascii_control(),
                        "isgraph" => c.is_ascii_graphic(),
                        "isprint" => c.is_ascii_graphic() || c == ' ',
                        _ => c.is_ascii_punctuation(),
                    };
                    u8::from(yes) as f64
                }).collect();
                one(Value::Num(rustmatic::row(values)))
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
        // plot(z) for complex z draws imag(z) against real(z); otherwise only real parts are plotted.
        let mut expanded = Vec::with_capacity(args.len());
        for (k, a) in args.iter().enumerate() {
            match a {
                Value::Cx(c) if (k == 0 || matches!(args[k - 1], Value::Str(_))) && !matches!(args.get(k + 1), Some(Value::Num(_) | Value::Cx(_))) => {
                    expanded.push(Value::Num(c.re.clone()));
                    expanded.push(Value::Num(c.im.clone()));
                }
                Value::Cx(c) => expanded.push(Value::Num(c.re.clone())),
                other => expanded.push(other.clone()),
            }
        }
        let args = &expanded[..];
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
