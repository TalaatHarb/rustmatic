//! Commonly used functions that need interpreter state: `eval`/`evalc`/`evalin`/`assignin`,
//! argument validation (`assert`, `validateattributes`, `narginchk`, `print_usage`,
//! `inputname`), error objects (`error` with identifiers, `rethrow`, `lasterr`, `MException`),
//! `rng` and legacy `rand('seed', x)`, string helpers (`contains`, `newline`, `genvarname`),
//! `mat2cell`/`cellslices`, option parsing for the numeric functions of
//! [`rustmatic::common_extra`] and integer-type helpers (`intmax`, `cast`, `isinteger`).
//!
//! Errors caught by `try ... catch err` bind `err` to an MException-like struct with
//! `message`, `identifier` and `stack` fields (there is no class system, so `class(err)` is
//! `'struct'`).

use super::*;
use rustmatic::common_extra::{self as ce, Center, Endpoints, MovKind, Normalization, Scale};
use std::cell::RefCell;

/// Builtins handled (at least partly) by this module; used by `exist` and `which`-style queries.
pub(super) const COMMON_BUILTINS: &[&str] = &[
    "eval", "evalc", "evalin", "assignin", "assert", "validateattributes", "narginchk", "nargoutchk", "print_usage",
    "inputname", "nthargout", "rethrow", "throw", "lasterr", "lasterror", "MException", "getReport", "error", "rng",
    "rand", "randn", "randi", "genvarname", "ifelse", "merge", "keyboard", "contains", "newline", "mat2cell", "cellslices",
    "fliplr", "flipud", "flip", "besselh", "intmax", "intmin", "cast", "isinteger", "isfloat", "idivide", "movmean", "movsum",
    "movmedian", "movmax", "movmin", "movstd", "movvar", "movprod", "normalize", "rescale", "histcounts", "cstrcat",
    "zeros", "ones", "eye",
];

/// Class names accepted as a trailing class argument by array constructors (`zeros(2, 'int32')`).
const CLASS_NAMES: &[&str] = &["double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "logical"];

/// The rand state at start-up (kept in sync with `rustmatic::builtin`'s initial state).
const DEFAULT_RAND_STATE: u64 = 0x2545_F491_4F6C_DD1D;

#[derive(Default)]
struct CommonState {
    /// `(message, identifier)` of the most recent caught error.
    last_error: (String, String),
    /// Identifier attached by `error(id, ...)`/`rethrow` to the error currently propagating.
    pending_id: Option<(String, String)>,
    /// Active user-function calls: name and the argument expressions' variable names.
    calls: Vec<(String, Vec<String>)>,
    /// Argument names noted at a call site, consumed by the matching `enter_function`.
    pending_args: Option<(String, Vec<String>)>,
    /// Source text of the arguments of the `assert` call being evaluated.
    assert_src: Option<String>,
    /// Seed last passed to `rng`/`rand('seed', x)`.
    seed: f64,
}

thread_local! {
    static STATE: RefCell<CommonState> = RefCell::new(CommonState::default());
}

fn with_state<T>(f: impl FnOnce(&mut CommonState) -> T) -> T {
    STATE.with(|s| f(&mut s.borrow_mut()))
}

/// Records that the user function `name` was entered (called from `call_user`).
pub(super) fn enter_function(name: &str) {
    with_state(|s| {
        let args = match s.pending_args.take() {
            Some((n, a)) if n == name => a,
            _ => vec![],
        };
        s.calls.push((name.to_string(), args));
    });
}

/// Records that the innermost user function returned.
pub(super) fn leave_function() {
    with_state(|s| { s.calls.pop(); });
}

fn rt(msg: impl Into<String>) -> ScriptError {
    ScriptError::runtime(msg)
}

/// Octave's `num2str` layout for non-scalar real matrices: every column uses the same
/// `%Nd` (integer data) or `%N.Pg` format and blank columns common to all rows are trimmed.
/// `prec` is the optional precision argument (`num2str(x, prec)`).
pub(super) fn num2str_matrix(m: &Matrix, prec: Option<usize>) -> String {
    let finite_max = m.iter().filter(|v| v.is_finite()).fold(0.0f64, |a, &v| a.max(v.abs()));
    let digits = if finite_max > 0.0 { finite_max.log10().floor() as i64 } else { 0 };
    let neg = m.iter().any(|&v| v < 0.0) as usize;
    let integers = m.iter().all(|&v| v.is_nan() || v.fract() == 0.0) && !m.iter().all(|v| v.is_nan());
    let cell: Box<dyn Fn(f64) -> String> = match prec {
        Some(p) => Box::new(move |v| format::sprintf(&format!("%{}.{p}g", p + 7 + neg), &[FmtArg::Num(v)])),
        None if integers => {
            let mut w = (digits.max(0) as usize) + 3 + neg;
            if m.iter().any(|v| !v.is_finite()) { w = w.max(5); }
            Box::new(move |v| if v.is_finite() { format!("{:>w$}", v as i64) } else { format!("{:>w$}", format::fmt_g(v, 5, false)) })
        }
        None => {
            let p = (digits + 5).clamp(5, 16) as usize;
            Box::new(move |v| format::sprintf(&format!("%{}.{p}g", p + 7 + neg), &[FmtArg::Num(v)]))
        }
    };
    let rows: Vec<String> = m.rows().into_iter().map(|r| r.iter().map(|&v| cell(v)).collect::<String>().trim_end().to_string()).collect();
    let lead = rows.iter().filter(|r| !r.is_empty()).map(|r| r.len() - r.trim_start().len()).min().unwrap_or(0);
    rows.iter().map(|r| r.get(lead..).unwrap_or("")).collect::<Vec<_>>().join("\n")
}

/// Raises `msg` with identifier `id`; the identifier reaches `catch err` as `err.identifier`.
fn raise(id: &str, msg: String) -> ScriptError {
    with_state(|s| s.pending_id = Some((msg.clone(), id.to_string())));
    rt(msg)
}

/// A conventional identifier for interpreter errors that were raised without one.
fn default_identifier(msg: &str) -> &'static str {
    if msg.contains("undefined") {
        "Octave:undefined-function"
    } else if msg.contains("out of bound") || msg.contains("index (") {
        "Octave:index-out-of-bounds"
    } else if msg.contains("nonconformant") {
        "Octave:nonconformant-args"
    } else {
        ""
    }
}

fn empty_stack() -> Value {
    let fields = ["file", "name", "line", "column"].iter().map(|s| s.to_string()).collect();
    Value::Struct(StructArray { rows: 0, cols: 1, fields, elems: vec![] })
}

/// The MException-like struct used for caught errors and `MException(...)`.
fn exception(id: &str, msg: &str) -> Value {
    Value::Struct(StructArray::from_fields(vec![
        ("message".into(), Value::Str(msg.to_string())),
        ("identifier".into(), Value::Str(id.to_string())),
        ("stack".into(), empty_stack()),
    ]))
}

fn str_field(s: &StructArray, name: &str) -> String {
    match s.get(0, name) {
        Some(Value::Str(t)) => t.clone(),
        _ => String::new(),
    }
}

fn bool_value(b: bool) -> Value {
    Value::num(b as u8 as f64)
}

fn text_list(v: &Value, fname: &str) -> RResult<Vec<String>> {
    match v {
        Value::Str(s) => Ok(vec![s.clone()]),
        Value::Cell(c) => c.data.iter().map(|x| match x {
            Value::Str(s) => Ok(s.clone()),
            _ => Err(rt(format!("{fname}: expected a string or a cell array of strings"))),
        }).collect(),
        _ => Err(rt(format!("{fname}: expected a string or a cell array of strings"))),
    }
}

fn scalar_of(v: &Value, fname: &str) -> RResult<f64> {
    match v {
        Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]]),
        _ => Err(rt(format!("{fname}: expected a numeric scalar"))),
    }
}

fn is_identifier(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

const KEYWORDS: &[&str] = &[
    "if", "else", "elseif", "end", "endif", "for", "endfor", "parfor", "while", "endwhile", "do", "until", "switch", "case",
    "otherwise", "endswitch", "function", "endfunction", "return", "break", "continue", "try", "catch", "end_try_catch",
    "unwind_protect", "unwind_protect_cleanup", "end_unwind_protect", "global", "persistent",
];

/// Short `%g`-style number text used in assertion reports.
fn g(x: f64) -> String {
    format::sprintf("%g", &[FmtArg::Num(x)])
}

impl Interpreter {
    /// Notes the variable names of a call's argument expressions (for `inputname`) and the
    /// source of `assert` arguments (for its failure message). Called before `call`.
    pub(super) fn note_call_args(&mut self, name: &str, args: &[Expr]) {
        if name == "assert" {
            let src = args.iter().map(Expr::to_source).collect::<Vec<_>>().join(",");
            with_state(|s| s.assert_src = Some(src));
        } else if self.functions.contains_key(name) {
            let names = args.iter().map(|a| if let Expr::Ident(n) = a { n.clone() } else { String::new() }).collect();
            with_state(|s| s.pending_args = Some((name.to_string(), names)));
        }
    }

    /// Binds the error caught by `try ... catch var` and records it for `lasterr`.
    pub(super) fn bind_caught_error(&mut self, var: Option<&str>, e: &ScriptError) {
        let id = with_state(|s| {
            let id = match s.pending_id.take() {
                Some((m, id)) if m == e.message => id,
                _ => default_identifier(&e.message).to_string(),
            };
            s.last_error = (e.message.clone(), id.clone());
            id
        });
        if let Some(v) = var {
            self.vars().insert(v.to_string(), exception(&id, &e.message));
        }
    }

    /// Frame index addressed by an `evalin`/`assignin` context string.
    fn context_frame(&self, ctx: &Value, fname: &str) -> RResult<usize> {
        match ctx {
            Value::Str(s) if s == "base" => Ok(0),
            Value::Str(s) if s == "caller" => Ok(self.frames.len().saturating_sub(2)),
            _ => Err(rt(format!("{fname}: CONTEXT must be \"caller\" or \"base\""))),
        }
    }

    /// Parses and runs `code` in the current frame. With `nargout > 0` the code must be a
    /// single expression whose values are returned.
    fn eval_string(&mut self, code: &str, nargout: usize) -> RResult<Vec<Value>> {
        let program = crate::parse(code)?;
        if nargout > 0 {
            return match program.as_slice() {
                [Stmt::Expr { expr, .. }] => self.eval_multi(expr, nargout),
                _ => Err(rt("eval: invalid use of statement list")),
            };
        }
        for s in &program {
            if let Stmt::Function(f) = s { self.functions.insert(f.name.clone(), Rc::new(f.clone())); }
        }
        self.exec_block(&program)?;
        Ok(vec![])
    }

    /// `eval(try)` / `eval(try, catch)`, optionally inside another frame.
    fn eval_with_catch(&mut self, args: &[Value], nargout: usize, fname: &str) -> RResult<Vec<Value>> {
        let code = match args.first() {
            Some(Value::Str(s)) => s.clone(),
            _ => return Err(rt(format!("{fname}: TRY must be a string"))),
        };
        match self.eval_string(&code, nargout) {
            Ok(v) => Ok(v),
            Err(e) => match args.get(1) {
                Some(Value::Str(catch)) => {
                    self.bind_caught_error(None, &e);
                    self.eval_string(catch, nargout)
                }
                Some(_) => Err(rt(format!("{fname}: CATCH must be a string"))),
                None => Err(e),
            },
        }
    }

    /// Runs `f` with only the frames up to `target` visible (for `evalin`).
    fn in_frame<T>(&mut self, target: usize, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = self.frames.split_off(target + 1);
        let r = f(self);
        self.frames.extend(saved);
        r
    }

    /// Returns `Ok(None)` when `name` (or this argument form) is not handled here, so the
    /// remaining dispatch chain runs.
    pub(super) fn call_common(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if let Some(r) = self.option_forms(name, args, nargout)? {
            return Ok(Some(r));
        }
        if !COMMON_BUILTINS.contains(&name) && !ce_numeric(name) {
            return Ok(None);
        }
        let one = |v: Value| Ok(Some(vec![v]));
        let none = Ok(Some(vec![]));
        match name {
            "eval" => {
                if args.is_empty() || args.len() > 2 { return Err(rt("Invalid call to eval")); }
                Ok(Some(self.eval_with_catch(args, nargout, name)?))
            }
            "evalc" => {
                if args.is_empty() || args.len() > 2 { return Err(rt("Invalid call to evalc")); }
                let buf = crate::SharedBuffer::new();
                let saved = std::mem::replace(&mut self.out, Box::new(buf.clone()));
                let r = self.eval_with_catch(args, 0, name);
                self.out = saved;
                r?;
                one(Value::Str(buf.take()))
            }
            "evalin" => {
                if !(2..=3).contains(&args.len()) { return Err(rt("Invalid call to evalin")); }
                let target = self.context_frame(&args[0], name)?;
                let rest = args[1..].to_vec();
                Ok(Some(self.in_frame(target, |it| it.eval_with_catch(&rest, nargout, "evalin"))?))
            }
            "assignin" => {
                let [ctx, var, value] = args else { return Err(rt("Invalid call to assignin")) };
                let target = self.context_frame(ctx, name)?;
                let var = match var { Value::Str(s) if is_identifier(s) => s.clone(), _ => return Err(rt("assignin: invalid variable name in argument VARNAME")) };
                self.frames[target].vars.insert(var, value.clone());
                none
            }
            "assert" => { self.assert(args)?; none }
            "validateattributes" => { validate_attributes(args)?; none }
            "narginchk" | "nargoutchk" => {
                let [lo, hi] = args else { return Err(rt(format!("Invalid call to {name}"))) };
                let (lo, hi) = (scalar_of(lo, name)?, scalar_of(hi, name)?);
                let var = if name == "narginchk" { "nargin" } else { "nargout" };
                let n = match self.lookup(var) {
                    Some(v) => scalar_of(v, name)?,
                    None => return Err(rt(format!("{name}: only valid inside functions"))),
                };
                let what = if name == "narginchk" { "input" } else { "output" };
                if n < lo { return Err(raise("Octave:invalid-fun-call", format!("{name}: not enough {what} arguments"))); }
                if n > hi { return Err(raise("Octave:invalid-fun-call", format!("{name}: too many {what} arguments"))); }
                none
            }
            "print_usage" => {
                let f = with_state(|s| s.calls.last().map(|c| c.0.clone()));
                match f {
                    Some(f) => Err(raise("Octave:invalid-fun-call", format!("Invalid call to {f}"))),
                    None => Err(rt("print_usage: only valid inside functions")),
                }
            }
            "inputname" => {
                let n = scalar_of(args.first().ok_or_else(|| rt("Invalid call to inputname"))?, name)?;
                let names = with_state(|s| s.calls.last().map(|c| c.1.clone()));
                let Some(names) = names else { return Err(rt("inputname: must be used inside a function")) };
                if n < 1.0 || n.fract() != 0.0 { return Err(rt("inputname: N must be a positive integer")); }
                if n as usize > names.len() { return Err(rt("inputname: N is out of range for number of function inputs")); }
                one(Value::Str(names[n as usize - 1].clone()))
            }
            "nthargout" => {
                if args.len() < 2 { return Err(rt("Invalid call to nthargout")); }
                let n = args[0].matrix();
                let (total, f, rest) = match (&args[1], args.get(2)) {
                    (Value::Num(t), Some(f @ (Value::Func(_) | Value::Str(_)))) if t.len() == 1 => (Some(t[[0, 0]] as usize), f, &args[3..]),
                    (f, _) => (None, f, &args[2..]),
                };
                let idx: Vec<usize> = n.iter().map(|&k| if k >= 1.0 && k.fract() == 0.0 { Ok(k as usize) } else { Err(rt("nthargout: N must be a positive integer")) }).collect::<RResult<_>>()?;
                let want = total.unwrap_or_else(|| idx.iter().copied().max().unwrap_or(1));
                let h = self.handle_arg(f, name)?;
                let outs = self.call_handle(&h, rest.to_vec(), want)?;
                let pick = |k: usize| outs.get(k - 1).cloned().ok_or_else(|| rt(format!("nthargout: output {k} undefined")));
                if idx.len() == 1 { one(pick(idx[0])?) } else { one(Value::Cell(CellArray::row(idx.iter().map(|&k| pick(k)).collect::<RResult<_>>()?))) }
            }
            "error" => match args.first() {
                Some(Value::Struct(s)) if s.elems.len() == 1 => {
                    let msg = str_field(s, "message");
                    if msg.is_empty() { return none; }
                    Err(raise(&str_field(s, "identifier"), msg))
                }
                Some(Value::Str(first)) if args.len() > 1 && first.contains(':') && !first.contains(char::is_whitespace) && !first.ends_with(':') => {
                    let msg = format::sprintf(&args[1].text()?, &fmt_args(&args[2..]));
                    Err(raise(first, msg))
                }
                _ => Ok(None),
            },
            "rethrow" | "throw" => match args {
                [Value::Struct(s)] if s.elems.len() == 1 && s.index_of("message").is_some() => {
                    Err(raise(&str_field(s, "identifier"), str_field(s, "message")))
                }
                _ => Err(rt(format!("{name}: ERR must be a struct with a message field"))),
            },
            "lasterr" => one(Value::Str(with_state(|s| s.last_error.0.clone()))),
            "lasterror" => {
                if matches!(args.first(), Some(Value::Str(s)) if s == "reset") { with_state(|s| s.last_error = Default::default()); }
                let (m, id) = with_state(|s| s.last_error.clone());
                one(exception(&id, &m))
            }
            "MException" => {
                if args.len() < 2 { return Err(rt("Invalid call to MException")); }
                let id = args[0].text()?;
                let msg = format::sprintf(&args[1].text()?, &fmt_args(&args[2..]));
                one(exception(&id, &msg))
            }
            "getReport" => match args.first() {
                Some(Value::Struct(s)) if s.elems.len() == 1 => one(Value::Str(format!("error: {}", str_field(s, "message")))),
                _ => Err(rt("getReport: argument must be an MException struct")),
            },
            "rng" => self.rng(args, nargout),
            "rand" | "randn" | "randi" if matches!(args.first(), Some(Value::Str(s)) if matches!(s.as_str(), "seed" | "state" | "twister")) => {
                legacy_seed(name, args)
            }
            "rand" | "randn" | "randi" | "zeros" | "ones" | "eye" => {
                // A trailing class name (`zeros(2, 'int32')`, `rand(3, 'double')`) only selects the type.
                match args.last() {
                    Some(Value::Str(s)) if CLASS_NAMES.contains(&s.as_str()) && args.len() > usize::from(name == "randi") => {
                        let rest = args[..args.len() - 1].to_vec();
                        Ok(Some(self.call(name, rest, nargout)?))
                    }
                    _ => Ok(None),
                }
            }
            "genvarname" => genvarname(args),
            "ifelse" | "merge" => {
                let [mask, t, f] = args else { return Err(rt(format!("Invalid call to {name}"))) };
                let m = mask.matrix();
                if m.len() == 1 { return one(if m[[0, 0]] != 0.0 { t.clone() } else { f.clone() }); }
                let (tm, fm) = (t.matrix(), f.matrix());
                let pick = |src: &Matrix, i: usize, j: usize| if src.len() == 1 { Ok(src[[0, 0]]) } else if src.dim() == m.dim() { Ok(src[[i, j]]) } else { Err(rt(format!("{name}: MASK, TVAL and FVAL must have matching sizes"))) };
                let mut out = Matrix::zeros(m.dim());
                for ((i, j), &c) in m.indexed_iter() { out[[i, j]] = if c != 0.0 { pick(&tm, i, j)? } else { pick(&fm, i, j)? }; }
                one(Value::Num(out))
            }
            "keyboard" => {
                eprintln!("keyboard: interactive debugging is not supported; continuing");
                none
            }
            "contains" => contains(args),
            "newline" => {
                if !args.is_empty() { return Err(rt("Invalid call to newline")); }
                one(Value::Str("\n".into()))
            }
            "cstrcat" => {
                let parts = args.iter().map(|a| match a { Value::Str(s) => Ok(s.clone()), _ => Err(rt("cstrcat: arguments must be character strings")) }).collect::<RResult<Vec<_>>>()?;
                one(Value::Str(parts.concat()))
            }
            "mat2cell" => mat2cell(args),
            "cellslices" => cellslices(args),
            "fliplr" | "flipud" | "flip" => match args {
                [Value::Str(s), rest @ ..] if rest.len() <= 1 => {
                    let dim = match rest.first() { Some(d) => scalar_of(d, name)?, None => 2.0 };
                    let reverse = name == "fliplr" || (name == "flip" && dim == 2.0);
                    one(Value::Str(if reverse { s.chars().rev().collect() } else { s.clone() }))
                }
                _ => Ok(None),
            },
            "besselh" => besselh(args, nargout),
            "intmax" | "intmin" => match args {
                [] => Ok(None),
                [Value::Str(s)] => match ce::int_range(s) {
                    Some((lo, hi)) => one(Value::num(if name == "intmax" { hi } else { lo })),
                    None => Err(rt(format!("{name}: invalid class name '{s}'"))),
                },
                _ => Err(rt(format!("{name}: argument must be a string or integer variable"))),
            },
            "cast" => {
                let [x, Value::Str(class)] = args else { return Err(rt("Invalid call to cast")) };
                if matches!(x, Value::Cell(_) | Value::Struct(_) | Value::Func(_)) { return Err(rt("cast: type conversion from non-numeric values is not supported")); }
                let m = x.matrix();
                one(match class.as_str() {
                    "double" => if matches!(x, Value::Str(_)) { Value::Num(m) } else { x.clone() },
                    "single" => Value::Num(m.mapv(|v| v as f32 as f64)),
                    "logical" => Value::Num(m.mapv(|v| (v != 0.0) as u8 as f64)),
                    "char" => Value::Str(Value::Num(m).text()?),
                    c => match ce::int_range(c) {
                        Some((lo, hi)) => Value::Num(ce::to_integer(&m, lo, hi)),
                        None => return Err(rt(format!("cast: TYPE '{c}' is not a built-in type"))),
                    },
                })
            }
            // There are no integer types: every number is a double.
            "isinteger" => { if args.len() != 1 { return Err(rt("Invalid call to isinteger")); } one(bool_value(false)) }
            "isfloat" => { if args.len() != 1 { return Err(rt("Invalid call to isfloat")); } one(bool_value(matches!(args[0], Value::Num(_) | Value::Cx(_)))) }
            "idivide" => match args {
                [a, b, Value::Str(op)] => one(Value::Num(ce::idivide(&a.matrix(), &b.matrix(), op)?)),
                _ => Ok(None),
            },
            "movmean" | "movsum" | "movmedian" | "movmax" | "movmin" | "movstd" | "movvar" | "movprod" => self.moving(name, args),
            "normalize" => normalize(args),
            "rescale" => rescale(args),
            "histcounts" => histcounts(args, nargout),
            _ => Ok(None),
        }
    }

    /// String-option forms of common core builtins: `sum(x, 'all')`, `max(x, [], 'all')`,
    /// `sort(x, [dim,] 'descend')`, `find(x, n, 'last')`, `round(x, n, 'significant')`.
    fn option_forms(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if matches!(name, "max" | "min") && args.iter().any(|a| matches!(a, Value::Cx(_))) {
            return self.complex_extreme(name == "max", args, nargout).map(Some);
        }
        let Some(Value::Num(x)) = args.first() else { return Ok(None) };
        if let ("mat2str", [_, Value::Num(n)]) = (name, args) {
            let digits = scalar_of(&Value::Num(n.clone()), name)?;
            if digits < 1.0 || digits.fract() != 0.0 { return Err(rt("mat2str: N must be a positive integer")); }
            let cell = |v: f64| format::fmt_g(v, digits as usize, false);
            let text = if x.len() == 1 { cell(x[[0, 0]]) } else {
                let rows: Vec<String> = x.rows().into_iter().map(|r| r.iter().map(|&v| cell(v)).collect::<Vec<_>>().join(" ")).collect();
                format!("[{}]", rows.join(";"))
            };
            return Ok(Some(vec![Value::Str(text)]));
        }
        if !args[1..].iter().any(|a| matches!(a, Value::Str(_))) { return Ok(None); }
        let is = |a: &Value, s: &str| matches!(a, Value::Str(t) if t.eq_ignore_ascii_case(s));
        let nums = |r: Vec<Matrix>| Ok(Some(r.into_iter().map(Value::Num).collect()));
        match name {
            "sum" | "prod" | "mean" | "median" | "max" | "min" | "any" | "all" | "std" | "var" | "mode" | "range"
                if args[1..].iter().any(|a| is(a, "all")) =>
            {
                let mut rest: Vec<Value> = vec![Value::Num(rustmatic::reduce::flatten(x))];
                rest.extend(args[1..].iter().filter(|a| !is(a, "all")).cloned());
                Ok(Some(self.call(name, rest, nargout)?))
            }
            "sort" => {
                let (mut dim, mut desc) = (rustmatic::reduce::default_dim(x), false);
                for a in &args[1..] {
                    match a {
                        Value::Str(s) => match s.to_ascii_lowercase().as_str() {
                            "ascend" => desc = false,
                            "descend" => desc = true,
                            _ => return Err(rt("sort: MODE must be either \"ascend\" or \"descend\"")),
                        },
                        d => dim = scalar_of(d, name)? as usize,
                    }
                }
                let (v, i) = rustmatic::common_extra::sort_dim(x, dim, desc);
                nums(if nargout >= 2 { vec![v, i] } else { vec![v] })
            }
            "find" => {
                let [_, n, dir] = args else { return Err(rt("Invalid call to find")) };
                let last = if is(dir, "last") { true } else if is(dir, "first") { false } else {
                    return Err(rt("find: DIRECTION must be \"first\" or \"last\""));
                };
                let n = scalar_of(n, name)?;
                if n < 1.0 || n.fract() != 0.0 { return Err(rt("find: N must be an integer greater than zero")); }
                nums(rustmatic::common_extra::find_n(x, Some(n as usize), last, nargout))
            }
            "round" => {
                let [_, n, kind] = args else { return Err(rt("Invalid call to round")) };
                let n = scalar_of(n, name)?;
                if is(kind, "decimals") { return nums(vec![rustmatic::common_extra::round_digits(x, n)]); }
                if !is(kind, "significant") { return Err(rt("round: TYPE must be 'decimals' or 'significant'")); }
                if n < 1.0 || n.fract() != 0.0 { return Err(rt("round: N must be a positive integer for 'significant'")); }
                nums(vec![x.mapv(|v| {
                    if v == 0.0 || !v.is_finite() { return v; }
                    let d = n - v.abs().log10().floor() - 1.0;
                    rustmatic::common_extra::round_digits(&rustmatic::scalar(v), d)[[0, 0]]
                })])
            }
            "interp1" => {
                let mut data: Vec<Matrix> = vec![];
                let (mut method, mut extrap, mut extrap_flag, mut seen_str) = ("linear".to_string(), None, false, false);
                for a in args {
                    match a {
                        Value::Str(s) if s.eq_ignore_ascii_case("extrap") => { extrap_flag = true; seen_str = true; }
                        Value::Str(s) => { method = s.trim_start_matches('*').to_ascii_lowercase(); seen_str = true; }
                        v if seen_str => extrap = Some(scalar_of(v, name)?),
                        v => data.push(v.matrix()),
                    }
                }
                let (x, y, xi) = match data.as_slice() {
                    [x, y, xi] => (x.clone(), y.clone(), xi.clone()),
                    [y, xi] => {
                        let n = if y.nrows() == 1 || y.ncols() == 1 { y.len() } else { y.nrows() };
                        (rustmatic::row((1..=n).map(|v| v as f64).collect()), y.clone(), xi.clone())
                    }
                    _ => return Err(rt("Invalid call to interp1")),
                };
                let r = if extrap_flag {
                    rustmatic::poly_interp::interp1_method_extrap(&x, &y, &xi, &method)
                } else {
                    rustmatic::poly_interp::interp1_method(&x, &y, &xi, &method, extrap)
                };
                nums(vec![r.map_err(|e| rt(e.to_string()))?])
            }
            _ => Ok(None),
        }
    }

    /// `max`/`min` of complex values: elements are ordered by magnitude, then by phase angle.
    fn complex_extreme(&mut self, is_max: bool, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let key = |re: f64, im: f64| (re.hypot(im), im.atan2(re));
        let better = |a: (f64, f64), b: (f64, f64)| if is_max { a > b } else { a < b };
        let name = if is_max { "max" } else { "min" };
        match args {
            [a, b] => {
                let (a, b) = (a.complex(), b.complex());
                let (ar, ac) = a.dim();
                let (br, bc) = b.dim();
                let (r, c) = if ar * ac == 1 { (br, bc) } else { (ar, ac) };
                if !(ar * ac == 1 || br * bc == 1 || (ar, ac) == (br, bc)) {
                    return Err(rt(format!("{name}: nonconformant arguments ({ar}x{ac} vs {br}x{bc})")));
                }
                let at = |m: &CMatrix, i: usize, j: usize| if m.dim() == (1, 1) { (m.re[[0, 0]], m.im[[0, 0]]) } else { (m.re[[i, j]], m.im[[i, j]]) };
                let (mut re, mut im) = (Matrix::zeros((r, c)), Matrix::zeros((r, c)));
                for i in 0..r {
                    for j in 0..c {
                        let (x, y) = (at(&a, i, j), at(&b, i, j));
                        let pick = if better(key(y.0, y.1), key(x.0, x.1)) { y } else { x };
                        re[[i, j]] = pick.0;
                        im[[i, j]] = pick.1;
                    }
                }
                Ok(vec![Value::from_complex(CMatrix { re, im })])
            }
            [a] | [a, _, _] => {
                if let [_, empty, _] = args {
                    if !empty.matrix().is_empty() { return Err(rt(format!("{name}: second argument is ignored"))); }
                }
                let a = a.complex();
                let dim = match args.get(2) { Some(d) => scalar_of(d, name)? as usize, None => rustmatic::reduce::default_dim(&a.re) };
                let (r, c) = a.dim();
                let (outer, inner) = if dim == 1 { (c, r) } else { (r, c) };
                let shape = if dim == 1 { (1, c) } else { (r, 1) };
                let (mut re, mut im, mut idx) = (Matrix::zeros(shape), Matrix::zeros(shape), Matrix::zeros(shape));
                for o in 0..outer {
                    let at = |k: usize| if dim == 1 { (k, o) } else { (o, k) };
                    let mut best: Option<(usize, (f64, f64))> = None;
                    for k in 0..inner {
                        let p = at(k);
                        let (x, y) = (a.re[p], a.im[p]);
                        if x.is_nan() || y.is_nan() { continue; }
                        if best.is_none_or(|(_, b)| better(key(x, y), b)) { best = Some((k, key(x, y))); }
                    }
                    let k = best.map_or(0, |b| b.0);
                    let dst = if dim == 1 { (0, o) } else { (o, 0) };
                    if inner == 0 { continue; }
                    re[dst] = a.re[at(k)];
                    im[dst] = a.im[at(k)];
                    idx[dst] = (k + 1) as f64;
                }
                let v = Value::from_complex(CMatrix { re, im });
                Ok(if nargout >= 2 { vec![v, Value::Num(idx)] } else { vec![v] })
            }
            _ => Err(rt(format!("Invalid call to {name}"))),
        }
    }

    fn assert(&mut self, args: &[Value]) -> RResult<()> {
        let src = with_state(|s| s.assert_src.take()).unwrap_or_default();
        let header = format!("ASSERT errors for:  assert ({src})\n\n  Location  |  Observed  |  Expected  |  Reason\n");
        match args {
            [] => Err(rt("Invalid call to assert")),
            [cond] | [cond, Value::Str(_), ..] if args.len() == 1 || !matches!(cond, Value::Str(_)) => {
                let ok = matches!(cond, Value::Num(_) | Value::Cx(_)) && self.truthy(cond);
                if ok { return Ok(()); }
                if args.len() > 1 {
                    let msg = format::sprintf(&args[1].text()?, &fmt_args(&args[2..]));
                    return Err(rt(msg));
                }
                Err(rt(format!("assert ({src}) failed")))
            }
            [observed, expected, rest @ ..] => {
                let tol = match rest.first() { Some(t) => t.matrix(), None => rustmatic::scalar(0.0) };
                match assert_compare(observed, expected, &tol)? {
                    None => Ok(()),
                    Some(rows) => Err(rt(format!("{header}{rows}"))),
                }
            }
            [_] => unreachable!("single-argument assert is handled above"),
        }
    }

    fn rng(&mut self, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let current = || {
            let state = rustmatic::builtin::rand_state();
            let seed = with_state(|s| s.seed);
            Value::Struct(StructArray::from_fields(vec![
                ("Type".into(), Value::Str("twister".into())),
                ("Seed".into(), Value::num(seed)),
                ("State".into(), Value::Num(rustmatic::col(vec![(state >> 32) as f64, (state & 0xFFFF_FFFF) as f64]))),
            ]))
        };
        let before = current();
        match args.first() {
            None => return Ok(Some(vec![before])),
            Some(Value::Str(s)) if s == "default" => set_seed(0.0),
            Some(Value::Str(s)) if s == "shuffle" => {
                let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
                set_seed((t % 4_294_967_296) as f64);
            }
            Some(Value::Num(m)) if m.len() == 1 && m[[0, 0]] >= 0.0 && m[[0, 0]].fract() == 0.0 => set_seed(m[[0, 0]]),
            Some(Value::Struct(s)) if s.elems.len() == 1 => {
                let state = s.get(0, "State").map(Value::matrix).filter(|m| m.len() == 2).ok_or_else(|| rt("rng: invalid generator state struct"))?;
                let v: Vec<f64> = state.iter().copied().collect();
                rustmatic::builtin::set_rand_state(((v[0] as u64) << 32) | v[1] as u64);
                if let Some(Value::Num(sd)) = s.get(0, "Seed") { let sd = sd.iter().next().copied().unwrap_or(0.0); with_state(|st| st.seed = sd); }
            }
            _ => return Err(rt("rng: SEED must be a non-negative integer, 'default', 'shuffle' or a generator struct")),
        }
        if let Some(Value::Str(generator)) = args.get(1) {
            if !matches!(generator.as_str(), "twister" | "v5uniform" | "v5normal" | "v4") {
                return Err(rt(format!("rng: invalid GENERATOR '{generator}'")));
            }
        }
        Ok(Some(if nargout > 0 { vec![before] } else { vec![] }))
    }

    /// `movXXX(x, w, ...)` with string options (`'Endpoints'`, `'omitnan'`, `'includenan'`).
    fn moving(&mut self, name: &str, args: &[Value]) -> RResult<Option<Vec<Value>>> {
        if !args.iter().any(|a| matches!(a, Value::Str(_))) { return Ok(None); }
        let kind = MovKind::from_name(name).unwrap();
        let weighted = matches!(kind, MovKind::Std | MovKind::Var);
        let npos = args.iter().position(|a| matches!(a, Value::Str(_))).unwrap();
        let pos = &args[..npos];
        if pos.len() < 2 { return Err(rt(format!("Invalid call to {name}"))); }
        let x = match &pos[0] { Value::Num(m) => m.clone(), _ => return Err(rt(format!("{name}: X must be a real numeric array"))) };
        let (kb, kf) = ce::window_extent(&pos[1].matrix(), name)?;
        let mut rest = pos[2..].iter();
        let population = if weighted { rest.next().map(|v| scalar_of(v, name)).transpose()?.unwrap_or(0.0) != 0.0 } else { false };
        let dim = match rest.next() { Some(d) => scalar_of(d, name)? as usize, None => rustmatic::reduce::default_dim(&x) };
        if rest.next().is_some() { return Err(rt(format!("Invalid call to {name}"))); }
        let (mut ends, mut omitnan) = (Endpoints::Shrink, false);
        let mut k = npos;
        while k < args.len() {
            let opt = args[k].text()?.to_ascii_lowercase();
            match opt.as_str() {
                "omitnan" | "omitmissing" => { omitnan = true; k += 1; }
                "includenan" | "includemissing" => { omitnan = false; k += 1; }
                "endpoints" => {
                    ends = match args.get(k + 1) {
                        Some(Value::Str(s)) => match s.to_ascii_lowercase().as_str() {
                            "shrink" => Endpoints::Shrink,
                            "discard" => Endpoints::Discard,
                            "fill" => Endpoints::Fill(f64::NAN),
                            other => return Err(rt(format!("{name}: invalid Endpoints value '{other}'"))),
                        },
                        Some(v @ Value::Num(_)) => Endpoints::Fill(scalar_of(v, name)?),
                        _ => return Err(rt(format!("{name}: Endpoints requires a value"))),
                    };
                    k += 2;
                }
                "samplepoints" => return Err(rt(format!("{name}: SamplePoints is not supported"))),
                other => return Err(rt(format!("{name}: unknown option '{other}'"))),
            }
        }
        Ok(Some(vec![Value::Num(ce::moving(&x, kb, kf, dim, kind, population, ends, omitnan))]))
    }
}

/// Names whose numeric implementation lives in `rustmatic::common_extra` (string forms here).
fn ce_numeric(name: &str) -> bool {
    matches!(name, "movmean" | "movsum" | "movmedian" | "movmax" | "movmin" | "movstd" | "movvar" | "movprod" | "normalize" | "rescale" | "histcounts" | "idivide")
}

fn set_seed(seed: f64) {
    if seed == 0.0 {
        rustmatic::builtin::set_rand_state(DEFAULT_RAND_STATE);
    } else {
        rustmatic::builtin::seed(seed as u64);
    }
    with_state(|s| s.seed = seed);
}

/// Legacy `rand('seed', x)`, `rand('state', x)`, `rand('twister', x)` (also for `randn`/`randi`).
fn legacy_seed(name: &str, args: &[Value]) -> RResult<Option<Vec<Value>>> {
    match args.get(1) {
        None => Ok(Some(vec![Value::num(with_state(|s| s.seed))])),
        Some(Value::Str(s)) if s == "reset" => { set_seed(0.0); Ok(Some(vec![])) }
        Some(Value::Num(m)) => {
            // Vectors (e.g. `rand('state', sum(100*clock))` variants) are folded into one seed.
            let seed = m.iter().fold(0.0f64, |acc, &v| (acc * 31.0 + v.abs().floor()) % 4_294_967_296.0);
            set_seed(seed);
            Ok(Some(vec![]))
        }
        _ => Err(rt(format!("{name}: invalid seed value"))),
    }
}

/// Compares `assert(observed, expected, tol)` arguments; returns report rows on mismatch.
fn assert_compare(observed: &Value, expected: &Value, tol: &Matrix) -> RResult<Option<String>> {
    let size = |v: &Value| { let m = v.matrix(); format!("{}x{}", m.nrows(), m.ncols()) };
    let row = |loc: &str, o: &str, e: &str, reason: &str| format!("    {loc:<11} {o:<12} {e:<10} {reason}\n");
    match (observed, expected) {
        (_, Value::Str(e)) => Ok(match observed {
            Value::Str(o) if o == e => None,
            Value::Str(o) => Some(row("[]", o, e, "Strings don't match")),
            _ => Some(row("[]", &format!("O({})", size(observed)), &format!("E({})", size(expected)), "Expected string, but observed number")),
        }),
        (_, Value::Cell(_)) | (_, Value::Struct(_)) | (Value::Cell(_), _) | (Value::Struct(_), _) | (_, Value::Func(_)) | (Value::Func(_), _) => {
            Ok(if cells::values_equal(observed, expected) { None } else {
                Some(row("[]", &format!("O({})", size(observed)), &format!("E({})", size(expected)), &format!("{} contents don't match", cells::type_desc(expected))))
            })
        }
        _ => {
            let (o, e) = (observed.complex(), expected.complex());
            if matches!(observed, Value::Str(_)) {
                return Ok(Some(row("[]", &format!("O({})", size(observed)), &format!("E({})", size(expected)), "Expected number, but observed string")));
            }
            if o.dim() != e.dim() {
                return Ok(Some(row(".", &format!("O({})", size(observed)), &format!("E({})", size(expected)), "Dimensions don't match")));
            }
            let (r, c) = o.dim();
            let tol_at = |i: usize, j: usize| if tol.len() == 1 { tol[[0, 0]] } else if tol.dim() == (r, c) { tol[[i, j]] } else { tol.iter().next().copied().unwrap_or(0.0) };
            let mut out = String::new();
            for j in 0..c {
                for i in 0..r {
                    let (or, oi, er, ei) = (o.re[[i, j]], o.im[[i, j]], e.re[[i, j]], e.im[[i, j]]);
                    let loc = if r * c == 1 { "()".to_string() } else { format!("({},{})", i + 1, j + 1) };
                    let show = |re: f64, im: f64| if im == 0.0 { g(re) } else { format!("{}{}{}i", g(re), if im < 0.0 { "-" } else { "+" }, g(im.abs())) };
                    let (os, es) = (show(or, oi), show(er, ei));
                    let o_nan = or.is_nan() || oi.is_nan();
                    let e_nan = er.is_nan() || ei.is_nan();
                    if o_nan || e_nan {
                        if o_nan != e_nan { out.push_str(&row(&loc, &os, &es, "'NaN' mismatch")); }
                        continue;
                    }
                    let o_inf = or.is_infinite() || oi.is_infinite();
                    let e_inf = er.is_infinite() || ei.is_infinite();
                    if o_inf || e_inf {
                        if (or, oi) != (er, ei) { out.push_str(&row(&loc, &os, &es, "'Inf' mismatch")); }
                        continue;
                    }
                    let err = ((or - er).powi(2) + (oi - ei).powi(2)).sqrt();
                    let t = tol_at(i, j);
                    if t == 0.0 {
                        if err != 0.0 { out.push_str(&row(&loc, &os, &es, &format!("Abs err {} exceeds tol {} by {}", g(err), g(0.0), g(err)))); }
                    } else if t > 0.0 {
                        if err > t { out.push_str(&row(&loc, &os, &es, &format!("Abs err {} exceeds tol {} by {}", g(err), g(t), g(err - t)))); }
                    } else {
                        let mag = (er * er + ei * ei).sqrt();
                        let rel = err / mag;
                        if rel > t.abs() { out.push_str(&row(&loc, &os, &es, &format!("Rel err {} exceeds tol {} by {}", g(rel), g(t.abs()), g(rel - t.abs())))); }
                    }
                }
            }
            Ok(if out.is_empty() { None } else { Some(out) })
        }
    }
}

/// `validateattributes(A, classes, attributes, [func_name, [var_name, [arg_idx]]] | arg_idx)`.
fn validate_attributes(args: &[Value]) -> RResult<()> {
    if args.len() < 3 { return Err(rt("Invalid call to validateattributes")); }
    let (a, classes, attrs) = (&args[0], &args[1], &args[2]);
    let classes = match classes { Value::Cell(c) if c.data.is_empty() => vec![], v => text_list(v, "validateattributes")? };
    let Value::Cell(attrs) = attrs else { return Err(rt("validateattributes: ATTRIBUTES must be a cell array")) };
    let (mut func, mut var) = (String::from("validateattributes"), String::from("input"));
    match &args[3..] {
        [] => {}
        [Value::Num(i)] => var = format!("input {}", i.iter().next().copied().unwrap_or(0.0)),
        [Value::Str(f), rest @ ..] => {
            if !f.is_empty() { func = f.clone(); }
            match rest.first() {
                Some(Value::Str(v)) if !v.is_empty() => var = v.clone(),
                _ => {}
            }
        }
        _ => return Err(rt("validateattributes: FUNC_NAME must be a string")),
    }
    let fail = |what: String| Err(raise("Octave:invalid-input-arg", format!("{func}: {var} must be {what}")));
    let class = functional::class_name(a);
    if !classes.is_empty() {
        let ok = classes.iter().any(|c| match c.as_str() {
            "numeric" | "float" => matches!(a, Value::Num(_) | Value::Cx(_)),
            "double" | "single" | "logical" => matches!(a, Value::Num(_) | Value::Cx(_)),
            c if ce::int_range(c).is_some() => matches!(a, Value::Num(_)),
            c => c == class,
        });
        if !ok {
            return Err(raise("Octave:invalid-type", format!("{func}: {var} must be of class:\n\n  {}\n\nbut was of class {class}", classes.join("\n  "))));
        }
    }
    let m = a.matrix();
    let (r, c) = m.dim();
    let vals: Vec<f64> = m.t().iter().copied().collect();
    let all = |f: &dyn Fn(f64) -> bool| vals.iter().all(|&x| f(x));
    let pairs = |f: &dyn Fn(f64, f64) -> bool| vals.windows(2).all(|w| f(w[0], w[1]));
    let mut k = 0;
    while k < attrs.data.len() {
        let name = match &attrs.data[k] { Value::Str(s) => s.to_ascii_lowercase(), _ => return Err(rt("validateattributes: ATTRIBUTES must contain strings")) };
        let arg = attrs.data.get(k + 1).map(Value::matrix);
        let num = || arg.as_ref().and_then(|m| m.iter().next().copied()).ok_or_else(|| rt(format!("validateattributes: attribute {name} requires a value")));
        k += 1;
        match name.as_str() {
            "2d" | "nonsparse" => {}
            "column" => if c != 1 || r == 0 { return fail("a column vector".into()) },
            "row" => if r != 1 || c == 0 { return fail("a row vector".into()) },
            "scalar" => if r * c != 1 { return fail("scalar".into()) },
            "vector" => if !(r == 1 || c == 1) || r * c == 0 { return fail("a vector".into()) },
            "square" => if r != c { return fail("a square matrix".into()) },
            "nonempty" => if r * c == 0 { return fail("nonempty".into()) },
            "binary" => if !all(&|x| x == 0.0 || x == 1.0) { return fail("binary".into()) },
            "even" => if !all(&|x| x.fract() == 0.0 && x % 2.0 == 0.0) { return fail("even".into()) },
            "odd" => if !all(&|x| x.fract() == 0.0 && x.rem_euclid(2.0) == 1.0) { return fail("odd".into()) },
            "integer" => if !all(&|x| x.is_finite() && x.fract() == 0.0) { return fail("integer".into()) },
            "real" => if matches!(a, Value::Cx(_)) { return fail("real".into()) },
            "finite" => if !all(&f64::is_finite) { return fail("finite".into()) },
            "nonnan" => if !all(&|x| !x.is_nan()) { return fail("nonnan".into()) },
            "nonnegative" => if !all(&|x| x >= 0.0) { return fail("nonnegative".into()) },
            "nonzero" => if !all(&|x| x != 0.0) { return fail("nonzero".into()) },
            "positive" => if !all(&|x| x > 0.0) { return fail("positive".into()) },
            "decreasing" => if !pairs(&|p, q| q < p) { return fail("decreasing".into()) },
            "increasing" => if !pairs(&|p, q| q > p) { return fail("increasing".into()) },
            "nondecreasing" => if !pairs(&|p, q| q >= p) { return fail("nondecreasing".into()) },
            "nonincreasing" => if !pairs(&|p, q| q <= p) { return fail("nonincreasing".into()) },
            "size" => {
                let want: Vec<f64> = arg.clone().ok_or_else(|| rt("validateattributes: attribute size requires a value"))?.iter().copied().collect();
                let have = [r as f64, c as f64];
                let ok = want.len() >= 2 && want.iter().enumerate().all(|(i, &w)| w.is_nan() || w == *have.get(i).unwrap_or(&1.0));
                if !ok {
                    let txt = want.iter().map(|w| if w.is_nan() { "N".to_string() } else { g(*w) }).collect::<Vec<_>>().join("x");
                    return fail(format!("of size {txt} but was {r}x{c}"));
                }
                k += 1;
            }
            "numel" => { let n = num()?; if (r * c) as f64 != n { return fail(format!("of length {}", g(n))); } k += 1; }
            "ncols" => { let n = num()?; if c as f64 != n { return fail(format!("with {} columns", g(n))); } k += 1; }
            "nrows" => { let n = num()?; if r as f64 != n { return fail(format!("with {} rows", g(n))); } k += 1; }
            "ndims" => { let n = num()?; if n != 2.0 { return fail(format!("with {} dimensions", g(n))); } k += 1; }
            ">" => { let n = num()?; if !all(&|x| x > n) { return fail(format!("greater than {}", g(n))); } k += 1; }
            ">=" => { let n = num()?; if !all(&|x| x >= n) { return fail(format!("greater than or equal to {}", g(n))); } k += 1; }
            "<" => { let n = num()?; if !all(&|x| x < n) { return fail(format!("less than {}", g(n))); } k += 1; }
            "<=" => { let n = num()?; if !all(&|x| x <= n) { return fail(format!("less than or equal to {}", g(n))); } k += 1; }
            other => return Err(rt(format!("validateattributes: unknown ATTRIBUTE {other}"))),
        }
    }
    Ok(())
}

/// `genvarname(str, exclusions)`: valid, unique variable names.
fn genvarname(args: &[Value]) -> RResult<Option<Vec<Value>>> {
    let (input, excl) = match args {
        [s] => (s, vec![]),
        [s, e] => (s, text_list(e, "genvarname")?),
        _ => return Err(rt("Invalid call to genvarname")),
    };
    let names = text_list(input, "genvarname")?;
    let mut taken = excl;
    let mut out = vec![];
    for n in &names {
        let mut base: String = n.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
        if base.is_empty() { base = "x".into(); }
        if !base.starts_with(|c: char| c.is_ascii_alphabetic()) || KEYWORDS.contains(&base.as_str()) { base = format!("x{base}"); }
        let mut name = base.clone();
        let mut k = 1;
        while taken.contains(&name) {
            name = format!("{base}{k}");
            k += 1;
        }
        taken.push(name.clone());
        out.push(Value::Str(name));
    }
    Ok(Some(vec![match input {
        Value::Cell(c) => Value::Cell(CellArray { rows: c.rows, cols: c.cols, data: out }),
        _ => out.remove(0),
    }]))
}

/// `contains(str, pattern, 'IgnoreCase', tf)` for strings and cell arrays of strings.
fn contains(args: &[Value]) -> RResult<Option<Vec<Value>>> {
    let (pos, opts) = cells::split_options(args, &["IgnoreCase"]);
    let [s, p] = pos else { return Err(rt("Invalid call to contains")) };
    let ignore = opts.iter().any(|(_, v)| rustmatic::is_true(&v.matrix()));
    let fold = |t: &str| if ignore { t.to_lowercase() } else { t.to_string() };
    let pats: Vec<String> = text_list(p, "contains")?.iter().map(|t| fold(t)).collect();
    let test = |t: &str| { let t = fold(t); pats.iter().any(|p| t.contains(p.as_str())) };
    Ok(Some(vec![match s {
        Value::Str(t) => bool_value(test(t)),
        Value::Cell(c) => {
            let texts = text_list(s, "contains")?;
            let vals: Vec<f64> = texts.iter().map(|t| test(t) as u8 as f64).collect();
            Value::Num(Matrix::from_shape_fn((c.rows, c.cols), |(i, j)| vals[j * c.rows + i]))
        }
        _ => return Err(rt("contains: STR must be a string or cell array of strings")),
    }]))
}

/// Indexes any value with two 1-based index vectors.
fn sub_block(v: &Value, rows: &Matrix, cols: &Matrix) -> RResult<Value> {
    let a = [Arg::Val(rows), Arg::Val(cols)];
    Ok(match v {
        Value::Num(m) => Value::Num(index::get(m, &a)?),
        Value::Str(_) => Value::Str(Value::Num(index::get(&v.matrix(), &a)?).text()?),
        Value::Cx(c) => Value::from_complex(CMatrix { re: index::get(&c.re, &a)?, im: index::get(&c.im, &a)? }),
        Value::Cell(c) => {
            let (r, k, data) = cells::gather(c.rows, c.cols, &c.data, &a)?;
            Value::Cell(CellArray { rows: r, cols: k, data })
        }
        _ => return Err(rt(format!("wrong type argument '{}'", cells::type_desc(v)))),
    })
}

fn split_sizes(v: &Value, total: usize, fname: &str) -> RResult<Vec<usize>> {
    let sizes: Vec<usize> = v.matrix().iter().map(|&x| if x >= 0.0 && x.fract() == 0.0 { Ok(x as usize) } else { Err(rt(format!("{fname}: dimension vectors must contain non-negative integers"))) }).collect::<RResult<_>>()?;
    if sizes.iter().sum::<usize>() != total {
        return Err(rt(format!("{fname}: dimension vectors must add up to the size of A ({total})")));
    }
    Ok(sizes)
}

fn ranges(sizes: &[usize]) -> Vec<Matrix> {
    let mut start = 0;
    sizes.iter().map(|&n| { let r = rustmatic::row((start + 1..=start + n).map(|k| k as f64).collect()); start += n; r }).collect()
}

/// `mat2cell(A, r, c)`: splits A into a `numel(r)` x `numel(c)` cell array of blocks.
fn mat2cell(args: &[Value]) -> RResult<Option<Vec<Value>>> {
    let (a, r, c) = match args {
        [a, r] => (a, r, None),
        [a, r, c] => (a, r, Some(c)),
        _ => return Err(rt("Invalid call to mat2cell")),
    };
    let (nr, nc) = match a { Value::Cell(c) => (c.rows, c.cols), Value::Struct(_) | Value::Func(_) => return Err(rt("mat2cell: A must be an array")), v => v.matrix().dim() };
    let rs = ranges(&split_sizes(r, nr, "mat2cell")?);
    let cs = match c { Some(c) => ranges(&split_sizes(c, nc, "mat2cell")?), None => ranges(&[nc]) };
    let mut data = Vec::with_capacity(rs.len() * cs.len());
    for cr in &cs {
        for rr in &rs { data.push(sub_block(a, rr, cr)?); }
    }
    Ok(Some(vec![Value::Cell(CellArray { rows: rs.len(), cols: cs.len(), data })]))
}

/// `cellslices(x, lb, ub, dim)`: slices `lb(i):ub(i)` of x along `dim`.
fn cellslices(args: &[Value]) -> RResult<Option<Vec<Value>>> {
    let (x, lb, ub, dim) = match args {
        [x, lb, ub] => (x, lb, ub, None),
        [x, lb, ub, d] => (x, lb, ub, Some(scalar_of(d, "cellslices")?)),
        _ => return Err(rt("Invalid call to cellslices")),
    };
    let (lb, ub) = (lb.matrix(), ub.matrix());
    if lb.len() != ub.len() { return Err(rt("cellslices: the lengths of LB and UB must match")); }
    let (nr, nc) = match x { Value::Cell(c) => (c.rows, c.cols), v => v.matrix().dim() };
    let dim = dim.unwrap_or(if nr != 1 { 1.0 } else { 2.0 });
    if dim != 1.0 && dim != 2.0 { return Err(rt("cellslices: DIM must be 1 or 2")); }
    let all = |n: usize| rustmatic::row((1..=n).map(|k| k as f64).collect());
    let slices = lb.iter().zip(ub.iter()).map(|(&l, &u)| {
        let r = if u >= l { rustmatic::range(l, 1.0, u) } else { Matrix::zeros((1, 0)) };
        if dim == 1.0 { sub_block(x, &r, &all(nc)) } else { sub_block(x, &all(nr), &r) }
    }).collect::<RResult<Vec<_>>>()?;
    Ok(Some(vec![Value::Cell(CellArray::row(slices))]))
}

/// `besselh(nu, [k,] x, [opt])`: Hankel functions `J ± iY` (complex), optionally scaled by `exp(∓ix)`.
fn besselh(args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
    if !(2..=4).contains(&args.len()) { return Err(rt("Invalid call to besselh")); }
    if args.iter().any(|a| !matches!(a, Value::Num(_))) { return Err(rt("besselh: NU, K and X must be real numeric arrays")); }
    let nu = args[0].matrix();
    let (k, x) = if args.len() == 2 { (1.0, args[1].matrix()) } else { (scalar_of(&args[1], "besselh")?, args[2].matrix()) };
    if k != 1.0 && k != 2.0 { return Err(rt("besselh: K must be 1 or 2")); }
    let scaled = args.get(3).is_some_and(|o| rustmatic::is_true(&o.matrix()));
    let call = |n: &str| -> RResult<Matrix> {
        builtin::call(n, &[nu.clone(), x.clone()], 1)?.map(|mut v| v.remove(0)).ok_or_else(|| rt("besselh: Bessel functions unavailable"))
    };
    let (j, y) = (call("besselj")?, call("bessely")?);
    let sign = if k == 1.0 { 1.0 } else { -1.0 };
    let mut h = CMatrix { re: j.clone(), im: y.mapv(|v| sign * v) };
    if scaled {
        let xb = ops::add(&j.mapv(|_| 0.0), &x)?;
        let factor = CMatrix { re: xb.mapv(f64::cos), im: xb.mapv(|v| -sign * v.sin()) };
        h = cx::emul(&h, &factor)?;
    }
    let mut out = vec![Value::from_complex(h)];
    if nargout > 1 { out.push(Value::Num(j.mapv(|_| 0.0))); }
    Ok(Some(out))
}

fn method_value(v: Option<&Value>) -> Option<&Value> {
    v.filter(|v| !matches!(v, Value::Str(s) if matches!(s.to_ascii_lowercase().as_str(), "zscore" | "range" | "center" | "scale" | "norm" | "medianiqr")))
}

/// `normalize(x, [dim], method, [option], ...)` with string methods.
fn normalize(args: &[Value]) -> RResult<Option<Vec<Value>>> {
    if !args.iter().any(|a| matches!(a, Value::Str(_))) { return Ok(None); }
    let x = match args.first() { Some(Value::Num(m)) => m.clone(), _ => return Err(rt("normalize: X must be a real numeric array")) };
    let mut k = 1;
    let dim = match args.get(1) { Some(v @ Value::Num(_)) => { k = 2; scalar_of(v, "normalize")? as usize } _ => rustmatic::reduce::default_dim(&x) };
    let (mut center, mut scale, mut other) = (None, None, None);
    while k < args.len() {
        let m = args[k].text()?.to_ascii_lowercase();
        let opt = method_value(args.get(k + 1));
        k += 1 + usize::from(opt.is_some());
        let opt_text = opt.and_then(|v| if let Value::Str(s) = v { Some(s.to_ascii_lowercase()) } else { None });
        match m.as_str() {
            "zscore" => match opt_text.as_deref() {
                None | Some("std") => { center = Some(Center::Mean); scale = Some(Scale::Std); }
                Some("robust") => { center = Some(Center::Median); scale = Some(Scale::Mad); }
                Some(o) => return Err(rt(format!("normalize: unknown zscore option '{o}'"))),
            },
            "range" => {
                let (a, b) = match opt { Some(v) => { let r = v.matrix(); if r.len() != 2 { return Err(rt("normalize: range must be a 2-element vector")); } let v: Vec<f64> = r.iter().copied().collect(); (v[0], v[1]) } None => (0.0, 1.0) };
                other = Some(Normalization::Range(a, b));
            }
            "center" => center = Some(match (opt, opt_text.as_deref()) {
                (None, _) | (_, Some("mean")) => Center::Mean,
                (_, Some("median")) => Center::Median,
                (Some(v @ Value::Num(_)), _) => Center::Value(scalar_of(v, "normalize")?),
                (_, Some(o)) => return Err(rt(format!("normalize: unknown center option '{o}'"))),
                _ => return Err(rt("normalize: invalid center option")),
            }),
            "scale" => scale = Some(match (opt, opt_text.as_deref()) {
                (None, _) | (_, Some("std")) => Scale::Std,
                (_, Some("mad")) => Scale::Mad,
                (_, Some("first")) => Scale::First,
                (Some(v @ Value::Num(_)), _) => Scale::Value(scalar_of(v, "normalize")?),
                (_, Some(o)) => return Err(rt(format!("normalize: scale option '{o}' is not supported"))),
                _ => return Err(rt("normalize: invalid scale option")),
            }),
            "norm" => other = Some(Normalization::Norm(match opt { Some(v) => scalar_of(v, "normalize")?, None => 2.0 })),
            o => return Err(rt(format!("normalize: method '{o}' is not supported"))),
        }
    }
    let method = match other {
        Some(m) if center.is_none() && scale.is_none() => m,
        Some(_) => return Err(rt("normalize: 'range' and 'norm' cannot be combined with other methods")),
        None => Normalization::Affine { center, scale },
    };
    Ok(Some(vec![Value::Num(ce::normalize(&x, dim, &method))]))
}

/// `rescale(x, [l, u], 'InputMin', a, 'InputMax', b)`.
fn rescale(args: &[Value]) -> RResult<Option<Vec<Value>>> {
    if !args.iter().any(|a| matches!(a, Value::Str(_))) { return Ok(None); }
    let (pos, opts) = cells::split_options(args, &["InputMin", "InputMax"]);
    let (x, l, u) = match pos {
        [x] => (x, 0.0, 1.0),
        [x, l, u] => (x, scalar_of(l, "rescale")?, scalar_of(u, "rescale")?),
        _ => return Err(rt("Invalid call to rescale")),
    };
    let (mut lo, mut hi) = (None, None);
    for (k, v) in &opts {
        let val = scalar_of(v, "rescale")?;
        if k == "inputmin" { lo = Some(val) } else { hi = Some(val) }
    }
    Ok(Some(vec![Value::Num(ce::rescale(&x.matrix(), l, u, lo, hi))]))
}

/// `[N, edges, bin] = histcounts(x, [nbins|edges], 'Name', value, ...)`.
fn histcounts(args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
    if !args.iter().any(|a| matches!(a, Value::Str(_))) { return Ok(None); }
    let names = ["BinWidth", "BinLimits", "NumBins", "BinEdges", "Normalization", "BinMethod"];
    let (pos, opts) = cells::split_options(args, &names);
    let x = match pos.first() { Some(Value::Num(m)) => m.clone(), _ => return Err(rt("histcounts: X must be a real numeric array")) };
    let (mut nbins, mut width, mut limits, mut edges, mut norm) = (None, None, None, None, String::from("count"));
    match pos.get(1) {
        Some(Value::Num(m)) if m.len() == 1 => nbins = Some(m[[0, 0]]),
        Some(Value::Num(m)) => edges = Some(m.iter().copied().collect::<Vec<_>>()),
        Some(_) => return Err(rt("histcounts: invalid second argument")),
        None => {}
    }
    if pos.len() > 2 { return Err(rt("Invalid call to histcounts")); }
    for (k, v) in &opts {
        match k.as_str() {
            "binwidth" => width = Some(scalar_of(v, "histcounts")?),
            "numbins" => nbins = Some(scalar_of(v, "histcounts")?),
            "binlimits" => { let m = v.matrix(); if m.len() != 2 { return Err(rt("histcounts: BinLimits must be a 2-element vector")); } let l: Vec<f64> = m.iter().copied().collect(); limits = Some((l[0], l[1])); }
            "binedges" => edges = Some(v.matrix().iter().copied().collect()),
            "normalization" => norm = v.text()?,
            _ => {}
        }
    }
    let nbins = nbins.map(|n| if n >= 1.0 && n.fract() == 0.0 { Ok(n as usize) } else { Err(rt("histcounts: number of bins must be a positive integer")) }).transpose()?;
    if width.is_some_and(|w| !(w > 0.0)) { return Err(rt("histcounts: BinWidth must be positive")); }
    let edges = match edges { Some(e) => e, None => ce::auto_edges(&x, nbins, width, limits) };
    let (n, bins) = ce::histcounts(&x, &edges)?;
    let n = ce::normalize_counts(&n, &edges, x.len(), &norm)?;
    let mut out = vec![Value::Num(n), Value::Num(rustmatic::row(edges)), Value::Num(bins)];
    out.truncate(nargout.max(1));
    Ok(Some(out))
}
