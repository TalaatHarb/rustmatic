//! Runtime support for programs emitted by the transpiler's dynamic backend.
//!
//! Generated programs compile statements, control flow, user functions and anonymous
//! functions to Rust, and keep variables in the interpreter's frames so that workspace
//! builtins (`eval`, `evalin`, `who`, `exist`, `inputname`, ...) behave exactly as when
//! interpreted. Each operation is evaluated through `rt_eval`: the generated code first
//! computes the operands, binds them to temporaries named `#0`, `#1`, ... (names no script
//! can spell) and then evaluates a one-node expression template over those temporaries, so
//! operator, indexing and call semantics are shared with the interpreter.

use super::*;
use std::fmt;

/// Body of a transpiled user function. Parameters, `nargin` and `nargout` are already
/// bound in the current frame; outputs are read from it afterwards.
pub type BodyCode = fn(&mut Interpreter) -> RResult<()>;

/// Result type used by generated programs.
pub type R<T> = RResult<T>;

/// Body of a transpiled anonymous function, called with its frame pushed and `nargout`.
#[derive(Clone, Copy)]
pub struct AnonCode(pub fn(&mut Interpreter, usize) -> RResult<Vec<Value>>);

impl fmt::Debug for AnonCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AnonCode")
    }
}

impl PartialEq for AnonCode {
    /// The compiled code is determined by the handle's body, which is compared separately.
    fn eq(&self, _: &AnonCode) -> bool {
        true
    }
}

/// Non-local control flow leaving a generated `try` body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Control {
    Normal,
    Break,
    Continue,
    Return,
}

/// Whether `name` is a temporary bound by [`Interpreter::rt_eval`] (hidden from workspace listings).
pub fn is_temp(name: &str) -> bool {
    name.starts_with('#')
}

/// The first value of an operand, with the interpreter's error for an empty result.
pub fn first(vals: Vec<Value>) -> R<Value> {
    vals.into_iter().next().ok_or_else(|| ScriptError::runtime("value on the right hand side of the assignment not defined"))
}

/// Packs a comma-separated list operand into a temporary cell (expanded again as `#k{:}`).
pub fn list(vals: Vec<Value>) -> Value {
    Value::Cell(CellArray::row(vals))
}

/// Runs a generated program like `rustmatic-script run`: on a large stack, against
/// stdin/stdout, saving a pending figure afterwards. Returns the process exit code.
pub fn run_program(program: BodyCode) -> i32 {
    crate::with_big_stack(move || {
        let mut it = Interpreter::new();
        let result = program(&mut it);
        it.out.flush().ok();
        if let Some(saved) = it.save_pending_figure() {
            eprintln!("figure saved to {saved}");
        }
        match result {
            Ok(()) => it.exit_requested.unwrap_or(0),
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        }
    })
}

impl Interpreter {
    pub(super) fn compiled_body(&self, f: &FuncDef) -> Option<BodyCode> {
        let (def, code) = self.compiled.get(&f.name)?;
        std::ptr::eq(Rc::as_ptr(def), f).then_some(*code)
    }

    /// Evaluates `template` (requesting `nargout` values) with `temps[k]` bound to `#k` in
    /// the current frame. `original` is the source expression of a call whose arguments were
    /// precomputed, so `inputname` and `assert` still see the written arguments.
    pub fn rt_eval(&mut self, template: &Expr, original: Option<&Expr>, temps: Vec<Value>, nargout: usize) -> R<Vec<Value>> {
        self.rt_eval_with_ignored(template, original, temps, nargout, None)
    }

    /// Like `rt_eval`, recording which output positions are ignored (`~`) at the call site.
    pub fn rt_eval_ignored(
        &mut self,
        template: &Expr,
        original: Option<&Expr>,
        temps: Vec<Value>,
        nargout: usize,
        ignored: &[bool],
    ) -> R<Vec<Value>> {
        self.rt_eval_with_ignored(template, original, temps, nargout, Some(ignored))
    }

    fn rt_eval_with_ignored(
        &mut self,
        template: &Expr,
        original: Option<&Expr>,
        temps: Vec<Value>,
        nargout: usize,
        ignored: Option<&[bool]>,
    ) -> R<Vec<Value>> {
        let mut saved = Vec::with_capacity(temps.len());
        for (k, v) in temps.into_iter().enumerate() {
            let name = format!("#{k}");
            let old = self.vars().insert(name.clone(), v);
            saved.push((name, old));
        }
        let previous = self.note_override.take();
        if let (Some(Expr::Index(_, orig)), Expr::Index(_, args)) = (original, template) {
            self.note_override = Some((args.as_ptr() as usize, orig.clone()));
        }
        let result = self.eval_multi_ignored(template, nargout, ignored);
        self.note_override = previous;
        let vars = self.vars();
        for (name, old) in saved.into_iter().rev() {
            match old {
                Some(v) => { vars.insert(name, v); }
                None => { vars.remove(&name); }
            }
        }
        result
    }

    /// Octave truthiness of a condition value.
    pub fn rt_truthy(&self, v: &Value) -> bool {
        self.truthy(v)
    }

    /// Whether `name` is a variable of the current frame.
    pub fn rt_is_var(&self, name: &str) -> bool {
        self.lookup(name).is_some()
    }

    /// Completes an expression statement: stores `ans` (unless the statement was a variable
    /// name, given as `var`) and displays the result when `print` is set.
    pub fn rt_expr_stmt(&mut self, var: Option<&str>, vals: Vec<Value>, print: bool) -> R<()> {
        if let Some(v) = vals.into_iter().next() {
            match var {
                Some(n) => if print { self.print_var(n)?; },
                None => {
                    self.vars().insert("ans".into(), v);
                    if print { self.print_var("ans")?; }
                }
            }
        }
        Ok(())
    }

    /// Completes an assignment statement with the values of its right-hand side.
    pub fn rt_assign(&mut self, targets: &[LValue], vals: Vec<Value>, print: bool) -> R<()> {
        if vals.len() < targets.iter().filter(|t| t.name != "~").count().min(targets.len()) && targets.len() > 1 {
            return Err(ScriptError::runtime("element number 2 undefined in return list"));
        }
        if vals.is_empty() {
            return Err(ScriptError::runtime("value on the right hand side of the assignment not defined"));
        }
        for (t, v) in targets.iter().zip(vals) {
            if t.name == "~" { continue; }
            self.assign(t, v)?;
            if print { self.print_var(&t.name)?; }
        }
        Ok(())
    }

    /// Assigns one value to a target (the loop variable of a `for`).
    pub fn rt_assign_one(&mut self, target: &LValue, v: Value) -> R<()> {
        self.assign(target, v)
    }

    /// The successive values a `for` loop over `r` assigns to `var`: its columns.
    /// When `r` is empty the loop never runs and `var` is set to `r` itself.
    pub fn rt_for_values(&mut self, var: &LValue, r: Value) -> R<Vec<Value>> {
        if r.matrix().is_empty() {
            self.assign(var, r)?;
            return Ok(vec![]);
        }
        if let Value::Cell(_) | Value::Struct(_) = &r {
            let cols = r.matrix().ncols();
            return (0..cols).map(|j| self.index_container(&r, &[Expr::Colon, Expr::Num((j + 1) as f64)])).collect();
        }
        let is_str = matches!(r, Value::Str(_));
        let m = r.matrix();
        let im = if let Value::Cx(c) = &r { Some(c.im.clone()) } else { None };
        (0..m.ncols())
            .map(|j| {
                let col = rustmatic::column(&m, j);
                Ok(match &im {
                    Some(im) => Value::from_complex(CMatrix { re: col, im: rustmatic::column(im, j) }),
                    None if is_str => Value::Str(Value::Num(col).text()?),
                    None => Value::Num(col),
                })
            })
            .collect()
    }

    /// Whether a `switch` subject matches a `case` label.
    pub fn rt_switch_matches(&self, subject: &Value, label: &Value) -> bool {
        self.switch_matches(subject, label)
    }

    /// Binds the error caught by `try ... catch var`.
    pub fn rt_catch(&mut self, var: Option<&str>, e: &ScriptError) {
        self.bind_caught_error(var, e);
    }

    /// Runs a command-syntax statement such as `hold on`.
    pub fn rt_command(&mut self, name: &str, args: &[&str]) -> R<()> {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        self.command(name, &args)
    }

    /// Defines a user function whose body is the transpiled `code`. `source` is its text as
    /// shown by `type` (for functions defined at the top level of the program).
    pub fn rt_define(&mut self, name: &str, params: &[&str], outputs: &[&str], lines: (usize, usize), source: Option<&str>, code: BodyCode) {
        let strings = |v: &[&str]| v.iter().map(|s| s.to_string()).collect();
        let def = Rc::new(FuncDef { name: name.to_string(), params: strings(params), outputs: strings(outputs), body: vec![], lines });
        if let Some(src) = source {
            self.func_src.insert(name.to_string(), src.to_string());
        }
        self.functions.insert(name.to_string(), def.clone());
        self.compiled.insert(name.to_string(), (def, code));
    }

    /// Creates an anonymous function whose body runs as transpiled `code`; `body` describes it.
    pub fn rt_anon(&mut self, params: &[&str], body: &Expr, code: fn(&mut Interpreter, usize) -> R<Vec<Value>>) -> Value {
        let params: Vec<String> = params.iter().map(|s| s.to_string()).collect();
        match self.make_anon(&params, body) {
            Value::Func(h) => match &*h {
                Handle::Anon { params, body, captured, .. } => Value::Func(Rc::new(Handle::Anon {
                    params: params.clone(),
                    body: body.clone(),
                    captured: captured.clone(),
                    compiled: Some(AnonCode(code)),
                })),
                _ => unreachable!("make_anon returns an anonymous handle"),
            },
            _ => unreachable!("make_anon returns a function handle"),
        }
    }
}
