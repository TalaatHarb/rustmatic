//! Transpiler from Octave scripts to Rust programs.
//!
//! [`transpile`] first tries the numeric backend ([`transpile_numeric`]): every variable becomes a
//! `rustmatic::Matrix`, string literals are only allowed as arguments to I/O and plotting calls,
//! and anything whose behavior could differ from the interpreter is rejected. Other scripts go to
//! the dynamic backend ([`transpile_dynamic`]), which supports the whole interpreter language.

use crate::ScriptError;
use crate::ast::*;
use std::collections::{BTreeSet, HashMap};

type TResult<T> = Result<T, ScriptError>;

const RUST_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern", "false", "fn", "for", "gen", "if",
    "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super",
    "trait", "true", "type", "unsafe", "use", "where", "while", "abstract", "become", "box", "do", "final", "macro", "override", "priv",
    "try", "typeof", "unsized", "virtual", "yield",
];

const COMPLEX_UNSUPPORTED: &str = "complex numbers are not supported by the transpiler";

/// Interpreter-only builtins that take function handles (or are operator names resolved by the
/// interpreter); the generated program has no equivalent, so calls are rejected.
const HANDLE_BUILTINS: &[&str] = &[
    "feval", "func2str", "str2func", "is_function_handle", "class", "isa", "arrayfun", "bsxfun", "fzero", "fminbnd", "fminsearch",
    "fminunc", "fsolve", "lsqnonneg", "quad", "quadgk", "quadl", "quadv", "integral", "dblquad", "triplequad", "integral2", "ode45",
    "ode23", "plus", "minus", "times", "rdivide", "ldivide", "mtimes", "mrdivide", "mldivide", "power", "mpower", "eq", "ne", "lt",
    "le", "gt", "ge", "and", "or", "not", "uminus", "uplus", "transpose", "ctranspose",
];

fn handle_unsupported(name: &str) -> String {
    format!("{name} is not supported by the transpiler (function handles and interpreter-only builtins)")
}

/// Builtins that need the interpreter (workspace/error state, strings, cells or structs) and so
/// cannot be emitted as standalone numeric code, even when called with numeric arguments.
const INTERP_ONLY_BUILTINS: &[&str] = &[
    "eval", "evalc", "evalin", "assignin", "assert", "validateattributes", "narginchk", "nargoutchk", "print_usage",
    "inputname", "nthargout", "rethrow", "throw", "lasterr", "lasterror", "MException", "getReport", "rng", "genvarname",
    "keyboard", "contains", "newline", "cstrcat", "mat2cell", "cellslices", "besselh", "cast", "cell", "struct", "iscell",
    "iscellstr", "isstruct", "fieldnames", "numfields", "isfield", "rmfield", "setfield", "getfield", "orderfields",
    "struct2cell", "cell2struct", "num2cell", "cell2mat", "deal", "cellfun", "structfun", "optimset", "optimget", "odeset",
    "odeget", "powerset", "uniquetol", "polyeig",
];

/// Builtins the interpreter intercepts only for string, class-name or complex arguments; with
/// real matrix arguments (all the numeric backend emits) they reach the same core dispatch.
const NUMERIC_PASSTHROUGH: &[&str] = &[
    "zeros", "ones", "eye", "rand", "randn", "randi", "fliplr", "flipud", "flip", "intmax", "intmin", "repmat", "double",
    "unique", "union", "intersect", "setdiff", "setxor", "ismember", "poly",
];

/// True when the numeric backend cannot emit a call to builtin `name` that behaves exactly like
/// the interpreter; such scripts fall back to the dynamic backend.
fn unsupported_builtin(name: &str) -> bool {
    if HANDLE_BUILTINS.contains(&name) || INTERP_ONLY_BUILTINS.contains(&name) || IO_ONLY_BUILTINS.contains(&name) {
        return true;
    }
    if NUMERIC_PASSTHROUGH.contains(&name) {
        return false;
    }
    if rustmatic::plot::FUNCTIONS.contains(&name) {
        // Figure switching and closing save or discard the pending figure in the interpreter.
        return matches!(name, "figure" | "close");
    }
    crate::interp::intercepted_builtin(name) || matches!(rustmatic::builtin::call(name, &[], 0), Ok(None))
}

/// File, file-system, environment and date-text builtins implemented only by the interpreter
/// (`interp_io.rs`). Purely numeric date functions (`datenum`, `datevec`, `weekday`, ...) go
/// through core dispatch and remain transpilable.
const IO_ONLY_BUILTINS: &[&str] = &[
    "fopen", "fclose", "fgetl", "fgets", "fskipl", "feof", "frewind", "fseek", "ftell", "fread", "fwrite", "fscanf", "sscanf",
    "textscan", "textread", "strread", "fileread", "importdata", "freport", "SEEK_SET", "SEEK_CUR", "SEEK_END", "stdin", "save",
    "load", "dlmread", "dlmwrite", "csvread", "csvwrite", "isfile", "isfolder", "isdir", "is_absolute_filename",
    "make_absolute_filename", "dir", "ls", "pwd", "cd", "mkdir", "rmdir", "delete", "unlink", "copyfile", "movefile", "rename",
    "tempdir", "tempname", "fullfile", "fileparts", "filesep", "pathsep", "getenv", "setenv", "putenv", "unsetenv", "computer",
    "ispc", "isunix", "ismac", "nproc", "version", "OCTAVE_VERSION", "addpath", "rmpath", "path", "genpath", "glob", "run",
    "source", "getpid", "cputime", "date", "datestr", "addtodate",
];

const COMPLEX_BUILTINS: &[&str] = &["fft", "ifft", "real", "imag", "conj", "angle", "arg", "complex", "iscomplex", "i", "j", "I", "J"];

const PRELUDE: &str = r#"// Generated by rustmatic-script. Do not edit by hand.
#![allow(unused_mut, unused_variables, unused_assignments, unused_parens, unused_imports, dead_code, non_snake_case)]
use rustmatic::format::{self, FmtArg};
use rustmatic::index::{self, Arg};
use rustmatic::{Matrix, builtin, ops, plot};

type R<T> = rustmatic::Result<T>;

fn __call(name: &str, args: &[Matrix], nargout: usize) -> R<Vec<Matrix>> {
    if let Some(r) = builtin::call(name, args, nargout)? {
        return Ok(r);
    }
    let pargs: Vec<plot::PlotArg> = args.iter().cloned().map(plot::PlotArg::Num).collect();
    plot::call(name, &pargs, nargout)?.ok_or_else(|| rustmatic::Error::new(format!("'{name}' undefined")))
}

fn __call1(name: &str, args: &[Matrix]) -> R<Matrix> {
    Ok(__call(name, args, 1)?.remove(0))
}

std::thread_local! {
    static __DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Mirrors the interpreter's recursion limit.
struct __Frame;

impl __Frame {
    fn enter() -> R<__Frame> {
        if __DEPTH.with(|d| d.get()) >= 256 {
            return Err(rustmatic::Error::new("max_recursion_depth exceeded"));
        }
        __DEPTH.with(|d| d.set(d.get() + 1));
        Ok(__Frame)
    }
}

impl Drop for __Frame {
    fn drop(&mut self) {
        __DEPTH.with(|d| d.set(d.get() - 1));
    }
}

fn main() {
    let worker = std::thread::Builder::new().stack_size(256 * 1024 * 1024).spawn(|| {
        let result = __run();
        use std::io::Write;
        std::io::stdout().flush().ok();
        if plot::has_data() && plot::save_svg("figure1.svg").is_ok() {
            eprintln!("figure saved to figure1.svg");
        }
        result
    });
    if let Err(e) = worker.expect("failed to spawn the program thread").join().expect("program thread panicked") {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
"#;

#[derive(Clone)]
struct FnSig {
    params: usize,
    outputs: usize,
}

struct Gen {
    out: String,
    indent: usize,
    funcs: HashMap<String, FnSig>,
    vars: BTreeSet<String>,
    initialized: BTreeSet<String>,
    loops: Vec<(String, Option<String>)>,
    /// (variable, position, arg count) of the innermost indexed variable, for `end`.
    end_ctx: Vec<(String, usize, usize)>,
    counter: usize,
    in_function: Option<FuncDef>,
}

fn err<T>(msg: impl Into<String>) -> TResult<T> {
    Err(ScriptError::runtime(format!("transpile: {}", msg.into())))
}

fn ident(name: &str) -> String {
    if RUST_KEYWORDS.contains(&name) { format!("{name}_") } else { name.to_string() }
}

fn lit(s: &str) -> String {
    format!("{s:?}")
}

/// Translates a script to a standalone Rust program.
///
/// Numeric-only scripts the matrix backend can translate faithfully become plain `rustmatic`
/// programs (see [`transpile_numeric`]); every other script falls back to
/// [`transpile_dynamic`], whose programs also depend on `rustmatic-script`.
pub fn transpile(src: &str) -> Result<String, ScriptError> {
    match transpile_numeric(src) {
        Ok(rs) => Ok(rs),
        Err(_) => transpile_dynamic(src),
    }
}

/// Translates a script with the dynamic backend: generated Rust for statements, control flow
/// and functions on top of `rustmatic_script::runtime`, supporting the whole interpreter
/// language.
pub fn transpile_dynamic(src: &str) -> Result<String, ScriptError> {
    let program = crate::parse(src)?;
    crate::transpile_dynamic::transpile_dynamic(src, &program)
}

/// Translates a numeric-only script to a program that depends only on `rustmatic`. Scripts
/// using values or builtins it cannot reproduce exactly are rejected with an error.
pub fn transpile_numeric(src: &str) -> Result<String, ScriptError> {
    let program = crate::parse(src)?;
    let mut g = Gen { out: String::new(), indent: 0, funcs: HashMap::new(), vars: BTreeSet::new(), initialized: BTreeSet::new(), loops: vec![], end_ctx: vec![], counter: 0, in_function: None };
    for s in &program {
        if let Stmt::Function(f) = s {
            g.funcs.insert(f.name.clone(), FnSig { params: f.params.len(), outputs: f.outputs.len() });
        }
    }
    g.out.push_str(PRELUDE);
    for s in &program {
        if let Stmt::Function(f) = s {
            g.function(f)?;
        }
    }
    let main_body: Vec<Stmt> = program.iter().filter(|s| !matches!(s, Stmt::Function(_))).cloned().collect();
    g.vars = collect_vars(&main_body);
    g.validate_names()?;
    g.initialized.clear();
    g.line("\nfn __run() -> R<()> {");
    g.indent += 1;
    g.declare_vars(&[]);
    g.block(&main_body)?;
    g.line("Ok(())");
    g.indent -= 1;
    g.line("}");
    Ok(g.out)
}

fn integer_literal(e: &Expr) -> bool {
    match e {
        Expr::Num(n) => n.fract() == 0.0,
        Expr::Unary(UnOp::Neg | UnOp::Plus, a) => integer_literal(a),
        _ => false,
    }
}

fn collect_vars(stmts: &[Stmt]) -> BTreeSet<String> {
    let mut v = BTreeSet::new();
    for s in stmts {
        match s {
            Stmt::Assign { targets, .. } => v.extend(targets.iter().filter(|t| t.name != "~").map(|t| t.name.clone())),
            Stmt::For { var, body, .. } => { v.insert(var.name.clone()); v.extend(collect_vars(body)); }
            Stmt::If { branches, otherwise } => {
                for (_, b) in branches { v.extend(collect_vars(b)); }
                v.extend(collect_vars(otherwise));
            }
            Stmt::While { body, .. } | Stmt::DoUntil { body, .. } => v.extend(collect_vars(body)),
            Stmt::Switch { cases, otherwise, .. } => {
                for (_, b) in cases { v.extend(collect_vars(b)); }
                v.extend(collect_vars(otherwise));
            }
            _ => {}
        }
    }
    v
}

impl Gen {
    fn line(&mut self, s: &str) {
        for _ in 0..self.indent { self.out.push_str("    "); }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn declare_vars(&mut self, skip: &[String]) {
        for v in self.vars.clone() {
            if !skip.contains(&v) {
                self.line(&format!("let mut {} = Matrix::zeros((0, 0));", ident(&v)));
            }
        }
    }

    fn validate_names(&self) -> TResult<()> {
        let mut names = BTreeSet::new();
        for name in &self.vars {
            if name.starts_with("__") || name == "ans"
                || name.strip_prefix("_p").is_some_and(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
                || self.funcs.keys().any(|function| ident(name) == format!("f_{function}"))
                || !names.insert(ident(name)) {
                return err(format!("variable name '{name}' may collide with generated Rust"));
            }
        }
        Ok(())
    }

    fn require_initialized(&self, name: &str) -> TResult<()> {
        if !self.initialized.contains(name) {
            return err(format!("variable '{name}' may be undefined"));
        }
        Ok(())
    }

    fn function(&mut self, f: &FuncDef) -> TResult<()> {
        let mut vars = collect_vars(&f.body);
        vars.extend(f.outputs.iter().cloned());
        vars.extend(f.params.iter().filter(|p| *p != "~").cloned());
        self.vars = vars;
        self.validate_names()?;
        self.initialized = f.params.iter().filter(|p| *p != "~").cloned().collect();
        let ret = match f.outputs.len() {
            0 => "()".to_string(),
            1 => "Matrix".to_string(),
            n => format!("({})", vec!["Matrix"; n].join(", ")),
        };
        let params: Vec<String> = f.params.iter().enumerate().map(|(i, p)| if p == "~" { format!("_p{i}: Matrix") } else { format!("mut {}: Matrix", ident(p)) }).collect();
        self.line(&format!("\nfn f_{}({}) -> R<{ret}> {{", f.name, params.join(", ")));
        self.indent += 1;
        self.line("let __frame = __Frame::enter()?;");
        self.in_function = Some(f.clone());
        let skip: Vec<String> = f.params.clone();
        self.declare_vars(&skip);
        self.block(&f.body)?;
        for output in &f.outputs { self.require_initialized(output)?; }
        let ret_expr = self.return_expr(f);
        self.line(&format!("Ok({ret_expr})"));
        self.in_function = None;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn return_expr(&self, f: &FuncDef) -> String {
        let names: Vec<String> = f.outputs.iter().map(|o| ident(o)).collect();
        match names.len() {
            0 => "()".into(),
            1 => names[0].clone(),
            _ => format!("({})", names.join(", ")),
        }
    }

    fn block(&mut self, stmts: &[Stmt]) -> TResult<()> {
        for s in stmts {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn next_id(&mut self) -> usize {
        self.counter += 1;
        self.counter
    }

    fn print_var(&mut self, name: &str) {
        self.line(&format!("print!(\"{{}}\", format::display_matrix({}, &{}));", lit(name), ident(name)));
    }

    fn stmt(&mut self, s: &Stmt) -> TResult<()> {
        match s {
            Stmt::Function(_) => return err("function definitions are only supported at the top level"),
            Stmt::Expr { expr, print } => self.expr_stmt(expr, *print)?,
            Stmt::Assign { targets, value, print } => self.assign(targets, value, *print)?,
            Stmt::If { branches, otherwise } => {
                let before = self.initialized.clone();
                let mut after = None::<BTreeSet<String>>;
                for (i, (cond, body)) in branches.iter().enumerate() {
                    self.initialized = before.clone();
                    let c = self.cond(cond)?;
                    self.line(&format!("{}if {c} {{", if i == 0 { "" } else { "} else " }));
                    self.indent += 1;
                    self.block(body)?;
                    after = Some(match after { Some(a) => a.intersection(&self.initialized).cloned().collect(), None => self.initialized.clone() });
                    self.indent -= 1;
                }
                self.initialized = before;
                if !otherwise.is_empty() {
                    self.line("} else {");
                    self.indent += 1;
                    self.block(otherwise)?;
                    self.indent -= 1;
                }
                if let Some(after) = after {
                    self.initialized = after.intersection(&self.initialized).cloned().collect();
                }
                self.line("}");
            }
            Stmt::While { cond, body } => {
                let c = self.cond(cond)?;
                let before = self.initialized.clone();
                let label = format!("__loop{}", self.next_id());
                self.line(&format!("'{label}: while {c} {{"));
                self.indent += 1;
                self.loops.push((label, None));
                self.block(body)?;
                self.loops.pop();
                self.initialized = before;
                self.indent -= 1;
                self.line("}");
            }
            Stmt::DoUntil { body, cond } => {
                let before = self.initialized.clone();
                let id = self.next_id();
                let label = format!("__do{id}");
                let loop_label = format!("__loop{id}");
                self.line(&format!("'{loop_label}: loop {{"));
                self.indent += 1;
                self.line(&format!("'{label}: {{"));
                self.indent += 1;
                self.loops.push((loop_label.clone(), Some(label)));
                self.block(body)?;
                self.loops.pop();
                self.indent -= 1;
                self.line("}");
                self.initialized = before;
                let c = self.cond(cond)?;
                self.line(&format!("if {c} {{ break '{loop_label}; }}"));
                self.indent -= 1;
                self.line("}");
            }
            Stmt::For { var, range, body } => {
                let id = self.next_id();
                let label = format!("__loop{id}");
                let r = self.expr(range)?;
                let before = self.initialized.clone();
                self.line("{");
                self.indent += 1;
                self.line(&format!("let __range{id} = {r};"));
                self.line(&format!("if __range{id}.is_empty() {{ {} = __range{id}.clone(); }}", ident(&var.name)));
                self.line(&format!("'{label}: for __j{id} in 0..(if __range{id}.is_empty() {{ 0 }} else {{ __range{id}.ncols() }}) {{"));
                self.indent += 1;
                self.line(&format!("{} = rustmatic::column(&__range{id}, __j{id});", ident(&var.name)));
                self.initialized.insert(var.name.clone());
                self.loops.push((label, None));
                self.block(body)?;
                self.loops.pop();
                self.initialized = before;
                self.initialized.insert(var.name.clone());
                self.indent -= 1;
                self.line("}");
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Switch { subject, cases, otherwise } => {
                let id = self.next_id();
                let subj = self.expr(subject)?;
                let before = self.initialized.clone();
                let mut after = None::<BTreeSet<String>>;
                self.line("{");
                self.indent += 1;
                self.line(&format!("let __s{id} = {subj};"));
                for (i, (labels, body)) in cases.iter().enumerate() {
                    self.initialized = before.clone();
                    let conds: Vec<String> = labels
                        .iter()
                        .map(|l| self.expr(l).map(|e| format!("{{ let __label = {e}; __s{id}.len() == 1 && __label.len() == 1 && __s{id}[[0, 0]] == __label[[0, 0]] }}")))
                        .collect::<TResult<_>>()?;
                    self.line(&format!("{}if {} {{", if i == 0 { "" } else { "} else " }, conds.join(" || ")));
                    self.indent += 1;
                    self.block(body)?;
                    after = Some(match after { Some(a) => a.intersection(&self.initialized).cloned().collect(), None => self.initialized.clone() });
                    self.indent -= 1;
                }
                self.initialized = before;
                if cases.is_empty() {
                    self.line("{");
                } else {
                    self.line("} else {");
                }
                self.indent += 1;
                self.block(otherwise)?;
                if let Some(after) = after {
                    self.initialized = after.intersection(&self.initialized).cloned().collect();
                }
                self.indent -= 1;
                self.line("}");
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Try { .. } => return err("try/catch is not supported"),
            Stmt::Break => match self.loops.last() {
                Some((label, _)) => self.line(&format!("break '{label};")),
                None => return err("break outside a loop"),
            },
            Stmt::Continue => match self.loops.last() {
                Some((_, Some(label))) => self.line(&format!("break '{label};")),
                Some((label, None)) => self.line(&format!("continue '{label};")),
                None => return err("continue outside a loop"),
            },
            Stmt::Return => match self.in_function.clone() {
                Some(f) => {
                    for output in &f.outputs { self.require_initialized(output)?; }
                    let r = self.return_expr(&f); self.line(&format!("return Ok({r});"));
                }
                None => self.line("return Ok(());"),
            },
            Stmt::Command { name, args } => self.command(name, args)?,
        }
        Ok(())
    }

    fn command(&mut self, name: &str, args: &[String]) -> TResult<()> {
        match name {
            "hold" | "grid" | "axis" => {
                let words: Vec<Expr> = args.iter().map(|a| Expr::Str(a.clone())).collect();
                self.plot_generic(name, &words)?;
            }
            "clc" | "more" | "pkg" => {}
            n => return err(handle_unsupported(n)),
        }
        Ok(())
    }

    fn assign(&mut self, targets: &[LValue], value: &Expr, print: bool) -> TResult<()> {
        if targets.len() == 1 {
            let t = &targets[0];
            if !t.chain.is_empty() { return err("cell and struct assignments are not supported"); }
            let rhs = self.expr(value)?;
            match &t.indices {
                None => self.line(&format!("{} = {rhs};", ident(&t.name))),
                Some(idx) => {
                    let args = self.index_args(&t.name, idx)?;
                    self.line(&format!("{0} = index::set(&{0}, &[{args}], &{rhs})?;", ident(&t.name)));
                }
            }
            self.initialized.insert(t.name.clone());
            if print { self.print_var(&t.name); }
            return Ok(());
        }
        let Expr::Index(base, args) = value else { return err("multiple assignment requires a function call on the right-hand side") };
        let Expr::Ident(fname) = &**base else { return err("multiple assignment requires a function call on the right-hand side") };
        if targets.iter().any(|t| t.indices.is_some() || !t.chain.is_empty()) { return err("indexed targets in multiple assignment are not supported"); }
        let id = self.next_id();
        if let Some(sig) = self.funcs.get(fname).cloned() {
            if targets.len() > sig.outputs { return err(format!("{fname} returns {} value(s)", sig.outputs)); }
            let call = self.user_call(fname, args)?;
            self.line(&format!("let __t{id} = {call};"));
            for (i, t) in targets.iter().enumerate() {
                if t.name != "~" { self.line(&format!("{} = __t{id}.{i};", ident(&t.name))); }
            }
        } else {
            if COMPLEX_BUILTINS.contains(&fname.as_str()) { return err(COMPLEX_UNSUPPORTED); }
            if unsupported_builtin(fname) || (fname == "mode" && targets.len() > 2) { return err(handle_unsupported(fname)); }
            let a = self.matrix_args(args)?;
            self.line(&format!("let mut __r{id} = __call({}, &[{a}], {})?.into_iter();", lit(fname), targets.len()));
            for t in targets {
                if t.name == "~" {
                    self.line(&format!("__r{id}.next();"));
                } else {
                    self.line(&format!("{} = __r{id}.next().ok_or_else(|| rustmatic::Error::new(\"element number undefined in return list\"))?;", ident(&t.name)));
                }
            }
        }
        self.initialized.extend(targets.iter().filter(|t| t.name != "~").map(|t| t.name.clone()));
        if print {
            for t in targets.iter().filter(|t| t.name != "~") { self.print_var(&t.name); }
        }
        Ok(())
    }

    fn expr_stmt(&mut self, e: &Expr, print: bool) -> TResult<()> {
        if let Expr::Index(base, args) = e {
            if let Expr::Ident(name) = &**base {
                if !self.vars.contains(name) && self.io_call(name, args)? {
                    return Ok(());
                }
            }
        }
        if let Expr::Ident(name) = e {
            if self.vars.contains(name) {
                self.require_initialized(name)?;
                if print { self.print_var(name); }
                return Ok(());
            }
            if self.io_call(name, &[])? { return Ok(()); }
        }
        let v = self.expr_or_void(e)?;
        if print {
            if let Some(v) = v {
                self.line(&format!("let ans = {v};"));
                self.line("print!(\"{}\", format::display_matrix(\"ans\", &ans));");
            }
        } else if let Some(v) = v {
            self.line(&format!("let _ = {v};"));
        }
        Ok(())
    }

    /// Like `expr`, but user functions without outputs yield no value.
    fn expr_or_void(&mut self, e: &Expr) -> TResult<Option<String>> {
        if let Expr::Index(base, args) = e {
            if let Expr::Ident(name) = &**base {
                if let Some(sig) = self.funcs.get(name).cloned() {
                    if !self.vars.contains(name) && sig.outputs == 0 {
                        let call = self.user_call(name, args)?;
                        self.line(&format!("{call};"));
                        return Ok(None);
                    }
                }
            }
        }
        if let Expr::Ident(name) = e {
            if let Some(sig) = self.funcs.get(name).cloned() {
                if !self.vars.contains(name) && sig.outputs == 0 {
                    let call = self.user_call(name, &[])?;
                    self.line(&format!("{call};"));
                    return Ok(None);
                }
            }
        }
        self.expr(e).map(Some)
    }

    fn user_call(&mut self, name: &str, args: &[Expr]) -> TResult<String> {
        let sig = self.funcs[name].clone();
        if args.len() != sig.params {
            return err(format!("{name} expects {} argument(s); the transpiler requires all of them", sig.params));
        }
        let a: Vec<String> = args.iter().map(|a| self.expr(a)).collect::<TResult<_>>()?;
        Ok(format!("f_{name}({})?", a.join(", ")))
    }

    fn matrix_args(&mut self, args: &[Expr]) -> TResult<String> {
        Ok(args.iter().map(|a| self.expr(a)).collect::<TResult<Vec<_>>>()?.join(", "))
    }

    fn str_arg(&self, e: &Expr, what: &str) -> TResult<String> {
        match e {
            Expr::Str(s) => Ok(lit(s)),
            _ => err(format!("{what} must be a string literal")),
        }
    }

    /// `FmtArg` vector expression for printf-style arguments.
    fn fmt_args(&mut self, args: &[Expr]) -> TResult<String> {
        if args.is_empty() { return Ok("&[]".into()); }
        let mut s = String::from("&{ let mut __a: Vec<FmtArg> = Vec::new(); ");
        for a in args {
            match a {
                Expr::Str(t) => s.push_str(&format!("__a.push(FmtArg::Str({}.to_string())); ", lit(t))),
                other => s.push_str(&format!("__a.extend(format::matrix_args(&{})); ", self.expr(other)?)),
            }
        }
        s.push_str("__a }");
        Ok(s)
    }

    /// Emits I/O and plotting builtins. Returns false if `name` is not one of them.
    fn io_call(&mut self, name: &str, args: &[Expr]) -> TResult<bool> {
        if IO_ONLY_BUILTINS.contains(&name) {
            return err(handle_unsupported(name));
        }
        if matches!(name, "fprintf" | "fputs" | "fdisp") && args.len() >= 2 && !matches!(&args[0], Expr::Num(f) if *f == 1.0 || *f == 2.0) && !matches!(&args[0], Expr::Str(_)) {
            return err(format!("{name} to a file is not supported by the transpiler"));
        }
        match name {
            "disp" | "display" => {
                let Some(a) = args.first() else { return err("disp requires an argument") };
                match a {
                    Expr::Str(s) => self.line(&format!("println!(\"{{}}\", {});", lit(s))),
                    other => { let e = self.expr(other)?; self.line(&format!("print!(\"{{}}\", format::disp_matrix(&{e}));")); }
                }
            }
            "printf" | "fprintf" => {
                let mut rest = args;
                let mut to_stderr = false;
                if name == "fprintf" && rest.len() >= 2 {
                    if let (Expr::Num(fid), Expr::Str(_)) = (&rest[0], &rest[1]) { to_stderr = *fid == 2.0; rest = &rest[1..]; }
                }
                let Some(f) = rest.first() else { return err(format!("{name} requires a format")) };
                let fmt = self.str_arg(f, "printf format")?;
                let a = self.fmt_args(&rest[1..])?;
                let mac = if to_stderr { "eprint" } else { "print" };
                self.line(&format!("{mac}!(\"{{}}\", format::sprintf({fmt}, {a}));"));
            }
            "error" => {
                let Some(f) = args.first() else { return err("error requires a message") };
                if let (Expr::Str(id), true) = (f, args.len() > 1) {
                    if id.contains(':') && !id.contains(char::is_whitespace) {
                        return err("error identifiers are not supported by the numeric backend");
                    }
                }
                let fmt = self.str_arg(f, "error message")?;
                let a = self.fmt_args(&args[1..])?;
                self.line(&format!("return Err(rustmatic::Error::new(format::sprintf({fmt}, {a})));"));
            }
            "fplot" => return err("fplot is not supported by the transpiler (function handles)"),
            "figure" | "close" => return err(format!("{name} is not supported by the numeric backend")),
            n if rustmatic::plot::FUNCTIONS.contains(&n) => self.plot_generic(n, args)?,
            "clc" | "more" | "fflush" | "pause" | "pkg" => {}
            "format" | "clear" => return err(format!("{name} is not supported by the numeric backend")),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Emits a statement-level plotting call through `plot::call`, which validates the
    /// arguments (line specs, property/value pairs, options) at run time.
    fn plot_generic(&mut self, name: &str, args: &[Expr]) -> TResult<()> {
        let mut parts = Vec::with_capacity(args.len());
        for a in args {
            parts.push(match a {
                Expr::Str(s) => format!("plot::PlotArg::Str({}.to_string())", lit(s)),
                Expr::Cell(rows) => {
                    let labels = rows.iter().flatten().map(|e| match e {
                        Expr::Str(s) => Ok(format!("{}.to_string()", lit(s))),
                        _ => err(format!("{name}: cell array arguments must contain string literals")),
                    });
                    format!("plot::PlotArg::List(vec![{}])", labels.collect::<TResult<Vec<_>>>()?.join(", "))
                }
                Expr::FuncHandle(_) | Expr::AnonFn(..) => return err(format!("{name}: function handle arguments are not supported by the transpiler")),
                other => format!("plot::PlotArg::Num({})", self.expr(other)?),
            });
        }
        self.line(&format!("plot::call({}, &[{}], 0)?;", lit(name), parts.join(", ")));
        Ok(())
    }

    fn index_args(&mut self, var: &str, idx: &[Expr]) -> TResult<String> {
        let n = idx.len();
        let mut out = vec![];
        for (pos, a) in idx.iter().enumerate() {
            if matches!(a, Expr::Colon) {
                out.push("Arg::All".to_string());
            } else {
                self.end_ctx.push((var.to_string(), pos, n));
                let e = self.expr(a);
                self.end_ctx.pop();
                out.push(format!("Arg::Val(&{})", e?));
            }
        }
        Ok(out.join(", "))
    }

    fn cond(&mut self, e: &Expr) -> TResult<String> {
        Ok(match e {
            Expr::Binary(BinOp::AndAnd, a, b) => format!("({} && {})", self.cond(a)?, self.cond(b)?),
            Expr::Binary(BinOp::OrOr, a, b) => format!("({} || {})", self.cond(a)?, self.cond(b)?),
            other => format!("rustmatic::is_true(&{})", self.expr(other)?),
        })
    }

    fn num(x: f64) -> String {
        if x.is_infinite() { return if x > 0.0 { "f64::INFINITY".into() } else { "f64::NEG_INFINITY".into() }; }
        if x.is_nan() { return "f64::NAN".into(); }
        format!("{x:?}")
    }

    fn scalar_of(&mut self, e: &Expr) -> TResult<String> {
        Ok(format!("rustmatic::as_scalar(&{})?", self.expr(e)?))
    }

    /// Rust expression of type `Matrix` for `e`.
    fn expr(&mut self, e: &Expr) -> TResult<String> {
        Ok(match e {
            Expr::Imag(_) => return err(COMPLEX_UNSUPPORTED),
            Expr::Num(n) => format!("rustmatic::scalar({})", Self::num(*n)),
            Expr::Str(_) => return err("string values are only supported as arguments to disp/printf/plot-style calls"),
            Expr::Ident(n) if self.vars.contains(n) => {
                self.require_initialized(n)?;
                format!("{}.clone()", ident(n))
            }
            Expr::Ident(n) => match self.funcs.get(n).cloned() {
                Some(sig) if sig.outputs >= 1 => self.value_call(n, &[])?,
                Some(_) => return err(format!("{n} does not return a value")),
                None if COMPLEX_BUILTINS.contains(&n.as_str()) => return err(COMPLEX_UNSUPPORTED),
                None if unsupported_builtin(n) => return err(handle_unsupported(n)),
                None => format!("__call1({}, &[])?", lit(n)),
            },
            Expr::Colon => return err("a bare ':' is only valid inside an index"),
            Expr::End => match self.end_ctx.last() {
                Some((v, pos, n)) => format!("rustmatic::scalar(index::end_value(&{}, {pos}, {n}))", ident(v)),
                None => return err("'end' outside of an index"),
            },
            Expr::Unary(op, a) => {
                let a = self.expr(a)?;
                match op { UnOp::Neg => format!("ops::neg(&{a})"), UnOp::Plus => a, UnOp::Not => format!("ops::not(&{a})") }
            }
            Expr::Binary(BinOp::AndAnd, ..) | Expr::Binary(BinOp::OrOr, ..) => format!("ops::from_bool({})", self.cond(e)?),
            Expr::Binary(BinOp::Pow | BinOp::EPow, _, b) if !integer_literal(b) => {
                return err("powers with non-integer-literal exponents may produce complex values");
            }
            Expr::Binary(op, a, b) => {
                let f = match op {
                    BinOp::Add => "add", BinOp::Sub => "sub", BinOp::Mul => "mul", BinOp::Div => "div", BinOp::LDiv => "ldiv",
                    BinOp::Pow => "mpow", BinOp::EMul => "emul", BinOp::EDiv => "ediv", BinOp::EPow => "epow",
                    BinOp::Eq => "eq", BinOp::Ne => "ne", BinOp::Lt => "lt", BinOp::Le => "le", BinOp::Gt => "gt", BinOp::Ge => "ge",
                    BinOp::And => "and", BinOp::Or => "or",
                    BinOp::ELDiv => return Ok(format!("ops::ediv(&{}, &{})?", self.expr(b)?, self.expr(a)?)),
                    BinOp::AndAnd | BinOp::OrOr => unreachable!(),
                };
                format!("ops::{f}(&{}, &{})?", self.expr(a)?, self.expr(b)?)
            }
            Expr::Transpose(a, _) => format!("ops::transpose(&{})", self.expr(a)?),
            Expr::Range(a, step, b) => {
                let start = self.scalar_of(a)?;
                let step = match step { Some(s) => self.scalar_of(s)?, None => "1.0".into() };
                format!("rustmatic::range({start}, {step}, {})", self.scalar_of(b)?)
            }
            Expr::Index(base, args) => {
                if let Expr::Ident(name) = &**base {
                    if self.vars.contains(name) {
                        self.require_initialized(name)?;
                        let a = self.index_args(name, args)?;
                        format!("index::get(&{}, &[{a}])?", ident(name))
                    } else {
                        self.value_call(name, args)?
                    }
                } else {
                    let id = self.next_id();
                    let temp = format!("__index_base{id}");
                    let value = self.expr(base)?;
                    let a = self.index_args(&temp, args)?;
                    format!("{{ let {temp} = {value}; index::get(&{temp}, &[{a}])? }}")
                }
            }
            Expr::Field(..) | Expr::DynField(..) => return err("struct fields are not supported"),
            Expr::Cell(_) | Expr::CellIndex(..) => return err("cell arrays are not supported"),
            Expr::FuncHandle(_) | Expr::AnonFn(..) => return err("function handles and anonymous functions are not supported"),
            Expr::Matrix(rows) => {
                if rows.is_empty() { return Ok("Matrix::zeros((0, 0))".into()); }
                let mut parts = vec![];
                for r in rows {
                    let items: Vec<String> = r.iter().map(|x| self.expr(x)).collect::<TResult<_>>()?;
                    parts.push(format!("rustmatic::hcat(&[{}])?", items.join(", ")));
                }
                if parts.len() == 1 { parts.remove(0) } else { format!("rustmatic::vcat(&[{}])?", parts.join(", ")) }
            }
        })
    }

    fn value_call(&mut self, name: &str, args: &[Expr]) -> TResult<String> {
        if let Some(sig) = self.funcs.get(name).cloned() {
            if sig.outputs == 0 { return err(format!("{name} does not return a value")); }
            let c = self.user_call(name, args)?;
            return Ok(if sig.outputs == 1 { c } else { format!("{c}.0") });
        }
        if COMPLEX_BUILTINS.contains(&name) {
            return err(COMPLEX_UNSUPPORTED);
        }
        if unsupported_builtin(name) || matches!(name, "rat" | "rats") {
            return err(handle_unsupported(name));
        }
        if let ("conv", [a, b, Expr::Str(shape)]) = (name, args) {
            return Ok(format!("rustmatic::polynomial_options::conv_shape(&{}, &{}, {})?", self.expr(a)?, self.expr(b)?, lit(shape)));
        }
        if args.iter().any(|a| matches!(a, Expr::Str(_))) {
            return err(format!("string arguments to '{name}' are not supported"));
        }
        let a = self.matrix_args(args)?;
        Ok(format!("__call1({}, &[{a}])?", lit(name)))
    }
}
