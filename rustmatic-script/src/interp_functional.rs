//! Function-handle builtins (`feval`, `func2str`, `str2func`, `arrayfun`, `bsxfun`, ...) and
//! numeric functionals that call script handles from core algorithms: root finding,
//! minimization, quadrature and ODE solvers.

use super::*;
use rustmatic::{ode, optimize, quadrature};

/// Converts a script error raised inside a callback into a core error so it can travel
/// through the closure-based algorithms in `rustmatic` (and back, losslessly).
pub(super) fn to_core(e: ScriptError) -> rustmatic::Error {
    rustmatic::Error::new(e.message)
}

pub(super) fn real_scalar(v: Value, fname: &str) -> rustmatic::Result<f64> {
    match v {
        Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]]),
        Value::Cx(_) => Err(rustmatic::Error::new(format!("{fname}: complex function values are not supported"))),
        _ => Err(rustmatic::Error::new(format!("{fname}: function must return a real scalar"))),
    }
}

pub(super) fn real_matrix(v: Value, fname: &str) -> rustmatic::Result<Matrix> {
    match v {
        Value::Num(m) => Ok(m),
        Value::Cx(_) => Err(rustmatic::Error::new(format!("{fname}: complex function values are not supported"))),
        _ => Err(rustmatic::Error::new(format!("{fname}: function must return a real numeric value"))),
    }
}

fn values(v: Value, n: usize, fname: &str) -> rustmatic::Result<Vec<f64>> {
    let m = real_matrix(v, fname)?;
    if m.len() != n {
        return Err(rustmatic::Error::new(format!("{fname}: integrand F must return a single, real-valued vector of the same size as the input")));
    }
    Ok(column_major(&m))
}

/// Elements of a matrix in Octave's column-major linear order.
pub(super) fn column_major(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

fn scalar_arg(v: &Value, fname: &str, what: &str) -> RResult<f64> {
    match v {
        Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]]),
        _ => Err(ScriptError::runtime(format!("{fname}: {what} must be a real scalar"))),
    }
}

pub(super) fn real_arg(v: &Value, fname: &str) -> RResult<Matrix> {
    match v {
        Value::Num(m) => Ok(m.clone()),
        Value::Cx(_) => Err(ScriptError::runtime(format!("{fname}: complex arguments are not supported"))),
        Value::Str(_) => Err(ScriptError::runtime(format!("{fname}: string arguments are not supported"))),
        Value::Func(_) => Err(ScriptError::runtime(format!("{fname}: wrong type argument 'function handle'"))),
        other => Err(ScriptError::runtime(format!("{fname}: wrong type argument '{}'", super::cells::type_desc(other)))),
    }
}

/// Parses trailing `'Name', value` pairs; returns lower-cased names with their values.
fn name_value_pairs(args: &[Value], fname: &str) -> RResult<Vec<(String, Value)>> {
    if args.len() % 2 != 0 {
        return Err(ScriptError::runtime(format!("{fname}: property/value options must occur in pairs")));
    }
    args.chunks(2)
        .map(|p| match &p[0] {
            Value::Str(s) => Ok((s.to_ascii_lowercase(), p[1].clone())),
            _ => Err(ScriptError::runtime(format!("{fname}: property names must be strings"))),
        })
        .collect()
}

pub(super) fn class_name(v: &Value) -> &'static str {
    match v {
        Value::Num(_) | Value::Cx(_) => "double",
        Value::Str(_) => "char",
        Value::Func(_) => "function_handle",
        Value::Cell(_) => "cell",
        Value::Struct(_) => "struct",
    }
}

/// The expression behind an operator's function name (`plus(a, b)` is `a + b`), using
/// parameters `__op0`, `__op1`; `None` when `name` is not an operator function of that arity.
fn operator_expr(name: &str, nargs: usize) -> Option<Expr> {
    let p = |k: usize| Box::new(Expr::Ident(format!("__op{k}")));
    let bin = match name {
        "plus" => BinOp::Add, "minus" => BinOp::Sub, "times" => BinOp::EMul, "rdivide" => BinOp::EDiv, "ldivide" => BinOp::ELDiv,
        "mtimes" => BinOp::Mul, "mrdivide" => BinOp::Div, "mldivide" => BinOp::LDiv, "power" => BinOp::EPow, "mpower" => BinOp::Pow,
        "eq" => BinOp::Eq, "ne" => BinOp::Ne, "lt" => BinOp::Lt, "le" => BinOp::Le, "gt" => BinOp::Gt, "ge" => BinOp::Ge,
        "and" => BinOp::And, "or" => BinOp::Or,
        _ => {
            if nargs != 1 { return None; }
            return match name {
                "uminus" => Some(Expr::Unary(UnOp::Neg, p(0))),
                "uplus" => Some(Expr::Unary(UnOp::Plus, p(0))),
                "not" => Some(Expr::Unary(UnOp::Not, p(0))),
                "transpose" => Some(Expr::Transpose(p(0), false)),
                "ctranspose" => Some(Expr::Transpose(p(0), true)),
                _ => None,
            };
        }
    };
    (nargs == 2).then(|| Expr::Binary(bin, p(0), p(1)))
}

/// Octave's continued-fraction text for `rat(x)`: `[3, 7, 16]` becomes `3 + 1/(7 + 1/16)`;
/// a negative final term is parenthesised, as in `1 + 1/(-4)`.
fn rat_string(terms: &[f64]) -> String {
    let int = |t: f64| if t.is_nan() { "NaN".to_string() } else { format!("{}", t as i64) };
    let Some((&first, rest)) = terms.split_first() else { return String::new() };
    let mut s = int(first);
    let n = rest.len();
    for (k, &t) in rest.iter().enumerate() {
        let last = k + 1 == n;
        if last && t >= 0.0 { s += &format!(" + 1/{}", int(t)); } else { s += &format!(" + 1/({}", int(t)); }
    }
    let opens = if rest.last().is_some_and(|&t| t >= 0.0) { n - 1 } else { n };
    s + &")".repeat(opens)
}

/// Builtins that accept or produce function handles and therefore bypass the numeric guards.
pub(super) const FUNCTIONAL_BUILTINS: &[&str] = &[
    "feval", "func2str", "str2func", "is_function_handle", "class", "isa", "arrayfun", "bsxfun", "fzero", "fminbnd", "fminsearch",
    "fminunc", "fsolve", "lsqnonneg", "quad", "quadgk", "quadl", "quadv", "integral", "dblquad", "triplequad", "integral2", "ode45",
    "ode23", "plus", "minus", "times", "rdivide", "ldivide", "mtimes", "mrdivide", "mldivide", "power", "mpower", "eq", "ne", "lt",
    "le", "gt", "ge", "and", "or", "not", "uminus", "uplus", "transpose", "ctranspose", "rat", "rats",
];

impl Interpreter {
    /// Resolves a function argument given as a handle or a function name.
    pub(super) fn handle_arg(&mut self, v: &Value, fname: &str) -> RResult<Rc<Handle>> {
        match v {
            Value::Func(h) => Ok(h.clone()),
            Value::Str(s) if s.trim_start().starts_with('@') => self.str2func(s),
            Value::Str(s) => Ok(Rc::new(Handle::Named(s.clone()))),
            _ => Err(ScriptError::runtime(format!("{fname}: FCN must be a function handle or name"))),
        }
    }

    fn str2func(&mut self, s: &str) -> RResult<Rc<Handle>> {
        let s = s.trim();
        if !s.starts_with('@') {
            return Ok(Rc::new(Handle::Named(s.to_string())));
        }
        let stmts = crate::parser::parse(s)?;
        match stmts.as_slice() {
            [Stmt::Expr { expr: Expr::AnonFn(params, body), .. }] => {
                Ok(Rc::new(Handle::Anon { params: params.clone(), body: (**body).clone(), captured: vec![] }))
            }
            [Stmt::Expr { expr: Expr::FuncHandle(n), .. }] => Ok(Rc::new(Handle::Named(n.clone()))),
            _ => Err(ScriptError::runtime("str2func: invalid function string")),
        }
    }

    /// Handle-aware builtins and callback-driven numerics. Returns `None` for other names.
    pub(super) fn call_functional(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
        let one = |v: Value| Ok(Some(vec![v]));
        match name {
            "feval" => {
                let f = args.first().ok_or_else(bad)?;
                let h = self.handle_arg(f, name)?;
                Ok(Some(self.call_handle(&h, args[1..].to_vec(), nargout)?))
            }
            "func2str" => match args {
                [Value::Func(h)] => one(Value::Str(h.text())),
                _ => Err(ScriptError::runtime("func2str: FCN_HANDLE argument must be a valid function handle")),
            },
            "str2func" => match args {
                [Value::Str(s)] | [Value::Str(s), _] => one(Value::Func(self.str2func(s)?)),
                _ => Err(ScriptError::runtime("str2func: FCN_NAME must be a string")),
            },
            "is_function_handle" => match args {
                [v] => one(Value::num(matches!(v, Value::Func(_)) as u8 as f64)),
                _ => Err(bad()),
            },
            "class" => match args {
                [v] => one(Value::Str(class_name(v).into())),
                _ => Err(bad()),
            },
            "isa" => match args {
                [v, Value::Str(c)] => {
                    let cls = class_name(v);
                    let numeric = matches!(v, Value::Num(_) | Value::Cx(_));
                    let r = c == cls || (numeric && matches!(c.as_str(), "numeric" | "float"));
                    one(Value::num(r as u8 as f64))
                }
                _ => Err(bad()),
            },
            "arrayfun" => self.arrayfun(args, nargout).map(Some),
            "bsxfun" => self.bsxfun(args).map(Some),
            "fzero" | "fminbnd" | "fminsearch" | "fminunc" | "fsolve" => self.optimizer(name, args, nargout).map(Some),
            "lsqnonneg" => {
                if !(2..=3).contains(&args.len()) || nargout > 3 { return Err(bad()); }
                let (c, d) = (real_arg(&args[0], name)?, real_arg(&args[1], name)?);
                let (x, resnorm, residual) = optimize::lsqnonneg(&c, &d)?;
                Ok(Some(vec![Value::Num(x), Value::num(resnorm), Value::Num(residual)]))
            }
            "quad" | "quadgk" | "quadl" | "quadv" | "integral" | "dblquad" | "triplequad" | "integral2" => {
                self.quadrature(name, args, nargout).map(Some)
            }
            "ode45" | "ode23" => self.ode(name, args, nargout).map(Some),
            _ if operator_expr(name, args.len()).is_some() => {
                let body = operator_expr(name, args.len()).unwrap();
                let params = (0..args.len()).map(|k| format!("__op{k}")).collect();
                let h = Handle::Anon { params, body, captured: vec![] };
                Ok(Some(self.call_handle(&h, args.to_vec(), nargout.max(1))?))
            }
            "lookup" | "issorted" | "moment" | "accumarray" if args.iter().any(|a| matches!(a, Value::Str(_) | Value::Func(_))) => {
                self.string_option_forms(name, args, nargout)
            }
            "gammainc" | "betainc" | "betaincinv" | "legendre" if matches!(args.last(), Some(Value::Str(_))) => {
                use rustmatic::special_functions as sf;
                let Some((Value::Str(opt), rest)) = args.split_last() else { unreachable!() };
                let m = rest.iter().map(|a| real_arg(a, name)).collect::<RResult<Vec<_>>>()?;
                if nargout > 1 { return Err(bad()); }
                let upper = || match opt.to_ascii_lowercase().as_str() {
                    "upper" => Ok(true),
                    "lower" => Ok(false),
                    _ => Err(ScriptError::runtime(format!("{name}: invalid value for TAIL: '{opt}'"))),
                };
                let r = match (name, m.as_slice()) {
                    ("gammainc", [x, a]) => sf::gammainc_tail(x, a, upper()?)?,
                    ("betainc", [x, a, b]) => sf::betainc_tail(x, a, b, upper()?)?,
                    ("betaincinv", [y, a, b]) => sf::betaincinv_tail(y, a, b, upper()?)?,
                    ("legendre", [n, x]) => sf::legendre_norm(n, x, &opt.to_ascii_lowercase())?,
                    _ => return Err(bad()),
                };
                one(Value::Num(r))
            }
            "rats" => match args {
                [x] | [x, _] => {
                    let len = match args.get(1) { Some(v) => Some(scalar_arg(v, name, "LEN")? as usize), None => None };
                    one(Value::Str(rustmatic::elementwise_more::rats_string(&real_arg(x, name)?, len)))
                }
                _ => Err(bad()),
            },
            "rat" if nargout <= 1 => match args {
                [x] | [x, _] => {
                    let x = real_arg(x, name)?;
                    if x.len() != 1 { return Err(ScriptError::runtime("rat: string output is only supported for scalar X")); }
                    let v = x[[0, 0]];
                    let tol = match args.get(1) { Some(t) => scalar_arg(t, name, "TOL")?, None => 1e-6 * v.abs() };
                    one(Value::Str(rat_string(&rustmatic::elementwise_more::rat_terms(v, tol))))
                }
                _ => Err(bad()),
            },
            _ => {
                if args.iter().any(|a| matches!(a, Value::Func(_))) {
                    return match name {
                        "isnumeric" | "ischar" | "isreal" | "islogical" | "iscell" | "isstruct" | "iscomplex" | "isempty" => one(Value::num(0.0)),
                        "isscalar" | "numel" => one(Value::num(1.0)),
                        "disp" | "display" | "fdisp" | "printf" | "fprintf" | "sprintf" => Ok(None),
                        _ => Err(ScriptError::runtime(format!("{name}: wrong type argument 'function handle'"))),
                    };
                }
                Ok(None)
            }
        }
    }

    /// String-option and handle forms of core functions whose numeric forms go through
    /// `builtin::call`: `lookup(t, y, opt)`, `issorted(v, mode)`/`issorted(A, 'rows'[, mode])`,
    /// `moment(x, p, type[, dim])` and `accumarray(subs, vals, sz, fcn[, fill])`.
    fn string_option_forms(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        use rustmatic::array_utils as au;
        let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
        if nargout > 1 { return Err(bad()); }
        let num = |v: Value| Ok(Some(vec![v]));
        let dim_of = |v: &Value| -> RResult<usize> {
            let d = scalar_arg(v, name, "DIM")?;
            if d >= 1.0 && d.fract() == 0.0 { Ok(d as usize) } else { Err(ScriptError::runtime(format!("{name}: DIM must be a valid dimension"))) }
        };
        match (name, args) {
            ("lookup", [t, y, Value::Str(o)]) => num(Value::Num(au::lookup_opts(&real_arg(t, name)?, &real_arg(y, name)?, o)?)),
            ("issorted", [a, Value::Str(m)]) if m.eq_ignore_ascii_case("rows") => {
                num(Value::num(au::issorted_rows(&real_arg(a, name)?, "ascend")? as u8 as f64))
            }
            ("issorted", [a, Value::Str(r), Value::Str(m)]) if r.eq_ignore_ascii_case("rows") => {
                num(Value::num(au::issorted_rows(&real_arg(a, name)?, m)? as u8 as f64))
            }
            ("issorted", [a, Value::Str(m)]) => num(Value::num(au::issorted_mode(&real_arg(a, name)?, m)? as u8 as f64)),
            ("moment", [x, p, Value::Str(t)]) => {
                num(Value::Num(au::moment_type(&real_arg(x, name)?, scalar_arg(p, name, "P")?, t, None)?))
            }
            ("moment", [x, p, Value::Str(t), d]) | ("moment", [x, p, d, Value::Str(t)]) => {
                num(Value::Num(au::moment_type(&real_arg(x, name)?, scalar_arg(p, name, "P")?, t, Some(dim_of(d)?))?))
            }
            ("accumarray", [subs, vals, sz, f, rest @ ..]) if rest.len() <= 1 => {
                let subs = real_arg(subs, name)?;
                let vals = real_arg(vals, name)?;
                let sz = real_arg(sz, name)?;
                let sz = if sz.is_empty() {
                    None
                } else {
                    let v = column_major(&sz);
                    let ok = |x: f64| x >= 0.0 && x.fract() == 0.0 && x.is_finite();
                    if v.len() != 2 || !v.iter().all(|&x| ok(x)) {
                        return Err(ScriptError::runtime("accumarray: SZ must be a 2-element vector of non-negative integers"));
                    }
                    Some((v[0] as usize, v[1] as usize))
                };
                let fill = match rest.first() {
                    Some(v) if v.matrix().is_empty() => 0.0,
                    Some(v) => scalar_arg(v, name, "FILLVAL")?,
                    None => 0.0,
                };
                let h = match f {
                    Value::Num(m) if m.is_empty() => None,
                    other => Some(self.handle_arg(other, name)?),
                };
                let r = match h {
                    None => au::accumarray_with(&subs, &vals, sz, None::<fn(&[f64]) -> rustmatic::Result<f64>>, fill)?,
                    Some(h) => {
                        let reducer = |g: &[f64]| -> rustmatic::Result<f64> {
                            let col = Matrix::from_shape_vec((g.len(), 1), g.to_vec()).map_err(|e| rustmatic::Error::new(e.to_string()))?;
                            let v = self.call_handle1(&h, vec![Value::Num(col)]).map_err(to_core)?;
                            real_scalar(v, name)
                        };
                        au::accumarray_with(&subs, &vals, sz, Some(reducer), fill)?
                    }
                };
                num(Value::Num(r))
            }
            _ => Err(bad()),
        }
    }

    /// `arrayfun(f, A, ..., 'UniformOutput', tf, 'ErrorHandler', h)`, iterating in column-major order.
    fn arrayfun(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let (pos, opts) = cells::split_options(args, &["UniformOutput", "ErrorHandler"]);
        if pos.len() < 2 {
            return Err(ScriptError::runtime("Invalid call to arrayfun"));
        }
        let h = self.handle_arg(&pos[0], "arrayfun")?;
        let mut uniform_out = true;
        let mut handler = None;
        for (k, v) in &opts {
            match k.as_str() {
                "uniformoutput" => uniform_out = self.truthy(v),
                _ => handler = Some(self.handle_arg(v, "arrayfun")?),
            }
        }
        let inputs: Vec<(usize, usize, Vec<Value>)> = pos[1..].iter().map(cells::elements).collect();
        let (rows, cols) = (inputs[0].0, inputs[0].1);
        if inputs.iter().any(|i| (i.0, i.1) != (rows, cols)) {
            return Err(ScriptError::runtime("arrayfun: all the input arguments must have the same size and shape"));
        }
        self.map_elements("arrayfun", &h, handler.as_deref(), &inputs, rows, cols, uniform_out, nargout)
    }
    /// `bsxfun(f, A, B)`: expands singleton dimensions to a common size, then calls `f` once
    /// with the expanded arrays (equivalent for elementwise functions).
    fn bsxfun(&mut self, args: &[Value]) -> RResult<Vec<Value>> {
        let [f, a, b] = args else { return Err(ScriptError::runtime("Invalid call to bsxfun")) };
        let h = self.handle_arg(f, "bsxfun")?;
        let (a, b) = (real_arg(a, "bsxfun")?, real_arg(b, "bsxfun")?);
        let common = |x: usize, y: usize| -> RResult<usize> {
            if x == y || y == 1 { Ok(x) } else if x == 1 { Ok(y) } else {
                Err(ScriptError::runtime(format!(
                    "bsxfun: dimensions of A and B must match (A is {}x{}, B is {}x{})", a.nrows(), a.ncols(), b.nrows(), b.ncols()
                )))
            }
        };
        let dim = (common(a.nrows(), b.nrows())?, common(a.ncols(), b.ncols())?);
        let expand = |m: &Matrix| -> Matrix { m.broadcast(dim).map(|v| v.to_owned()).unwrap_or_else(|| m.clone()) };
        let r = self.call_handle1(&h, vec![Value::Num(expand(&a)), Value::Num(expand(&b))])?;
        Ok(vec![r])
    }

    fn optimizer(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
        let needed = if name == "fminbnd" { 3 } else { 2 };
        if args.len() < needed || nargout > 4 {
            return Err(bad());
        }
        if args.len() > needed + 1 {
            return Err(ScriptError::runtime(format!("{name}: extra function parameters are not supported")));
        }
        let h = self.handle_arg(&args[0], name)?;
        let opts = optim_options(args.get(needed), name)?;
        let fname = name.to_string();
        let count = |v: usize| Value::num(v as f64);
        let field = |k: &str, v: Value| (k.to_string(), v);
        let (x, fval, flag, output) = match name {
            "fzero" => {
                let x0 = column_major(&real_arg(&args[1], name)?);
                let mut evals: Vec<(f64, f64)> = Vec::new();
                let f = |x: f64| {
                    let y = real_scalar(self.call_handle1(&h, vec![Value::num(x)]).map_err(to_core)?, &fname)?;
                    evals.push((x, y));
                    Ok(y)
                };
                let r = optimize::fzero(f, &x0, &opts)?;
                let (bx, by) = fzero_bracket(r.x, r.fval, &evals);
                let output = vec![
                    field("iterations", count(r.iterations)),
                    field("funcCount", count(r.func_count)),
                    field("algorithm", Value::Str("bisection, interpolation".into())),
                    field("bracketx", Value::Num(rustmatic::row(bx.to_vec()))),
                    field("brackety", Value::Num(rustmatic::row(by.to_vec()))),
                ];
                (Value::num(r.x), Value::num(r.fval), r.exitflag, output)
            }
            "fminbnd" => {
                let (a, b) = (scalar_arg(&args[1], name, "A")?, scalar_arg(&args[2], name, "B")?);
                let f = |x: f64| real_scalar(self.call_handle1(&h, vec![Value::num(x)]).map_err(to_core)?, &fname);
                let r = optimize::fminbnd(f, a, b, &opts)?;
                let output = vec![
                    field("iterations", count(r.iterations)),
                    field("funcCount", count(r.func_count)),
                    field("algorithm", Value::Str("golden section search, parabolic interpolation".into())),
                ];
                (Value::num(r.x), Value::num(r.fval), r.exitflag, output)
            }
            "fminsearch" | "fminunc" => {
                let x0 = real_arg(&args[1], name)?;
                let f = |x: &Matrix| real_scalar(self.call_handle1(&h, vec![Value::Num(x.clone())]).map_err(to_core)?, &fname);
                let r = if name == "fminsearch" { optimize::fminsearch(f, &x0, &opts)? } else { optimize::fminunc(f, &x0, &opts)? };
                let output = if name == "fminsearch" {
                    vec![
                        field("iterations", count(r.iterations)),
                        field("funcCount", count(r.func_count)),
                        field("algorithm", Value::Str("Nelder-Mead simplex direct search".into())),
                    ]
                } else {
                    vec![
                        field("iterations", count(r.iterations)),
                        field("successful", count(r.iterations)),
                        field("funcCount", count(r.func_count)),
                    ]
                };
                (Value::Num(r.x), Value::num(r.fval), r.exitflag, output)
            }
            _ => {
                let x0 = real_arg(&args[1], name)?;
                let f = |x: &Matrix| real_matrix(self.call_handle1(&h, vec![Value::Num(x.clone())]).map_err(to_core)?, &fname);
                let r = optimize::fsolve(f, &x0, &opts)?;
                let output = vec![
                    field("iterations", count(r.iterations)),
                    field("successful", count(r.iterations)),
                    field("funcCount", count(r.func_count)),
                ];
                (Value::Num(r.x), Value::Num(r.fval), r.exitflag, output)
            }
        };
        let mut out = vec![x, fval, Value::num(flag as f64)];
        if nargout > 3 {
            out.push(Value::Struct(StructArray::from_fields(output)));
        }
        Ok(out)
    }

    fn quadrature(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
        let limits = match name {
            "dblquad" | "integral2" => 4,
            "triplequad" => 6,
            _ => 2,
        };
        if args.len() < 1 + limits {
            return Err(bad());
        }
        let h = self.handle_arg(&args[0], name)?;
        let lim: Vec<f64> = (0..limits).map(|i| scalar_arg(&args[1 + i], name, "integration limits")).collect::<RResult<_>>()?;
        let rest = &args[1 + limits..];
        let fname = name.to_string();
        // Optional positional tolerance (empty matrix selects the default).
        let positional_tol = |v: Option<&Value>| -> RResult<Option<Matrix>> {
            match v {
                None => Ok(None),
                Some(Value::Num(m)) if m.is_empty() => Ok(None),
                Some(Value::Num(m)) => Ok(Some(m.clone())),
                Some(_) => Err(ScriptError::runtime(format!("{fname}: TOL must be numeric"))),
            }
        };
        let vec_call = |me: &mut Self, xs: &[f64]| -> rustmatic::Result<Vec<f64>> {
            let v = me.call_handle1(&h, vec![Value::Num(rustmatic::row(xs.to_vec()))]).map_err(to_core)?;
            values(v, xs.len(), &fname)
        };
        match name {
            "quad" => {
                if rest.len() > 1 || nargout > 4 { return Err(ScriptError::runtime("quad: only the TOL argument is supported")); }
                let tol = positional_tol(rest.first())?.map(|m| {
                    let v = column_major(&m);
                    quadrature::QuadTol { abs_tol: v[0], rel_tol: v.get(1).copied().unwrap_or(v[0]) }
                });
                let f = |x: f64| real_scalar(self.call_handle1(&h, vec![Value::num(x)]).map_err(to_core)?, &fname);
                let r = quadrature::quad(f, lim[0], lim[1], tol)?;
                Ok(vec![Value::num(r.value), Value::num(r.ier as f64), Value::num(r.evaluations as f64), Value::num(r.err)])
            }
            "quadl" | "quadv" => {
                if rest.len() > 1 || nargout > 2 { return Err(ScriptError::runtime(format!("{name}: only the TOL argument is supported"))); }
                let tol = positional_tol(rest.first())?.map(|m| m[[0, 0]]);
                if name == "quadl" {
                    let r = quadrature::quadl(|xs: &[f64]| vec_call(self, xs), lim[0], lim[1], tol)?;
                    return Ok(vec![Value::num(r.value), Value::num(r.evaluations as f64)]);
                }
                let f = |x: f64| real_matrix(self.call_handle1(&h, vec![Value::num(x)]).map_err(to_core)?, &fname);
                let (q, n) = quadrature::quadv(f, lim[0], lim[1], tol)?;
                Ok(vec![Value::Num(q), Value::num(n as f64)])
            }
            "dblquad" | "triplequad" => {
                if rest.len() > 1 || nargout > 1 { return Err(ScriptError::runtime(format!("{name}: only the TOL argument is supported"))); }
                let tol = positional_tol(rest.first())?.map(|m| m[[0, 0]]);
                let q = if name == "dblquad" {
                    let f = |xs: &[f64], y: f64| {
                        let v = self.call_handle1(&h, vec![Value::Num(rustmatic::row(xs.to_vec())), Value::num(y)]).map_err(to_core)?;
                        values(v, xs.len(), &fname)
                    };
                    quadrature::dblquad(f, lim[0], lim[1], lim[2], lim[3], tol)?
                } else {
                    let f = |xs: &[f64], y: f64, z: f64| {
                        let v = self.call_handle1(&h, vec![Value::Num(rustmatic::row(xs.to_vec())), Value::num(y), Value::num(z)]).map_err(to_core)?;
                        values(v, xs.len(), &fname)
                    };
                    quadrature::triplequad(f, lim[0], lim[1], lim[2], lim[3], lim[4], lim[5], tol)?
                };
                Ok(vec![Value::num(q)])
            }
            _ => {
                let mut tol = quadrature::QuadTol { abs_tol: 1e-10, rel_tol: 1e-6 };
                let mut waypoints = vec![];
                for (k, v) in name_value_pairs(rest, name)? {
                    match (k.as_str(), &v) {
                        ("abstol", Value::Num(m)) if m.len() == 1 => tol.abs_tol = m[[0, 0]],
                        ("reltol", Value::Num(m)) if m.len() == 1 => tol.rel_tol = m[[0, 0]],
                        ("waypoints", Value::Num(m)) if name != "integral2" => waypoints = column_major(m),
                        _ => return Err(ScriptError::runtime(format!("{name}: unsupported option '{k}'"))),
                    }
                }
                match name {
                    "quadgk" => {
                        if nargout > 2 { return Err(bad()); }
                        let r = quadrature::quadgk(|xs: &[f64]| vec_call(self, xs), lim[0], lim[1], Some(tol), &waypoints)?;
                        Ok(vec![Value::num(r.value), Value::num(r.err)])
                    }
                    "integral" => {
                        if nargout > 1 { return Err(bad()); }
                        let q = if waypoints.is_empty() {
                            quadrature::integral(|xs: &[f64]| vec_call(self, xs), lim[0], lim[1], Some(tol))?
                        } else {
                            quadrature::quadgk(|xs: &[f64]| vec_call(self, xs), lim[0], lim[1], Some(tol), &waypoints)?.value
                        };
                        Ok(vec![Value::num(q)])
                    }
                    _ => {
                        if nargout > 1 { return Err(bad()); }
                        let f = |xs: &[f64], ys: &[f64]| {
                            let v = self
                                .call_handle1(&h, vec![Value::Num(rustmatic::row(xs.to_vec())), Value::Num(rustmatic::row(ys.to_vec()))])
                                .map_err(to_core)?;
                            values(v, xs.len(), &fname)
                        };
                        Ok(vec![Value::num(quadrature::integral2(f, lim[0], lim[1], lim[2], lim[3], Some(tol))?)])
                    }
                }
            }
        }
    }

    fn ode(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        if args.len() < 3 || nargout > 2 {
            return Err(ScriptError::runtime(format!("Invalid call to {name}")));
        }
        if args.len() > 4 {
            return Err(ScriptError::runtime(format!("{name}: extra ODE function parameters are not supported")));
        }
        if nargout < 2 {
            return Err(ScriptError::runtime(format!("{name}: solution structure output is not supported; request [t, y]")));
        }
        let h = self.handle_arg(&args[0], name)?;
        let tspan = column_major(&real_arg(&args[1], name)?);
        let y0 = column_major(&real_arg(&args[2], name)?);
        let fname = name.to_string();
        let n = y0.len();
        let f = |t: f64, y: &[f64]| {
            let v = self.call_handle1(&h, vec![Value::num(t), Value::Num(rustmatic::col(y.to_vec()))]).map_err(to_core)?;
            let m = real_matrix(v, &fname)?;
            if m.len() != n {
                return Err(rustmatic::Error::new(format!("{fname}: the ODE function must return a vector with {n} elements")));
            }
            Ok(column_major(&m))
        };
        let opts = ode_options(args.get(3), name, n)?;
        let sol = if name == "ode45" { ode::ode45(f, &tspan, &y0, &opts)? } else { ode::ode23(f, &tspan, &y0, &opts)? };
        Ok(vec![Value::Num(sol.t_column()), Value::Num(sol.y_matrix())])
    }
}

/// Converts an `optimset` structure (or `[]`) to core optimizer options.
fn optim_options(v: Option<&Value>, name: &str) -> RResult<optimize::OptimOptions> {
    let mut o = optimize::OptimOptions::default();
    let Some(s) = options_struct(v, name)? else { return Ok(o) };
    let num = |key: &str| -> RResult<Option<f64>> { cells::option(s, key).map(|v| scalar_option(v, name, key)).transpose() };
    o.tol_x = num("TolX")?;
    o.tol_fun = num("TolFun")?;
    o.max_iter = num("MaxIter")?.map(|x| x as usize);
    o.max_fun_evals = num("MaxFunEvals")?.map(|x| x as usize);
    Ok(o)
}

/// Converts an `odeset` structure (or `[]`) to core ODE options for an `n`-component system.
fn ode_options(v: Option<&Value>, name: &str, n: usize) -> RResult<ode::OdeOptions> {
    let mut o = ode::OdeOptions::default();
    let Some(s) = options_struct(v, name)? else { return Ok(o) };
    let num = |key: &str| -> RResult<Option<f64>> { cells::option(s, key).map(|v| scalar_option(v, name, key)).transpose() };
    if let Some(r) = num("RelTol")? { o.rel_tol = r; }
    if let Some(a) = cells::option(s, "AbsTol") {
        let a = column_major(&real_arg(a, name)?);
        if a.len() != 1 && a.len() != n {
            return Err(ScriptError::runtime(format!("{name}: AbsTol must be a scalar or have {n} elements")));
        }
        o.abs_tol = a;
    }
    o.initial_step = num("InitialStep")?;
    o.max_step = num("MaxStep")?;
    o.refine = num("Refine")?.map(|x| x as usize);
    Ok(o)
}

fn options_struct<'a>(v: Option<&'a Value>, name: &str) -> RResult<Option<&'a cells::StructArray>> {
    match v {
        None => Ok(None),
        Some(Value::Struct(s)) if s.elems.len() == 1 => Ok(Some(s)),
        Some(Value::Num(m)) if m.is_empty() => Ok(None),
        Some(_) => Err(ScriptError::runtime(format!("{name}: OPTIONS must be a scalar structure"))),
    }
}

fn scalar_option(v: &Value, name: &str, key: &str) -> RResult<f64> {
    match v {
        Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]]),
        _ => Err(ScriptError::runtime(format!("{name}: option {key} must be a real scalar"))),
    }
}

/// The final `fzero` bracket `[a b]` with function values `[fa fb]`: the root itself when it
/// is exact, otherwise the root and the nearest evaluated point with the opposite sign.
fn fzero_bracket(x: f64, fx: f64, evals: &[(f64, f64)]) -> ([f64; 2], [f64; 2]) {
    if fx == 0.0 {
        return ([x, x], [fx, fx]);
    }
    let other = evals
        .iter()
        .filter(|(_, y)| y.signum() != fx.signum() && !y.is_nan())
        .min_by(|p, q| (p.0 - x).abs().partial_cmp(&(q.0 - x).abs()).unwrap_or(std::cmp::Ordering::Equal));
    match other {
        Some(&(o, fo)) if o < x => ([o, x], [fo, fx]),
        Some(&(o, fo)) => ([x, o], [fx, fo]),
        None => ([f64::NAN; 2], [f64::NAN; 2]),
    }
}