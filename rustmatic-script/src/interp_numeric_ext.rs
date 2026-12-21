//! Interpreter forms of core numeric functions that need structs, function handles or complex
//! results: piecewise-polynomial (`pp`) structs, complex `roots`, `sqp`, and the iterative
//! linear solvers with function-handle operators. The algorithms live in `rustmatic`.

use super::cells::StructArray;
use super::functional::{column_major, real_arg, real_matrix, real_scalar, to_core};
use super::*;
use rustmatic::{poly_interp as pi, programming, sparse_dense as sd};
use std::cell::RefCell;

/// Builtins handled (at least partly) by this module.
pub(super) const NUMERIC_EXT_BUILTINS: &[&str] =
    &["mkpp", "unmkpp", "ppval", "ppder", "ppint", "spline", "pchip", "roots", "sqp"];

/// Iterative solvers that accept a function handle for `A` or a preconditioner.
const ITERATIVE: &[&str] = &["pcg", "pcr", "bicgstab", "cgs", "tfqmr", "gmres"];

fn err<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

fn row(v: &[f64]) -> Matrix {
    Matrix::from_shape_vec((1, v.len()), v.to_vec()).unwrap()
}

/// Octave's `pp` struct: `form`, `breaks`, `coefs`, `pieces`, `order`, `dim`, `orient`.
fn pp_to_value(pp: &pi::PiecewisePoly) -> Value {
    Value::Struct(StructArray::from_fields(vec![
        ("form".into(), Value::Str("pp".into())),
        ("breaks".into(), Value::Num(row(&pp.breaks))),
        ("coefs".into(), Value::Num(pp.coefs.clone())),
        ("pieces".into(), Value::num(pp.pieces() as f64)),
        ("order".into(), Value::num(pp.order as f64)),
        ("dim".into(), Value::num(pp.dim as f64)),
        ("orient".into(), Value::Str("first".into())),
    ]))
}

fn pp_from_value(v: &Value, fname: &str) -> RResult<pi::PiecewisePoly> {
    let bad = || ScriptError::runtime(format!("{fname}: argument must be a pp-form structure"));
    let Value::Struct(s) = v else { return Err(bad()) };
    if s.elems.len() != 1 { return Err(bad()); }
    let field = |n: &str| s.index_of(n).map(|i| &s.elems[0][i]).ok_or_else(bad);
    if !matches!(field("form")?, Value::Str(f) if f == "pp") { return Err(bad()); }
    let num = |n: &str| match field(n)? { Value::Num(m) => Ok(m.clone()), _ => Err(bad()) };
    let breaks = column_major(&num("breaks")?);
    let dim = num("dim")?.iter().next().copied().unwrap_or(1.0) as usize;
    Ok(pi::mkpp(&breaks, &num("coefs")?, dim)?)
}

fn int_arg(args: &[Value], i: usize, default: usize, fname: &str) -> RResult<usize> {
    match args.get(i) {
        None => Ok(default),
        Some(Value::Num(m)) if m.is_empty() => Ok(default),
        Some(Value::Num(m)) if m.len() == 1 && m[[0, 0]] >= 0.0 => Ok(m[[0, 0]] as usize),
        Some(_) => err(format!("{fname}: argument {} must be a non-negative integer", i + 1)),
    }
}

fn num_arg(args: &[Value], i: usize, default: f64, fname: &str) -> RResult<f64> {
    match args.get(i) {
        None => Ok(default),
        Some(Value::Num(m)) if m.is_empty() => Ok(default),
        Some(Value::Num(m)) if m.len() == 1 => Ok(m[[0, 0]]),
        Some(_) => err(format!("{fname}: argument {} must be a real scalar", i + 1)),
    }
}

fn opt_matrix(args: &[Value], i: usize, fname: &str) -> RResult<Option<Matrix>> {
    match args.get(i) {
        None => Ok(None),
        Some(Value::Num(m)) if m.is_empty() => Ok(None),
        Some(v) => Ok(Some(real_arg(v, fname)?)),
    }
}

impl Interpreter {
    /// Returns `None` for names (or argument forms) handled by the core dispatcher.
    pub(super) fn call_numeric_ext(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if ITERATIVE.contains(&name) {
            return if args.iter().any(|a| matches!(a, Value::Func(_))) { self.iterative(name, args, nargout).map(Some) } else { Ok(None) };
        }
        if !NUMERIC_EXT_BUILTINS.contains(&name) {
            return Ok(None);
        }
        let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
        let one = |v: Value| Ok(Some(vec![v]));
        match name {
            "mkpp" => {
                if !(2..=3).contains(&args.len()) { return Err(bad()); }
                let breaks = column_major(&real_arg(&args[0], name)?);
                let d = int_arg(args, 2, 1, name)?;
                one(pp_to_value(&pi::mkpp(&breaks, &real_arg(&args[1], name)?, d)?))
            }
            "unmkpp" => {
                if args.len() != 1 { return Err(bad()); }
                let (x, p, n, k, d) = pi::unmkpp(&pp_from_value(&args[0], name)?);
                Ok(Some(vec![Value::Num(x), Value::Num(p), Value::num(n as f64), Value::num(k as f64), Value::num(d as f64)]))
            }
            "ppval" => {
                if args.len() != 2 { return Err(bad()); }
                one(Value::Num(pi::ppval(&pp_from_value(&args[0], name)?, &real_arg(&args[1], name)?)))
            }
            "ppder" => {
                if !(1..=2).contains(&args.len()) { return Err(bad()); }
                one(pp_to_value(&pi::ppder(&pp_from_value(&args[0], name)?, int_arg(args, 1, 1, name)?)))
            }
            "ppint" => {
                if !(1..=2).contains(&args.len()) { return Err(bad()); }
                one(pp_to_value(&pi::ppint(&pp_from_value(&args[0], name)?, num_arg(args, 1, 0.0, name)?)))
            }
            "spline" | "pchip" if args.len() == 2 => {
                let (x, y) = (real_arg(&args[0], name)?, real_arg(&args[1], name)?);
                one(pp_to_value(&if name == "spline" { pi::spline_pp(&x, &y)? } else { pi::pchip_pp(&x, &y)? }))
            }
            "spline" | "pchip" => Ok(None),
            "roots" => {
                if args.len() != 1 { return Err(bad()); }
                let (re, im) = pi::roots_complex(&real_arg(&args[0], name)?)?;
                let col = |v: Vec<f64>| Matrix::from_shape_vec((v.len(), 1), v).unwrap();
                let n = re.len();
                if n == 0 { return one(Value::Num(Matrix::zeros((0, 0)))); }
                one(Value::from_complex(CMatrix::new(col(re), col(im))?))
            }
            "sqp" => self.sqp(args, nargout).map(Some),
            _ => Ok(None),
        }
    }

    /// `[x, obj, info, iter, nf, lambda] = sqp(x0, phi, g, h, lb, ub, maxiter, tol)`.
    fn sqp(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        if !(2..=8).contains(&args.len()) || nargout > 6 { return err("Invalid call to sqp"); }
        let x0 = real_arg(&args[0], "sqp")?;
        let handle = |me: &mut Self, i: usize| -> RResult<Option<std::rc::Rc<Handle>>> {
            match args.get(i) {
                None => Ok(None),
                Some(Value::Num(m)) if m.is_empty() => Ok(None),
                Some(v) => me.handle_arg(v, "sqp").map(Some),
            }
        };
        let phi = handle(self, 1)?.ok_or_else(|| ScriptError::runtime("sqp: PHI must be a function handle"))?;
        let (g, h) = (handle(self, 2)?, handle(self, 3)?);
        let (lb, ub) = (opt_matrix(args, 4, "sqp")?, opt_matrix(args, 5, "sqp")?);
        let maxiter = int_arg(args, 6, 0, "sqp")?;
        let tol = num_arg(args, 7, 0.0, "sqp")?;
        let me = RefCell::new(&mut *self);
        let eval = |f: &Handle, x: &Matrix| -> rustmatic::Result<Value> {
            me.borrow_mut().call_handle1(f, vec![Value::Num(x.clone())]).map_err(to_core)
        };
        let phi_f = |x: &Matrix| real_scalar(eval(&phi, x)?, "sqp");
        let g_f = g.as_ref().map(|f| move |x: &Matrix| real_matrix(eval(f, x)?, "sqp"));
        let h_f = h.as_ref().map(|f| move |x: &Matrix| real_matrix(eval(f, x)?, "sqp"));
        let r = programming::sqp(&x0, phi_f, g_f, h_f, lb.as_ref(), ub.as_ref(), maxiter, tol)?;
        Ok(vec![
            Value::Num(r.x),
            Value::num(r.obj),
            Value::num(r.info as f64),
            Value::num(r.iter as f64),
            Value::num(r.nf as f64),
            Value::Num(r.lambda),
        ])
    }

    /// Iterative solvers where `A` (and/or the preconditioners) are function handles.
    /// `pcg(A, b, tol, maxit, M1, M2, x0)`; `gmres(A, b, restart, tol, maxit, M1, M2, x0)`.
    fn iterative(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        if args.len() < 2 || nargout > 5 { return err(format!("Invalid call to {name}")); }
        let b = real_arg(&args[1], name)?;
        let n = b.len();
        let b = Matrix::from_shape_vec((n, 1), column_major(&b)).unwrap();
        let off = usize::from(name == "gmres");
        let restart = if off == 1 { int_arg(args, 2, n, name)?.clamp(1, n.max(1)) } else { 0 };
        let tol = num_arg(args, 2 + off, 1e-6, name)?;
        let default_maxit = if off == 1 { n.div_ceil(restart.max(1)).min(10) } else { n.min(20) };
        let maxit = int_arg(args, 3 + off, default_maxit, name)?;
        let ops: Vec<Option<Value>> = (0..3)
            .map(|k| {
                let i = if k == 0 { 0 } else { 3 + off + k };
                args.get(i).filter(|v| !matches!(v, Value::Num(m) if m.is_empty())).cloned()
            })
            .collect();
        let x0 = opt_matrix(args, 6 + off, name)?;
        let me = RefCell::new(&mut *self);
        let fname = name.to_string();
        // Applies operator `k` (0 = A*x, 1 = M1\x, 2 = M2\x); missing preconditioners are identity.
        let apply = |k: usize, x: &Matrix| -> rustmatic::Result<Matrix> {
            match &ops[k] {
                None => Ok(x.clone()),
                Some(Value::Func(h)) => real_matrix(me.borrow_mut().call_handle1(h, vec![Value::Num(x.clone())]).map_err(to_core)?, &fname)
                    .map(|m| Matrix::from_shape_vec((m.len(), 1), column_major(&m)).unwrap()),
                Some(v) => {
                    let m = v.matrix();
                    if k == 0 { rustmatic::ops::mul(&m, x) } else { rustmatic::ops::ldiv(&m, x) }
                }
            }
        };
        let a = |x: &Matrix| apply(0, x);
        let m = |x: &Matrix| apply(2, &apply(1, x)?);
        let s = match name {
            "pcg" => sd::pcg_op(a, m, &b, x0.as_ref(), tol, maxit)?,
            "pcr" => sd::pcr_op(a, m, &b, x0.as_ref(), tol, maxit)?,
            "bicgstab" => sd::bicgstab_op(a, m, &b, x0.as_ref(), tol, maxit)?,
            "cgs" => sd::cgs_op(a, m, &b, x0.as_ref(), tol, maxit)?,
            "tfqmr" => sd::tfqmr_op(a, m, &b, x0.as_ref(), tol, maxit)?,
            _ => sd::gmres_op(a, m, &b, x0.as_ref(), restart, tol, maxit)?,
        };
        let colv = |v: &[f64]| Matrix::from_shape_vec((v.len(), 1), v.to_vec()).unwrap();
        Ok(vec![Value::Num(s.x), Value::num(s.flag as f64), Value::num(s.relres), Value::Num(row(&s.iter)), Value::Num(colv(&s.resvec))])
    }
}
