//! Interpreter forms of the functions in `rustmatic::linalg_more` that need strings, complex values,
//! cells, structs or function handles.

use super::functional::real_arg;
use super::*;
use rustmatic::linalg_more as lm;
use std::cell::RefCell;

/// Names always handled here; the transpiler uses its dynamic backend for them.
pub(super) const BUILTINS: &[&str] = &["rsf2csf", "svd_driver", "matrix_type"];
/// Core functions handled here only when some argument is not a real matrix.
pub(super) const MIXED: &[&str] =
    &["cholupdate", "qrinsert", "qrdelete", "isdefinite", "issymmetric", "ishermitian", "bandwidth", "linsolve", "dot", "blkmm"];
/// Core functions that reject every argument that is not a real matrix.
pub(super) const REAL_ONLY: &[&str] = &[
    "cholinsert", "choldelete", "cholshift", "qrupdate", "qrshift", "luupdate", "krylov", "qzhess", "commutation_matrix",
    "duplication_matrix", "hadamard",
];

thread_local! {
    /// Name reported by `svd_driver`; every driver uses the same algorithm.
    static SVD_DRIVER: RefCell<String> = RefCell::new("gesvd".into());
}

fn fail<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

fn numeric(v: &Value) -> bool {
    matches!(v, Value::Num(_) | Value::Cx(_))
}

/// Parses the trailing `ORIENT` option; true selects rows.
fn orient(v: &Value, name: &str) -> RResult<bool> {
    match v {
        Value::Str(s) if s == "row" => Ok(true),
        Value::Str(s) if s == "col" => Ok(false),
        _ => fail(format!("{name}: ORIENT must be \"col\" or \"row\"")),
    }
}

fn boolean(b: bool) -> Vec<Value> {
    vec![Value::num(b as u8 as f64)]
}

fn symmetry(name: &str, args: &[Value]) -> RResult<Vec<Value>> {
    let hermitian = name == "ishermitian";
    let a = match &args[0] {
        // A character is symmetric for `issymmetric` but not numeric for `ishermitian`.
        Value::Str(s) => return Ok(boolean(!hermitian && s.chars().count() <= 1)),
        v if numeric(v) => v.complex(),
        _ if hermitian => return Ok(boolean(false)),
        _ => return fail("issymmetric: A must be a numeric, logical, or character matrix"),
    };
    let bad_option = || ScriptError::runtime(format!("{name}: SKEWOPT must be 'skew' or 'nonskew'"));
    let (skew, tol) = match &args[1..] {
        [Value::Str(s), rest @ ..] => match s.as_str() {
            "skew" => (true, rest.first()),
            "nonskew" => (false, rest.first()),
            _ => return Err(bad_option()),
        },
        [_, _] => return Err(bad_option()),
        rest => (false, rest.first()),
    };
    let tol = match tol {
        None => 0.0,
        Some(Value::Num(t)) => lm::tolerance(name, Some(t))?,
        Some(_) => return fail(format!("{name}: TOL must be a scalar >= 0")),
    };
    Ok(boolean(lm::is_symmetric(&a, hermitian, skew, tol)))
}

fn svd_driver(args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    let old = SVD_DRIVER.with(|d| d.borrow().clone());
    let Some(new) = args.first() else { return Ok(vec![Value::Str(old)]) };
    let Value::Str(new) = new else { return fail("svd_driver: first argument must be a string") };
    if args.get(1).is_some_and(|v| !matches!(v, Value::Str(s) if s == "local")) {
        return fail("second argument must be \"local\"");
    }
    if !matches!(new.as_str(), "gesvd" | "gesdd" | "gejsv") {
        return fail(format!("svd_driver: value not allowed (\"{new}\")"));
    }
    SVD_DRIVER.with(|d| d.replace(new.clone()));
    Ok(if nargout == 0 { vec![] } else { vec![Value::Str(old)] })
}

fn matrix_type(args: &[Value]) -> RResult<Vec<Value>> {
    if !numeric(&args[0]) {
        return fail(format!("matrix_type: wrong type argument '{}'", cells::type_desc(&args[0])));
    }
    let a = args[0].complex();
    let kind = match args.get(1) {
        None => return Ok(vec![Value::Str(lm::matrix_type(&a).into())]),
        Some(Value::Str(s)) => s.to_lowercase(),
        Some(_) => return fail("matrix_type: TYPE must be a string"),
    };
    match (kind.as_str(), args.get(2)) {
        ("nocompute", None) => return Ok(vec![Value::Str("Unknown".into())]),
        ("upper" | "lower", Some(p)) => {
            let mut p = functional::column_major(&real_arg(p, "matrix_type")?);
            p.sort_by(f64::total_cmp);
            if p.len() != a.dim().0 || p.iter().enumerate().any(|(i, &x)| x != (i + 1) as f64) {
                return fail("matrix_type: Invalid permutation vector PERM");
            }
        }
        ("full" | "upper" | "lower" | "singular" | "positive definite" | "unknown", None) => {}
        (_, None) => return fail(format!("matrix_type: Unknown matrix type {kind}")),
        _ => return fail("Invalid call to matrix_type"),
    }
    Ok(vec![args[0].clone()])
}

impl Interpreter {
    pub(super) fn call_linalg_more(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let (nargs, max_out) = match name {
            "rsf2csf" => (2..=2, 2),
            "svd_driver" => (0..=2, 1),
            "matrix_type" => (1..=3, 1),
            "cholupdate" => (2..=3, 2),
            "qrinsert" => (4..=5, 2),
            "qrdelete" => (3..=4, 2),
            "isdefinite" => (1..=2, 1),
            "issymmetric" | "ishermitian" => (1..=3, 1),
            "bandwidth" => (1..=2, if args.len() == 1 { 2 } else { 1 }),
            "linsolve" => (2..=3, 2),
            "dot" => (2..=3, 1),
            "blkmm" => (2..=2, 1),
            _ => return Ok(None),
        };
        if !nargs.contains(&args.len()) || nargout > max_out {
            return fail(format!("Invalid call to {name}"));
        }
        let real = |i: usize| real_arg(&args[i], name);
        let nums = |(a, b): (Matrix, Matrix)| vec![Value::Num(a), Value::Num(b)];
        Ok(Some(match name {
            "rsf2csf" => {
                let (Value::Num(u), Value::Num(t)) = (&args[0], &args[1]) else {
                    return fail("rsf2csf: UR and TR must be real matrices");
                };
                let (u, t) = lm::rsf2csf(u, t)?;
                vec![Value::from_complex(u), Value::from_complex(t)]
            }
            "svd_driver" => svd_driver(args, nargout)?,
            "matrix_type" => matrix_type(args)?,
            "cholupdate" => {
                let downdate = match args.get(2) {
                    None => false,
                    Some(Value::Str(op)) if op == "+" => false,
                    Some(Value::Str(op)) if op == "-" => true,
                    Some(Value::Str(_)) => return fail("cholupdate: OP must be \"+\" or \"-\""),
                    Some(_) => return fail("Invalid call to cholupdate"),
                };
                let (r, info) = lm::cholupdate(&real(0)?, &real(1)?, downdate)?;
                match info {
                    1 if nargout < 2 => return fail("cholupdate: downdate violates positiveness"),
                    2 if nargout < 2 => return fail("cholupdate: singular matrix"),
                    _ => vec![Value::Num(r), Value::num(info as f64)],
                }
            }
            "qrinsert" => {
                let row = args.get(4).map_or(Ok(false), |v| orient(v, name))?;
                nums(lm::qrinsert(&real(0)?, &real(1)?, &real(2)?, &real(3)?, row)?)
            }
            "qrdelete" => {
                let row = args.get(3).map_or(Ok(false), |v| orient(v, name))?;
                nums(lm::qrdelete(&real(0)?, &real(1)?, &real(2)?, row)?)
            }
            "isdefinite" => {
                let tol = match args.get(1) {
                    None => None,
                    Some(Value::Num(t)) => Some(t),
                    Some(_) => return fail("isdefinite: TOL must be a scalar >= 0"),
                };
                boolean(numeric(&args[0]) && lm::isdefinite(&args[0].complex(), tol)?)
            }
            "issymmetric" | "ishermitian" => symmetry(name, args)?,
            "bandwidth" => {
                let kind = match args.get(1) {
                    None => None,
                    Some(Value::Str(s)) if s == "lower" => Some(false),
                    Some(Value::Str(s)) if s == "upper" => Some(true),
                    Some(_) => return fail(lm::BANDWIDTH_TYPE),
                };
                if !numeric(&args[0]) {
                    return fail("bandwidth: A must be a 2-D numeric or logical matrix");
                }
                let a = args[0].complex();
                let width = |upper| Value::num(lm::bandwidth(&a, upper) as f64);
                kind.map_or_else(|| vec![width(false), width(true)], |upper| vec![width(upper)])
            }
            "linsolve" => {
                if !numeric(&args[0]) || !numeric(&args[1]) {
                    return fail("linsolve: A and B must be numeric");
                }
                let opts = match args.get(2) {
                    None => lm::LinsolveOptions::default(),
                    Some(Value::Struct(s)) => {
                        let set = |f: &str| s.elems.len() == 1 && s.get(0, f).is_some_and(|v| self.truthy(v));
                        lm::LinsolveOptions { transposed: set("TRANSA"), lower: set("LT"), upper: set("UT") }
                    }
                    Some(_) => return fail("linsolve: OPTS must be a structure"),
                };
                if args[..2].iter().any(|v| matches!(v, Value::Cx(_))) {
                    if args.len() == 3 || nargout > 1 {
                        return fail("linsolve: complex arguments are supported only without OPTS and with one output");
                    }
                    vec![Value::from_complex(rustmatic::decomp::solve(&args[0].complex(), &args[1].complex())?)]
                } else {
                    let (x, r) = lm::linsolve_with(&real(0)?, &real(1)?, opts)?;
                    vec![Value::Num(x), Value::num(r)]
                }
            }
            "dot" => {
                if !numeric(&args[0]) || !numeric(&args[1]) {
                    return fail("dot: X and Y must be numeric");
                }
                let dim = match args.get(2) {
                    None => None,
                    Some(Value::Num(d)) => Some(d),
                    Some(_) => return fail("dot: DIM must be a valid dimension"),
                };
                vec![Value::from_complex(lm::dot(&args[0].complex(), &args[1].complex(), dim)?)]
            }
            _ => {
                if !numeric(&args[0]) || !numeric(&args[1]) {
                    return fail("blkmm: A and B must be numeric");
                }
                vec![Value::from_complex(lm::blkmm(&args[0].complex(), &args[1].complex())?)]
            }
        }))
    }
}
