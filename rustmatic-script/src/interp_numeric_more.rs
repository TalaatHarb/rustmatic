//! Interpreter forms of the functions in `rustmatic::numeric_more` that need strings, complex values,
//! cells, structs or function handles.

use super::cells::{CellArray, StructArray};
use super::functional::{column_major, real_arg, to_core};
use super::*;
use rustmatic::numeric_more as nm;
use rustmatic::poly_interp as pi;
use std::cell::Cell;

/// Names always handled here; the transpiler uses its dynamic backend for them.
pub(super) const BUILTINS: &[&str] =
    &["ppjumps", "splinefit", "polyout", "quadcc", "quad_options", "quad", "expint"];
/// Core functions handled here only when some argument is not a real matrix.
pub(super) const MIXED: &[&str] = &["interp2", "conv2", "convn", "gammainc", "schur", "balance"];
/// Core functions that reject every argument that is not a real matrix.
pub(super) const REAL_ONLY: &[&str] = &["treelayout"];

fn err<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

fn invalid<T>(name: &str) -> RResult<T> {
    err(format!("Invalid call to {name}"))
}

fn too_many<T>(name: &str, what: &str) -> RResult<T> {
    err(format!("{name}: function called with too many {what}"))
}

fn one(v: Value) -> RResult<Option<Vec<Value>>> {
    Ok(Some(vec![v]))
}

fn row(v: &[f64]) -> Matrix {
    Matrix::from_shape_vec((1, v.len()), v.to_vec()).unwrap()
}

fn reals(args: &[Value], name: &str) -> RResult<Vec<Matrix>> {
    args.iter().map(|a| real_arg(a, name)).collect()
}

fn complex_arg(v: &Value, msg: &str) -> RResult<CMatrix> {
    match v {
        Value::Num(m) => Ok(CMatrix::from_real(m.clone())),
        Value::Cx(c) => Ok(c.clone()),
        Value::Str(s) => {
            let codes: Vec<f64> = s.chars().map(|c| f64::from(u32::from(c))).collect();
            Ok(CMatrix::from_real(row(&codes)))
        }
        _ => err(msg),
    }
}

const QUAD_OPTIONS: [&str; 4] =
    ["absolute tolerance", "relative tolerance", "single precision absolute tolerance", "single precision relative tolerance"];
const QUAD_DEFAULTS: [f64; 4] = [1.490_116_119_384_765_6e-8, 1.490_116_119_384_765_6e-8, 3.452_669_770_922_511_8e-4, 3.452_669_770_922_511_8e-4];

thread_local! {
    static QUAD_VALUES: Cell<[f64; 4]> = const { Cell::new(QUAD_DEFAULTS) };
}

/// Index of the only option whose leading words start with the words of `key`.
fn quad_option(key: &str) -> Option<usize> {
    let key = key.to_lowercase();
    let words: Vec<&str> = key.split_whitespace().collect();
    let matches = |option: &&str| {
        let full: Vec<&str> = option.split(' ').collect();
        !words.is_empty() && words.len() <= full.len() && words.iter().zip(full).all(|(w, f)| f.starts_with(w))
    };
    let mut found = (0..4).filter(|&k| matches(&QUAD_OPTIONS[k]));
    found.next().filter(|_| found.next().is_none())
}

impl Interpreter {
    pub(super) fn call_numeric_more(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        match name {
            "mode" if nargout == 3 => mode(args).map(Some),
            "ppjumps" => {
                let [pp] = args else { return invalid(name) };
                if nargout > 1 {
                    return too_many(name, "outputs");
                }
                one(Value::Num(nm::ppjumps(&pp_arg(pp)?)))
            }
            "splinefit" => {
                if nargout > 1 {
                    return too_many(name, "outputs");
                }
                one(splinefit(args)?)
            }
            "polyout" => {
                let c = match args {
                    [c] | [c, _] => complex_arg(c, "polyout: first argument must be a vector")?,
                    _ => return invalid(name),
                };
                let var = match args.get(1) {
                    None => "s",
                    Some(Value::Str(s)) => s.as_str(),
                    Some(_) => return err("polyout: second argument must be a string"),
                };
                let text = nm::polyout(&c, var)?;
                if nargout > 0 {
                    return one(Value::Str(text));
                }
                self.write(&format!("{text}\n"))?;
                Ok(Some(vec![]))
            }
            "quadcc" => self.quadcc(args, nargout).map(Some),
            "quad_options" => self.quad_options(args),
            "quad" => {
                let v = QUAD_VALUES.get();
                if args.len() != 3 || v[..2] == QUAD_DEFAULTS[..2] {
                    return Ok(None);
                }
                let mut args = args.to_vec();
                args.push(Value::Num(row(&v[..2])));
                self.call_functional(name, &args, nargout)
            }
            "expint" => match args {
                [] => invalid(name),
                [x @ (Value::Num(_) | Value::Cx(_))] => {
                    if nargout > 1 {
                        return too_many(name, "outputs");
                    }
                    one(Value::from_complex(nm::expint(&complex_arg(x, "")?)))
                }
                [_] => err("expint: X must be numeric"),
                _ => too_many(name, "inputs"),
            },
            "interp2" => interp2(args).and_then(one),
            "conv2" | "convn" => conv2(name, args).and_then(|v| v.map_or(Ok(None), one)),
            "gammainc" => {
                let (x, a, tail) = match args {
                    [x, a] => (x, a, "lower"),
                    [x, a, Value::Str(tail)] => (x, a, tail.as_str()),
                    [_, _, _] => return err("gammainc: invalid value for TAIL"),
                    _ => return invalid(name),
                };
                let (Value::Num(x), Value::Num(a)) = (x, a) else { return err("gammainc: all inputs must be real") };
                one(Value::Num(nm::gammainc(x, a, tail)?))
            }
            "schur" => schur(args, nargout).map(Some),
            "balance" => balance(args, nargout).map(Some),
            _ => Ok(None),
        }
    }

    /// `[q, err, nr_points] = quadcc(f, a, b, tol, sing)`.
    fn quadcc(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        const BAD: &str = "quadcc: integrand F must return a single, real-valued vector";
        if !(3..=5).contains(&args.len()) {
            return invalid("quadcc");
        }
        if nargout > 3 {
            return too_many("quadcc", "outputs");
        }
        let limit = |v: &Value, which: &str| match v {
            Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]]),
            _ => err(format!("quadcc: {which} must be a real scalar")),
        };
        let a = limit(&args[1], "lower limit of integration (A)")?;
        let b = limit(&args[2], "upper limit of integration (B)")?;
        let mut tol = (1e-10, 1e-6);
        match args.get(3) {
            None => {}
            Some(Value::Num(m)) if m.len() <= 2 => {
                let v = column_major(m);
                tol = (v.first().copied().unwrap_or(tol.0), v.get(1).copied().unwrap_or(tol.1));
            }
            Some(_) => return err("quadcc: TOL must be a 1- or 2-element vector [AbsTol, RelTol]"),
        }
        if tol.0.is_nan() || tol.0 < 0.0 {
            return err("quadcc: absolute tolerance must be >=0");
        }
        if tol.1.is_nan() || tol.1 < 0.0 {
            return err("quadcc: relative tolerance must be >=0");
        }
        let sing = match args.get(4) {
            None => vec![],
            Some(Value::Num(m)) => column_major(m),
            Some(_) => return err("quadcc: list of singularities (SING) must be a vector of real values"),
        };
        if !matches!(args[0], Value::Func(_) | Value::Str(_)) {
            return err(BAD);
        }
        let h = self.handle_arg(&args[0], "quadcc")?;
        let f = |x: &[f64]| {
            let column = Matrix::from_shape_vec((x.len(), 1), x.to_vec()).unwrap();
            match self.call_handle1(&h, vec![Value::Num(column)]).map_err(to_core)? {
                Value::Num(m) if m.len() == x.len() && (m.nrows() == 1 || m.ncols() == 1) => Ok(column_major(&m)),
                Value::Num(m) if m.len() != 1 => Err(rustmatic::Error::new(format!("{BAD} of the same size as the input"))),
                _ => Err(rustmatic::Error::new(BAD)),
            }
        };
        let r = nm::quadcc(f, a, b, tol, &sing)?;
        if r.divergent {
            eprintln!("warning: quadcc: divergent integral detected");
        }
        Ok(vec![Value::num(r.value), Value::num(r.err), Value::num(r.evaluations as f64)])
    }

    /// `quad_options()`, `val = quad_options(opt)` and `quad_options(opt, val)`.
    fn quad_options(&mut self, args: &[Value]) -> RResult<Option<Vec<Value>>> {
        let mut values = QUAD_VALUES.get();
        let key = match args {
            [] => {
                let mut text = format!("\nOptions for Quad include:\n\n  {:<50}  value\n  {:<50}  -----\n", "keyword", "-------");
                for (k, v) in QUAD_OPTIONS.iter().zip(values) {
                    text += &format!("  {k:<50}  {}\n", format::fmt_g(v, 6, false));
                }
                self.write(&format!("{text}\n"))?;
                return Ok(Some(vec![]));
            }
            [Value::Str(key)] | [Value::Str(key), _] => key,
            [_] | [_, _] => return err("quad_options: expecting keyword as first argument"),
            _ => return invalid("quad_options"),
        };
        let index = quad_option(key);
        if index.is_none() {
            eprintln!("warning: quad_options: no match for `{key}'");
        }
        match (index, args.get(1)) {
            (Some(k), None) => return one(Value::num(values[k])),
            (Some(k), Some(Value::Num(m))) if m.len() == 1 => values[k] = m[[0, 0]],
            (Some(_), Some(v)) => {
                return err(format!("quad_options: invalid conversion from {} to real scalar", cells::type_desc(v)));
            }
            _ => {}
        }
        QUAD_VALUES.set(values);
        Ok(Some(vec![]))
    }
}

/// `[m, f, c] = mode(x, dim)`; `c` is a cell array with all the most frequent values.
fn mode(args: &[Value]) -> RResult<Vec<Value>> {
    let x = match args {
        [Value::Num(x)] | [Value::Num(x), _] => x,
        [_] | [_, _] => return err("mode: X must be a numeric vector or matrix"),
        _ => return invalid("mode"),
    };
    let dim = match args.get(1) {
        None if x.nrows() == 1 => 2,
        None => 1,
        Some(Value::Num(d)) if d.len() == 1 && d[[0, 0]] >= 1.0 && d[[0, 0]].fract() == 0.0 => d[[0, 0]] as usize,
        Some(_) => return err("mode: DIM must be an integer and a valid dimension"),
    };
    if x.dim() == (0, 0) && args.len() == 1 {
        return Ok(vec![
            Value::Num(Matrix::from_elem((1, 0), f64::NAN)),
            Value::Num(Matrix::zeros((0, 0))),
            Value::Cell(CellArray::new(1, 0)),
        ]);
    }
    let sets = nm::mode_values(x, dim);
    let (rows, cols) = match dim {
        1 => (1, x.ncols()),
        2 => (x.nrows(), 1),
        _ => x.dim(),
    };
    let firsts = Matrix::from_shape_fn((rows, cols), |(i, j)| sets[i + j * rows].iter().next().copied().unwrap_or(f64::NAN));
    let count = |i: usize, j: usize| {
        let m = firsts[[i, j]];
        let equal = |v: &&f64| **v == m;
        let n = match dim {
            1 => x.column(j).iter().filter(equal).count(),
            2 => x.row(i).iter().filter(equal).count(),
            _ => 1,
        };
        let len = [x.nrows(), x.ncols()].get(dim - 1).copied().unwrap_or(1);
        if len == 0 { 0.0 } else if m.is_finite() { n as f64 } else { 1.0 }
    };
    let counts = Matrix::from_shape_fn((rows, cols), |(i, j)| count(i, j));
    let sets = sets.into_iter().map(Value::Num).collect();
    Ok(vec![Value::Num(firsts), Value::Num(counts), Value::Cell(CellArray { rows, cols, data: sets })])
}

fn pp_arg(v: &Value) -> RResult<pi::PiecewisePoly> {
    let Value::Struct(s) = v else { return err("ppjumps: PP must be a structure") };
    let field = |n: &str| match s.get(0, n) {
        Some(Value::Num(m)) => Ok(m.clone()),
        _ => err("ppjumps: PP must be a structure"),
    };
    if s.elems.len() != 1 {
        return err("ppjumps: PP must be a structure");
    }
    let dim = field("dim")?.iter().next().copied().unwrap_or(1.0) as usize;
    Ok(pi::mkpp(&column_major(&field("breaks")?), &field("coefs")?, dim)?)
}

/// `pp = splinefit(x, y, breaks_or_pieces, "order", n, "periodic", tf)`.
fn splinefit(args: &[Value]) -> RResult<Value> {
    if args.len() < 3 || args.len().is_multiple_of(2) {
        return invalid("splinefit");
    }
    let m = reals(&args[..3], "splinefit")?;
    let (mut x, mut y, p) = (column_major(&m[0]), m[1].clone(), column_major(&m[2]));
    if p.is_empty() {
        return invalid("splinefit");
    }
    let (mut degree, mut periodic) = (3, false);
    for (k, option) in args[3..].chunks(2).enumerate() {
        let Value::Str(key) = &option[0] else {
            return err(format!("Failed to interpret argument #{}.", 2 * k + 4));
        };
        let number = match &option[1] {
            Value::Num(v) if v.len() == 1 => Some(v[[0, 0]]),
            _ => None,
        };
        match key.to_lowercase().as_str() {
            "order" => match number {
                Some(n) if n >= 0.0 && n.fract() == 0.0 && n <= 20.0 => degree = n as usize,
                Some(n) if n >= 0.0 => return err("Failed to interpret argument #4."),
                _ => return err("invalid ORDER"),
            },
            "periodic" => periodic = number.is_some_and(|n| n != 0.0),
            "robust" if number == Some(0.0) => {}
            "robust" | "beta" | "constraints" => {
                return err(format!("splinefit: option \"{key}\" is not supported"));
            }
            _ => return err(format!("unrecognized property '{key}'")),
        }
    }
    if y.ncols() == 1 && y.nrows() == x.len() {
        y = y.t().to_owned();
    }
    if y.ncols() != x.len() || y.is_empty() {
        return err("Last dimension of array y must equal length of vector x.");
    }
    if x.iter().any(|v| v.is_nan()) {
        eprintln!("warning: All data points with NaN as x-location will be ignored.");
    }
    if y.iter().any(|v| v.is_nan()) {
        eprintln!("warning: All data points with NaN in their y-value will be ignored.");
    }
    let keep: Vec<usize> = (0..x.len()).filter(|&j| !x[j].is_nan() && !y.column(j).iter().any(|v| v.is_nan())).collect();
    if keep.is_empty() {
        return err("splinefit: no data points to fit");
    }
    x = keep.iter().map(|&j| x[j]).collect();
    y = Matrix::from_shape_fn((y.nrows(), keep.len()), |(i, j)| y[[i, keep[j]]]);
    let breaks = if let [n] = p[..] {
        if !(1.0..1e6).contains(&n) || n.fract() != 0.0 {
            return err("Argument #3 must be a vector or a positive integer.");
        }
        nm::splinefit_breaks(&x, n as usize)
    } else {
        let mut b = p;
        b.sort_by(f64::total_cmp);
        b.dedup();
        if b.len() < 2 || b.iter().any(|v| !v.is_finite()) {
            return err("Argument #3 must be a vector or a positive integer.");
        }
        b
    };
    if x.iter().any(|&v| v < breaks[0] || v > breaks[breaks.len() - 1]) {
        eprintln!("warning: Some data points are outside the spline domain.");
    }
    let pp = nm::splinefit(&x, &y, &breaks, degree, periodic)?;
    Ok(Value::Struct(StructArray::from_fields(vec![
        ("form".into(), Value::Str("pp".into())),
        ("breaks".into(), Value::Num(row(&pp.breaks))),
        ("coefs".into(), Value::Num(pp.coefs.clone())),
        ("pieces".into(), Value::num(pp.pieces() as f64)),
        ("order".into(), Value::num(pp.order as f64)),
        ("dim".into(), Value::num(pp.dim as f64)),
    ])))
}

/// `interp2(..., method)` and `interp2(..., method, extrap)`.
fn interp2(args: &[Value]) -> RResult<Value> {
    let (numeric, method, extrap) = match args {
        [rest @ .., Value::Str(method)] => (rest, method, None),
        [rest @ .., Value::Str(method), extrap] => match extrap {
            Value::Num(m) if m.len() == 1 => (rest, method, Some(m[[0, 0]])),
            _ => return err("interp2: EXTRAP must be a numeric scalar"),
        },
        _ => return err("interp2: X, Y, Z, XI and YI must be real matrices"),
    };
    if numeric.iter().any(|v| !matches!(v, Value::Num(_))) {
        return invalid("interp2");
    }
    let m = reals(numeric, "interp2")?;
    let z = m.get(if m.len() == 5 { 2 } else { 0 });
    let out = nm::interp2(&m, method, extrap)?;
    if method.starts_with('*') {
        eprintln!("warning: interp2: ignoring unsupported '*' flag to METHOD");
    }
    if z.is_some_and(|z| nm::interp2_cubic_fallback(z, method)) {
        eprintln!("warning: interp2: cubic requires at least 3 points in each dimension.  Falling back to linear interpolation.");
    }
    Ok(Value::Num(out))
}

/// `conv2` and `convn` with a shape string or complex data; the convolution is linear in every
/// argument, so complex inputs are combined from real convolutions.
fn conv2(name: &str, args: &[Value]) -> RResult<Option<Value>> {
    let (data, shape) = match args {
        [data @ .., Value::Str(shape)] => (data, shape.as_str()),
        _ => (args, "full"),
    };
    if data.len() != 2 && (name == "convn" || data.len() != 3) {
        return invalid(name);
    }
    let message = format!("{name}: arguments must be numeric matrices");
    let parts = data
        .iter()
        .map(|v| if matches!(v, Value::Str(_)) { err(&message) } else { complex_arg(v, &message) })
        .collect::<RResult<Vec<_>>>()?;
    let mut sum: Option<CMatrix> = None;
    for mask in 0..1usize << parts.len() {
        let skip = parts.iter().zip(data).enumerate().any(|(k, (_, v))| mask >> k & 1 == 1 && !matches!(v, Value::Cx(_)));
        if skip {
            continue;
        }
        let m: Vec<Matrix> = parts.iter().enumerate().map(|(k, p)| if mask >> k & 1 == 1 { p.im.clone() } else { p.re.clone() }).collect();
        let r = nm::conv2(&m, shape).map_err(|e| ScriptError::runtime(e.to_string().replace("conv2:", &format!("{name}:"))))?;
        let total = sum.get_or_insert_with(|| CMatrix::from_real(Matrix::zeros(r.dim())));
        // i^k for k imaginary factors.
        match mask.count_ones() {
            0 => total.re += &r,
            1 => total.im += &r,
            2 => total.re -= &r,
            _ => total.im -= &r,
        }
    }
    Ok(sum.map(Value::from_complex))
}

/// `[U, S] = schur(A, opt)`.
fn schur(args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    if nargout > 2 {
        return too_many("schur", "outputs");
    }
    let (a, opt) = match args {
        [a] => (a, ""),
        [a, Value::Str(opt)] => (a, opt.as_str()),
        [_, _] => return err("schur: second argument must be a string"),
        _ => return invalid("schur"),
    };
    let complex = match opt {
        "" | "real" | "u" | "U" => false,
        "complex" => true,
        "a" | "A" | "d" | "D" => return err("schur: ordered Schur decompositions are not supported"),
        _ => return err(format!("schur: incorrect ordered schur argument '{opt}'")),
    };
    let (u, s) = match a {
        Value::Num(m) if !complex => {
            let (u, s) = rustmatic::matfun_extra::schur(m)?;
            (Value::Num(u), Value::Num(s))
        }
        Value::Num(_) | Value::Cx(_) => {
            let (u, s) = nm::schur_complex(&complex_arg(a, "")?)?;
            (Value::from_complex(u), Value::from_complex(s))
        }
        _ => return err("schur: A must be a square matrix"),
    };
    Ok(if nargout < 2 { vec![s] } else { vec![u, s] })
}

/// `AA = balance(A, opt)`, `[DD, AA] = balance(A, opt)` and `[S, P, AA] = balance(A, opt)`.
fn balance(args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    if args.is_empty() || args.len() > 4 {
        return invalid("balance");
    }
    if nargout > 3 {
        return too_many("balance", "outputs");
    }
    let (permute, scale) = match args.get(1) {
        None => (true, true),
        Some(Value::Str(opt)) => (!matches!(opt.as_str(), "noperm" | "S"), !matches!(opt.as_str(), "noscal" | "P")),
        Some(_) => return err("balance: generalized balancing is not supported"),
    };
    let a = match &args[0] {
        a @ (Value::Num(_) | Value::Cx(_)) => complex_arg(a, "")?,
        _ => return err("balance: A must be a square matrix"),
    };
    let b = nm::balance(&a, permute, scale)?;
    let aa = Value::from_complex(b.balanced.clone());
    Ok(match nargout {
        0 | 1 => vec![aa],
        2 => vec![Value::Num(b.transform()), aa],
        _ => vec![Value::Num(b.scale_vector()), Value::Num(b.permutation_vector()), aa],
    })
}
