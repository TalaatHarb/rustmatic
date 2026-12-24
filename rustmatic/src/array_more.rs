//! Array, number-theory and introspection utilities.

use crate::array_utils::gradient;
use crate::complex::CMatrix;
use crate::distributions::{poisson_sample, rand_open, randg_f64, randn_f64};
use crate::{Error, Matrix, Result, col, ops, reduce, row, scalar};
use std::cmp::Ordering;
use std::f64::consts::PI;

fn invalid(name: &str) -> Error {
    Error::new(format!("Invalid call to {name}"))
}

fn too_large() -> Error {
    Error::new("out of memory or dimension too large for Octave's index type")
}

/// Largest number of elements this module allocates for one result.
const MAX_ELEMENTS: usize = 1 << 28;

/// Name-based dispatcher used by [crate::builtin::call]. Returns `Ok(None)` for names or
/// argument forms this module does not implement.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let max_out = match name {
        "list_primes" | "roundb" | "cplxpair" | "accumdim" | "divergence" | "randp" | "randg" | "logspace" => 1,
        "curl" => 2,
        "vec" if args.len() == 2 => 1,
        _ => return Ok(None),
    };
    if args.is_empty() {
        return Err(invalid(name));
    }
    if nargout > max_out {
        return Err(Error::new(format!("{name}: function called with too many outputs")));
    }
    let one = |m: Matrix| Ok(Some(vec![m]));
    let real = |m: &Matrix| CMatrix::from_real(m.clone());
    match (name, args) {
        ("list_primes", [n]) => {
            if n.len() != 1 {
                return Err(Error::new("list_primes: N must be a real scalar"));
            }
            one(list_primes(n[[0, 0]])?)
        }
        ("roundb", [x]) => one(roundb(x)),
        ("cplxpair", [z, rest @ ..]) if rest.len() <= 2 => one(cplxpair(&real(z), rest.first(), rest.get(1))?.re),
        ("accumdim", [subs, vals, rest @ ..]) if rest.len() <= 4 => {
            if rest.get(2).is_some_and(|f| !f.is_empty()) {
                return Err(Error::new("accumdim: FCN must be a function handle"));
            }
            let fill = rest.get(3).map(real);
            one(accumdim(subs, &real(vals), rest.first(), rest.get(1), fill.as_ref(), None)?.re)
        }
        ("divergence", _) => one(divergence(args)?),
        ("curl", _) => {
            let (cz, v) = curl(args)?;
            Ok(Some(if nargout < 2 { vec![v] } else { vec![cz, v] }))
        }
        ("randp" | "randg", _) => one(random(name, args)?),
        ("logspace", _) => {
            let c: Vec<CMatrix> = args.iter().map(real).collect();
            one(logspace(&c)?.re)
        }
        ("vec", [x, d]) => one(match vec_dim(d)? {
            1 => reduce::flatten(x),
            _ => reduce::flatten(x).t().to_owned(),
        }),
        _ => Err(invalid(name)),
    }
}

/// Row vector of the first `floor(n)` primes (sieve up to `n (ln n + ln ln n)`); 0x0 for `n < 1`.
pub fn list_primes(n: f64) -> Result<Matrix> {
    if !n.is_finite() {
        return Err(Error::new("primes: N must be finite (not +Inf or NaN)"));
    }
    let n = n.floor();
    if n < 1.0 {
        return Ok(Matrix::zeros((0, 0)));
    }
    if n > 5e7 {
        return Err(too_large());
    }
    let l = n.max(6.0).ln();
    let limit = (n.max(6.0) * (l + l.ln())) as usize + 3;
    let mut composite = vec![false; limit + 1];
    let mut out = Vec::with_capacity(n as usize);
    for p in 2..=limit {
        if composite[p] {
            continue;
        }
        out.push(p as f64);
        if out.len() == n as usize {
            break;
        }
        for q in p..=limit / p {
            composite[p * q] = true;
        }
    }
    Ok(row(out))
}

/// Rounds to the nearest integer, with halves going to the even neighbour.
pub fn roundb(x: &Matrix) -> Matrix {
    x.mapv(f64::round_ties_even)
}

/// Validates the DIM argument of `vec`: 1 (column) or 2 (row).
pub fn vec_dim(d: &Matrix) -> Result<usize> {
    let d = if d.len() == 1 { d[[0, 0]].trunc() } else { f64::NAN };
    match d {
        1.0 => Ok(1),
        2.0 => Ok(2),
        d if d >= 3.0 => Err(Error::new("vec: DIM greater than 2 is not supported (N-D arrays are not available)")),
        _ => Err(Error::new("vec: DIM must be greater than zero")),
    }
}

/// `x` for `dim == 1`, its plain transpose otherwise (so that `dim` becomes the row dimension).
fn orient(x: &CMatrix, dim: usize) -> CMatrix {
    if dim == 1 { x.clone() } else { x.transpose() }
}

/// Sorts values into complex conjugate pairs along a dimension: each pair is stored as
/// `[conj(p); p]` with `imag(p) > 0`, by ascending real part, followed by the sorted real values.
/// A value is real when `|imag(z)| <= tol |z|`, and `z`, `w` are a pair when
/// `|z - conj(w)| < tol |z|`. `tol` defaults to `100 eps`, `dim` to the first non-singleton one.
pub fn cplxpair(z: &CMatrix, tol: Option<&Matrix>, dim: Option<&Matrix>) -> Result<CMatrix> {
    let tol = match tol {
        Some(t) if !t.is_empty() => {
            if t.len() != 1 || !(t[[0, 0]] >= 0.0 && t[[0, 0]] < 1.0) {
                return Err(Error::new("cplxpair: TOL must be a scalar number in the range 0 <= TOL < 1"));
            }
            t[[0, 0]]
        }
        _ => 100.0 * f64::EPSILON,
    };
    let dim = match dim {
        None => reduce::default_dim(&z.re),
        Some(d) => match if d.len() == 1 { d[[0, 0]].trunc() } else { 0.0 } {
            1.0 => 1,
            2.0 => 2,
            _ => return Err(Error::new("cplxpair: invalid dimension DIM")),
        },
    };
    let mut out = orient(z, dim);
    for j in 0..out.dim().1 {
        let mut reals = Vec::new();
        let mut cx = Vec::new();
        for (&re, &im) in out.re.column(j).iter().zip(out.im.column(j)) {
            if im.abs() <= tol * re.hypot(im) { reals.push(re) } else { cx.push((re, im)) }
        }
        reals.sort_by(f64::total_cmp);
        cx.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut paired = Vec::with_capacity(out.dim().0);
        while !cx.is_empty() {
            let (re, im) = cx.remove(0);
            let gap = |w: &(f64, f64)| (re - w.0).hypot(im + w.1);
            let best = (0..cx.len()).min_by(|&a, &b| gap(&cx[a]).total_cmp(&gap(&cx[b])));
            let Some(k) = best.filter(|&k| gap(&cx[k]) < tol * re.hypot(im)) else {
                return Err(Error::new("cplxpair: could not pair all complex numbers"));
            };
            let w = cx.remove(k);
            let p = if im > 0.0 { (re, im) } else { w };
            paired.extend([(p.0, -p.1), p]);
        }
        paired.extend(reals.into_iter().map(|x| (x, 0.0)));
        for (i, (re, im)) in paired.into_iter().enumerate() {
            out.re[[i, j]] = re;
            out.im[[i, j]] = im;
        }
    }
    Ok(orient(&out, dim))
}

/// Reduction applied by [`accumdim`] to the gathered slices along dimension 1 or 2.
pub type SliceReducer<'a> = &'a mut dyn FnMut(CMatrix, usize) -> Result<CMatrix>;

/// Accumulates slices of `vals` along `dim`: slice `k` of the result is the reduction of the
/// slices `i` with `subs(i) == k` (their sum without `reducer`), or `fill` when there are none.
/// `n` (0 or empty: `max(subs)`) is the size of the result along `dim`.
pub fn accumdim(
    subs: &Matrix,
    vals: &CMatrix,
    dim: Option<&Matrix>,
    n: Option<&Matrix>,
    fill: Option<&CMatrix>,
    reducer: Option<SliceReducer>,
) -> Result<CMatrix> {
    let fail = |m: &str| Err(Error::new(format!("accumdim: {m}")));
    if subs.is_empty() || subs.nrows() != 1 && subs.ncols() != 1 {
        return fail("SUBS must be a subscript vector");
    }
    if subs.iter().any(|&s| !(s >= 1.0 && s.fract() == 0.0 && s.is_finite())) {
        return fail("indices must be positive integers");
    }
    let dim = match dim {
        None => reduce::default_dim(&vals.re),
        Some(d) if d.len() == 1 && d[[0, 0]] >= 1.0 && d[[0, 0]].fract() == 0.0 => d[[0, 0]] as usize,
        Some(_) => return fail("DIM must be a valid dimension"),
    };
    let max = subs.iter().fold(0.0_f64, |a, &b| a.max(b));
    let n = match n {
        Some(n) if n.len() > 1 => return fail("N must be a scalar"),
        Some(n) if !n.is_empty() && n[[0, 0]] != 0.0 => n[[0, 0]],
        _ => max,
    };
    if n.is_nan() || n < max {
        return fail("N index out of range");
    }
    let v = orient(vals, dim);
    let (r, c) = v.dim();
    if dim > 2 || subs.len() != r {
        return fail("dimension mismatch");
    }
    if n * c.max(1) as f64 > MAX_ELEMENTS as f64 {
        return Err(too_large());
    }
    let n = n as usize;
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &s) in subs.iter().enumerate() {
        groups[s as usize - 1].push(i);
    }
    let used = groups.iter().filter(|g| !g.is_empty()).count();
    let show = |p: usize, q: usize| if dim == 1 { format!("{p}x{q}") } else { format!("{q}x{p}") };
    let fill = match fill {
        Some(f) if f.re.len() > 1 => {
            let (a, b) = f.dim();
            return Err(Error::new(format!("=: nonconformant arguments (op1 is {}, op2 is {a}x{b})", show(n - used, c))));
        }
        Some(f) if f.re.len() == 1 => (f.re[[0, 0]], f.im[[0, 0]]),
        _ => (0.0, 0.0),
    };
    let mut out = CMatrix { re: Matrix::from_elem((n, c), fill.0), im: Matrix::from_elem((n, c), fill.1) };
    let mut sum = |x: CMatrix, d: usize| Ok(CMatrix { re: reduce::sum(&x.re, d), im: reduce::sum(&x.im, d) });
    let reduce: SliceReducer = reducer.unwrap_or(&mut sum);
    for (k, g) in groups.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
        let axis = ndarray::Axis(0);
        let part = CMatrix { re: v.re.select(axis, g), im: v.im.select(axis, g) };
        let y = orient(&reduce(orient(&part, dim), dim)?, dim);
        let (a, b) = y.dim();
        if (a, b) != (1, c) {
            return Err(Error::new(format!("=: nonconformant arguments (op1 is {}, op2 is {})", show(used, c), show(used * a, b))));
        }
        out.re.row_mut(k).assign(&y.re.row(0));
        out.im.row_mut(k).assign(&y.im.row(0));
    }
    Ok(orient(&out, dim))
}

/// Checked arguments of `divergence`/`curl`: the two field components and the grid coordinates
/// along x (columns) and y (rows).
struct Field {
    fx: Matrix,
    fy: Matrix,
    grid: Option<[Matrix; 2]>,
}

impl Field {
    fn new(name: &str, args: &[Matrix]) -> Result<Field> {
        let (fx, fy, grid) = match args {
            [fx, fy] => (fx, fy, None),
            [x, y, fx, fy] => {
                if x.is_empty() || y.is_empty() {
                    return Err(Error::new(format!("{name}: X and Y must not be empty")));
                }
                (fx, fy, Some([row(x.row(0).to_vec()), row(y.column(0).to_vec())]))
            }
            [_, _, _] | [_, _, _, _, _, _] => return Err(Error::new(format!("{name}: 3-D vector fields are not supported"))),
            _ => return Err(invalid(name)),
        };
        if fx.dim() != fy.dim() {
            return Err(Error::new(format!("{name}: size of X and Y must match")));
        }
        if grid.as_ref().is_some_and(|[x, y]| (y.len(), x.len()) != fx.dim()) {
            return Err(Error::new(format!("{name}: size of dx and dy must match the respective dimension of X and Y")));
        }
        Ok(Field { fx: fx.clone(), fy: fy.clone(), grid })
    }

    /// Derivative of `f` along x (`axis` 0) or y (1). Vectors have a single axis, used for both.
    fn diff(&self, f: &Matrix, axis: usize) -> Result<Matrix> {
        let step = self.grid.as_ref().map_or(&[][..], |g| &g[axis..=axis]);
        if axis == 0 || f.nrows() == 1 || f.ncols() == 1 {
            Ok(gradient(f, step, 1)?.remove(0))
        } else {
            Ok(gradient(&f.t().to_owned(), step, 1)?.remove(0).t().to_owned())
        }
    }
}

/// Divergence `dFx/dx + dFy/dy` of a 2-D vector field given as `[fx, fy]` or `[x, y, fx, fy]`.
pub fn divergence(args: &[Matrix]) -> Result<Matrix> {
    let f = Field::new("divergence", args)?;
    Ok(f.diff(&f.fx, 0)? + f.diff(&f.fy, 1)?)
}

/// Curl `cz = dFy/dx - dFx/dy` of a 2-D vector field given as `[fx, fy]` or `[x, y, fx, fy]`, and
/// the angular velocity `cz / 2`.
pub fn curl(args: &[Matrix]) -> Result<(Matrix, Matrix)> {
    let f = Field::new("curl", args)?;
    let cz = f.diff(&f.fy, 0)? - f.diff(&f.fx, 1)?;
    let v = &cz / 2.0;
    Ok((cz, v))
}

/// Result size from trailing size arguments (`n`, `[r c]` or `r, c`).
fn random_dims(name: &str, args: &[Matrix]) -> Result<Option<(usize, usize)>> {
    let dims: Vec<f64> = match args {
        [] => return Ok(None),
        [m] if m.len() == 1 => vec![m[[0, 0]]; 2],
        [m] if m.is_empty() => vec![0.0; 2],
        [m] if m.nrows() == 1 || m.ncols() == 1 => m.iter().copied().collect(),
        _ if args.len() > 1 && args.iter().all(|a| a.len() == 1) => args.iter().map(|a| a[[0, 0]]).collect(),
        _ => return Err(Error::new(format!("{name}: dimensions must be a scalar or array of integers"))),
    };
    if let Some(d) = dims.iter().find(|d| d.is_nan() || d.is_finite() && d.fract() != 0.0) {
        let d = if d.is_nan() { "nan".to_string() } else { d.to_string() };
        return Err(Error::new(format!("conversion of {d} to int64_t value failed")));
    }
    if dims[2..].iter().any(|&d| d != 1.0) {
        return Err(Error::new(format!("{name}: N-D arrays are not supported")));
    }
    if dims[0].max(1.0) * dims[1].max(1.0) > MAX_ELEMENTS as f64 {
        return Err(too_large());
    }
    Ok(Some((dims[0].max(0.0) as usize, dims[1].max(0.0) as usize)))
}

/// One Poisson draw; NaN for a negative or non-finite mean. Above `1e8` the normal approximation
/// `floor(l + sqrt(l) z + 1/2)` is used.
fn randp_f64(l: f64) -> f64 {
    if l == 0.0 {
        0.0
    } else if l > 1e8 && l.is_finite() {
        (l + l.sqrt() * randn_f64() + 0.5).floor()
    } else {
        poisson_sample(l)
    }
}

/// `randp(l, ...)` (Poisson) and `randg(a, ...)` (gamma with unit scale): the parameter is a scalar
/// or has the size of the result. Invalid parameters give NaN.
fn random(name: &str, args: &[Matrix]) -> Result<Matrix> {
    let p = &args[0];
    let dims = random_dims(name, &args[1..])?.unwrap_or(p.dim());
    if p.len() != 1 && p.dim() != dims {
        return Err(Error::new(format!("{name}: mismatch in argument size")));
    }
    let draw = |a: f64| match name {
        "randp" => randp_f64(a),
        _ if a.is_finite() => randg_f64(a),
        _ => f64::NAN,
    };
    let t = Matrix::from_shape_fn((dims.1, dims.0), |(j, i)| draw(if p.len() == 1 { p[[0, 0]] } else { p[[i, j]] }));
    Ok(t.t().to_owned())
}

/// `logspace(a, b, n)`: `10 .^ linspace(a, b, n)` for real or complex limits (default 50 points).
/// Points are computed from both ends, `a + i d` and `b - i d` with `d = (b - a)/(n - 1)`, which
/// also defines the results for infinite limits. An upper limit of pi means the *value* pi.
pub fn logspace(args: &[CMatrix]) -> Result<CMatrix> {
    if !(2..=3).contains(&args.len()) {
        return Err(invalid("logspace"));
    }
    if args.iter().any(|a| a.re.len() != 1) {
        return Err(Error::new("logspace: arguments A, B, and N must be scalars"));
    }
    if args.get(2).is_some_and(|n| n.im[[0, 0]] != 0.0) {
        return Err(Error::new("logspace: complex arguments are not supported"));
    }
    let (a, b) = (&args[0], &args[1]);
    let n = args.get(2).map_or(50.0, |n| n.re[[0, 0]].floor());
    if n > MAX_ELEMENTS as f64 {
        return Err(too_large());
    }
    let n = if n >= 1.0 { n as usize } else { 0 };
    let to_pi = b.re[[0, 0]] == PI && b.im[[0, 0]] == 0.0;
    let points = |a: f64, b: f64| {
        let d = (b - a) / (n as f64 - 1.0);
        let mut v = vec![b; n];
        for i in 1..n / 2 {
            v[i] = a + i as f64 * d;
            v[n - 1 - i] = b - i as f64 * d;
        }
        if n > 1 {
            v[0] = a;
        }
        if n > 1 && n % 2 == 1 {
            v[n / 2] = if a == -b { 0.0 } else { (a + b) / 2.0 };
        }
        v
    };
    let re = points(a.re[[0, 0]], if to_pi { PI.log10() } else { b.re[[0, 0]] });
    let im = points(a.im[[0, 0]], b.im[[0, 0]]);
    let mut out = CMatrix::from_real(row(re.into_iter().map(|x| 10f64.powf(x)).collect()));
    for (k, t) in im.into_iter().enumerate().filter(|(_, t)| *t != 0.0) {
        let (m, t) = (out.re[[0, k]], t * std::f64::consts::LN_10);
        out.re[[0, k]] = m * t.cos();
        out.im[[0, k]] = m * t.sin();
    }
    if to_pi && n > 0 {
        out.re[[0, n - 1]] = PI;
    }
    Ok(out)
}

/// Applies `f` once to the column of nonzero elements of `s` and stores the results (or a scalar
/// result) in their places; zeros stay zero.
pub fn spfun(s: &CMatrix, f: impl FnOnce(CMatrix) -> Result<CMatrix>) -> Result<CMatrix> {
    let (r, c) = s.dim();
    let idx: Vec<(usize, usize)> =
        (0..c).flat_map(|j| (0..r).map(move |i| (i, j))).filter(|&k| s.re[k] != 0.0 || s.im[k] != 0.0).collect();
    let y = elements(&f(CMatrix { re: col(idx.iter().map(|&k| s.re[k]).collect()), im: col(idx.iter().map(|&k| s.im[k]).collect()) })?);
    if y.len() != 1 && y.len() != idx.len() {
        return Err(Error::new("sparse: dimension mismatch"));
    }
    let mut out = CMatrix::from_real(Matrix::zeros((r, c)));
    for (n, &k) in idx.iter().enumerate() {
        (out.re[k], out.im[k]) = y[if y.len() == 1 { 0 } else { n }];
    }
    Ok(out)
}

/// Replaces the operators `*`, `/`, `^`, `**` and `\` in an expression by their elementwise forms.
pub fn vectorize(expr: &str) -> String {
    let mut out = String::with_capacity(expr.len() + 8);
    let mut chars = expr.chars().peekable();
    while let Some(c) = chars.next() {
        if matches!(c, '*' | '/' | '^' | '\\') && !out.ends_with('.') {
            out.push('.');
        }
        out.push(c);
        if c == '*' && chars.peek() == Some(&'*') {
            out.extend(chars.next());
        }
    }
    out
}

/// A complex number as `(re, im)`.
type C = (f64, f64);

const ZERO: C = (0.0, 0.0);
const ONE: C = (1.0, 0.0);

fn mul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn add(a: C, b: C) -> C {
    (a.0 + b.0, a.1 + b.1)
}

fn scale(a: C, s: f64) -> C {
    (a.0 * s, a.1 * s)
}

fn sub(a: C, b: C) -> C {
    (a.0 - b.0, a.1 - b.1)
}

fn conj(a: C) -> C {
    (a.0, -a.1)
}

fn recip(a: C) -> C {
    if a.1 == 0.0 {
        return (1.0 / a.0, 0.0);
    }
    let d = a.0 * a.0 + a.1 * a.1;
    (a.0 / d, -a.1 / d)
}

fn powi(a: C, n: usize) -> C {
    if a.1 == 0.0 { (a.0.powi(n as i32), 0.0) } else { (0..n).fold(ONE, |p, _| mul(p, a)) }
}

fn sin(a: C) -> C {
    (a.0.sin() * a.1.cosh(), a.0.cos() * a.1.sinh())
}

fn cos(a: C) -> C {
    (a.0.cos() * a.1.cosh(), -a.0.sin() * a.1.sinh())
}

/// Builds a complex matrix from 1-based indices.
fn cbuild(r: usize, c: usize, f: impl Fn(usize, usize) -> C) -> CMatrix {
    let mut out = CMatrix::from_real(Matrix::zeros((r, c)));
    for i in 0..r {
        for j in 0..c {
            (out.re[[i, j]], out.im[[i, j]]) = f(i + 1, j + 1);
        }
    }
    out
}

/// Builds a real matrix from 1-based indices.
fn build(r: usize, c: usize, f: impl Fn(usize, usize) -> f64) -> CMatrix {
    CMatrix::from_real(Matrix::from_shape_fn((r, c), |(i, j)| f(i + 1, j + 1)))
}

/// Elements in column-major order.
fn elements(m: &CMatrix) -> Vec<C> {
    m.re.t().iter().copied().zip(m.im.t().iter().copied()).collect()
}

fn ccol(v: &[C]) -> CMatrix {
    cbuild(v.len(), 1, |i, _| v[i - 1])
}

fn is_vector(m: &CMatrix) -> bool {
    m.dim().0.min(m.dim().1) == 1
}

fn as_integer(m: &CMatrix) -> Option<i64> {
    (m.re.len() == 1 && m.im[[0, 0]] == 0.0 && m.re[[0, 0]].fract() == 0.0).then(|| m.re[[0, 0]] as i64)
}

/// Supported gallery matrices: name, maximum number of parameters, and number of outputs.
const GALLERY: &[(&str, usize, usize)] = &[
    ("cauchy", 2, 1), ("chebspec", 2, 1), ("chebvand", 2, 1), ("chow", 3, 1), ("circul", 1, 1), ("clement", 2, 1),
    ("compar", 2, 1), ("condex", 3, 1), ("dorr", 2, 3), ("dramadah", 2, 1), ("fiedler", 1, 1), ("forsythe", 3, 1),
    ("frank", 2, 1), ("gcdmat", 1, 1), ("gearmat", 3, 1), ("grcar", 2, 1), ("hanowa", 2, 1), ("house", 1, 2),
    ("invhess", 2, 1), ("invol", 1, 1), ("ipjfact", 2, 1), ("jordbloc", 2, 1), ("kahan", 3, 1), ("kms", 2, 1),
    ("krylov", 3, 1), ("lauchli", 2, 1), ("lehmer", 1, 1), ("lesp", 1, 1), ("lotkin", 1, 1), ("minij", 1, 1),
    ("moler", 2, 1), ("neumann", 1, 2), ("orthog", 2, 1), ("parter", 1, 1), ("pei", 2, 1), ("poisson", 1, 1),
    ("prolate", 2, 1), ("redheff", 1, 1), ("riemann", 1, 1), ("ris", 1, 1), ("smoke", 2, 1), ("toeppd", 4, 1),
    ("toeppen", 6, 1), ("triw", 3, 1), ("tridiag", 4, 1), ("wilk", 1, 2),
];

/// Random gallery matrices known to Octave but not provided here.
const GALLERY_RANDOM: &[&str] = &[
    "integerdata", "normaldata", "uniformdata", "qmult", "randcolu", "randcorr", "randhess", "randjorth", "rando", "randsvd", "wathen",
];

/// Arguments of one gallery matrix (at least one), with the shared checks.
struct Params<'a> {
    name: &'a str,
    args: &'a [CMatrix],
}

/// Rejects results too large to allocate.
fn check_size(r: i64, c: i64) -> Result<()> {
    if r.max(1).saturating_mul(c.max(1)) > MAX_ELEMENTS as i64 { Err(too_large()) } else { Ok(()) }
}

impl Params<'_> {
    fn error(&self, message: &str) -> Error {
        Error::new(format!("gallery: {message} for {} matrix", self.name))
    }

    /// The order N, an integer; negative values become 0.
    fn n(&self) -> Result<usize> {
        let n = as_integer(&self.args[0]).ok_or_else(|| self.error("N must be an integer"))?;
        check_size(n, n)?;
        Ok(n.max(0) as usize)
    }

    /// The order N for matrices that are undefined below `min`.
    fn n_from(&self, min: usize) -> Result<usize> {
        let n = self.n()?;
        if n < min { Err(self.error(&format!("N must be at least {min}"))) } else { Ok(n) }
    }

    /// `N` or `[M N]`.
    fn dims(&self, message: &str) -> Result<(usize, usize)> {
        let v = elements(&self.args[0]);
        if v.is_empty() || v.len() > 2 || v.iter().any(|x| x.1 != 0.0 || x.0.fract() != 0.0) {
            return Err(self.error(message));
        }
        let (r, c) = (v[0].0 as i64, v[v.len() - 1].0 as i64);
        check_size(r, c)?;
        Ok((r.max(0) as usize, c.max(0) as usize))
    }

    /// Optional scalar parameter `i`; `message` is the error for anything else.
    fn scalar(&self, i: usize, default: f64, message: &str) -> Result<C> {
        match self.args.get(i) {
            None => Ok((default, 0.0)),
            Some(m) if m.re.len() == 1 => Ok((m.re[[0, 0]], m.im[[0, 0]])),
            Some(_) => Err(self.error(message)),
        }
    }

    fn numeric(&self, i: usize, default: f64, what: &str) -> Result<C> {
        self.scalar(i, default, &format!("{what} must be a numeric scalar"))
    }

    /// The selector K, which is 0 or 1.
    fn flag(&self) -> Result<bool> {
        let k = self.numeric(1, 0.0, "K")?;
        if k == ZERO || k == ONE { Ok(k == ONE) } else { Err(self.error("K must have a value of 0 or 1")) }
    }

    fn unknown(&self, what: &str, k: f64) -> Error {
        self.error(&format!("unknown {what} '{k}'"))
    }

    /// A parameter vector; an integer scalar `n` stands for `1:n`.
    fn points(&self, message: &str) -> Result<Vec<C>> {
        let m = &self.args[0];
        let n = as_integer(m).unwrap_or(m.re.len() as i64);
        check_size(n, n)?;
        match as_integer(m) {
            Some(n) => Ok((1..=n).map(|k| (k as f64, 0.0)).collect()),
            None if is_vector(m) && n > 1 => Ok(elements(m)),
            None => Err(self.error(message)),
        }
    }
}

fn tridiagonal(sub: &[C], d: &[C], sup: &[C]) -> CMatrix {
    cbuild(d.len(), d.len(), |i, j| {
        if i == j {
            d[i - 1]
        } else if i == j + 1 {
            sub[j - 1]
        } else if j == i + 1 {
            sup[i - 1]
        } else {
            ZERO
        }
    })
}

/// Unit upper triangular matrix with `alpha` on the first `k` superdiagonals.
fn triw(r: usize, c: usize, alpha: C, k: usize) -> CMatrix {
    cbuild(r, c, |i, j| if i == j { ONE } else if j > i && j - i <= k { alpha } else { ZERO })
}

/// `kron(I, t) + kron(t, I)` with `I` of order `n`: a two-dimensional difference operator.
fn kron_sum(t: &Matrix, n: usize) -> Result<CMatrix> {
    let m = t.nrows();
    check_size((m * n) as i64, (m * n) as i64)?;
    Ok(CMatrix::from_real(Matrix::from_shape_fn((m * n, m * n), |(i, j)| {
        let inner = if i / m == j / m { t[[i % m, j % m]] } else { 0.0 };
        inner + if i % n == j % n { t[[i / n, j / n]] } else { 0.0 }
    })))
}

/// Projector onto the span of the vectors `v` (modified Gram-Schmidt, applied twice).
fn projector(v: &[Vec<f64>], n: usize) -> Matrix {
    let mut q: Vec<Vec<f64>> = Vec::new();
    let norm = |x: &[f64]| x.iter().map(|t| t * t).sum::<f64>().sqrt();
    for x in v {
        let mut y = x.clone();
        for u in q.iter().chain(&q) {
            let d: f64 = u.iter().zip(&y).map(|(a, b)| a * b).sum();
            y.iter_mut().zip(u).for_each(|(a, b)| *a -= d * b);
        }
        let s = norm(&y);
        if s > 1e-12 * norm(x) {
            q.push(y.into_iter().map(|t| t / s).collect());
        }
    }
    Matrix::from_shape_fn((n, n), |(i, j)| q.iter().map(|u| u[i] * u[j]).sum())
}

/// Chebyshev spectral differentiation matrix of order `n + 1` on the points `cos(j pi / n)`.
fn cheb_diff(n: usize) -> Matrix {
    let nf = n as f64;
    let x = |j: usize| (j as f64 * PI / nf).cos();
    let c = |j: usize| if j == 0 || j == n { 2.0 } else { 1.0 };
    Matrix::from_shape_fn((n + 1, n + 1), |(i, j)| match (i, j) {
        (0, 0) => (2.0 * nf * nf + 1.0) / 6.0,
        _ if i != j => c(i) / c(j) * if (i + j) % 2 == 0 { 1.0 } else { -1.0 } / (x(i) - x(j)),
        _ if i == n => -(2.0 * nf * nf + 1.0) / 6.0,
        _ => -x(i) / (2.0 * (1.0 - x(i) * x(i))),
    })
}

/// Counterexamples to condition estimators; the fixed 3x3 and 4x4 cases are padded with `eye`.
fn condex(p: &Params) -> Result<CMatrix> {
    let n = p.n()?;
    let k = p.numeric(1, 4.0, "K")?.0;
    let t = p.numeric(2, 100.0, "THETA")?.0;
    let base = match k {
        1.0 => vec![vec![1.0, -1.0, -2.0 * t, 0.0], vec![0.0, 1.0, t, -t], vec![0.0, 1.0, 1.0 + t, -(1.0 + t)], vec![0.0, 0.0, 0.0, t]],
        2.0 => vec![vec![1.0, 1.0 - 2.0 / (t * t), -2.0], vec![0.0, 1.0 / t, -1.0 / t], vec![0.0, 0.0, 1.0]],
        3.0 => {
            return Ok(build(n, n, |i, j| match i.cmp(&j) {
                Ordering::Less => 0.0,
                Ordering::Equal if i < n => 1.0,
                _ => -1.0,
            }));
        }
        4.0 if n == 1 => return Err(p.error("N must not be 1")),
        4.0 => {
            // I + theta (I - Q Q'), with Q an orthonormal basis of span{1, x, e1}.
            let x = (0..n).map(|i| (1.0 + i as f64 / (n as f64 - 1.0)) * if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let e = (0..n).map(|i| (i == 0) as u8 as f64).collect();
            let q = projector(&[vec![1.0; n], x, e], n);
            return Ok(build(n, n, |i, j| (i == j) as u8 as f64 * (1.0 + t) - t * q[[i - 1, j - 1]]));
        }
        _ => return Err(p.unknown("estimator K", k)),
    };
    let m = base.len();
    let n = n.max(m);
    Ok(build(n, n, |i, j| if i <= m && j <= m { base[i - 1][j - 1] } else { (i == j) as u8 as f64 }))
}

/// Orthogonal (or, for negative K, nearly orthogonal) matrices.
fn orthog(p: &Params) -> Result<CMatrix> {
    let n = p.n()?;
    let k = p.numeric(1, 1.0, "K")?.0;
    let nf = n as f64;
    let f = |x: usize| x as f64;
    let fourier = |i: usize, j: usize| 2.0 * PI * f((i - 1) * (j - 1)) / nf;
    Ok(match k {
        1.0 => build(n, n, |i, j| (2.0 / (nf + 1.0)).sqrt() * (f(i * j) * PI / (nf + 1.0)).sin()),
        2.0 => build(n, n, |i, j| 2.0 / (2.0 * nf + 1.0).sqrt() * (2.0 * f(i * j) * PI / (2.0 * nf + 1.0)).sin()),
        3.0 => cbuild(n, n, |i, j| (fourier(i, j).cos() / nf.sqrt(), fourier(i, j).sin() / nf.sqrt())),
        4.0 => build(n, n, |i, j| match i {
            1 => 1.0 / nf.sqrt(),
            _ if j < i => 1.0 / f(i * (i - 1)).sqrt(),
            _ if j == i => -f(i - 1) / f(i * (i - 1)).sqrt(),
            _ => 0.0,
        }),
        5.0 => build(n, n, |i, j| (fourier(i, j).sin() + fourier(i, j).cos()) / nf.sqrt()),
        -1.0 => build(n, n, |i, j| (f((i - 1) * (j - 1)) * PI / (nf - 1.0)).cos()),
        -2.0 => build(n, n, |i, j| (f(i - 1) * (f(j) - 0.5) * PI / nf).cos()),
        _ => return Err(p.unknown("K", k)),
    })
}

/// Sub-, main and superdiagonal of the Dorr matrix.
fn dorr(p: &Params) -> Result<[Vec<C>; 3]> {
    let n = p.n_from(1)?;
    let h = 1.0 / (n as f64 + 1.0);
    let outer = scale(p.numeric(1, 0.01, "THETA")?, -1.0 / (h * h));
    let (mut c, mut d, mut e) = (vec![], vec![], vec![]);
    for i in 1..=n {
        let s = ((0.5 - i as f64 * h) / h, 0.0);
        let (ci, ei) = if i <= n.div_ceil(2) { (outer, sub(outer, s)) } else { (add(outer, s), outer) };
        c.push(ci);
        d.push(scale(add(ci, ei), -1.0));
        e.push(ei);
    }
    c.remove(0);
    e.pop();
    Ok([c, d, e])
}

fn gallery_tridiag(p: &Params) -> Result<CMatrix> {
    let repeat = |n: C, [a, b, c]: [C; 3]| -> Result<CMatrix> {
        if n.0.fract() != 0.0 || n.0.is_nan() {
            return Err(p.error("N must be an integer"));
        }
        check_size(n.0 as i64, n.0 as i64)?;
        let n = n.0.max(0.0) as usize;
        Ok(tridiagonal(&vec![a; n], &vec![b; n], &vec![c; n]))
    };
    let v: Vec<Vec<C>> = p.args.iter().map(elements).collect();
    let scalars = v.iter().all(|x| x.len() == 1);
    let (x, y, z) = match &v[..] {
        [n] if scalars => return repeat(n[0], [(-1.0, 0.0), (2.0, 0.0), (-1.0, 0.0)]),
        [_] => return Err(p.error("N must be an integer")),
        [x, y, z] if scalars => return repeat(x[0], [x[0], y[0], z[0]]),
        [n, x, y, z] if scalars => return repeat(n[0], [x[0], y[0], z[0]]),
        [x, y, z] | [_, x, y, z] => (x, y, z),
        _ => return Err(Error::new("gallery: 1, 3, or 4 arguments are required for tridiag matrix")),
    };
    for (v, what) in [(x, "X"), (z, "Z")] {
        if v.len() + 1 != y.len() {
            return Err(p.error(&format!("{what} must have one element less than Y")));
        }
    }
    check_size(y.len() as i64, y.len() as i64)?;
    Ok(tridiagonal(x, y, z))
}

#[allow(clippy::approx_constant)]
fn wilk(p: &Params, nargout: usize) -> Result<Vec<CMatrix>> {
    let n = p.numeric(0, 0.0, "N")?.0;
    let system = |rows: &[&[f64]], b: &[f64]| vec![build(b.len(), b.len(), |i, j| rows[i - 1][j - 1]), CMatrix::from_real(col(b.to_vec()))];
    let out = match n {
        3.0 => system(&[&[1e-10, 0.9, -0.4], &[0.0, 0.9, -0.4], &[0.0, 0.0, 1e-10]], &[0.0, 0.0, 1.0]),
        4.0 => system(
            &[&[0.9143e-4, 0.0, 0.0, 0.0], &[0.8762, 0.7156e-4, 0.0, 0.0], &[0.7943, 0.8143, 0.9504e-4, 0.0], &[0.8017, 0.6123, 0.7165, 0.7123e-4]],
            &[0.6524, 0.3127, 0.4186, 0.7853],
        ),
        5.0 => vec![build(5, 5, |i, j| 1.8144 / (i + j) as f64)],
        21.0 => vec![build(21, 21, |i, j| match i.abs_diff(j) {
            0 => i.abs_diff(11) as f64,
            1 => 1.0,
            _ => 0.0,
        })],
        _ => return Err(p.unknown("N", n)),
    };
    if nargout > out.len() {
        return Err(p.error("no right-hand side B is defined"));
    }
    Ok(out)
}

/// `1 ./ (x + y')`, scaled by `s`.
fn cauchy(x: &[C], y: &[C], s: f64) -> CMatrix {
    cbuild(x.len(), y.len(), |i, j| scale(recip(add(x[i - 1], y[j - 1])), s))
}

/// `gallery(name, args...)`: structured test matrices with closed-form entries. Returns the
/// requested outputs (`[A, T]` for neumann, `[C, D, E]` for dorr, `[V, BETA]` for house, `[A, B]`
/// for wilk).
pub fn gallery(name: &str, args: &[CMatrix], nargout: usize) -> Result<Vec<CMatrix>> {
    let lower = name.to_ascii_lowercase();
    let Some(&(key, max, outs)) = GALLERY.iter().find(|g| g.0 == lower) else {
        return Err(Error::new(match lower.as_str() {
            "binomial" | "leslie" => format!("gallery: matrix {lower} not implemented"),
            n if GALLERY_RANDOM.contains(&n) => format!("gallery: random matrix {lower} is not supported"),
            _ => format!("gallery: unknown matrix with NAME {name}"),
        }));
    };
    if args.is_empty() {
        let need = match (key, max) {
            ("tridiag", _) => "1, 3, or 4 arguments are".to_string(),
            ("cauchy" | "clement" | "dorr" | "compar" | "chebvand", _) => "1 or 2 arguments are".to_string(),
            (_, 1) => "1 argument is".to_string(),
            _ => format!("1 to {max} arguments are"),
        };
        return Err(Error::new(format!("gallery: {need} required for {key} matrix")));
    }
    if args.len() > max {
        return Err(Error::new(format!("{key}: function called with too many inputs")));
    }
    if nargout > outs {
        return Err(Error::new(format!("{key}: function called with too many outputs")));
    }
    let p = Params { name: key, args };
    let f = |x: usize| x as f64;
    let eps = f64::EPSILON;
    let unit = |b: bool| if b { ONE } else { ZERO };
    let a = match key {
        "cauchy" => {
            let x = p.points("X be an integer or a vector")?;
            let y = args.get(1).map_or_else(|| x.clone(), elements);
            if x.len() != y.len() {
                return Err(p.error("X and Y must be vectors of same length"));
            }
            cauchy(&x, &y, 1.0)
        }
        // parter: 1/(i - j + 1/2); ris: 0.5/(n - i - j + 3/2)
        "parter" | "ris" => {
            let n = p.n_from(2)?;
            let x: Vec<C> = (1..=n).map(|i| (if key == "ris" { f(n + 1 - i) + 0.5 } else { f(i) + 0.5 }, 0.0)).collect();
            let y: Vec<C> = (1..=n).map(|j| (-f(j), 0.0)).collect();
            cauchy(&x, &y, if key == "ris" { 0.5 } else { 1.0 })
        }
        "chebspec" => match (p.numeric(1, 0.0, "K")?.0, p.n()?) {
            (0.0, _) => CMatrix::from_real(cheb_diff(p.n_from(1)? - 1)),
            (1.0, 0) => build(0, 0, |_, _| 0.0),
            (1.0, n) => CMatrix::from_real(cheb_diff(n).slice(ndarray::s![1.., 1..]).to_owned()),
            _ => return Err(p.error("K should be either 0 or 1")),
        },
        "chebvand" => {
            let last = &args[args.len() - 1];
            let x: Vec<C> = match as_integer(last) {
                Some(n) => {
                    check_size(n, 1)?;
                    crate::linspace(0.0, 1.0, n.max(0) as usize).iter().map(|&x| (x, 0.0)).collect()
                }
                None => elements(last),
            };
            let m = match args {
                [_] => x.len(),
                [m, _] if m.re.len() == 1 => as_integer(m).ok_or_else(|| p.error("M must be an integer"))?.max(0) as usize,
                _ => return Err(p.error("M must be a scalar")),
            };
            check_size(m as i64, x.len() as i64)?;
            // T(0) = 1, T(1) = x, T(k) = 2 x T(k-1) - T(k-2)
            let mut out = cbuild(if m == 1 { 1 } else { m.max(2) }, x.len(), |i, j| if i == 1 { unit(m > 0) } else { x[j - 1] });
            for i in 2..m {
                for (j, &t) in x.iter().enumerate() {
                    let at = |i: usize| (out.re[[i, j]], out.im[[i, j]]);
                    (out.re[[i, j]], out.im[[i, j]]) = sub(scale(mul(t, at(i - 1)), 2.0), at(i - 2));
                }
            }
            out
        }
        "chow" => {
            let n = p.n_from(1)?;
            let alpha = p.scalar(1, 1.0, "ALPHA must be a scalar")?;
            let delta = p.scalar(2, 0.0, "DELTA must be a scalar")?;
            if n == 1 {
                // Octave returns this 1x2 row for the degenerate order 1.
                cbuild(1, 2, |_, j| add(powi(alpha, 2 - j), delta))
            } else {
                cbuild(n, n, |i, j| add(if j <= i + 1 { powi(alpha, i + 1 - j) } else { ZERO }, if i == j { delta } else { ZERO }))
            }
        }
        "circul" => {
            let v = p.points("X must be a scalar or a vector")?;
            let n = v.len();
            if n == 0 {
                return Err(p.error("N must be at least 1"));
            }
            cbuild(n, n, |i, j| v[(n + j - i) % n])
        }
        "clement" => {
            let n = p.n()?.max(1);
            let symmetric = p.flag()?;
            build(n, n, |i, j| {
                let k = i.min(j);
                match i.abs_diff(j) {
                    1 if symmetric => f(k * (n - k)).sqrt(),
                    1 => f(if j > i { k } else { n - k }),
                    _ => 0.0,
                }
            })
        }
        "compar" => {
            let k = p.flag()?;
            let a = args[0].abs();
            let (r, c) = a.dim();
            // With K = 1 a triangular matrix keeps its zero triangle.
            let zero = |below: bool| k && a.indexed_iter().all(|((i, j), &x)| x == 0.0 || i == j || (i > j) != below);
            let (upper, lower) = (zero(true), zero(false));
            build(r, c, |i, j| {
                if i == j {
                    a[[i - 1, j - 1]]
                } else if !k {
                    -a[[i - 1, j - 1]]
                } else if upper && i > j || lower && i < j {
                    0.0
                } else {
                    -a.row(i - 1).iter().copied().fold(0.0, f64::max)
                }
            })
        }
        "condex" => condex(&p)?,
        "dorr" => {
            let [c, d, e] = dorr(&p)?;
            if nargout > 1 {
                let output = |v: Vec<C>| if v.is_empty() { build(1, 0, |_, _| 0.0) } else { ccol(&v) };
                return Ok(vec![output(c), output(d), output(e)]);
            }
            tridiagonal(&c, &d, &e)
        }
        "dramadah" => {
            let n = p.n_from(1)?;
            let k = p.numeric(1, 1.0, "K")?.0;
            let entry: fn(usize, usize) -> bool = match k {
                1.0 => |i, j| if j >= i { matches!(j - i, 0 | 1 | 3) } else { matches!((i - j) % 4, 0 | 3) },
                2.0 => |i, j| j == i || j > i && (j - i) % 2 == 1,
                3.0 => |i, j| if j >= i { j - i < 2 } else { (i - j) % 2 == 0 },
                _ => return Err(p.unknown("K", k)),
            };
            build(n, n, |i, j| entry(i, j) as u8 as f64)
        }
        "fiedler" => {
            let c = p.points("C must be an integer or a vector")?;
            build(c.len(), c.len(), |i, j| {
                let d = sub(c[i - 1], c[j - 1]);
                d.0.hypot(d.1)
            })
        }
        "forsythe" => {
            let n = p.n_from(1)?;
            let alpha = p.numeric(1, eps.sqrt(), "ALPHA")?;
            let lambda = p.numeric(2, 0.0, "LAMBDA")?;
            cbuild(n, n, |i, j| if (i, j) == (n, 1) { alpha } else if i == j { lambda } else { unit(j == i + 1) })
        }
        "frank" => {
            let n = p.n()?;
            let reflect = p.flag()?;
            build(n, n, |i, j| {
                let (i, j) = if reflect { (n + 1 - j, n + 1 - i) } else { (i, j) };
                if j + 1 >= i { f(n + 1 - i.max(j)) } else { 0.0 }
            })
        }
        "gcdmat" => {
            let n = p.n()?;
            build(n, n, |i, j| ops::gcd(f(i), f(j)))
        }
        "gearmat" => {
            let n = p.n()?;
            let index = |k: usize, default: f64, what: &str| -> Result<(usize, f64)> {
                let bad = format!("{what} must be a nonzero scalar, and abs ({what}) <= N");
                let v = p.scalar(k, default, &bad)?.0;
                if v != 0.0 && v.fract() == 0.0 && v.abs() <= f(n) { Ok((v.abs() as usize, v.signum())) } else { Err(p.error(&bad)) }
            };
            let ((a, sa), (b, sb)) = (index(1, f(n), "I")?, index(2, -f(n), "J")?);
            build(n, n, |i, j| {
                if (i, j) == (n, n + 1 - b) {
                    sb
                } else if (i, j) == (1, a) {
                    sa
                } else {
                    (i.abs_diff(j) == 1) as u8 as f64
                }
            })
        }
        "grcar" => {
            let n = p.n()?;
            let k = p.numeric(1, 3.0, "K")?.0;
            if k.fract() != 0.0 {
                return Err(p.error("K must be an integer"));
            }
            build(n, n, |i, j| if i == j + 1 { -1.0 } else { (j >= i && f(j - i) <= k) as u8 as f64 })
        }
        "hanowa" => {
            let n = p.n()?;
            if n % 2 == 1 {
                return Err(p.error("N must be even"));
            }
            let d = p.numeric(1, -1.0, "D")?;
            let m = n / 2;
            cbuild(n, n, |i, j| if i == j { d } else if j == i + m { (-f(i), 0.0) } else if i == j + m { (f(j), 0.0) } else { ZERO })
        }
        // (I - beta v v') x = -sign(x1) norm(x) e1
        "house" => {
            if !is_vector(&args[0]) {
                return Err(p.error("X must be a vector"));
            }
            let mut v = elements(&args[0]);
            let norm = v.iter().fold(0.0_f64, |s, x| s.hypot(x.0.hypot(x.1)));
            let head = v[0].0.hypot(v[0].1);
            let mut beta = 1.0;
            if norm > 0.0 {
                let s = if head == 0.0 { (norm, 0.0) } else { scale(v[0], norm / head) };
                v[0] = add(v[0], s);
                beta = recip(mul(conj(s), v[0])).0;
            }
            return Ok(vec![ccol(&v), CMatrix::from_real(scalar(beta))]);
        }
        "invhess" => {
            let x = p.points("X must be an integer scalar, or a vector")?;
            let n = x.len();
            let y = args.get(1).map_or_else(|| x[..n.saturating_sub(1)].iter().map(|&v| scale(v, -1.0)).collect(), elements);
            if n > 0 && y.len() + 1 != n {
                return Err(p.error("Y must be a vector of length -1 than X"));
            }
            cbuild(n, n, |i, j| if i >= j { x[j - 1] } else { y[i - 1] })
        }
        "invol" => {
            let n = p.n_from(1)?;
            let mut a = Matrix::from_shape_fn((n, n), |(i, j)| 1.0 / f(i + j + 1));
            let mut d = -f(n);
            a.column_mut(0).mapv_inplace(|x| x * d);
            for i in 1..n {
                d = -(f((n + i) * (n - i)) * d) / f(i * i);
                a.row_mut(i).mapv_inplace(|x| x * d);
            }
            CMatrix::from_real(a)
        }
        "ipjfact" => {
            let n = p.n_from(2)?;
            let inverse = p.flag()?;
            let mut fact = vec![1.0; 2 * n + 1];
            for k in 1..fact.len() {
                fact[k] = fact[k - 1] * f(k);
            }
            build(n, n, |i, j| if inverse { 1.0 / fact[i + j] } else { fact[i + j] })
        }
        "jordbloc" => {
            let n = p.n()?;
            let lambda = p.numeric(1, 1.0, "LAMBDA")?;
            cbuild(n, n, |i, j| if i == j { lambda } else { unit(j == i + 1) })
        }
        "kahan" => {
            let (r, c) = p.dims("N must be a 1 or 2 element integer")?;
            let theta = p.numeric(1, 1.2, "THETA")?;
            let pert = p.numeric(2, 25.0, "PERT")?;
            let (s, k) = (sin(theta), scale(cos(theta), -1.0));
            cbuild(r, c, |i, j| match i.cmp(&j) {
                Ordering::Equal => add(powi(s, i - 1), scale(pert, eps * f(c + 1 - i))),
                Ordering::Less => mul(k, powi(s, i - 1)),
                Ordering::Greater => ZERO,
            })
        }
        "kms" => {
            let n = p.n()?;
            let rho = p.scalar(1, 0.5, "RHO must be a scalar")?;
            cbuild(n, n, |i, j| if j >= i { powi(rho, j - i) } else { conj(powi(rho, i - j)) })
        }
        "krylov" => {
            let (r, c) = args[0].dim();
            if r != c || r == 0 {
                return Err(p.error("A must be a square 2-D matrix"));
            }
            let a = if r == 1 {
                let n = p.n()?;
                CMatrix::from_real(Matrix::from_shape_fn((n, n), |_| randn_f64()))
            } else {
                args[0].clone()
            };
            let n = a.dim().0;
            let x = args.get(1).map_or_else(|| vec![ONE; n], elements);
            if x.len() != n {
                return Err(p.error("X must be a vector of length equal to A"));
            }
            let m = args.get(2).map_or(Some(n as i64), as_integer).ok_or_else(|| p.error("J must be an integer"))?;
            check_size(n as i64, m)?;
            let mut cols = vec![ccol(&x)];
            for k in 1..m.max(1) as usize {
                cols.push(crate::complex::mul(&a, &cols[k - 1])?);
            }
            crate::complex::cat(&cols, true)?
        }
        "lauchli" => {
            let n = p.n()?;
            let mu = p.scalar(1, eps.sqrt(), "MU must be a scalar")?;
            cbuild(n + 1, n, |i, j| if i == 1 { ONE } else if i == j + 1 { mu } else { ZERO })
        }
        "lehmer" => {
            let n = p.n()?;
            build(n, n, |i, j| f(i.min(j)) / f(i.max(j)))
        }
        "lesp" => match (p.n()?, args[0].re[[0, 0]]) {
            (0, n) => build(1, 1, |_, _| -(2.0 * n + 3.0)),
            (n, _) => build(n, n, |i, j| {
                if i == j {
                    -f(2 * i + 3)
                } else if j == i + 1 {
                    f(j)
                } else if i == j + 1 {
                    1.0 / f(i)
                } else {
                    0.0
                }
            }),
        },
        "lotkin" => {
            let n = p.n()?;
            build(n.max(1), n, |i, j| if i == 1 { 1.0 } else { 1.0 / f(i + j - 1) })
        }
        "minij" => {
            let n = p.n()?;
            build(n, n, |i, j| f(i.min(j)))
        }
        "moler" => {
            let n = p.n_from(1)?;
            let t = triw(n, n, p.scalar(1, -1.0, "ALPHA must be a scalar")?, n);
            crate::complex::mul(&t.ctranspose(), &t)?
        }
        "neumann" => {
            let (mut r, mut c) = p.dims("N must be a 1 or 2 element integer")?;
            if args[0].re.len() == 1 {
                let s = f(r).sqrt().round() as usize;
                if s * s != r {
                    return Err(p.error("N must be a perfect square"));
                }
                (r, c) = (s, s);
            }
            if r < 2 || c < 2 {
                return Err(p.error("each dimension must be at least 2"));
            }
            let t = build(r, r, |i, j| match i.abs_diff(j) {
                0 => 2.0,
                1 if i == 1 || i == r => -2.0,
                1 => -1.0,
                _ => 0.0,
            });
            return Ok(vec![kron_sum(&t.re, c)?, t]);
        }
        "orthog" => orthog(&p)?,
        "pei" => {
            let n = p.n()?;
            let alpha = p.scalar(1, 1.0, "ALPHA must be a scalar")?;
            cbuild(n, n, |i, j| if i == j { add(ONE, alpha) } else { ONE })
        }
        "poisson" => {
            let n = p.n()?;
            let t = build(n, n, |i, j| [2.0, -1.0, 0.0][i.abs_diff(j).min(2)]).re;
            kron_sum(&t, n)?
        }
        "prolate" => {
            let n = p.n()?.max(1);
            let w = p.scalar(1, 0.25, "W must be a scalar")?;
            cbuild(n, n, |i, j| {
                let k = f(i.abs_diff(j));
                let v = if k == 0.0 { scale(w, 2.0) } else { scale(sin(scale(w, 2.0 * PI * k)), 1.0 / (PI * k)) };
                if i > j { conj(v) } else { v }
            })
        }
        "redheff" => {
            let n = p.n()?;
            build(n, n.max(1), |i, j| (j == 1 || j % i == 0) as u8 as f64)
        }
        "riemann" => {
            let n = p.n()?;
            build(n, n, |i, j| if (j + 1) % (i + 1) == 0 { f(i) } else { -1.0 })
        }
        "smoke" => {
            let n = p.n_from(1)?;
            let open = p.flag()?;
            cbuild(n, n, |i, j| {
                if (i, j) == (n, 1) && !open {
                    ONE
                } else if i == j {
                    let t = 2.0 * PI * f(i) / f(n);
                    (t.cos(), t.sin())
                } else {
                    unit(j == i + 1)
                }
            })
        }
        "toeppd" => {
            let integer = |m: &CMatrix, what: &str| as_integer(m).ok_or_else(|| p.error(&format!("{what} must be a numeric integer")));
            let n = integer(&args[0], "N")?;
            let m = args.get(1).map_or(Ok(n), |m| integer(m, "M"))?;
            check_size(n, n.max(m))?;
            let (n, m) = (n.max(0) as usize, m.max(0) as usize);
            let weights = |k: usize| args.get(k).map_or_else(|| (0..m).map(|_| (rand_open(), 0.0)).collect(), elements);
            let (w, theta) = (weights(2), weights(3));
            if w.len() != m || theta.len() != m || m == 0 {
                return Err(p.error("W and THETA must be vectors of length M"));
            }
            build(n, n, |i, j| w.iter().zip(&theta).map(|(w, t)| w.0 * (2.0 * PI * t.0 * (f(i) - f(j))).cos()).sum())
        }
        "toeppen" => {
            let n = as_integer(&args[0]).ok_or_else(|| p.error("N must be a numeric integer"))?;
            check_size(n, n)?;
            let n = n.max(0) as usize;
            let mut c = [ZERO; 5];
            for (k, d) in [1.0, -10.0, 0.0, 10.0, 1.0].into_iter().enumerate() {
                c[k] = p.scalar(k + 1, d, "A, B, C, D and E must be numeric scalars")?;
            }
            cbuild(n, n, |i, j| if i.abs_diff(j) <= 2 { c[j + 2 - i] } else { ZERO })
        }
        "triw" => {
            let (r, c) = p.dims("N must be a 1 or 2 elements vector")?;
            let alpha = p.scalar(1, -1.0, "ALPHA must be a scalar")?;
            let bad = "K must be a numeric integer >= 0";
            let k = p.scalar(2, f(c) - 1.0, bad)?.0;
            if k.is_nan() || k < 0.0 || k.fract() != 0.0 {
                return Err(p.error(bad));
            }
            triw(r, c, alpha, k as usize)
        }
        "tridiag" => gallery_tridiag(&p)?,
        _ => return wilk(&p, nargout),
    };
    Ok(vec![a])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn real(name: &str, args: &[Matrix]) -> Matrix {
        dispatch(name, args, 1).unwrap().unwrap().remove(0)
    }

    fn c(re: &[f64], im: &[f64]) -> CMatrix {
        CMatrix { re: row(re.to_vec()), im: row(im.to_vec()) }
    }

    fn gal(name: &str, args: &[f64]) -> Matrix {
        let args: Vec<CMatrix> = args.iter().map(|&x| CMatrix::scalar(x, 0.0)).collect();
        gallery(name, &args, 1).unwrap().remove(0).re
    }

    #[test]
    fn new_names_reject_empty_calls() {
        for name in ["list_primes", "roundb", "cplxpair", "accumdim", "divergence", "curl", "randp", "randg"] {
            assert_eq!(dispatch(name, &[], 1).unwrap_err().to_string(), format!("Invalid call to {name}"));
        }
        assert!(dispatch("vec", &[scalar(1.0)], 1).unwrap().is_none());
    }

    #[test]
    fn pairs_use_tolerance_and_sort_reals_last() {
        let z = cplxpair(&c(&[4.0, 1.001, 1.0, -2.0], &[0.0, -1.0, 1.0, 0.0]), Some(&scalar(0.01)), None).unwrap();
        assert_eq!(z, c(&[1.0, 1.0, -2.0, 4.0], &[-1.0, 1.0, 0.0, 0.0]));
        assert!(cplxpair(&c(&[1.0, 2.0], &[1.0, -1.0]), None, None).is_err());
        assert!(cplxpair(&c(&[f64::NAN], &[0.0]), None, None).is_err());
    }

    #[test]
    fn accumdim_groups_slices() {
        let vals = CMatrix::from_real(array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let mut seen = vec![];
        let mut count = |x: CMatrix, d: usize| {
            seen.push((x.dim(), d));
            Ok(CMatrix::from_real(Matrix::from_elem((1, 2), x.dim().0 as f64)))
        };
        let subs = row(vec![1.0, 3.0, 1.0]);
        let out = accumdim(&subs, &vals, None, Some(&scalar(4.0)), Some(&CMatrix::scalar(-1.0, 0.0)), Some(&mut count)).unwrap();
        assert_eq!(out.re, array![[2.0, 2.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]]);
        assert_eq!(seen, [((2, 2), 1), ((1, 2), 1)]);
    }

    #[test]
    fn logspace_infinite_and_complex_limits() {
        let v = real("logspace", &[scalar(f64::NEG_INFINITY), scalar(1.0), scalar(5.0)]);
        assert!(v[[0, 1]].is_nan() && v[[0, 0]] == 0.0 && v[[0, 2]] == 0.0 && v[[0, 4]] == 10.0);
        let z = logspace(&[CMatrix::scalar(0.0, 0.0), CMatrix::scalar(1.0, 1.0), CMatrix::scalar(3.0, 0.0)]).unwrap();
        assert!((z.re[[0, 2]] + 6.68202).abs() < 1e-5 && (z.im[[0, 1]] - 2.88808).abs() < 1e-5);
    }

    #[test]
    fn samplers_have_the_right_moments() {
        crate::builtin::seed(7);
        for (name, p) in [("randp", 3.0), ("randp", 200.0), ("randp", 1e9), ("randg", 0.4), ("randg", 5.0)] {
            let x = real(name, &[scalar(p), scalar(1.0), scalar(20000.0)]);
            let mean = x.mean().unwrap();
            let var = x.mapv(|t| (t - mean).powi(2)).mean().unwrap();
            assert!((mean - p).abs() < 5.0 * (p / 20000.0).sqrt(), "{name}({p}) mean {mean}");
            assert!((var / p - 1.0).abs() < 0.12, "{name}({p}) variance {var}");
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(real("randp", &[scalar(bad)])[[0, 0]].is_nan() && real("randg", &[scalar(bad)])[[0, 0]].is_nan());
        }
        assert!(real("randp", &[scalar(0.0)])[[0, 0]] == 0.0 && real("randg", &[scalar(0.0)])[[0, 0]].is_nan());
        assert!(dispatch("randp", &[row(vec![1.0, 2.0]), scalar(2.0)], 1).is_err());
    }

    #[test]
    fn gallery_identities() {
        let a = gal("invol", &[4.0]);
        assert!((a.dot(&a) - Matrix::eye(4)).iter().all(|x| x.abs() < 1e-9));
        for k in [1.0, 2.0, 4.0, 5.0] {
            let q = gal("orthog", &[5.0, k]);
            assert!((q.dot(&q.t()) - Matrix::eye(5)).iter().all(|x| x.abs() < 1e-12), "orthog {k}");
        }
        let (d, x) = (gal("chebspec", &[6.0]), Matrix::from_shape_fn((6, 1), |(j, _)| (j as f64 * PI / 5.0).cos()));
        assert!((d.dot(&x.mapv(|t| t * t)) - 2.0 * &x).iter().all(|e| e.abs() < 1e-12));
        assert!(gallery("minij", &[CMatrix::scalar(1e6, 0.0)], 1).is_err());
    }
}
