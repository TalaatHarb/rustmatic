//! Frequently used numeric utilities that were missing: index conversion (sub2ind/ind2sub),
//! prime factorization, integer division, integer-type conversions (saturating rounding stored
//! as doubles), moving-window statistics, normalization, rescaling, histogram counts and angle
//! wrapping.
//!
//! Rustmatic has no integer or single-precision value types: `int32(x)` and friends round
//! half away from zero, saturate to the target range and map NaN to 0, but the result is
//! still stored as a double (later arithmetic is ordinary double arithmetic). `single(x)`
//! rounds every element to the nearest `f32` value.

use crate::{Error, Matrix, Result, row, scalar};

/// Name-based dispatcher used by [crate::builtin::call]. Returns Ok(None) for names this
/// module does not implement.
///
/// Only purely numeric argument forms are handled here; string options (`'Endpoints'`,
/// `'range'`, `'floor'`, ...) are parsed by the interpreter, which calls the public functions
/// of this module directly.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let one = |m: Matrix| Ok(Some(vec![m]));
    if let Some((lo, hi)) = int_range(name) {
        let [x] = args else { return Err(invalid(name)) };
        return one(to_integer(x, lo, hi));
    }
    match name {
        "single" => {
            let [x] = args else { return Err(invalid(name)) };
            one(x.mapv(|v| v as f32 as f64))
        }
        "intmax" | "intmin" if args.is_empty() => one(scalar(if name == "intmax" { i32::MAX as f64 } else { i32::MIN as f64 })),
        "sub2ind" => {
            if args.len() < 2 { return Err(invalid(name)); }
            one(sub2ind(&args[0], &args[1..])?)
        }
        "ind2sub" => {
            let [dims, ind] = args else { return Err(invalid(name)) };
            Ok(Some(ind2sub(dims, ind, nargout.max(1))?))
        }
        "factor" => {
            let [q] = args else { return Err(invalid(name)) };
            if q.len() != 1 { return Err(Error::new("factor: Q must be a real non-negative integer")); }
            let (all, uniq, counts) = factor(q[[0, 0]])?;
            Ok(Some(if nargout > 1 { vec![uniq, counts] } else { vec![all] }))
        }
        "idivide" => {
            let [a, b] = args else { return Err(invalid(name)) };
            one(idivide(a, b, "fix")?)
        }
        "movmean" | "movsum" | "movmedian" | "movmax" | "movmin" | "movstd" | "movvar" | "movprod" => {
            let kind = MovKind::from_name(name).unwrap();
            let weighted = matches!(kind, MovKind::Std | MovKind::Var);
            if args.len() < 2 || args.len() > if weighted { 4 } else { 3 } { return Err(invalid(name)); }
            let (kb, kf) = window_extent(&args[1], name)?;
            let opt = if weighted { args.get(2).map(crate::as_scalar).transpose()?.unwrap_or(0.0) } else { 0.0 };
            let dim = match args.get(if weighted { 3 } else { 2 }) {
                Some(d) => dim_value(d, name)?,
                None => crate::reduce::default_dim(&args[0]),
            };
            one(moving(&args[0], kb, kf, dim, kind, opt != 0.0, Endpoints::Shrink, false))
        }
        "normalize" => {
            if !(1..=2).contains(&args.len()) { return Err(invalid(name)); }
            let dim = match args.get(1) { Some(d) => dim_value(d, name)?, None => crate::reduce::default_dim(&args[0]) };
            one(normalize(&args[0], dim, &Normalization::zscore()))
        }
        "rescale" => {
            let (l, u) = match args {
                [_] => (0.0, 1.0),
                [_, l, u] => (crate::as_scalar(l)?, crate::as_scalar(u)?),
                _ => return Err(invalid(name)),
            };
            one(rescale(&args[0], l, u, None, None))
        }
        "histcounts" => {
            let (x, edges) = match args {
                [x] => (x, auto_edges(x, None, None, None)),
                [x, e] if e.len() == 1 => (x, auto_edges(x, Some(count_arg(e, name)?), None, None)),
                [x, e] => (x, e.iter().copied().collect()),
                _ => return Err(invalid(name)),
            };
            let (n, bins) = histcounts(x, &edges)?;
            let mut out = vec![n, row(edges), bins];
            out.truncate(nargout.max(1));
            Ok(Some(out))
        }
        "wrapTo180" | "wrapToPi" => {
            let [x] = args else { return Err(invalid(name)) };
            let half = if name == "wrapToPi" { std::f64::consts::PI } else { 180.0 };
            one(x.mapv(|v| wrap_half(v, half)))
        }
        "wrapTo360" | "wrapTo2Pi" => {
            let [x] = args else { return Err(invalid(name)) };
            let full = if name == "wrapTo2Pi" { 2.0 * std::f64::consts::PI } else { 360.0 };
            one(x.mapv(|v| wrap_full(v, full)))
        }
        _ => Ok(None),
    }
}

fn invalid(name: &str) -> Error {
    Error::new(format!("Invalid call to {name}"))
}

/// Extended numeric forms of core builtins that the basic dispatcher ignores: `round(x, n)`,
/// `find(x, n)` / `[r, c, v] = find(x)`, `sort(x, dim)` and `diff(x, order, dim)`.
/// [crate::builtin::call] consults this before its own (single-argument) implementations.
pub fn overrides(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    match (name, args) {
        ("round", [x, n]) => Ok(Some(vec![round_digits(x, crate::as_scalar(n)?)])),
        ("find", [x, rest @ ..]) if !rest.is_empty() || nargout >= 2 => {
            if rest.len() > 1 { return Err(invalid(name)); }
            let n = rest.first().map(|n| count_arg(n, name)).transpose()?;
            Ok(Some(find_n(x, n, false, nargout)))
        }
        ("sort", [x, d]) => {
            let (v, i) = sort_dim(x, dim_value(d, name)?, false);
            Ok(Some(if nargout >= 2 { vec![v, i] } else { vec![v] }))
        }
        ("diff", [x, rest @ ..]) if !rest.is_empty() => {
            if rest.len() > 2 { return Err(invalid(name)); }
            let order = if rest[0].is_empty() { 1 } else {
                let k = crate::as_scalar(&rest[0])?;
                if !(k >= 0.0) || k.fract() != 0.0 { return Err(Error::new("diff: order K must be non-negative")); }
                k as usize
            };
            let dim = rest.get(1).map(|d| dim_value(d, name)).transpose()?;
            Ok(Some(vec![diff_n(x, order, dim)]))
        }
        _ => Ok(None),
    }
}

/// `round(x, n)`: rounds to `n` digits after the decimal point (`n < 0` rounds to tens,
/// hundreds, ...), with halves rounded away from zero.
pub fn round_digits(x: &Matrix, n: f64) -> Matrix {
    let n = n.trunc();
    let p = 10f64.powf(n.abs());
    if n >= 0.0 { x.mapv(|v| (v * p).round() / p) } else { x.mapv(|v| (v / p).round() * p) }
}

/// `round(x, n, 'significant')`: rounds every element to `n` significant digits; zeros and
/// non-finite values are unchanged.
pub fn round_significant(x: &Matrix, n: f64) -> Matrix {
    x.mapv(|v| {
        if v == 0.0 || !v.is_finite() {
            return v;
        }
        let d = n - v.abs().log10().floor() - 1.0;
        round_digits(&scalar(v), d)[[0, 0]]
    })
}

/// `find` with an optional limit `n` (the first `n` hits, or the last `n` when `last`).
/// With `nargout >= 2` returns `[rows, cols, values]` (truncated to `nargout`); otherwise the
/// 1-based linear indices. Results are rows for row-vector input and columns otherwise.
pub fn find_n(x: &Matrix, n: Option<usize>, last: bool, nargout: usize) -> Vec<Matrix> {
    let r = x.nrows();
    let mut hits: Vec<(usize, usize)> = vec![];
    for j in 0..x.ncols() {
        for i in 0..r {
            if x[[i, j]] != 0.0 { hits.push((i, j)); }
        }
    }
    if let Some(n) = n {
        if last { hits.drain(..hits.len().saturating_sub(n)); } else { hits.truncate(n); }
    }
    let shape = |v: Vec<f64>| if r == 1 && x.ncols() != 1 { row(v) } else { crate::col(v) };
    if nargout < 2 {
        return vec![shape(hits.iter().map(|&(i, j)| (j * r + i + 1) as f64).collect())];
    }
    let mut out = vec![
        shape(hits.iter().map(|&(i, _)| (i + 1) as f64).collect()),
        shape(hits.iter().map(|&(_, j)| (j + 1) as f64).collect()),
        shape(hits.iter().map(|&(i, j)| x[[i, j]]).collect()),
    ];
    out.truncate(nargout);
    out
}

/// Sorts along `dim` (1 = each column, 2 = each row; larger dims leave `x` unchanged),
/// returning the values and 1-based permutation indices. The sort is stable and NaN is
/// placed last (first when `descending`), as in Octave.
pub fn sort_dim(x: &Matrix, dim: usize, descending: bool) -> (Matrix, Matrix) {
    let sorted = |v: &[f64]| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| {
            let o = v[a].total_cmp(&v[b]);
            if descending { o.reverse() } else { o }
        });
        idx
    };
    let (mut vals, mut idxs) = (x.clone(), Matrix::ones(x.dim()));
    match dim {
        1 => for j in 0..x.ncols() {
            let v = x.column(j).to_vec();
            for (k, &p) in sorted(&v).iter().enumerate() { vals[[k, j]] = v[p]; idxs[[k, j]] = (p + 1) as f64; }
        },
        2 => for i in 0..x.nrows() {
            let v = x.row(i).to_vec();
            for (k, &p) in sorted(&v).iter().enumerate() { vals[[i, k]] = v[p]; idxs[[i, k]] = (p + 1) as f64; }
        },
        _ => {}
    }
    (vals, idxs)
}

/// `diff(x, order, dim)`: repeated first differences along `dim` (default: first
/// non-singleton dimension, moving on to the next dimension once it is exhausted, as Octave
/// does when `dim` is omitted).
pub fn diff_n(x: &Matrix, order: usize, dim: Option<usize>) -> Matrix {
    let mut m = x.clone();
    for _ in 0..order {
        let d = match dim {
            Some(d) => d,
            None if m.nrows() > 1 => 1,
            None if m.ncols() > 1 => 2,
            None => return Matrix::zeros((if m.nrows() == 1 && x.nrows() == 1 { 1 } else { 0 }, 0)),
        };
        if d > 2 { return Matrix::zeros((0, 0)); }
        m = map_vectors(&m, d, |v| v.windows(2).map(|w| w[1] - w[0]).collect());
    }
    m
}

fn count_arg(m: &Matrix, name: &str) -> Result<usize> {
    let v = crate::as_scalar(m)?;
    if !(v >= 1.0) || v.fract() != 0.0 {
        return Err(Error::new(format!("{name}: number of bins must be a positive integer")));
    }
    Ok(v as usize)
}

fn dim_value(d: &Matrix, name: &str) -> Result<usize> {
    let v = crate::as_scalar(d)?;
    if !(v >= 1.0) || v.fract() != 0.0 {
        return Err(Error::new(format!("{name}: DIM must be a positive integer")));
    }
    Ok(v as usize)
}

/// Column-major (Octave linear order) copy of the elements.
fn linear(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

/// Builds an `r x c` matrix from column-major data.
fn from_linear(r: usize, c: usize, data: &[f64]) -> Matrix {
    Matrix::from_shape_fn((r, c), |(i, j)| data[j * r + i])
}

/// Applies `f` to every column (`dim == 1`) or row (`dim == 2`); for higher dimensions every
/// element is its own vector. `f` may return a different length (all calls must agree).
fn map_vectors(x: &Matrix, dim: usize, f: impl Fn(&[f64]) -> Vec<f64>) -> Matrix {
    let (r, c) = x.dim();
    match dim {
        1 => {
            let cols: Vec<Vec<f64>> = (0..c).map(|j| f(&x.column(j).to_vec())).collect();
            let n = cols.first().map_or(if c == 0 { r } else { 0 }, Vec::len);
            Matrix::from_shape_fn((n, c), |(i, j)| cols[j][i])
        }
        2 => {
            let rows: Vec<Vec<f64>> = (0..r).map(|i| f(&x.row(i).to_vec())).collect();
            let n = rows.first().map_or(if r == 0 { c } else { 0 }, Vec::len);
            Matrix::from_shape_fn((r, n), |(i, j)| rows[i][j])
        }
        _ => x.mapv(|v| f(&[v]).first().copied().unwrap_or(f64::NAN)),
    }
}

/// Target range of an integer conversion function (`int8` ... `uint64`), or `None`.
pub fn int_range(name: &str) -> Option<(f64, f64)> {
    Some(match name {
        "int8" => (i8::MIN as f64, i8::MAX as f64),
        "uint8" => (0.0, u8::MAX as f64),
        "int16" => (i16::MIN as f64, i16::MAX as f64),
        "uint16" => (0.0, u16::MAX as f64),
        "int32" => (i32::MIN as f64, i32::MAX as f64),
        "uint32" => (0.0, u32::MAX as f64),
        "int64" => (i64::MIN as f64, i64::MAX as f64),
        "uint64" => (0.0, u64::MAX as f64),
        _ => return None,
    })
}

/// Integer conversion: rounds half away from zero, saturates to `[lo, hi]` and maps NaN to 0.
pub fn to_integer(x: &Matrix, lo: f64, hi: f64) -> Matrix {
    x.mapv(|v| if v.is_nan() { 0.0 } else { v.round().clamp(lo, hi) })
}

/// `idivide(a, b, op)`: elementwise `a ./ b` rounded with `op` (`"fix"`, `"round"`, `"floor"`
/// or `"ceil"`).
pub fn idivide(a: &Matrix, b: &Matrix, op: &str) -> Result<Matrix> {
    let q = crate::ops::ediv(a, b)?;
    let f: fn(f64) -> f64 = match op {
        "fix" => f64::trunc,
        "round" => f64::round,
        "floor" => f64::floor,
        "ceil" => f64::ceil,
        _ => return Err(Error::new(format!("idivide: unrecognized rounding type \"{op}\""))),
    };
    Ok(q.mapv(f))
}

fn check_dims(dims: &Matrix, name: &str) -> Result<Vec<f64>> {
    let dims = linear(dims);
    if dims.is_empty() || dims.iter().any(|&d| !(d >= 0.0) || d.fract() != 0.0) {
        return Err(Error::new(format!("{name}: DIMS must contain integers")));
    }
    Ok(dims)
}

/// Extent of each of `n` subscripts: the leading dimensions, with the last subscript
/// spanning all remaining dimensions.
fn extents(dims: &[f64], n: usize) -> Vec<f64> {
    let mut e: Vec<f64> = dims.iter().take(n).copied().collect();
    e.resize(n, 1.0);
    if n < dims.len() {
        e[n - 1] = dims[n - 1..].iter().product();
    }
    e
}

/// `sub2ind(dims, i, j, ...)`: 1-based subscripts to column-major linear indices. When fewer
/// subscripts than dimensions are given, the last subscript spans the remaining dimensions.
pub fn sub2ind(dims: &Matrix, subs: &[Matrix]) -> Result<Matrix> {
    let dims = check_dims(dims, "sub2ind")?;
    let shape = subs[0].dim();
    if subs.iter().any(|s| s.dim() != shape) {
        return Err(Error::new("sub2ind: all subscripts must be of the same size"));
    }
    let ext = extents(&dims, subs.len());
    let cols: Vec<Vec<f64>> = subs.iter().map(linear).collect();
    let mut out = vec![0.0; cols[0].len()];
    for (k, o) in out.iter_mut().enumerate() {
        let (mut idx, mut stride) = (0.0, 1.0);
        for (s, &e) in cols.iter().zip(&ext) {
            let v = s[k];
            if v.fract() != 0.0 {
                return Err(Error::new("sub2ind: subscripts must be either integers 1 to (2^63)-1 or logicals"));
            }
            if v < 1.0 || v > e {
                return Err(Error::new("sub2ind: index out of range"));
            }
            idx += (v - 1.0) * stride;
            stride *= e;
        }
        *o = idx + 1.0;
    }
    Ok(from_linear(shape.0, shape.1, &out))
}

/// `[s1, s2, ...] = ind2sub(dims, ind)`: linear indices to `nout` subscript arrays; the last
/// output absorbs any remaining dimensions.
pub fn ind2sub(dims: &Matrix, ind: &Matrix, nout: usize) -> Result<Vec<Matrix>> {
    let dims = check_dims(dims, "ind2sub")?;
    let total: f64 = dims.iter().product();
    let ext = extents(&dims, nout);
    let (r, c) = ind.dim();
    let vals = linear(ind);
    let mut outs = vec![vec![0.0; vals.len()]; nout];
    for (k, &v) in vals.iter().enumerate() {
        if v.fract() != 0.0 || v < 1.0 {
            return Err(Error::new("ind2sub: subscripts must be either integers 1 to (2^63)-1 or logicals"));
        }
        if v > total {
            return Err(Error::new("ind2sub: index out of range"));
        }
        let mut rest = v - 1.0;
        for (o, &e) in outs.iter_mut().zip(&ext) {
            o[k] = rest % e + 1.0;
            rest = (rest / e).floor();
        }
    }
    Ok(outs.iter().map(|o| from_linear(r, c, o)).collect())
}

/// Prime factorization of a non-negative integer `q <= flintmax`. Returns all prime factors in
/// ascending order (with repetition), the distinct primes and their multiplicities.
/// `factor(0)` and `factor(1)` return `q` itself (with empty distinct/multiplicity rows).
pub fn factor(q: f64) -> Result<(Matrix, Matrix, Matrix)> {
    if !(q >= 0.0) || q.fract() != 0.0 || !q.is_finite() {
        return Err(Error::new("factor: Q must be a real non-negative integer"));
    }
    if q > 2f64.powi(53) {
        return Err(Error::new("factor: Q too large to factor (> flintmax)"));
    }
    if q < 2.0 {
        return Ok((scalar(q), row(vec![q]), row(vec![1.0])));
    }
    let mut n = q as u64;
    let mut ps = vec![];
    let mut d = 2u64;
    while d * d <= n {
        while n % d == 0 {
            ps.push(d as f64);
            n /= d;
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        ps.push(n as f64);
    }
    let (mut uniq, mut counts) = (vec![], vec![]);
    for &p in &ps {
        if uniq.last() == Some(&p) {
            *counts.last_mut().unwrap() += 1.0;
        } else {
            uniq.push(p);
            counts.push(1.0);
        }
    }
    Ok((row(ps), row(uniq), row(counts)))
}

/// Statistic computed by a moving-window function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovKind {
    Mean,
    Sum,
    Median,
    Max,
    Min,
    Std,
    Var,
    Prod,
}

impl MovKind {
    /// Maps `movmean` ... `movprod` to the statistic.
    pub fn from_name(name: &str) -> Option<MovKind> {
        Some(match name {
            "movmean" => MovKind::Mean,
            "movsum" => MovKind::Sum,
            "movmedian" => MovKind::Median,
            "movmax" => MovKind::Max,
            "movmin" => MovKind::Min,
            "movstd" => MovKind::Std,
            "movvar" => MovKind::Var,
            "movprod" => MovKind::Prod,
            _ => return None,
        })
    }

    fn apply(self, v: &[f64], population: bool) -> f64 {
        let n = v.len() as f64;
        match self {
            MovKind::Sum => v.iter().sum(),
            MovKind::Prod => v.iter().product(),
            MovKind::Mean => if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / n },
            MovKind::Median => {
                let mut s = v.to_vec();
                s.sort_by(f64::total_cmp);
                let m = s.len();
                if m == 0 { f64::NAN } else if m % 2 == 1 { s[m / 2] } else { (s[m / 2 - 1] + s[m / 2]) / 2.0 }
            }
            // Like Octave's max/min, NaNs are skipped unless every value is NaN.
            MovKind::Max => v.iter().copied().filter(|x| !x.is_nan()).reduce(f64::max).unwrap_or(f64::NAN),
            MovKind::Min => v.iter().copied().filter(|x| !x.is_nan()).reduce(f64::min).unwrap_or(f64::NAN),
            MovKind::Std | MovKind::Var => {
                if v.is_empty() {
                    return f64::NAN;
                }
                if v.len() == 1 {
                    return if v[0].is_finite() { 0.0 } else { f64::NAN };
                }
                let m = v.iter().sum::<f64>() / n;
                let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / if population { n } else { n - 1.0 };
                if self == MovKind::Std { var.sqrt() } else { var }
            }
        }
    }
}

/// Treatment of windows that extend past either end of the data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Endpoints {
    /// Use the part of the window that lies inside the data (the default).
    Shrink,
    /// Drop outputs whose window is incomplete (the result is shorter).
    Discard,
    /// Replace outputs whose window is incomplete with this value (`'fill'` means NaN).
    Fill(f64),
}

/// Converts a window-length argument to `(before, after)` counts: an odd scalar `w` gives
/// `(w-1)/2` on both sides, an even one `(w/2, w/2-1)`, and `[kb kf]` is used as is.
pub fn window_extent(w: &Matrix, name: &str) -> Result<(usize, usize)> {
    let bad = || Error::new(format!("{name}: WLEN must be a positive integer or a 2-element array of non-negative integers"));
    let v = linear(w);
    match v[..] {
        [w] if w >= 1.0 && w.fract() == 0.0 => {
            let w = w as usize;
            Ok(if w % 2 == 1 { ((w - 1) / 2, (w - 1) / 2) } else { (w / 2, w / 2 - 1) })
        }
        [w] if w > 1.0 && w.is_finite() => {
            let h = (w / 2.0).floor() as usize;
            Ok((h, h))
        }
        [a, b] if a >= 0.0 && b >= 0.0 && a.fract() == 0.0 && b.fract() == 0.0 => Ok((a as usize, b as usize)),
        _ => Err(bad()),
    }
}

/// Moving-window statistic along `dim` with `kb` elements before and `kf` after each point.
/// `population` selects the `1/n` normalization for `movstd`/`movvar` (default `1/(n-1)`);
/// `omitnan` drops NaNs from every window.
#[allow(clippy::too_many_arguments)]
pub fn moving(x: &Matrix, kb: usize, kf: usize, dim: usize, kind: MovKind, population: bool, ends: Endpoints, omitnan: bool) -> Matrix {
    map_vectors(x, dim, |v| {
        let n = v.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let complete = i >= kb && i + kf < n;
            if !complete {
                match ends {
                    Endpoints::Discard => continue,
                    Endpoints::Fill(f) => {
                        out.push(f);
                        continue;
                    }
                    Endpoints::Shrink => {}
                }
            }
            let (lo, hi) = (i.saturating_sub(kb), (i + kf).min(n - 1));
            let w: Vec<f64> = v[lo..=hi].iter().copied().filter(|x| !omitnan || !x.is_nan()).collect();
            out.push(kind.apply(&w, population));
        }
        out
    })
}

/// Centering used by [`normalize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Center {
    Mean,
    Median,
    Value(f64),
}

/// Scaling used by [`normalize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scale {
    /// Sample standard deviation.
    Std,
    /// Median absolute deviation from the median.
    Mad,
    /// The first element of each vector.
    First,
    Value(f64),
}

/// A `normalize` method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Normalization {
    /// `(x - center) ./ scale`, either part optional (`'zscore'`, `'center'`, `'scale'`).
    Affine { center: Option<Center>, scale: Option<Scale> },
    /// Linear map of each vector onto `[a, b]` (`'range'`).
    Range(f64, f64),
    /// Division by the p-norm of each vector (`'norm'`, p may be `Inf`).
    Norm(f64),
}

impl Normalization {
    /// The default `'zscore'` method: center by the mean, scale by the standard deviation.
    pub fn zscore() -> Normalization {
        Normalization::Affine { center: Some(Center::Mean), scale: Some(Scale::Std) }
    }
}

fn median_of(v: &[f64]) -> f64 {
    MovKind::Median.apply(v, false)
}

/// `normalize(x, dim, method)`: normalizes every vector along `dim`. Constant vectors give
/// NaN for the z-score (0/0), as the literal formula does.
pub fn normalize(x: &Matrix, dim: usize, method: &Normalization) -> Matrix {
    let method = *method;
    map_vectors(x, dim, move |v| {
        let n = v.len() as f64;
        match method {
            Normalization::Affine { center, scale } => {
                let c = match center {
                    None => 0.0,
                    Some(Center::Mean) => v.iter().sum::<f64>() / n,
                    Some(Center::Median) => median_of(v),
                    Some(Center::Value(c)) => c,
                };
                let s = match scale {
                    None => 1.0,
                    Some(Scale::Std) => MovKind::Std.apply(v, false),
                    Some(Scale::Mad) => {
                        let m = median_of(v);
                        median_of(&v.iter().map(|x| (x - m).abs()).collect::<Vec<_>>())
                    }
                    Some(Scale::First) => v.first().copied().unwrap_or(f64::NAN),
                    Some(Scale::Value(s)) => s,
                };
                v.iter().map(|x| (x - c) / s).collect()
            }
            Normalization::Range(a, b) => {
                let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                v.iter().map(|x| a + (x - lo) / (hi - lo) * (b - a)).collect()
            }
            Normalization::Norm(p) => {
                let norm = if p.is_infinite() {
                    v.iter().map(|x| x.abs()).fold(0.0, f64::max)
                } else {
                    v.iter().map(|x| x.abs().powf(p)).sum::<f64>().powf(1.0 / p)
                };
                v.iter().map(|x| x / norm).collect()
            }
        }
    })
}

/// `rescale(x, l, u)`: maps the range of all elements linearly onto `[l, u]`. `inmin`/`inmax`
/// override the input range (values outside it are clamped). Constant input maps to `l`.
pub fn rescale(x: &Matrix, l: f64, u: f64, inmin: Option<f64>, inmax: Option<f64>) -> Matrix {
    let lo = inmin.unwrap_or_else(|| x.iter().copied().fold(f64::INFINITY, f64::min));
    let hi = inmax.unwrap_or_else(|| x.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    x.mapv(|v| {
        if v.is_nan() {
            return f64::NAN;
        }
        if hi == lo {
            return l;
        }
        l + (v.clamp(lo, hi) - lo) / (hi - lo) * (u - l)
    })
}

/// Rounds a raw bin width to a "nice" value `{1, 2, 5, 10} * 10^k` (nearest on a log scale).
fn nice_width(raw: f64) -> f64 {
    let p = 10f64.powf(raw.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * p)
        .min_by(|a, b| (a / raw).ln().abs().total_cmp(&(b / raw).ln().abs()))
        .unwrap()
}

/// Bin edges for `histcounts`. With `nbins` the data range (or `limits`) is split uniformly;
/// with `binwidth` edges are multiples of the width covering the data; otherwise a Scott's
/// rule width rounded to a nice value is used. Constant data gets a unit-width bin around it.
pub fn auto_edges(x: &Matrix, nbins: Option<usize>, binwidth: Option<f64>, limits: Option<(f64, f64)>) -> Vec<f64> {
    let data: Vec<f64> = x
        .iter()
        .copied()
        .filter(|v| v.is_finite() && limits.is_none_or(|(a, b)| *v >= a && *v <= b))
        .collect();
    let (lo, hi) = match limits {
        Some(l) => l,
        None if data.is_empty() => (0.0, 1.0),
        None => (
            data.iter().copied().fold(f64::INFINITY, f64::min),
            data.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ),
    };
    let uniform = |a: f64, b: f64, n: usize| (0..=n).map(|i| a + (b - a) * i as f64 / n as f64).collect::<Vec<_>>();
    if let Some(n) = nbins {
        return if hi > lo { uniform(lo, hi, n) } else { uniform(lo - 0.5, hi + 0.5, n) };
    }
    if limits.is_none() && hi == lo && binwidth.is_none() {
        return vec![lo - 0.5, lo + 0.5];
    }
    let width = binwidth.unwrap_or_else(|| {
        let n = data.len() as f64;
        let sd = if data.len() > 1 { MovKind::Std.apply(&data, false) } else { 0.0 };
        let raw = 3.5 * sd / n.cbrt();
        if raw > 0.0 { nice_width(raw) } else { 1.0 }
    });
    if limits.is_some() {
        let n = ((hi - lo) / width).ceil().max(1.0) as usize;
        return if binwidth.is_some() {
            (0..=n).map(|i| (lo + i as f64 * width).min(hi)).collect()
        } else {
            uniform(lo, hi, n)
        };
    }
    let start = (lo / width).floor() * width;
    let mut stop = (hi / width).ceil() * width;
    if stop <= start {
        stop = start + width;
    }
    let n = ((stop - start) / width).round().max(1.0) as usize;
    (0..=n).map(|i| start + i as f64 * width).collect()
}

/// Counts of `x` in the bins `[e_k, e_{k+1})` (the last bin also includes its right edge), and
/// the 1-based bin of every element (0 when outside the edges or NaN).
pub fn histcounts(x: &Matrix, edges: &[f64]) -> Result<(Matrix, Matrix)> {
    if edges.len() < 2 || edges.windows(2).any(|w| !(w[1] > w[0])) {
        return Err(Error::new("histcounts: EDGES must be a monotonically increasing vector with at least 2 elements"));
    }
    let nb = edges.len() - 1;
    let mut counts = vec![0.0; nb];
    let bins = x.mapv(|v| {
        if !(v >= edges[0] && v <= edges[nb]) {
            return 0.0;
        }
        let k = edges.partition_point(|&e| e <= v).saturating_sub(1).min(nb - 1);
        counts[k] += 1.0;
        (k + 1) as f64
    });
    Ok((row(counts), bins))
}

/// Applies a histogram `'Normalization'` (`count`, `probability`, `countdensity`, `pdf`,
/// `cumcount`, `cdf`) to `counts`; `total` is the number of input elements.
pub fn normalize_counts(counts: &Matrix, edges: &[f64], total: usize, kind: &str) -> Result<Matrix> {
    let widths: Vec<f64> = edges.windows(2).map(|w| w[1] - w[0]).collect();
    let n = total as f64;
    let c: Vec<f64> = counts.iter().copied().collect();
    let cum = |v: Vec<f64>| v.iter().scan(0.0, |s, x| { *s += x; Some(*s) }).collect::<Vec<_>>();
    let out = match kind.to_ascii_lowercase().as_str() {
        "count" => c,
        "probability" => c.iter().map(|x| x / n).collect(),
        "countdensity" => c.iter().zip(&widths).map(|(x, w)| x / w).collect(),
        "pdf" => c.iter().zip(&widths).map(|(x, w)| x / (n * w)).collect(),
        "cumcount" => cum(c),
        "cdf" => cum(c).into_iter().map(|x| x / n).collect(),
        other => return Err(Error::new(format!("histcounts: unknown Normalization '{other}'"))),
    };
    Ok(row(out))
}

/// Wraps values outside `[-half, half]` into that interval (`wrapTo180`, `wrapToPi`);
/// positive odd multiples of `half` map to `half`.
fn wrap_half(v: f64, half: f64) -> f64 {
    if (-half..=half).contains(&v) { v } else { wrap_full(v + half, 2.0 * half) - half }
}

/// Wraps into `[0, full]` (`wrapTo360`, `wrapTo2Pi`); positive multiples of `full` map to `full`.
fn wrap_full(v: f64, full: f64) -> f64 {
    let r = v.rem_euclid(full);
    if r == 0.0 && v > 0.0 { full } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn bcall(name: &str, args: &[Matrix], nargout: usize) -> Vec<Matrix> {
        crate::builtin::call(name, args, nargout).unwrap().unwrap()
    }

    #[test]
    fn round_to_significant_digits() {
        let x = array![[123.456, -0.0012345, 0.0, f64::INFINITY]];
        let r = round_significant(&x, 2.0);
        assert_eq!(r[[0, 0]], 120.0);
        assert!((r[[0, 1]] + 0.0012).abs() < 1e-15);
        assert_eq!((r[[0, 2]], r[[0, 3]]), (0.0, f64::INFINITY));
    }

    #[test]
    fn extended_core_forms() {
        assert_eq!(bcall("round", &[row(vec![3.14159, -2.555]), scalar(2.0)], 1)[0], row(vec![3.14, -2.56]));
        assert_eq!(round_digits(&scalar(1250.0), -2.0), scalar(1300.0));
        let x = row(vec![0.0, 3.0, 0.0, 4.0, 5.0]);
        assert_eq!(bcall("find", &[x.clone(), scalar(2.0)], 1)[0], row(vec![2.0, 4.0]));
        assert_eq!(find_n(&x, Some(1), true, 1)[0], row(vec![5.0]));
        let m = array![[0.0, 7.0], [6.0, 0.0]];
        let rcv = bcall("find", &[m.clone()], 3);
        assert_eq!(rcv, vec![crate::col(vec![2.0, 1.0]), crate::col(vec![1.0, 2.0]), crate::col(vec![6.0, 7.0])]);
        let (v, i) = sort_dim(&array![[3.0, 1.0, 2.0], [0.0, 5.0, 4.0]], 2, true);
        assert_eq!(v, array![[3.0, 2.0, 1.0], [5.0, 4.0, 0.0]]);
        assert_eq!(i, array![[1.0, 3.0, 2.0], [2.0, 3.0, 1.0]]);
        assert_eq!(bcall("sort", &[m, scalar(2.0)], 1)[0], array![[0.0, 7.0], [0.0, 6.0]]);
        assert_eq!(diff_n(&row(vec![1.0, 4.0, 9.0, 16.0]), 2, None), row(vec![2.0, 2.0]));
        assert_eq!(bcall("diff", &[array![[1.0, 2.0], [4.0, 8.0]], scalar(1.0), scalar(2.0)], 1)[0], crate::col(vec![1.0, 4.0]));
    }

    fn call(name: &str, args: &[Matrix], nargout: usize) -> Vec<Matrix> {
        dispatch(name, args, nargout).unwrap().unwrap()
    }

    #[test]
    fn sub2ind_and_ind2sub_round_trip() {
        let idx = sub2ind(&row(vec![3.0, 4.0]), &[row(vec![2.0, 3.0]), row(vec![1.0, 4.0])]).unwrap();
        assert_eq!(idx, row(vec![2.0, 12.0]));
        let subs = ind2sub(&row(vec![3.0, 4.0]), &row(vec![2.0, 12.0]), 2).unwrap();
        assert_eq!(subs, vec![row(vec![2.0, 3.0]), row(vec![1.0, 4.0])]);
        // A single output keeps the linear index; three outputs over 2-D dims add ones.
        assert_eq!(ind2sub(&row(vec![3.0, 4.0]), &scalar(7.0), 1).unwrap(), vec![scalar(7.0)]);
        assert_eq!(ind2sub(&row(vec![2.0, 3.0, 4.0]), &scalar(24.0), 2).unwrap(), vec![scalar(2.0), scalar(12.0)]);
        assert!(sub2ind(&row(vec![2.0, 2.0]), &[scalar(3.0), scalar(1.0)]).unwrap_err().0.contains("out of range"));
        assert!(ind2sub(&row(vec![2.0, 2.0]), &scalar(5.0), 2).is_err());
    }

    #[test]
    fn factor_lists_primes_and_multiplicities() {
        assert_eq!(call("factor", &[scalar(360.0)], 1), vec![row(vec![2.0, 2.0, 2.0, 3.0, 3.0, 5.0])]);
        assert_eq!(call("factor", &[scalar(360.0)], 2), vec![row(vec![2.0, 3.0, 5.0]), row(vec![3.0, 2.0, 1.0])]);
        assert_eq!(call("factor", &[scalar(97.0)], 1), vec![scalar(97.0)]);
        assert_eq!(call("factor", &[scalar(1.0)], 1), vec![scalar(1.0)]);
        assert!(dispatch("factor", &[scalar(-4.0)], 1).is_err());
    }

    #[test]
    fn idivide_rounding_modes() {
        let a = row(vec![7.0, -7.0]);
        let b = scalar(2.0);
        assert_eq!(idivide(&a, &b, "fix").unwrap(), row(vec![3.0, -3.0]));
        assert_eq!(idivide(&a, &b, "round").unwrap(), row(vec![4.0, -4.0]));
        assert_eq!(idivide(&a, &b, "floor").unwrap(), row(vec![3.0, -4.0]));
        assert_eq!(idivide(&a, &b, "ceil").unwrap(), row(vec![4.0, -3.0]));
        assert!(idivide(&a, &b, "bogus").is_err());
    }

    #[test]
    fn integer_conversions_round_and_saturate() {
        let x = row(vec![2.5, -2.5, 300.0, -1.0, f64::NAN]);
        assert_eq!(call("uint8", &[x.clone()], 1)[0], row(vec![3.0, 0.0, 255.0, 0.0, 0.0]));
        assert_eq!(call("int8", &[x], 1)[0], row(vec![3.0, -3.0, 127.0, -1.0, 0.0]));
        assert_eq!(call("int32", &[scalar(1e10)], 1)[0], scalar(2147483647.0));
        assert_eq!(call("single", &[scalar(0.1)], 1)[0], scalar(0.1f32 as f64));
    }

    #[test]
    fn moving_statistics_shrink_discard_and_fill() {
        let x = row(vec![4.0, 8.0, 6.0, -1.0, -2.0, -3.0]);
        assert_eq!(call("movmean", &[x.clone(), scalar(3.0)], 1)[0], row(vec![6.0, 6.0, 13.0 / 3.0, 1.0, -2.0, -2.5]));
        assert_eq!(call("movsum", &[x.clone(), row(vec![1.0, 0.0])], 1)[0], row(vec![4.0, 12.0, 14.0, 5.0, -3.0, -5.0]));
        assert_eq!(call("movmax", &[x.clone(), scalar(2.0)], 1)[0], row(vec![4.0, 8.0, 8.0, 6.0, -1.0, -2.0]));
        assert_eq!(moving(&x, 1, 1, 2, MovKind::Median, false, Endpoints::Discard, false), row(vec![6.0, 6.0, -1.0, -2.0]));
        let filled = moving(&x, 1, 1, 2, MovKind::Min, false, Endpoints::Fill(0.0), false);
        assert_eq!(filled, row(vec![0.0, 4.0, -1.0, -2.0, -3.0, 0.0]));
        let s = call("movstd", &[row(vec![1.0, 2.0, 3.0]), scalar(3.0)], 1)[0].clone();
        assert!((s[[0, 1]] - 1.0).abs() < 1e-12 && (s[[0, 0]] - 0.5f64.sqrt()).abs() < 1e-12);
        // Columns are processed independently for matrices.
        let m = array![[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
        assert_eq!(call("movsum", &[m, scalar(2.0)], 1)[0], array![[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]]);
        assert!(window_extent(&scalar(0.0), "movmean").is_err());
    }

    #[test]
    fn normalize_methods() {
        let x = row(vec![1.0, 2.0, 3.0]);
        assert_eq!(call("normalize", &[x.clone()], 1)[0], row(vec![-1.0, 0.0, 1.0]));
        assert_eq!(normalize(&x, 2, &Normalization::Range(0.0, 1.0)), row(vec![0.0, 0.5, 1.0]));
        assert_eq!(normalize(&x, 2, &Normalization::Affine { center: Some(Center::Mean), scale: None }), row(vec![-1.0, 0.0, 1.0]));
        assert_eq!(normalize(&row(vec![3.0, 4.0]), 2, &Normalization::Norm(2.0)), row(vec![0.6, 0.8]));
        let cols = normalize(&array![[1.0, 0.0], [3.0, 4.0]], 1, &Normalization::Range(-1.0, 1.0));
        assert_eq!(cols, array![[-1.0, -1.0], [1.0, 1.0]]);
    }

    #[test]
    fn rescale_maps_range() {
        assert_eq!(call("rescale", &[row(vec![2.0, 4.0, 6.0])], 1)[0], row(vec![0.0, 0.5, 1.0]));
        assert_eq!(call("rescale", &[row(vec![2.0, 4.0, 6.0]), scalar(-1.0), scalar(1.0)], 1)[0], row(vec![-1.0, 0.0, 1.0]));
        assert_eq!(rescale(&row(vec![0.0, 5.0, 10.0]), 0.0, 1.0, Some(2.0), Some(6.0)), row(vec![0.0, 0.75, 1.0]));
        assert_eq!(rescale(&row(vec![3.0, 3.0]), 0.0, 1.0, None, None), row(vec![0.0, 0.0]));
    }

    #[test]
    fn histcounts_with_edges_and_bins() {
        let x = row(vec![1.0, 2.0, 2.0, 3.0, 5.0, 7.0]);
        let r = call("histcounts", &[x.clone(), row(vec![0.0, 2.0, 4.0, 6.0])], 3);
        assert_eq!(r[0], row(vec![1.0, 3.0, 1.0]));
        assert_eq!(r[2], row(vec![1.0, 2.0, 2.0, 2.0, 3.0, 0.0]));
        let r = call("histcounts", &[x.clone(), scalar(3.0)], 2);
        assert_eq!(r[1], row(vec![1.0, 3.0, 5.0, 7.0]));
        assert_eq!(r[0], row(vec![3.0, 1.0, 2.0]));
        let auto = auto_edges(&x, None, None, None);
        assert!(auto[0] <= 1.0 && *auto.last().unwrap() >= 7.0);
        let p = normalize_counts(&row(vec![1.0, 3.0]), &[0.0, 1.0, 2.0], 4, "cdf").unwrap();
        assert_eq!(p, row(vec![0.25, 1.0]));
        assert!(histcounts(&x, &[1.0, 1.0]).is_err());
    }

    #[test]
    fn angle_wrapping() {
        assert_eq!(call("wrapTo180", &[row(vec![190.0, -190.0, 540.0, 180.0])], 1)[0], row(vec![-170.0, 170.0, 180.0, 180.0]));
        assert_eq!(call("wrapTo360", &[row(vec![-10.0, 720.0, 0.0])], 1)[0], row(vec![350.0, 360.0, 0.0]));
    }
}
