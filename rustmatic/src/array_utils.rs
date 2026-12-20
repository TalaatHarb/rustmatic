//! Array utilities: numerical gradients, lookup, sorting checks, accumulation, element repetition, permutations and higher-order statistics.
//!
//! Everything here works on real 2-D matrices. Dimension arguments are one-based like in
//! Octave; dimension 1 runs down columns and dimension 2 along rows. Where Octave would create
//! an N-D array, these functions report that N-D arrays are unsupported instead.

use std::cmp::Ordering;

use crate::builtin::rand_f64;
use crate::{Error, Matrix, Result, col, row, scalar};

/// Dispatches the builtins implemented in this module. Returns Ok(None) for other names.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let nout = nargout.max(1);
    let arity = |lo: usize, hi: usize, max_out: usize| -> Result<()> {
        if args.len() < lo || args.len() > hi || nout > max_out { Err(invalid(name)) } else { Ok(()) }
    };
    let opt_dim = |at: usize| -> Result<Option<usize>> {
        match args.get(at) {
            Some(d) if d.is_empty() => Ok(None),
            Some(d) => positive_int(d, name, "DIM").map(Some),
            None => Ok(None),
        }
    };
    match name {
        "gradient" => {
            arity(1, 3, 2)?;
            Ok(Some(gradient(&args[0], &args[1..], nout)?))
        }
        "del2" => {
            arity(1, 3, 1)?;
            one(del2(&args[0], &args[1..])?)
        }
        "lookup" => {
            arity(2, 2, 1)?;
            one(lookup(&args[0], &args[1])?)
        }
        "issorted" => {
            arity(1, 1, 1)?;
            one(bool_m(issorted_mode(&args[0], "ascend")?))
        }
        "nth_element" => {
            arity(2, 3, 1)?;
            one(nth_element(&args[0], &args[1], opt_dim(2)?)?)
        }
        "repelems" => {
            arity(2, 2, 1)?;
            one(repelems(&args[0], &args[1])?)
        }
        "accumarray" => {
            arity(2, 6, 1)?;
            let ndims = args[0].ncols();
            let sz = match args.get(2) {
                Some(s) if !s.is_empty() => Some(parse_accum_size(s, ndims)?),
                _ => None,
            };
            if args.get(3).is_some_and(|f| !f.is_empty()) {
                return Err(Error::new("accumarray: FCN must be a function handle"));
            }
            let fill = match args.get(4) {
                Some(f) if !f.is_empty() => crate::as_scalar(f).map_err(|_| Error::new("accumarray: FILLVAL must be a scalar"))?,
                _ => 0.0,
            };
            if args.get(5).is_some_and(crate::is_true) {
                return Err(Error::new("accumarray: sparse output is unsupported"));
            }
            one(accumarray_with(&args[0], &args[1], sz, None::<fn(&[f64]) -> Result<f64>>, fill)?)
        }
        "randperm" => {
            arity(1, 2, 1)?;
            let n = nonneg_int(&args[0], name, "N")?;
            let m = match args.get(1) {
                Some(m) => nonneg_int(m, name, "M")?,
                None => n,
            };
            one(randperm(n, m)?)
        }
        "rande" => {
            if nout > 1 {
                return Err(invalid(name));
            }
            let (r, c) = random_dims(args, name)?;
            one(rande(r, c))
        }
        "skewness" | "kurtosis" => {
            arity(1, 3, 1)?;
            let corrected = match args.get(1) {
                Some(f) if !f.is_empty() => match crate::as_scalar(f) {
                    Ok(v) if v == 1.0 => false,
                    Ok(v) if v == 0.0 => true,
                    _ => return Err(Error::new(format!("{name}: FLAG must be 0 or 1"))),
                },
                _ => false,
            };
            let dim = opt_dim(2)?;
            one(if name == "skewness" { skewness(&args[0], corrected, dim)? } else { kurtosis(&args[0], corrected, dim)? })
        }
        "moment" => {
            if args.len() == 4 {
                return Err(Error::new("moment: TYPE must be a string"));
            }
            arity(2, 3, 1)?;
            let p = crate::as_scalar(&args[1]).map_err(|_| Error::new("moment: P must be a numeric scalar"))?;
            one(moment_type(&args[0], p, "", opt_dim(2)?)?)
        }
        "iqr" => {
            arity(1, 2, 1)?;
            one(iqr(&args[0], opt_dim(1)?)?)
        }
        "statistics" => {
            arity(1, 2, 1)?;
            one(statistics(&args[0], opt_dim(1)?)?)
        }
        "nonzeros" => {
            arity(1, 1, 1)?;
            one(nonzeros(&args[0]))
        }
        "common_size" => {
            if args.len() < 2 || nout > args.len() + 1 {
                return Err(invalid(name));
            }
            let (err, outs) = common_size(args);
            let mut r = vec![scalar(if err { 1.0 } else { 0.0 })];
            r.extend(outs);
            r.truncate(nout);
            Ok(Some(r))
        }
        "cat" => {
            if args.is_empty() || nout > 1 {
                return Err(invalid(name));
            }
            let dim = positive_int(&args[0], name, "DIM")?;
            one(cat(dim, &args[1..])?)
        }
        "permute" | "ipermute" => {
            arity(2, 2, 1)?;
            one(if name == "permute" { permute(&args[0], &args[1])? } else { ipermute(&args[0], &args[1])? })
        }
        "squeeze" => {
            arity(1, 1, 1)?;
            one(squeeze(&args[0]))
        }
        "shiftdim" => {
            arity(1, 2, 2)?;
            let n = args.get(1).map(|n| int_arg(n, "shiftdim: N must be a scalar integer")).transpose()?;
            let (y, ns) = shiftdim(&args[0], n)?;
            let mut r = vec![y, scalar(ns as f64)];
            r.truncate(nout);
            Ok(Some(r))
        }
        "rotdim" => {
            arity(1, 3, 1)?;
            let n = match args.get(1) {
                Some(n) if !n.is_empty() => int_arg(n, "rotdim: N must be a scalar integer")?,
                _ => 1,
            };
            let plane = match args.get(2) {
                Some(p) => {
                    let v = flat(p);
                    let bad = || Error::new("rotdim: PLANE must be a 2 element integer vector defining a valid PLANE");
                    if v.len() != 2 || v.iter().any(|&d| !(d >= 1.0 && d.fract() == 0.0 && d.is_finite())) || v[0] == v[1] {
                        return Err(bad());
                    }
                    Some((v[0] as usize, v[1] as usize))
                }
                None => None,
            };
            one(rotdim(&args[0], n, plane)?)
        }
        _ => Ok(None),
    }
}

fn invalid(name: &str) -> Error {
    Error::new(format!("Invalid call to {name}"))
}

fn one(m: Matrix) -> Result<Option<Vec<Matrix>>> {
    Ok(Some(vec![m]))
}

fn bool_m(b: bool) -> Matrix {
    scalar(if b { 1.0 } else { 0.0 })
}

fn is_vector(a: &Matrix) -> bool {
    a.nrows() == 1 || a.ncols() == 1
}

/// Elements in column-major (Octave linear-index) order.
fn flat(a: &Matrix) -> Vec<f64> {
    a.t().iter().copied().collect()
}

fn from_col_major(r: usize, c: usize, v: &[f64]) -> Matrix {
    Matrix::from_shape_fn((r, c), |(i, j)| v[i + j * r])
}

/// Octave's default reduction dimension: the first dimension whose size is not 1.
fn first_non_singleton(a: &Matrix) -> usize {
    if a.nrows() != 1 {
        1
    } else if a.ncols() != 1 {
        2
    } else {
        1
    }
}

fn size_along(a: &Matrix, dim: usize) -> usize {
    match dim {
        1 => a.nrows(),
        2 => a.ncols(),
        _ => 1,
    }
}

fn positive_int(m: &Matrix, name: &str, what: &str) -> Result<usize> {
    match crate::as_scalar(m) {
        Ok(v) if v >= 1.0 && v.fract() == 0.0 && v.is_finite() => Ok(v as usize),
        _ => Err(Error::new(format!("{name}: {what} must be a positive integer"))),
    }
}

fn nonneg_int(m: &Matrix, name: &str, what: &str) -> Result<usize> {
    match crate::as_scalar(m) {
        Ok(v) if v >= 0.0 && v.fract() == 0.0 && v.is_finite() => Ok(v as usize),
        _ => Err(Error::new(format!("{name}: {what} must be a non-negative integer"))),
    }
}

fn int_arg(m: &Matrix, msg: &str) -> Result<i64> {
    match crate::as_scalar(m) {
        Ok(v) if v.fract() == 0.0 && v.is_finite() => Ok(v as i64),
        _ => Err(Error::new(msg)),
    }
}

/// Applies `f` to every slice along `dim` (1 = columns, 2 = rows), replacing that dimension's
/// length by `out_len`. For `dim > 2` each element is its own length-1 slice.
fn map_lines(a: &Matrix, dim: usize, out_len: usize, mut f: impl FnMut(&[f64]) -> Result<Vec<f64>>) -> Result<Matrix> {
    let (r, c) = a.dim();
    match dim {
        1 => {
            let mut out = Matrix::zeros((out_len, c));
            for j in 0..c {
                for (i, x) in f(&a.column(j).to_vec())?.into_iter().enumerate().take(out_len) {
                    out[[i, j]] = x;
                }
            }
            Ok(out)
        }
        2 => {
            let mut out = Matrix::zeros((r, out_len));
            for i in 0..r {
                for (j, x) in f(&a.row(i).to_vec())?.into_iter().enumerate().take(out_len) {
                    out[[i, j]] = x;
                }
            }
            Ok(out)
        }
        _ => {
            if out_len != 1 {
                return Err(Error::new("N-D arrays are unsupported"));
            }
            let mut out = a.clone();
            for x in out.iter_mut() {
                *x = f(&[*x])?.first().copied().unwrap_or(f64::NAN);
            }
            Ok(out)
        }
    }
}

/// Total order used by Octave's `sort` for real values: ascending with NaN last.
fn cmp_nan_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// Spacing differences for one axis of length `n`: a scalar gives uniform spacing, a vector of
/// `n` coordinates gives their consecutive differences.
fn axis_spacing(arg: &Matrix, n: usize, name: &str) -> Result<Vec<f64>> {
    if arg.len() == 1 {
        return Ok(vec![arg[[0, 0]]; n.saturating_sub(1)]);
    }
    if n <= 1 {
        return Ok(Vec::new());
    }
    if !is_vector(arg) || arg.len() != n {
        return Err(Error::new(format!("{name}: dimensions and number of spacing values do not match")));
    }
    Ok(flat(arg).windows(2).map(|w| w[1] - w[0]).collect())
}

fn gradient_line(v: &[f64], d: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut y = vec![0.0; n];
    if n > 1 {
        y[0] = (v[1] - v[0]) / d[0];
        y[n - 1] = v[n - 1] / d[n - 2] - v[n - 2] / d[n - 2];
    }
    for k in 1..n.saturating_sub(1) {
        y[k] = (v[k + 1] - v[k - 1]) / (d[k - 1] + d[k]);
    }
    y
}

/// Numerical gradient of sampled data, following Octave's `gradient`.
///
/// The derivative estimate is the central difference `(m(k+1) - m(k-1)) / (x(k+1) - x(k-1))` at
/// interior points and the one-sided difference `(m(2) - m(1)) / (x(2) - x(1))` (and the mirror
/// at the far end) on the boundary. `spacing` is empty (unit spacing), one value used for both
/// axes (a scalar step, or for the x direction a coordinate vector), or `[sx, sy]` where each is
/// a scalar step or a coordinate vector whose length matches that axis.
///
/// The first output is the x derivative, taken along rows (dimension 2); the second output
/// (when `nargout >= 2`) is the y derivative taken down columns (dimension 1). Vectors are treated
/// as rows so the first output is the derivative along the vector, returned in its orientation.
///
/// # Errors
///
/// Fails for more than two outputs or spacing arguments, or for coordinate vectors whose length
/// does not match the corresponding dimension.
pub fn gradient(m: &Matrix, spacing: &[Matrix], nargout: usize) -> Result<Vec<Matrix>> {
    let nout = nargout.max(1);
    if spacing.len() > 2 || nout > 2 {
        return Err(invalid("gradient"));
    }
    let transposed = is_vector(m) && m.ncols() == 1;
    let m = if transposed { m.t().to_owned() } else { m.clone() };
    let (r, c) = m.dim();
    let mismatch = || Error::new("gradient: dimensions and number of spacing values do not match");
    let (dx, dy) = match spacing {
        [] => (vec![1.0; c.saturating_sub(1)], Some(vec![1.0; r.saturating_sub(1)])),
        [s] if s.len() == 1 => (axis_spacing(s, c, "gradient")?, Some(axis_spacing(s, r, "gradient")?)),
        [s] => (axis_spacing(s, c, "gradient")?, None),
        [sx, sy, ..] => (axis_spacing(sx, c, "gradient")?, Some(axis_spacing(sy, r, "gradient")?)),
    };
    let mut gx = map_lines(&m, 2, c, |v| Ok(gradient_line(v, &dx)))?;
    if transposed {
        gx = gx.t().to_owned();
    }
    let mut out = vec![gx];
    if nout == 2 {
        let gy = match (&dy, r) {
            (_, 0 | 1) => Matrix::zeros((r, c)),
            (Some(dy), _) => map_lines(&m, 1, r, |v| Ok(gradient_line(v, dy)))?,
            (None, _) => return Err(mismatch()),
        };
        out.push(gy);
    }
    Ok(out)
}

fn del2_axis(arg: &Matrix, n: usize, i: usize) -> Result<Vec<f64>> {
    if arg.len() == 1 {
        return Ok(vec![arg[[0, 0]]; n.saturating_sub(1)]);
    }
    if arg.is_empty() || !is_vector(arg) {
        return Err(Error::new(format!("del2: spacing element {i} must be a scalar or vector")));
    }
    if arg.len() != n {
        return Err(Error::new(format!("del2: number of elements in spacing vector {i} does not match dimension {i} of M")));
    }
    Ok(flat(arg).windows(2).map(|w| w[1] - w[0]).collect())
}

/// Half the non-uniform second difference along one line, with linear extrapolation at the ends.
fn del2_line(v: &[f64], d: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut dd = vec![0.0; n];
    for k in 1..n - 1 {
        let (h1, h2) = (d[k - 1], d[k]);
        dd[k] = ((v[k - 1] - v[k]) / h1 + (v[k + 1] - v[k]) / h2) / (h1 + h2);
    }
    if n == 3 {
        dd[0] = dd[1];
        dd[2] = dd[1];
    } else {
        dd[0] = (d[0] + d[1]) / d[1] * dd[1] - d[0] / d[1] * dd[2];
        dd[n - 1] = (d[n - 2] + d[n - 3]) / d[n - 3] * dd[n - 2] - d[n - 2] / d[n - 3] * dd[n - 3];
    }
    dd
}

/// Discrete Laplace operator, following Octave's `del2`.
///
/// For a 2-D matrix `M(y, x)` the result is `L = (d²M/dx² + d²M/dy²) / 4`; in general each
/// dimension with at least 3 points contributes half its second difference and the sum is
/// divided by the number of dimensions (always 2 here, so a vector yields `f''/4`). Boundary
/// values are linearly extrapolated from the two neighbouring interior values. Dimensions with
/// fewer than 3 points are skipped.
///
/// `spacing` is empty (unit spacing), a single scalar `h` for both dimensions, or `[dx]` /
/// `[dx, dy]` where `dx` applies to columns (x, dimension 2) and `dy` to rows (y, dimension 1);
/// each is a scalar step or a coordinate vector of matching length. A missing `dy` is 1.
///
/// # Errors
///
/// Fails for more than two spacing arguments, matrix-valued spacing, or coordinate vectors whose
/// length does not match their dimension.
pub fn del2(m: &Matrix, spacing: &[Matrix]) -> Result<Matrix> {
    let (r, c) = m.dim();
    let (hy, hx) = match spacing {
        [] => (vec![1.0; r.saturating_sub(1)], vec![1.0; c.saturating_sub(1)]),
        [dx] | [dx, _] => {
            let unit = scalar(1.0);
            let dy = spacing.get(1).unwrap_or(&unit);
            (del2_axis(dy, r, 1)?, del2_axis(dx, c, 2)?)
        }
        _ => return Err(invalid("del2")),
    };
    let mut l = Matrix::zeros((r, c));
    if r >= 3 {
        l += &map_lines(m, 1, r, |v| Ok(del2_line(v, &hy)))?;
    }
    if c >= 3 {
        l += &map_lines(m, 2, c, |v| Ok(del2_line(v, &hx)))?;
    }
    Ok(l / 2.0)
}

/// Interval lookup in a monotonic table, equivalent to [`lookup_opts`] with no options.
///
/// For an increasing table of length `N`, the result `idx` satisfies
/// `table(idx) <= y < table(idx+1)`, with `0` below the table and `N` at or above its last value
/// (and for NaN).
///
/// # Errors
///
/// Fails if `table` is not a vector.
pub fn lookup(table: &Matrix, y: &Matrix) -> Result<Matrix> {
    lookup_opts(table, y, "")
}

/// Octave `lookup(table, y, opts)`: one-based interval indices of `y` in a monotonic table.
///
/// For an increasing table of length `N`, `idx(i)` is the number of table entries `<= y(i)`, so
/// `table(idx) <= y < table(idx+1)`; values below `table(1)` give 0 and values `>= table(N)` or
/// NaN give `N`. For a decreasing table (`table(N) < table(1)`) the comparisons are reversed:
/// `table(idx) >= y > table(idx+1)`. The result has the shape of `y`.
///
/// Options (any combination of characters): `m` keeps `idx` only where `table(idx) == y` and
/// returns 0 otherwise; `b` returns 1/0 for whether `y` occurs in `table`; `l` extends the
/// leftmost interval to minus infinity (indices at least 1); `r` extends the rightmost interval
/// to infinity (indices at most `N - 1`). `m`/`b` take precedence over `l`/`r`.
///
/// # Errors
///
/// Fails if `table` is not a vector or `opts` contains an unknown option.
pub fn lookup_opts(table: &Matrix, y: &Matrix, opts: &str) -> Result<Matrix> {
    let (mut matching, mut boolean, mut left, mut right) = (false, false, false, false);
    for ch in opts.chars() {
        match ch {
            'm' | 'M' => matching = true,
            'b' | 'B' => boolean = true,
            'l' | 'L' => left = true,
            'r' | 'R' => right = true,
            _ => return Err(Error::new(format!("lookup: unrecognized option: {ch}"))),
        }
    }
    if !table.is_empty() && !is_vector(table) {
        return Err(Error::new("lookup: TABLE must be a vector"));
    }
    let t = flat(table);
    let n = t.len();
    let desc = n > 1 && t[n - 1] < t[0];
    Ok(y.mapv(|v| {
        let idx = if v.is_nan() {
            n
        } else if desc {
            t.partition_point(|&e| e >= v)
        } else {
            t.partition_point(|&e| e <= v)
        };
        if matching || boolean {
            let hit = idx > 0 && t[idx - 1] == v;
            if boolean {
                f64::from(u8::from(hit))
            } else if hit {
                idx as f64
            } else {
                0.0
            }
        } else {
            let mut idx = idx;
            if left && n > 0 {
                idx = idx.max(1);
            }
            if right {
                idx = idx.min(n.saturating_sub(1));
            }
            idx as f64
        }
    }))
}

#[derive(Clone, Copy, PartialEq)]
enum SortMode {
    Ascend,
    Descend,
    Either,
}

fn sort_mode(mode: &str) -> Result<SortMode> {
    match mode.to_ascii_lowercase().as_str() {
        "ascend" | "ascending" => Ok(SortMode::Ascend),
        "descend" | "descending" => Ok(SortMode::Descend),
        "either" => Ok(SortMode::Either),
        _ => Err(Error::new("issorted: MODE must be \"ascend\", \"descend\", or \"either\"")),
    }
}

fn sorted_by(n: usize, mode: SortMode, cmp: impl Fn(usize) -> Ordering) -> bool {
    let asc = || (1..n).all(|k| cmp(k) != Ordering::Greater);
    let desc = || (1..n).all(|k| cmp(k) != Ordering::Less);
    match mode {
        SortMode::Ascend => asc(),
        SortMode::Descend => desc(),
        SortMode::Either => asc() || desc(),
    }
}

/// Whether the vector `v` is sorted, following Octave's `issorted(v, mode)`.
///
/// `mode` is `"ascend"` (NaN must come last), `"descend"` (NaN must come first) or `"either"`.
/// The ordering is the one used by `sort`, so ties are allowed: the check is that
/// `v(k) <= v(k+1)` (respectively `>=`) holds for each adjacent pair. Empty inputs are sorted.
///
/// # Errors
///
/// Fails if `v` is a non-empty matrix that is not a vector, or `mode` is unknown.
pub fn issorted_mode(v: &Matrix, mode: &str) -> Result<bool> {
    let mode = sort_mode(mode)?;
    if !v.is_empty() && !is_vector(v) {
        return Err(Error::new("issorted: needs a vector"));
    }
    let x = flat(v);
    Ok(sorted_by(x.len(), mode, |k| cmp_nan_last(x[k - 1], x[k])))
}

/// Whether the rows of `a` are sorted lexicographically, as `issorted(a, "rows", mode)`.
///
/// Rows are compared element by element from the first column, using `sort`'s order (NaN
/// largest); `mode` is `"ascend"`, `"descend"` or `"either"`.
///
/// # Errors
///
/// Fails if `mode` is unknown.
pub fn issorted_rows(a: &Matrix, mode: &str) -> Result<bool> {
    let mode = sort_mode(mode)?;
    let cmp_rows = |k: usize| {
        a.row(k - 1)
            .iter()
            .zip(a.row(k).iter())
            .map(|(&x, &y)| cmp_nan_last(x, y))
            .find(|o| *o != Ordering::Equal)
            .unwrap_or(Ordering::Equal)
    };
    Ok(sorted_by(a.nrows(), mode, cmp_rows))
}

/// Octave `nth_element(x, n, dim)`: the `n`-th smallest element(s) along a dimension.
///
/// Equivalent to `sort(x, dim)(n)` along `dim` (default: first non-singleton dimension), where
/// `sort` orders ascending with NaN last. `n` is a positive integer or a contiguous ascending
/// (`l:u`) or descending (`u:-1:l`) range of indices; the selected dimension of the result has
/// `numel(n)` entries in that order.
///
/// # Errors
///
/// Fails if an index is not a valid position along `dim`, or `n` is not contiguous.
pub fn nth_element(x: &Matrix, n: &Matrix, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or_else(|| first_non_singleton(x));
    let len = size_along(x, dim);
    let idx = flat(n);
    if idx.is_empty() || idx.iter().any(|&k| !(k >= 1.0 && k.fract() == 0.0 && k <= len as f64)) {
        return Err(Error::new("nth_element: n must be valid index"));
    }
    if idx.len() > 1 {
        let step = idx[1] - idx[0];
        if !(step == 1.0 || step == -1.0) || idx.windows(2).any(|w| w[1] - w[0] != step) {
            return Err(Error::new("nth_element: n must be a scalar or a contiguous range"));
        }
    }
    map_lines(x, dim, idx.len(), |v| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| cmp_nan_last(*a, *b));
        Ok(idx.iter().map(|&k| s[k as usize - 1]).collect())
    })
}

/// Octave `repelems(x, r)`: a row vector of repeated elements.
///
/// `r` is a 2xN matrix whose first row holds one-based linear indices into `x` and whose second
/// row holds repeat counts; the result concatenates `x(r(1,k))` repeated `r(2,k)` times for
/// `k = 1..N`.
///
/// # Errors
///
/// Fails if `r` does not have two rows, an index is out of range, or a count is not a
/// non-negative integer.
pub fn repelems(x: &Matrix, r: &Matrix) -> Result<Matrix> {
    if r.nrows() != 2 {
        return Err(Error::new("repelems: R must be a matrix with two rows"));
    }
    let xs = flat(x);
    let mut out = Vec::new();
    for j in 0..r.ncols() {
        let (i, k) = (r[[0, j]], r[[1, j]]);
        if !(i >= 1.0 && i.fract() == 0.0 && i <= xs.len() as f64) {
            return Err(Error::new("repelems: index out of range"));
        }
        if !(k >= 0.0 && k.fract() == 0.0 && k.is_finite()) {
            return Err(Error::new("repelems: second row must contain non-negative integers"));
        }
        out.extend(std::iter::repeat_n(xs[i as usize - 1], k as usize));
    }
    Ok(row(out))
}

fn parse_accum_size(s: &Matrix, ndims: usize) -> Result<(usize, usize)> {
    let v = flat(s);
    if v.len() < 2 {
        return Err(Error::new("accumarray: needs at least 2 dimensions"));
    }
    if v.len() != 2 || (ndims > 1 && ndims != 2) {
        return Err(Error::new("accumarray: dimensions mismatch"));
    }
    let to = |x: f64| {
        if x >= 0.0 && x.fract() == 0.0 && x.is_finite() {
            Ok(x as usize)
        } else {
            Err(Error::new("accumarray: SZ must contain non-negative integers"))
        }
    };
    Ok((to(v[0])?, to(v[1])?))
}

/// Octave `accumarray(subs, vals, sz, fcn, fillval)` for 1-D and 2-D subscripts.
///
/// `subs` is an Nx1 column of one-based linear indices or an Nx2 matrix of `[row, col]`
/// subscripts; `vals` is a scalar (used for every subscript) or a vector of N values. Values
/// sharing a subscript are gathered in input order and reduced with `reducer` (sum when
/// `None`), i.e. `A(i, j) = fcn({vals(k) : subs(k,:) == [i j]})`. Cells that receive no values
/// are set to `fill`.
///
/// The result size is `sz` when given; otherwise `max(subs)` x 1 for column subscripts and
/// `max(subs(:,1))` x `max(subs(:,2))` for 2-D subscripts.
///
/// # Errors
///
/// Fails for subscripts that are not positive integers or exceed `sz`, for more than two
/// subscript columns (N-D output), when the number of values does not match the number of
/// subscripts, or when `reducer` fails.
pub fn accumarray_with<F: FnMut(&[f64]) -> Result<f64>>(subs: &Matrix, vals: &Matrix, sz: Option<(usize, usize)>, reducer: Option<F>, fill: f64) -> Result<Matrix> {
    let (n, ndims) = subs.dim();
    if ndims > 2 {
        return Err(Error::new("accumarray: N-D arrays are unsupported"));
    }
    let v = flat(vals);
    if (v.len() > 1 && vals.nrows().max(vals.ncols()) != n) || (v.is_empty() && n > 0) {
        return Err(Error::new("accumarray: dimension mismatch"));
    }
    if subs.iter().any(|&s| !(s >= 1.0 && s.fract() == 0.0 && s.is_finite())) {
        return Err(Error::new("accumarray: indices must be positive integers"));
    }
    let max_col = |j: usize| subs.column(j).iter().fold(0usize, |m, &s| m.max(s as usize));
    let (rows, cols) = match (sz, ndims) {
        (Some(s), _) => s,
        (None, 2) => (max_col(0), max_col(1)),
        (None, 1) => (max_col(0), 1),
        (None, _) => (0, 1),
    };
    let out_of_range = || Error::new("accumarray: index out of range");
    let mut groups: Vec<Vec<f64>> = vec![Vec::new(); rows * cols];
    for k in 0..n {
        let lin = if ndims == 2 {
            let (i, j) = (subs[[k, 0]] as usize - 1, subs[[k, 1]] as usize - 1);
            if i >= rows || j >= cols {
                return Err(out_of_range());
            }
            i + j * rows
        } else {
            let i = subs[[k, 0]] as usize - 1;
            if i >= rows * cols {
                return Err(out_of_range());
            }
            i
        };
        groups[lin].push(if v.len() == 1 { v[0] } else { v[k] });
    }
    let mut reducer = reducer;
    let mut cells = Vec::with_capacity(groups.len());
    for g in &groups {
        cells.push(match (&mut reducer, g.is_empty()) {
            (_, true) => fill,
            (Some(f), false) => f(g)?,
            (None, false) => g.iter().sum(),
        });
    }
    Ok(from_col_major(rows, cols, &cells))
}

/// Octave `accumarray(subs, vals, sz)`: sums `vals` into the cells addressed by `subs`.
///
/// See [`accumarray_with`] for the subscript and size conventions; empty cells are 0.
///
/// # Errors
///
/// Same as [`accumarray_with`].
pub fn accumarray(subs: &Matrix, vals: &Matrix, sz: Option<(usize, usize)>) -> Result<Matrix> {
    accumarray_with(subs, vals, sz, None::<fn(&[f64]) -> Result<f64>>, 0.0)
}

/// Octave `randperm(n, m)`: the first `m` entries of a uniformly random permutation of `1..n`.
///
/// Uses a partial Fisher–Yates shuffle driven by the shared `rand` generator, so each
/// ordered selection of `m` distinct integers from `1..n` is equally likely. Returns a 1xm row.
///
/// # Errors
///
/// Fails if `m > n`.
pub fn randperm(n: usize, m: usize) -> Result<Matrix> {
    if m > n {
        return Err(Error::new("randperm: M must be less than or equal to N"));
    }
    let mut p: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    for i in 0..m {
        let j = i + ((rand_f64() * (n - i) as f64) as usize).min(n - i - 1);
        p.swap(i, j);
    }
    p.truncate(m);
    Ok(row(p))
}

/// Octave `rande(r, c)`: an r x c matrix of exponentially distributed random numbers.
///
/// Samples have rate 1 (mean 1, density `exp(-x)` for `x >= 0`) and are generated by inverse
/// transform, `-log(1 - U)` with `U` uniform on `[0, 1)` from the shared `rand` generator.
pub fn rande(r: usize, c: usize) -> Matrix {
    Matrix::from_shape_fn((r, c), |_| -(1.0 - rand_f64()).ln())
}

fn random_dims(args: &[Matrix], name: &str) -> Result<(usize, usize)> {
    let to = |x: f64| {
        if x.is_nan() || x.fract() != 0.0 {
            Err(Error::new(format!("{name}: dimensions must be integers")))
        } else {
            Ok(x.max(0.0) as usize)
        }
    };
    let s = |m: &Matrix| crate::as_scalar(m).map_err(|_| invalid(name)).and_then(to);
    match args {
        [] => Ok((1, 1)),
        [d] if d.len() == 2 => {
            let v = flat(d);
            Ok((to(v[0])?, to(v[1])?))
        }
        [d] => {
            let n = s(d)?;
            Ok((n, n))
        }
        [r, c] => Ok((s(r)?, s(c)?)),
        _ => Err(invalid(name)),
    }
}

fn centered(v: &[f64]) -> Vec<f64> {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|x| x - mean).collect()
}

fn skewness_line(v: &[f64], corrected: bool) -> f64 {
    let n = v.len() as f64;
    let c = centered(v);
    let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
    let s3: f64 = c.iter().map(|x| x.powi(3)).sum();
    let y = if norm > 0.0 { n.sqrt() * s3 / norm.powi(3) } else { f64::NAN };
    match (corrected, v.len() > 2) {
        (false, _) => y,
        (true, true) => y * (n * (n - 1.0)).sqrt() / (n - 2.0),
        (true, false) => f64::NAN,
    }
}

fn kurtosis_line(v: &[f64], corrected: bool) -> f64 {
    let n = v.len() as f64;
    let c = centered(v);
    let s2: f64 = c.iter().map(|x| x * x).sum();
    let s4: f64 = c.iter().map(|x| x.powi(4)).sum();
    let y = if s2 != 0.0 { n * s4 / (s2 * s2) } else { f64::NAN };
    match (corrected, v.len() > 3) {
        (false, _) => y,
        (true, true) => 3.0 + (n - 1.0) / ((n - 2.0) * (n - 3.0)) * ((n + 1.0) * y - 3.0 * (n - 1.0)),
        (true, false) => f64::NAN,
    }
}

/// Octave `skewness(x, flag, dim)`: sample skewness along a dimension.
///
/// With centred values `c = x - mean(x)`, the biased estimate (default, `corrected == false`,
/// Octave `flag = 1`) is `mean(c.^3) / mean(c.^2)^(3/2)`. The bias-corrected estimate (Octave
/// `flag = 0`) multiplies by `sqrt(n*(n-1)) / (n-2)` and is NaN for `n < 3`. Slices with zero
/// variance give NaN. `dim` defaults to the first non-singleton dimension.
///
/// # Errors
///
/// Currently infallible for 2-D input; the `Result` mirrors the other statistics APIs.
pub fn skewness(x: &Matrix, corrected: bool, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or_else(|| first_non_singleton(x));
    map_lines(x, dim, 1, |v| Ok(vec![skewness_line(v, corrected)]))
}

/// Octave `kurtosis(x, flag, dim)`: sample kurtosis (not excess kurtosis) along a dimension.
///
/// With centred values `c = x - mean(x)`, the biased estimate (default, `corrected == false`,
/// Octave `flag = 1`) is `mean(c.^4) / mean(c.^2)^2`, which is 3 for a normal distribution. The
/// bias-corrected estimate (Octave `flag = 0`) is
/// `3 + (n-1)/((n-2)(n-3)) * ((n+1)*k - 3*(n-1))` and is NaN for `n < 4`. Slices with zero
/// variance give NaN. `dim` defaults to the first non-singleton dimension.
///
/// # Errors
///
/// Currently infallible for 2-D input; the `Result` mirrors the other statistics APIs.
pub fn kurtosis(x: &Matrix, corrected: bool, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or_else(|| first_non_singleton(x));
    map_lines(x, dim, 1, |v| Ok(vec![kurtosis_line(v, corrected)]))
}

/// Octave `moment(x, p, type, dim)`: the `p`-th sample moment along a dimension.
///
/// Computes `sum(y.^p) / n` where `y` is `x - mean(x)` (central moment, the default and type
/// `"c"`) or `x` itself (raw moment, type containing `"r"`); a type containing `"a"` takes
/// absolute values first (`"a"`/`"ac"` absolute central, `"ar"` absolute raw). An empty
/// `type_str` means central. `dim` defaults to the first non-singleton dimension.
///
/// # Errors
///
/// Fails for an empty `x` or a type containing characters other than `a`, `c` and `r`.
pub fn moment_type(x: &Matrix, p: f64, type_str: &str, dim: Option<usize>) -> Result<Matrix> {
    if x.is_empty() {
        return Err(Error::new("moment: X must be a non-empty numeric matrix or vector"));
    }
    if type_str.chars().any(|ch| !matches!(ch, 'a' | 'c' | 'r')) {
        return Err(Error::new("moment: TYPE must be a combination of 'a', 'c', and 'r'"));
    }
    let raw = type_str.contains('r');
    let absolute = type_str.contains('a');
    let pow = |y: f64| if p.fract() == 0.0 && p.abs() < i32::MAX as f64 { y.powi(p as i32) } else { y.powf(p) };
    let dim = dim.unwrap_or_else(|| first_non_singleton(x));
    map_lines(x, dim, 1, |v| {
        let y = if raw { v.to_vec() } else { centered(v) };
        let s: f64 = y.iter().map(|&e| pow(if absolute { e.abs() } else { e })).sum();
        Ok(vec![s / v.len() as f64])
    })
}

/// Octave `moment(x, p, dim)`: the `p`-th central moment `mean((x - mean(x)).^p)`.
///
/// # Errors
///
/// Fails for an empty `x`.
pub fn moment(x: &Matrix, p: f64, dim: Option<usize>) -> Result<Matrix> {
    moment_type(x, p, "", dim)
}

/// Octave `iqr(x, dim)`: interquartile range `quantile(x, 0.75) - quantile(x, 0.25)`.
///
/// Quantiles use Octave's default method 5 (see [`crate::quantile_extra`]), ignoring NaNs.
/// `dim` defaults to the first non-singleton dimension; a singleton or higher dimension yields
/// zeros (NaN for non-finite entries). Empty input without `dim` gives NaN, shaped as `x` with
/// the reduced dimension set to 1 (1x1 for 0x0, 1x0 and 0x1).
///
/// # Errors
///
/// Propagates quantile errors (none for valid 2-D input).
pub fn iqr(x: &Matrix, dim: Option<usize>) -> Result<Matrix> {
    let dim = match dim {
        Some(d) => d,
        None => {
            let d = first_non_singleton(x);
            if x.is_empty() {
                let (r, c) = x.dim();
                if r.max(c) <= 1 {
                    return Ok(scalar(f64::NAN));
                }
                return Ok(Matrix::from_elem(if d == 1 { (1, c) } else { (r, 1) }, f64::NAN));
            }
            d
        }
    };
    if size_along(x, dim) == 1 {
        return Ok(x.mapv(|v| (v - v).abs()));
    }
    let probs = row(vec![0.25, 0.75]);
    map_lines(x, dim, 1, |v| {
        let q: Vec<f64> = crate::quantile_extra::quantile_dim(&col(v.to_vec()), &probs, 1)?.iter().copied().collect();
        Ok(vec![if q.len() == 2 { (q[1] - q[0]).abs() } else { f64::NAN }])
    })
}

/// Quantile by Octave method 7 (`(n-1)p + 1` linear interpolation) over non-NaN values.
fn quantile7(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let pos = p * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
}

fn statistics_line(v: &[f64]) -> Vec<f64> {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    s.sort_by(|a, b| cmp_nan_last(*a, *b));
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let std = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    vec![
        s.first().copied().unwrap_or(f64::NAN),
        quantile7(&s, 0.25),
        quantile7(&s, 0.5),
        quantile7(&s, 0.75),
        s.last().copied().unwrap_or(f64::NAN),
        mean,
        std,
        skewness_line(v, false),
        kurtosis_line(v, false),
    ]
}

/// Octave `statistics(x, dim)`: nine summary statistics along a dimension.
///
/// The reduced dimension of the result holds, in order: minimum, first quartile, median, third
/// quartile, maximum, mean, standard deviation (normalised by `n - 1`), skewness and kurtosis
/// (both biased, see [`skewness`] and [`kurtosis`]). Quartiles use Octave's quantile method 7,
/// `x((n-1)p + 1)` with linear interpolation, as `statistics.m` does; min, max and quartiles
/// ignore NaN. `dim` defaults to the first dimension of size greater than 1.
///
/// # Errors
///
/// Fails if `x` has fewer than 2 elements along `dim`.
pub fn statistics(x: &Matrix, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or(if x.nrows() > 1 {
        1
    } else if x.ncols() > 1 {
        2
    } else {
        1
    });
    if size_along(x, dim) < 2 {
        return Err(Error::new("statistics: dimension of X is too small (<2)"));
    }
    map_lines(x, dim, 9, |v| Ok(statistics_line(v)))
}

/// Octave `nonzeros(A)`: column vector of the non-zero entries of `A` in column-major order
/// (NaN counts as non-zero).
pub fn nonzeros(a: &Matrix) -> Matrix {
    col(flat(a).into_iter().filter(|&x| x != 0.0).collect())
}

/// Octave `[err, a1, b1, ...] = common_size(a, b, ...)`.
///
/// If every non-scalar argument has the same size, returns `false` and the arguments with each
/// scalar expanded (repeated) to that common size. Otherwise returns `true` and the arguments
/// unchanged.
pub fn common_size(args: &[Matrix]) -> (bool, Vec<Matrix>) {
    let Some(shape) = args.iter().find(|a| a.len() != 1).map(Matrix::dim) else {
        return (false, args.to_vec());
    };
    if args.iter().any(|a| a.len() != 1 && a.dim() != shape) {
        return (true, args.to_vec());
    }
    let out = args.iter().map(|a| if a.len() == 1 { Matrix::from_elem(shape, a[[0, 0]]) } else { a.clone() }).collect();
    (false, out)
}

/// Octave `cat(dim, A, B, ...)` restricted to 2-D results.
///
/// Dimension 1 stacks vertically and dimension 2 horizontally (empty arguments are skipped).
/// Higher dimensions are accepted only when at most one argument is non-empty, since anything
/// else would produce an N-D array.
///
/// # Errors
///
/// Fails on mismatched sizes or when the result would be N-D.
pub fn cat(dim: usize, parts: &[Matrix]) -> Result<Matrix> {
    match dim {
        1 => crate::vcat(parts),
        2 => crate::hcat(parts),
        _ => {
            let mut non_empty = parts.iter().filter(|p| !p.is_empty());
            match (non_empty.next(), non_empty.next()) {
                (None, _) => Ok(Matrix::zeros((0, 0))),
                (Some(p), None) => Ok(p.clone()),
                _ => Err(Error::new("cat: N-D arrays are unsupported")),
            }
        }
    }
}

fn check_perm(perm: &Matrix, name: &str) -> Result<Vec<usize>> {
    let p = flat(perm);
    let k = p.len();
    let bad = || Error::new(format!("{name}: PERM is not a valid permutation vector"));
    if k < 2 {
        return Err(bad());
    }
    let mut seen = vec![false; k];
    let mut out = Vec::with_capacity(k);
    for &d in &p {
        if !(d >= 1.0 && d.fract() == 0.0 && d <= k as f64) || seen[d as usize - 1] {
            return Err(bad());
        }
        seen[d as usize - 1] = true;
        out.push(d as usize - 1);
    }
    Ok(out)
}

/// Permutes the (zero-based) dimensions of a 2-D matrix padded with trailing singletons.
fn permute_idx(a: &Matrix, p: &[usize], name: &str) -> Result<Matrix> {
    let (r, c) = a.dim();
    let src_size = |d: usize| match d {
        0 => r,
        1 => c,
        _ => 1,
    };
    let out: Vec<usize> = p.iter().map(|&d| src_size(d)).collect();
    if out.iter().skip(2).any(|&s| s != 1) {
        return Err(Error::new(format!("{name}: N-D arrays are unsupported")));
    }
    Ok(Matrix::from_shape_fn((out[0], out[1]), |(i, j)| {
        let mut src = [0usize; 2];
        for (k, &d) in p.iter().enumerate().take(2) {
            if d < 2 {
                src[d] = if k == 0 { i } else { j };
            }
        }
        a[[src[0], src[1]]]
    }))
}

/// Octave `permute(A, perm)` for 2-D results.
///
/// Output dimension `k` is input dimension `perm(k)`, i.e. `B(i_1, i_2, ...) = A(j)` with
/// `j(perm(k)) = i_k`. `perm` must be a permutation of `1..k`, `k >= 2`; dimensions beyond 2 are
/// singleton, so `[1 2]` keeps `A`, `[2 1]` transposes it, and e.g. `[2 1 3]` is also valid.
///
/// # Errors
///
/// Fails for an invalid permutation or when the result would have a non-singleton third or
/// higher dimension.
pub fn permute(a: &Matrix, perm: &Matrix) -> Result<Matrix> {
    permute_idx(a, &check_perm(perm, "permute")?, "permute")
}

/// Octave `ipermute(A, perm)`: the inverse of [`permute`], so `ipermute(permute(A, p), p) == A`.
///
/// # Errors
///
/// Same as [`permute`].
pub fn ipermute(a: &Matrix, perm: &Matrix) -> Result<Matrix> {
    let p = check_perm(perm, "ipermute")?;
    let mut inv = vec![0; p.len()];
    for (k, &d) in p.iter().enumerate() {
        inv[d] = k;
    }
    permute_idx(a, &inv, "ipermute")
}

/// Octave `squeeze(A)`: removes singleton dimensions; a 2-D matrix is returned unchanged.
pub fn squeeze(a: &Matrix) -> Matrix {
    a.clone()
}

/// Octave `[B, ns] = shiftdim(A, n)` for 2-D results.
///
/// For `n > 0` the dimensions are shifted left circularly (`n` is reduced modulo 2, so odd `n`
/// transposes). For `n < 0`, `-n` leading singleton dimensions are inserted, which stays 2-D only
/// when `n = -1` and `A` is a column (giving a row) or `A` is a scalar/empty-compatible shape.
/// Without `n`, leading singleton dimensions are removed (a row becomes a column). Also returns
/// the effective shift `ns`.
///
/// # Errors
///
/// Fails when the result would be N-D.
pub fn shiftdim(a: &Matrix, n: Option<i64>) -> Result<(Matrix, i64)> {
    let n = n.unwrap_or(if a.nrows() != 1 {
        0
    } else if a.ncols() != 1 {
        1
    } else {
        2
    });
    let n = if n >= 2 { n % 2 } else { n };
    match n {
        0 => Ok((a.clone(), 0)),
        1 => Ok((a.t().to_owned(), 1)),
        _ => {
            let k = n.unsigned_abs() as usize;
            let mut dims = vec![1usize; k];
            dims.extend([a.nrows(), a.ncols()]);
            if dims.iter().skip(2).any(|&d| d != 1) {
                return Err(Error::new("shiftdim: N-D arrays are unsupported"));
            }
            Ok((from_col_major(dims[0], dims[1], &flat(a)), n))
        }
    }
}

fn flip_dim(a: &Matrix, dim: usize) -> Matrix {
    let (r, c) = a.dim();
    match dim {
        1 => Matrix::from_shape_fn((r, c), |(i, j)| a[[r - 1 - i, j]]),
        2 => Matrix::from_shape_fn((r, c), |(i, j)| a[[i, c - 1 - j]]),
        _ => a.clone(),
    }
}

/// Octave `rotdim(A, n, plane)`: rotates `A` by `n` quarter turns in the plane spanned by the two
/// one-based dimensions `plane` (default `(1, 2)`).
///
/// Positive `n` rotates counter-clockwise like `rot90`: one turn flips dimension `plane.1` and
/// then swaps the two plane dimensions. With plane `(1, 2)` this equals `rot90(A, n)`; plane
/// `(2, 1)` rotates the other way.
///
/// # Errors
///
/// Fails for an invalid plane or when the result would be N-D.
pub fn rotdim(a: &Matrix, n: i64, plane: Option<(usize, usize)>) -> Result<Matrix> {
    let (p1, p2) = plane.unwrap_or((1, 2));
    if p1 == 0 || p2 == 0 || p1 == p2 {
        return Err(Error::new("rotdim: PLANE must be a 2 element integer vector defining a valid PLANE"));
    }
    let mut perm: Vec<usize> = (0..p1.max(p2).max(2)).collect();
    perm.swap(p1 - 1, p2 - 1);
    match n.rem_euclid(4) {
        0 => Ok(a.clone()),
        1 => permute_idx(&flip_dim(a, p2), &perm, "rotdim"),
        2 => Ok(flip_dim(&flip_dim(a, p1), p2)),
        _ => Ok(flip_dim(&permute_idx(a, &perm, "rotdim")?, p2)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn call(name: &str, args: &[Matrix]) -> Matrix {
        dispatch(name, args, 1).unwrap().unwrap().remove(0)
    }

    fn close(a: &Matrix, b: &Matrix) {
        assert_eq!(a.dim(), b.dim(), "{a} vs {b}");
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-9 || (x.is_nan() && y.is_nan()), "{a} vs {b}");
        }
    }

    #[test]
    fn gradient_vectors_and_matrices() {
        close(&call("gradient", &[row(vec![1.0, 4.0, 9.0, 16.0, 25.0])]), &row(vec![3.0, 4.0, 6.0, 8.0, 9.0]));
        close(&call("gradient", &[col(vec![1.0, 4.0, 9.0]), scalar(0.5)]), &col(vec![6.0, 8.0, 10.0]));
        // Coordinates x = [0 1 3]: (4-1)/1, (9-1)/3, (9-4)/2.
        close(&call("gradient", &[row(vec![1.0, 4.0, 9.0]), row(vec![0.0, 1.0, 3.0])]), &row(vec![3.0, 8.0 / 3.0, 2.5]));
        let m = array![[1.0, 2.0, 4.0], [2.0, 5.0, 9.0]];
        let r = dispatch("gradient", &[m], 2).unwrap().unwrap();
        close(&r[0], &array![[1.0, 1.5, 2.0], [3.0, 3.5, 4.0]]);
        close(&r[1], &array![[1.0, 3.0, 5.0], [1.0, 3.0, 5.0]]);
        assert!(dispatch("gradient", &[], 1).is_err());
    }

    #[test]
    fn del2_matches_octave_tests() {
        // 4*del2(2*x.^3) == 12*x
        let x: Vec<f64> = (1..=6).map(f64::from).collect();
        let l = call("del2", &[row(x.iter().map(|v| 2.0 * v.powi(3)).collect())]) * 4.0;
        close(&l, &row(x.iter().map(|v| 12.0 * v).collect()));
        let mut a = Matrix::zeros((3, 3));
        a[[0, 0]] = 1.0;
        close(&(call("del2", &[a]) * 2.0), &array![[1.0, 0.5, 0.5], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]);
        let mut a = Matrix::zeros((4, 4));
        a[[0, 0]] = 1.0;
        let b = call("del2", &[a]) * 2.0;
        close(&b.column(0).to_owned().insert_axis(ndarray::Axis(1)), &col(vec![2.0, 0.5, 0.0, -0.5]));
        close(&b.column(3).to_owned().insert_axis(ndarray::Axis(1)), &col(vec![-0.5, 0.0, 0.0, 0.0]));
        // Spacing h scales by 1/h^2.
        let y = row(x.iter().map(|v| v * v).collect());
        close(&call("del2", &[y, scalar(2.0)]), &row(vec![0.125; 6]));
    }

    #[test]
    fn lookup_forms() {
        let t = row(vec![1.0, 2.0, 3.0]);
        let y = row(vec![0.5, 1.0, 2.5, 3.0, 4.0, f64::NAN]);
        close(&call("lookup", &[t.clone(), y.clone()]), &row(vec![0.0, 1.0, 2.0, 3.0, 3.0, 3.0]));
        close(&call("lookup", &[row(vec![3.0, 2.0, 1.0]), row(vec![4.0, 3.0, 2.5, 1.0, 0.0])]), &row(vec![0.0, 1.0, 1.0, 3.0, 3.0]));
        close(&lookup_opts(&t, &y, "m").unwrap(), &row(vec![0.0, 1.0, 0.0, 3.0, 0.0, 0.0]));
        close(&lookup_opts(&t, &y, "b").unwrap(), &row(vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0]));
        close(&lookup_opts(&t, &y, "lr").unwrap(), &row(vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0]));
        assert!(lookup_opts(&t, &y, "x").is_err());
    }

    #[test]
    fn issorted_modes() {
        assert_eq!(call("issorted", &[row(vec![1.0, 2.0, 2.0, f64::NAN])]), scalar(1.0));
        assert_eq!(call("issorted", &[row(vec![f64::NAN, 1.0])]), scalar(0.0));
        assert!(issorted_mode(&row(vec![f64::NAN, 3.0, 1.0]), "descend").unwrap());
        assert!(issorted_mode(&row(vec![3.0, 1.0]), "either").unwrap());
        assert!(!issorted_mode(&row(vec![1.0, 3.0, 2.0]), "either").unwrap());
        assert!(issorted_rows(&array![[1.0, 2.0], [1.0, 3.0], [2.0, 0.0]], "ascend").unwrap());
        assert!(issorted_mode(&array![[1.0, 2.0], [3.0, 4.0]], "ascend").is_err());
    }

    #[test]
    fn nth_element_and_repelems() {
        let x = row(vec![5.0, f64::NAN, 1.0, 4.0, 2.0]);
        close(&call("nth_element", &[x.clone(), scalar(2.0)]), &scalar(2.0));
        close(&call("nth_element", &[x.clone(), row(vec![4.0, 3.0])]), &row(vec![5.0, 4.0]));
        close(&call("nth_element", &[array![[3.0, 1.0], [1.0, 2.0]], scalar(1.0), scalar(2.0)]), &col(vec![1.0, 1.0]));
        assert!(dispatch("nth_element", &[x.clone(), row(vec![1.0, 3.0])], 1).is_err());
        assert!(dispatch("nth_element", &[x, scalar(6.0)], 1).is_err());
        close(&call("repelems", &[row(vec![1.0, 2.0, 3.0, 4.0, 5.0]), array![[2.0, 4.0, 3.0], [2.0, 1.0, 3.0]]]), &row(vec![2.0, 2.0, 4.0, 3.0, 3.0, 3.0]));
    }

    #[test]
    fn accumarray_matches_octave() {
        let v = row(vec![101.0, 102.0, 103.0, 104.0, 105.0]);
        close(&call("accumarray", &[col(vec![1.0, 2.0, 4.0, 2.0, 4.0]), v.clone()]), &col(vec![101.0, 206.0, 0.0, 208.0]));
        let subs = array![[1.0, 1.0], [2.0, 1.0], [2.0, 3.0], [2.0, 1.0], [2.0, 3.0]];
        close(&call("accumarray", &[subs.clone(), scalar(1.0), row(vec![2.0, 4.0])]), &array![[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 2.0, 0.0]]);
        let prod = accumarray_with(&subs, &v, None, Some(|g: &[f64]| Ok(g.iter().product())), 0.0).unwrap();
        close(&prod, &array![[101.0, 0.0, 0.0], [10608.0, 0.0, 10815.0]]);
        let max = accumarray_with(&subs, &v, Some((2, 4)), Some(|g: &[f64]| Ok(g.iter().copied().fold(f64::MIN, f64::max))), f64::NAN).unwrap();
        close(&max, &array![[101.0, f64::NAN, f64::NAN, f64::NAN], [104.0, f64::NAN, 105.0, f64::NAN]]);
        close(&call("accumarray", &[col(vec![1.0, 2.0]), col(vec![3.0, 4.0]), row(vec![1.0, 2.0])]), &row(vec![3.0, 4.0]));
        assert!(dispatch("accumarray", &[row(vec![1.0, 2.0, 3.0]), row(vec![1.0, 2.0])], 1).is_err());
    }

    #[test]
    fn random_generators() {
        let p = call("randperm", &[scalar(10.0)]);
        let mut s = flat(&p);
        s.sort_by(f64::total_cmp);
        assert_eq!(s, (1..=10).map(f64::from).collect::<Vec<_>>());
        let p = call("randperm", &[scalar(10.0), scalar(3.0)]);
        assert_eq!(p.dim(), (1, 3));
        assert!(dispatch("randperm", &[scalar(2.0), scalar(3.0)], 1).is_err());
        let e = call("rande", &[scalar(2.0), scalar(3.0)]);
        assert_eq!(e.dim(), (2, 3));
        assert!(e.iter().all(|&x| x >= 0.0 && x.is_finite()));
        assert_eq!(call("rande", &[]).dim(), (1, 1));
        assert_eq!(call("rande", &[row(vec![3.0, 1.0])]).dim(), (3, 1));
    }

    #[test]
    fn higher_order_statistics() {
        let x = row(vec![1.0, 2.0, 3.0, 10.0]);
        // m2 = 12.5, m3 = 45, m4 = 348.5
        close(&call("skewness", &[x.clone()]), &scalar(45.0 / 12.5f64.powf(1.5)));
        close(&call("kurtosis", &[x.clone()]), &scalar(348.5 / 156.25));
        let k = 348.5 / 156.25;
        close(&call("kurtosis", &[x.clone(), scalar(0.0)]), &scalar(3.0 + 3.0 / 2.0 * (5.0 * k - 9.0)));
        close(&call("skewness", &[x.clone(), scalar(0.0)]), &scalar(45.0 / 12.5f64.powf(1.5) * 12f64.sqrt() / 2.0));
        close(&call("skewness", &[array![[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]], Matrix::zeros((0, 0)), scalar(1.0)]), &row(vec![0.0, f64::NAN]));
        close(&call("moment", &[x.clone(), scalar(2.0)]), &scalar(12.5));
        close(&moment_type(&x, 1.0, "r", None).unwrap(), &scalar(4.0));
        close(&moment_type(&x, 1.0, "a", None).unwrap(), &scalar(3.0));
        close(&call("moment", &[array![[1.0, 2.0], [3.0, 6.0]], scalar(2.0), scalar(2.0)]), &col(vec![0.25, 2.25]));
    }

    #[test]
    fn iqr_and_statistics() {
        let r: Vec<f64> = (1..=10).map(f64::from).collect();
        close(&call("iqr", &[row(r.clone())]), &scalar(5.0));
        close(&call("iqr", &[col(r.clone())]), &scalar(5.0));
        close(&call("iqr", &[row(vec![1.0, 2.0, 3.0])]), &scalar(1.5));
        close(&call("iqr", &[row(vec![1.0, 2.0, 3.0, 4.0])]), &scalar(2.0));
        close(&call("iqr", &[row(r.clone()), scalar(1.0)]), &Matrix::zeros((1, 10)));
        close(&call("iqr", &[scalar(17.0)]), &scalar(0.0));
        close(&call("iqr", &[scalar(f64::INFINITY)]), &scalar(f64::NAN));
        let s = call("statistics", &[row(r.clone())]);
        let std = (r.iter().map(|v| (v - 5.5).powi(2)).sum::<f64>() / 9.0).sqrt();
        close(&s.slice(ndarray::s![.., 0..7]).to_owned(), &row(vec![1.0, 3.25, 5.5, 7.75, 10.0, 5.5, std]));
        close(&s.slice(ndarray::s![.., 7..9]).to_owned(), &row(vec![0.0, 1.7757575757575759]));
        assert_eq!(call("statistics", &[array![[1.0, 2.0], [3.0, 4.0]]]).dim(), (9, 2));
        assert!(dispatch("statistics", &[scalar(1.0)], 1).is_err());
    }

    #[test]
    fn nonzeros_and_common_size() {
        close(&call("nonzeros", &[array![[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]]]), &col(vec![1.0, 3.0, 2.0]));
        let r = dispatch("common_size", &[scalar(1.0), Matrix::zeros((2, 2)), scalar(3.0)], 4).unwrap().unwrap();
        assert_eq!(r[0], scalar(0.0));
        assert_eq!(r[1], Matrix::ones((2, 2)));
        assert_eq!(r[3], Matrix::from_elem((2, 2), 3.0));
        let r = dispatch("common_size", &[Matrix::zeros((1, 2)), Matrix::zeros((2, 2))], 2).unwrap().unwrap();
        assert_eq!(r[0], scalar(1.0));
    }

    #[test]
    fn rearrangement() {
        let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        assert_eq!(call("cat", &[scalar(1.0), a.clone(), a.clone()]).dim(), (4, 3));
        assert_eq!(call("cat", &[scalar(2.0), a.clone(), a.clone()]).dim(), (2, 6));
        assert!(dispatch("cat", &[scalar(3.0), a.clone(), a.clone()], 1).is_err());
        assert_eq!(call("permute", &[a.clone(), row(vec![2.0, 1.0])]), a.t().to_owned());
        assert_eq!(call("permute", &[a.clone(), row(vec![1.0, 2.0, 3.0])]), a);
        assert_eq!(call("ipermute", &[a.clone(), row(vec![2.0, 1.0, 3.0])]), a.t().to_owned());
        assert!(dispatch("permute", &[a.clone(), row(vec![1.0, 3.0, 2.0])], 1).is_err());
        assert_eq!(call("permute", &[row(vec![1.0, 2.0]), row(vec![3.0, 2.0, 1.0])]), row(vec![1.0, 2.0]));
        assert_eq!(call("permute", &[col(vec![1.0, 2.0]), row(vec![1.0, 3.0, 2.0])]), col(vec![1.0, 2.0]));
        assert!(dispatch("permute", &[col(vec![1.0, 2.0]), row(vec![3.0, 2.0, 1.0])], 1).is_err());
        assert!(dispatch("permute", &[a.clone(), row(vec![1.0, 1.0])], 1).is_err());
        assert_eq!(call("squeeze", &[a.clone()]), a);
        assert_eq!(call("shiftdim", &[row(vec![1.0, 2.0])]), col(vec![1.0, 2.0]));
        assert_eq!(call("shiftdim", &[col(vec![1.0, 2.0]), scalar(-1.0)]), row(vec![1.0, 2.0]));
        assert!(dispatch("shiftdim", &[a.clone(), scalar(-1.0)], 1).is_err());
        let r = dispatch("shiftdim", &[row(vec![1.0, 2.0])], 2).unwrap().unwrap();
        assert_eq!(r[1], scalar(1.0));
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(call("rotdim", &[b.clone()]), array![[2.0, 4.0], [1.0, 3.0]]);
        assert_eq!(call("rotdim", &[b.clone(), scalar(-1.0)]), array![[3.0, 1.0], [4.0, 2.0]]);
        assert_eq!(call("rotdim", &[b.clone(), scalar(2.0)]), array![[4.0, 3.0], [2.0, 1.0]]);
        assert_eq!(call("rotdim", &[b.clone(), scalar(1.0), row(vec![2.0, 1.0])]), array![[3.0, 1.0], [4.0, 2.0]]);
        assert_eq!(call("rotdim", &[a.clone(), scalar(1.0)]), crate::matrix_extra::rot90(&a, 1).unwrap());
    }

    #[test]
    fn unknown_names_are_not_handled() {
        assert!(dispatch("no_such_builtin", &[], 1).unwrap().is_none());
    }
}
