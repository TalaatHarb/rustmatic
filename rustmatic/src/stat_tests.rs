//! Basic statistics helpers, rank correlations and classical hypothesis tests, following the
//! Octave `statistics/base`, `statistics/models` and `statistics/tests` function families.
//!
//! Hypothesis tests take the alternative as a string (`"!="`/`"<>"` two-sided, `">"`, `"<"`);
//! the name-based [`dispatch`] always uses the two-sided default because string options cannot
//! be passed as numeric matrices. The interpreter supplies the string forms through the public
//! test functions above (`cor_test`, `t_test`, ..., `kolmogorov_smirnov_test_from_cdf`).

use std::cmp::Ordering;
use std::f64::consts::{PI, SQRT_2};

use crate::special_functions::{betainc_tail, erfc_scalar, erfcinv_scalar, gammainc_tail};
use crate::{Error, Matrix, Result, scalar};

// ---------------------------------------------------------------------------------------------
// Generic helpers
// ---------------------------------------------------------------------------------------------

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::new(msg))
}

fn is_vector(m: &Matrix) -> bool {
    (m.nrows() == 1 || m.ncols() == 1) && !m.is_empty()
}

/// Column-major (Octave linear order) copy of the elements.
fn linear(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

fn vector_values(m: &Matrix, msg: &str) -> Result<Vec<f64>> {
    if is_vector(m) { Ok(linear(m)) } else { err(msg) }
}

fn scalar_value(m: &Matrix, msg: &str) -> Result<f64> {
    if m.len() == 1 { Ok(m[[0, 0]]) } else { err(msg) }
}

fn dim_value(m: &Matrix, name: &str, max: Option<usize>) -> Result<usize> {
    let d = if m.len() == 1 { m[[0, 0]] } else { f64::NAN };
    if !(d >= 1.0 && d.fract() == 0.0 && d.is_finite()) || max.is_some_and(|mx| d > mx as f64) {
        return err(format!("{name}: DIM must be an integer and a valid dimension"));
    }
    Ok(d as usize)
}

/// First dimension with size > 1 (Octave `find (size (x) > 1, 1)`), defaulting to 1.
fn dim_gt1(m: &Matrix) -> usize {
    if m.nrows() > 1 {
        1
    } else if m.ncols() > 1 {
        2
    } else {
        1
    }
}

/// First dimension with size != 1 (Octave `find (size (x) != 1, 1)`), defaulting to 1.
fn dim_ne1(m: &Matrix) -> usize {
    if m.nrows() != 1 {
        1
    } else if m.ncols() != 1 {
        2
    } else {
        1
    }
}

fn dim_len(m: &Matrix, dim: usize) -> usize {
    match dim {
        1 => m.nrows(),
        2 => m.ncols(),
        _ => 1,
    }
}

/// Applies `f` to every lane of `x` along `dim`; each result has `out_len` entries along `dim`.
/// For `dim >= 3` every element is its own lane and `out_len` must be 1.
fn map_lanes(x: &Matrix, dim: usize, out_len: usize, mut f: impl FnMut(&[f64]) -> Vec<f64>) -> Matrix {
    match dim {
        1 => {
            let mut out = Matrix::zeros((out_len, x.ncols()));
            for j in 0..x.ncols() {
                let lane = x.column(j).to_vec();
                for (i, v) in f(&lane).into_iter().enumerate() {
                    out[[i, j]] = v;
                }
            }
            out
        }
        2 => {
            let mut out = Matrix::zeros((x.nrows(), out_len));
            for i in 0..x.nrows() {
                let lane = x.row(i).to_vec();
                for (j, v) in f(&lane).into_iter().enumerate() {
                    out[[i, j]] = v;
                }
            }
            out
        }
        _ => x.mapv(|v| f(&[v])[0]),
    }
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn sumsq_dev(v: &[f64]) -> f64 {
    let m = mean(v);
    v.iter().map(|x| (x - m) * (x - m)).sum()
}

/// Sample variance (`opt == 0`, divide by N-1) or population variance (`opt == 1`, divide by N);
/// a single observation has variance 0 as in Octave.
fn variance(v: &[f64], opt: u8) -> f64 {
    match v.len() {
        0 => f64::NAN,
        1 => 0.0,
        n => sumsq_dev(v) / if opt == 0 { (n - 1) as f64 } else { n as f64 },
    }
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(nan_last);
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }
}

fn nan_last(a: &f64, b: &f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(b).unwrap_or(Ordering::Equal),
    }
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    sab / (saa * sbb).sqrt()
}

fn columns(m: &Matrix) -> Vec<Vec<f64>> {
    (0..m.ncols()).map(|j| m.column(j).to_vec()).collect()
}

/// Pearson correlation between every column of `a` and every column of `b`.
fn corr_columns(a: &Matrix, b: &Matrix) -> Matrix {
    let (ca, cb) = (columns(a), columns(b));
    Matrix::from_shape_fn((ca.len(), cb.len()), |(i, j)| pearson(&ca[i], &cb[j]))
}

/// Observations as rows: a vector becomes a column, a matrix is used as is.
fn observations(m: &Matrix) -> Matrix {
    if is_vector(m) { crate::col(linear(m)) } else { m.clone() }
}

fn column_means(x: &Matrix) -> Vec<f64> {
    columns(x).iter().map(|c| mean(c)).collect()
}

fn covariance(x: &Matrix) -> Matrix {
    let mu = column_means(x);
    let n = x.nrows();
    let centered = Matrix::from_shape_fn(x.dim(), |(i, j)| x[[i, j]] - mu[j]);
    centered.t().dot(&centered) / (n.max(2) - 1) as f64
}

/// Group labels of `g` (sorted distinct values) and the indices belonging to each group.
fn groups(g: &[f64]) -> Vec<Vec<usize>> {
    let mut labels = g.to_vec();
    labels.sort_by(nan_last);
    labels.dedup_by(|a, b| a == b);
    labels.iter().map(|l| (0..g.len()).filter(|&i| g[i] == *l).collect()).collect()
}

// ---------------------------------------------------------------------------------------------
// Small dense linear algebra
// ---------------------------------------------------------------------------------------------

/// Solves `a * x = b` by Gaussian elimination with partial pivoting.
fn solve(a: &Matrix, b: &Matrix, name: &str) -> Result<Matrix> {
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n {
        return err(format!("{name}: nonconformant arguments"));
    }
    let (mut m, mut r) = (a.clone(), b.clone());
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| m[[i, k]].abs().partial_cmp(&m[[j, k]].abs()).unwrap_or(Ordering::Equal))
            .unwrap_or(k);
        if m[[p, k]] == 0.0 {
            return err(format!("{name}: matrix singular to machine precision"));
        }
        if p != k {
            for j in 0..n {
                m.swap([p, j], [k, j]);
            }
            for j in 0..r.ncols() {
                r.swap([p, j], [k, j]);
            }
        }
        for i in k + 1..n {
            let f = m[[i, k]] / m[[k, k]];
            if f != 0.0 {
                for j in k..n {
                    m[[i, j]] -= f * m[[k, j]];
                }
                for j in 0..r.ncols() {
                    r[[i, j]] -= f * r[[k, j]];
                }
            }
        }
    }
    for c in 0..r.ncols() {
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|j| m[[i, j]] * r[[j, c]]).sum();
            r[[i, c]] = (r[[i, c]] - s) / m[[i, i]];
        }
    }
    Ok(r)
}

fn inverse(a: &Matrix, name: &str) -> Result<Matrix> {
    solve(a, &Matrix::eye(a.nrows()), name)
}

fn determinant(a: &Matrix) -> f64 {
    let n = a.nrows();
    let mut m = a.clone();
    let mut det = 1.0;
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| m[[i, k]].abs().partial_cmp(&m[[j, k]].abs()).unwrap_or(Ordering::Equal))
            .unwrap_or(k);
        if m[[p, k]] == 0.0 {
            return 0.0;
        }
        if p != k {
            for j in 0..n {
                m.swap([p, j], [k, j]);
            }
            det = -det;
        }
        det *= m[[k, k]];
        for i in k + 1..n {
            let f = m[[i, k]] / m[[k, k]];
            for j in k..n {
                m[[i, j]] -= f * m[[k, j]];
            }
        }
    }
    det
}

// ---------------------------------------------------------------------------------------------
// Distribution functions used by the tests
// ---------------------------------------------------------------------------------------------

fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc_scalar(-z / SQRT_2)
}

fn beta_lower(x: f64, a: f64, b: f64) -> f64 {
    betainc_tail(&scalar(x), &scalar(a), &scalar(b), false).map_or(f64::NAN, |m| m[[0, 0]])
}

/// Student t CDF with `df` degrees of freedom.
fn t_cdf(t: f64, df: f64) -> f64 {
    if t.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if df.is_infinite() {
        return normal_cdf(t);
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    let tail = 0.5 * beta_lower(df / (df + t * t), df / 2.0, 0.5);
    if t < 0.0 { tail } else { 1.0 - tail }
}

/// Chi-square CDF with `df` degrees of freedom.
fn chi2_cdf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    gammainc_tail(&scalar(x / 2.0), &scalar(df / 2.0), false).map_or(f64::NAN, |m| m[[0, 0]])
}

/// Fisher F CDF with `m` numerator and `n` denominator degrees of freedom.
fn f_cdf(x: f64, m: f64, n: f64) -> f64 {
    if x.is_nan() || m.is_nan() || n.is_nan() || m <= 0.0 || n <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    beta_lower(m * x / (m * x + n), m / 2.0, n / 2.0)
}

/// Binomial CDF `P(B <= b)` for `B ~ Bin(n, 1/2)`.
fn binocdf_half(b: f64, n: f64) -> f64 {
    if b < 0.0 {
        0.0
    } else if b >= n {
        1.0
    } else {
        let b = b.floor();
        beta_lower(0.5, n - b, b + 1.0)
    }
}

/// Limiting Kolmogorov-Smirnov distribution `K(x) = 1 + 2 sum_k (-1)^k exp(-2 k^2 x^2)`.
fn ks_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x < 1.0 {
        // Jacobi-theta form, rapidly convergent for small x.
        let c = -PI * PI / (8.0 * x * x);
        let s: f64 = (0..50).map(|k| (c * ((2 * k + 1) * (2 * k + 1)) as f64).exp()).sum();
        (2.0 * PI).sqrt() / x * s
    } else {
        let s: f64 = (1..=100)
            .map(|k| {
                let term = (-2.0 * (k * k) as f64 * x * x).exp();
                if k % 2 == 1 { -term } else { term }
            })
            .sum();
        1.0 + 2.0 * s
    }
}

// ---------------------------------------------------------------------------------------------
// Alternatives
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Alt {
    TwoSided,
    Greater,
    Less,
}

fn try_alt(alt: &str) -> Option<Alt> {
    match alt {
        "!=" | "<>" => Some(Alt::TwoSided),
        ">" => Some(Alt::Greater),
        "<" => Some(Alt::Less),
        _ => None,
    }
}

fn parse_alt(name: &str, alt: &str) -> Result<Alt> {
    try_alt(alt).ok_or_else(|| Error::new(format!("{name}: option {alt} not recognized")))
}

/// Two-sided `2 min(F, 1-F)`, `">"` upper tail `1-F`, `"<"` lower tail `F`.
fn p_value(cdf: f64, alt: Alt) -> f64 {
    match alt {
        Alt::TwoSided => 2.0 * cdf.min(1.0 - cdf),
        Alt::Greater => 1.0 - cdf,
        Alt::Less => cdf,
    }
}

// ---------------------------------------------------------------------------------------------
// Basic statistical functions
// ---------------------------------------------------------------------------------------------

/// `center (x, dim)`: removes the mean along `dim`, `x - mean (x, dim)`, so every lane has
/// zero mean. `dim` defaults to the first non-singleton dimension.
pub fn center(x: &Matrix, dim: Option<usize>) -> Matrix {
    let dim = dim.unwrap_or_else(|| dim_gt1(x));
    if dim_len(x, dim) == 0 {
        return x.clone();
    }
    map_lanes(x, dim, dim_len(x, dim), |v| {
        let m = mean(v);
        v.iter().map(|a| a - m).collect()
    })
}

/// `[z, mu, sigma] = zscore (x, opt, dim)`: standard scores `z = (x - mu) ./ sigma` where `mu` is
/// the mean and `sigma` the standard deviation along `dim` (`opt = 0` divides by N-1, `opt = 1`
/// by N). Lanes with zero deviation are only centered (sigma is treated as 1).
pub fn zscore(x: &Matrix, opt: u8, dim: Option<usize>) -> Result<(Matrix, Matrix, Matrix)> {
    if opt > 1 {
        return err("zscore: OPT must be empty, 0, or 1");
    }
    let dim = dim.unwrap_or_else(|| dim_gt1(x));
    if dim > 2 {
        return err("zscore: DIM must be an integer and a valid dimension");
    }
    let n = dim_len(x, dim);
    if n == 0 {
        return Ok((x.clone(), Matrix::zeros((0, 0)), Matrix::zeros((0, 0))));
    }
    let mu = map_lanes(x, dim, 1, |v| vec![mean(v)]);
    let sigma = map_lanes(x, dim, 1, |v| vec![variance(v, opt).sqrt()]);
    let z = map_lanes(x, dim, n, |v| {
        let m = mean(v);
        let s = variance(v, opt).sqrt();
        let s = if s == 0.0 { 1.0 } else { s };
        v.iter().map(|a| (a - m) / s).collect()
    });
    Ok((z, mu, sigma))
}

fn rank_slice(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| nan_last(&v[a], &v[b]));
    let mut out = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let r = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            out[k] = r;
        }
        i = j + 1;
    }
    out
}

/// `ranks (x, dim)`: rank of each element within its lane along `dim` (1 = smallest); tied
/// values receive the average of the ranks they span.
pub fn ranks(x: &Matrix, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or_else(|| dim_gt1(x));
    if dim > 2 {
        return err("ranks: DIM must be an integer and a valid dimension");
    }
    Ok(map_lanes(x, dim, dim_len(x, dim), rank_slice))
}

/// `run_count (x, n, dim)`: counts the ascending runs (maximal non-decreasing stretches) of each
/// lane along `dim` by length: row `k < n` counts runs of length `k`, row `n` counts runs of
/// length `>= n`.
pub fn run_count(x: &Matrix, n: usize, dim: Option<usize>) -> Result<Matrix> {
    if n == 0 {
        return err("run_count: N must be a positive integer");
    }
    let dim = dim.unwrap_or_else(|| dim_gt1(x));
    if dim > 2 {
        return err("run_count: DIM must be an integer and a valid dimension");
    }
    Ok(map_lanes(x, dim, n, |v| {
        let mut ext = Vec::with_capacity(v.len() + 2);
        ext.push(f64::INFINITY);
        ext.extend_from_slice(v);
        ext.push(f64::NEG_INFINITY);
        let starts: Vec<usize> = (0..ext.len() - 1).filter(|&k| ext[k + 1] - ext[k] < 0.0).collect();
        let mut counts = vec![0.0; n];
        for w in starts.windows(2) {
            let len = w[1] - w[0];
            counts[len.min(n) - 1] += 1.0;
        }
        counts
    }))
}

/// `[count, value] = runlength (x)`: run-length encoding of a vector, where `count(i)` is the
/// length of the i-th run of equal consecutive elements and `value(i)` its value.
pub fn runlength(x: &Matrix) -> Result<(Matrix, Matrix)> {
    let v = vector_values(x, "runlength: X must be a numeric vector")?;
    let mut ends: Vec<usize> = (0..v.len() - 1).filter(|&i| v[i] != v[i + 1]).collect();
    ends.push(v.len() - 1);
    let mut prev = 0;
    let count = ends
        .iter()
        .map(|&e| {
            let c = (e + 1 - prev) as f64;
            prev = e + 1;
            c
        })
        .collect();
    let value = ends.iter().map(|&e| v[e]).collect();
    Ok((crate::row(count), crate::row(value)))
}

/// `probit (p)`: standard normal quantile `Phi^{-1}(p) = -sqrt(2) erfcinv(2p)`; NaN outside [0, 1].
pub fn probit(p: &Matrix) -> Matrix {
    p.mapv(|p| if (0.0..=1.0).contains(&p) { -SQRT_2 * erfcinv_scalar(2.0 * p) } else { f64::NAN })
}

/// `logit (p)`: log-odds `log (p / (1 - p))`; NaN outside [0, 1].
pub fn logit(p: &Matrix) -> Matrix {
    p.mapv(|p| if (0.0..=1.0).contains(&p) { (p / (1.0 - p)).ln() } else { f64::NAN })
}

/// `cloglog (x)`: complementary log-log transform `-log (-log (x))`.
pub fn cloglog(x: &Matrix) -> Matrix {
    x.mapv(|x| -(-x.ln()).ln())
}

/// `nchoosek (n, k)` for scalar `n`: the binomial coefficient `n! / (k! (n-k)!)`, computed as
/// the rounded product `prod ((n-k+1:n) ./ (1:k))`.
pub fn nchoosek_scalar(n: f64, k: f64) -> Result<f64> {
    if k < 0.0 || k.fract() != 0.0 || !k.is_finite() {
        return err("nchoosek: K must be an integer >= 0");
    }
    if n < k || n < 0.0 || n.fract() != 0.0 || !n.is_finite() {
        return err("nchoosek: N must be a non-negative integer >= K");
    }
    let k = k.min(n - k) as u64;
    Ok((1..=k).fold(1.0, |acc, i| acc * ((n - k as f64 + i as f64) / i as f64)).round())
}

/// `nchoosek (v, k)` for a vector `v`: all `k`-element combinations of the entries of `v`, one per
/// row, in lexicographic order of positions (`nchoosek (v, k)` has `binom(n, k)` rows).
pub fn nchoosek_vector(v: &[f64], k: usize) -> Matrix {
    let n = v.len();
    if k == 0 {
        return Matrix::zeros((1, 0));
    }
    if k > n {
        return Matrix::zeros((0, k));
    }
    let mut rows = Vec::new();
    let mut idx: Vec<usize> = (0..k).collect();
    loop {
        rows.extend(idx.iter().map(|&i| v[i]));
        let Some(i) = (0..k).rev().find(|&i| idx[i] < n - k + i) else { break };
        idx[i] += 1;
        for j in i + 1..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
    Matrix::from_shape_vec((rows.len() / k, k), rows).expect("combination rows")
}

/// Octave `unique` ordering (sorted, every NaN kept); row orientation for row vectors.
fn unique_values(x: &Matrix, v: &[f64]) -> (Vec<f64>, Matrix) {
    let mut u = v.to_vec();
    u.sort_by(nan_last);
    u.dedup_by(|a, b| a == b);
    let m = if x.nrows() == 1 { crate::row(u.clone()) } else { crate::col(u.clone()) };
    (u, m)
}

fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

/// `[t, v] = table (x)`: frequency table of a vector; `v` holds the distinct values of `x` and
/// `t(i)` the number of occurrences of `v(i)` (NaNs counted together).
pub fn table(x: &Matrix) -> Result<(Matrix, Matrix)> {
    let xv = vector_values(x, "table: X must be a numeric vector")?;
    let (u, um) = unique_values(x, &xv);
    let t = u.iter().map(|&a| xv.iter().filter(|&&b| same(a, b)).count() as f64).collect();
    Ok((crate::row(t), um))
}

/// `[t, v, w] = table (x, y)`: two-way contingency table; `t(i, j)` counts the pairs with
/// `x == v(i)` and `y == w(j)`, where `v` and `w` are the distinct values of `x` and `y`.
pub fn table2(x: &Matrix, y: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let msg = "table: X and Y must be numeric vectors of the same length";
    let xv = vector_values(x, msg)?;
    let yv = vector_values(y, msg)?;
    if xv.len() != yv.len() {
        return err(msg);
    }
    let (u, um) = unique_values(x, &xv);
    let (w, wm) = unique_values(y, &yv);
    let t = Matrix::from_shape_fn((u.len(), w.len()), |(i, j)| {
        xv.iter().zip(&yv).filter(|&(&a, &b)| same(a, u[i]) && same(b, w[j])).count() as f64
    });
    Ok((t, um, wm))
}

/// `[s, l] = bounds (x, dim)`: smallest `s = min (x, [], dim)` and largest `l = max (x, [], dim)`
/// elements along `dim`, ignoring NaN.
pub fn bounds(x: &Matrix, dim: Option<usize>) -> (Matrix, Matrix) {
    let dim = dim.unwrap_or_else(|| dim_ne1(x));
    if dim > 2 {
        return (x.clone(), x.clone());
    }
    if dim_len(x, dim) == 0 {
        let shape = if dim == 1 { (0, x.ncols()) } else { (x.nrows(), 0) };
        return (Matrix::zeros(shape), Matrix::zeros(shape));
    }
    let pick = |v: &[f64], less: bool| {
        v.iter().copied().filter(|a| !a.is_nan()).fold(f64::NAN, |acc, a| {
            if acc.is_nan() || (less && a < acc) || (!less && a > acc) { a } else { acc }
        })
    };
    let s = map_lanes(x, dim, 1, |v| vec![pick(v, true)]);
    let l = map_lanes(x, dim, 1, |v| vec![pick(v, false)]);
    (s, l)
}

/// `mad (x, opt, dim)`: mean absolute deviation `mean (abs (x - mean (x)))` (`opt = 0`) or median
/// absolute deviation `median (abs (x - median (x)))` (`opt = 1`) along `dim`, ignoring NaN.
pub fn mad(x: &Matrix, opt: u8, dim: Option<usize>) -> Result<Matrix> {
    if opt > 1 {
        return err("mad: OPT must be 0 or 1");
    }
    if dim.is_none() && x.dim() == (0, 0) {
        return Ok(scalar(f64::NAN));
    }
    let dim = dim.unwrap_or_else(|| dim_ne1(x));
    let stat = if opt == 0 { mean } else { median };
    Ok(map_lanes(x, dim, 1, |v| {
        let v: Vec<f64> = v.iter().copied().filter(|a| !a.is_nan()).collect();
        let c = stat(&v);
        let dev: Vec<f64> = v.iter().map(|a| (a - c).abs()).collect();
        vec![stat(&dev)]
    }))
}

// ---------------------------------------------------------------------------------------------
// Rank correlation
// ---------------------------------------------------------------------------------------------

fn as_columns(m: &Matrix) -> Matrix {
    if m.nrows() == 1 { m.t().to_owned() } else { m.clone() }
}

/// `spearman (x, y)`: Spearman's rank correlation, the Pearson correlation of the ranks of the
/// observations (`rho = 1 - 6 sum d_i^2 / (n (n^2 - 1))` without ties). Rows are observations
/// (row vectors are treated as columns); one argument gives the correlation matrix of the
/// columns of `x`.
pub fn spearman(x: &Matrix, y: Option<&Matrix>) -> Result<Matrix> {
    let x = as_columns(x);
    let rx = ranks(&x, Some(1))?;
    match y {
        None => Ok(corr_columns(&rx, &rx)),
        Some(y) => {
            let y = as_columns(y);
            if x.nrows() != y.nrows() {
                return err("spearman: X and Y must have the same number of observations");
            }
            Ok(corr_columns(&rx, &ranks(&y, Some(1))?))
        }
    }
}

/// `kendall (x, y)`: Kendall's rank correlation `tau = sum_{i,j} sign(x_i - x_j) sign(y_i - y_j)
/// / sqrt(sum sign(x_i - x_j)^2 * sum sign(y_i - y_j)^2)` (tau-b, ties handled). Rows are
/// observations; one argument gives the matrix of pairwise taus of the columns of `x`.
pub fn kendall(x: &Matrix, y: Option<&Matrix>) -> Result<Matrix> {
    let x = as_columns(x);
    let n = x.nrows();
    let c = x.ncols();
    let all = match y {
        None => x.clone(),
        Some(y) => {
            let y = as_columns(y);
            if y.nrows() != n {
                return err("kendall: X and Y must have the same number of observations");
            }
            crate::hcat(&[x.clone(), y])?
        }
    };
    let r = columns(&ranks(&all, Some(1))?);
    let tau = |a: &[f64], b: &[f64]| {
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for i in 0..n {
            for j in 0..n {
                let (sa, sb) = (sign(a[i] - a[j]), sign(b[i] - b[j]));
                sab += sa * sb;
                saa += sa * sa;
                sbb += sb * sb;
            }
        }
        sab / (saa * sbb).sqrt()
    };
    Ok(match y {
        None => Matrix::from_shape_fn((c, c), |(i, j)| tau(&r[i], &r[j])),
        Some(_) => Matrix::from_shape_fn((c, r.len() - c), |(i, j)| tau(&r[i], &r[c + j])),
    })
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

// ---------------------------------------------------------------------------------------------
// Hypothesis tests
// ---------------------------------------------------------------------------------------------

/// `[pval, f, df_b, df_w] = anova (y, g)`: one-way analysis of variance. With `g`, `y` is a
/// vector and `g` its group labels; without it, the columns of matrix `y` are the groups.
/// `f = (SSB / (k-1)) / (SSW / (n-k))` follows F(k-1, n-k) under equal group means;
/// `pval = 1 - F_cdf(f)`.
pub fn anova(y: &Matrix, g: Option<&Matrix>) -> Result<(f64, f64, f64, f64)> {
    let (counts, means, values, k) = match g {
        None => {
            if is_vector(y) {
                return err("anova: for 'anova (Y)', Y must not be a vector");
            }
            let cols = columns(y);
            let counts = vec![y.nrows() as f64; cols.len()];
            let means = cols.iter().map(|c| mean(c)).collect::<Vec<_>>();
            (counts, means, linear(y), cols.len())
        }
        Some(g) => {
            let yv = vector_values(y, "anova: for 'anova (Y, G)', Y must be a vector")?;
            let gv = linear(g);
            if !is_vector(g) || gv.len() != yv.len() {
                return err("anova: G must be a vector of the same length as Y");
            }
            let grp = groups(&gv);
            if grp.len() < 2 {
                return err("anova: there should be at least 2 groups");
            }
            let counts = grp.iter().map(|ix| ix.len() as f64).collect();
            let means = grp.iter().map(|ix| mean(&ix.iter().map(|&i| yv[i]).collect::<Vec<_>>())).collect();
            let k = grp.len();
            (counts, means, yv, k)
        }
    };
    let n = values.len() as f64;
    let total = mean(&values);
    let ssb: f64 = counts.iter().zip(&means).map(|(c, m)| c * (m - total) * (m - total)).sum();
    let sst: f64 = values.iter().map(|v| (v - total) * (v - total)).sum();
    let ssw = sst - ssb;
    let df_b = k as f64 - 1.0;
    let df_w = n - k as f64;
    let f = (ssb / df_b) / (ssw / df_w);
    Ok((1.0 - f_cdf(f, df_b, df_w), f, df_b, df_w))
}

/// `[pval, chisq, df] = bartlett_test (x1, ..., xk)`: Bartlett test for equal variances. With
/// `f_i = n_i - 1`, pooled variance `v = sum f_i v_i / sum f_i`, and correction
/// `c = 1 + (sum 1/f_i - 1/sum f_i) / (3 (k-1))`, the statistic
/// `chisq = (sum f_i log v - sum f_i log v_i) / c` is approximately chi-square with `k - 1`
/// degrees of freedom.
pub fn bartlett_test(samples: &[Matrix]) -> Result<(f64, f64, f64)> {
    if samples.len() < 2 {
        return err("Invalid call to bartlett_test");
    }
    let mut f = Vec::new();
    let mut v = Vec::new();
    for s in samples {
        let x = vector_values(s, "bartlett_test: all arguments must be vectors")?;
        f.push(x.len() as f64 - 1.0);
        v.push(variance(&x, 0));
    }
    let k = samples.len() as f64;
    let f_tot: f64 = f.iter().sum();
    let v_tot = f.iter().zip(&v).map(|(f, v)| f * v).sum::<f64>() / f_tot;
    let c = 1.0 + (f.iter().map(|f| 1.0 / f).sum::<f64>() - 1.0 / f_tot) / (3.0 * (k - 1.0));
    let chisq = (f_tot * v_tot.ln() - f.iter().zip(&v).map(|(f, v)| f * v.ln()).sum::<f64>()) / c;
    let df = k - 1.0;
    Ok((1.0 - chi2_cdf(chisq, df), chisq, df))
}

/// `[pval, chisq, df] = chisquare_test_homogeneity (x, y, c)`: chi-square test that samples `x`
/// and `y` come from the same distribution, using the counts `n_x(j) = #{x < c_j}` at the
/// increasing cut points `c` (plus `Inf`): `chisq = l_x l_y sum (n_x/l_x - n_y/l_y)^2 /
/// (n_x + n_y)` is approximately chi-square with `df = length (c)` degrees of freedom.
pub fn chisquare_test_homogeneity(x: &Matrix, y: &Matrix, c: &Matrix) -> Result<(f64, f64, f64)> {
    let msg = "chisquare_test_homogeneity: X, Y and C must be vectors";
    let (xv, yv, mut cv) = (vector_values(x, msg)?, vector_values(y, msg)?, vector_values(c, msg)?);
    if cv.windows(2).any(|w| !(w[1] - w[0] > 0.0)) {
        return err("chisquare_test_homogeneity: C must be increasing");
    }
    let df = cv.len() as f64;
    cv.push(f64::INFINITY);
    let (lx, ly) = (xv.len() as f64, yv.len() as f64);
    let chisq = lx
        * ly
        * cv.iter()
            .map(|&c| {
                let nx = xv.iter().filter(|&&a| a < c).count() as f64;
                let ny = yv.iter().filter(|&&a| a < c).count() as f64;
                (nx / lx - ny / ly).powi(2) / (nx + ny)
            })
            .sum::<f64>();
    Ok((1.0 - chi2_cdf(chisq, df), chisq, df))
}

/// `[pval, chisq, df] = chisquare_test_independence (x)`: Pearson chi-square test of
/// independence for the r-by-s contingency table `x`: `chisq = sum (x - e)^2 / e` with expected
/// counts `e_ij = rowsum_i colsum_j / n`, approximately chi-square with `(r-1)(s-1)` degrees of
/// freedom.
pub fn chisquare_test_independence(x: &Matrix) -> (f64, f64, f64) {
    let (r, s) = x.dim();
    let df = ((r as f64) - 1.0) * ((s as f64) - 1.0);
    let n = x.sum();
    let rows: Vec<f64> = (0..r).map(|i| x.row(i).sum()).collect();
    let cols: Vec<f64> = (0..s).map(|j| x.column(j).sum()).collect();
    let mut chisq = 0.0;
    for i in 0..r {
        for j in 0..s {
            let e = rows[i] * cols[j] / n;
            chisq += (x[[i, j]] - e).powi(2) / e;
        }
    }
    (1.0 - chi2_cdf(chisq, df), chisq, df)
}

/// Result of [`cor_test`], mirroring the fields of Octave's returned struct.
#[derive(Debug, Clone, PartialEq)]
pub struct CorTest {
    /// Description of the correlation measure.
    pub method: String,
    /// Degrees of freedom of the null distribution (`n - 2` for Pearson, `None` otherwise).
    pub params: Option<f64>,
    /// Test statistic.
    pub stat: f64,
    /// Null distribution name: `"t"` or `"stdnormal"`.
    pub dist: String,
    /// p-value.
    pub pval: f64,
    /// The alternative hypothesis string.
    pub alternative: String,
}

/// `cor_test (x, y, alt, method)`: tests whether the correlation of the vectors `x` and `y` is
/// zero. `method` `"pearson"`: `t = sqrt(n-2) r / sqrt(1 - r^2) ~ t(n-2)`; `"kendall"`:
/// `z = tau / sqrt(2 (2n+5) / (9n(n-1))) ~ N(0, 1)`; `"spearman"`:
/// `z = sqrt(n-1) (rho - 6/(n^3-n)) ~ N(0, 1)` (approximately, under the null).
pub fn cor_test(x: &Matrix, y: &Matrix, alt: &str, method: &str) -> Result<CorTest> {
    let msg = "cor_test: X and Y must be vectors of the same length";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    if xv.len() != yv.len() {
        return err(msg);
    }
    let n = xv.len() as f64;
    let (xc, yc) = (crate::col(xv.clone()), crate::col(yv.clone()));
    let (method_name, params, stat, dist, cdf) = match method.chars().next() {
        Some('p') => {
            let r = pearson(&xv, &yv);
            let df = n - 2.0;
            let stat = df.sqrt() * r / (1.0 - r * r).sqrt();
            ("Pearson's product moment correlation", Some(df), stat, "t", t_cdf(stat, df))
        }
        Some('k') => {
            let tau = kendall(&xc, Some(&yc))?[[0, 0]];
            let stat = tau / ((2.0 * (2.0 * n + 5.0)) / (9.0 * n * (n - 1.0))).sqrt();
            ("Kendall's rank correlation tau", None, stat, "stdnormal", normal_cdf(stat))
        }
        Some('s') => {
            let rho = spearman(&xc, Some(&yc))?[[0, 0]];
            let stat = (n - 1.0).sqrt() * (rho - 6.0 / (n * n * n - n));
            ("Spearman's rank correlation rho", None, stat, "stdnormal", normal_cdf(stat))
        }
        _ => return err(format!("cor_test: METHOD '{method}' not recognized")),
    };
    let a = try_alt(alt).ok_or_else(|| Error::new(format!("cor_test: alternative '{alt}' not recognized")))?;
    Ok(CorTest {
        method: method_name.to_string(),
        params,
        stat,
        dist: dist.to_string(),
        pval: p_value(cdf, a),
        alternative: alt.to_string(),
    })
}

/// Ordinary least squares: coefficients `b`, residual variance `v = e'e / (T - k)` and
/// `inv (x' * x)`.
fn ols(y: &[f64], x: &Matrix, name: &str) -> Result<(Matrix, f64, Matrix)> {
    let yc = crate::col(y.to_vec());
    let xtx = x.t().dot(x);
    let xtx_inv = inverse(&xtx, name)?;
    let b = xtx_inv.dot(&x.t().dot(&yc));
    let resid = &yc - &x.dot(&b);
    let v = resid.iter().map(|e| e * e).sum::<f64>() / (x.nrows() as f64 - x.ncols() as f64);
    Ok((b, v, xtx_inv))
}

/// `[pval, f, df_num, df_den] = f_test_regression (y, x, rr, r)`: F test of the linear
/// restrictions `rr * b = r` (default `r = 0`) in the regression `y = x b + e` with normal
/// errors: `f = (rr b - r)' inv (rr inv (x'x) rr') (rr b - r) / (q s^2)` follows F(q, T-k).
pub fn f_test_regression(y: &Matrix, x: &Matrix, rr: &Matrix, r: Option<&Matrix>) -> Result<(f64, f64, f64, f64)> {
    let (t, k) = x.dim();
    let yv = linear(y);
    if !is_vector(y) || yv.len() != t {
        return err("f_test_regression: Y must be a vector of length rows (X)");
    }
    let (q, c) = rr.dim();
    if c != k {
        return err("f_test_regression: RR must have as many columns as X");
    }
    let r = match r {
        Some(r) => {
            if r.nrows().min(r.ncols()) != 1 || r.nrows().max(r.ncols()) != q {
                return err("f_test_regression: R must be a vector of length rows (RR)");
            }
            crate::col(linear(r))
        }
        None => Matrix::zeros((q, 1)),
    };
    let (df_num, df_den) = (q as f64, t as f64 - k as f64);
    let (b, v, xtx_inv) = ols(&yv, x, "f_test_regression")?;
    let diff = &rr.dot(&b) - &r;
    let m = rr.dot(&xtx_inv).dot(&rr.t());
    let f = diff.t().dot(&solve(&m, &diff, "f_test_regression")?)[[0, 0]] / (df_num * v);
    Ok((1.0 - f_cdf(f, df_num, df_den), f, df_num, df_den))
}

/// `[pval, tsq] = hotelling_test (x, m)`: Hotelling's one-sample T^2 test of `mean (x) == m` for
/// multivariate normal rows of `x` (n-by-p): `tsq = n (xbar - m) S^{-1} (xbar - m)'`, and
/// `(n-p) tsq / (p (n-1))` follows F(p, n-p) under the null.
pub fn hotelling_test(x: &Matrix, m: &Matrix) -> Result<(f64, f64)> {
    let (obs, mv) = if is_vector(x) {
        if m.len() != 1 {
            return err("hotelling_test: if X is a vector, M must be a scalar");
        }
        (observations(x), vec![m[[0, 0]]])
    } else {
        let (n, p) = x.dim();
        if n <= p {
            return err("hotelling_test: X must have more rows than columns");
        }
        if !is_vector(m) || m.len() != p {
            return err("hotelling_test: if X is a matrix, M must be a vector of length columns (X)");
        }
        (x.clone(), linear(m))
    };
    let (n, p) = (obs.nrows() as f64, obs.ncols() as f64);
    let d = crate::col(column_means(&obs).iter().zip(&mv).map(|(a, b)| a - b).collect());
    let tsq = n * d.t().dot(&solve(&covariance(&obs), &d, "hotelling_test")?)[[0, 0]];
    Ok((1.0 - f_cdf((n - p) * tsq / (p * (n - 1.0)), p, n - p), tsq))
}

/// `[pval, tsq] = hotelling_test_2 (x, y)`: Hotelling's two-sample T^2 test of equal means:
/// `tsq = n_x n_y / (n_x + n_y) d S^{-1} d'` with `d = mean(x) - mean(y)` and pooled covariance
/// `S`; `(n_x + n_y - p - 1) tsq / (p (n_x + n_y - 2))` follows F(p, n_x + n_y - p - 1).
pub fn hotelling_test_2(x: &Matrix, y: &Matrix) -> Result<(f64, f64)> {
    let (xo, yo) = if is_vector(x) {
        if !is_vector(y) {
            return err("hotelling_test_2: if X is a vector, Y must also be a vector");
        }
        (observations(x), observations(y))
    } else {
        if x.ncols() != y.ncols() {
            return err("hotelling_test_2: X and Y must have the same number of columns");
        }
        (x.clone(), y.clone())
    };
    let (nx, ny, p) = (xo.nrows() as f64, yo.nrows() as f64, xo.ncols() as f64);
    let d = crate::col(column_means(&xo).iter().zip(column_means(&yo)).map(|(a, b)| a - b).collect());
    let s = (covariance(&xo) * (nx - 1.0) + covariance(&yo) * (ny - 1.0)) / (nx + ny - 2.0);
    let tsq = (nx * ny / (nx + ny)) * d.t().dot(&solve(&s, &d, "hotelling_test_2")?)[[0, 0]];
    let stat = (nx + ny - p - 1.0) * tsq / (p * (nx + ny - 2.0));
    Ok((1.0 - f_cdf(stat, p, nx + ny - p - 1.0), tsq))
}

/// `[pval, ks] = kolmogorov_smirnov_test (x, dist)`: one-sample Kolmogorov-Smirnov test that the
/// vector `x` comes from the continuous distribution with CDF `cdf`. Two-sided:
/// `ks = sqrt(n) max |F_n - F|` with `pval = 1 - K(ks)` (Kolmogorov distribution); one-sided
/// (`">"`, `"<"`): `pval = exp (-2 ks^2)`.
pub fn kolmogorov_smirnov_test(x: &Matrix, mut cdf: impl FnMut(f64) -> f64, alt: &str) -> Result<(f64, f64)> {
    let mut s = vector_values(x, "kolmogorov_smirnov_test: X must be a vector")?;
    s.sort_by(nan_last);
    let z: Vec<f64> = s.iter().map(|&v| cdf(v)).collect();
    kolmogorov_smirnov_test_from_cdf(&s, &z, alt)
}

/// Core of [`kolmogorov_smirnov_test`] with the sorted sample `sorted` and the distribution
/// CDF values `z` already evaluated at its entries (used by the interpreter so it can call the
/// CDF function named by the script).
pub fn kolmogorov_smirnov_test_from_cdf(sorted: &[f64], z: &[f64], alt: &str) -> Result<(f64, f64)> {
    let a = try_alt(alt)
        .ok_or_else(|| Error::new(format!("kolmogorov_smirnov_test: alternative {alt} not recognized")))?;
    if sorted.is_empty() || sorted.len() != z.len() {
        return err("kolmogorov_smirnov_test: CDF must return one value per sample point");
    }
    let n = sorted.len() as f64;
    let diffs = z.iter().enumerate().flat_map(|(i, &zi)| [zi - i as f64 / n, zi - (i + 1) as f64 / n]);
    Ok(match a {
        Alt::TwoSided => {
            let ks = n.sqrt() * diffs.map(f64::abs).fold(f64::NEG_INFINITY, f64::max);
            (1.0 - ks_cdf(ks), ks)
        }
        Alt::Greater => {
            let ks = n.sqrt() * diffs.fold(f64::NEG_INFINITY, f64::max);
            ((-2.0 * ks * ks).exp(), ks)
        }
        Alt::Less => {
            let ks = -n.sqrt() * diffs.fold(f64::INFINITY, f64::min);
            ((-2.0 * ks * ks).exp(), ks)
        }
    })
}

/// `[pval, ks, d] = kolmogorov_smirnov_test_2 (x, y, alt)`: two-sample Kolmogorov-Smirnov test
/// that `x` and `y` come from the same continuous distribution. `d` is the maximal difference
/// of the empirical CDFs (`max |F_x - F_y|`, or the signed max/min for one-sided tests),
/// `ks = sqrt(n_x n_y / (n_x + n_y)) d`; two-sided `pval = 1 - K(ks)`, one-sided
/// `pval = exp (-2 ks^2)`. p-values are not exact with ties.
pub fn kolmogorov_smirnov_test_2(x: &Matrix, y: &Matrix, alt: &str) -> Result<(f64, f64, f64)> {
    let msg = "kolmogorov_smirnov_test_2: both X and Y must be vectors";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    let a = parse_alt("kolmogorov_smirnov_test_2", alt)?;
    let (nx, ny) = (xv.len(), yv.len());
    let n = (nx * ny) as f64 / (nx + ny) as f64;
    let all: Vec<f64> = xv.iter().chain(&yv).copied().collect();
    let mut idx: Vec<usize> = (0..all.len()).collect();
    idx.sort_by(|&i, &j| nan_last(&all[i], &all[j]));
    let mut acc = 0.0;
    let mut z: Vec<f64> = idx
        .iter()
        .map(|&i| {
            acc += if i < nx { 1.0 / nx as f64 } else { -1.0 / ny as f64 };
            acc
        })
        .collect();
    let ds: Vec<f64> = idx.windows(2).map(|w| all[w[1]] - all[w[0]]).collect();
    if ds.contains(&0.0) {
        let mut keep: Vec<usize> = (0..ds.len()).filter(|&i| ds[i] != 0.0).collect();
        keep.push(all.len() - 1);
        z = keep.iter().map(|&i| z[i]).collect();
    }
    Ok(match a {
        Alt::TwoSided => {
            let d = z.iter().map(|v| v.abs()).fold(f64::NEG_INFINITY, f64::max);
            let ks = n.sqrt() * d;
            (1.0 - ks_cdf(ks), ks, d)
        }
        Alt::Greater => {
            let d = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ks = n.sqrt() * d;
            ((-2.0 * ks * ks).exp(), ks, d)
        }
        Alt::Less => {
            let d = z.iter().copied().fold(f64::INFINITY, f64::min);
            let ks = -n.sqrt() * d;
            ((-2.0 * ks * ks).exp(), ks, d)
        }
    })
}

/// `[pval, k, df] = kruskal_wallis_test (x1, ..., xm)`: Kruskal-Wallis rank test that the m
/// samples come from the same distribution: with `R_i` the rank sum of sample `i` in the pooled
/// data, `k = (12 / (n (n+1)) sum R_i^2 / n_i - 3 (n+1)) / (1 - sum (t^3 - t) / (n^3 - n))`
/// (tie-corrected) is approximately chi-square with `m - 1` degrees of freedom.
pub fn kruskal_wallis_test(samples: &[Matrix]) -> Result<(f64, f64, f64)> {
    if samples.len() < 2 {
        return err("Invalid call to kruskal_wallis_test");
    }
    let mut lens = Vec::new();
    let mut pooled = Vec::new();
    for s in samples {
        let v = vector_values(s, "kruskal_wallis_test: all arguments must be vectors")?;
        lens.push(v.len());
        pooled.extend(v);
    }
    let r = rank_slice(&pooled);
    let mut k = 0.0;
    let mut j = 0;
    for &l in &lens {
        k += r[j..j + l].iter().sum::<f64>().powi(2) / l as f64;
        j += l;
    }
    let n = pooled.len() as f64;
    k = 12.0 * k / (n * (n + 1.0)) - 3.0 * (n + 1.0);
    let mut sorted = pooled.clone();
    sorted.sort_by(nan_last);
    let (counts, _) = runlength(&crate::row(sorted))?;
    let ties: f64 = counts.iter().map(|t| t * t * t - t).sum();
    k /= 1.0 - ties / (n * n * n - n);
    let df = samples.len() as f64 - 1.0;
    Ok((1.0 - chi2_cdf(k, df), k, df))
}

/// Numeric results of a one-way MANOVA (see [`manova`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Manova {
    /// Number of groups `k`.
    pub groups: usize,
    /// Number of samples `n`.
    pub samples: usize,
    /// Number of variables `p`.
    pub variables: usize,
    /// Wilks' Lambda `det (SSW) / det (SST)`.
    pub wilks_lambda: f64,
    /// p-value from Bartlett's chi-square approximation.
    pub pval_chisq: f64,
    /// p-value from Rao's F approximation.
    pub pval_f: f64,
}

/// `manova (x, g)`: one-way multivariate analysis of variance of the rows of `x` grouped by `g`.
/// Wilks' `Lambda = prod 1/(1 + l_i)` (eigenvalues `l_i` of `SSB SSW^{-1}`, equivalently
/// `det (SSW) / det (SST)`); `-delta log Lambda` is approximately chi-square with `p (k-1)` degrees
/// of freedom, and Rao's transform gives an F approximation. Octave prints these values; this
/// returns them instead.
pub fn manova(x: &Matrix, g: &Matrix) -> Result<Manova> {
    if is_vector(x) {
        return err("manova: X must not be a vector");
    }
    let (n, p) = x.dim();
    let gv = linear(g);
    if !is_vector(g) || gv.len() != n {
        return err("manova: G must be a vector of length rows (X)");
    }
    let grp = groups(&gv);
    let k = grp.len();
    if k < 2 {
        return err("manova: there should be at least 2 groups");
    }
    let mu = column_means(x);
    let xc = Matrix::from_shape_fn(x.dim(), |(i, j)| x[[i, j]] - mu[j]);
    let sst = xc.t().dot(&xc);
    let mut ssb = Matrix::zeros((p, p));
    for ix in &grp {
        let s = crate::col((0..p).map(|j| ix.iter().map(|&i| xc[[i, j]]).sum()).collect());
        ssb = ssb + s.dot(&s.t()) / ix.len() as f64;
    }
    let ssw = &sst - &ssb;
    let lambda = determinant(&ssw) / determinant(&sst);
    let (pf, n_b, n_w) = (p as f64, k as f64 - 1.0, (n - k) as f64);
    let delta = n_w + n_b - (pf + n_b + 1.0) / 2.0;
    let df_num = pf * n_b;
    let pval_chisq = 1.0 - chi2_cdf(-delta * lambda.ln(), df_num);
    let eta = if p < 3 { pf } else { ((pf * pf * n_b * n_b - 4.0) / (pf * pf + n_b * n_b - 5.0)).sqrt() };
    let df_den = delta * eta - df_num / 2.0 + 1.0;
    let wt = (-lambda.ln() / eta).exp() - 1.0;
    let pval_f = 1.0 - f_cdf(wt * df_den / df_num, df_num, df_den);
    Ok(Manova { groups: k, samples: n, variables: p, wilks_lambda: lambda, pval_chisq, pval_f })
}

/// `[pval, chisq, df] = mcnemar_test (x)`: McNemar's test of symmetry of the square contingency
/// table `x` of paired classifications: `chisq = sum_{i<j} (x_ij - x_ji)^2 / (x_ij + x_ji)`
/// (with continuity correction `(|x_12 - x_21| - 1)^2` for 2x2 tables), approximately chi-square
/// with `r (r-1) / 2` degrees of freedom.
pub fn mcnemar_test(x: &Matrix) -> Result<(f64, f64, f64)> {
    let r = x.nrows();
    if r < 2 || x.ncols() != r {
        return err("mcnemar_test: X must be a square matrix of size > 1");
    }
    if !x.iter().all(|&v| v >= 0.0 && v.fract() == 0.0) {
        return err("mcnemar_test: all entries of X must be non-negative integers");
    }
    let df = (r * (r - 1) / 2) as f64;
    let mut chisq = 0.0;
    for i in 0..r {
        for j in i + 1..r {
            let d = (x[[i, j]] - x[[j, i]]).abs();
            let num = if r == 2 { (d - 1.0).max(0.0).powi(2) } else { d * d };
            chisq += num / (x[[i, j]] + x[[j, i]]);
        }
    }
    Ok((1.0 - chi2_cdf(chisq, df), chisq, df))
}

/// `[pval, z] = prop_test_2 (x1, n1, x2, n2, alt)`: test of equal success probabilities from
/// `x1` successes in `n1` trials and `x2` in `n2`: `z = (p1 - p2) / sqrt (pc (1 - pc)
/// (1/n1 + 1/n2))` with pooled `pc = (x1 + x2) / (n1 + n2)` is approximately N(0, 1).
pub fn prop_test_2(x1: f64, n1: f64, x2: f64, n2: f64, alt: &str) -> Result<(f64, f64)> {
    let a = parse_alt("prop_test_2", alt)?;
    let (p1, p2, pc) = (x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2));
    let z = (p1 - p2) / (pc * (1.0 - pc) * (1.0 / n1 + 1.0 / n2)).sqrt();
    Ok((p_value(normal_cdf(z), a), z))
}

/// `[pval, chisq] = run_test (x)`: run test for independence of each column of `x`, based on the
/// counts of ascending runs of length 1..5 and >= 6: `chisq = r' A r / n` with
/// `r = run_count (x, 6) - n b`, compared with a chi-square(6) distribution (`pval` is the CDF
/// value, as in Octave). A row vector is treated as a single column.
pub fn run_test(x: &Matrix) -> Result<(Matrix, Matrix)> {
    const A: [[f64; 6]; 6] = [
        [4529.4, 9044.9, 13568.0, 18091.0, 22615.0, 27892.0],
        [9044.4, 18097.0, 27139.0, 36187.0, 45234.0, 55789.0],
        [13568.0, 27139.0, 40721.0, 54281.0, 67852.0, 83685.0],
        [18091.0, 36187.0, 54281.0, 72414.0, 90470.0, 111580.0],
        [22615.0, 45234.0, 67852.0, 90470.0, 113262.0, 139476.0],
        [27892.0, 55789.0, 83685.0, 111580.0, 139476.0, 172860.0],
    ];
    const B: [f64; 6] = [1.0 / 6.0, 5.0 / 24.0, 11.0 / 120.0, 19.0 / 720.0, 29.0 / 5040.0, 1.0 / 840.0];
    let x = as_columns(x);
    let n = x.nrows() as f64;
    let counts = run_count(&x, 6, Some(1))?;
    let chisq: Vec<f64> = (0..x.ncols())
        .map(|j| {
            let r: Vec<f64> = (0..6).map(|i| counts[[i, j]] - n * B[i]).collect();
            (0..6).map(|a| (0..6).map(|b| r[a] * A[a][b] * r[b]).sum::<f64>()).sum::<f64>() / n
        })
        .collect();
    let pval = chisq.iter().map(|&c| chi2_cdf(c, 6.0)).collect();
    Ok((crate::row(pval), crate::row(chisq)))
}

/// `[pval, b, n] = sign_test (x, y, alt)`: sign test for paired samples that `x - y` has median
/// zero: with `n` the number of non-tied pairs and `b = #{x > y}`, `b ~ Bin(n, 1/2)` under the
/// null.
pub fn sign_test(x: &Matrix, y: &Matrix, alt: &str) -> Result<(f64, f64, f64)> {
    let msg = "sign_test: X and Y must be vectors of the same length";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    if xv.len() != yv.len() {
        return err(msg);
    }
    let a = parse_alt("sign_test", alt)?;
    let n = xv.iter().zip(&yv).filter(|(a, b)| a != b).count() as f64;
    let b = xv.iter().zip(&yv).filter(|(a, b)| a > b).count() as f64;
    let cdf = binocdf_half(b, n);
    // The statistics package uses `P (B <= b)` for `">"` and its complement for `"<"`
    // (the opposite of the other tests).
    let p = match a {
        Alt::TwoSided => 2.0 * cdf.min(1.0 - cdf),
        Alt::Greater => cdf,
        Alt::Less => 1.0 - cdf,
    };
    Ok((p, b, n))
}

/// `[pval, t, df] = t_test (x, m, alt)`: one-sample Student t test of `mean (x) == m` for normal
/// data: `t = sqrt(n) (mean(x) - m) / std(x)` follows t(n-1) under the null.
pub fn t_test(x: &Matrix, m: f64, alt: &str) -> Result<(f64, f64, f64)> {
    let xv = vector_values(x, "t_test: X must be a vector")?;
    let a = parse_alt("t_test", alt)?;
    let n = xv.len() as f64;
    let df = n - 1.0;
    let t = n.sqrt() * (mean(&xv) - m) / variance(&xv, 0).sqrt();
    Ok((p_value(t_cdf(t, df), a), t, df))
}

/// `[pval, t, df] = t_test_2 (x, y, alt)`: two-sample t test of equal means assuming equal
/// variances: `t = (mean(x) - mean(y)) / sqrt (s_p^2 (1/n_x + 1/n_y))` with pooled variance
/// `s_p^2`, following t(n_x + n_y - 2).
pub fn t_test_2(x: &Matrix, y: &Matrix, alt: &str) -> Result<(f64, f64, f64)> {
    let msg = "t_test_2: both X and Y must be vectors";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    let a = parse_alt("t_test_2", alt)?;
    let (nx, ny) = (xv.len() as f64, yv.len() as f64);
    let df = nx + ny - 2.0;
    let v = sumsq_dev(&xv) + sumsq_dev(&yv);
    let t = (mean(&xv) - mean(&yv)) * ((nx * ny * df) / (v * (nx + ny))).sqrt();
    Ok((p_value(t_cdf(t, df), a), t, df))
}

/// `[pval, t, df] = t_test_regression (y, x, rr, r, alt)`: t test of the single linear
/// restriction `rr * b = r` in the regression `y = x b + e` with normal errors:
/// `t = (rr b - r) / sqrt (s^2 rr inv (x'x) rr')` follows t(T - k).
pub fn t_test_regression(y: &Matrix, x: &Matrix, rr: &Matrix, r: f64, alt: &str) -> Result<(f64, f64, f64)> {
    let a = try_alt(alt)
        .ok_or_else(|| Error::new(format!("t_test_regression: the value '{alt}' for alt is not possible")))?;
    let (t, k) = x.dim();
    let yv = linear(y);
    if !is_vector(y) || yv.len() != t {
        return err("t_test_regression: Y must be a vector of length rows (X)");
    }
    if rr.nrows().max(rr.ncols()) != k || rr.nrows().min(rr.ncols()) != 1 {
        return err("t_test_regression: RR must be a vector of length columns (X)");
    }
    let rr = crate::row(linear(rr));
    let (b, v, xtx_inv) = ols(&yv, x, "t_test_regression")?;
    let df = t as f64 - k as f64;
    let stat = (rr.dot(&b)[[0, 0]] - r) / (v * rr.dot(&xtx_inv).dot(&rr.t())[[0, 0]]).sqrt();
    Ok((p_value(t_cdf(stat, df), a), stat, df))
}

/// `[pval, z] = u_test (x, y, alt)`: Mann-Whitney U (Wilcoxon rank-sum) test that `x` and `y`
/// come from the same distribution: with `R_x` the rank sum of `x` in the pooled sample,
/// `z = (R_x - n_x (n_x + n_y + 1) / 2) / sqrt (n_x n_y (n_x + n_y + 1) / 12)` is approximately
/// N(0, 1). As in Octave, `">"` uses the lower tail and `"<"` the upper tail.
pub fn u_test(x: &Matrix, y: &Matrix, alt: &str) -> Result<(f64, f64)> {
    let msg = "u_test: both X and Y must be vectors";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    let a = parse_alt("u_test", alt)?;
    let (nx, ny) = (xv.len() as f64, yv.len() as f64);
    let pooled: Vec<f64> = xv.iter().chain(&yv).copied().collect();
    let r = rank_slice(&pooled);
    let z = (r[..xv.len()].iter().sum::<f64>() - nx * (nx + ny + 1.0) / 2.0) / (nx * ny * (nx + ny + 1.0) / 12.0).sqrt();
    let cdf = normal_cdf(z);
    let pval = match a {
        Alt::TwoSided => 2.0 * cdf.min(1.0 - cdf),
        Alt::Greater => cdf,
        Alt::Less => 1.0 - cdf,
    };
    Ok((pval, z))
}

/// `[pval, f, df_num, df_den] = var_test (x, y, alt)`: F test of equal variances of two normal
/// samples: `f = var(x) / var(y)` follows F(n_x - 1, n_y - 1) under the null.
pub fn var_test(x: &Matrix, y: &Matrix, alt: &str) -> Result<(f64, f64, f64, f64)> {
    let msg = "var_test: both X and Y must be vectors";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    let a = parse_alt("var_test", alt)?;
    let (df_num, df_den) = (xv.len() as f64 - 1.0, yv.len() as f64 - 1.0);
    let f = variance(&xv, 0) / variance(&yv, 0);
    Ok((p_value(f_cdf(f, df_num, df_den), a), f, df_num, df_den))
}

/// `[pval, t, df] = welch_test (x, y, alt)`: Welch's t test of equal means without assuming equal
/// variances: `t = (mean(x) - mean(y)) / sqrt (v_x + v_y)` with `v = s^2 / n`, approximately
/// t-distributed with Welch-Satterthwaite `df = 1 / (c^2/(n_x-1) + (1-c)^2/(n_y-1))`,
/// `c = v_x / (v_x + v_y)`.
pub fn welch_test(x: &Matrix, y: &Matrix, alt: &str) -> Result<(f64, f64, f64)> {
    let msg = "welch_test: both X and Y must be vectors";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    let a = parse_alt("welch_test", alt)?;
    let (nx, ny) = (xv.len() as f64, yv.len() as f64);
    let vx = sumsq_dev(&xv) / (nx * (nx - 1.0));
    let vy = sumsq_dev(&yv) / (ny * (ny - 1.0));
    let c = vx / (vx + vy);
    let df = 1.0 / (c * c / (nx - 1.0) + (1.0 - c) * (1.0 - c) / (ny - 1.0));
    let t = (mean(&xv) - mean(&yv)) / (vx + vy).sqrt();
    Ok((p_value(t_cdf(t, df), a), t, df))
}

/// `[pval, z] = wilcoxon_test (x, y, alt)`: Wilcoxon signed-rank test for paired samples that
/// `x - y` is symmetric about zero: with `W` the sum of ranks of `|d|` over positive differences
/// (zeros dropped, `n` remaining), `z = (W - n (n+1)/4) / sqrt (n (n+1) (2n+1) / 24)` is
/// approximately N(0, 1). Requires more than 25 non-zero differences, as in Octave.
pub fn wilcoxon_test(x: &Matrix, y: &Matrix, alt: &str) -> Result<(f64, f64)> {
    let msg = "wilcoxon_test: X and Y must be vectors of the same length";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    if xv.len() != yv.len() {
        return err(msg);
    }
    let d: Vec<f64> = xv.iter().zip(&yv).map(|(a, b)| a - b).filter(|&d| d != 0.0).collect();
    let n = d.len() as f64;
    if d.len() <= 25 {
        return err("wilcoxon_test: implementation requires more than 25 different pairs");
    }
    let a = parse_alt("wilcoxon_test", alt)?;
    let r = rank_slice(&d.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let w: f64 = d.iter().zip(&r).filter(|(d, _)| **d > 0.0).map(|(_, r)| r).sum();
    let z = (w - n * (n + 1.0) / 4.0) / (n * (n + 1.0) * (2.0 * n + 1.0) / 24.0).sqrt();
    Ok((p_value(normal_cdf(z), a), z))
}

/// `[pval, z] = z_test (x, m, v, alt)`: one-sample Z test of `mean (x) == m` for normal data with
/// known variance `v`: `z = sqrt(n / v) (mean(x) - m)` follows N(0, 1).
pub fn z_test(x: &Matrix, m: f64, v: f64, alt: &str) -> Result<(f64, f64)> {
    let xv = vector_values(x, "z_test: X must be a vector")?;
    if !(v > 0.0) {
        return err("z_test: V must be a positive scalar");
    }
    let a = parse_alt("z_test", alt)?;
    let n = xv.len() as f64;
    let z = (n / v).sqrt() * (mean(&xv) - m);
    Ok((p_value(normal_cdf(z), a), z))
}

/// `[pval, z] = z_test_2 (x, y, v_x, v_y, alt)`: two-sample Z test of equal means of normal
/// samples with known variances: `z = (mean(x) - mean(y)) / sqrt (v_x/n_x + v_y/n_y)` follows
/// N(0, 1).
pub fn z_test_2(x: &Matrix, y: &Matrix, v_x: f64, v_y: f64, alt: &str) -> Result<(f64, f64)> {
    let msg = "z_test_2: both X and Y must be vectors";
    let (xv, yv) = (vector_values(x, msg)?, vector_values(y, msg)?);
    if !(v_x > 0.0 && v_y > 0.0) {
        return err("z_test_2: both V_X and V_Y must be positive scalars");
    }
    let a = parse_alt("z_test_2", alt)?;
    let (nx, ny) = (xv.len() as f64, yv.len() as f64);
    let z = (mean(&xv) - mean(&yv)) / (v_x / nx + v_y / ny).sqrt();
    Ok((p_value(normal_cdf(z), a), z))
}

// ---------------------------------------------------------------------------------------------
// Logistic regression
// ---------------------------------------------------------------------------------------------

/// Results of [`logistic_regression`].
#[derive(Debug, Clone, PartialEq)]
pub struct LogisticRegression {
    /// Cut points `theta` (column, one per category boundary).
    pub theta: Matrix,
    /// Covariate coefficients `beta` (column).
    pub beta: Matrix,
    /// Deviance `-2 log L` at the fit.
    pub dev: f64,
    /// Gradient of the log-likelihood with respect to `[theta; beta]`.
    pub dl: Matrix,
    /// Hessian of the log-likelihood with respect to `[theta; beta]`.
    pub d2l: Matrix,
    /// Fitted category probabilities, one row per observation and one column per category.
    pub p: Matrix,
}

fn logistic(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// `[theta, beta, dev, dl, d2l, p] = logistic_regression (y, x, print, theta, beta)`: maximum
/// likelihood fit of the ordinal logistic (proportional odds) model
/// `logit (gamma_i (x)) = theta_i - beta' x`, where `gamma_i (x)` is the probability that `y`
/// falls in one of the first `i` categories (the distinct values of `round (y)`). With two
/// categories this is ordinary logistic regression. Fitted by Newton-Raphson with
/// Levenberg-style damping; `theta`/`beta` are optional starting values (`theta` is only used
/// when `beta` is given, as in Octave).
pub fn logistic_regression(
    y: &Matrix,
    x: Option<&Matrix>,
    theta: Option<&Matrix>,
    beta: Option<&Matrix>,
) -> Result<LogisticRegression> {
    let name = "logistic_regression";
    let yv: Vec<f64> = linear(y).iter().map(|v| v.round()).collect();
    let my = yv.len();
    if my == 0 {
        return err("Invalid call to logistic_regression");
    }
    let x = match x {
        Some(x) => x.clone(),
        None => Matrix::zeros((my, 0)),
    };
    if x.nrows() != my {
        return err("logistic_regression: X and Y must have the same number of observations");
    }
    let x = -x;
    let nx = x.ncols();
    let ymin = yv.iter().copied().fold(f64::INFINITY, f64::min);
    let ymax = yv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let yrange = (ymax - ymin) as usize;
    let indicator = |offset: f64| -> Vec<Vec<f64>> {
        (0..yrange)
            .map(|j| yv.iter().map(|&v| (v == ymin + j as f64 + offset) as u8 as f64).collect::<Vec<f64>>())
            .filter(|c| c.iter().any(|&v| v != 0.0))
            .collect()
    };
    let (zc, z1c) = (indicator(0.0), indicator(1.0));
    let nz = zc.len();
    if z1c.len() != nz {
        return err("logistic_regression: invalid response categories");
    }
    let design = |cols: &[Vec<f64>]| {
        Matrix::from_shape_fn((my, nz + nx), |(i, j)| if j < nz { cols[j][i] } else { x[[i, j - nz]] })
    };
    let (a0, a1) = (design(&zc), design(&z1c));
    let mut tb = Matrix::zeros((nz + nx, 1));
    match beta {
        Some(b) => {
            let bv = linear(b);
            let tv = theta.map(linear).unwrap_or_default();
            if bv.len() != nx || tv.len() != nz {
                return err("logistic_regression: THETA and BETA have the wrong size");
            }
            for (i, v) in tv.into_iter().chain(bv).enumerate() {
                tb[[i, 0]] = v;
            }
        }
        None => {
            let mut cum = 0.0;
            for (j, c) in zc.iter().enumerate() {
                cum += c.iter().sum::<f64>() / my as f64;
                tb[[j, 0]] = (cum / (1.0 - cum)).ln();
            }
        }
    }

    struct Fit {
        g: Vec<f64>,
        g1: Vec<f64>,
        p: Vec<f64>,
        dev: f64,
    }
    let likelihood = |tb: &Matrix| -> Fit {
        let (e, e1) = (a0.dot(tb), a1.dot(tb));
        let g: Vec<f64> = (0..my).map(|i| if yv[i] == ymax { 1.0 } else { logistic(e[[i, 0]]) }).collect();
        let g1: Vec<f64> = (0..my).map(|i| if yv[i] > ymin { logistic(e1[[i, 0]]) } else { 0.0 }).collect();
        let p: Vec<f64> = g.iter().zip(&g1).map(|(a, b)| a - b).collect();
        let dev = -2.0 * p.iter().map(|v| v.ln()).sum::<f64>();
        Fit { g, g1, p, dev }
    };
    let derivatives = |f: &Fit| -> (Matrix, Matrix) {
        let v: Vec<f64> = (0..my).map(|i| f.g[i] * (1.0 - f.g[i]) / f.p[i]).collect();
        let v1: Vec<f64> = (0..my).map(|i| f.g1[i] * (1.0 - f.g1[i]) / f.p[i]).collect();
        let dlogp = Matrix::from_shape_fn((my, nz + nx), |(i, j)| {
            if j < nz { v[i] * zc[j][i] - v1[i] * z1c[j][i] } else { (v[i] - v1[i]) * x[[i, j - nz]] }
        });
        let dl = dlogp.sum_axis(ndarray::Axis(0)).insert_axis(ndarray::Axis(1));
        let w: Vec<f64> = (0..my).map(|i| v[i] * (1.0 - 2.0 * f.g[i])).collect();
        let w1: Vec<f64> = (0..my).map(|i| v1[i] * (1.0 - 2.0 * f.g1[i])).collect();
        let wa0 = Matrix::from_shape_fn(a0.dim(), |(i, j)| w[i] * a0[[i, j]]);
        let wa1 = Matrix::from_shape_fn(a1.dim(), |(i, j)| w1[i] * a1[[i, j]]);
        let d2l = a0.t().dot(&wa0) - a1.t().dot(&wa1) - dlogp.t().dot(&dlogp);
        (dl, d2l)
    };

    let mut fit = likelihood(&tb);
    let (mut dl, mut d2l) = derivatives(&fit);
    let mut epsilon = variance(&linear(&d2l), 0).sqrt() / 1000.0;
    let len = dl.len() as f64;
    let mut iter = 0;
    while len > 0.0 && (dl.t().dot(&solve(&d2l, &dl, name)?)[[0, 0]] / len).abs() > 1e-6 {
        iter += 1;
        if iter > 10_000 {
            return err("logistic_regression: failed to converge");
        }
        let tbold = tb.clone();
        let devold = fit.dev;
        tb = &tbold - &solve(&d2l, &dl, name)?;
        fit = likelihood(&tb);
        let ratio = |tb: &Matrix, dev: f64| (dev - devold) / dl.t().dot(&(tb - &tbold))[[0, 0]];
        if ratio(&tb, fit.dev) < 0.0 {
            epsilon /= 2.0;
        } else {
            while ratio(&tb, fit.dev) > 0.0 {
                epsilon *= 10.0;
                if epsilon > 1e15 {
                    return err("logistic_regression: epsilon too large");
                }
                let damped = &d2l - &(Matrix::eye(nz + nx) * epsilon);
                tb = &tbold - &solve(&damped, &dl, name)?;
                fit = likelihood(&tb);
            }
        }
        (dl, d2l) = derivatives(&fit);
    }

    let theta = tb.slice(ndarray::s![..nz, ..]).to_owned();
    let beta = tb.slice(ndarray::s![nz.., ..]).to_owned();
    let xb = x.dot(&beta);
    let p = Matrix::from_shape_fn((my, nz + 1), |(i, j)| {
        let cdf = |k: usize| logistic(xb[[i, 0]] + theta[[k, 0]]);
        let hi = if j < nz { cdf(j) } else { 1.0 };
        let lo = if j > 0 { cdf(j - 1) } else { 0.0 };
        hi - lo
    });
    Ok(LogisticRegression { theta, beta, dev: fit.dev, dl, d2l, p })
}

// ---------------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------------

/// (min args, max args, max outputs) for every handled name.
fn signature(name: &str) -> Option<(usize, usize, usize)> {
    Some(match name {
        "center" | "ranks" | "spearman" | "kendall" => (1, 2, 1),
        "zscore" => (1, 3, 3),
        "run_count" => (2, 3, 1),
        "runlength" => (1, 1, 2),
        "probit" | "logit" | "cloglog" => (1, 1, 1),
        "nchoosek" => (2, 2, 1),
        "table" => (1, 2, 3),
        "bounds" => (1, 2, 2),
        "mad" => (1, 3, 1),
        "anova" => (1, 2, 4),
        "bartlett_test" | "kruskal_wallis_test" => (2, usize::MAX, 3),
        "chisquare_test_homogeneity" => (3, 3, 3),
        "chisquare_test_independence" | "mcnemar_test" => (1, 1, 3),
        "cor_test" | "sign_test" | "t_test" | "t_test_2" | "welch_test" | "kolmogorov_smirnov_test_2" => (2, 2, 3),
        "f_test_regression" => (3, 4, 4),
        "hotelling_test" | "hotelling_test_2" | "u_test" | "wilcoxon_test" => (2, 2, 2),
        "prop_test_2" | "z_test_2" => (4, 4, 2),
        "run_test" => (1, 1, 2),
        "t_test_regression" => (3, 4, 3),
        "var_test" => (2, 2, 4),
        "z_test" => (3, 3, 2),
        "logistic_regression" => (1, 5, 6),
        _ => return None,
    })
}

fn scalars(values: &[f64]) -> Vec<Matrix> {
    values.iter().map(|&v| scalar(v)).collect()
}

fn opt_arg(m: Option<&Matrix>, msg: &str) -> Result<u8> {
    match m {
        None => Ok(0),
        Some(m) if m.is_empty() => Ok(0),
        Some(m) if m.len() == 1 && (m[[0, 0]] == 0.0 || m[[0, 0]] == 1.0) => Ok(m[[0, 0]] as u8),
        Some(_) => err(msg),
    }
}

/// Name-based dispatch for this module's builtins; `Ok(None)` when `name` is not handled.
/// Tests use the two-sided alternative; `cor_test` uses the Pearson method and returns
/// `[pval, stat, df]`.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let Some((min, max, max_out)) = signature(name) else { return Ok(None) };
    if args.len() < min || args.len() > max {
        return err(format!("Invalid call to {name}"));
    }
    if nargout > max_out || (name == "table" && args.len() == 1 && nargout > 2) {
        return err(format!("{name}: function called with too many outputs"));
    }
    let two = "!=";
    let out = match name {
        "center" => {
            let dim = args.get(1).map(|d| dim_value(d, name, None)).transpose()?;
            vec![center(&args[0], dim)]
        }
        "zscore" => {
            let opt = opt_arg(args.get(1), "zscore: OPT must be empty, 0, or 1")?;
            let dim = args.get(2).map(|d| dim_value(d, name, Some(2))).transpose()?;
            let (z, mu, sigma) = zscore(&args[0], opt, dim)?;
            vec![z, mu, sigma]
        }
        "ranks" => {
            let dim = args.get(1).map(|d| dim_value(d, name, Some(2))).transpose()?;
            vec![ranks(&args[0], dim)?]
        }
        "run_count" => {
            let n = scalar_value(&args[1], "run_count: N must be a positive integer")?;
            if !(n > 0.0 && n.fract() == 0.0 && n.is_finite()) {
                return err("run_count: N must be a positive integer");
            }
            let dim = args.get(2).map(|d| dim_value(d, name, Some(2))).transpose()?;
            vec![run_count(&args[0], n as usize, dim)?]
        }
        "runlength" => {
            let (c, v) = runlength(&args[0])?;
            vec![c, v]
        }
        "probit" => vec![probit(&args[0])],
        "logit" => vec![logit(&args[0])],
        "cloglog" => vec![cloglog(&args[0])],
        "nchoosek" => {
            let (v, k) = (&args[0], &args[1]);
            if k.len() != 1 || !is_vector(v) {
                return err("Invalid call to nchoosek");
            }
            let k = k[[0, 0]];
            if v.len() == 1 {
                vec![scalar(nchoosek_scalar(v[[0, 0]], k)?)]
            } else {
                if k < 0.0 || k.fract() != 0.0 || !k.is_finite() {
                    return err("nchoosek: K must be an integer >= 0");
                }
                vec![nchoosek_vector(&linear(v), k as usize)]
            }
        }
        "table" => {
            if args.len() == 1 {
                let (t, v) = table(&args[0])?;
                vec![t, v]
            } else {
                let (t, v, w) = table2(&args[0], &args[1])?;
                vec![t, v, w]
            }
        }
        "bounds" => {
            let dim = args.get(1).map(|d| dim_value(d, name, None)).transpose()?;
            let (s, l) = bounds(&args[0], dim);
            vec![s, l]
        }
        "mad" => {
            let opt = opt_arg(args.get(1), "mad: OPT must be 0 or 1")?;
            let dim = args.get(2).map(|d| dim_value(d, name, None)).transpose()?;
            vec![mad(&args[0], opt, dim)?]
        }
        "spearman" => vec![spearman(&args[0], args.get(1))?],
        "kendall" => vec![kendall(&args[0], args.get(1))?],
        "anova" => {
            let (p, f, b, w) = anova(&args[0], args.get(1))?;
            scalars(&[p, f, b, w])
        }
        "bartlett_test" => {
            let (p, c, d) = bartlett_test(args)?;
            scalars(&[p, c, d])
        }
        "kruskal_wallis_test" => {
            let (p, k, d) = kruskal_wallis_test(args)?;
            scalars(&[p, k, d])
        }
        "chisquare_test_homogeneity" => {
            let (p, c, d) = chisquare_test_homogeneity(&args[0], &args[1], &args[2])?;
            scalars(&[p, c, d])
        }
        "chisquare_test_independence" => {
            let (p, c, d) = chisquare_test_independence(&args[0]);
            scalars(&[p, c, d])
        }
        "mcnemar_test" => {
            let (p, c, d) = mcnemar_test(&args[0])?;
            scalars(&[p, c, d])
        }
        "cor_test" => {
            let t = cor_test(&args[0], &args[1], two, "pearson")?;
            scalars(&[t.pval, t.stat, t.params.unwrap_or(f64::NAN)])
        }
        "f_test_regression" => {
            let (p, f, a, b) = f_test_regression(&args[0], &args[1], &args[2], args.get(3))?;
            scalars(&[p, f, a, b])
        }
        "hotelling_test" => {
            let (p, t) = hotelling_test(&args[0], &args[1])?;
            scalars(&[p, t])
        }
        "hotelling_test_2" => {
            let (p, t) = hotelling_test_2(&args[0], &args[1])?;
            scalars(&[p, t])
        }
        "kolmogorov_smirnov_test_2" => {
            let (p, ks, d) = kolmogorov_smirnov_test_2(&args[0], &args[1], two)?;
            scalars(&[p, ks, d])
        }
        "prop_test_2" => {
            let v: Vec<f64> = args
                .iter()
                .map(|a| scalar_value(a, "prop_test_2: X1, N1, X2 and N2 must be scalars"))
                .collect::<Result<_>>()?;
            let (p, z) = prop_test_2(v[0], v[1], v[2], v[3], two)?;
            scalars(&[p, z])
        }
        "run_test" => {
            let (p, c) = run_test(&args[0])?;
            vec![p, c]
        }
        "sign_test" => {
            let (p, b, n) = sign_test(&args[0], &args[1], two)?;
            scalars(&[p, b, n])
        }
        "t_test" => {
            let m = scalar_value(&args[1], "t_test: M must be a scalar")?;
            let (p, t, d) = t_test(&args[0], m, two)?;
            scalars(&[p, t, d])
        }
        "t_test_2" => {
            let (p, t, d) = t_test_2(&args[0], &args[1], two)?;
            scalars(&[p, t, d])
        }
        "t_test_regression" => {
            let r = match args.get(3) {
                Some(r) => scalar_value(r, "t_test_regression: R must be a scalar")?,
                None => 0.0,
            };
            let (p, t, d) = t_test_regression(&args[0], &args[1], &args[2], r, two)?;
            scalars(&[p, t, d])
        }
        "u_test" => {
            let (p, z) = u_test(&args[0], &args[1], two)?;
            scalars(&[p, z])
        }
        "var_test" => {
            let (p, f, a, b) = var_test(&args[0], &args[1], two)?;
            scalars(&[p, f, a, b])
        }
        "welch_test" => {
            let (p, t, d) = welch_test(&args[0], &args[1], two)?;
            scalars(&[p, t, d])
        }
        "wilcoxon_test" => {
            let (p, z) = wilcoxon_test(&args[0], &args[1], two)?;
            scalars(&[p, z])
        }
        "z_test" => {
            let m = scalar_value(&args[1], "z_test: M must be a scalar")?;
            let v = scalar_value(&args[2], "z_test: V must be a positive scalar")?;
            let (p, z) = z_test(&args[0], m, v, two)?;
            scalars(&[p, z])
        }
        "z_test_2" => {
            let msg = "z_test_2: both V_X and V_Y must be positive scalars";
            let (vx, vy) = (scalar_value(&args[2], msg)?, scalar_value(&args[3], msg)?);
            let (p, z) = z_test_2(&args[0], &args[1], vx, vy, two)?;
            scalars(&[p, z])
        }
        "logistic_regression" => {
            let theta = if args.len() == 5 { args.get(3) } else { None };
            let r = logistic_regression(&args[0], args.get(1), theta, args.get(4))?;
            vec![r.theta, r.beta, scalar(r.dev), r.dl, r.d2l, r.p]
        }
        _ => unreachable!("signature covers every handled name"),
    };
    Ok(Some(out.into_iter().take(nargout.max(1)).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, row};

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} != {b}");
    }

    fn call(name: &str, args: &[Matrix], nargout: usize) -> Vec<Matrix> {
        dispatch(name, args, nargout).unwrap().unwrap()
    }

    #[test]
    fn t_test_known_values() {
        let out = call("t_test", &[row(vec![1.0, 2.0, 3.0, 4.0, 5.0]), scalar(2.0)], 3);
        close(out[1][[0, 0]], 2f64.sqrt(), 1e-12);
        close(out[2][[0, 0]], 4.0, 0.0);
        close(out[0][[0, 0]], 0.230200, 1e-5);
        let (p, _, _) = t_test(&row(vec![1.0, 2.0, 3.0, 4.0, 5.0]), 2.0, ">").unwrap();
        close(p, 0.115100, 1e-5);
    }

    #[test]
    fn two_sample_tests() {
        let x = row(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let y = row(vec![2.0, 4.0, 6.0, 8.0, 10.0]);
        let (p, t, df) = t_test_2(&x, &y, "!=").unwrap();
        close(t, -1.897367, 1e-6);
        close(df, 8.0, 0.0);
        close(p, 0.094350, 1e-5);
        let (p, t, df) = welch_test(&x, &y, "!=").unwrap();
        close(t, -1.897367, 1e-6);
        close(df, 5.882353, 1e-6);
        close(p, 0.107531, 1e-4);
        let (p, f, a, b) = var_test(&x, &y, "!=").unwrap();
        close(f, 0.25, 1e-12);
        assert_eq!((a, b), (4.0, 4.0));
        close(p, 0.208, 1e-3);
        assert!(t_test_2(&x, &y, "?").is_err());
    }

    #[test]
    fn z_and_proportion_tests() {
        let (p, z) = z_test(&row(vec![1.0, 2.0, 3.0]), 1.0, 1.0, "!=").unwrap();
        close(z, 3f64.sqrt(), 1e-12);
        close(p, 0.083265, 1e-5);
        let (p, z) = prop_test_2(10.0, 20.0, 10.0, 20.0, "!=").unwrap();
        assert_eq!((p, z), (1.0, 0.0));
    }

    #[test]
    fn sign_and_rank_tests() {
        let x = row(vec![5.0, 6.0, 7.0, 8.0, 9.0, 1.0]);
        let y = Matrix::zeros((1, 6)) + 4.0;
        let (p, b, n) = sign_test(&x, &y, "!=").unwrap();
        assert_eq!((b, n), (5.0, 6.0));
        close(p, 2.0 / 64.0, 1e-12);
        let (_, z) = u_test(&row(vec![1.0, 2.0, 3.0]), &row(vec![4.0, 5.0, 6.0]), "!=").unwrap();
        close(z, (6.0 - 10.5) / (5.25f64).sqrt(), 1e-12);
        assert!(wilcoxon_test(&x, &y, "!=").is_err());
    }

    #[test]
    fn ranks_and_runs() {
        assert_eq!(ranks(&row(vec![10.0, 20.0, 20.0, 30.0]), None).unwrap(), row(vec![1.0, 2.5, 2.5, 4.0]));
        assert_eq!(ranks(&array![[3.0, 1.0], [1.0, 2.0]], Some(2)).unwrap(), array![[2.0, 1.0], [1.0, 2.0]]);
        let (c, v) = runlength(&row(vec![2.0, 2.0, 0.0, 4.0, 4.0, 4.0, 0.0, 1.0, 1.0])).unwrap();
        assert_eq!(c, row(vec![2.0, 1.0, 3.0, 1.0, 2.0]));
        assert_eq!(v, row(vec![2.0, 0.0, 4.0, 0.0, 1.0]));
        let rc = run_count(&row(vec![1.0, 2.0, 1.0, 3.0, 4.0, 2.0]), 3, None).unwrap();
        assert_eq!(rc, row(vec![1.0, 1.0, 1.0]));
    }

    #[test]
    fn nchoosek_forms() {
        assert_eq!(call("nchoosek", &[scalar(5.0), scalar(2.0)], 1)[0], scalar(10.0));
        assert_eq!(call("nchoosek", &[row(vec![1.0, 2.0, 3.0]), scalar(2.0)], 1)[0], array![[1.0, 2.0], [1.0, 3.0], [2.0, 3.0]]);
        let c = nchoosek_vector(&[1.0, 2.0, 3.0, 4.0], 3);
        assert_eq!(c, array![[1.0, 2.0, 3.0], [1.0, 2.0, 4.0], [1.0, 3.0, 4.0], [2.0, 3.0, 4.0]]);
        assert_eq!(nchoosek_vector(&[1.0, 2.0], 3).dim(), (0, 3));
        assert!(nchoosek_scalar(2.0, 3.0).is_err());
    }

    #[test]
    fn centering_and_scores() {
        assert_eq!(center(&array![[1.0, 2.0], [3.0, 6.0]], None), array![[-1.0, -2.0], [1.0, 2.0]]);
        let (z, mu, sigma) = zscore(&row(vec![1.0, 2.0, 3.0]), 0, None).unwrap();
        assert_eq!(z, row(vec![-1.0, 0.0, 1.0]));
        assert_eq!((mu, sigma), (scalar(2.0), scalar(1.0)));
        let (s, l) = bounds(&array![[1.0, f64::NAN], [-2.0, 5.0]], None);
        assert_eq!((s, l), (row(vec![-2.0, 5.0]), row(vec![1.0, 5.0])));
        assert_eq!(mad(&row(vec![1.0, 2.0, 3.0, 100.0]), 1, None).unwrap(), scalar(1.0));
        assert_eq!(mad(&row(vec![1.0, 2.0, 3.0]), 0, None).unwrap(), scalar(2.0 / 3.0));
    }

    #[test]
    fn transforms() {
        close(probit(&scalar(0.975))[[0, 0]], 1.959964, 1e-6);
        assert_eq!(logit(&row(vec![0.5, 0.0, 2.0])).mapv(|v| if v.is_nan() { 9.0 } else { v }), row(vec![0.0, f64::NEG_INFINITY, 9.0]));
        close(cloglog(&scalar(0.5))[[0, 0]], 0.366513, 1e-6);
    }

    #[test]
    fn frequency_tables() {
        let out = call("table", &[row(vec![1.0, 2.0, 2.0, 3.0, 3.0, 3.0])], 2);
        assert_eq!(out[0], row(vec![1.0, 2.0, 3.0]));
        assert_eq!(out[1], row(vec![1.0, 2.0, 3.0]));
        let (t, _, w) = table2(&row(vec![1.0, 1.0, 2.0]), &row(vec![5.0, 6.0, 5.0])).unwrap();
        assert_eq!(t, array![[1.0, 1.0], [1.0, 0.0]]);
        assert_eq!(w, row(vec![5.0, 6.0]));
    }

    #[test]
    fn rank_correlations() {
        let x = row(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let y = row(vec![5.0, 6.0, 7.0, 8.0, 7.0]);
        close(spearman(&x, Some(&y)).unwrap()[[0, 0]], 0.820783, 1e-6);
        close(kendall(&x, Some(&y)).unwrap()[[0, 0]], 0.737865, 1e-6);
        close(kendall(&x, Some(&-&x)).unwrap()[[0, 0]], -1.0, 1e-12);
        assert_eq!(spearman(&array![[1.0, 3.0], [2.0, 1.0], [3.0, 2.0]], None).unwrap()[[0, 1]], -0.5);
        let t = cor_test(&x, &y, "!=", "pearson").unwrap();
        assert_eq!(t.params, Some(3.0));
        assert!(t.pval > 0.0 && t.pval < 1.0);
    }

    #[test]
    fn variance_and_contingency_tests() {
        let (p, f, b, w) = anova(&array![[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], None).unwrap();
        close(f, 1.5, 1e-12);
        assert_eq!((b, w), (1.0, 4.0));
        close(p, 0.288, 1e-3);
        let (_, f2, _, _) = anova(&row(vec![1.0, 2.0, 3.0, 2.0, 3.0, 4.0]), Some(&row(vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]))).unwrap();
        close(f2, 1.5, 1e-12);
        let (p, chisq, df) = chisquare_test_independence(&array![[10.0, 20.0], [20.0, 10.0]]);
        close(chisq, 20.0 / 3.0, 1e-12);
        assert_eq!(df, 1.0);
        close(p, 0.009823, 1e-5);
        let (_, chisq, df) = mcnemar_test(&array![[10.0, 5.0], [15.0, 10.0]]).unwrap();
        assert_eq!((chisq, df), (81.0 / 20.0, 1.0));
        let (_, chisq, df) = bartlett_test(&[row(vec![1.0, 2.0, 3.0]), row(vec![2.0, 4.0, 6.0])]).unwrap();
        assert_eq!(df, 1.0);
        assert!(chisq > 0.0);
        let (_, k, df) = kruskal_wallis_test(&[row(vec![1.0, 2.0, 3.0]), row(vec![4.0, 5.0, 6.0])]).unwrap();
        close(k, 12.0 / 42.0 * (36.0 + 225.0) / 3.0 - 21.0, 1e-12);
        assert_eq!(df, 1.0);
    }

    #[test]
    fn ks_tests() {
        let x = row(vec![0.1, 0.2, 0.3]);
        let y = row(vec![0.4, 0.5, 0.6]);
        let (p, ks, d) = kolmogorov_smirnov_test_2(&x, &y, "!=").unwrap();
        assert_eq!(d, 1.0);
        close(ks, 1.5f64.sqrt(), 1e-12);
        close(p, 1.0 - ks_cdf(ks), 0.0);
        close(ks_cdf(1.0), 0.730000, 1e-6);
        close(ks_cdf(0.5), 0.036055, 1e-6);
        let (_, ks) = kolmogorov_smirnov_test(&row(vec![0.25, 0.5, 0.75]), |v| v, "!=").unwrap();
        close(ks, 3f64.sqrt() * 0.25, 1e-12);
    }

    #[test]
    fn regression_tests() {
        let x = array![[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
        let y = row(vec![1.1, 1.9, 3.2, 3.9]);
        let (_, t, df) = t_test_regression(&y, &x, &row(vec![0.0, 1.0]), 0.0, "!=").unwrap();
        assert_eq!(df, 2.0);
        let (_, f, q, den) = f_test_regression(&y, &x, &row(vec![0.0, 1.0]), None).unwrap();
        assert_eq!((q, den), (1.0, 2.0));
        close(f, t * t, 1e-9);
        let (_, tsq) = hotelling_test(&row(vec![1.0, 2.0, 3.0, 4.0, 5.0]), &scalar(2.0)).unwrap();
        close(tsq, 2.0, 1e-12);
        let (_, tsq) = hotelling_test_2(&row(vec![1.0, 2.0, 3.0]), &row(vec![2.0, 3.0, 4.0])).unwrap();
        close(tsq, 1.5, 1e-12);
    }

    #[test]
    fn logistic_fit() {
        let y = crate::col(vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let r = logistic_regression(&y, None, None, None).unwrap();
        close(r.theta[[0, 0]], 0.0, 1e-12);
        let x = crate::col(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let r = logistic_regression(&y, Some(&x), None, None).unwrap();
        assert!(r.dl.iter().all(|g| g.abs() < 1e-3));
        close(r.theta[[0, 0]], 1.949407, 1e-4);
        close(r.beta[[0, 0]], 0.433201, 1e-4);
        close(r.dev, 9.469239, 1e-6);
        assert_eq!(r.p.dim(), (8, 2));
        assert!(r.p.rows().into_iter().all(|row| (row.sum() - 1.0).abs() < 1e-12));
    }

    #[test]
    fn dispatch_errors() {
        assert!(dispatch("t_test", &[scalar(1.0)], 1).is_err());
        let e = dispatch("t_test", &[row(vec![1.0, 2.0]), scalar(0.0)], 4).unwrap_err();
        assert_eq!(e.0, "t_test: function called with too many outputs");
        assert!(dispatch("not_a_stat", &[], 1).unwrap().is_none());
        let (p, c) = run_test(&crate::col((0..50).map(|i| ((i * 37) % 11) as f64).collect())).unwrap();
        assert_eq!((p.dim(), c.dim()), ((1, 1), (1, 1)));
    }
}
