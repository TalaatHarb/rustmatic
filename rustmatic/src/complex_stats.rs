//! Complex-valued descriptive statistics, covariances and sample quantiles.
//!
//! These functions complement `reduce`, `statistics_extra` and `quantile_extra` for values
//! represented as [`CMatrix`]. Complex elements are ordered by modulus and then by argument
//! angle, matching Octave. Variances, standard deviations, mean squares and interquartile
//! ranges are real; means, medians, moments, covariances and correlations are complex (with
//! Hermitian covariance/correlation matrices).

use crate::complex::CMatrix;
use crate::reduce::VarDim;
use crate::{Error, Matrix, Result, col, scalar, statistics_extra::CovNanPolicy};

fn default_dim(a: &CMatrix) -> usize {
    if a.dim().0 == 1 && a.dim().1 != 1 {
        2
    } else {
        1
    }
}

fn key(re: f64, im: f64) -> (f64, f64) {
    if re.is_nan() || im.is_nan() {
        (f64::INFINITY, f64::INFINITY)
    } else {
        (re.hypot(im), im.atan2(re))
    }
}

fn cmp_c(a: (f64, f64), b: (f64, f64)) -> std::cmp::Ordering {
    let (ka, kb) = (key(a.0, a.1), key(b.0, b.1));
    ka.0.total_cmp(&kb.0).then_with(|| ka.1.total_cmp(&kb.1))
}

fn zero() -> (f64, f64) {
    (0.0, 0.0)
}

fn add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 + b.0, a.1 + b.1)
}

fn sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 - b.0, a.1 - b.1)
}

fn mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn conj(a: (f64, f64)) -> (f64, f64) {
    (a.0, -a.1)
}

fn scale(a: (f64, f64), s: f64) -> (f64, f64) {
    (a.0 * s, a.1 * s)
}

fn at(a: &CMatrix, dim: usize, i: usize, j: usize) -> (f64, f64) {
    if dim == 1 {
        (a.re[[i, j]], a.im[[i, j]])
    } else {
        (a.re[[j, i]], a.im[[j, i]])
    }
}

fn line_count(a: &CMatrix, dim: usize) -> (usize, usize) {
    let (r, c) = a.dim();
    if dim == 1 { (c, r) } else { (r, c) }
}

fn map_lines(
    a: &CMatrix,
    dim: usize,
    out_len: usize,
    f: impl Fn(&[(f64, f64)]) -> Vec<(f64, f64)>,
) -> CMatrix {
    if dim > 2 {
        let mut out = CMatrix::from_real(Matrix::zeros(a.dim()));
        for i in 0..a.dim().0 {
            for j in 0..a.dim().1 {
                let s = vec![(a.re[[i, j]], a.im[[i, j]])];
                let v = f(&s);
                let v = v.first().copied().unwrap_or(zero());
                out.re[[i, j]] = v.0;
                out.im[[i, j]] = v.1;
            }
        }
        return out;
    }
    let (lines, len) = line_count(a, dim);
    let shape = if dim == 1 {
        (out_len, lines)
    } else {
        (lines, out_len)
    };
    let mut re = Matrix::zeros(shape);
    let mut im = Matrix::zeros(shape);
    let mut sample = Vec::with_capacity(len);
    for l in 0..lines {
        sample.clear();
        for k in 0..len {
            sample.push(at(a, dim, k, l));
        }
        let vals = f(&sample);
        for (k, v) in vals.into_iter().enumerate() {
            if dim == 1 {
                re[[k, l]] = v.0;
                im[[k, l]] = v.1;
            } else {
                re[[l, k]] = v.0;
                im[[l, k]] = v.1;
            }
        }
    }
    CMatrix { re, im }
}

fn line(a: &CMatrix, dim: usize, l: usize, len: usize) -> Vec<(f64, f64)> {
    (0..len).map(|k| at(a, dim, k, l)).collect()
}

/// Sorts complex values along `dim`, returning sorted values and one-based indices.
pub fn sort(a: &CMatrix, dim: usize, descending: bool) -> (CMatrix, Matrix) {
    let dim = if dim == 0 { default_dim(a) } else { dim };
    if dim > 2 {
        return (a.clone(), Matrix::ones(a.dim()));
    }
    let (lines, len) = line_count(a, dim);
    let shape = a.dim();
    let (mut re, mut im, mut idx) = (
        Matrix::zeros(shape),
        Matrix::zeros(shape),
        Matrix::zeros(shape),
    );
    for l in 0..lines {
        let mut perm: Vec<usize> = (0..len).collect();
        perm.sort_by(|&i, &j| {
            let o = cmp_c(at(a, dim, i, l), at(a, dim, j, l));
            if descending { o.reverse() } else { o }
        });
        for (k, &src) in perm.iter().enumerate() {
            let v = at(a, dim, src, l);
            if dim == 1 {
                re[[k, l]] = v.0;
                im[[k, l]] = v.1;
                idx[[k, l]] = (src + 1) as f64;
            } else {
                re[[l, k]] = v.0;
                im[[l, k]] = v.1;
                idx[[l, k]] = (src + 1) as f64;
            }
        }
    }
    (CMatrix { re, im }, idx)
}

fn mean_line(v: &[(f64, f64)]) -> (f64, f64) {
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut s = zero();
    for &x in v {
        s = add(s, x);
    }
    scale(s, 1.0 / v.len() as f64)
}

pub fn mean(a: &CMatrix, dim: usize) -> CMatrix {
    map_lines(a, dim, 1, |v| vec![mean_line(v)])
}

pub fn median(a: &CMatrix, dim: usize) -> CMatrix {
    map_lines(a, dim, 1, |v| {
        let mut s = v.to_vec();
        s.sort_by(|&x, &y| cmp_c(x, y));
        let n = s.len();
        let m = if n == 0 {
            (f64::NAN, f64::NAN)
        } else if n % 2 == 1 {
            s[n / 2]
        } else {
            scale(add(s[n / 2 - 1], s[n / 2]), 0.5)
        };
        vec![m]
    })
}

pub fn mode(a: &CMatrix, dim: usize) -> (CMatrix, Matrix) {
    let vals = map_lines(a, dim, 1, |v| {
        if v.is_empty() {
            return vec![(f64::NAN, f64::NAN)];
        }
        let mut s = v.to_vec();
        s.sort_by(|&x, &y| cmp_c(x, y));
        let mut best = s[0];
        let mut best_count = 0usize;
        let mut i = 0;
        while i < s.len() {
            let mut j = i + 1;
            while j < s.len() && s[j] == s[i] {
                j += 1;
            }
            let count = j - i;
            if count > best_count {
                best = s[i];
                best_count = count;
            }
            i = j;
        }
        vec![best]
    });
    let mut counts = Matrix::ones(vals.dim());
    {
        // Recompute counts with the same grouping; simple and exact for small slices.
        let (lines, len) = if dim > 2 {
            (a.dim().0 * a.dim().1, 1)
        } else {
            line_count(a, dim)
        };
        for l in 0..lines {
            let sample = if dim > 2 {
                let r = l / a.dim().1;
                let c = l % a.dim().1;
                vec![(a.re[[r, c]], a.im[[r, c]])]
            } else {
                line(a, dim, l, len)
            };
            let chosen = if dim > 2 {
                sample[0]
            } else if dim == 1 {
                (vals.re[[0, l]], vals.im[[0, l]])
            } else {
                (vals.re[[l, 0]], vals.im[[l, 0]])
            };
            let count = if chosen.0.is_nan() || chosen.1.is_nan() {
                1
            } else {
                sample.iter().filter(|&&x| x == chosen).count()
            } as f64;
            if dim > 2 {
                let r = l / a.dim().1;
                let c = l % a.dim().1;
                counts[[r, c]] = count;
            } else if dim == 1 {
                counts[[0, l]] = count;
            } else {
                counts[[l, 0]] = count;
            }
        }
    }
    (vals, counts)
}

pub fn range(a: &CMatrix, dim: usize) -> CMatrix {
    map_lines(a, dim, 1, |v| {
        if v.is_empty() {
            return vec![(f64::NAN, f64::NAN)];
        }
        let mut vals: Vec<_> = v
            .iter()
            .copied()
            .filter(|x| !(x.0.is_nan() || x.1.is_nan()))
            .collect();
        if vals.is_empty() {
            return vec![(f64::NAN, f64::NAN)];
        }
        vals.sort_by(|&x, &y| cmp_c(x, y));
        vec![sub(*vals.last().unwrap(), vals[0])]
    })
}

/// Mean of squared magnitudes along `dim` (real result).
pub fn meansq(a: &CMatrix, dim: usize) -> Result<Matrix> {
    if dim == 0 {
        return Err(Error::new(
            "mean: DIM must be an integer and a valid dimension",
        ));
    }
    if dim > 2 {
        return Ok(Matrix::from_shape_fn(a.dim(), |(i, j)| {
            a.re[[i, j]] * a.re[[i, j]] + a.im[[i, j]] * a.im[[i, j]]
        }));
    }
    let (lines, len) = line_count(a, dim);
    let shape = if dim == 1 { (1, lines) } else { (lines, 1) };
    let mut out = Matrix::from_elem(shape, f64::NAN);
    for l in 0..lines {
        let mut s = 0.0;
        for k in 0..len {
            let v = at(a, dim, k, l);
            s += v.0 * v.0 + v.1 * v.1;
        }
        let val = if len == 0 { f64::NAN } else { s / len as f64 };
        if dim == 1 {
            out[[0, l]] = val;
        } else {
            out[[l, 0]] = val;
        }
    }
    Ok(out)
}

/// Mean square along `dim`, treating higher dimensions as singleton axes.
pub fn meansq_dim(a: &CMatrix, dim: usize) -> Result<Matrix> {
    if dim == 0 {
        return Err(Error::new(
            "mean: DIM must be an integer and a valid dimension",
        ));
    }
    if dim > 2 {
        return Ok(Matrix::from_shape_fn(a.dim(), |(i, j)| {
            a.re[[i, j]] * a.re[[i, j]] + a.im[[i, j]] * a.im[[i, j]]
        }));
    }
    meansq(a, dim)
}

fn weight_check(
    w: Option<&Matrix>,
    n: usize,
    name: &str,
) -> Result<(Option<f64>, Option<Vec<f64>>)> {
    let w = w.filter(|m| !m.is_empty());
    let Some(m) = w else {
        return Ok((Some(0.0), None));
    };
    if m.len() == 1 {
        let v = crate::as_scalar(m)?;
        if !v.is_finite() || (v != 0.0 && v != 1.0) {
            return Err(Error::new(format!(
                "{name}: W must be 0, 1, or a vector of nonnegative integers"
            )));
        }
        return Ok((Some(v), None));
    }
    if m.nrows() != 1 && m.ncols() != 1 {
        return Err(Error::new(format!(
            "{name}: W must be 0, 1, or a vector of nonnegative integers"
        )));
    }
    let vals: Vec<f64> = m.iter().copied().collect();
    if vals
        .iter()
        .any(|&v| !v.is_finite() || v < 0.0 || v.fract() != 0.0)
    {
        return Err(Error::new(format!(
            "{name}: W must be 0, 1, or a vector of nonnegative integers"
        )));
    }
    if vals.len() != n || n == 1 {
        return Err(Error::new(format!(
            "{name}: the length of W must be equal to the size of X in the dimension along which variance is calculated"
        )));
    }
    Ok((None, Some(vals)))
}

/// Complex variance (`name = "var"`) or standard deviation (`name = "std"`).
/// Returns the real variance/standard deviation and the complex (weighted) mean.
pub fn var_std(
    a: &CMatrix,
    w: Option<&Matrix>,
    dim: VarDim,
    name: &str,
    is_std: bool,
) -> Result<(Matrix, CMatrix)> {
    if let VarDim::All = dim {
        if w.filter(|m| !m.is_empty()).is_some_and(|m| m.len() != 1) {
            return Err(Error::new(format!(
                "{name}: W must be either 0 or 1 when using 'all' as dimension"
            )));
        }
        let mut re = Vec::new();
        let mut im = Vec::new();
        for j in 0..a.dim().1 {
            for i in 0..a.dim().0 {
                re.push(a.re[[i, j]]);
                im.push(a.im[[i, j]]);
            }
        }
        let flat = CMatrix {
            re: col(re),
            im: col(im),
        };
        return var_std(&flat, w, VarDim::Dim(1), name, is_std);
    }
    let dim = match dim {
        VarDim::Dim(d) => d,
        VarDim::All => unreachable!(),
    };
    if dim == 0 {
        return Err(Error::new(format!(
            "{name}: DIM must be a positive integer scalar, vector, or 'all'"
        )));
    }
    let (r, c) = a.dim();
    let n = match dim {
        1 => r,
        2 => c,
        _ => 1,
    };
    let shape = if dim == 1 {
        (1, c)
    } else if dim == 2 {
        (r, 1)
    } else {
        a.dim()
    };
    let (mut values, mut means) = (
        Matrix::from_elem(shape, f64::NAN),
        CMatrix::from_real(Matrix::from_elem(shape, f64::NAN)),
    );
    let (sw, wv) = weight_check(w, n, name)?;
    if dim > 2 {
        values = Matrix::from_shape_fn(a.dim(), |(i, j)| {
            if a.re[[i, j]].is_finite() && a.im[[i, j]].is_finite() {
                0.0
            } else {
                f64::NAN
            }
        });
        return Ok((values, a.clone()));
    }
    if a.re.is_empty() {
        return Ok((values, means));
    }
    let lines = if dim == 1 { c } else { r };
    for l in 0..lines {
        let sample: Vec<(f64, f64)> = (0..n).map(|k| at(a, dim, k, l)).collect();
        let (v, mu) = if n == 1 {
            let x = sample[0];
            let finite = x.0.is_finite() && x.1.is_finite();
            (if finite { 0.0 } else { f64::NAN }, x)
        } else if let Some(weights) = &wv {
            let den: f64 = weights.iter().sum();
            let mut num = zero();
            for (w, x) in weights.iter().zip(&sample) {
                num = add(num, scale(*x, *w));
            }
            let mu = scale(num, 1.0 / den);
            let mut s = 0.0;
            for (w, x) in weights.iter().zip(&sample) {
                let d = sub(*x, mu);
                s += w * (d.0 * d.0 + d.1 * d.1);
            }
            (s / den, mu)
        } else {
            let mut num = zero();
            for &x in &sample {
                num = add(num, x);
            }
            let mu = scale(num, 1.0 / n as f64);
            let mut s = 0.0;
            for &x in &sample {
                let d = sub(x, mu);
                s += d.0 * d.0 + d.1 * d.1;
            }
            let den = (n as f64 - 1.0) + sw.unwrap_or(0.0);
            (s / den, mu)
        };
        let v = if is_std { v.sqrt() } else { v };
        if dim == 1 {
            values[[0, l]] = v;
            means.re[[0, l]] = mu.0;
            means.im[[0, l]] = mu.1;
        } else {
            values[[l, 0]] = v;
            means.re[[l, 0]] = mu.0;
            means.im[[l, 0]] = mu.1;
        }
    }
    Ok((values, means))
}

pub fn skewness(a: &CMatrix, corrected: bool, dim: Option<usize>) -> Result<CMatrix> {
    let dim = dim.unwrap_or_else(|| default_dim(a));
    let out = map_lines(a, dim, 1, |v| {
        let n = v.len() as f64;
        if v.is_empty() {
            return vec![(f64::NAN, f64::NAN)];
        }
        let m = mean_line(v);
        let c: Vec<_> = v.iter().map(|&x| sub(x, m)).collect();
        let s2: f64 = c.iter().map(|x| x.0 * x.0 + x.1 * x.1).sum();
        let mut s3 = zero();
        for &x in &c {
            s3 = add(s3, mul(mul(x, x), x));
        }
        let mean_cube = scale(s3, 1.0 / n);
        let var = s2 / n;
        let mut y = if var > 0.0 {
            scale(mean_cube, 1.0 / var.powf(1.5))
        } else {
            (f64::NAN, f64::NAN)
        };
        if corrected {
            if v.len() > 2 {
                let factor = (n * (n - 1.0)).sqrt() / (n - 2.0);
                y = scale(y, factor);
            } else {
                y = (f64::NAN, f64::NAN);
            }
        }
        vec![y]
    });
    Ok(out)
}

pub fn kurtosis(a: &CMatrix, corrected: bool, dim: Option<usize>) -> Result<CMatrix> {
    let dim = dim.unwrap_or_else(|| default_dim(a));
    let out = map_lines(a, dim, 1, |v| {
        let n = v.len() as f64;
        if v.is_empty() {
            return vec![(f64::NAN, f64::NAN)];
        }
        let m = mean_line(v);
        let c: Vec<_> = v.iter().map(|&x| sub(x, m)).collect();
        let s2: f64 = c.iter().map(|x| x.0 * x.0 + x.1 * x.1).sum();
        let mut s4 = zero();
        for &x in &c {
            let x2 = mul(x, x);
            s4 = add(s4, mul(x2, x2));
        }
        let mut y = if s2 != 0.0 {
            scale(s4, n / (s2 * s2))
        } else {
            (f64::NAN, f64::NAN)
        };
        if corrected {
            if v.len() > 3 {
                let factor = (n - 1.0) / ((n - 2.0) * (n - 3.0));
                let inner = sub(scale(y, n + 1.0), (3.0 * (n - 1.0), 0.0));
                y = add((3.0, 0.0), scale(inner, factor));
            } else {
                y = (f64::NAN, f64::NAN);
            }
        }
        vec![y]
    });
    Ok(out)
}

pub fn moment_type(a: &CMatrix, p: f64, type_str: &str, dim: Option<usize>) -> Result<CMatrix> {
    if a.re.is_empty() {
        return Err(Error::new(
            "moment: X must be a non-empty numeric matrix or vector",
        ));
    }
    if type_str.chars().any(|ch| !matches!(ch, 'a' | 'c' | 'r')) {
        return Err(Error::new(
            "moment: TYPE must be a combination of 'a', 'c', and 'r'",
        ));
    }
    let raw = type_str.contains('r');
    let absolute = type_str.contains('a');
    let dim = dim.unwrap_or_else(|| default_dim(a));
    let abs_t = |x: (f64, f64)| (x.0.hypot(x.1), 0.0);
    let pow_c = |x: (f64, f64), p: f64| -> (f64, f64) {
        if p.fract() == 0.0 && p.abs() <= 1024.0 {
            let mut acc = (1.0, 0.0);
            let mut base = x;
            let mut k = p.abs() as u32;
            while k > 0 {
                if k & 1 == 1 {
                    acc = mul(acc, base);
                }
                base = mul(base, base);
                k >>= 1;
            }
            if p < 0.0 {
                let d = acc.0 * acc.0 + acc.1 * acc.1;
                (acc.0 / d, -acc.1 / d)
            } else {
                acc
            }
        } else {
            let r = x.0.hypot(x.1);
            if r == 0.0 {
                return (f64::NAN, 0.0);
            }
            let ang = x.1.atan2(x.0) * p;
            let m = r.powf(p);
            (m * ang.cos(), m * ang.sin())
        }
    };
    let out = map_lines(a, dim, 1, |v| {
        let m = if raw { zero() } else { mean_line(v) };
        let mut s = zero();
        for &x in v {
            let y = if raw { x } else { sub(x, m) };
            let y = if absolute { abs_t(y) } else { y };
            s = add(s, pow_c(y, p));
        }
        vec![scale(s, 1.0 / v.len() as f64)]
    });
    Ok(out)
}

pub fn iqr(a: &CMatrix, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or_else(|| default_dim(a));
    if a.re.is_empty() {
        return Ok(scalar(f64::NAN));
    }
    let out = map_lines(a, dim, 1, |v| {
        if v.is_empty() {
            return vec![(f64::NAN, f64::NAN)];
        }
        let mut s: Vec<_> = v
            .iter()
            .copied()
            .filter(|x| !(x.0.is_nan() || x.1.is_nan()))
            .collect();
        s.sort_by(|&x, &y| cmp_c(x, y));
        let q = |p: f64| -> (f64, f64) {
            let n = s.len();
            if n == 0 {
                return (f64::NAN, f64::NAN);
            }
            let rank = n as f64 * p + 0.5;
            if rank <= 1.0 {
                return s[0];
            }
            if rank >= n as f64 {
                return s[n - 1];
            }
            let lo = rank.floor() as usize;
            let f = rank - rank.floor();
            let (x, y) = (s[lo - 1], s[lo]);
            (x.0 * (1.0 - f) + y.0 * f, x.1 * (1.0 - f) + y.1 * f)
        };
        let d = sub(q(0.75), q(0.25));
        vec![(d.0.hypot(d.1), 0.0)]
    });
    Ok(out.re)
}

fn covariance_denominator(observations: usize, normalization: usize) -> f64 {
    if observations == 1 {
        1.0
    } else {
        (observations - 1 + normalization) as f64
    }
}

fn check_normalization(name: &str, normalization: usize) -> Result<()> {
    if normalization > 1 {
        Err(Error::new(format!(
            "{name}: normalization must be 0 (sample) or 1 (population)"
        )))
    } else {
        Ok(())
    }
}

/// Hermitian covariance matrix for columns of a complex matrix.
pub fn cov(a: &CMatrix, normalization: usize) -> Result<CMatrix> {
    cov_with_nan_policy(a, normalization, CovNanPolicy::Include)
}

/// Hermitian covariance matrix for columns with a NaN-row policy.
pub fn cov_with_nan_policy(
    a: &CMatrix,
    normalization: usize,
    nan_policy: CovNanPolicy,
) -> Result<CMatrix> {
    check_normalization("cov", normalization)?;
    let data = if a.dim().0 == 1 && a.dim().1 != 1 {
        CMatrix {
            re: a.re.t().to_owned(),
            im: a.im.t().to_owned(),
        }
    } else {
        a.clone()
    };
    let (observations, variables) = data.dim();
    if data.re.is_empty() {
        if observations == 0 && variables == 0 {
            return Ok(CMatrix::scalar(f64::NAN, 0.0));
        }
        if observations == 0 {
            return Ok(CMatrix {
                re: Matrix::from_elem((variables, variables), f64::NAN),
                im: Matrix::from_elem((variables, variables), f64::NAN),
            });
        }
        return Ok(CMatrix::from_real(Matrix::zeros((0, 0))));
    }
    if nan_policy == CovNanPolicy::OmitRows {
        let rows: Vec<usize> = (0..observations)
            .filter(|&i| {
                (0..variables).all(|j| !data.re[[i, j]].is_nan() && !data.im[[i, j]].is_nan())
            })
            .collect();
        let clean = CMatrix {
            re: Matrix::from_shape_fn((rows.len(), variables), |(i, j)| data.re[[rows[i], j]]),
            im: Matrix::from_shape_fn((rows.len(), variables), |(i, j)| data.im[[rows[i], j]]),
        };
        return cov_with_nan_policy(&clean, normalization, CovNanPolicy::Include);
    }
    if nan_policy == CovNanPolicy::PartialRows {
        let mut re = Matrix::from_elem((variables, variables), f64::NAN);
        let mut im = Matrix::from_elem((variables, variables), f64::NAN);
        for i in 0..variables {
            for j in i..variables {
                let mut left = Vec::new();
                let mut right = Vec::new();
                for row in 0..observations {
                    let x = (data.re[[row, i]], data.im[[row, i]]);
                    let y = (data.re[[row, j]], data.im[[row, j]]);
                    if [x.0, x.1, y.0, y.1].iter().all(|v| !v.is_nan()) {
                        left.push(x);
                        right.push(y);
                    }
                }
                let pair = covariance_pair_complex(&left, &right, normalization);
                re[[i, j]] = pair.0;
                im[[i, j]] = pair.1;
                re[[j, i]] = pair.0;
                im[[j, i]] = -pair.1;
            }
        }
        return Ok(CMatrix { re, im });
    }
    let denom = covariance_denominator(observations, normalization);
    let mut means = Vec::with_capacity(variables);
    for j in 0..variables {
        let mut s = zero();
        for k in 0..observations {
            s = add(s, (data.re[[k, j]], data.im[[k, j]]));
        }
        means.push(scale(s, 1.0 / observations as f64));
    }
    let mut out_re = Matrix::zeros((variables, variables));
    let mut out_im = Matrix::zeros((variables, variables));
    for i in 0..variables {
        for j in i..variables {
            let mut s = zero();
            for k in 0..observations {
                let di = sub((data.re[[k, i]], data.im[[k, i]]), means[i]);
                let dj = sub((data.re[[k, j]], data.im[[k, j]]), means[j]);
                s = add(s, mul(conj(di), dj));
            }
            let s = scale(s, 1.0 / denom);
            out_re[[i, j]] = s.0;
            out_im[[i, j]] = s.1;
            out_re[[j, i]] = s.0;
            out_im[[j, i]] = -s.1;
        }
    }
    Ok(CMatrix {
        re: out_re,
        im: out_im,
    })
}

/// Two-variable Hermitian covariance for equal-size inputs (flattened column-major).
pub fn cov_xy(x: &CMatrix, y: &CMatrix, normalization: usize) -> Result<CMatrix> {
    cov_xy_with_nan_policy(x, y, normalization, CovNanPolicy::Include)
}

/// Two-variable Hermitian covariance with paired NaN omission.
pub fn cov_xy_with_nan_policy(
    x: &CMatrix,
    y: &CMatrix,
    normalization: usize,
    nan_policy: CovNanPolicy,
) -> Result<CMatrix> {
    check_normalization("cov", normalization)?;
    if x.re.len() != y.re.len() {
        return Err(Error::new(
            "cov: X and Y must have the same number of observations",
        ));
    }
    if x.re.is_empty() {
        return Ok(CMatrix {
            re: Matrix::from_elem((2, 2), f64::NAN),
            im: Matrix::from_elem((2, 2), f64::NAN),
        });
    }
    let (mut xv, mut yv): (Vec<(f64, f64)>, Vec<(f64, f64)>) = (
        x.re.t()
            .iter()
            .copied()
            .zip(x.im.t().iter().copied())
            .collect(),
        y.re.t()
            .iter()
            .copied()
            .zip(y.im.t().iter().copied())
            .collect(),
    );
    if nan_policy != CovNanPolicy::Include {
        let valid: Vec<usize> = (0..xv.len())
            .filter(|&i| {
                [xv[i].0, xv[i].1, yv[i].0, yv[i].1]
                    .iter()
                    .all(|v| !v.is_nan())
            })
            .collect();
        xv = valid.iter().map(|&i| xv[i]).collect();
        yv = valid.iter().map(|&i| yv[i]).collect();
    }
    let n = xv.len();
    if n == 0 {
        return Ok(CMatrix {
            re: Matrix::from_elem((2, 2), f64::NAN),
            im: Matrix::from_elem((2, 2), f64::NAN),
        });
    }
    let denom = covariance_denominator(n, normalization);
    let mean_of = |v: &[(f64, f64)]| -> (f64, f64) {
        let mut s = zero();
        for &z in v {
            s = add(s, z);
        }
        scale(s, 1.0 / v.len() as f64)
    };
    let (mx, my) = (mean_of(&xv), mean_of(&yv));
    let mut vx = still_zero();
    let mut vy = still_zero();
    let mut cxy = zero();
    for (&a, &b) in xv.iter().zip(&yv) {
        let da = sub(a, mx);
        let db = sub(b, my);
        vx = add(vx, mul(conj(da), da));
        vy = add(vy, mul(conj(db), db));
        cxy = add(cxy, mul(conj(da), db));
    }
    let vx = scale(vx, 1.0 / denom);
    let vy = scale(vy, 1.0 / denom);
    let cxy = scale(cxy, 1.0 / denom);
    Ok(CMatrix {
        re: Matrix::from_shape_vec((2, 2), vec![vx.0, cxy.0, cxy.0, vy.0]).unwrap(),
        im: Matrix::from_shape_vec((2, 2), vec![vx.1, cxy.1, -cxy.1, vy.1]).unwrap(),
    })
}

fn covariance_pair_complex(x: &[(f64, f64)], y: &[(f64, f64)], normalization: usize) -> (f64, f64) {
    if x.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mean_of = |v: &[(f64, f64)]| {
        let mut s = zero();
        for &z in v {
            s = add(s, z);
        }
        scale(s, 1.0 / v.len() as f64)
    };
    let (mx, my) = (mean_of(x), mean_of(y));
    let mut s = zero();
    for (&a, &b) in x.iter().zip(y) {
        s = add(s, mul(conj(sub(a, mx)), sub(b, my)));
    }
    scale(s, 1.0 / covariance_denominator(x.len(), normalization))
}

fn still_zero() -> (f64, f64) {
    (0.0, 0.0)
}

/// Hermitian correlation matrix for columns of a complex matrix.
pub fn corr(x: &CMatrix) -> Result<CMatrix> {
    corr_xy(x, x)
}

/// Correlations between columns of `x` and `y`.
pub fn corr_xy(x: &CMatrix, y: &CMatrix) -> Result<CMatrix> {
    if x.dim().0 != y.dim().0 {
        return Err(Error::new(
            "corr: X and Y must have the same number of rows",
        ));
    }
    let (observations, xv, yv) = (x.dim().0, x.dim().1, y.dim().1);
    let xr = x.dim().0 == 1;
    let yr = y.dim().0 == 1;
    if xr || yr || observations <= 1 {
        return Ok(CMatrix {
            re: Matrix::from_elem((xv, yv), f64::NAN),
            im: Matrix::from_elem((xv, yv), f64::NAN),
        });
    }
    if observations == 0 || x.dim().1 == 0 || y.dim().1 == 0 {
        return Ok(CMatrix {
            re: Matrix::from_elem((xv, yv), f64::NAN),
            im: Matrix::from_elem((xv, yv), f64::NAN),
        });
    }
    let means = |m: &CMatrix, vars: usize| -> Vec<(f64, f64)> {
        (0..vars)
            .map(|j| {
                let mut s = zero();
                for k in 0..observations {
                    s = add(s, (m.re[[k, j]], m.im[[k, j]]));
                }
                scale(s, 1.0 / observations as f64)
            })
            .collect()
    };
    let mx = means(x, xv);
    let my = means(y, yv);
    let mut out_re = Matrix::zeros((xv, yv));
    let mut out_im = Matrix::zeros((xv, yv));
    for i in 0..xv {
        let ssx = (0..observations)
            .map(|k| {
                let d = sub((x.re[[k, i]], x.im[[k, i]]), mx[i]);
                d.0 * d.0 + d.1 * d.1
            })
            .sum::<f64>();
        for j in 0..yv {
            let ssy = (0..observations)
                .map(|k| {
                    let d = sub((y.re[[k, j]], y.im[[k, j]]), my[j]);
                    d.0 * d.0 + d.1 * d.1
                })
                .sum::<f64>();
            let mut cross = zero();
            for k in 0..observations {
                let dx = sub((x.re[[k, i]], x.im[[k, i]]), mx[i]);
                let dy = sub((y.re[[k, j]], y.im[[k, j]]), my[j]);
                cross = add(cross, mul(conj(dx), dy));
            }
            let denom = (ssx * ssy).sqrt();
            let v = scale(cross, 1.0 / denom);
            out_re[[i, j]] = v.0;
            out_im[[i, j]] = v.1;
        }
    }
    Ok(CMatrix {
        re: out_re,
        im: out_im,
    })
}

/// Sample quantiles of complex data along `dim` using Hyndman-Fan method `method` (1..=9).
pub fn quantile_method(a: &CMatrix, p: &Matrix, dim: usize, method: u8) -> Result<CMatrix> {
    if a.re.is_empty() {
        return Err(Error::new(
            "quantile: X must be a non-empty numeric vector or matrix",
        ));
    }
    if !(1..=9).contains(&method) {
        return Err(Error::new(
            "quantile: METHOD must be an integer from 1 to 9",
        ));
    }
    if !p.is_empty() && p.nrows() != 1 && p.ncols() != 1 {
        return Err(Error::new("quantile: P must be a numeric vector"));
    }
    if dim == 0 {
        return Err(Error::new("quantile: DIM must be a positive integer"));
    }
    let probs: Vec<f64> = if p.is_empty() {
        vec![0.0, 0.25, 0.5, 0.75, 1.0]
    } else {
        p.t().iter().copied().collect()
    };
    if probs
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(Error::new(
            "quantile: probabilities must be in the range [0, 1]",
        ));
    }
    let (lines, len) = if dim > 2 { (0, 0) } else { line_count(a, dim) };
    if dim > 2 {
        if probs.len() != 1 {
            return Err(Error::new("quantile: N-D results are not supported"));
        }
        let q = |v: &[(f64, f64)]| -> (f64, f64) {
            let mut s = v.to_vec();
            s.sort_by(|&x, &y| cmp_c(x, y));
            sample_complex(&s, probs[0], method)
        };
        let mut re = Matrix::zeros(a.dim());
        let mut im = Matrix::zeros(a.dim());
        for i in 0..a.dim().0 {
            for j in 0..a.dim().1 {
                let (r, m) = q(&[(a.re[[i, j]], a.im[[i, j]])]);
                re[[i, j]] = r;
                im[[i, j]] = m;
            }
        }
        return Ok(CMatrix { re, im });
    }
    let shape = if dim == 1 {
        (probs.len(), lines)
    } else {
        (lines, probs.len())
    };
    let (mut re, mut im) = (Matrix::zeros(shape), Matrix::zeros(shape));
    for l in 0..lines {
        let mut sample: Vec<(f64, f64)> = line(a, dim, l, len)
            .into_iter()
            .filter(|x| !(x.0.is_nan() || x.1.is_nan()))
            .collect();
        sample.sort_by(|&x, &y| cmp_c(x, y));
        let vals: Vec<(f64, f64)> = probs
            .iter()
            .map(|&pr| sample_complex(&sample, pr, method))
            .collect();
        for (k, v) in vals.into_iter().enumerate() {
            if dim == 1 {
                re[[k, l]] = v.0;
                im[[k, l]] = v.1;
            } else {
                re[[l, k]] = v.0;
                im[[l, k]] = v.1;
            }
        }
    }
    Ok(CMatrix { re, im })
}

fn at_sorted(s: &[(f64, f64)], k: f64) -> (f64, f64) {
    if s.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let n = s.len() as f64;
    let idx = k.clamp(1.0, n) as usize - 1;
    s[idx]
}

fn sample_complex(s: &[(f64, f64)], p: f64, method: u8) -> (f64, f64) {
    if s.is_empty() || p.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if !(0.0..=1.0).contains(&p) {
        return (
            if p < 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            0.0,
        );
    }
    let n = s.len() as f64;
    let t = n * p;
    let at = |k: f64| at_sorted(s, k);
    let pos = match method {
        2 if t.fract() == 0.0 => {
            let a = at(t);
            let b = at(t + 1.0);
            if a == b {
                return a;
            }
            return scale(add(a, b), 0.5);
        }
        1 | 2 => return at(t.ceil()),
        3 => return at(t.round_ties_even()),
        4 => t,
        5 => t + 0.5,
        6 => t + p,
        7 => t - p + 1.0,
        8 => t + (p + 1.0) / 3.0,
        _ => t + 0.25 * p + 0.375,
    }
    .clamp(1.0, n);
    let k = pos.floor();
    let f = pos - pos.floor();
    if f == 0.0 {
        at(k)
    } else {
        let (a, b) = (at(k), at(k + 1.0));
        (a.0 * (1.0 - f) + b.0 * f, a.1 * (1.0 - f) + b.1 * f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row;

    #[test]
    fn complex_order_statistics_follow_octave() {
        let z = CMatrix::new(
            crate::col(vec![1.0, 3.0, 2.0]),
            crate::col(vec![1.0, -2.0, 0.5]),
        )
        .unwrap();
        assert_eq!(median(&z, 1).re[[0, 0]], 2.0);
        assert_eq!(median(&z, 1).im[[0, 0]], 0.5);
        let (s, _) = sort(&z, 1, false);
        assert_eq!(s.re, crate::col(vec![1.0, 2.0, 3.0]));
        assert_eq!(s.im, crate::col(vec![1.0, 0.5, -2.0]));
        assert_eq!(range(&z, 1).re[[0, 0]], 2.0);
        assert_eq!(range(&z, 1).im[[0, 0]], -3.0);
    }

    #[test]
    fn complex_var_and_covariance_use_conjugates() {
        let z = CMatrix::new(crate::col(vec![1.0, 0.0]), crate::col(vec![2.0, 3.0])).unwrap();
        let (v, mu) = var_std(&z, None, VarDim::Dim(1), "var", false).unwrap();
        assert!((v[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((mu.re[[0, 0]] - 0.5).abs() < 1e-12);
        assert!((mu.im[[0, 0]] - 2.5).abs() < 1e-12);
        assert!(var_std(&z, Some(&scalar(2.0)), VarDim::Dim(1), "var", false).is_err());
        let m = CMatrix::new(crate::row(vec![1.0, 2.0]), crate::row(vec![2.0, -1.0])).unwrap();
        let m = CMatrix {
            re: m.re.t().to_owned(),
            im: m.im.t().to_owned(),
        };
        let cov = cov(&m, 0).unwrap();
        assert!((cov.re[[0, 0]] - 5.0).abs() < 1e-12);
        assert!(cov.im[[0, 0]] == 0.0);
    }

    #[test]
    fn complex_moments_and_quantiles() {
        let z = CMatrix::new(
            crate::col(vec![1.0, 3.0, 2.0]),
            crate::col(vec![1.0, -2.0, 0.5]),
        )
        .unwrap();
        let skew = skewness(&z, false, None).unwrap();
        assert!((skew.re[[0, 0]] + 0.5416716049288999).abs() < 1e-12);
        assert!((skew.im[[0, 0]] - 0.2056345907600453).abs() < 1e-12);
        let k = kurtosis(&z, false, None).unwrap();
        assert!((k.re[[0, 0]] + 0.7585181179015685).abs() < 1e-12);
        let mom = moment_type(&z, 2.0, "", None).unwrap();
        assert!((mom.re[[0, 0]] + 1.0555555555555556).abs() < 1e-12);
        assert!((mom.im[[0, 0]] + 2.0).abs() < 1e-12);
        let iq = iqr(&z, None).unwrap();
        assert!((iq[[0, 0]] - 2.704163456597992).abs() < 1e-12);
        let q = quantile_method(&z, &row(vec![0.25, 0.5]), 1, 5).unwrap();
        assert!((q.re[[0, 0]] - 1.25).abs() < 1e-12);
        assert!((q.im[[0, 0]] - 0.875).abs() < 1e-12);
        assert_eq!(q.re[[1, 0]], 2.0);
        assert_eq!(q.im[[1, 0]], 0.5);
    }
}
