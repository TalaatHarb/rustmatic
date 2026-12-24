//! Interpolation, piecewise polynomials, quadrature and statistics options.

use crate::complex::CMatrix;
use crate::poly_interp::{self as pi, PiecewisePoly};
use crate::{Error, Matrix, Result, col, decomp, format, row, scalar, special_functions as sf};
use std::f64::consts::{FRAC_PI_2, PI};
use std::ops::Range;

const EPS: f64 = f64::EPSILON;

fn bad(name: &str) -> Error {
    Error::new(format!("Invalid call to {name}"))
}

fn is_vector(m: &Matrix) -> bool {
    m.nrows() == 1 || m.ncols() == 1
}

/// Elements in column-major order.
fn flat(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

/// Name-based dispatcher used by [crate::builtin::call]. Returns `Ok(None)` for names or
/// argument forms this module does not implement.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    match name {
        "quantile" if args.len() == 4 => {
            let dim = match args[2].iter().next() {
                Some(&d) if args[2].len() == 1 && d >= 1.0 && d.fract() == 0.0 && d.is_finite() => d as usize,
                _ => return Err(Error::new("quantile: DIM must be a positive integer")),
            };
            let text = args[3].iter().map(|&m| format::fmt_g(m, 5, false)).collect::<Vec<_>>().join("  ");
            let method = (1..=9u8)
                .find(|&m| args[3].len() == 1 && args[3][[0, 0]] == f64::from(m))
                .ok_or_else(|| Error::new(format!("quantile: Unknown METHOD, '{text}'")))?;
            Ok(Some(vec![quantile_method(&args[0], &args[1], dim, method)?]))
        }
        "interp2" => {
            if !matches!(args.len(), 1 | 2 | 3 | 5) || nargout > 1 {
                return Err(bad(name));
            }
            Ok(Some(vec![interp2(args, "linear", None)?]))
        }
        "conv2" => {
            if !matches!(args.len(), 2 | 3) || nargout > 1 {
                return Err(bad(name));
            }
            Ok(Some(vec![conv2(args, "full")?]))
        }
        "balance" if args.len() == 1 => {
            if nargout > 3 {
                return Err(Error::new("balance: function called with too many outputs"));
            }
            let b = balance(&CMatrix::from_real(args[0].clone()), true, true)?;
            Ok(Some(match nargout {
                0 | 1 => vec![b.balanced.re],
                2 => vec![b.transform(), b.balanced.re],
                _ => vec![b.scale_vector(), b.permutation_vector(), b.balanced.re],
            }))
        }
        "schur" if args.len() == 2 => Err(Error::new("schur: second argument must be a string")),
        "treelayout" => {
            if args.is_empty() {
                return Err(bad(name));
            }
            if args.len() > 2 {
                return Err(Error::new("treelayout: function called with too many inputs"));
            }
            if nargout > 4 {
                return Err(Error::new("treelayout: function called with too many outputs"));
            }
            if args.get(1).is_some_and(|p| !p.iter().copied().eq((1..=args[0].len()).map(|k| k as f64))) {
                return Err(Error::new("treelayout: only the identity PERMUTATION is supported"));
            }
            let (x, y, h, s) = treelayout(&args[0])?;
            Ok(Some(vec![x, y, scalar(h as f64), scalar(s as f64)]))
        }
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------------------------
// Quantiles and modes
// ---------------------------------------------------------------------------------------------

/// Sample quantile of ascending `x` by Hyndman-Fan definition `method` (1 to 9).
///
/// Methods 1-3 pick order statistics (inverse CDF, averaged at jumps, nearest even); methods 4-9
/// interpolate linearly at position `n p`, `n p + 1/2`, `(n+1) p`, `(n-1) p + 1`,
/// `(n + 1/3) p + 1/3` and `(n + 1/4) p + 3/8`, clamped to `[1, n]`.
fn sample_quantile(x: &[f64], p: f64, method: u8) -> f64 {
    if x.is_empty() || p.is_nan() {
        return f64::NAN;
    }
    if !(0.0..=1.0).contains(&p) {
        return if p < 0.0 { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    let n = x.len() as f64;
    let at = |k: f64| x[k.clamp(1.0, n) as usize - 1];
    let t = n * p;
    let pos = match method {
        2 if t.fract() == 0.0 => return if at(t) == at(t + 1.0) { at(t) } else { (at(t) + at(t + 1.0)) / 2.0 },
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
    let (k, f) = (pos.floor(), pos.fract());
    if f == 0.0 { at(k) } else { (1.0 - f) * at(k) + f * at(k + 1.0) }
}

/// Octave `quantile(x, p, dim, method)`: quantiles along `dim` with one of the nine
/// Hyndman-Fan definitions. NaNs are ignored; `p < 0` gives `-Inf` and `p > 1` gives `Inf`.
/// An empty `p` means `[0 .25 .5 .75 1]`.
pub fn quantile_method(x: &Matrix, p: &Matrix, dim: usize, method: u8) -> Result<Matrix> {
    if x.is_empty() {
        return Err(Error::new("quantile: X must be a non-empty numeric vector or matrix"));
    }
    if !p.is_empty() && !is_vector(p) {
        return Err(Error::new("quantile: P must be a numeric vector"));
    }
    let probs = if p.is_empty() { vec![0.0, 0.25, 0.5, 0.75, 1.0] } else { flat(p) };
    let quantiles = |v: Vec<f64>| -> Vec<f64> {
        let mut v: Vec<f64> = v.into_iter().filter(|a| !a.is_nan()).collect();
        v.sort_by(f64::total_cmp);
        probs.iter().map(|&p| sample_quantile(&v, p, method)).collect()
    };
    let slices: Vec<Vec<f64>> = match dim {
        1 => x.columns().into_iter().map(|c| quantiles(c.to_vec())).collect(),
        2 => x.rows().into_iter().map(|r| quantiles(r.to_vec())).collect(),
        _ if probs.len() == 1 => return Ok(x.mapv(|v| quantiles(vec![v])[0])),
        _ => return Err(Error::new("quantile: N-D results are not supported")),
    };
    Ok(if slices.len() == 1 && !p.is_empty() {
        Matrix::from_shape_fn(p.dim(), |(i, j)| slices[0][i + j])
    } else if dim == 1 {
        Matrix::from_shape_fn((probs.len(), slices.len()), |(i, j)| slices[j][i])
    } else {
        Matrix::from_shape_fn((slices.len(), probs.len()), |(i, j)| slices[i][j])
    })
}

/// All values attaining the largest frequency in each slice along `dim` (1 or 2), as sorted
/// columns: the third output of Octave's `mode`. NaNs are distinct from each other. A larger
/// `dim` gives one single-element slice for each element (column-major).
pub fn mode_values(x: &Matrix, dim: usize) -> Vec<Matrix> {
    let slices: Vec<Vec<f64>> = match dim {
        1 => x.columns().into_iter().map(|c| c.to_vec()).collect(),
        2 => x.rows().into_iter().map(|r| r.to_vec()).collect(),
        _ => flat(x).into_iter().map(|v| vec![v]).collect(),
    };
    slices
        .into_iter()
        .map(|mut v| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())));
            let mut runs: Vec<(f64, usize)> = vec![];
            for a in v {
                match runs.last_mut() {
                    // The difference of equal infinities is undefined, so they never form runs.
                    Some((b, n)) if *b == a && a.is_finite() => *n += 1,
                    _ => runs.push((a, 1)),
                }
            }
            let most = runs.iter().map(|r| r.1).max().unwrap_or(0);
            col(runs.into_iter().filter(|r| r.1 == most).map(|r| r.0).collect())
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Two-dimensional interpolation and convolution
// ---------------------------------------------------------------------------------------------

const INTERP2_METHODS: [&str; 5] = ["nearest", "linear", "pchip", "cubic", "spline"];

/// Full name of an `interp2` method given in any case, abbreviated, or with a leading `*`.
fn interp2_method_name(method: &str) -> Result<&'static str> {
    let m = method.strip_prefix('*').unwrap_or(method);
    let lower = m.to_lowercase();
    let mut found = INTERP2_METHODS.iter().filter(|n| !m.is_empty() && n.starts_with(&lower));
    match (found.next(), found.next()) {
        (Some(n), None) => Ok(n),
        _ => Err(Error::new(format!(
            "validatestring: '{m}' does not match any of\n'nearest', 'linear', 'pchip', 'cubic', 'spline'"
        ))),
    }
}

/// Whether `interp2` with this method and grid falls back from cubic to linear interpolation.
pub fn interp2_cubic_fallback(z: &Matrix, method: &str) -> bool {
    interp2_method_name(method) == Ok("cubic") && z.nrows().min(z.ncols()) == 2
}

/// Grid coordinates from a vector or a `meshgrid` matrix.
fn grid(g: &Matrix, z: &Matrix, along_x: bool) -> Result<Vec<f64>> {
    let len = if along_x { z.ncols() } else { z.nrows() };
    let v = if is_vector(g) {
        flat(g)
    } else if g.dim() != z.dim() {
        vec![]
    } else if along_x {
        g.row(0).to_vec()
    } else {
        g.column(0).to_vec()
    };
    if v.len() != len {
        return Err(Error::new("interp2: X and Y size must match the dimensions of Z"));
    }
    if !v.windows(2).all(|w| w[1] > w[0]) && !v.windows(2).all(|w| w[1] < w[0]) {
        return Err(Error::new(format!("interp2: {} must be strictly monotonic", if along_x { "X" } else { "Y" })));
    }
    Ok(v)
}

/// Keys cubic-convolution weights (`a = -1/2`) of `v` on the ascending grid `g`, as pairs of
/// sample index and weight. Samples beyond the ends are replaced by cubic extrapolation of the
/// data, `z(-1) = 3 z(0) - 3 z(1) + z(2)`, folded into the weights.
fn keys_weights(g: &[f64], v: f64) -> Vec<(usize, f64)> {
    let n = g.len();
    let i = g[1..n - 1].partition_point(|&b| b <= v);
    let t = (v - g[i]) / (g[i + 1] - g[i]);
    let (t2, t3) = (t * t, t * t * t);
    let before = (-t3 + 2.0 * t2 - t) / 2.0;
    let after = (t3 - t2) / 2.0;
    let mut out = vec![(i, (3.0 * t3 - 5.0 * t2 + 2.0) / 2.0), (i + 1, (-3.0 * t3 + 4.0 * t2 + t) / 2.0)];
    if i == 0 {
        out.extend([(0, 3.0 * before), (1, -3.0 * before), (2, before)]);
    } else {
        out.push((i - 1, before));
    }
    if i + 2 == n {
        out.extend([(n - 1, 3.0 * after), (n - 2, -3.0 * after), (n - 3, after)]);
    } else {
        out.push((i + 2, after));
    }
    out.retain(|w| w.1 != 0.0);
    out
}

/// Monotone (PCHIP) slopes at the points `x` of the data in each row of `z`.
fn pchip_slopes(x: &[f64], z: &Matrix) -> Result<Matrix> {
    let pp = pi::pchip_pp(&row(x.to_vec()), z)?;
    let (d, last, h) = (pp.dim, pp.pieces() - 1, x[x.len() - 1] - x[x.len() - 2]);
    Ok(Matrix::from_shape_fn(z.dim(), |(i, j)| {
        let c = pp.coefs.row(j.min(last) * d + i);
        if j <= last { c[2] } else { (3.0 * c[0] * h + 2.0 * c[1]) * h + c[2] }
    }))
}

/// Cell of `v` in the ascending grid `g` with the cubic Hermite weights of the values and slopes at
/// its two ends.
fn hermite_weights(g: &[f64], v: f64) -> (usize, [f64; 2], [f64; 2]) {
    let i = g[1..g.len() - 1].partition_point(|&b| b <= v);
    let h = g[i + 1] - g[i];
    let t = (v - g[i]) / h;
    let s = t * t * (3.0 - 2.0 * t);
    (i, [1.0 - s, s], [h * t * (t - 1.0) * (t - 1.0), h * t * t * (t - 1.0)])
}

/// Octave `interp2` with the leading numeric arguments `(Z)`, `(Z, n)`, `(Z, XI, YI)` or
/// `(X, Y, Z, XI, YI)`.
///
/// Methods (abbreviations allowed): `nearest` and `linear` as in [`pi::interp2_method`]; `pchip`
/// is the bicubic Hermite interpolant with monotone slopes along x and y and, as mixed derivative, the
/// mean of the slopes of the slopes in both orders; `cubic` is separable Keys convolution with `a = -1/2` on the position
/// inside each cell; `spline` is the tensor-product not-a-knot spline and needs `meshgrid`-format
/// queries. Queries outside the grid give `extrap`; without it they give NaN, except for `spline`,
/// which extrapolates.
pub fn interp2(args: &[Matrix], method: &str, extrap: Option<f64>) -> Result<Matrix> {
    let mut method = interp2_method_name(method)?;
    let (xy, z, rest) = match args.len() {
        1..=3 => (None, &args[0], &args[1..]),
        5 => (Some((&args[0], &args[1])), &args[2], &args[3..]),
        _ => return Err(bad("interp2")),
    };
    let (nr, nc) = z.dim();
    if nr < 2 || nc < 2 {
        return Err(Error::new("interp2: Z must be a 2-D matrix"));
    }
    let index = |n: usize| (1..=n).map(|k| k as f64).collect::<Vec<_>>();
    let (mut x, mut y) = match xy {
        Some((x, y)) => (grid(x, z, true)?, grid(y, z, false)?),
        None => (index(nc), index(nr)),
    };
    let (xi, yi) = if let [xi, yi] = rest {
        (xi.clone(), yi.clone())
    } else {
        let n = match rest.first() {
            None => 1,
            Some(m) if m.len() == 1 && (0.0..30.0).contains(&m[[0, 0]]) && m[[0, 0]].fract() == 0.0 => m[[0, 0]] as u32,
            Some(_) => return Err(Error::new("interp2: N must be an integer >= 0")),
        };
        let refine = |m: usize| (0..=(m - 1) << n).map(|k| 1.0 + k as f64 / f64::from(1u32 << n)).collect::<Vec<_>>();
        (row(refine(nc)), col(refine(nr)))
    };
    let mut zz = z.clone();
    if x[0] > x[nc - 1] {
        x.reverse();
        zz.invert_axis(ndarray::Axis(1));
    }
    if y[0] > y[nr - 1] {
        y.reverse();
        zz.invert_axis(ndarray::Axis(0));
    }
    let crossed = (xi.nrows() == 1 && yi.ncols() == 1) || (xi.ncols() == 1 && yi.nrows() == 1);
    let (qx, qy) = if crossed {
        let (a, b) = (flat(&xi), flat(&yi));
        let dim = (b.len(), a.len());
        (Matrix::from_shape_fn(dim, |(_, j)| a[j]), Matrix::from_shape_fn(dim, |(i, _)| b[i]))
    } else if xi.dim() == yi.dim() {
        (xi, yi)
    } else {
        return Err(Error::new("interp2: XI and YI must be matrices of equal size"));
    };
    if qx.is_empty() {
        return Ok(Matrix::zeros(qx.dim()));
    }
    if method == "cubic" && nr.min(nc) < 3 {
        method = "linear";
    }
    let outside = |a: f64, b: f64| !(a >= x[0] && a <= x[nc - 1] && b >= y[0] && b <= y[nr - 1]);
    let fill = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { extrap.unwrap_or(f64::NAN) };
    match method {
        "cubic" => Ok(Matrix::from_shape_fn(qx.dim(), |k| {
            let (a, b) = (qx[k], qy[k]);
            if outside(a, b) {
                return fill(a, b);
            }
            let wx = keys_weights(&x, a);
            let along_x = |i: usize| wx.iter().map(|&(j, w)| w * zz[[i, j]]).sum::<f64>();
            keys_weights(&y, b).iter().map(|&(i, w)| w * along_x(i)).sum()
        })),
        "spline" => {
            let uniform = qx.rows().into_iter().all(|r| r == qx.row(0)) && qy.columns().into_iter().all(|c| c == qy.column(0));
            if !uniform {
                return Err(Error::new("interp2: XI, YI must have uniform spacing ('meshgrid' format)"));
            }
            let along_x = pi::ppval(&pi::spline_pp(&row(x.clone()), &zz)?, &row(qx.row(0).to_vec()));
            let across = pi::spline_pp(&row(y.clone()), &along_x.t().to_owned())?;
            let out = pi::ppval(&across, &row(qy.column(0).to_vec())).t().to_owned();
            Ok(match extrap {
                Some(_) => Matrix::from_shape_fn(qx.dim(), |k| if outside(qx[k], qy[k]) { fill(qx[k], qy[k]) } else { out[k] }),
                None => out,
            })
        }
        "pchip" => {
            let dx = pchip_slopes(&x, &zz)?;
            let dy = pchip_slopes(&y, &zz.t().to_owned())?.t().to_owned();
            let twist = (pchip_slopes(&y, &dx.t().to_owned())?.t().to_owned() + pchip_slopes(&x, &dy)?) / 2.0;
            Ok(Matrix::from_shape_fn(qx.dim(), |k| {
                let (a, b) = (qx[k], qy[k]);
                if outside(a, b) {
                    return fill(a, b);
                }
                let (j, h, dh) = hermite_weights(&x, a);
                let (i, g, dg) = hermite_weights(&y, b);
                (0..4)
                    .map(|n| {
                        let (r, c) = (n / 2, n % 2);
                        let at = [i + r, j + c];
                        g[r] * (h[c] * zz[at] + dh[c] * dx[at]) + dg[r] * (h[c] * dy[at] + dh[c] * twist[at])
                    })
                    .sum()
            }))
        }
        _ => pi::interp2_method(&row(x), &col(y), &zz, &qx, &qy, method, extrap),
    }
}

/// Octave `conv2(A, B, shape)` and the separable `conv2(v1, v2, M, shape)`, with the shape
/// `"full"`, `"same"` (central part, the size of the data) or `"valid"` (no zero padding).
pub fn conv2(args: &[Matrix], shape: &str) -> Result<Matrix> {
    if !["full", "same", "valid"].contains(&shape) {
        return Err(Error::new("conv2: SHAPE type not valid"));
    }
    match args {
        [a, b] if (a.is_empty() || b.is_empty()) && shape != "valid" => Ok(Matrix::zeros((0, 0))),
        [a, b] => pi::conv2_shape(a, b, shape),
        [v1, v2, _] if !is_vector(v1) || !is_vector(v2) => {
            Err(Error::new("conv2: arguments must be vectors for separable option"))
        }
        [v1, v2, m] => pi::conv2_separable(v1, v2, m, shape),
        _ => Err(bad("conv2")),
    }
}

// ---------------------------------------------------------------------------------------------
// Piecewise polynomials
// ---------------------------------------------------------------------------------------------

/// Octave `ppjumps(pp)`: the jumps `p_{i+1}(b_i) - p_i(b_i)` at the interior breaks as a
/// `dim x (pieces - 1)` matrix.
pub fn ppjumps(pp: &PiecewisePoly) -> Matrix {
    Matrix::from_shape_fn((pp.dim, pp.pieces().saturating_sub(1)), |(k, i)| {
        let h = pp.breaks[i + 1] - pp.breaks[i];
        let left = (0..pp.order).fold(0.0, |s, j| s * h + pp.coefs[[i * pp.dim + k, j]]);
        pp.coefs[[(i + 1) * pp.dim + k, pp.order - 1]] - left
    })
}

/// Breaks for `pieces` spline intervals holding about equally many of the points `x`: linear
/// interpolation of the sorted points at `pieces + 1` equally spaced ranks.
pub fn splinefit_breaks(x: &[f64], pieces: usize) -> Vec<f64> {
    let mut x = x.to_vec();
    x.sort_by(f64::total_cmp);
    let last = x.len() - 1;
    let fraction = |k: usize| k as f64 / pieces as f64;
    if x[0] == x[last] {
        return (0..=pieces).map(|k| x[0] + fraction(k)).collect();
    }
    let mut b: Vec<f64> = (0..=pieces)
        .map(|k| {
            let r = last as f64 * fraction(k);
            let i = (r as usize).min(last - 1);
            x[i] + (r - i as f64) * (x[i + 1] - x[i])
        })
        .collect();
    b.dedup();
    b
}

/// Least-squares spline of polynomial degree `degree` through the points `(x, y(k, :))`, one
/// spline for each row `k` of `y`.
///
/// The spline is `sum_j c_j B_j(x)` in the B-spline basis of the breaks (extended periodically)
/// and `c` is the minimum-norm solution of `min ||B c - y'||`. With `periodic` the first and
/// last coefficients are shared, so the ends join smoothly. Points outside the breaks use the
/// end polynomials.
pub fn splinefit(x: &[f64], y: &Matrix, breaks: &[f64], degree: usize, periodic: bool) -> Result<PiecewisePoly> {
    let (pieces, k) = (breaks.len() - 1, degree + 1);
    let width = breaks[pieces] - breaks[0];
    let knot = |i: isize| {
        let p = pieces as isize;
        breaks[i.rem_euclid(p) as usize] + i.div_euclid(p) as f64 * width
    };
    // basis[i][r] holds the ascending coefficients in x - breaks[i] of the B-spline that starts at
    // knot i - degree + r, restricted to piece i.
    let basis: Vec<Vec<Vec<f64>>> = (0..pieces)
        .map(|i| {
            let mut b = vec![vec![1.0]];
            for m in 1..k {
                let mut next = vec![vec![0.0; m + 1]; m + 1];
                for (r, p) in b.iter().enumerate() {
                    let start = (i + 1 + r) as isize - m as isize;
                    let (lo, hi) = (knot(start), knot(start + m as isize));
                    for (e, &c) in p.iter().enumerate() {
                        let c = c / (hi - lo);
                        next[r + 1][e] += c * (breaks[i] - lo);
                        next[r + 1][e + 1] += c;
                        next[r][e] += c * (hi - breaks[i]);
                        next[r][e + 1] -= c;
                    }
                }
                b = next;
            }
            b
        })
        .collect();
    let columns = if periodic { pieces } else { pieces + degree };
    let mut a = Matrix::zeros((x.len(), columns));
    for (row, &xv) in x.iter().enumerate() {
        let i = breaks[1..pieces].partition_point(|&b| b <= xv);
        let t = xv - breaks[i];
        for (r, p) in basis[i].iter().enumerate() {
            a[[row, (i + r) % columns]] += p.iter().rev().fold(0.0, |s, c| s * t + c);
        }
    }
    let c = decomp::pinv(&CMatrix::from_real(a), None)?.re.dot(&y.t());
    let d = y.nrows();
    let coefs = Matrix::from_shape_fn((pieces * d, k), |(row, j)| {
        let (i, s) = (row / d, row % d);
        (0..k).map(|r| c[[(i + r) % columns, s]] * basis[i][r][degree - j]).sum()
    });
    pi::mkpp(breaks, &coefs, d)
}

/// `%.5g` keeping the sign of zero.
fn short(x: f64) -> String {
    if x == 0.0 && x.is_sign_negative() { "-0".into() } else { format::fmt_g(x, 5, false) }
}

/// Octave `polyout`: the polynomial with descending coefficients `c` as text such as
/// `1*s^2 - 2*s^1 + 3`, with five significant digits.
pub fn polyout(c: &CMatrix, var: &str) -> Result<String> {
    if !is_vector(&c.re) || c.re.is_empty() {
        return Err(Error::new("polyout: first argument must be a vector"));
    }
    let coefficient = |re: f64, im: f64| {
        if im == 0.0 {
            return short(re);
        }
        let imag = short(im);
        let body = format!("{}{}{imag}i", short(re), if imag.starts_with('-') { "" } else { "+" });
        if re == 0.0 { body } else { format!("({body})") }
    };
    let n = c.re.len();
    let mut out = String::new();
    for (k, (&re, &im)) in c.re.iter().zip(&c.im).enumerate() {
        out += &match (k, re < 0.0) {
            (0, _) => coefficient(re, im),
            (_, true) => format!(" - {}", coefficient(-re, -im)),
            (_, false) => format!(" + {}", coefficient(re, im)),
        };
        if k + 1 < n {
            out += &format!("*{var}^{}", n - 1 - k);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Adaptive Clenshaw-Curtis quadrature
// ---------------------------------------------------------------------------------------------

/// Result of [`quadcc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadccResult {
    /// The integral.
    pub value: f64,
    /// Estimated absolute error.
    pub err: f64,
    /// Number of integrand evaluations.
    pub evaluations: usize,
    /// Whether the integral was found to diverge.
    pub divergent: bool,
}

const CC_N: usize = 32;

/// Chebyshev nodes and transforms for the nested rules with 33 and 17 points.
struct ClenshawCurtis {
    /// Ascending nodes `-cos(i pi / 32)`.
    nodes: Vec<f64>,
    /// `integral_{-1}^{1} T_j = 2 / (1 - j^2)` for even `j`.
    moments: Vec<f64>,
}

impl ClenshawCurtis {
    fn new() -> Self {
        ClenshawCurtis {
            nodes: (0..=CC_N).map(|i| ((i as f64 - CC_N as f64 / 2.0) * PI / CC_N as f64).sin()).collect(),
            moments: (0..=CC_N).map(|j| if j % 2 == 0 { 2.0 / (1.0 - (j * j) as f64) } else { 0.0 }).collect(),
        }
    }

    /// Chebyshev coefficients of the interpolant through every `step`-th sample.
    fn coefficients(&self, f: &[f64], step: usize) -> Vec<f64> {
        let n = CC_N / step;
        let half = |i: usize| if i == 0 || i == n { 0.5 } else { 1.0 };
        // cos(m pi / n) from the node table.
        let cosine = |m: usize| {
            let m = m % (2 * n);
            self.nodes[(if m > n { m - n } else { n - m }) * step]
        };
        (0..=n)
            .map(|j| {
                let sum: f64 = (0..=n).map(|i| half(i) * f[i * step] * cosine(j * (n - i))).sum();
                2.0 / n as f64 * half(j) * sum
            })
            .collect()
    }

    /// Replaces samples that are not finite by the interpolant through the others (barycentric
    /// formula with the weights of the remaining nodes), or by the nearest finite sample if there are
    /// many, because the interpolant is then an unstable extrapolation.
    fn fill(&self, f: &mut [f64]) {
        let (valid, invalid): (Vec<usize>, Vec<usize>) = (0..=CC_N).partition(|&i| f[i].is_finite());
        if invalid.len() > 2 {
            let known = f.to_vec();
            for &m in &invalid {
                f[m] = valid.iter().min_by_key(|i| i.abs_diff(m)).map_or(0.0, |&i| known[i]);
            }
            return;
        }
        let weights: Vec<f64> = valid
            .iter()
            .map(|&i| {
                let w = if i == 0 || i == CC_N { 0.5 } else { 1.0 } * if i % 2 == 0 { 1.0 } else { -1.0 };
                invalid.iter().fold(w, |w, &m| w * (self.nodes[i] - self.nodes[m]))
            })
            .collect();
        for &m in &invalid {
            let (num, den) = valid.iter().zip(&weights).fold((0.0, 0.0), |(n, d), (&i, w)| {
                let q = w / (self.nodes[m] - self.nodes[i]);
                (n + q * f[i], d + q)
            });
            f[m] = num / den;
        }
    }
}

struct Panel {
    a: f64,
    b: f64,
    value: f64,
    err: f64,
    /// Successive bisections in which the integral grew / did not shrink.
    growing: u32,
    steady: u32,
}

/// Octave `quadcc(f, a, b, [abs_tol rel_tol], sing)`: adaptive Clenshaw-Curtis quadrature.
///
/// Every panel is integrated from its 33-point Chebyshev interpolant, with the error estimate
/// `h ||c33 - c17||_2` from the coefficients of the nested 17-point rule; the panel with the largest
/// error is bisected until the total is at most `max(abs_tol, rel_tol |Q|)`. Samples that are not
/// finite are dropped from the interpolant. Infinite limits use `x = tan(pi u / 2)`. The integral is
/// divergent (`Inf` or `-Inf`) when it keeps growing in ever smaller panels.
pub fn quadcc(
    mut f: impl FnMut(&[f64]) -> Result<Vec<f64>>,
    a: f64,
    b: f64,
    tol: (f64, f64),
    sing: &[f64],
) -> Result<QuadccResult> {
    if a.is_nan() || b.is_nan() {
        return Ok(QuadccResult { value: f64::NAN, err: f64::NAN, evaluations: 0, divergent: false });
    }
    let rule = ClenshawCurtis::new();
    let infinite = a.is_infinite() || b.is_infinite();
    let to_u = |x: f64| match (infinite, x.is_infinite()) {
        (false, _) => x,
        (true, true) => x.signum(),
        (true, false) => x.atan() / FRAC_PI_2,
    };
    let (sign, lo, hi) = if a > b { (-1.0, b, a) } else { (1.0, a, b) };
    let mut edges: Vec<f64> = sing.iter().copied().filter(|s| *s > lo && *s < hi).collect();
    edges.extend([lo, hi]);
    edges.sort_by(f64::total_cmp);
    let edges: Vec<f64> = edges.into_iter().map(to_u).collect();
    let evaluations = std::cell::Cell::new(0);
    let mut panel = |a: f64, b: f64| -> Result<Panel> {
        let (mid, h) = (0.5 * (a + b), 0.5 * (b - a));
        let mut x: Vec<f64> = rule.nodes.iter().map(|t| mid + h * t).collect();
        (x[0], x[CC_N]) = (a, b);
        if infinite {
            x.iter_mut().for_each(|u| *u = (FRAC_PI_2 * *u).tan());
        }
        let mut y = f(&x)?;
        evaluations.set(evaluations.get() + y.len());
        if infinite {
            for (y, x) in y.iter_mut().zip(&x) {
                *y *= FRAC_PI_2 * (1.0 + x * x);
            }
        }
        rule.fill(&mut y);
        let (fine, coarse) = (rule.coefficients(&y, 1), rule.coefficients(&y, 2));
        let value = h * fine.iter().zip(&rule.moments).map(|(c, m)| c * m).sum::<f64>();
        let diff = fine.iter().enumerate().map(|(j, c)| (c - coarse.get(j).unwrap_or(&0.0)).powi(2)).sum::<f64>().sqrt();
        Ok(Panel { a, b, value, err: h * diff, growing: 0, steady: 0 })
    };
    let mut open = edges.windows(2).map(|w| panel(w[0], w[1])).collect::<Result<Vec<_>>>()?;
    let (mut done, mut done_err) = (0.0, 0.0);
    loop {
        let value = done + open.iter().map(|p| p.value).sum::<f64>();
        let err = done_err + open.iter().map(|p| p.err).sum::<f64>();
        let worst = (0..open.len()).max_by(|&i, &j| open[i].err.total_cmp(&open[j].err));
        let result = |value: f64, err: f64, divergent: bool| QuadccResult {
            value: sign * value,
            err: sign * err,
            evaluations: evaluations.get(),
            divergent,
        };
        let worst = match worst {
            Some(w) if err > tol.0.max(tol.1 * value.abs()) && open.len() < 20_000 => w,
            _ => return Ok(result(value, err, false)),
        };
        let p = open.swap_remove(worst);
        let mid = 0.5 * (p.a + p.b);
        let resolved = p.err <= 4.0 * EPS * p.value.abs() || p.b - p.a < 4.0 * EPS * p.a.abs().max(p.b.abs());
        if resolved || mid <= p.a || mid >= p.b {
            done += p.value;
            done_err += p.err;
            continue;
        }
        for (a, b) in [(p.a, mid), (mid, p.b)] {
            let mut q = panel(a, b)?;
            let ratio = q.value / p.value;
            q.growing = if ratio > 1.01 { p.growing + 1 } else { 0 };
            q.steady = if ratio > 1.0 - 1e-9 { p.steady + 1 } else { 0 };
            if q.growing > 20 || q.steady > 60 {
                return Ok(result(q.value.signum() * f64::INFINITY, q.err, true));
            }
            open.push(q);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Special functions
// ---------------------------------------------------------------------------------------------

/// Scaled lower tail `P(a, x) Gamma(a+1) e^x / x^a = sum_n x^n / ((a+1)...(a+n))`.
fn gammainc_scaled_lower(x: f64, a: f64) -> f64 {
    if x.is_nan() || a.is_nan() || (x.is_infinite() && (x < 0.0 || a.is_infinite())) {
        return f64::NAN;
    }
    if x.is_infinite() {
        return x;
    }
    if a == 0.0 {
        return x.exp();
    }
    let (mut term, mut sum, mut n) = (1.0f64, 1.0f64, 0.0);
    while term.abs() > 0.1 * EPS * sum.abs() && sum.is_finite() {
        n += 1.0;
        term *= x / (a + n);
        sum += term;
    }
    sum
}

/// Scaled upper tail `Q(a, x) Gamma(a+1) e^x / x^a`.
fn gammainc_scaled_upper(x: f64, a: f64) -> Result<f64> {
    if x.is_nan() || a.is_nan() {
        return Ok(f64::NAN);
    }
    if a == 0.0 || (x.is_infinite() && a.is_finite()) {
        return Ok(0.0);
    }
    if a.is_infinite() || x == 0.0 {
        return Ok(f64::INFINITY);
    }
    if x < a + 1.0 {
        let tail = |upper| sf::gammainc_tail(&scalar(x), &scalar(a), upper).map(|m| m[[0, 0]]);
        return Ok(gammainc_scaled_lower(x, a) * tail(true)? / tail(false)?);
    }
    // Lentz evaluation of Gamma(a, x) e^x x^-a = 1/(x+1-a- 1(1-a)/(x+3-a- ...)).
    let nonzero = |v: f64| if v.abs() < 1e-300 { 1e-300 } else { v };
    let mut b = x + 1.0 - a;
    let mut c = 1e300;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..10_000_000u32 {
        let i = f64::from(i);
        let an = -i * (i - a);
        b += 2.0;
        d = 1.0 / nonzero(an * d + b);
        c = nonzero(b + an / c);
        h *= d * c;
        if (d * c - 1.0).abs() < EPS {
            break;
        }
    }
    Ok(a * h)
}

/// Octave `gammainc(x, a, tail)` for `"lower"`, `"upper"`, `"scaledlower"` and `"scaledupper"`
/// (any case). The scaled tails are multiplied by `Gamma(a+1) e^x / x^a` without overflow.
pub fn gammainc(x: &Matrix, a: &Matrix, tail: &str) -> Result<Matrix> {
    let tail = tail.to_lowercase();
    let upper = match tail.as_str() {
        "lower" | "upper" => return sf::gammainc_tail(x, a, tail == "upper"),
        "scaledlower" => false,
        "scaledupper" => true,
        _ => return Err(Error::new("gammainc: invalid value for TAIL")),
    };
    let dim = if x.len() == 1 { a.dim() } else { x.dim() };
    if a.len() != 1 && a.dim() != dim {
        return Err(Error::new("gammainc: X and A must be of common size or scalars"));
    }
    let at = |m: &Matrix, k: (usize, usize)| if m.len() == 1 { m[[0, 0]] } else { m[k] };
    let mut out = Matrix::zeros(dim);
    for (k, o) in out.indexed_iter_mut() {
        let (x, a) = (at(x, k), at(a, k));
        if a < 0.0 {
            return Err(Error::new("gammainc: A must be non-negative"));
        }
        if upper && x < 0.0 {
            return Err(Error::new("gammainc: X must be real and non-negative"));
        }
        *o = if upper { gammainc_scaled_upper(x, a)? } else { gammainc_scaled_lower(x, a) };
    }
    Ok(out)
}

/// Exponential integral `E1(z)` with the branch cut on the negative real axis, where the value is
/// `-Ei(-x) - i pi`.
///
/// Uses `-gamma - ln z - sum_k (-z)^k / (k k!)` near the origin and the negative real axis and
/// the continued fraction `e^-z / (z+1- 1/(z+3- 4/(z+5- ...)))` elsewhere.
fn expint1(z: Cpx) -> Cpx {
    if z.im == 0.0 && z.re != f64::INFINITY && (z.re >= 0.0 || z.re.is_nan()) {
        return Cpx::new(sf::expint_scalar(z.re).unwrap_or(f64::NAN), 0.0);
    }
    if z.im == 0.0 && z.re == f64::NEG_INFINITY {
        return Cpx::new(f64::NEG_INFINITY, -PI);
    }
    if z.re == f64::INFINITY && z.im.is_finite() {
        return ZERO;
    }
    if !z.re.is_finite() || !z.im.is_finite() {
        return Cpx::new(f64::NAN, f64::NAN);
    }
    let r = z.abs();
    if r <= 2.0 || (z.re < 0.0 && r + z.re < 3.0) {
        let (mut term, mut sum, mut k) = (ONE, ZERO, 0.0);
        loop {
            k += 1.0;
            term = term * -z * (1.0 / k);
            sum = sum + term * (1.0 / k);
            if !term.abs().is_finite() || (k > r && term.abs() / k <= 0.1 * EPS * sum.abs()) {
                break;
            }
        }
        let imag = if z.im == 0.0 { -PI } else { -z.im.atan2(z.re) - sum.im };
        return Cpx::new(-0.577_215_664_901_532_9 - r.ln() - sum.re, imag);
    }
    let mut b = z + ONE;
    let mut c = Cpx::new(1e300, 0.0);
    let mut d = ONE / b;
    let mut h = d;
    for i in 1..100_000u32 {
        let an = -f64::from(i) * f64::from(i);
        b = b + Cpx::new(2.0, 0.0);
        d = ONE / (d * an + b);
        c = b + ONE / c * an;
        let delta = c * d;
        h = h * delta;
        if (delta - ONE).abs() < EPS {
            break;
        }
    }
    let e = (-z.re).exp();
    h * Cpx::new(e * z.im.cos(), -e * z.im.sin())
}

/// Octave `expint(z)`: the exponential integral `E1(z) = integral_z^inf e^-t / t dt`, elementwise
/// for real (negative arguments give complex values) or complex `z`.
pub fn expint(z: &CMatrix) -> CMatrix {
    let mut out = z.clone();
    ndarray::Zip::from(&mut out.re).and(&mut out.im).for_each(|re, im| {
        let v = expint1(Cpx::new(*re, *im));
        (*re, *im) = (v.re, v.im);
    });
    out
}

// ---------------------------------------------------------------------------------------------
// Complex scalars
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
struct Cpx {
    re: f64,
    im: f64,
}

const ZERO: Cpx = Cpx::new(0.0, 0.0);
const ONE: Cpx = Cpx::new(1.0, 0.0);

impl Cpx {
    const fn new(re: f64, im: f64) -> Self {
        Cpx { re, im }
    }
    fn conj(self) -> Self {
        Cpx::new(self.re, -self.im)
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn abs1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
    fn sqrt(self) -> Self {
        let r = self.abs();
        if r == 0.0 {
            return self;
        }
        let t = ((r + self.re.abs()) / 2.0).sqrt();
        if self.re >= 0.0 {
            Cpx::new(t, self.im / (2.0 * t))
        } else {
            Cpx::new(self.im.abs() / (2.0 * t), t.copysign(self.im))
        }
    }
}

impl std::ops::Add for Cpx {
    type Output = Cpx;
    fn add(self, o: Cpx) -> Cpx {
        Cpx::new(self.re + o.re, self.im + o.im)
    }
}
impl std::ops::Sub for Cpx {
    type Output = Cpx;
    fn sub(self, o: Cpx) -> Cpx {
        Cpx::new(self.re - o.re, self.im - o.im)
    }
}
impl std::ops::Neg for Cpx {
    type Output = Cpx;
    fn neg(self) -> Cpx {
        Cpx::new(-self.re, -self.im)
    }
}
impl std::ops::Mul for Cpx {
    type Output = Cpx;
    fn mul(self, o: Cpx) -> Cpx {
        Cpx::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}
impl std::ops::Mul<f64> for Cpx {
    type Output = Cpx;
    fn mul(self, s: f64) -> Cpx {
        Cpx::new(self.re * s, self.im * s)
    }
}
impl std::ops::Div for Cpx {
    type Output = Cpx;
    fn div(self, o: Cpx) -> Cpx {
        if o.re.abs() >= o.im.abs() {
            let r = o.im / o.re;
            let d = o.re + o.im * r;
            Cpx::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = o.re / o.im;
            let d = o.re * r + o.im;
            Cpx::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }
}

type CArray = ndarray::Array2<Cpx>;

// ---------------------------------------------------------------------------------------------
// Matrix balancing and the complex Schur form
// ---------------------------------------------------------------------------------------------

fn square(name: &str, a: &CMatrix) -> Result<usize> {
    if a.re.nrows() != a.re.ncols() {
        return Err(Error::new(format!("{name}: A must be a square matrix")));
    }
    if a.re.iter().chain(&a.im).any(|v| !v.is_finite()) {
        return Err(Error::new(format!("{name}: argument must not contain NaN or Inf values")));
    }
    Ok(a.re.nrows())
}

/// A balanced matrix `balanced = DD \ A * DD` with `DD = eye(n)(:, permutation) * diag(scale)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Balanced {
    /// The balanced matrix.
    pub balanced: CMatrix,
    /// Power-of-two scale factors in the permuted order.
    pub scale: Vec<f64>,
    /// 0-based permutation: row and column `k` of the result come from `permutation[k]` of `A`.
    pub permutation: Vec<usize>,
    /// Range of rows and columns not isolated by the permutation.
    active: Range<usize>,
}

impl Balanced {
    /// The transformation matrix `DD`.
    pub fn transform(&self) -> Matrix {
        let n = self.scale.len();
        let mut d = Matrix::zeros((n, n));
        for (k, (&p, &s)) in self.permutation.iter().zip(&self.scale).enumerate() {
            d[[p, k]] = s;
        }
        d
    }

    /// The scale factors as a column.
    pub fn scale_vector(&self) -> Matrix {
        col(self.scale.clone())
    }

    /// The 1-based permutation as a column.
    pub fn permutation_vector(&self) -> Matrix {
        col(self.permutation.iter().map(|&p| (p + 1) as f64).collect())
    }
}

/// Swaps rows and columns `i` and `j` of both parts.
fn swap_both(m: &mut CMatrix, i: usize, j: usize) {
    for part in [&mut m.re, &mut m.im] {
        for k in 0..part.nrows() {
            part.swap((i, k), (j, k));
        }
        for k in 0..part.nrows() {
            part.swap((k, i), (k, j));
        }
    }
}

/// Balances a square matrix. `permute` moves rows and columns that isolate eigenvalues to the ends;
/// `scale` applies power-of-two factors until the 2-norms of matching rows and columns of the
/// remaining block are close, accepting a step only if it reduces their sum by at least 5%.
pub fn balance(a: &CMatrix, permute: bool, scale: bool) -> Result<Balanced> {
    let n = square("balance", a)?;
    let mut m = a.clone();
    let mut permutation: Vec<usize> = (0..n).collect();
    let (mut lo, mut hi) = (0, n);
    if permute {
        let zero = |m: &CMatrix, i: usize, j: usize| m.re[[i, j]] == 0.0 && m.im[[i, j]] == 0.0;
        while let Some(j) = (0..hi).rev().find(|&j| (0..hi).all(|i| i == j || zero(&m, j, i))) {
            hi -= 1;
            swap_both(&mut m, j, hi);
            permutation.swap(j, hi);
        }
        while let Some(j) = (lo..hi).find(|&j| (lo..hi).all(|i| i == j || zero(&m, i, j))) {
            swap_both(&mut m, j, lo);
            permutation.swap(j, lo);
            lo += 1;
        }
    }
    let mut d = vec![1.0; n];
    let mut again = scale;
    while again {
        again = false;
        for i in lo..hi {
            let norm = |at: &dyn Fn(usize) -> [usize; 2]| {
                (lo..hi).fold(0.0f64, |s, k| s.hypot(m.re[at(k)].hypot(m.im[at(k)])))
            };
            let (mut c, mut r) = (norm(&|k| [k, i]), norm(&|k| [i, k]));
            if c == 0.0 || r == 0.0 {
                continue;
            }
            let (before, mut f) = (c + r, 1.0);
            while c < r / 2.0 {
                (f, c, r) = (f * 2.0, c * 2.0, r / 2.0);
            }
            while c / 2.0 >= r {
                (f, c, r) = (f / 2.0, c / 2.0, r * 2.0);
            }
            if c + r >= 0.95 * before || !(1e-280..1e280).contains(&(d[i] * f)) {
                continue;
            }
            again = true;
            d[i] *= f;
            for part in [&mut m.re, &mut m.im] {
                part.row_mut(i).mapv_inplace(|v| v / f);
                part.column_mut(i).mapv_inplace(|v| v * f);
            }
        }
    }
    Ok(Balanced { balanced: m, scale: d, permutation, active: lo..hi })
}

/// Householder reflector `H = I - tau v v'` with `v[0] = 1` and `H' x = [beta 0 ...]'`, `beta`
/// real. Overwrites `x` with `v` and returns `(beta, tau)`.
fn reflector(x: &mut [Cpx]) -> (Cpx, Cpx) {
    let alpha = x[0];
    let tail = x[1..].iter().fold(0.0f64, |s, z| s.hypot(z.abs()));
    x[0] = ONE;
    if tail == 0.0 && alpha.im == 0.0 {
        return (alpha, ZERO);
    }
    let beta = -alpha.abs().hypot(tail).copysign(alpha.re);
    let scale = ONE / (alpha - Cpx::new(beta, 0.0));
    x[1..].iter_mut().for_each(|z| *z = *z * scale);
    (Cpx::new(beta, 0.0), Cpx::new((beta - alpha.re) / beta, -alpha.im / beta))
}

/// Applies `(I - tau v v')'` from the left to rows `r..` of the columns `cols`.
fn reflect_left(a: &mut CArray, v: &[Cpx], tau: Cpx, r: usize, cols: Range<usize>) {
    for j in cols {
        let sum = v.iter().enumerate().fold(ZERO, |s, (k, z)| s + z.conj() * a[[r + k, j]]) * tau.conj();
        for (k, &z) in v.iter().enumerate() {
            a[[r + k, j]] = a[[r + k, j]] - sum * z;
        }
    }
}

/// Applies `I - tau v v'` from the right to columns `c..` of the rows `rows`.
fn reflect_right(a: &mut CArray, v: &[Cpx], tau: Cpx, c: usize, rows: Range<usize>) {
    for i in rows {
        let sum = v.iter().enumerate().fold(ZERO, |s, (k, &z)| s + a[[i, c + k]] * z) * tau;
        for (k, z) in v.iter().enumerate() {
            a[[i, c + k]] = a[[i, c + k]] - sum * z.conj();
        }
    }
}

/// Whether the subdiagonal entry `h(l, l-1)` is negligible (Ahues-Tisseur criterion).
fn negligible(h: &CArray, l: usize) -> bool {
    let sub = h[[l, l - 1]].abs1();
    if sub <= f64::MIN_POSITIVE * h.nrows() as f64 {
        return true;
    }
    let (above, here) = (h[[l - 1, l - 1]], h[[l, l]]);
    if sub > EPS * (above.abs1() + here.abs1()) {
        return false;
    }
    let sup = h[[l - 1, l]].abs1();
    let diff = (above - here).abs1();
    let (big, small) = (here.abs1().max(diff), here.abs1().min(diff));
    let s = big + sub.max(sup);
    sub.min(sup) * (sub.max(sup) / s) <= (EPS * (small * (big / s))).max(f64::MIN_POSITIVE)
}

/// The eigenvalue of the trailing 2x2 block at `i` closer to `h(i, i)`.
fn wilkinson_shift(h: &CArray, i: usize) -> Cpx {
    let t = h[[i, i]];
    let w = h[[i - 1, i]].sqrt() * h[[i, i - 1]].sqrt();
    if w.abs1() == 0.0 {
        return t;
    }
    let x = (h[[i - 1, i - 1]] - t) * 0.5;
    let s = w.abs1().max(x.abs1());
    let (xs, ws) = (x * (1.0 / s), w * (1.0 / s));
    let y = (xs * xs + ws * ws).sqrt() * s;
    let y = if x.re * y.re + x.im * y.im < 0.0 { -y } else { y };
    t - w * (w / (x + y))
}

/// Complex Schur decomposition `A = U S U'` with unitary `U` and upper triangular `S`.
///
/// Eigenvalues are isolated by permutation, the rest is reduced to Hessenberg form by Householder
/// reflections and then deflated by implicit single-shift QR steps with Wilkinson shifts. All
/// subdiagonal entries are kept real.
pub fn schur_complex(a: &CMatrix) -> Result<(CMatrix, CMatrix)> {
    let n = square("schur", a)?;
    let b = balance(a, true, false)?;
    let mut h = CArray::from_shape_fn((n, n), |k| Cpx::new(b.balanced.re[k], b.balanced.im[k]));
    let mut u = CArray::from_shape_fn((n, n), |(i, k)| if b.permutation[k] == i { ONE } else { ZERO });
    let Range { start: lo, end: hi } = b.active;
    for k in lo..hi.saturating_sub(1) {
        let mut v: Vec<Cpx> = (k + 1..hi).map(|i| h[[i, k]]).collect();
        let (beta, tau) = reflector(&mut v);
        reflect_right(&mut h, &v, tau, k + 1, 0..hi);
        reflect_left(&mut h, &v, tau, k + 1, k + 1..n);
        reflect_right(&mut u, &v, tau, k + 1, 0..n);
        for i in k + 2..hi {
            h[[i, k]] = ZERO;
        }
        h[[k + 1, k]] = beta;
    }
    let mut top = hi;
    let mut iterations = 0;
    while top > lo + 1 {
        let i = top - 1;
        let l = (lo + 1..=i).rev().find(|&l| negligible(&h, l)).unwrap_or(lo);
        if l > lo {
            h[[l, l - 1]] = ZERO;
        }
        if l == i {
            top -= 1;
            iterations = 0;
            continue;
        }
        iterations += 1;
        if iterations > 300 {
            return Err(Error::new("schur: QR iteration failed to converge"));
        }
        let shift = match iterations % 20 {
            10 => h[[l, l]] + Cpx::new(0.75 * h[[l + 1, l]].re.abs(), 0.0),
            0 => h[[i, i]] + Cpx::new(0.75 * h[[i, i - 1]].re.abs(), 0.0),
            _ => wilkinson_shift(&h, i),
        };
        // Start below two consecutive small subdiagonal entries if there are any.
        let first = |h: &CArray, m: usize| {
            let (h11, h21) = (h[[m, m]] - shift, h[[m + 1, m]].re);
            let s = 1.0 / (h11.abs1() + h21.abs());
            [h11 * s, Cpx::new(h21 * s, 0.0)]
        };
        let m = (l + 1..i).rev().find(|&m| {
            let v = first(&h, m);
            h[[m, m - 1]].re.abs() * v[1].re.abs() <= EPS * v[0].abs1() * (h[[m, m]].abs1() + h[[m + 1, m + 1]].abs1())
        });
        let m = m.unwrap_or(l);
        for k in m..i {
            let mut v = if k == m { first(&h, m) } else { [h[[k, k - 1]], h[[k + 1, k - 1]]] };
            let (beta, tau) = reflector(&mut v);
            if k > m {
                h[[k, k - 1]] = beta;
                h[[k + 1, k - 1]] = ZERO;
            } else if m > l {
                h[[m, m - 1]] = h[[m, m - 1]] * (ONE - tau).conj();
            }
            reflect_left(&mut h, &v, tau, k, k..n);
            reflect_right(&mut h, &v, tau, k, 0..(k + 3).min(top));
            reflect_right(&mut u, &v, tau, k, 0..n);
        }
        // Make the subdiagonal real again by unitary diagonal scaling.
        for k in m.max(l + 1)..=i {
            let r = h[[k, k - 1]].abs();
            if h[[k, k - 1]].im == 0.0 {
                continue;
            }
            let t = h[[k, k - 1]] * (1.0 / r);
            h[[k, k - 1]] = Cpx::new(r, 0.0);
            for j in k + 1..n {
                h[[k, j]] = h[[k, j]] * t.conj();
            }
            for j in (0..top).filter(|&j| j < k || j == k + 1) {
                h[[j, k]] = h[[j, k]] * t;
            }
            for j in 0..n {
                u[[j, k]] = u[[j, k]] * t;
            }
        }
    }
    let split = |a: &CArray, upper: bool| {
        let keep = |(i, j): (usize, usize)| if upper && i > j { ZERO } else { a[[i, j]] };
        CMatrix { re: Matrix::from_shape_fn((n, n), |k| keep(k).re), im: Matrix::from_shape_fn((n, n), |k| keep(k).im) }
    };
    Ok((split(&u, false), split(&h, true)))
}

// ---------------------------------------------------------------------------------------------
// Trees
// ---------------------------------------------------------------------------------------------

/// Octave `[x, y, h, s] = treelayout(parent)` for a row vector of parent indices (0 = root).
///
/// Leaves are numbered `1, 2, ...` visiting children from last to first; an inner node lies midway
/// between its outermost leaves. `y = n - 1 - depth`, `h` is the largest depth and `s` the number of
/// nodes from the root to the first branching (0 for a forest).
pub fn treelayout(parent: &Matrix) -> Result<(Matrix, Matrix, usize, usize)> {
    let n = parent.len();
    if parent.nrows() != 1 || n == 0 || parent.iter().any(|&p| !(0.0..=n as f64).contains(&p) || p.fract() != 0.0) {
        return Err(Error::new("treelayout: the first input argument must be a vector of predecessors"));
    }
    let mut children = vec![vec![]; n + 1];
    for (k, &p) in parent.iter().enumerate() {
        children[p as usize].push(k + 1);
    }
    let mut depth = vec![0; n + 1];
    let mut span = vec![(0usize, 0usize); n + 1];
    let (mut leaves, mut seen) = (0, 0);
    // Entries are (node, depth, leaving).
    let mut stack: Vec<(usize, usize, bool)> = children[0].iter().map(|&c| (c, 0, false)).collect();
    while let Some((k, d, leaving)) = stack.pop() {
        if leaving {
            // The last child was visited first.
            let kids = &children[k];
            span[k] = (span[kids[kids.len() - 1]].0, span[kids[0]].1);
            continue;
        }
        depth[k] = d;
        seen += 1;
        if children[k].is_empty() {
            leaves += 1;
            span[k] = (leaves, leaves);
        } else {
            stack.push((k, d, true));
            stack.extend(children[k].iter().map(|&c| (c, d + 1, false)));
        }
    }
    if seen < n {
        return Err(Error::new("treelayout: vector of predecessors has bad format"));
    }
    let x = row(span[1..].iter().map(|s| (s.0 + s.1) as f64 / 2.0).collect());
    let y = row(depth[1..].iter().map(|&d| (n - 1 - d) as f64).collect());
    let (mut s, mut k) = (0, 0);
    while let [c] = children[k][..] {
        s += 1;
        k = c;
    }
    Ok((x, y, depth.into_iter().max().unwrap_or(0), s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn close(a: &Matrix, b: &Matrix, tol: f64) {
        assert_eq!(a.dim(), b.dim());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol * y.abs().max(1.0), "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn quantile_definitions() {
        let x = array![[7.0, 1.0, 3.0, 9.0, 4.0, 12.0]];
        let p = array![[0.1, 0.25, 0.3, 0.5, 0.75, 0.9]];
        let expect = [
            [1.0, 3.0, 3.0, 4.0, 9.0, 12.0],
            [1.0, 3.0, 3.0, 5.5, 9.0, 12.0],
            [1.0, 3.0, 3.0, 4.0, 7.0, 9.0],
            [1.0, 2.0, 2.6, 4.0, 8.0, 10.2],
            [1.2, 3.0, 3.3, 5.5, 9.0, 11.7],
            [1.0, 2.5, 3.1, 5.5, 9.75, 12.0],
            [2.0, 3.25, 3.5, 5.5, 8.5, 10.5],
        ];
        for (k, e) in expect.iter().enumerate() {
            close(&quantile_method(&x, &p, 2, k as u8 + 1).unwrap(), &row(e.to_vec()), 1e-12);
        }
        let inf = array![[1.0, f64::INFINITY, 3.0, f64::NEG_INFINITY, f64::NAN]];
        assert_eq!(quantile_method(&inf, &array![[0.5, 2.0, -1.0]], 2, 4).unwrap(), array![[1.0, f64::INFINITY, f64::NEG_INFINITY]]);
    }

    #[test]
    fn mode_values_keep_nans_apart() {
        assert_eq!(mode_values(&array![[1.0, 2.0, 2.0, 3.0, 3.0]], 2), vec![array![[2.0], [3.0]]]);
        assert_eq!(mode_values(&array![[f64::NAN, f64::NAN, 1.0]], 2)[0].dim(), (3, 1));
    }

    #[test]
    fn spline_reproduces_cubics_and_extrapolates_outside_the_breaks() {
        let x: Vec<f64> = (0..15).map(|k| k as f64 / 2.0).collect();
        let f = |x: f64| x * x * x - 4.0 * x + 1.0;
        let y = row(x.iter().map(|&x| f(x)).collect());
        let pp = splinefit(&x, &y, &[1.0, 2.0, 4.5, 6.0], 3, false).unwrap();
        close(&pi::ppval(&pp, &row(vec![0.0, 3.3, 7.0])), &row(vec![f(0.0), f(3.3), f(7.0)]), 1e-10);
        close(&ppjumps(&pp), &Matrix::zeros((1, 2)), 1e-10);
    }

    #[test]
    fn quadcc_handles_singularities_infinite_limits_and_divergence() {
        let run = |f: fn(f64) -> f64, a, b| quadcc(|x| Ok(x.iter().map(|&x| f(x)).collect()), a, b, (1e-10, 1e-10), &[]).unwrap();
        assert!((run(|x| 1.0 / x.sqrt(), 0.0, 1.0).value - 2.0).abs() < 1e-8);
        assert!((run(|x| x.sin() / x, -1.0, 1.0).value - 1.892166140734366).abs() < 1e-12);
        assert!((run(|x| (-x * x).exp(), f64::INFINITY, f64::NEG_INFINITY).value + PI.sqrt()).abs() < 1e-9);
        assert_eq!(run(|x| -1.0 / (x * x), 0.0, 1.0).value, f64::NEG_INFINITY);
        assert_eq!(run(|x| x, 2.0, 2.0).value, 0.0);
        // Rounding of x - 1 makes many samples infinite in the smallest panels.
        let f = |x: &[f64]| Ok(x.iter().map(|&x| 1.0 / (x - 1.0).abs().sqrt()).collect());
        let q = quadcc(f, 0.0, 3.0, (1e-9, 1e-9), &[1.0]).unwrap().value;
        assert!((q - 2.0 - 8f64.sqrt()).abs() < 1e-7, "{q}");
    }

    #[test]
    fn schur_complex_factors_and_is_triangular() {
        let a = CMatrix::new(
            array![[1.0, 2.0, 0.0, 1.0], [-3.0, 1.0, 1.0, 0.0], [0.0, 1.0, 2.0, 5.0], [1.0, 0.0, -2.0, 1.0]],
            array![[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 3.0]],
        )
        .unwrap();
        let (u, s) = schur_complex(&a).unwrap();
        let mul = |a: &CMatrix, b: &CMatrix| crate::complex::mul(a, b).unwrap();
        let back = mul(&mul(&u, &s), &u.ctranspose());
        close(&back.re, &a.re, 1e-13);
        close(&back.im, &a.im, 1e-13);
        close(&mul(&u.ctranspose(), &u).re, &Matrix::eye(4), 1e-13);
        assert!((0..4).all(|i| (0..i).all(|j| s.re[[i, j]] == 0.0 && s.im[[i, j]] == 0.0)));
    }
}
