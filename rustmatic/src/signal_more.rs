//! Signal processing: 2-D FFTs, filtering, time-series models and spectra.

use crate::complex::{self, CMatrix};
use crate::distributions::{chi2cdf, randn_f64};
use crate::fft::{fft, ifft};
use crate::signal_extra::{blackman, hamming, hanning};
use crate::{Error, Matrix, Result, col, linalg, ops, poly_interp, row};
use std::f64::consts::PI;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::new(msg))
}

fn invalid<T>(name: &str) -> Result<T> {
    err(format!("Invalid call to {name}"))
}

/// Elements in column-major order.
fn flat(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

fn is_vector(m: &Matrix) -> bool {
    !m.is_empty() && (m.nrows() == 1 || m.ncols() == 1)
}

/// `v` as a row when `like` has one row, otherwise as a column.
fn oriented(v: Vec<f64>, like: &Matrix) -> Matrix {
    if like.nrows() == 1 { row(v) } else { col(v) }
}

/// `x` with a single row turned into a column, so that signals always run down the rows.
fn as_columns(x: &Matrix) -> Matrix {
    if x.nrows() == 1 { x.t().to_owned() } else { x.clone() }
}

fn scalar_arg(m: &Matrix, msg: &str) -> Result<f64> {
    if m.len() == 1 { Ok(m[[0, 0]]) } else { err(msg) }
}

fn is_count(v: f64) -> bool {
    v.fract() == 0.0 && (1.0..=1e9).contains(&v)
}

/// A positive integer scalar, or the error `msg`.
fn count(m: &Matrix, msg: &str) -> Result<usize> {
    match scalar_arg(m, msg)? {
        v if is_count(v) => Ok(v as usize),
        _ => err(msg),
    }
}

/// The argument at `i`, treating `[]` as missing.
fn opt(args: &[Matrix], i: usize) -> Option<&Matrix> {
    args.get(i).filter(|m| !m.is_empty())
}

/// Applies a function that is linear in each of two arguments to complex arguments.
pub fn bilinear(a: &CMatrix, b: &CMatrix, f: impl Fn(&Matrix, &Matrix) -> Result<Matrix>) -> Result<CMatrix> {
    let re = f(&a.re, &b.re)? - f(&a.im, &b.im)?;
    let im = f(&a.re, &b.im)? + f(&a.im, &b.re)?;
    CMatrix::new(re, im)
}

// ---------------------------------------------------------------------------
// Two-dimensional transforms
// ---------------------------------------------------------------------------

/// Transforms every column (also when there is a single row, unlike `fft`).
fn dft_columns(x: &CMatrix, inverse: bool) -> Result<CMatrix> {
    match x.re.nrows() {
        1 => Ok(x.clone()),
        _ if inverse => ifft(x, None),
        _ => fft(x, None),
    }
}

/// Two-dimensional transform `Y(p,q) = sum_{j,k} X(j,k) exp(-2 pi i (p j/m + q k/n))` after padding
/// or truncating `x` to `(m, n) = size`. The inverse has the opposite sign and the factor `1/(m n)`.
pub fn fft2(x: &CMatrix, size: (usize, usize), inverse: bool) -> Result<CMatrix> {
    if size.0 == 0 || size.1 == 0 || x.re.is_empty() {
        return Ok(CMatrix::from_real(Matrix::zeros((0, 0))));
    }
    let pad = |a: &Matrix| Matrix::from_shape_fn(size, |i| a.get(i).copied().unwrap_or(0.0));
    let x = CMatrix::new(pad(&x.re), pad(&x.im))?;
    let mut y = dft_columns(&dft_columns(&x, inverse)?.transpose(), inverse)?.transpose();
    // The transform of conjugate-symmetric input is real; drop the rounding noise.
    let tol = x.abs().iter().copied().fold(0.0, f64::max) * 1e-12;
    let symmetric = x.re.indexed_iter().all(|((i, j), re)| {
        let k = [(size.0 - i) % size.0, (size.1 - j) % size.1];
        (re - x.re[k]).abs() <= tol && (x.im[[i, j]] + x.im[k]).abs() <= tol
    });
    if symmetric {
        y.im.fill(0.0);
    }
    Ok(y)
}

/// Transform size from the size arguments of `fft2(A, M, N)` or `fftn(A, SIZE)`; `dim` is `size(A)`.
pub fn fft2_size(name: &str, dim: (usize, usize), sizes: &[Matrix]) -> Result<(usize, usize)> {
    let mut size = [dim.0, dim.1];
    if name.ends_with('n') {
        let Some(s) = sizes.first() else { return Ok(dim) };
        if s.len() != 2 {
            return err(format!("{name}: SIZE must be a vector of length dim"));
        }
        if s.iter().any(|&d| d.is_nan() || d.round() < 1.0) {
            return err(format!("{name}: all dimensions in SIZE must be greater than zero"));
        }
    }
    let values: Vec<Option<f64>> = if name.ends_with('n') {
        flat(&sizes[0]).into_iter().map(Some).collect()
    } else {
        sizes.iter().map(|s| s.iter().next().copied()).collect()
    };
    for (i, v) in values.into_iter().enumerate() {
        let what = ["rows (N)", "columns (M)"][i];
        size[i] = match v {
            None => return err("invalid conversion from real matrix to real scalar"),
            Some(v) if v.is_nan() => return err(format!("{name}: number of {what} cannot be NaN")),
            Some(v) if v.round() < 0.0 => return err(format!("{name}: number of {what} must be greater than zero")),
            Some(v) if v > 1e9 => return err("out of memory or dimension too large for Octave's index type"),
            Some(v) => v.round() as usize,
        };
    }
    Ok((size[0], size[1]))
}

// ---------------------------------------------------------------------------
// Convolution and filtering
// ---------------------------------------------------------------------------

/// Full linear convolution `c_n = sum_k a_k b_{n-k}`, computed with FFTs when both inputs are long.
fn convolve(a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    if a.is_empty() || b.is_empty() {
        return Ok(vec![]);
    }
    let len = a.len() + b.len() - 1;
    if a.len().min(b.len()) <= 128 {
        let mut c = vec![0.0; len];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                c[i + j] += x * y;
            }
        }
        return Ok(c);
    }
    let n = Some(len.next_power_of_two());
    let spectrum = |v: &[f64]| fft(&CMatrix::from_real(row(v.to_vec())), n);
    let product = complex::emul(&spectrum(a)?, &spectrum(b)?)?;
    Ok(ifft(&product, None)?.re.iter().take(len).copied().collect())
}

/// `fftconv(x, y)`: convolution of two vectors, oriented like `y` unless `y` is a scalar.
///
/// As with Octave's FFT method, one non-finite element makes the whole result NaN.
pub fn fftconv(x: &Matrix, y: &Matrix) -> Result<Matrix> {
    if !is_vector(x) || !is_vector(y) {
        return err("fftconv: both A and B must be vectors");
    }
    if x.len() == 1 || y.len() == 1 {
        let (s, v) = if x.len() == 1 { (x[[0, 0]], y) } else { (y[[0, 0]], x) };
        return Ok(v * s);
    }
    let out = convolve(&flat(x), &flat(y))?;
    let finite = x.iter().chain(y).all(|v| v.is_finite());
    Ok(oriented(if finite { out } else { vec![f64::NAN; out.len()] }, y))
}

/// `fftfilt(b, x, n)`: the FIR filter `y_t = sum_k b_k x_{t-k}` applied to a vector or each column.
///
/// Non-finite samples spread over their overlap-add block (transform length
/// `2^ceil(log2(max(n, length(b))))`), or over the whole signal when `n` is not given.
pub fn fftfilt(b: &Matrix, x: &Matrix, n: Option<f64>) -> Result<Matrix> {
    if !is_vector(b) {
        return err("fftfilt: B must be a vector");
    }
    if x.is_empty() {
        return err("fftfilt: X must not be empty");
    }
    let b = flat(b);
    let mut out = as_columns(x);
    let len = out.nrows();
    let block = n.map_or(2 * (len + b.len()), |n| (n.clamp(1.0, 1e9).ceil() as usize).max(b.len()).next_power_of_two());
    let step = block - b.len() + 1;
    for mut column in out.columns_mut() {
        let s = column.to_vec();
        let mut y = convolve(&b, &s)?;
        for (k, part) in s.chunks(step).enumerate() {
            if b.iter().chain(part).any(|v| !v.is_finite()) {
                let stop = (k * step + block).min(y.len());
                y[k * step..stop].fill(f64::NAN);
            }
        }
        column.iter_mut().zip(y).for_each(|(o, v)| *o = v);
    }
    Ok(if x.nrows() == 1 { out.t().to_owned() } else { out })
}

/// `filter2(b, x, shape)`: correlation of `x` with `b`, `conv2(x, rot180(b), shape)`.
pub fn filter2(b: &Matrix, x: &Matrix, shape: &str) -> Result<Matrix> {
    if !["full", "same", "valid"].contains(&shape) {
        return err("conv2: SHAPE type not valid");
    }
    if b.is_empty() || x.is_empty() {
        return Ok(Matrix::zeros((0, 0)));
    }
    let (r, c) = b.dim();
    poly_interp::conv2_shape(x, &Matrix::from_shape_fn((r, c), |(i, j)| b[[r - 1 - i, c - 1 - j]]), shape)
}

/// `[y, sf] = filter(b, a, x, si, dim)`: the difference equation
/// `a_0 y_t = sum_k b_k x_{t-k} - sum_{k>0} a_k y_{t-k}` in transposed direct form II.
///
/// With `L = max(length(a), length(b))` the states `si` and `sf` have `L - 1` rows and one column
/// per filtered line.
pub fn filter_state(b: &Matrix, a: &Matrix, x: &Matrix, si: Option<&Matrix>, dim: Option<usize>) -> Result<(Matrix, Matrix)> {
    let dim = dim.unwrap_or(if x.nrows() == 1 { 2 } else { 1 });
    if !(1..=2).contains(&dim) {
        return err("filter: DIM must be a valid dimension");
    }
    let a0 = flat(a).first().copied().unwrap_or(0.0);
    if a0 == 0.0 {
        return err("filter: the first element of A must be nonzero");
    }
    let len = a.len().max(b.len());
    let coefs = |m: &Matrix| {
        let mut v: Vec<f64> = m.t().iter().map(|c| c / a0).collect();
        v.resize(len, 0.0);
        v
    };
    let (b, a) = (coefs(b), coefs(a));
    let mut y = if dim == 1 { x.clone() } else { x.t().to_owned() };
    let lines = y.ncols();
    let mut state = Matrix::zeros((len - 1, lines));
    if let Some(si) = si {
        let as_column = is_vector(si) && (x.nrows() == 1 || x.ncols() == 1);
        let (r, c) = if as_column { (si.len(), 1) } else { si.dim() };
        if r != len - 1 {
            return err("filter: first dimension of SI must be of length max (length (a), length (b)) - 1");
        }
        if c != lines {
            return err("filter: dimensionality of SI and X must agree");
        }
        state = Matrix::from_shape_vec((c, r), flat(si)).expect("size checked").t().to_owned();
    }
    for (mut line, mut state) in y.columns_mut().into_iter().zip(state.columns_mut()) {
        let mut z = state.to_vec();
        z.push(0.0);
        for v in &mut line {
            let input = *v;
            let output = z[0] + b[0] * input;
            for k in 1..len {
                z[k - 1] = z[k] + b[k] * input - a[k] * output;
            }
            *v = output;
        }
        state.iter_mut().zip(z).for_each(|(s, v)| *s = v);
    }
    Ok((if dim == 1 { y } else { y.t().to_owned() }, state))
}

fn filter_dim_arg(m: Option<&Matrix>) -> Result<Option<usize>> {
    let Some(m) = m else { return Ok(None) };
    match m.iter().next() {
        Some(&d) if (1.0..3.0).contains(&d) => Ok(Some(d as usize)),
        _ => err("filter: DIM must be a valid dimension"),
    }
}

/// `filter` with complex `b`, `x` or `si` (`a` must be real), from the real filter by linearity.
/// `args` are the script arguments.
pub fn filter_complex(args: &[CMatrix]) -> Result<(CMatrix, CMatrix)> {
    if !args[1].is_real() {
        return err("filter: complex A is not supported");
    }
    let (b, x) = (&args[0], &args[2]);
    let si = args.get(3).filter(|s| !s.re.is_empty());
    let dim = filter_dim_arg(args.get(4).map(|d| &d.re))?;
    let run = |b: &Matrix, x: &Matrix, si: Option<&Matrix>| filter_state(b, &args[1].re, x, si, dim);
    let (rr, ii) = (run(&b.re, &x.re, si.map(|s| &s.re))?, run(&b.im, &x.im, None)?);
    let (ri, ir) = (run(&b.re, &x.im, si.map(|s| &s.im))?, run(&b.im, &x.re, None)?);
    Ok((CMatrix::new(rr.0 - ii.0, ri.0 + ir.0)?, CMatrix::new(rr.1 - ii.1, ri.1 + ir.1)?))
}

const DETREND_P: &str = r#"detrend: P must be "constant", "linear", or a positive integer"#;

/// Numeric polynomial order argument of `detrend`.
pub fn detrend_order(p: &Matrix) -> Result<usize> {
    match scalar_arg(p, DETREND_P)? {
        v if v == 0.0 || is_count(v) => Ok(v as usize),
        _ => err(DETREND_P),
    }
}

/// `"constant"` or `"linear"` order argument of `detrend`, case-insensitive.
pub fn detrend_named(p: &str) -> Result<usize> {
    match p.to_ascii_lowercase().as_str() {
        "constant" => Ok(0),
        "linear" => Ok(1),
        _ => err(DETREND_P),
    }
}

/// `detrend(x, p)`: `x - Q Q' x`, where `Q` is an orthonormal basis of the polynomials of degree
/// up to `p` on the sample points. A row is one signal; otherwise each column is.
pub fn detrend(x: &Matrix, p: usize) -> Matrix {
    let mut y = as_columns(x);
    let n = y.nrows();
    if x.is_empty() {
        return x.clone();
    }
    let center = (n - 1) as f64 / 2.0;
    let mut basis: Vec<Vec<f64>> = vec![vec![1.0 / (n as f64).sqrt(); n]];
    for k in 0..p.min(n - 1) {
        let mut q: Vec<f64> = basis[k].iter().enumerate().map(|(i, v)| v * (i as f64 - center) / n as f64).collect();
        // The second pass removes the rounding errors of the first.
        basis.iter().chain(&basis).for_each(|u| remove_component(&mut q, u));
        let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        basis.push(q.iter().map(|v| v / norm).collect());
    }
    for mut column in y.columns_mut() {
        let mut v = column.to_vec();
        if basis.len() == n && v.iter().all(|x| x.is_finite()) {
            v.fill(0.0);
        } else {
            // The constant term is removed as a mean, which is exact for simple data.
            let mean = v.iter().sum::<f64>() / n as f64;
            v.iter_mut().for_each(|x| *x -= mean);
            basis[1..].iter().chain(&basis[1..]).for_each(|u| remove_component(&mut v, u));
        }
        column.iter_mut().zip(v).for_each(|(o, v)| *o = v);
    }
    if x.nrows() == 1 { y.t().to_owned() } else { y }
}

fn remove_component(v: &mut [f64], unit: &[f64]) {
    let dot: f64 = v.iter().zip(unit).map(|(a, b)| a * b).sum();
    v.iter_mut().zip(unit).for_each(|(a, b)| *a -= dot * b);
}

/// Symmetric, or periodic (the first `m` of `m + 1` symmetric samples), `blackman`, `hamming` or
/// `hanning` window.
pub fn window(name: &str, m: &Matrix, periodic: bool) -> Result<Matrix> {
    let m = count(m, &format!("{name}: M must be a positive integer"))?;
    let make = |n| match name {
        "blackman" => blackman(n),
        "hamming" => hamming(n),
        _ => hanning(n),
    };
    if !periodic || m == 1 {
        return make(m);
    }
    Ok(make(m + 1)?.slice(ndarray::s![..m, ..]).to_owned())
}

/// Whether a window option string means a periodic window.
pub fn window_periodic(name: &str, option: &str) -> Result<bool> {
    match option {
        "periodic" => Ok(true),
        "symmetric" => Ok(false),
        _ => err(format!(r#"{name}: window type must be either "periodic" or "symmetric""#)),
    }
}

// ---------------------------------------------------------------------------
// Frequency response and spectra
// ---------------------------------------------------------------------------

/// `sum_t x_t exp(-2 pi i k t / n)` for `k = 0..n-1` as a column, for `x` of any length.
fn folded_dft(x: &CMatrix, n: usize) -> Result<CMatrix> {
    let fold = |m: &Matrix| {
        let mut v = vec![0.0; n];
        flat(m).iter().enumerate().for_each(|(i, x)| v[i % n] += x);
        row(v)
    };
    Ok(fft(&CMatrix::new(fold(&x.re), fold(&x.im))?, None)?.transpose())
}

/// `[h, w] = freqz(b, a, n, whole, fs)`: `h(w) = sum_k b_k e^{-ikw} / sum_k a_k e^{-ikw}`.
///
/// A scalar `n` gives `n` points on `[0, pi)` (`[0, 2 pi)` for `whole`); otherwise `n` lists the
/// frequencies. With a sampling rate `fs`, frequencies are in the same unit as `fs`. The defaults
/// are `n = 512` and `whole` only for complex coefficients.
pub fn freqz(b: &CMatrix, a: &CMatrix, n: Option<&Matrix>, whole: Option<bool>, fs: Option<f64>) -> Result<(CMatrix, Matrix)> {
    let coefs = |c: &CMatrix, what: &str| match c.re.len() {
        0 => Ok(CMatrix::scalar(1.0, 0.0)),
        _ if is_vector(&c.re) => Ok(c.clone()),
        _ => err(format!("freqz: {what} must be a vector")),
    };
    let (b, a) = (coefs(b, "B")?, coefs(a, "A")?);
    let default = crate::scalar(512.0);
    let n = n.unwrap_or(&default);
    if n.len() == 1 {
        let n = count(n, "freqz: N must be a positive integer")?;
        let size = if whole.unwrap_or(!b.is_real() || !a.is_real()) { n } else { 2 * n };
        let head = |c: &CMatrix| {
            let d = folded_dft(c, size)?;
            let cut = |m: &Matrix| m.slice(ndarray::s![..n, ..]).to_owned();
            CMatrix::new(cut(&d.re), cut(&d.im))
        };
        let w = (0..n).map(|k| fs.unwrap_or(2.0 * PI) * k as f64 / size as f64).collect();
        return Ok((complex::ediv(&head(&b)?, &head(&a)?)?, col(w)));
    }
    let eval = |c: &CMatrix| {
        let (re, im) = (flat(&c.re), flat(&c.im));
        let at = |w: f64| {
            let w = fs.map_or(w, |fs| 2.0 * PI * w / fs);
            re.iter().zip(&im).enumerate().fold((0.0, 0.0), |s, (k, (x, y))| {
                let (sin, cos) = if k == 0 { (0.0, 1.0) } else { (-(k as f64) * w).sin_cos() };
                (s.0 + x * cos - y * sin, s.1 + x * sin + y * cos)
            })
        };
        CMatrix::new(n.mapv(|w| at(w).0), n.mapv(|w| at(w).1))
    };
    Ok((complex::ediv(&eval(&b)?, &eval(&a)?)?, n.clone()))
}

/// `[pxx, w] = periodogram(x, win, nfft, fs, range)`:
/// `|sum_t win_t x_t e^{-iwt}|^2 / (c sum_t win_t^2)` with `c = 2 pi`, or `c = fs` when given.
///
/// One-sided spectra (default for real data) add the power at `-w` to that at `w`.
pub fn periodogram(x: &CMatrix, win: Option<&Matrix>, nfft: Option<&Matrix>, fs: Option<&Matrix>, onesided: Option<bool>) -> Result<(Matrix, Matrix)> {
    if !is_vector(&x.re) {
        return err("periodogram: X must be a real or complex vector");
    }
    let len = x.re.len();
    let win = match win {
        None => vec![1.0; len],
        Some(w) if is_vector(w) && w.len() == len => flat(w),
        _ => return err("periodogram: WIN must be a vector of the same length as X"),
    };
    let nfft = match nfft {
        None => len.next_power_of_two().max(256),
        Some(n) => {
            scalar_arg(n, "periodogram: NFFT must be a scalar")?;
            count(n, "periodogram: NFFT must be a positive integer")?
        }
    };
    let range = fs.map_or(Ok(2.0 * PI), |f| scalar_arg(f, "periodogram: FS must be a scalar"))?;
    let taper = |m: &Matrix| col(flat(m).iter().zip(&win).map(|(a, b)| a * b).collect());
    let data = CMatrix::new(taper(&x.re), taper(&x.im))?;
    let onesided = onesided.unwrap_or(data.is_real());
    let scale = win.iter().map(|w| w * w).sum::<f64>() * range;
    let d = folded_dft(&data, nfft)?;
    let rows = if onesided { nfft / 2 + 1 } else { nfft };
    let at = |k: usize| (d.re[[k, 0]].powi(2) + d.im[[k, 0]].powi(2)) / scale;
    let power = (0..rows).map(|k| if onesided && k > 0 && 2 * k != nfft { at(k) + at(nfft - k) } else { at(k) });
    Ok((col(power.collect()), col((0..rows).map(|k| k as f64 * range / nfft as f64).collect())))
}

/// `sinetone(freq, rate, sec, ampl)`: column `j` is `ampl_j sin(2 pi t freq_j / rate)` for
/// `t = 1..round(rate * sec)`.
pub fn sinetone(freq: &Matrix, rate: &Matrix, sec: &Matrix, ampl: &Matrix) -> Result<Matrix> {
    let sizes_ok = freq.len() == 1 || ampl.len() == 1 || freq.dim() == ampl.dim();
    if !is_vector(freq) || !is_vector(ampl) || !sizes_ok {
        return err("sinetone: FREQ and AMPL must be vectors of common size");
    }
    let msg = "sinetone: RATE and SEC must be scalars";
    let (rate, sec) = (scalar_arg(rate, msg)?, scalar_arg(sec, msg)?);
    let n = sample_count((rate * sec).round())?;
    let (f, a) = (flat(freq), flat(ampl));
    let pick = |v: &[f64], j: usize| if v.len() == 1 { v[0] } else { v[j] };
    Ok(Matrix::from_shape_fn((n, f.len().max(a.len())), |(i, j)| {
        pick(&a, j) * (2.0 * PI * (i + 1) as f64 * pick(&f, j) / rate).sin()
    }))
}

/// `sinewave(m, n, d)`: the row `sin(2 pi (t + d - 1) / n)` for `t = 1..m`.
pub fn sinewave(m: f64, n: f64, d: f64) -> Result<Matrix> {
    Ok(row((0..sample_count(m)?).map(|t| (2.0 * PI * (t as f64 + d) / n).sin()).collect()))
}

/// Truncates a requested length, with negative lengths meaning zero.
fn sample_count(n: f64) -> Result<usize> {
    if n.is_nan() || n > 1e9 {
        return err("out of memory or dimension too large for Octave's index type");
    }
    Ok(n.max(0.0) as usize)
}

/// `spencer(x)`: Spencer's 15-point moving average of a vector or each column; the first and last
/// seven values are zero.
pub fn spencer(x: &Matrix) -> Result<Matrix> {
    const W: [f64; 8] = [74.0, 67.0, 46.0, 21.0, 3.0, -5.0, -6.0, -3.0];
    let s = as_columns(x);
    let n = s.nrows();
    if n < 14 {
        return err("spencer: X must have at least 14 observations");
    }
    let y = Matrix::from_shape_fn(s.dim(), |(i, j)| {
        if i < 7 || i + 7 >= n {
            return 0.0;
        }
        let pairs: f64 = (1..8).map(|k| W[k] * (s[[i - k, j]] + s[[i + k, j]])).sum();
        (W[0] * s[[i, j]] + pairs) / 320.0
    });
    Ok(if x.nrows() == 1 { y.t().to_owned() } else { y })
}

/// Window used by `stft`/`synthesis`: 1 = hanning, 2 = hamming, 3 = rectangle.
fn stft_window(kind: usize, size: f64) -> Result<Vec<f64>> {
    let m = crate::scalar(size);
    match kind {
        1 => window("hanning", &m, false).map(|w| flat(&w)),
        2 => window("hamming", &m, false).map(|w| flat(&w)),
        _ => count(&m, "stft: WIN_SIZE must be a positive integer").map(|n| vec![1.0; n]),
    }
}

/// Window number of a `stft` window name (case-insensitive).
pub fn stft_window_type(name: &str) -> Result<usize> {
    match name.to_ascii_lowercase().as_str() {
        "hanning" => Ok(1),
        "hamming" => Ok(2),
        "rectangle" => Ok(3),
        _ => err(format!("stft: unknown window type '{name}'")),
    }
}

/// Result of [stft].
pub struct Stft {
    /// All `2 * num_coef` transform rows, one column per frame.
    pub y: CMatrix,
    /// `[win_size, inc, win_type]`.
    pub c: Matrix,
    /// The reduced window size when the requested one did not fit the transform.
    pub adjusted: Option<f64>,
}

/// Short-time Fourier transform: frame `k` is the FFT of length `2 num_coef` of
/// `window .* x(k inc + (1:win_size))`.
pub fn stft(x: &CMatrix, win_size: f64, inc: f64, num_coef: f64, kind: usize) -> Result<Stft> {
    if !is_vector(&x.re) {
        return err("stft: X must be a vector");
    }
    if !(1..=3).contains(&kind) {
        return err("stft: WIN_TYPE must be 1, 2, or 3");
    }
    if !is_count(inc) || !is_count(num_coef) {
        return err("stft: INC and NUM_COEF must be positive integers");
    }
    let (size, inc) = (2 * num_coef as usize, inc as usize);
    let adjusted = (win_size > size as f64).then_some(size as f64);
    let win_size = adjusted.unwrap_or(win_size);
    let window = stft_window(kind, win_size)?;
    let (re, im) = (flat(&x.re), flat(&x.im));
    let (n, w) = (re.len(), window.len());
    let frames = if n + inc <= w { 0 } else { n.saturating_sub(w) / inc + 1 };
    if frames > 0 && n < w {
        return err(format!("x({w}): out of bound {n} (dimensions are {n}x1)"));
    }
    let frame = |v: &[f64]| Matrix::from_shape_fn((size, frames), |(i, k)| window.get(i).map_or(0.0, |w| w * v[k * inc + i]));
    let segments = CMatrix::new(frame(&re), frame(&im))?;
    let y = if frames == 0 { segments } else { fft(&segments, None)? };
    Ok(Stft { y, c: row(vec![win_size, inc as f64, kind as f64]), adjusted })
}

/// `synthesis(y, c)`: inverse of [stft]. The central `inc` samples of each inverse-transformed
/// frame are divided by the window and concatenated.
pub fn synthesis(y: &CMatrix, c: &Matrix) -> Result<Matrix> {
    if c.len() != 3 {
        return err("synthesis: C must contain exactly 3 elements");
    }
    let c = flat(c);
    let Some(kind) = (1..=3).find(|&k| k as f64 == c[2]) else {
        return err("synthesis: window_type must be 1, 2, or 3");
    };
    let window = stft_window(kind, c[0])?;
    if c[1].fract() != 0.0 || c[1] > c[0] {
        return err("synthesis: the increment C(2) must be an integer not larger than the window size C(1)");
    }
    let inc = c[1].max(0.0) as usize;
    if inc == 0 {
        return Ok(Matrix::zeros((0, 1)));
    }
    let offset = (window.len() - inc) / 2;
    let (rows, cols) = y.dim();
    if offset + inc > rows {
        return err(format!("z({},_): out of bound {rows} (dimensions are {rows}x{cols})", offset + inc));
    }
    let z = ifft(y, None)?.re;
    Ok(col((0..cols).flat_map(|k| (offset..offset + inc).map(move |i| (i, k))).map(|i| z[i] / window[i.0]).collect()))
}

/// Lag window shapes of the spectral estimators.
#[derive(Clone, Copy, PartialEq)]
pub enum LagWindow {
    Triangle,
    Rectangle,
}

/// Parses the case-sensitive window name of `spectral_adf`/`spectral_xdf`.
pub fn lag_window(fname: &str, name: &str) -> Result<LagWindow> {
    match name {
        "triangle" => Ok(LagWindow::Triangle),
        "rectangle" => Ok(LagWindow::Rectangle),
        _ => err(format!("{fname}: unknown window '{name}'")),
    }
}

/// `[k/n, s_k]` rows, the layout returned by both spectral estimators.
fn spectrum(s: Vec<f64>) -> Matrix {
    let n = s.len();
    Matrix::from_shape_fn((n, 2), |(k, j)| if j == 0 { k as f64 / n as f64 } else { s[k] })
}

fn bandwidth(b: Option<&Matrix>, n: usize, fname: &str) -> Result<f64> {
    b.map_or(Ok(1.0 / (n as f64).sqrt().ceil()), |b| scalar_arg(b, &format!("{fname}: B must be a scalar")))
}

/// `spectral_adf(c, win, b)`: spectral density at `k/n` from autocovariances `c`,
/// `c_0 + 2 sum_{t>0} w(t) c_t cos(2 pi t k/n)` with `w(t) = max(1 - t b, 0)` (triangle) or
/// `w(t) = 1` for `t < floor(1/b)` (rectangle). The default `b` is `1/ceil(sqrt(n))`.
pub fn spectral_adf(c: &Matrix, win: LagWindow, b: Option<&Matrix>) -> Result<Matrix> {
    if !is_vector(c) {
        return err("spectral_adf: C must be a vector");
    }
    let n = c.len();
    let b = bandwidth(b, n, "spectral_adf")?;
    if win == LagWindow::Rectangle && b == 0.0 {
        return err("range with infinite number of elements cannot be stored");
    }
    let weight = |t: f64| match win {
        LagWindow::Triangle => (1.0 - t * b).max(0.0),
        LagWindow::Rectangle => f64::from(t < (1.0 / b).floor()),
    };
    let weighted: Vec<f64> = flat(c).iter().enumerate().map(|(t, c)| c * weight(t as f64)).collect();
    let first = weighted[0];
    let d = folded_dft(&CMatrix::from_real(row(weighted)), n)?;
    Ok(spectrum(d.re.iter().map(|v| 2.0 * v - first).collect()))
}

/// `spectral_xdf(x, win, b)`: spectral density at `k/n` from data `x`: the periodogram
/// `|fft(x - mean(x))|^2 / n` smoothed circularly with weights `W(j/n) / n`, where
/// `W(l) = b (sin(pi l/b) / sin(pi l))^2` (triangle) or `sin(pi l (2/b + 1)) / sin(pi l)`
/// (rectangle). The default `b` is `1/ceil(sqrt(n))`.
pub fn spectral_xdf(x: &Matrix, win: LagWindow, b: Option<&Matrix>) -> Result<Matrix> {
    if x.is_empty() {
        return Ok(Matrix::zeros((0, 1)));
    }
    if !is_vector(x) {
        return err("spectral_xdf: X must be a vector");
    }
    let n = x.len();
    let nf = n as f64;
    let b = bandwidth(b, n, "spectral_xdf")?;
    let d = folded_dft(&CMatrix::from_real(x - x.sum() / nf), n)?;
    let power: Vec<f64> = d.re.iter().zip(&d.im).map(|(r, i)| (r * r + i * i) / nf).collect();
    let weight = |j: usize| {
        let l = PI * j as f64 / nf;
        match (win, j) {
            (LagWindow::Triangle, 0) => 1.0 / b,
            (LagWindow::Triangle, _) => b * ((l / b).sin() / l.sin()).powi(2),
            (LagWindow::Rectangle, 0) => 2.0 / b + 1.0,
            (LagWindow::Rectangle, _) => (l * (2.0 / b + 1.0)).sin() / l.sin(),
        }
    };
    let weights: Vec<f64> = (0..n).map(weight).collect();
    Ok(spectrum((0..n).map(|i| (0..n).map(|j| weights[(i + n - j) % n] * power[j]).sum::<f64>() / nf).collect()))
}

// ---------------------------------------------------------------------------
// Time-series models
// ---------------------------------------------------------------------------

/// `autoreg_matrix(y, k)`: row `t` is `[1, y_{t-1}, ..., y_{t-k}]`, with zeros before the start.
pub fn autoreg_matrix(y: &Matrix, k: &Matrix) -> Result<Matrix> {
    if !is_vector(y) {
        return err("autoreg_matrix: Y must be a vector");
    }
    let k = scalar_arg(k, "autoreg_matrix: K must be a scalar")?;
    if k.fract() != 0.0 || k.is_nan() {
        return err("autoreg_matrix: K must be an integer");
    }
    let n = y.len();
    if k > n as f64 {
        return err(format!("=: nonconformant arguments (op1 is {n}x1, op2 is {}x1)", n + 1));
    }
    let y = flat(y);
    Ok(Matrix::from_shape_fn((n, (k + 1.0).max(0.0) as usize), |(t, j)| match j {
        0 => 1.0,
        _ if t >= j => y[t - j],
        _ => 0.0,
    }))
}

/// `[phi, v] = durbinlevinson(c, oldphi, oldv)`: extends the best linear predictor by one order
/// `t`: `p = (c_t - sum_j phi_j c_j) / v`, `phi = [p, phi - p * reverse(phi)]`, `v = v (1 - p^2)`.
/// Without `old`, the recursion starts at order 1 and stops at order
/// `length(c) - 1`.
pub fn durbinlevinson(c: &Matrix, old: Option<(&Matrix, f64)>) -> Result<(Matrix, f64)> {
    if !is_vector(c) {
        return err("durbinlevinson: C must be a vector");
    }
    let c = flat(c);
    let step = |phi: &[f64], v: f64| {
        let dot: f64 = phi.iter().zip(&c[1..]).map(|(p, c)| p * c).sum();
        let p = (c[phi.len() + 1] - dot) / v;
        let rest = phi.iter().zip(phi.iter().rev()).map(|(a, b)| a - p * b);
        (std::iter::once(p).chain(rest).collect::<Vec<_>>(), v * (1.0 - p * p))
    };
    let (phi, v) = match (old, c.len()) {
        (Some((phi, _)), n) if phi.len() + 1 >= n => return err("durbinlevinson: C too small"),
        (Some((_, 0.0)), _) => return err("durbinlevinson: OLDV = 0"),
        (Some((phi, v)), _) => step(&flat(phi), v),
        (None, 1) => return err("c(2): out of bound 1 (dimensions are 1x1)"),
        (None, 2) => (vec![0.0], 0.0),
        (None, n) => {
            let first = c[1] / c[0];
            (1..n - 1).fold((vec![first], (1.0 - first * first) * c[0]), |(phi, v), _| step(&phi, v))
        }
    };
    Ok((row(phi), v))
}

/// `[a, v] = yulewalker(c)`: solves `toeplitz(c_0..c_{p-1}) a = [c_1..c_p]'` for the coefficients
/// of an AR(p) process with autocovariances `c`, and `v = c_0 - a' [c_1..c_p]'`.
pub fn yulewalker(c: &Matrix) -> Result<(Matrix, f64)> {
    if !is_vector(c) || c.len() < 2 {
        return err("yulewalker: C must be a vector with at least 2 elements");
    }
    let c = flat(c);
    let p = c.len() - 1;
    let unit = if c[0] != 0.0 && c[0].is_finite() { c[0] } else { 1.0 };
    let toeplitz = Matrix::from_shape_fn((p, p), |(i, j)| c[i.abs_diff(j)] / unit);
    let rhs = &c[1..];
    let a = match linalg::solve(&toeplitz, &col(rhs.iter().map(|v| v / unit).collect())) {
        Ok(a) => a,
        // Octave multiplies by an all-Inf inverse here.
        Err(_) => col(vec![rhs.iter().map(|v| f64::INFINITY * v).sum(); p]),
    };
    let v = c[0] - a.iter().zip(rhs).map(|(a, c)| a * c).sum::<f64>();
    Ok((a, v))
}

/// `fractdiff(x, d)`: fractional differences `(1 - L)^d x` for `d > -1`. The integer part of a
/// `d >= 1` is applied with ordinary differences; the rest `f` is the causal filter
/// `psi_0 = 1, psi_k = psi_{k-1} (k - 1 - f) / k`.
pub fn fractdiff(x: &Matrix, d: &Matrix) -> Result<Matrix> {
    if !is_vector(x) {
        return err("fractdiff: X must be a vector");
    }
    let d = scalar_arg(d, "fractdiff: D must be a scalar")?;
    if d.is_nan() || d <= -1.0 {
        return err("fractdiff: D must be > -1");
    }
    let mut v = flat(x);
    let whole = d.floor().max(0.0);
    for _ in 0..whole.min(v.len() as f64) as usize {
        v = v.windows(2).map(|w| w[1] - w[0]).collect();
    }
    let f = d - whole;
    if f != 0.0 && v.len() > 1 {
        let n = v.len();
        let mut psi = vec![1.0; n];
        for k in 1..n {
            psi[k] = psi[k - 1] * (k as f64 - 1.0 - f) / k as f64;
        }
        let finite = v.iter().all(|x| x.is_finite());
        v = if finite { convolve(&v, &psi)? } else { vec![f64::NAN; n] };
        v.truncate(n);
    }
    Ok(oriented(v, x))
}

/// `hurst(x)`: `log(range(cumsum(x - mean(x))) / std(x)) / log(n)` of a vector or each column.
pub fn hurst(x: &Matrix) -> Result<Matrix> {
    if x.len() == 1 {
        return err("hurst: X must not be a scalar");
    }
    if x.is_empty() {
        return Ok(x.clone());
    }
    let s = as_columns(x);
    let n = s.nrows() as f64;
    Ok(row(s.columns().into_iter().map(|c| {
        let mean = c.sum() / n;
        let sd = (c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let walk = c.iter().scan(0.0, |s, v| {
            *s += v - mean;
            Some(*s)
        });
        let (lo, hi) = walk.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        if sd == 0.0 || sd.is_nan() { f64::NAN } else { ((hi - lo) / sd).ln() / n.ln() }
    }).collect()))
}

/// Solves `(X' diag(w) X) beta = X' g`; NaN when singular.
fn normal_equations(x: &Matrix, w: &[f64], g: &[f64]) -> Matrix {
    let k = x.ncols();
    let sum = |f: &dyn Fn(usize) -> f64| (0..w.len()).map(f).sum::<f64>();
    let mut lhs = Matrix::from_shape_fn((k, k), |(i, j)| sum(&|t| x[[t, i]] * w[t] * x[[t, j]]));
    let scale: Vec<f64> = (0..k).map(|i| lhs[[i, i]].sqrt()).collect();
    lhs.indexed_iter_mut().for_each(|((i, j), v)| *v /= scale[i] * scale[j]);
    let rhs = col((0..k).map(|i| sum(&|t| x[[t, i]] * g[t]) / scale[i]).collect());
    let finite = lhs.iter().chain(&rhs).all(|v| v.is_finite());
    match finite.then(|| linalg::solve(&lhs, &rhs)) {
        Some(Ok(beta)) => Matrix::from_shape_fn((k, 1), |(i, _)| beta[[i, 0]] / scale[i]),
        _ => Matrix::from_elem((k, 1), f64::NAN),
    }
}

/// Checks the common `Y`/`X` arguments of the ARCH functions; a scalar `X` is an autoregressive order.
fn regression_args(y: &Matrix, x: &Matrix, name: &str) -> Result<(Matrix, Matrix)> {
    if !is_vector(y) {
        return err(format!("{name}: Y must be a vector"));
    }
    let x = if x.len() == 1 { autoreg_matrix(y, x)? } else { x.clone() };
    if x.nrows() != y.len() {
        return err(format!("{name}: either rows (X) == length (Y), or X is a scalar"));
    }
    Ok((col(flat(y)), x))
}

fn squared_residuals(y: &Matrix, x: &Matrix, b: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let e = y - &ops::mul(x, b)?;
    Ok((flat(&e), e.mapv(|v| v * v)))
}

/// Least-squares coefficients and squared residuals of `y` on `x`.
fn ols(y: &Matrix, x: &Matrix) -> Result<(Matrix, Matrix)> {
    let beta = normal_equations(x, &vec![1.0; x.nrows()], &flat(y));
    let e2 = squared_residuals(y, x, &beta)?.1;
    Ok((beta, e2))
}

/// `[a, b] = arch_fit(y, x, p, iter, gamma, a0, b0)`: fits `y = x b + e` with conditional variance
/// `h_t = a_0 + sum_{j=1..p} a_j e_{t-j}^2` by `iter` scoring steps of size `gamma`.
///
/// With `f = e^2/h - 1`, each step first updates `b` by a regression over `t <= n - p` with weights
/// `r2_t = 1/h_t + 2 e_t^2 sum_j h_{t+j}^2` and scores
/// `s_t = 1/h_t - sum_j a_j f_{t+j} / h_{t+j}`, then `a` by the regression of `f` on the lag matrix
/// divided by `h`. The factor `h_{t+j}^2` matches the results of Octave 8.
pub fn arch_fit(y: &Matrix, x: &Matrix, p: usize, iter: usize, gamma: f64, start: Option<(&Matrix, &Matrix)>) -> Result<(Matrix, Matrix)> {
    let (y, x) = regression_args(y, x, "arch_fit")?;
    let n = y.nrows();
    if n == 1 {
        return err("arch_fit: Y must have more than one element");
    }
    let order = crate::scalar(p as f64);
    autoreg_matrix(&y, &order)?;
    let (mut a, mut b) = match start {
        Some((a, _)) if a.dim() != (p + 1, 1) => return invalid("arch_fit"),
        Some((a, b)) => (a.clone(), b.clone()),
        None => {
            let (b, e2) = ols(&y, &x)?;
            let mut a = Matrix::zeros((p + 1, 1));
            a[[0, 0]] = e2.sum() / (n as f64 - x.ncols() as f64);
            (a, b)
        }
    };
    let variance = |a: &Matrix, b: &Matrix| -> Result<_> {
        let (e, e2) = squared_residuals(&y, &x, b)?;
        let z = autoreg_matrix(&e2, &order)?;
        let h = flat(&ops::mul(&z, a)?);
        let f: Vec<f64> = h.iter().zip(&e2).map(|(h, e2)| e2 / h - 1.0).collect();
        Ok((e, z, h, f))
    };
    for _ in 0..iter {
        let (e, _, h, f) = variance(&a, &b)?;
        let (mut weights, mut score) = (vec![], vec![]);
        for t in 0..n - p {
            let r2 = 1.0 / h[t] + 2.0 * e[t] * e[t] * (1..=p).map(|j| h[t + j] * h[t + j]).sum::<f64>();
            let s = 1.0 / h[t] - (1..=p).map(|j| a[[j, 0]] * f[t + j] / h[t + j]).sum::<f64>();
            weights.push(r2.abs());
            score.push(e[t] * s * r2.signum());
        }
        b = b + gamma * normal_equations(&x, &weights, &score);
        let (_, z, h, f) = variance(&a, &b)?;
        let w: Vec<f64> = h.iter().map(|h| 1.0 / (h * h)).collect();
        let g: Vec<f64> = h.iter().zip(&f).map(|(h, f)| f / h).collect();
        a = a + gamma * normal_equations(&z, &w, &g);
    }
    Ok((a, b))
}

/// `[pval, lm] = arch_test(y, x, p)`: Lagrange multiplier test for ARCH(p) errors in the regression
/// of `y` on `x`. With `f = e^2/s^2 - 1`, `s^2 = e'e / (n - columns(x))` and the lag matrix `Z` of
/// `e^2`, `lm = f' Z (Z'Z)^-1 Z' f / 2` and `pval = 1 - chi2cdf(lm, p)`.
pub fn arch_test(y: &Matrix, x: &Matrix, p: usize) -> Result<(f64, f64)> {
    let (y, x) = regression_args(y, x, "arch_test")?;
    let e2 = ols(&y, &x)?.1;
    let variance = e2.sum() / (y.nrows() as f64 - x.ncols() as f64);
    let f = e2.mapv(|v| v / variance - 1.0);
    let z = autoreg_matrix(&e2, &crate::scalar(p as f64))?;
    let fitted = ops::mul(&z, &ols(&f, &z)?.0)?;
    let lm = (&fitted * &f).sum() / 2.0;
    Ok((1.0 - chi2cdf(lm, p as f64), lm))
}

/// `arma_rnd(a, b, v, t, n)`: `t` samples of `x_i = sum a_j x_{i-j} + e_i + sum b_j e_{i-j}` with
/// `e ~ N(0, v)`, started from zero. The first `min(n, length(a) + length(b))` values are dropped,
/// as Octave 8 does (its help text says `n`).
pub fn arma_rnd(a: &Matrix, b: &Matrix, v: &Matrix, t: &Matrix, n: Option<&Matrix>) -> Result<Matrix> {
    if a.nrows().min(a.ncols()) > 1 || b.nrows().min(b.ncols()) > 1 {
        return err("arma_rnd: A and B must not be matrices");
    }
    let v = scalar_arg(v, "arma_rnd: V must be a scalar")?;
    if v < 0.0 {
        return err("arma_rnd: V must not be negative");
    }
    let t = scalar_arg(t, "arma_rnd: T must be a scalar")?;
    let n = n.map_or(Ok(100.0), |n| scalar_arg(n, "arma_rnd: N must be a scalar"))?;
    if t.fract() != 0.0 || n.fract() != 0.0 || n.is_nan() || n < 0.0 {
        return err("arma_rnd: T and N must be integers, and N must not be negative");
    }
    let skip = n.min((a.len() + b.len()) as f64) as usize;
    let noise = col((0..skip + sample_count(t)?).map(|_| v.sqrt() * randn_f64()).collect());
    let ma = col(std::iter::once(1.0).chain(flat(b)).collect());
    let ar = col(std::iter::once(1.0).chain(flat(a).iter().map(|c| -c)).collect());
    let x = filter_state(&ma, &ar, &noise, None, Some(1))?.0;
    Ok(x.slice(ndarray::s![skip.., ..]).to_owned())
}

/// Functions with real results: name, minimum and maximum argument counts, and output count.
const SIGNATURES: &[(&str, usize, usize, usize)] = &[
    ("filter", 3, 5, 2),
    ("detrend", 1, 2, 1),
    ("blackman", 1, 2, 1),
    ("hamming", 1, 2, 1),
    ("hanning", 1, 2, 1),
    ("fftconv", 2, 3, 1),
    ("fftfilt", 2, 3, 1),
    ("filter2", 2, 3, 1),
    ("periodogram", 1, 5, 2),
    ("sinetone", 1, 4, 1),
    ("sinewave", 1, 3, 1),
    ("spencer", 1, 1, 1),
    ("synthesis", 2, 2, 1),
    ("spectral_adf", 1, 3, 1),
    ("spectral_xdf", 1, 3, 1),
    ("autoreg_matrix", 2, 2, 1),
    ("durbinlevinson", 1, 3, 2),
    ("yulewalker", 1, 1, 2),
    ("fractdiff", 2, 2, 1),
    ("hurst", 1, 1, 1),
    ("arch_fit", 3, 7, 2),
    ("arch_test", 3, 3, 2),
    ("arma_rnd", 4, 5, 1),
];

/// Checks the argument and output counts of a function in this module.
pub fn check_counts(name: &str, nargs: usize, nargout: usize) -> Result<()> {
    let Some(&(_, min, max, outs)) = SIGNATURES.iter().find(|s| s.0 == name) else { return Ok(()) };
    if nargs < min {
        return match name {
            "arch_test" if nargs > 0 => err("arch_test: 3 input arguments required"),
            _ => invalid(name),
        };
    }
    if nargs > max {
        return err(format!("{name}: function called with too many inputs"));
    }
    if nargout > outs {
        return err(format!("{name}: function called with too many outputs"));
    }
    if name == "periodogram" && nargout == 0 {
        return err("periodogram: plotting is not supported; use [Pxx, w] = periodogram (...)");
    }
    Ok(())
}

/// Name-based dispatcher used by [crate::builtin::call]. Returns `Ok(None)` for names or
/// argument forms this module does not implement.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    if !SIGNATURES.iter().any(|s| s.0 == name) {
        return Ok(None);
    }
    check_counts(name, args.len(), nargout)?;
    let complex = |i: usize| CMatrix::from_real(args[i].clone());
    let two = |(a, b): (Matrix, f64)| vec![a, crate::scalar(b)];
    let mut out = match name {
        "filter" => {
            let (y, sf) = filter_state(&args[0], &args[1], &args[2], opt(args, 3), filter_dim_arg(args.get(4))?)?;
            vec![y, sf]
        }
        "detrend" => vec![detrend(&args[0], args.get(1).map_or(Ok(1), detrend_order)?)],
        "blackman" | "hamming" | "hanning" => {
            let window = window(name, &args[0], false)?;
            if args.len() == 2 {
                window_periodic(name, "")?;
            }
            vec![window]
        }
        "fftconv" => {
            let y = fftconv(&args[0], &args[1])?;
            args.get(2).map(|n| scalar_arg(n, "fftconv: N must be a scalar")).transpose()?;
            vec![y]
        }
        "fftfilt" => {
            let n = args.get(2).map(|n| scalar_arg(n, "fftfilt: N has to be a scalar")).transpose()?;
            vec![fftfilt(&args[0], &args[1], n)?]
        }
        "filter2" => vec![filter2(&args[0], &args[1], if args.len() == 3 { "" } else { "same" })?],
        "periodogram" if args.len() == 5 => return invalid(name),
        "periodogram" => {
            let (p, w) = periodogram(&complex(0), opt(args, 1), opt(args, 2), opt(args, 3), None)?;
            vec![p, w]
        }
        "sinetone" => {
            let defaults = [8000.0, 1.0, 64.0].map(crate::scalar);
            let get = |i: usize| args.get(i).unwrap_or(&defaults[i - 1]);
            vec![sinetone(&args[0], get(1), get(2), get(3))?]
        }
        "sinewave" => {
            let msg = "sinewave: M, N, and D must be scalars";
            let m = scalar_arg(&args[0], msg)?;
            let get = |i: usize, default: f64| args.get(i).map_or(Ok(default), |v| scalar_arg(v, msg));
            vec![sinewave(m, get(1, m)?, get(2, 0.0)?)?]
        }
        "spencer" => vec![spencer(&args[0])?],
        "synthesis" => vec![synthesis(&complex(0), &args[1])?],
        "spectral_adf" | "spectral_xdf" if args.len() > 1 => return err(format!("{name}: WIN must be a string")),
        "spectral_adf" => vec![spectral_adf(&args[0], LagWindow::Triangle, None)?],
        "spectral_xdf" => vec![spectral_xdf(&args[0], LagWindow::Triangle, None)?],
        "autoreg_matrix" => vec![autoreg_matrix(&args[0], &args[1])?],
        "durbinlevinson" => two(match args {
            [c] => durbinlevinson(c, None)?,
            [c, phi, v] => durbinlevinson(c, Some((phi, scalar_arg(v, "durbinlevinson: OLDV must be a scalar")?)))?,
            _ => return invalid(name),
        }),
        "yulewalker" => two(yulewalker(&args[0])?),
        "fractdiff" => vec![fractdiff(&args[0], &args[1])?],
        "hurst" => vec![hurst(&args[0])?],
        "arch_fit" => {
            if args.len() == 6 {
                return invalid(name);
            }
            let p = scalar_arg(&args[2], "arch_fit: P must be a scalar")?;
            if p != 0.0 && !is_count(p) {
                return err("arch_fit: P must be a non-negative integer");
            }
            let iter = args.get(3).map_or(50.0, |m| m.iter().next().copied().unwrap_or(0.0));
            let gamma = args.get(4).map_or(Ok(0.1), |g| scalar_arg(g, "arch_fit: GAMMA must be a scalar"))?;
            let start = args.get(6).map(|b| (&args[5], b));
            let (a, b) = arch_fit(&args[0], &args[1], p as usize, iter.clamp(0.0, 1e9) as usize, gamma, start)?;
            vec![a, b]
        }
        "arch_test" => {
            let p = count(&args[2], "arch_test: P must be a positive integer")?;
            let (pval, lm) = arch_test(&args[0], &args[1], p)?;
            vec![crate::scalar(pval), crate::scalar(lm)]
        }
        _ => vec![arma_rnd(&args[0], &args[1], &args[2], &args[3], args.get(4))?],
    };
    out.truncate(nargout.max(1));
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, scalar};

    fn close(a: &Matrix, b: &Matrix) {
        assert_eq!(a.dim(), b.dim());
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-8), "{a} != {b}");
    }

    #[test]
    fn fft2_round_trips_with_padding() {
        let x = CMatrix::from_real(array![[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]]);
        let f = fft2(&x, (3, 4), false).unwrap();
        assert!((f.re[[0, 0]] - 22.0).abs() < 1e-12);
        let back = fft2(&f, (3, 4), true).unwrap();
        assert!(back.is_real());
        close(&back.re.slice(ndarray::s![..2, ..3]).to_owned(), &x.re);
    }

    #[test]
    fn long_convolutions_match_the_direct_sum() {
        let (a, b): (Vec<f64>, Vec<f64>) = ((0..300).map(|i| (i as f64).sin()).collect(), (0..200).map(|i| (i % 7) as f64).collect());
        let fast = convolve(&a, &b).unwrap();
        for n in [0, 150, 498] {
            let direct: f64 = (0..200).filter(|k| *k <= n && n - k < 300).map(|k| a[n - k] * b[k]).sum();
            assert!((fast[n] - direct).abs() < 1e-9);
        }
    }

    #[test]
    fn filtering_in_pieces_equals_filtering_at_once() {
        let (b, a) = (row(vec![1.0, 2.0, 3.0]), row(vec![2.0, 0.5]));
        let x = array![[1.0, 4.0], [2.0, -1.0], [3.0, 0.5], [4.0, 9.0]];
        let (all, end) = filter_state(&b, &a, &x, None, None).unwrap();
        let part = |r: std::ops::Range<usize>| x.slice(ndarray::s![r, ..]).to_owned();
        let (y1, s) = filter_state(&b, &a, &part(0..1), None, Some(1)).unwrap();
        let (y2, s) = filter_state(&b, &a, &part(1..4), Some(&s), None).unwrap();
        close(&crate::vcat(&[y1, y2]).unwrap(), &all);
        close(&s, &end);
    }

    #[test]
    fn detrend_removes_high_order_polynomials() {
        let x = Matrix::from_shape_fn((200, 1), |(i, _)| ((i as f64) / 50.0).powi(6));
        assert!(detrend(&x, 6).iter().all(|v| v.abs() < 1e-8));
        assert!(detrend(&x, 3).iter().any(|v| v.abs() > 1e-3));
    }

    #[test]
    fn arch_test_matches_reference_values() {
        // Octave 8.4 arch_test, with chi2cdf supplied as gammainc (x/2, n/2).
        let y = row(vec![1.2, -0.5, 2.0, 0.3, -1.1, 0.7, 1.9, -0.4, 0.8, -2.0, 0.6, 1.5, 0.2, -0.9, 1.1, 0.4, -1.6, 0.5, 2.2, -0.3]);
        for (x, p, pval, lm) in [(1.0, 1, 0.0510186905895, 3.80765961649), (1.0, 2, 0.148804881104, 3.81023870801), (3.0, 4, 0.631661375181, 2.57273016835)] {
            let (a, b) = arch_test(&y, &scalar(x), p).unwrap();
            assert!((a - pval).abs() < 1e-9 && (b - lm).abs() < 1e-9, "{a} {b}");
        }
    }

    #[test]
    fn arma_rnd_has_the_model_variance() {
        let none = Matrix::zeros((0, 0));
        let x = arma_rnd(&scalar(0.5), &none, &scalar(4.0), &scalar(40000.0), None).unwrap();
        let var = x.iter().map(|v| v * v).sum::<f64>() / 40000.0;
        assert!((var - 4.0 / 0.75).abs() < 0.4, "{var}");
        assert!(arma_rnd(&scalar(0.5), &scalar(0.2), &scalar(0.0), &scalar(5.0), None).unwrap().iter().all(|v| *v == 0.0));
    }

    #[test]
    fn names_reject_empty_calls() {
        for (name, ..) in SIGNATURES {
            let message = dispatch(name, &[], 1).unwrap_err().to_string();
            assert!(message.contains(&format!("Invalid call to {name}")), "{message}");
        }
    }
}
