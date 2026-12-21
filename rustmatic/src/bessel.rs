//! Bessel functions of real order and Airy functions for real arguments.
//!
//! The Bessel functions `J_nu`, `Y_nu` solve Bessel's equation
//! `x^2 y'' + x y' + (x^2 - nu^2) y = 0`, and the modified Bessel functions `I_nu`, `K_nu`
//! solve the modified equation `x^2 y'' + x y' - (x^2 + nu^2) y = 0`.
//!
//! Evaluation follows Temme's method: for `x < 2` the functions of order `|mu| <= 1/2` are
//! summed from Temme's series, for larger `x` Steed's continued fraction (CF2) is used. The
//! ratio `J'_nu/J_nu` (or `I'_nu/I_nu`) from the continued fraction CF1 drives a stable
//! backward recurrence, while `Y` and `K` are obtained by stable forward recurrence. For very
//! large arguments (`x >= 50` and `nu^2 <= 2x`) Hankel's asymptotic expansions are used, and
//! for `x >= 50`, `nu <= x` the forward recurrence is started from them.
//!
//! Results that would be complex (for example `bessely` for `x < 0`) are reported as errors,
//! because the core numeric type is a real matrix.

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result};
use std::f64::consts::PI;

const EPS: f64 = f64::EPSILON;
const FPMIN: f64 = 1e-300;
const BIG: f64 = 1e250;
const MAXIT: usize = 10_000_000;
const SQRT3: f64 = 1.732_050_807_568_877_2;
/// `Ai(0) = 3^(-2/3) / Gamma(2/3)`.
const AI0: f64 = 0.355_028_053_887_817_2;
/// `-Ai'(0) = 3^(-1/3) / Gamma(1/3)`.
const AIP0: f64 = 0.258_819_403_792_806_8;

/// Taylor coefficients `c_k` of `1/Gamma(z) = sum_k c_k z^k` (Abramowitz & Stegun 6.1.34),
/// stored from `c_1`; hence `1/Gamma(1 + mu) = sum_i COEF[i] mu^i`.
#[allow(clippy::approx_constant)]
const INV_GAMMA_COEF: [f64; 26] = [
    1.0,
    0.577_215_664_901_532_9,
    -0.655_878_071_520_253_8,
    -0.042_002_635_034_095_2,
    0.166_538_611_382_291_5,
    -0.042_197_734_555_544_3,
    -0.009_621_971_527_877,
    0.007_218_943_246_663,
    -0.001_165_167_591_859_1,
    -0.000_215_241_674_114_9,
    0.000_128_050_282_388_2,
    -0.000_020_134_854_780_7,
    -0.000_001_250_493_482_1,
    0.000_001_133_027_232,
    -0.000_000_205_633_841_7,
    0.000_000_006_116_095,
    0.000_000_005_002_007_5,
    -0.000_000_001_181_274_6,
    0.000_000_000_104_342_7,
    0.000_000_000_007_782_3,
    -0.000_000_000_003_696_8,
    0.000_000_000_000_51,
    -0.000_000_000_000_020_6,
    -0.000_000_000_000_005_4,
    0.000_000_000_000_001_4,
    0.000_000_000_000_000_1,
];

/// Dispatches the builtins implemented in this module. Returns `Ok(None)` for other names.
///
/// Handled names: `besselj`, `bessely`, `besseli`, `besselk` (`F(alpha, x[, opt])`, with an
/// optional second output `ierr`), `besselh` (always an error, its result is complex) and
/// `airy` (`airy(z)`, `airy(k, z[, opt])`, with optional `ierr`).
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let kind = match name {
        "besselj" => Kind::J,
        "bessely" => Kind::Y,
        "besseli" => Kind::I,
        "besselk" => Kind::K,
        "besselh" => {
            if !(2..=4).contains(&args.len()) {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            if nargout > 2 {
                return Err(too_many_outputs(name));
            }
            return Err(complex_error(name));
        }
        "airy" => return airy_dispatch(args, nargout).map(Some),
        _ => return Ok(None),
    };
    if !(2..=3).contains(&args.len()) {
        return Err(Error::new(format!("Invalid call to {name}")));
    }
    if nargout > 2 {
        return Err(too_many_outputs(name));
    }
    let scaled = match args.get(2) {
        Some(opt) => option_flag(name, opt)?,
        None => false,
    };
    let (nu, x) = conform(name, &args[0], &args[1])?;
    let mut out = Matrix::zeros(nu.dim());
    let mut ierr = Matrix::zeros(nu.dim());
    for ((o, e), (&n, &v)) in out
        .iter_mut()
        .zip(ierr.iter_mut())
        .zip(nu.iter().zip(x.iter()))
    {
        let r = match kind {
            Kind::J => j_value(n, v),
            Kind::Y => y_value(n, v),
            Kind::I => i_value(n, v, scaled),
            Kind::K => k_value(n, v, scaled),
        }
        .ok_or_else(|| complex_error(name))?;
        *o = r;
        *e = ierr_code(r, n.is_nan() || v.is_nan());
    }
    Ok(Some(outputs(out, ierr, nargout)))
}

#[derive(Clone, Copy)]
enum Kind {
    J,
    Y,
    I,
    K,
}

fn too_many_outputs(name: &str) -> Error {
    Error::new(format!("{name}: function called with too many outputs"))
}

fn complex_error(name: &str) -> Error {
    Error::new(format!("{name}: complex results are not supported"))
}

fn outputs(out: Matrix, ierr: Matrix, nargout: usize) -> Vec<Matrix> {
    if nargout >= 2 {
        vec![out, ierr]
    } else {
        vec![out]
    }
}

/// AMOS-style error flag: 2 for overflow (infinite result), 5 for a failed evaluation.
fn ierr_code(r: f64, nan_input: bool) -> f64 {
    if r.is_infinite() {
        2.0
    } else if r.is_nan() && !nan_input {
        5.0
    } else {
        0.0
    }
}

fn option_flag(name: &str, opt: &Matrix) -> Result<bool> {
    let v =
        crate::as_scalar(opt).map_err(|_| Error::new(format!("{name}: OPT must be a scalar")))?;
    Ok(v != 0.0)
}

/// Expands `nu` and `x` to a common shape following Octave's rules: a scalar matches anything,
/// a row vector of orders and a column vector of arguments produce a table, otherwise the
/// sizes must agree.
fn conform(name: &str, nu: &Matrix, x: &Matrix) -> Result<(Matrix, Matrix)> {
    if nu.len() == 1 {
        Ok((Matrix::from_elem(x.dim(), nu[[0, 0]]), x.clone()))
    } else if x.len() == 1 {
        Ok((nu.clone(), Matrix::from_elem(nu.dim(), x[[0, 0]])))
    } else if nu.nrows() == 1 && x.ncols() == 1 && nu.dim() != x.dim() {
        let (m, n) = (x.nrows(), nu.ncols());
        Ok((
            Matrix::from_shape_fn((m, n), |(_, j)| nu[[0, j]]),
            Matrix::from_shape_fn((m, n), |(i, _)| x[[i, 0]]),
        ))
    } else if nu.dim() == x.dim() {
        Ok((nu.clone(), x.clone()))
    } else {
        Err(Error::new(format!(
            "{name}: the sizes of ALPHA and X must conform"
        )))
    }
}

fn airy_dispatch(args: &[Matrix], nargout: usize) -> Result<Vec<Matrix>> {
    if !(1..=3).contains(&args.len()) {
        return Err(Error::new("Invalid call to airy"));
    }
    if nargout > 2 {
        return Err(too_many_outputs("airy"));
    }
    let (k, z) = if args.len() == 1 {
        (0, &args[0])
    } else {
        let k = crate::as_scalar(&args[0])
            .ok()
            .filter(|k| [0.0, 1.0, 2.0, 3.0].contains(k))
            .ok_or_else(|| Error::new("airy: K must be an integer value"))?;
        (k as u32, &args[1])
    };
    let scaled = match args.get(2) {
        Some(opt) => option_flag("airy", opt)?,
        None => false,
    };
    let mut out = Matrix::zeros(z.dim());
    let mut ierr = Matrix::zeros(z.dim());
    for ((o, e), &v) in out.iter_mut().zip(ierr.iter_mut()).zip(z.iter()) {
        let r = airy_value(k, v, scaled).ok_or_else(|| complex_error("airy"))?;
        *o = r;
        *e = ierr_code(r, v.is_nan());
    }
    Ok(outputs(out, ierr, nargout))
}

/// Bessel function of the first kind `J_nu(x)` for real order `nu` and real `x`.
///
/// `J_nu` is the solution of Bessel's equation `x^2 y'' + x y' + (x^2 - nu^2) y = 0` that is
/// regular at the origin: `J_nu(x) = sum_k (-1)^k (x/2)^(2k+nu) / (k! Gamma(k+nu+1))`.
/// Returns NaN where the true value is complex (non-integer `nu` with `x < 0`).
pub fn besselj_scalar(nu: f64, x: f64) -> f64 {
    j_value(nu, x).unwrap_or(f64::NAN)
}

/// Bessel function of the second kind (Weber/Neumann function) `Y_nu(x)`.
///
/// `Y_nu` is the second, singular solution of `x^2 y'' + x y' + (x^2 - nu^2) y = 0`, defined by
/// `Y_nu = (J_nu cos(nu pi) - J_-nu) / sin(nu pi)` (a limit for integer `nu`).
/// Returns NaN where the true value is complex (`x < 0`).
pub fn bessely_scalar(nu: f64, x: f64) -> f64 {
    y_value(nu, x).unwrap_or(f64::NAN)
}

/// Modified Bessel function of the first kind `I_nu(x)`.
///
/// `I_nu` solves the modified Bessel equation `x^2 y'' + x y' - (x^2 + nu^2) y = 0`, with
/// `I_nu(x) = sum_k (x/2)^(2k+nu) / (k! Gamma(k+nu+1))`. Returns NaN where the true value is
/// complex (non-integer `nu` with `x < 0`).
pub fn besseli_scalar(nu: f64, x: f64) -> f64 {
    i_value(nu, x, false).unwrap_or(f64::NAN)
}

/// Exponentially scaled modified Bessel function of the first kind, `exp(-|x|) I_nu(x)`.
///
/// See [`besseli_scalar`]; the scaling keeps the result finite for large `|x|`.
pub fn besseli_scaled_scalar(nu: f64, x: f64) -> f64 {
    i_value(nu, x, true).unwrap_or(f64::NAN)
}

/// Modified Bessel function of the second kind (Macdonald function) `K_nu(x)`.
///
/// `K_nu` is the solution of `x^2 y'' + x y' - (x^2 + nu^2) y = 0` that decays as `x -> inf`,
/// `K_nu = pi/2 (I_-nu - I_nu) / sin(nu pi)`. Returns NaN where the true value is complex
/// (`x < 0`).
pub fn besselk_scalar(nu: f64, x: f64) -> f64 {
    k_value(nu, x, false).unwrap_or(f64::NAN)
}

/// Exponentially scaled modified Bessel function of the second kind, `exp(x) K_nu(x)`.
///
/// See [`besselk_scalar`]; the scaling avoids underflow for large `x`.
pub fn besselk_scaled_scalar(nu: f64, x: f64) -> f64 {
    k_value(nu, x, true).unwrap_or(f64::NAN)
}

/// Airy functions for real `z`: `k = 0` gives `Ai(z)`, `1` gives `Ai'(z)`, `2` gives `Bi(z)` and
/// `3` gives `Bi'(z)`.
///
/// `Ai` and `Bi` are the independent solutions of Airy's equation `w'' - z w = 0`, with
/// `Ai(z) -> 0` as `z -> inf`. Returns NaN for `k > 3`.
pub fn airy_scalar(k: u32, z: f64) -> f64 {
    airy_value(k, z, false).unwrap_or(f64::NAN)
}

/// Scaled Airy functions: `Ai(z)`, `Ai'(z)` multiplied by `exp(2/3 z^(3/2))` and `Bi(z)`,
/// `Bi'(z)` multiplied by `exp(-|Re(2/3 z^(3/2))|)`.
///
/// See [`airy_scalar`]. Returns NaN where the scaled value is complex (`k <= 1` and `z < 0`)
/// or for `k > 3`.
pub fn airy_scaled_scalar(k: u32, z: f64) -> f64 {
    airy_value(k, z, true).unwrap_or(f64::NAN)
}

fn is_integer(v: f64) -> bool {
    v == v.round()
}

fn is_odd_integer(v: f64) -> bool {
    (v.abs() % 2.0) == 1.0
}

/// `sin(pi v)` with exact zeros at the integers.
fn sin_pi(v: f64) -> f64 {
    let r = v.rem_euclid(2.0);
    let (r, sign) = if r >= 1.0 { (r - 1.0, -1.0) } else { (r, 1.0) };
    let r = if r > 0.5 { 1.0 - r } else { r };
    if r == 0.0 { 0.0 } else { sign * (PI * r).sin() }
}

/// `cos(pi v)` with exact zeros at the half-integers.
fn cos_pi(v: f64) -> f64 {
    let r = v.rem_euclid(2.0);
    let (r, sign) = if r >= 1.0 { (r - 1.0, -1.0) } else { (r, 1.0) };
    if r == 0.5 {
        0.0
    } else if r < 0.5 {
        sign * (PI * r).cos()
    } else {
        -sign * (PI * (1.0 - r)).cos()
    }
}

/// `a u + b v`, skipping terms whose coefficient is exactly zero so that infinities in the
/// unused term do not produce NaN.
fn combine(a: f64, u: f64, b: f64, v: f64) -> f64 {
    match (a == 0.0, b == 0.0) {
        (true, true) => 0.0,
        (true, false) => b * v,
        (false, true) => a * u,
        (false, false) => a * u + b * v,
    }
}

fn j_value(nu: f64, x: f64) -> Option<f64> {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return Some(f64::NAN);
    }
    let a = nu.abs();
    if is_integer(nu) {
        let (j, _) = jy_nonneg(a, x.abs());
        let odd = is_odd_integer(nu);
        let flip = odd && ((nu < 0.0) != (x < 0.0));
        return Some(if flip { -j } else { j });
    }
    if x < 0.0 {
        return None;
    }
    let (j, y) = jy_nonneg(a, x);
    if nu >= 0.0 {
        Some(j)
    } else {
        Some(combine(cos_pi(a), j, -sin_pi(a), y))
    }
}

fn y_value(nu: f64, x: f64) -> Option<f64> {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return Some(f64::NAN);
    }
    if x < 0.0 {
        return None;
    }
    let a = nu.abs();
    let (j, y) = jy_nonneg(a, x);
    if nu >= 0.0 {
        Some(y)
    } else if is_integer(nu) {
        Some(if is_odd_integer(nu) { -y } else { y })
    } else {
        Some(combine(sin_pi(a), j, cos_pi(a), y))
    }
}

fn i_value(nu: f64, x: f64, scaled: bool) -> Option<f64> {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return Some(f64::NAN);
    }
    let a = nu.abs();
    let ax = x.abs();
    if is_integer(nu) {
        let (is, _) = ik_nonneg(a, ax);
        let v = if scaled { is } else { unscale_i(is, ax) };
        return Some(if x < 0.0 && is_odd_integer(nu) { -v } else { v });
    }
    if x < 0.0 {
        return None;
    }
    let (is, ks) = ik_nonneg(a, x);
    if nu >= 0.0 {
        return Some(if scaled { is } else { unscale_i(is, x) });
    }
    // I_{-a} = I_a + (2/pi) sin(a pi) K_a
    let s = 2.0 / PI * sin_pi(a);
    Some(if scaled {
        is + s * scale_down(ks, 2.0 * x)
    } else {
        unscale_i(is, x) + s * scale_down(ks, x)
    })
}

fn k_value(nu: f64, x: f64, scaled: bool) -> Option<f64> {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return Some(f64::NAN);
    }
    if x < 0.0 {
        return None;
    }
    let (_, ks) = ik_nonneg(nu.abs(), x);
    Some(if scaled || x == 0.0 {
        ks
    } else {
        scale_down(ks, x)
    })
}

/// `v * exp(t)` computed in two halves to avoid premature overflow.
fn unscale_i(v: f64, t: f64) -> f64 {
    if t == 0.0 || v == 0.0 {
        return v;
    }
    let h = (0.5 * t).exp();
    v * h * h
}

/// `v * exp(-t)` computed in two halves to avoid premature underflow.
fn scale_down(v: f64, t: f64) -> f64 {
    if t == 0.0 || v == 0.0 {
        return v;
    }
    let h = (-0.5 * t).exp();
    v * h * h
}

/// `(J_nu(x), Y_nu(x))` for `nu >= 0` and `x >= 0` (including `x = inf`).
fn jy_nonneg(nu: f64, x: f64) -> (f64, f64) {
    if x == 0.0 {
        (if nu == 0.0 { 1.0 } else { 0.0 }, f64::NEG_INFINITY)
    } else if x.is_infinite() {
        (0.0, 0.0)
    } else if use_asymptotic(nu, x) {
        hankel_jy(nu, x)
    } else if x >= ASYMPTOTIC_MIN_X && nu <= x {
        // In the oscillatory region forward recurrence is stable for both J and Y; start it
        // from Hankel's expansion at the fractional order (avoids CF1's slow convergence).
        let mu = nu.fract();
        let (mut j0, mut y0) = hankel_jy(mu, x);
        let (mut j1, mut y1) = hankel_jy(mu + 1.0, x);
        for k in 1..=(nu - mu) as usize {
            let c = 2.0 * (mu + k as f64) / x;
            (j0, j1) = (j1, c * j1 - j0);
            (y0, y1) = (y1, c * y1 - y0);
        }
        (j0, y0)
    } else {
        jy_temme(nu, x)
    }
}

/// `(exp(-x) I_nu(x), exp(x) K_nu(x))` for `nu >= 0` and `x >= 0` (including `x = inf`).
fn ik_nonneg(nu: f64, x: f64) -> (f64, f64) {
    if x == 0.0 {
        (if nu == 0.0 { 1.0 } else { 0.0 }, f64::INFINITY)
    } else if x.is_infinite() {
        (0.0, 0.0)
    } else if use_asymptotic(nu, x) {
        hankel_ik(nu, x)
    } else {
        ik_temme(nu, x)
    }
}

const ASYMPTOTIC_MIN_X: f64 = 50.0;

/// Hankel's expansions reach full precision when `x >= 50` and `nu^2 <= 2x`: every term is then
/// bounded by `prod_j max(1/j, j/(2x))`, which drops below 1e-17 before the series diverges.
fn use_asymptotic(nu: f64, x: f64) -> bool {
    x >= ASYMPTOTIC_MIN_X && nu * nu <= 2.0 * x
}

/// `(gam1, gam2, 1/Gamma(1+mu), 1/Gamma(1-mu))` for `|mu| <= 1/2`, where
/// `gam1 = (1/Gamma(1-mu) - 1/Gamma(1+mu)) / (2 mu)` and
/// `gam2 = (1/Gamma(1-mu) + 1/Gamma(1+mu)) / 2`.
fn temme_gammas(mu: f64) -> (f64, f64, f64, f64) {
    let c = &INV_GAMMA_COEF;
    let m2 = mu * mu;
    let odd = c
        .iter()
        .skip(1)
        .step_by(2)
        .rev()
        .fold(0.0, |acc, &ci| acc * m2 + ci);
    let even = c
        .iter()
        .step_by(2)
        .rev()
        .fold(0.0, |acc, &ci| acc * m2 + ci);
    (-odd, even, even + mu * odd, even - mu * odd)
}

/// Temme/Steed evaluation of `(J_nu(x), Y_nu(x))` for `nu >= 0`, finite `x > 0`.
fn jy_temme(nu: f64, x: f64) -> (f64, f64) {
    let nl = if x < 2.0 {
        (nu + 0.5).floor() as usize
    } else {
        (nu - x + 1.5).floor().max(0.0) as usize
    };
    let mu = nu - nl as f64;
    let mu2 = mu * mu;
    let xi = 1.0 / x;
    let xi2 = 2.0 * xi;
    let w = xi2 / PI;

    // CF1: h = J'_nu / J_nu by the modified Lentz method; isign tracks the sign of J_nu.
    let mut isign = 1.0;
    let mut h = (nu * xi).max(FPMIN);
    let mut b = xi2 * nu;
    let mut d = 0.0;
    let mut c = h;
    let mut converged = false;
    for _ in 0..MAXIT {
        b += xi2;
        d = b - d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b - 1.0 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = c * d;
        h *= del;
        if d < 0.0 {
            isign = -isign;
        }
        if (del - 1.0).abs() < EPS {
            converged = true;
            break;
        }
    }
    if !converged {
        return (f64::NAN, f64::NAN);
    }

    // Backward recurrence from nu down to mu with unnormalised values.
    let mut rjl = isign;
    let mut rjpl = h * rjl;
    let mut rjl1 = rjl;
    for l in 0..nl {
        // Recompute the coefficient each step; accumulating it loses accuracy near x ~ nu.
        let mut fact = (nu - l as f64) * xi;
        let t = fact * rjl + rjpl;
        fact = (nu - l as f64 - 1.0) * xi;
        rjpl = fact * t - rjl;
        rjl = t;
        if rjl.abs() > BIG {
            rjl /= BIG;
            rjpl /= BIG;
            rjl1 /= BIG;
        }
    }
    if rjl == 0.0 {
        rjl = EPS;
    }
    let f = rjpl / rjl;

    let (rjmu, mut rymu, mut ry1);
    if x < 2.0 {
        let x2 = 0.5 * x;
        let pimu = PI * mu;
        let fact = if pimu.abs() < EPS {
            1.0
        } else {
            pimu / pimu.sin()
        };
        let d = -x2.ln();
        let e = mu * d;
        let fact2 = if e.abs() < EPS { 1.0 } else { e.sinh() / e };
        let (gam1, gam2, gampl, gammi) = temme_gammas(mu);
        let mut ff = 2.0 / PI * fact * (gam1 * e.cosh() + gam2 * fact2 * d);
        let e = e.exp();
        let mut p = e / (gampl * PI);
        let mut q = 1.0 / (e * PI * gammi);
        let pimu2 = 0.5 * pimu;
        let fact3 = if pimu2.abs() < EPS {
            1.0
        } else {
            pimu2.sin() / pimu2
        };
        let r = PI * pimu2 * fact3 * fact3;
        let mut c = 1.0;
        let d = -x2 * x2;
        let mut sum = ff + r * q;
        let mut sum1 = p;
        let mut i = 1.0;
        loop {
            ff = (i * ff + p + q) / (i * i - mu2);
            c *= d / i;
            p /= i - mu;
            q /= i + mu;
            let del = c * (ff + r * q);
            sum += del;
            let del1 = c * p - i * del;
            sum1 += del1;
            if del.abs() < (1.0 + sum.abs()) * EPS || i > 1e4 {
                break;
            }
            i += 1.0;
        }
        rymu = -sum;
        ry1 = -sum1 * xi2;
        let rymup = mu * xi * rymu - ry1;
        rjmu = w / (rymup - f * rymu);
    } else {
        // CF2 (Steed): p + iq = (J' + iY') / (J + iY).
        let mut a = 0.25 - mu2;
        let mut p = -0.5 * xi;
        let mut q = 1.0;
        let br = 2.0 * x;
        let mut bi = 2.0;
        let mut fct = a * xi / (p * p + q * q);
        let mut cr = br + q * fct;
        let mut ci = bi + p * fct;
        let mut den = br * br + bi * bi;
        let mut dr = br / den;
        let mut di = -bi / den;
        let mut dlr = cr * dr - ci * di;
        let mut dli = cr * di + ci * dr;
        let mut temp = p * dlr - q * dli;
        q = p * dli + q * dlr;
        p = temp;
        let mut i = 2.0;
        while i < MAXIT as f64 {
            a += 2.0 * (i - 1.0);
            bi += 2.0;
            dr = a * dr + br;
            di = a * di + bi;
            if dr.abs() + di.abs() < FPMIN {
                dr = FPMIN;
            }
            fct = a / (cr * cr + ci * ci);
            cr = br + cr * fct;
            ci = bi - ci * fct;
            if cr.abs() + ci.abs() < FPMIN {
                cr = FPMIN;
            }
            den = dr * dr + di * di;
            dr /= den;
            di /= -den;
            dlr = cr * dr - ci * di;
            dli = cr * di + ci * dr;
            temp = p * dlr - q * dli;
            q = p * dli + q * dlr;
            p = temp;
            if (dlr - 1.0).abs() + dli.abs() < EPS {
                break;
            }
            i += 1.0;
        }
        let gam = (p - f) / q;
        rjmu = (w / ((p - f) * gam + q)).sqrt().copysign(rjl);
        rymu = rjmu * gam;
        let rymup = rymu * (p + q / gam);
        ry1 = mu * xi * rymu - rymup;
    }
    let rj = rjl1 * (rjmu / rjl);
    for i in 1..=nl {
        let t = (mu + i as f64) * xi2 * ry1 - rymu;
        rymu = ry1;
        ry1 = t;
        if !ry1.is_finite() {
            // Y grows monotonically here; once it overflows the target order overflows too.
            rymu = if i == nl { rymu } else { ry1 };
            break;
        }
    }
    (rj, rymu)
}

/// Temme/Steed evaluation of `(exp(-x) I_nu(x), exp(x) K_nu(x))` for `nu >= 0`, finite `x > 0`.
fn ik_temme(nu: f64, x: f64) -> (f64, f64) {
    let nl = (nu + 0.5).floor() as usize;
    let mu = nu - nl as f64;
    let mu2 = mu * mu;
    let xi = 1.0 / x;
    let xi2 = 2.0 * xi;

    // CF1: h = I'_nu / I_nu.
    let mut h = (nu * xi).max(FPMIN);
    let mut b = xi2 * nu;
    let mut d = 0.0;
    let mut c = h;
    let mut converged = false;
    for _ in 0..MAXIT {
        b += xi2;
        d = 1.0 / (b + d);
        c = b + 1.0 / c;
        let del = c * d;
        h *= del;
        if (del - 1.0).abs() < EPS {
            converged = true;
            break;
        }
    }
    if !converged {
        return (f64::NAN, f64::NAN);
    }

    let mut ril = 1.0;
    let mut ripl = h;
    let mut ril1 = 1.0;
    for l in 0..nl {
        // Recompute the coefficient each step; accumulating it loses accuracy near x ~ nu.
        let mut fact = (nu - l as f64) * xi;
        let t = fact * ril + ripl;
        fact = (nu - l as f64 - 1.0) * xi;
        ripl = fact * t + ril;
        ril = t;
        if ril.abs() > BIG {
            ril /= BIG;
            ripl /= BIG;
            ril1 /= BIG;
        }
    }
    let f = ripl / ril;

    // K_mu and K_{mu+1}, scaled by exp(x).
    let (mut rkmu, mut rk1);
    if x < 2.0 {
        let x2 = 0.5 * x;
        let pimu = PI * mu;
        let fact = if pimu.abs() < EPS {
            1.0
        } else {
            pimu / pimu.sin()
        };
        let d = -x2.ln();
        let e = mu * d;
        let fact2 = if e.abs() < EPS { 1.0 } else { e.sinh() / e };
        let (gam1, gam2, gampl, gammi) = temme_gammas(mu);
        let mut ff = fact * (gam1 * e.cosh() + gam2 * fact2 * d);
        let mut sum = ff;
        let e = e.exp();
        let mut p = 0.5 * e / gampl;
        let mut q = 0.5 / (e * gammi);
        let mut c = 1.0;
        let d = x2 * x2;
        let mut sum1 = p;
        let mut i = 1.0;
        loop {
            ff = (i * ff + p + q) / (i * i - mu2);
            c *= d / i;
            p /= i - mu;
            q /= i + mu;
            let del = c * ff;
            sum += del;
            let del1 = c * (p - i * ff);
            sum1 += del1;
            if del.abs() < sum.abs() * EPS || i > 1e4 {
                break;
            }
            i += 1.0;
        }
        let ex = x.exp();
        rkmu = sum * ex;
        rk1 = sum1 * xi2 * ex;
    } else {
        let mut b = 2.0 * (1.0 + x);
        let mut d = 1.0 / b;
        let mut h = d;
        let mut delh = d;
        let mut q1 = 0.0;
        let mut q2 = 1.0;
        let a1 = 0.25 - mu2;
        let mut q = a1;
        let mut c = a1;
        let mut a = -a1;
        let mut s = 1.0 + q * delh;
        let mut i = 2.0;
        while i < MAXIT as f64 {
            a -= 2.0 * (i - 1.0);
            c = -a * c / i;
            let qnew = (q1 - b * q2) / a;
            q1 = q2;
            q2 = qnew;
            q += c * qnew;
            b += 2.0;
            d = 1.0 / (b + a * d);
            delh *= b * d - 1.0;
            h += delh;
            let dels = q * delh;
            s += dels;
            if (dels / s).abs() < EPS {
                break;
            }
            i += 1.0;
        }
        h *= a1;
        rkmu = (PI / (2.0 * x)).sqrt() / s;
        rk1 = rkmu * (mu + x + 0.5 - h) * xi;
    }
    let rkmup = mu * xi * rkmu - rk1;
    // Wronskian I K' - I' K = -1/x gives exp(-x) I_mu from the scaled K.
    let rimu = xi / (f * rkmu - rkmup);
    let ri = rimu * ril1 / ril;
    for i in 1..=nl {
        let t = (mu + i as f64) * xi2 * rk1 + rkmu;
        rkmu = rk1;
        rk1 = t;
    }
    (ri, rkmu)
}

/// Terms `a_k(nu) / x^k` of Hankel's asymptotic expansions, `a_0 = 1`, summed by `f(k, term)`.
fn hankel_series(nu: f64, x: f64, mut f: impl FnMut(usize, f64)) {
    let m = 4.0 * nu * nu;
    let mut term: f64 = 1.0;
    f(0, term);
    let mut prev = f64::INFINITY;
    for k in 1..200 {
        let odd = (2 * k - 1) as f64;
        let next = term * (m - odd * odd) / (8.0 * k as f64 * x);
        if next.abs() > prev || next == 0.0 {
            break;
        }
        prev = next.abs();
        term = next;
        f(k, term);
        if term.abs() < 1e-17 {
            break;
        }
    }
}

/// Hankel's expansion `J = sqrt(2/(pi x)) (P cos chi - Q sin chi)`,
/// `Y = sqrt(2/(pi x)) (P sin chi + Q cos chi)` with `chi = x - (nu/2 + 1/4) pi`.
fn hankel_jy(nu: f64, x: f64) -> (f64, f64) {
    let (mut p, mut q) = (0.0, 0.0);
    hankel_series(nu, x, |k, t| match k % 4 {
        0 => p += t,
        1 => q += t,
        2 => p -= t,
        _ => q -= t,
    });
    let phi = 0.5 * nu + 0.25;
    let (sx, cx) = x.sin_cos();
    let (sp, cp) = (sin_pi(phi), cos_pi(phi));
    let cchi = cx * cp + sx * sp;
    let schi = sx * cp - cx * sp;
    let s = (2.0 / (PI * x)).sqrt();
    (s * (p * cchi - q * schi), s * (p * schi + q * cchi))
}

/// Hankel's expansions `exp(-x) I ~ sum (-1)^k a_k / x^k / sqrt(2 pi x)` and
/// `exp(x) K ~ sqrt(pi/(2x)) sum a_k / x^k`.
fn hankel_ik(nu: f64, x: f64) -> (f64, f64) {
    let (mut alt, mut sum) = (0.0, 0.0);
    hankel_series(nu, x, |k, t| {
        sum += t;
        alt += if k % 2 == 0 { t } else { -t };
    });
    (alt / (2.0 * PI * x).sqrt(), sum * (PI / (2.0 * x)).sqrt())
}

/// Maclaurin series of `(Ai, Ai', Bi, Bi')`, used for `|z| <= 1`.
fn airy_series(z: f64) -> [f64; 4] {
    let z3 = z * z * z;
    let (mut f, mut g, mut fp, mut gp) = (0.0, 0.0, 0.0, 0.0);
    let (mut tf, mut tg, mut tfp, mut tgp) = (1.0, z, 0.5 * z * z, 1.0);
    for k in 0..40 {
        let k3 = 3.0 * k as f64;
        f += tf;
        g += tg;
        fp += tfp;
        gp += tgp;
        tf *= z3 / ((k3 + 2.0) * (k3 + 3.0));
        tg *= z3 / ((k3 + 3.0) * (k3 + 4.0));
        tfp *= z3 / ((k3 + 3.0) * (k3 + 5.0));
        tgp *= z3 / ((k3 + 1.0) * (k3 + 3.0));
        if tf.abs() + tg.abs() + tfp.abs() + tgp.abs() < 1e-18 {
            break;
        }
    }
    [
        AI0 * f - AIP0 * g,
        AI0 * fp - AIP0 * gp,
        SQRT3 * (AI0 * f + AIP0 * g),
        SQRT3 * (AI0 * fp + AIP0 * gp),
    ]
}

/// Airy function `k` at real `z`, optionally scaled; `None` when the result is complex.
fn airy_value(k: u32, z: f64, scaled: bool) -> Option<f64> {
    if k > 3 {
        return Some(f64::NAN);
    }
    if z.is_nan() {
        return Some(f64::NAN);
    }
    if scaled && k <= 1 && z < 0.0 {
        return None;
    }
    if z.is_infinite() {
        return Some(match (k, z > 0.0, scaled) {
            (_, false, _) => {
                if k & 1 == 0 {
                    0.0
                } else {
                    f64::NAN
                }
            }
            (0, true, _) | (2, true, true) => 0.0,
            (1, true, true) => f64::NEG_INFINITY,
            (1, true, false) => 0.0,
            _ => f64::INFINITY,
        });
    }
    let zeta = 2.0 / 3.0 * z.abs() * z.abs().sqrt();
    if z.abs() <= 1.0 {
        let v = airy_series(z)[k as usize];
        if !scaled || z <= 0.0 {
            return Some(v);
        }
        return Some(if k <= 1 {
            v * zeta.exp()
        } else {
            v * (-zeta).exp()
        });
    }
    if z > 0.0 {
        let (i13, k13) = ik_nonneg(1.0 / 3.0, zeta);
        let (i23, k23) = ik_nonneg(2.0 / 3.0, zeta);
        let e2 = scale_down(1.0, 2.0 * zeta);
        // Values scaled by exp(zeta) (Ai, Ai') or exp(-zeta) (Bi, Bi').
        let v = match k {
            0 => (z / 3.0).sqrt() * k13 / PI,
            1 => -z / (PI * SQRT3) * k23,
            2 => (z / 3.0).sqrt() * (2.0 * i13 + SQRT3 / PI * k13 * e2),
            _ => z / SQRT3 * (2.0 * i23 + SQRT3 / PI * k23 * e2),
        };
        return Some(match (scaled, k <= 1) {
            (true, _) => v,
            (false, true) => scale_down(v, zeta),
            (false, false) => unscale_i(v, zeta),
        });
    }
    let t = -z;
    let (j13, y13) = jy_nonneg(1.0 / 3.0, zeta);
    let (j23, y23) = jy_nonneg(2.0 / 3.0, zeta);
    Some(match k {
        0 => 0.5 * t.sqrt() * (j13 - y13 / SQRT3),
        1 => 0.5 * t * (j23 + y23 / SQRT3),
        2 => -0.5 * t.sqrt() * (j13 / SQRT3 + y13),
        _ => 0.5 * t * (j23 / SQRT3 - y23),
    })
}

/// `besselh(nu, k, x[, scaled])`: Hankel functions `H1 = J + iY` (`k = 1`) or `H2 = J - iY`
/// (`k = 2`); `scaled` multiplies by `exp(-ix)` (`k = 1`) or `exp(ix)` (`k = 2`).
pub fn besselh(nu: &Matrix, k: f64, x: &Matrix, scaled: bool) -> Result<CMatrix> {
    if k != 1.0 && k != 2.0 {
        return Err(Error::new("besselh: K must be 1 or 2"));
    }
    let part = |name: &str| -> Result<Matrix> {
        let mut out = dispatch(name, &[nu.clone(), x.clone()], 1)?.unwrap_or_default();
        Ok(out.remove(0))
    };
    let (j, y) = (part("besselj")?, part("bessely")?);
    let sign = if k == 1.0 { 1.0 } else { -1.0 };
    let h = CMatrix { re: j.clone(), im: y.mapv(|v| sign * v) };
    if !scaled {
        return Ok(h);
    }
    let xb = crate::ops::add(&j.mapv(|_| 0.0), x)?;
    let factor = CMatrix { re: xb.mapv(f64::cos), im: xb.mapv(|v| -sign * v.sin()) };
    crate::complex::emul(&h, &factor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn besselh_combines_j_and_y() {
        let (nu, x) = (crate::scalar(0.0), crate::row(vec![1.0, 2.5]));
        let h1 = besselh(&nu, 1.0, &x, false).unwrap();
        let h2 = besselh(&nu, 2.0, &x, false).unwrap();
        for (i, &v) in [1.0, 2.5].iter().enumerate() {
            check(h1.re[[0, i]], besselj_scalar(0.0, v), 1e-14);
            check(h1.im[[0, i]], bessely_scalar(0.0, v), 1e-14);
            check(h2.im[[0, i]], -bessely_scalar(0.0, v), 1e-14);
        }
        let s = besselh(&nu, 1.0, &crate::scalar(1.0), true).unwrap();
        let (c, sn) = (1f64.cos(), -(1f64.sin()));
        check(s.re[[0, 0]], h1.re[[0, 0]] * c - h1.im[[0, 0]] * sn, 1e-14);
        check(s.im[[0, 0]], h1.re[[0, 0]] * sn + h1.im[[0, 0]] * c, 1e-14);
        assert!(besselh(&nu, 3.0, &x, false).is_err());
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1e-300) || (a - b).abs() <= tol * 1e-3
    }

    #[track_caller]
    fn check(a: f64, b: f64, tol: f64) {
        assert!(
            close(a, b, tol),
            "got {a:e}, expected {b:e}, rel err {:e}",
            ((a - b) / b).abs()
        );
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn inverse_gamma_coefficients() {
        let (_, _, gp, gm) = temme_gammas(0.5);
        check(gp, 2.0 / PI.sqrt(), 1e-15);
        check(gm, 1.0 / PI.sqrt(), 1e-15);
        let (g1, g2, _, _) = temme_gammas(0.0);
        check(g1, -0.577_215_664_901_532_9, 1e-15);
        check(g2, 1.0, 1e-15);
        // 1/Gamma(1.3) = 1/0.897470696306277...
        let (_, _, gp, _) = temme_gammas(0.3);
        check(gp, 1.0 / 0.897_470_696_306_277_2, 1e-14);
    }

    #[test]
    fn known_values() {
        check(besselj_scalar(0.0, 1.0), 0.765_197_686_557_966_6, 1e-14);
        check(besselj_scalar(1.0, 1.0), 0.440_050_585_744_933_5, 1e-14);
        check(besselj_scalar(0.0, 10.0), -0.245_935_764_451_348_3, 1e-13);
        check(bessely_scalar(0.0, 1.0), 0.088_256_964_215_676_96, 1e-13);
        check(bessely_scalar(1.0, 1.0), -0.781_212_821_300_288_7, 1e-14);
        check(bessely_scalar(1.0, 2.5), 0.145_918_137_966_785_8, 1e-13);
        check(bessely_scalar(0.0, 10.0), 0.055_671_167_283_599_39, 1e-13);
        check(besseli_scalar(0.0, 1.0), 1.266_065_877_752_008, 1e-14);
        check(besseli_scalar(1.0, 1.0), 0.565_159_103_992_485_1, 1e-14);
        check(besseli_scalar(0.5, 1.0), 0.937_674_888_245_487_6, 1e-14);
        check(besselk_scalar(0.0, 1.0), 0.421_024_438_240_708_3, 1e-14);
        check(besselk_scalar(1.0, 1.0), 0.601_907_230_197_234_6, 1e-14);
        // K_2 = K_0 + (2/x) K_1
        let k2 = besselk_scalar(0.0, 0.3) + 2.0 / 0.3 * besselk_scalar(1.0, 0.3);
        check(besselk_scalar(2.0, 0.3), k2, 1e-14);
    }

    #[test]
    fn half_integer_closed_forms() {
        for &x in &[0.1, 0.7, 1.9, 2.0, 5.0, 10.0, 33.0, 400.0, 1500.0, 1e5] {
            let s = (2.0 / (PI * x)).sqrt();
            let osc = |a: f64, b: f64, tol: f64| {
                assert!((a - b).abs() <= tol * s, "x={x}: got {a:e}, expected {b:e}");
            };
            osc(besselj_scalar(0.5, x), s * x.sin(), 1e-13);
            osc(bessely_scalar(0.5, x), -s * x.cos(), 1e-13);
            osc(besselj_scalar(-0.5, x), s * x.cos(), 1e-13);
            osc(bessely_scalar(-0.5, x), s * x.sin(), 1e-13);
            let j52 = s * ((3.0 / (x * x) - 1.0) * x.sin() - 3.0 * x.cos() / x);
            let scale = if x < 1.0 { 3.0 / (x * x) } else { 1.0 };
            osc(besselj_scalar(2.5, x), j52, 1e-13 * scale);
            if x < 700.0 {
                check(besseli_scalar(0.5, x), s * x.sinh(), 1e-13);
                check(besseli_scalar(-0.5, x), s * x.cosh(), 1e-13);
            }
            check(
                besselk_scaled_scalar(0.5, x),
                (PI / (2.0 * x)).sqrt(),
                1e-13,
            );
            check(
                besseli_scaled_scalar(0.5, x),
                s * 0.5 * (1.0 - (-2.0 * x).exp()),
                1e-13,
            );
        }
    }

    #[test]
    fn wronskians_and_recurrences() {
        for &x in &[0.05, 0.9, 1.99, 2.01, 7.3, 50.0, 250.0, 2000.0] {
            for &nu in &[0.0, 0.3, 1.0, 4.75, 20.0, 90.5] {
                let (j0, y0) = (besselj_scalar(nu, x), bessely_scalar(nu, x));
                let (j1, y1) = (besselj_scalar(nu + 1.0, x), bessely_scalar(nu + 1.0, x));
                if y0.is_finite() && y1.abs() < 1e250 {
                    let w = j1 * y0 - j0 * y1;
                    check(w, 2.0 / (PI * x), 1e-12);
                }
                let (i0, k0) = (besseli_scaled_scalar(nu, x), besselk_scaled_scalar(nu, x));
                let (i1, k1) = (
                    besseli_scaled_scalar(nu + 1.0, x),
                    besselk_scaled_scalar(nu + 1.0, x),
                );
                if k1 < 1e250 {
                    check(i0 * k1 + i1 * k0, 1.0 / x, 1e-12);
                }
                // J_{nu-1} + J_{nu+1} = 2 nu / x J_nu
                if nu >= 1.0 && j0.abs() > 1e-200 {
                    let jm = besselj_scalar(nu - 1.0, x);
                    let lhs = jm + j1;
                    let rhs = 2.0 * nu / x * j0;
                    assert!(
                        (lhs - rhs).abs() <= 1e-12 * (jm.abs() + j1.abs()),
                        "{nu} {x}"
                    );
                }
            }
        }
    }

    #[test]
    fn neumann_sums() {
        for &x in &[0.5, 3.0, 50.0, 300.0] {
            let mut s = besselj_scalar(0.0, x);
            let mut e = besseli_scaled_scalar(0.0, x);
            for k in 1..(x as usize + 60) {
                s += 2.0 * besselj_scalar(2.0 * k as f64, x);
                e += 2.0 * besseli_scaled_scalar(k as f64, x);
            }
            check(s, 1.0, 1e-13);
            check(e, 1.0, 1e-12);
        }
    }

    #[test]
    fn asymptotic_matches_continued_fractions() {
        for &x in &[50.0, 60.0, 120.0, 200.0] {
            let amp = (2.0 / (PI * x)).sqrt();
            for &nu in &[0.0, 1.0, 1.0 / 3.0, 7.5, 9.9, 35.25, 48.0] {
                let (ja, ya) = jy_nonneg(nu, x);
                let (jt, yt) = jy_temme(nu, x);
                assert!(
                    (ja - jt).abs() < 1e-12 * amp && (ya - yt).abs() < 1e-12 * amp,
                    "{nu} {x}"
                );
                if use_asymptotic(nu, x) {
                    let (ia, ka) = hankel_ik(nu, x);
                    let (it, kt) = ik_temme(nu, x);
                    check(ia, it, 1e-13);
                    check(ka, kt, 1e-13);
                }
            }
        }
    }

    #[test]
    fn negative_orders_and_arguments() {
        check(besselj_scalar(-3.0, 2.0), -besselj_scalar(3.0, 2.0), 1e-15);
        check(besselj_scalar(3.0, -2.0), -besselj_scalar(3.0, 2.0), 1e-15);
        check(besselj_scalar(2.0, -2.0), besselj_scalar(2.0, 2.0), 1e-15);
        check(bessely_scalar(-3.0, 2.0), -bessely_scalar(3.0, 2.0), 1e-15);
        check(besseli_scalar(-2.0, -1.5), besseli_scalar(2.0, 1.5), 1e-15);
        check(besseli_scalar(3.0, -1.5), -besseli_scalar(3.0, 1.5), 1e-15);
        check(besselk_scalar(-1.3, 2.2), besselk_scalar(1.3, 2.2), 1e-15);
        // I_{-nu} - I_nu = 2/pi sin(nu pi) K_nu
        let nu = 0.3;
        let d = besseli_scalar(-nu, 0.8) - besseli_scalar(nu, 0.8);
        check(
            d,
            2.0 / PI * (nu * PI).sin() * besselk_scalar(nu, 0.8),
            1e-13,
        );
        assert!(besselj_scalar(0.5, -1.0).is_nan());
        assert!(bessely_scalar(1.0, -1.0).is_nan());
        assert!(besselk_scalar(1.0, -1.0).is_nan());
        assert_eq!(besselj_scalar(0.0, 0.0), 1.0);
        assert_eq!(besselj_scalar(2.0, 0.0), 0.0);
        assert_eq!(bessely_scalar(0.0, 0.0), f64::NEG_INFINITY);
        assert_eq!(besselk_scalar(1.0, 0.0), f64::INFINITY);
        assert_eq!(besselj_scalar(-0.5, 0.0), f64::INFINITY);
    }

    #[test]
    fn large_orders() {
        // J_100(100) and the power-series regime of tiny values.
        check(
            besselj_scalar(100.0, 100.0),
            0.096_366_673_295_861_55,
            1e-12,
        );
        let (nu, x) = (100.0, 1.0);
        let (mut term, mut series) = (1.0, 1.0);
        for k in 1..20 {
            term *= -0.25 * x * x / (k as f64 * (nu + k as f64));
            series += term;
        }
        let log_expected =
            nu * (0.5 * x).ln() - (1..=100).map(|k| (k as f64).ln()).sum::<f64>() + series.ln();
        check(besselj_scalar(nu, x).ln(), log_expected, 1e-13);
        assert_eq!(bessely_scalar(300.0, 1.0), f64::NEG_INFINITY);
    }

    #[test]
    fn airy_values() {
        check(airy_scalar(0, 0.0), AI0, 1e-15);
        check(airy_scalar(0, 1.0), 0.135_292_416_312_881_4, 1e-14);
        check(airy_scalar(1, 1.0), -0.159_147_441_296_793_2, 1e-14);
        check(airy_scalar(2, 1.0), 1.207_423_594_952_871, 1e-14);
        check(airy_scalar(3, 1.0), 0.932_435_933_392_775_6, 1e-14);
        check(airy_scalar(0, -1.0), 0.535_560_883_292_352_1, 1e-14);
        check(airy_scalar(1, -1.0), -0.010_160_567_116_645_21, 1e-12);
        check(airy_scalar(2, -1.0), 0.103_997_389_496_944_6, 1e-14);
        check(airy_scalar(3, -1.0), 0.592_375_626_422_792_3, 1e-14);
        check(airy_scalar(0, -5.0), 0.350_761_009_024_114_3, 1e-13);
        // Series and Bessel representations agree beyond |z| = 1.
        for &z in &[1.000_001f64, -1.000_001, 1.5, -1.5] {
            let s = airy_series(z);
            for k in 0..4 {
                let b = airy_value(k, z, false).unwrap();
                check(b, s[k as usize], 1e-13);
            }
        }
        // Wronskian Ai Bi' - Ai' Bi = 1/pi.
        for &z in &[-30.0, -4.2, -1.5, 0.3, 1.5, 6.0, 20.0] {
            let w = airy_scaled_or_plain(0, z) * airy_scaled_or_plain(3, z)
                - airy_scaled_or_plain(1, z) * airy_scaled_or_plain(2, z);
            check(w, 1.0 / PI, 1e-12);
        }
        check(
            airy_scaled_scalar(0, 30.0),
            airy_scalar(0, 30.0) * (2.0 / 3.0 * 30f64.powf(1.5)).exp(),
            1e-12,
        );
        assert!(airy_scaled_scalar(0, -1.0).is_nan());
    }

    fn airy_scaled_or_plain(k: u32, z: f64) -> f64 {
        if z > 0.0 {
            airy_scaled_scalar(k, z)
        } else {
            airy_scalar(k, z)
        }
    }

    #[test]
    fn dispatch_shapes_and_errors() {
        let nu = crate::row(vec![0.0, 1.0, 2.0]);
        let x = crate::col(vec![1.0, 2.0]);
        let out = dispatch("besselj", &[nu, x], 2).unwrap().unwrap();
        assert_eq!(out[0].dim(), (2, 3));
        check(out[0][[1, 2]], besselj_scalar(2.0, 2.0), 1e-15);
        assert!(out[1].iter().all(|&e| e == 0.0));
        let s = dispatch(
            "besseli",
            &[crate::scalar(1.0), crate::scalar(800.0), crate::scalar(1.0)],
            1,
        )
        .unwrap()
        .unwrap();
        check(s[0][[0, 0]], besseli_scaled_scalar(1.0, 800.0), 1e-15);
        let err = dispatch("bessely", &[crate::scalar(1.0), crate::scalar(-1.0)], 1).unwrap_err();
        assert_eq!(err.0, "bessely: complex results are not supported");
        assert_eq!(
            dispatch("besselj", &[crate::scalar(1.0)], 1).unwrap_err().0,
            "Invalid call to besselj"
        );
        assert!(dispatch("besselj", &[crate::scalar(1.0), crate::scalar(1.0)], 3).is_err());
        assert!(dispatch("besselh", &[crate::scalar(1.0), crate::scalar(1.0)], 1).is_err());
        let a = dispatch(
            "airy",
            &[crate::scalar(2.0), crate::row(vec![1.0, -1.0])],
            1,
        )
        .unwrap()
        .unwrap();
        check(a[0][[0, 0]], 1.207_423_594_952_871, 1e-14);
        let a = dispatch("airy", &[crate::scalar(1.0)], 1).unwrap().unwrap();
        check(a[0][[0, 0]], 0.135_292_416_312_881_4, 1e-14);
        let k = dispatch("besselk", &[crate::scalar(0.0), crate::scalar(1000.0)], 2)
            .unwrap()
            .unwrap();
        assert_eq!(k[1][[0, 0]], 0.0);
        assert!(dispatch("foo", &[], 1).unwrap().is_none());
    }
}
