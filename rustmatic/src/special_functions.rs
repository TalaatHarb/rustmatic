//! Special mathematical functions (error, gamma, beta, exponential-integral and related families).
//!
//! All functions take real arguments. Results that Octave would return as complex numbers are
//! reported as errors instead, because the core numeric type is a real matrix.

use crate::{Error, Matrix, Result};
use std::f64::consts::{FRAC_2_SQRT_PI, PI};
use std::sync::OnceLock;

const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;
const FRAC_1_SQRT_PI: f64 = 0.564_189_583_547_756_3;
const EPS: f64 = f64::EPSILON;
const FPMIN: f64 = 1e-300;

/// Dispatches the builtins implemented in this module. Returns Ok(None) for other names.
///
/// Handled names: `erf`, `erfc`, `erfcx`, `erfi`, `erfinv`, `erfcinv`, `dawson`, `gammaln`,
/// `lgamma`, `gammainc`, `beta`, `betaln`, `betainc`, `betaincinv`, `expint`, `psi`,
/// `bincoeff`, `ellipke`, `ellipj` and `legendre`.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let out = match name {
        "erf" | "erfc" | "erfcx" | "erfi" | "erfinv" | "erfcinv" | "dawson" | "gammaln"
        | "lgamma" | "expint" => {
            check(name, args, 1, 1, nargout, 1)?;
            let f: fn(f64) -> Result<f64> = match name {
                "erf" => |x| Ok(erf_scalar(x)),
                "erfc" => |x| Ok(erfc_scalar(x)),
                "erfcx" => |x| Ok(erfcx_scalar(x)),
                "erfi" => |x| Ok(erfi_scalar(x)),
                "erfinv" => |x| Ok(erfinv_scalar(x)),
                "erfcinv" => |x| Ok(erfcinv_scalar(x)),
                "dawson" => |x| Ok(dawson_scalar(x)),
                "expint" => expint_scalar,
                "lgamma" => |x| gammaln_checked("lgamma", x),
                _ => |x| gammaln_checked("gammaln", x),
            };
            vec![map1(&args[0], f)?]
        }
        "gammainc" => {
            check(name, args, 2, 2, nargout, 1)?;
            vec![gammainc_tail(&args[0], &args[1], false)?]
        }
        "beta" => {
            check(name, args, 2, 2, nargout, 1)?;
            vec![map_n(name, &[&args[0], &args[1]], |v| Ok(beta_scalar(v[0], v[1])))?]
        }
        "betaln" => {
            check(name, args, 2, 2, nargout, 1)?;
            vec![map_n(name, &[&args[0], &args[1]], |v| betaln_checked(v[0], v[1]))?]
        }
        "betainc" => {
            check(name, args, 3, 3, nargout, 1)?;
            vec![betainc_tail(&args[0], &args[1], &args[2], false)?]
        }
        "betaincinv" => {
            check(name, args, 3, 3, nargout, 1)?;
            vec![betaincinv_tail(&args[0], &args[1], &args[2], false)?]
        }
        "psi" => {
            check(name, args, 1, 2, nargout, 1)?;
            if args.len() == 1 {
                vec![map1(&args[0], |x| Ok(digamma_scalar(x)))?]
            } else {
                vec![polygamma(&args[0], &args[1])?]
            }
        }
        "bincoeff" => {
            check(name, args, 2, 2, nargout, 1)?;
            vec![map_n(name, &[&args[0], &args[1]], |v| Ok(bincoeff_scalar(v[0], v[1])))?]
        }
        "ellipke" => {
            check(name, args, 1, 2, nargout, 2)?;
            let tol = match args.get(1) {
                Some(t) => {
                    let t = crate::as_scalar(t)
                        .map_err(|_| Error::new("ellipke: TOL must be a positive scalar"))?;
                    if !(t > 0.0) {
                        return Err(Error::new("ellipke: TOL must be a positive scalar"));
                    }
                    t
                }
                None => EPS,
            };
            let (k, e) = ellipke(&args[0], tol)?;
            if nargout > 1 { vec![k, e] } else { vec![k] }
        }
        "ellipj" => {
            check(name, args, 2, 3, nargout, 3)?;
            let (sn, cn, dn) = ellipj(&args[0], &args[1])?;
            match nargout {
                0 | 1 => vec![sn],
                2 => vec![sn, cn],
                _ => vec![sn, cn, dn],
            }
        }
        "legendre" => {
            check(name, args, 2, 2, nargout, 1)?;
            vec![legendre_norm(&args[0], &args[1], "unnorm")?]
        }
        _ => return Ok(None),
    };
    Ok(Some(out))
}

fn check(name: &str, args: &[Matrix], min: usize, max: usize, nargout: usize, max_out: usize) -> Result<()> {
    if args.len() < min || args.len() > max || nargout > max_out {
        Err(Error::new(format!("Invalid call to {name}")))
    } else {
        Ok(())
    }
}

fn map1(m: &Matrix, f: impl Fn(f64) -> Result<f64>) -> Result<Matrix> {
    let mut out = m.clone();
    for v in out.iter_mut() {
        *v = f(*v)?;
    }
    Ok(out)
}

/// Applies `f` elementwise over arguments that are either all the same size or scalars.
fn map_n(name: &str, args: &[&Matrix], f: impl Fn(&[f64]) -> Result<f64>) -> Result<Matrix> {
    let mut shape = None;
    for a in args {
        if a.len() != 1 {
            match shape {
                None => shape = Some(a.dim()),
                Some(s) if s == a.dim() => {}
                Some(_) => {
                    return Err(Error::new(format!(
                        "{name}: arguments must be of common size or scalars"
                    )));
                }
            }
        }
    }
    let (r, c) = shape.unwrap_or((1, 1));
    let mut buf = vec![0.0; args.len()];
    let mut out = Matrix::zeros((r, c));
    for i in 0..r {
        for j in 0..c {
            for (k, a) in args.iter().enumerate() {
                buf[k] = if a.len() == 1 { a[[0, 0]] } else { a[[i, j]] };
            }
            out[[i, j]] = f(&buf)?;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Error function family
// ---------------------------------------------------------------------------------------------

/// W. J. Cody's rational Chebyshev approximations (CALERF). `kind` 0 = erf, 1 = erfc, 2 = erfcx.
fn calerf(x: f64, kind: u8) -> f64 {
    const A: [f64; 5] = [
        3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
        3.20937758913846947e03, 1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    const C: [f64; 9] = [
        5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01,
        2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
        2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
        1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
        3.43936767414372164e03, 1.23033935480374942e03,
    ];
    const P: [f64; 6] = [
        3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1,
        1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2,
    ];
    const Q: [f64; 5] = [
        2.56852019228982242e00, 1.87295284992346725e00, 5.27905102951428412e-1,
        6.05183413124413191e-2, 2.33520497626869185e-3,
    ];
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    let scaled_exp = |y: f64| {
        // exp(-y^2) evaluated in two pieces to limit rounding error in y^2.
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp()
    };
    let mut result;
    if y <= 0.46875 {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        result = x * (xnum + A[3]) / (xden + B[3]);
        if kind != 0 {
            result = 1.0 - result;
        }
        if kind == 2 {
            result *= ysq.exp();
        }
        return result;
    } else if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        result = (xnum + C[7]) / (xden + D[7]);
        if kind != 2 {
            result *= scaled_exp(y);
        }
    } else {
        result = 0.0;
        let mut done = false;
        // exp(-y^2) underflows completely beyond 27.3 (Cody's XBIG cut-off of 26.543 would
        // flush the subnormal range to zero).
        if kind != 2 && y >= 27.3 {
            done = true;
        } else if kind == 2 && y >= 6.71e7 {
            result = FRAC_1_SQRT_PI / y;
            done = true;
        }
        if !done {
            let ysq = 1.0 / (y * y);
            let mut xnum = P[5] * ysq;
            let mut xden = ysq;
            for i in 0..4 {
                xnum = (xnum + P[i]) * ysq;
                xden = (xden + Q[i]) * ysq;
            }
            result = ysq * (xnum + P[4]) / (xden + Q[4]);
            result = (FRAC_1_SQRT_PI - result) / y;
            if kind != 2 {
                result *= scaled_exp(y);
            }
        }
    }
    match kind {
        0 => {
            result = (0.5 - result) + 0.5;
            if x < 0.0 {
                result = -result;
            }
        }
        1 => {
            if x < 0.0 {
                result = 2.0 - result;
            }
        }
        _ => {
            if x < 0.0 {
                if x < -26.628 {
                    result = f64::INFINITY;
                } else {
                    let ysq = (x * 16.0).trunc() / 16.0;
                    let del = (x - ysq) * (x + ysq);
                    let e = (ysq * ysq).exp() * del.exp();
                    result = (e + e) - result;
                }
            }
        }
    }
    result
}

/// Error function `erf(x) = 2/sqrt(pi) * integral_0^x exp(-t^2) dt` (Cody's approximation).
pub fn erf_scalar(x: f64) -> f64 {
    calerf(x, 0)
}

/// Complementary error function `erfc(x) = 1 - erf(x)`, accurate in the far tail.
pub fn erfc_scalar(x: f64) -> f64 {
    calerf(x, 1)
}

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`, which stays finite
/// (about `1/(x*sqrt(pi))`) for large positive `x`.
pub fn erfcx_scalar(x: f64) -> f64 {
    calerf(x, 2)
}

/// Sum `sum_{n>=0} x^(2n+1) / (n! (2n+1))`, i.e. `sqrt(pi)/2 * erfi(x)`; all terms share a sign.
fn erfi_series(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..1000 {
        term *= x2 / n as f64;
        let t = term / (2 * n + 1) as f64;
        sum += t;
        if t.abs() <= 1e-17 * sum.abs() {
            break;
        }
    }
    sum
}

/// Dawson integral `D(x) = exp(-x^2) * integral_0^x exp(t^2) dt = sqrt(pi)/2 * exp(-x^2) erfi(x)`.
///
/// Uses the positive-term power series for `|x| < 7` and the asymptotic expansion
/// `D(x) ~ 1/(2x) * sum (2n-1)!! / (2x^2)^n` beyond.
pub fn dawson_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.abs() < 7.0 {
        return (-x * x).exp() * erfi_series(x);
    }
    let inv = 1.0 / (2.0 * x * x);
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..100 {
        let next = term * (2 * n - 1) as f64 * inv;
        if next >= term {
            break;
        }
        term = next;
        sum += term;
        if term <= 1e-17 * sum {
            break;
        }
    }
    sum / (2.0 * x)
}

/// Imaginary error function `erfi(x) = -i erf(ix) = 2/sqrt(pi) * integral_0^x exp(t^2) dt`.
pub fn erfi_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.abs() < 7.0 {
        FRAC_2_SQRT_PI * erfi_series(x)
    } else if x.is_infinite() {
        x
    } else {
        FRAC_2_SQRT_PI * (x * x).exp() * dawson_scalar(x)
    }
}

/// Mike Giles' single-precision erfinv approximation, used as a starting value.
fn erfinv_guess(x: f64, w: f64) -> f64 {
    let p = if w < 5.0 {
        let w = w - 2.5;
        [
            2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087,
            -0.00125372503, -0.00417768164, 0.246640727, 1.50140941,
        ]
        .iter()
        .fold(0.0, |p, &c| p * w + c)
    } else {
        let w = w.sqrt() - 3.0;
        [
            -0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773,
            -0.0076224613, 0.00943887047, 1.00167406, 2.83297682,
        ]
        .iter()
        .fold(0.0, |p, &c| p * w + c)
    };
    p * x
}

/// Inverse error function: the `y` in `[-Inf, Inf]` with `erf(y) = x` for `x` in `[-1, 1]`.
///
/// Returns `±Inf` at `±1` and NaN outside the domain. A starting approximation is refined with
/// Halley iterations on `erf` (or on `erfc` for `|x| > 0.5` to keep full relative accuracy).
pub fn erfinv_scalar(x: f64) -> f64 {
    if x.is_nan() || x.abs() > 1.0 {
        return f64::NAN;
    }
    if x.abs() == 1.0 {
        return x * f64::INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() > 0.5 {
        return x.signum() * erfcinv_small(1.0 - x.abs());
    }
    let mut y = erfinv_guess(x, -((1.0 - x) * (1.0 + x)).ln());
    for _ in 0..50 {
        let u = (erf_scalar(y) - x) / (FRAC_2_SQRT_PI * (-y * y).exp());
        let dy = u / (1.0 + y * u);
        y -= dy;
        if dy.abs() <= 1e-16 * y.abs() {
            break;
        }
    }
    y
}

/// Solves `erfc(x) = y` for `y` in `(0, 0.5]` (so `x > 0`).
fn erfcinv_small(y: f64) -> f64 {
    let ln_y = y.ln();
    let mut x = if y < 1e-10 {
        let x0 = (-ln_y).sqrt();
        (-ln_y - (x0 * PI.sqrt()).ln()).sqrt()
    } else {
        erfinv_guess(1.0 - y, -(y * (2.0 - y)).ln())
    };
    for _ in 0..100 {
        // u = (erfc(x) - y) / erfc'(x), written with erfcx to avoid underflow.
        let u = -(erfcx_scalar(x) - (ln_y + x * x).exp()) / FRAC_2_SQRT_PI;
        let dx = u / (1.0 + x * u);
        x -= dx;
        if dx.abs() <= 1e-16 * x.abs() {
            break;
        }
    }
    x
}

/// Inverse complementary error function: the `x` with `erfc(x) = y` for `y` in `[0, 2]`.
///
/// `erfcinv(0) = Inf`, `erfcinv(2) = -Inf`, NaN outside the domain; tiny `y` is handled without
/// cancellation (e.g. `erfcinv(1e-300)`).
pub fn erfcinv_scalar(y: f64) -> f64 {
    if y.is_nan() || !(0.0..=2.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        f64::INFINITY
    } else if y == 2.0 {
        f64::NEG_INFINITY
    } else if y > 1.0 {
        -erfcinv_scalar(2.0 - y)
    } else if y >= 0.5 {
        erfinv_scalar(1.0 - y)
    } else {
        erfcinv_small(y)
    }
}

// ---------------------------------------------------------------------------------------------
// Gamma family
// ---------------------------------------------------------------------------------------------

/// `sin(pi x)` with exact zeros at integers.
fn sinpi(x: f64) -> f64 {
    let r = x - 2.0 * (x / 2.0).round();
    let a = r.abs();
    let v = if a <= 0.25 {
        (PI * a).sin()
    } else if a <= 0.75 {
        (PI * (0.5 - a)).cos()
    } else {
        (PI * (1.0 - a)).sin()
    };
    r.signum() * v
}

/// `cos(pi x)` with exact zeros at half-integers.
fn cospi(x: f64) -> f64 {
    let a = (x - 2.0 * (x / 2.0).round()).abs();
    if a <= 0.25 {
        (PI * a).cos()
    } else if a <= 0.75 {
        (PI * (0.5 - a)).sin()
    } else {
        -(PI * (1.0 - a)).cos()
    }
}

/// `B_{2j} / (2j)!` for j = 1..=10, used in Euler-Maclaurin tails.
const BERNOULLI_OVER_FACT: [f64; 10] = [
    1.0 / 12.0,
    -1.0 / 720.0,
    1.0 / 30240.0,
    -1.0 / 1209600.0,
    1.0 / 47900160.0,
    -691.0 / 2730.0 / 479001600.0,
    7.0 / 6.0 / 87178291200.0,
    -3617.0 / 510.0 / 20922789888000.0,
    43867.0 / 798.0 / 6402373705728000.0,
    -174611.0 / 330.0 / 2432902008176640000.0,
];

/// Hurwitz zeta `zeta(s, q) = sum_{n>=0} (q+n)^(-s)` for `s > 1`, `q >= 0` (Euler-Maclaurin).
fn hurwitz_zeta(s: f64, q: f64) -> f64 {
    let xmin = 23.0 + 2.0 * s;
    let mut sum = 0.0;
    let mut n = 0.0;
    while q + n < xmin {
        sum += (q + n).powf(-s);
        n += 1.0;
    }
    let q = q + n;
    let mut tail = q.powf(1.0 - s) / (s - 1.0) + 0.5 * q.powf(-s);
    let mut fac = s * q.powf(-s - 1.0);
    for (j, c) in BERNOULLI_OVER_FACT.iter().enumerate() {
        tail += c * fac;
        let k = 2.0 * (j + 1) as f64;
        fac *= (s + k - 1.0) * (s + k) / (q * q);
    }
    sum + tail
}

/// `zeta(k) - 1` for k = 0..=60 (entries 0 and 1 unused).
fn zeta_minus_one() -> &'static [f64; 61] {
    static TABLE: OnceLock<[f64; 61]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0; 61];
        for (k, v) in t.iter_mut().enumerate().skip(2) {
            *v = hurwitz_zeta(k as f64, 2.0);
        }
        t
    })
}

/// `ln Gamma(2 + z) = z(1-gamma) + sum_{k>=2} (-1)^k (zeta(k)-1) z^k / k` for `|z| <= 0.5`.
fn lgamma_2p(z: f64) -> f64 {
    let t = zeta_minus_one();
    let mut sum = 0.0;
    let mut zk = -z;
    for (k, &zm1) in t.iter().enumerate().skip(2) {
        zk *= -z;
        let term = zm1 * zk / k as f64;
        sum += term;
        if term.abs() <= 1e-18 * sum.abs() {
            break;
        }
    }
    z * (1.0 - EULER_GAMMA) + sum
}

/// Stirling-series remainder `ln Gamma(x) - ((x-1/2) ln x - x + ln sqrt(2 pi))`.
fn stirling_correction(x: f64) -> f64 {
    if x >= 10.0 {
        let z = 1.0 / (x * x);
        let c = [
            -3617.0 / 122400.0, 1.0 / 156.0, -691.0 / 360360.0, 1.0 / 1188.0, -1.0 / 1680.0,
            1.0 / 1260.0, -1.0 / 360.0, 1.0 / 12.0,
        ];
        c.iter().fold(0.0, |p, &k| p * z + k) / x
    } else {
        lgamma_pos(x) - ((x - 0.5) * x.ln() - x + LN_SQRT_2PI)
    }
}

/// `ln Gamma(x)` for `x > 0`.
fn lgamma_pos(x: f64) -> f64 {
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x < 0.5 {
        lgamma_2p(x) - x.ln_1p() - x.ln()
    } else if x < 1.5 {
        lgamma_2p(x - 1.0) - (x - 1.0).ln_1p()
    } else if x < 2.5 {
        lgamma_2p(x - 2.0)
    } else if x < 10.0 {
        let mut y = x;
        let mut prod = 1.0;
        while y >= 2.5 {
            y -= 1.0;
            prod *= y;
        }
        lgamma_2p(y - 2.0) + prod.ln()
    } else {
        (x - 0.5) * x.ln() - x + LN_SQRT_2PI + stirling_correction(x)
    }
}

/// Returns `(ln|Gamma(x)|, sign(Gamma(x)))`. Poles (non-positive integers) give `+Inf`.
pub fn lgamma_signed(x: f64) -> (f64, f64) {
    if x.is_nan() {
        (f64::NAN, 1.0)
    } else if x > 0.0 {
        (lgamma_pos(x), 1.0)
    } else if x == x.floor() {
        (f64::INFINITY, 1.0)
    } else {
        // Reflection: Gamma(x) = pi / (sin(pi x) Gamma(1 - x)).
        let s = sinpi(x);
        (PI.ln() - s.abs().ln() - lgamma_pos(1.0 - x), s.signum())
    }
}

/// `gammaln(x) = ln Gamma(x)` for real `x`.
///
/// Poles (`x = 0, -1, -2, ...` and `-Inf`) give `Inf`. For negative non-integers where
/// `Gamma(x) < 0` the logarithm is complex, which is reported as an error.
pub fn gammaln_checked(name: &str, x: f64) -> Result<f64> {
    let (v, s) = lgamma_signed(x);
    if s < 0.0 {
        return Err(Error::new(format!(
            "{name}: complex results are not supported (gamma(X) < 0 for X = {x})"
        )));
    }
    Ok(v)
}

/// `ln(1 + d) - d`, accurate for small `|d|`.
fn log1pmx(d: f64) -> f64 {
    if d.abs() < 0.5 {
        let mut sum = 0.0;
        let mut p = d;
        for k in 2..200 {
            p *= -d;
            let t = p / k as f64;
            sum += t;
            if t.abs() <= 1e-18 * sum.abs() {
                break;
            }
        }
        sum
    } else {
        d.ln_1p() - d
    }
}

/// `ln(x^a e^-x / Gamma(a))`, avoiding cancellation for large `a`.
fn gamma_log_prefactor(a: f64, x: f64) -> f64 {
    if a >= 10.0 {
        let d = (x - a) / a;
        let core = if d.abs() < 0.5 { a * log1pmx(d) } else { a * (x / a).ln() + a - x };
        core + 0.5 * a.ln() - LN_SQRT_2PI - stirling_correction(a)
    } else {
        a * x.ln() - x - lgamma_pos(a)
    }
}

/// `Q(a, x)` for `0 < a < 1`, `0 < x < a + 1` without forming `1 - P`:
/// `Gamma(a, x) = (Gamma(1+a) - 1 - expm1(a ln x)) / a - x^a sum_{n>=1} (-x)^n / (n! (a+n))`.
fn gammainc_upper_small_a(x: f64, a: f64) -> f64 {
    let lg1p = lgamma_2p(a) - a.ln_1p();
    let gm1 = lg1p.exp_m1();
    let mut sum = 0.0;
    let mut term = 1.0;
    for n in 1..200 {
        let nf = f64::from(n);
        term *= -x / nf;
        let t = term / (a + nf);
        sum += t;
        if t.abs() <= 1e-17 * sum.abs() {
            break;
        }
    }
    let upper = (gm1 - (a * x.ln()).exp_m1()) / a - x.powf(a) * sum;
    upper * a / lg1p.exp()
}

/// Returns `(P(a, x), Q(a, x))`, the regularized lower/upper incomplete gamma functions.
fn gammainc_pq(x: f64, a: f64) -> (f64, f64) {
    if x.is_nan() || a.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if a == 0.0 || x.is_infinite() {
        return (1.0, 0.0);
    }
    if x == 0.0 || a.is_infinite() {
        return (0.0, 1.0);
    }
    let pre = gamma_log_prefactor(a, x);
    if x < a + 1.0 {
        // Series: P = pre/a * sum_n x^n / ((a+1)...(a+n)).
        let mut del = 1.0 / a;
        let mut sum = del;
        for n in 1..10_000_000u64 {
            del *= x / (a + n as f64);
            sum += del;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        let p = sum * pre.exp();
        let q = if a < 1.0 { gammainc_upper_small_a(x, a) } else { 1.0 - p };
        (p, q)
    } else {
        // Modified Lentz evaluation of the Legendre continued fraction for Q.
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000_000u64 {
            let i = i as f64;
            let an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        let q = pre.exp() * h;
        (1.0 - q, q)
    }
}

/// Regularized incomplete gamma function, elementwise (Octave argument order `gammainc(x, a)`).
///
/// Lower tail (`upper = false`): `P(a, x) = 1/Gamma(a) * integral_0^x t^(a-1) e^-t dt`;
/// upper tail (`upper = true`): `Q(a, x) = 1 - P(a, x)`, computed directly where it is small.
/// Requires `x >= 0` and `a >= 0`; `P(0, x) = 1`. Arguments must be same-size or scalar.
/// This backs Octave's `gammainc(x, a, "lower")` / `gammainc(x, a, "upper")`.
pub fn gammainc_tail(x: &Matrix, a: &Matrix, upper: bool) -> Result<Matrix> {
    map_n("gammainc", &[x, a], |v| {
        let (x, a) = (v[0], v[1]);
        if x < 0.0 {
            return Err(Error::new("gammainc: X must be real and non-negative"));
        }
        if a < 0.0 {
            return Err(Error::new("gammainc: A must be real and non-negative"));
        }
        let (p, q) = gammainc_pq(x, a);
        Ok(if upper { q } else { p })
    })
}

/// Digamma function `psi(x) = d/dx ln Gamma(x)`.
///
/// Uses upward recurrence `psi(x) = psi(x+1) - 1/x` to `x >= 10`, then the asymptotic
/// expansion; negative non-integers use reflection `psi(x) = psi(1-x) - pi cot(pi x)`.
/// Non-positive integers return `-Inf` (as Octave does).
pub fn digamma_scalar(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NEG_INFINITY;
        }
        return digamma_scalar(1.0 - x) - PI * cospi(x) / sinpi(x);
    }
    // Taylor expansion about the positive root x0 of psi keeps full relative accuracy there.
    const ROOT_HI: f64 = 1.4616321449683622;
    const ROOT_LO: f64 = 9.549995429965697e-17;
    let dx = (x - ROOT_HI) - ROOT_LO;
    if dx.abs() < 0.1 {
        const C: [f64; 15] = [
            0.9676722454476212, -0.4427631689835921, 0.258499760955651, -0.16394270544240652,
            0.10782405069126237, -0.07219956125645471, 0.04880428816414311,
            -0.03316112647484736, 0.022597648232218104, -0.01542476590494896,
            0.010538791616612175, -0.007204534386356869, 0.004926781395729853,
            -0.003369801655439328, 0.002305126326734928,
        ];
        return C.iter().rev().fold(0.0, |p, &c| p * dx + c) * dx;
    }
    let mut r = 0.0;
    let mut n = 0.0;
    while x + n < 10.0 {
        r -= 1.0 / (x + n);
        n += 1.0;
    }
    let y = x + n;
    let z = 1.0 / (y * y);
    let series = z
        * (1.0 / 12.0
            - z * (1.0 / 120.0
                - z * (1.0 / 252.0
                    - z * (1.0 / 240.0 - z * (1.0 / 132.0 - z * (691.0 / 32760.0 - z / 12.0))))));
    r + y.ln() - 0.5 / y - series
}

/// Polygamma `psi^(k)(x) = d^k/dx^k psi(x) = (-1)^(k+1) k! zeta(k+1, x)` for integer `k >= 1`
/// and `x >= 0`; `k = 0` is the digamma function.
pub fn polygamma_scalar(k: u32, x: f64) -> Result<f64> {
    if k == 0 {
        return Ok(digamma_scalar(x));
    }
    if x < 0.0 {
        return Err(Error::new("psi: Z must be non-negative for polygamma (K > 0)"));
    }
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    let fact: f64 = (1..=k).map(f64::from).product();
    let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
    let z = hurwitz_zeta(f64::from(k) + 1.0, x);
    Ok(if fact.is_infinite() {
        sign * (lgamma_pos(f64::from(k) + 1.0) + z.ln()).exp()
    } else {
        sign * fact * z
    })
}

fn polygamma(k: &Matrix, z: &Matrix) -> Result<Matrix> {
    let k = crate::as_scalar(k).map_err(|_| Error::new("psi: K must be a scalar"))?;
    if !(k >= 0.0 && k == k.floor() && k < 1e6) {
        return Err(Error::new("psi: K must be a non-negative integer"));
    }
    map1(z, |x| polygamma_scalar(k as u32, x))
}

// ---------------------------------------------------------------------------------------------
// Beta family
// ---------------------------------------------------------------------------------------------

/// `ln B(a, b)` for `a, b > 0`, with Stirling-based cancellation control for large arguments.
fn betaln_pos(a: f64, b: f64) -> f64 {
    let (p, q) = if a < b { (a, b) } else { (b, a) };
    if p == 0.0 {
        return f64::INFINITY;
    }
    if q.is_infinite() {
        return f64::NEG_INFINITY;
    }
    if p >= 10.0 {
        let c = p + q;
        -0.5 * c.ln() + LN_SQRT_2PI - (p - 0.5) * (q / p).ln_1p() - (q - 0.5) * (p / q).ln_1p()
            + stirling_correction(p) + stirling_correction(q)
            - stirling_correction(c)
    } else if q >= 10.0 {
        // ln Gamma(q) - ln Gamma(q + p), expanded with Stirling's series.
        lgamma_pos(p) + stirling_correction(q) - stirling_correction(q + p)
            - (q - 0.5) * (p / q).ln_1p()
            - p * (q + p).ln()
            + p
    } else {
        lgamma_pos(p) + lgamma_pos(q) - lgamma_pos(p + q)
    }
}

/// `betaln(a, b) = ln |B(a, b)|` where `B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b)`.
///
/// Negative arguments are supported where `B(a, b) > 0`; a negative beta value would give a
/// complex logarithm and is reported as an error.
pub fn betaln_checked(a: f64, b: f64) -> Result<f64> {
    if a.is_nan() || b.is_nan() {
        return Ok(f64::NAN);
    }
    if a >= 0.0 && b >= 0.0 {
        return Ok(betaln_pos(a, b));
    }
    let (v, s) = beta_signed(a, b);
    if s < 0.0 {
        return Err(Error::new("betaln: complex results are not supported (beta(A, B) < 0)"));
    }
    Ok(v)
}

fn beta_signed(a: f64, b: f64) -> (f64, f64) {
    let (la, sa) = lgamma_signed(a);
    let (lb, sb) = lgamma_signed(b);
    let (lc, sc) = lgamma_signed(a + b);
    (la + lb - lc, sa * sb * sc)
}

/// Beta function `B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b) = integral_0^1 t^(a-1) (1-t)^(b-1) dt`.
pub fn beta_scalar(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a >= 0.0 && b >= 0.0 {
        return betaln_pos(a, b).exp();
    }
    let (v, s) = beta_signed(a, b);
    s * v.exp()
}

/// Continued fraction for the incomplete beta function (modified Lentz).
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let fix = |v: f64| if v.abs() < FPMIN { FPMIN } else { v };
    let mut c = 1.0;
    let mut d = 1.0 / fix(1.0 - qab * x / qap);
    let mut h = d;
    for m in 1..1_000_000u64 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 / fix(1.0 + aa * d);
        c = fix(1.0 + aa / c);
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 / fix(1.0 + aa * d);
        c = fix(1.0 + aa / c);
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Returns `(I_x(a, b), 1 - I_x(a, b))`.
fn betainc_pair(x: f64, a: f64, b: f64) -> (f64, f64) {
    if x.is_nan() || a.is_nan() || b.is_nan() || (a == 0.0 && b == 0.0) {
        return (f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if x >= 1.0 {
        return (1.0, 0.0);
    }
    if a == 0.0 {
        return (1.0, 0.0);
    }
    if b == 0.0 {
        return (0.0, 1.0);
    }
    let log_front = a * x.ln() + b * (-x).ln_1p() - betaln_pos(a, b);
    if x < (a + 1.0) / (a + b + 2.0) {
        let w = log_front.exp() * betacf(a, b, x) / a;
        (w, 1.0 - w)
    } else {
        let w = log_front.exp() * betacf(b, a, 1.0 - x) / b;
        (1.0 - w, w)
    }
}

/// Regularized incomplete beta function, elementwise: `betainc(x, a, b)`.
///
/// Lower tail: `I_x(a, b) = 1/B(a, b) * integral_0^x t^(a-1) (1-t)^(b-1) dt`; upper tail
/// (`upper = true`): `1 - I_x(a, b) = I_(1-x)(b, a)`, computed directly. Requires `x` in
/// `[0, 1]` and `a, b >= 0`. Backs Octave's `betainc(x, a, b, "lower"/"upper")`.
pub fn betainc_tail(x: &Matrix, a: &Matrix, b: &Matrix, upper: bool) -> Result<Matrix> {
    map_n("betainc", &[x, a, b], |v| {
        let (x, a, b) = (v[0], v[1], v[2]);
        if !(0.0..=1.0).contains(&x) && !x.is_nan() {
            return Err(Error::new("betainc: X must be in the range [0, 1]"));
        }
        if a < 0.0 || b < 0.0 {
            return Err(Error::new("betainc: A and B must be non-negative"));
        }
        let (l, u) = betainc_pair(x, a, b);
        Ok(if upper { u } else { l })
    })
}

/// Starting value for the incomplete beta inverse (Numerical Recipes `invbetai`).
fn betaincinv_guess(p: f64, a: f64, b: f64) -> f64 {
    if a >= 1.0 && b >= 1.0 {
        let pp = if p < 0.5 { p } else { 1.0 - p };
        let t = (-2.0 * pp.ln()).sqrt();
        let mut x = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if p < 0.5 {
            x = -x;
        }
        let al = (x * x - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = x * (al + h).sqrt() / h
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let lna = (a / (a + b)).ln();
        let lnb = (b / (a + b)).ln();
        let t = (a * lna).exp() / a;
        let u = (b * lnb).exp() / b;
        let w = t + u;
        if p < t / w {
            (a * w * p).powf(1.0 / a)
        } else {
            1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
        }
    }
}

fn betaincinv_scalar(y: f64, a: f64, b: f64, upper: bool) -> f64 {
    if y.is_nan() || a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if y == 0.0 || y == 1.0 {
        return if (y == 1.0) != upper { 1.0 } else { 0.0 };
    }
    let lbeta = betaln_pos(a, b);
    let mut x = betaincinv_guess(if upper { 1.0 - y } else { y }, a, b);
    if !(x > 0.0 && x < 1.0) {
        x = 0.5;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..2000 {
        let (pl, pu) = betainc_pair(x, a, b);
        // `r > 0` means x is too large, for either tail.
        let r = if upper { y - pu } else { pl - y };
        if r > 0.0 {
            hi = x;
        } else if r < 0.0 {
            lo = x;
        } else {
            return x;
        }
        let pdf = ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - lbeta).exp();
        let mut xn = x - r / pdf;
        if !(xn > lo && xn < hi) {
            xn = if lo == 0.0 {
                hi / 16.0
            } else if hi / lo > 4.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            };
        }
        if (xn - x).abs() <= 4.0 * EPS * xn || hi - lo <= 4.0 * EPS * hi {
            return xn;
        }
        x = xn;
    }
    x
}

/// Inverse of the regularized incomplete beta function: the `x` in `[0, 1]` with
/// `I_x(a, b) = y` (or `1 - I_x(a, b) = y` when `upper` is true), elementwise.
///
/// Newton iteration safeguarded by bisection. Requires `y` in `[0, 1]` and `a, b > 0`.
pub fn betaincinv_tail(y: &Matrix, a: &Matrix, b: &Matrix, upper: bool) -> Result<Matrix> {
    map_n("betaincinv", &[y, a, b], |v| {
        let (y, a, b) = (v[0], v[1], v[2]);
        if !(0.0..=1.0).contains(&y) && !y.is_nan() {
            return Err(Error::new("betaincinv: Y must be in the range [0, 1]"));
        }
        if a <= 0.0 || b <= 0.0 {
            return Err(Error::new("betaincinv: A and B must be positive"));
        }
        Ok(betaincinv_scalar(y, a, b, upper))
    })
}

// ---------------------------------------------------------------------------------------------
// Exponential integral, binomial coefficient
// ---------------------------------------------------------------------------------------------

/// Exponential integral `E1(x) = integral_x^Inf exp(-t)/t dt` for real `x >= 0`.
///
/// `E1(0) = Inf`. Negative `x` yields a complex value in Octave and is reported as an error.
pub fn expint_scalar(x: f64) -> Result<f64> {
    if x < 0.0 {
        return Err(Error::new("expint: complex results are not supported for X < 0"));
    }
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    if x == 0.0 {
        return Ok(f64::INFINITY);
    }
    if x <= 1.0 {
        // E1(x) = -gamma - ln x - sum_{k>=1} (-x)^k / (k k!)
        let mut sum = 0.0;
        let mut term = 1.0;
        for k in 1..100 {
            let k = k as f64;
            term *= -x / k;
            let t = term / k;
            sum += t;
            if t.abs() < EPS * sum.abs() {
                break;
            }
        }
        return Ok(-EULER_GAMMA - x.ln() - sum);
    }
    let mut b = x + 1.0;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..10_000 {
        let an = -((i * i) as f64);
        b += 2.0;
        d = 1.0 / (an * d + b);
        c = b + an / c;
        let del = c * d;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    Ok(h * (-x).exp())
}

/// Generalized binomial coefficient `C(n, k) = n (n-1) ... (n-k+1) / k!` for real `n` and
/// integer `k >= 0`; returns 0 for negative integer `k` and NaN for non-integer `k`.
/// Results for integer `n` are rounded to the nearest integer.
pub fn bincoeff_scalar(n: f64, k: f64) -> f64 {
    if n.is_nan() || k.is_nan() || k != k.floor() || k.is_infinite() {
        return f64::NAN;
    }
    if k < 0.0 {
        return 0.0;
    }
    let n_int = n == n.floor();
    let r = if k <= 200.0 {
        let mut r = 1.0;
        for i in 1..=(k as u32) {
            let i = f64::from(i);
            r *= (n - k + i) / i;
        }
        r
    } else if n_int && n >= 0.0 {
        if k > n {
            0.0
        } else {
            (lgamma_pos(n + 1.0) - lgamma_pos(k + 1.0) - lgamma_pos(n - k + 1.0)).exp()
        }
    } else if n_int {
        let m = -n;
        let s = if k % 2.0 == 0.0 { 1.0 } else { -1.0 };
        s * (lgamma_pos(m + k) - lgamma_pos(k + 1.0) - lgamma_pos(m)).exp()
    } else {
        let (l1, s1) = lgamma_signed(n + 1.0);
        let (l2, s2) = lgamma_signed(n - k + 1.0);
        s1 * s2 * (l1 - lgamma_pos(k + 1.0) - l2).exp()
    };
    if n_int { r.round() } else { r }
}

// ---------------------------------------------------------------------------------------------
// Elliptic integrals and functions
// ---------------------------------------------------------------------------------------------

/// Complete elliptic integrals via the arithmetic-geometric mean for `0 <= m < 1`, given
/// `mc = 1 - m` separately for accuracy.
fn ellipke_agm(m: f64, mc: f64, tol: f64) -> (f64, f64) {
    let mut a = 1.0;
    let mut b = mc.sqrt();
    let mut weight = 0.5;
    let mut csum = 0.5 * m;
    for _ in 0..100 {
        let c = 0.5 * (a - b);
        let an = 0.5 * (a + b);
        b = (a * b).sqrt();
        a = an;
        weight *= 2.0;
        csum += weight * c * c;
        if c.abs() <= tol * a {
            break;
        }
    }
    let k = PI / (2.0 * a);
    (k, k * (1.0 - csum))
}

/// Complete elliptic integrals of the first and second kind for parameter `m <= 1`:
/// `K(m) = integral_0^(pi/2) dt / sqrt(1 - m sin^2 t)` and
/// `E(m) = integral_0^(pi/2) sqrt(1 - m sin^2 t) dt`.
///
/// `K(1) = Inf`, `E(1) = 1`; `m < 0` uses `K(m) = K(-m/(1-m))/sqrt(1-m)`,
/// `E(m) = E(-m/(1-m)) sqrt(1-m)`. `m > 1` is an error. `tol` is the AGM stopping tolerance.
pub fn ellipke_scalar(m: f64, tol: f64) -> Result<(f64, f64)> {
    if m.is_nan() {
        return Ok((f64::NAN, f64::NAN));
    }
    if m > 1.0 {
        return Err(Error::new("ellipke: M must be <= 1"));
    }
    if m == 1.0 {
        return Ok((f64::INFINITY, 1.0));
    }
    if m == f64::NEG_INFINITY {
        return Ok((0.0, f64::INFINITY));
    }
    if m < 0.0 {
        let s = 1.0 - m;
        let (k, e) = ellipke_agm(-m / s, 1.0 / s, tol);
        return Ok((k / s.sqrt(), e * s.sqrt()));
    }
    Ok(ellipke_agm(m, 1.0 - m, tol))
}

fn ellipke(m: &Matrix, tol: f64) -> Result<(Matrix, Matrix)> {
    let mut k = m.clone();
    let mut e = m.clone();
    for ((kv, ev), &v) in k.iter_mut().zip(e.iter_mut()).zip(m.iter()) {
        (*kv, *ev) = ellipke_scalar(v, tol)?;
    }
    Ok((k, e))
}

/// Jacobi elliptic functions `(sn, cn, dn)` of real argument `u` and parameter `0 <= m <= 1`.
///
/// With `phi = am(u | m)` the amplitude (`u = integral_0^phi dt / sqrt(1 - m sin^2 t)`):
/// `sn = sin(phi)`, `cn = cos(phi)`, `dn = sqrt(1 - m sn^2)`. Computed by the AGM / descending
/// Landen scheme (Abramowitz & Stegun 16.4). Parameters outside `[0, 1]` give NaN.
pub fn ellipj_scalar(u: f64, m: f64) -> (f64, f64, f64) {
    if u.is_nan() || m.is_nan() || !(0.0..=1.0).contains(&m) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if m == 0.0 {
        return (u.sin(), u.cos(), 1.0);
    }
    if m == 1.0 {
        let s = 1.0 / u.cosh();
        return (u.tanh(), s, s);
    }
    let mut a = vec![1.0];
    let mut c = vec![m.sqrt()];
    let mut b = (1.0 - m).sqrt();
    while c.last().unwrap().abs() > EPS && a.len() < 30 {
        let an = *a.last().unwrap();
        c.push(0.5 * (an - b));
        a.push(0.5 * (an + b));
        b = (an * b).sqrt();
    }
    let n = a.len() - 1;
    let mut phi = 2f64.powi(n as i32) * a[n] * u;
    for i in (1..=n).rev() {
        phi = 0.5 * (phi + (c[i] / a[i] * phi.sin()).asin());
    }
    let (sn, cn) = phi.sin_cos();
    let dn = ((1.0 - m) + m * cn * cn).sqrt();
    (sn, cn, dn)
}

fn ellipj(u: &Matrix, m: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let grid = u.ncols() == 1 && m.nrows() == 1 && u.nrows() > 1 && m.ncols() > 1;
    let shape = if grid {
        (u.nrows(), m.ncols())
    } else if u.len() == 1 {
        m.dim()
    } else if m.len() == 1 || u.dim() == m.dim() {
        u.dim()
    } else {
        return Err(Error::new("ellipj: U and M must be of common size or scalars"));
    };
    let pick = |x: &Matrix, i: usize, j: usize| {
        if x.len() == 1 {
            x[[0, 0]]
        } else if grid {
            if x.ncols() == 1 { x[[i, 0]] } else { x[[0, j]] }
        } else {
            x[[i, j]]
        }
    };
    let mut sn = Matrix::zeros(shape);
    let mut cn = Matrix::zeros(shape);
    let mut dn = Matrix::zeros(shape);
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            let (s, c, d) = ellipj_scalar(pick(u, i, j), pick(m, i, j));
            sn[[i, j]] = s;
            cn[[i, j]] = c;
            dn[[i, j]] = d;
        }
    }
    Ok((sn, cn, dn))
}

// ---------------------------------------------------------------------------------------------
// Associated Legendre functions
// ---------------------------------------------------------------------------------------------

/// Associated Legendre functions of degree `n` and orders `m = 0..n`, evaluated at every element
/// of `x` (taken in column-major order). Returns an `(n+1) x numel(x)` matrix whose row `m`
/// (zero-based) holds the order-`m` values.
///
/// `kind` selects Octave's normalization:
/// - `"unnorm"`: `P_n^m(x) = (-1)^m (1-x^2)^(m/2) d^m/dx^m P_n(x)` (with Condon-Shortley phase);
/// - `"sch"`: Schmidt semi-normalized `SP_n^0 = P_n^0`,
///   `SP_n^m = P_n^m (-1)^m sqrt(2 (n-m)! / (n+m)!)` for `m > 0`;
/// - `"norm"`: fully normalized `NP_n^m = P_n^m (-1)^m sqrt((n + 1/2) (n-m)! / (n+m)!)`.
///
/// Computed with a stable normalized three-term recurrence. Requires a non-negative integer
/// scalar `n` and `-1 <= x <= 1`.
pub fn legendre_norm(n: &Matrix, x: &Matrix, kind: &str) -> Result<Matrix> {
    let n = match crate::as_scalar(n) {
        Ok(v) if v >= 0.0 && v == v.floor() && v < 1e6 => v as usize,
        _ => return Err(Error::new("legendre: N must be a real non-negative integer")),
    };
    if !matches!(kind, "unnorm" | "sch" | "norm") {
        return Err(Error::new(format!(
            "legendre: NORMALIZATION option must be \"unnorm\", \"norm\", or \"sch\" (got \"{kind}\")"
        )));
    }
    let xs: Vec<f64> = x.t().iter().copied().collect();
    if xs.iter().any(|v| !(v.abs() <= 1.0)) {
        return Err(Error::new(
            "legendre: X must be real-valued vector in the range -1 <= X <= 1",
        ));
    }
    let mut out = Matrix::zeros((n + 1, xs.len()));
    let nf = n as f64;
    for (col, &xv) in xs.iter().enumerate() {
        let s = ((1.0 - xv) * (1.0 + xv)).sqrt();
        // q = P_m^m sqrt((m-m)!/(m+m)!) = (-1)^m s^m prod_{i<=m} sqrt((2i-1)/(2i)).
        let mut qmm = 1.0;
        for m in 0..=n {
            if m > 0 {
                let mf = m as f64;
                qmm *= -s * ((2.0 * mf - 1.0) / (2.0 * mf)).sqrt();
            }
            let mf = m as f64;
            let mut q_prev = qmm;
            let mut q = qmm;
            if n > m {
                q = xv * (2.0 * mf + 1.0).sqrt() * qmm;
                for l in (m + 2)..=n {
                    let lf = l as f64;
                    let next = ((2.0 * lf - 1.0) * xv * q
                        - ((lf - 1.0) * (lf - 1.0) - mf * mf).sqrt() * q_prev)
                        / (lf * lf - mf * mf).sqrt();
                    q_prev = q;
                    q = next;
                }
            }
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            out[[m, col]] = match kind {
                "unnorm" => {
                    // sqrt((n+m)!/(n-m)!) as a product to avoid overflow in the factorials.
                    let scale: f64 = (0..2 * m).map(|i| (nf - mf + 1.0 + i as f64).sqrt()).product();
                    q * scale
                }
                "sch" => {
                    if m == 0 { q } else { sign * q * 2f64.sqrt() }
                }
                _ => sign * q * (nf + 0.5).sqrt(),
            };
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{row, scalar};

    fn close(a: f64, b: f64, rel: f64) -> bool {
        a == b || (a - b).abs() <= rel * b.abs().max(f64::MIN_POSITIVE)
    }

    #[track_caller]
    fn assert_rel(a: f64, b: f64, rel: f64) {
        assert!(close(a, b, rel), "got {a:e}, expected {b:e} (rel err {:e})", ((a - b) / b).abs());
    }

    fn call1(name: &str, x: f64) -> f64 {
        dispatch(name, &[scalar(x)], 1).unwrap().unwrap()[0][[0, 0]]
    }

    fn call(name: &str, args: &[f64]) -> f64 {
        let args: Vec<Matrix> = args.iter().map(|&v| scalar(v)).collect();
        dispatch(name, &args, 1).unwrap().unwrap()[0][[0, 0]]
    }

    #[test]
    fn error_functions() {
        assert_rel(call1("erf", 0.5), 0.5204998778130465, 1e-14);
        assert_rel(call1("erf", 1.0), 0.8427007929497149, 1e-14);
        assert_rel(call1("erf", -3.0), -0.9999779095030014, 1e-14);
        assert_rel(call1("erfc", 1.0), 0.15729920705028513, 1e-14);
        assert_rel(call1("erfc", 3.0), 2.209049699858544e-05, 1e-13);
        assert_rel(call1("erfc", 5.0), 1.5374597944280349e-12, 1e-13);
        assert_rel(call1("erfc", 10.0), 2.088487583762545e-45, 1e-13);
        assert_rel(call1("erfc", 27.0), 5.23704643e-319, 1e-5);
        assert_rel(call1("erfc", -1.0), 1.8427007929497148, 1e-14);
        assert_rel(call1("erfcx", 1.0), 0.42758357615580705, 1e-14);
        assert_rel(call1("erfcx", 10.0), 0.05614099274382259, 1e-13);
        let x: f64 = 1e3;
        let asym = (1.0 - 0.5 / (x * x) + 0.75 / x.powi(4)) / (x * PI.sqrt());
        assert_rel(call1("erfcx", x), asym, 1e-14);
        assert_eq!(call1("erf", f64::INFINITY), 1.0);
        assert_eq!(call1("erfc", f64::NEG_INFINITY), 2.0);
        assert_eq!(call1("erfcx", f64::INFINITY), 0.0);
        assert!(call1("erf", f64::NAN).is_nan());
    }

    #[test]
    fn erfi_and_dawson() {
        assert_rel(call1("erfi", 1.0), 1.6504257587975428, 1e-14);
        assert_rel(call1("erfi", -0.5), -0.6149520946965110, 1e-13);
        assert_rel(call1("dawson", 0.5), 0.4244363835020223, 1e-13);
        assert_rel(call1("dawson", 1.0), 0.5380795069127684, 1e-14);
        assert_rel(call1("dawson", 2.0), 0.3013403889237920, 1e-13);
        // Series and asymptotic branches agree at the switch point.
        let below = (-49.0f64).exp() * erfi_series(7.0);
        assert_rel(call1("dawson", 7.0), below, 1e-14);
        assert_rel(call1("dawson", -10.0), -0.05025384718759853, 1e-12);
    }

    #[test]
    fn inverse_error_functions() {
        assert_rel(call1("erfinv", 0.5), 0.4769362762044699, 1e-14);
        assert_rel(call1("erfinv", 0.999), 2.326753765513525, 1e-14);
        assert_rel(call1("erfinv", -1e-10), -8.862269254527580e-11, 1e-13);
        assert_eq!(call1("erfinv", 1.0), f64::INFINITY);
        assert_eq!(call1("erfinv", -1.0), f64::NEG_INFINITY);
        assert!(call1("erfinv", 1.5).is_nan());
        for &x in &[1e-5, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99999] {
            assert_rel(erf_scalar(erfinv_scalar(x)), x, 1e-15);
        }
        for &y in &[1e-300, 1e-100, 1e-20, 1e-5, 0.3, 0.9, 1.5, 1.999] {
            assert_rel(erfc_scalar(erfcinv_scalar(y)), y, 1e-13);
        }
        assert_rel(call1("erfcinv", 1.5), -0.4769362762044699, 1e-14);
        assert_eq!(call1("erfcinv", 0.0), f64::INFINITY);
        assert_eq!(call1("erfcinv", 2.0), f64::NEG_INFINITY);
        assert!(call1("erfcinv", -0.1).is_nan());
    }

    #[test]
    fn gammaln_values() {
        assert_rel(call1("gammaln", 0.5), 0.5723649429247001, 1e-15);
        assert_rel(call1("gammaln", 10.0), 12.801827480081469, 1e-15);
        assert_rel(call1("gammaln", 100.0), 359.1342053695754, 1e-15);
        assert_rel(call1("gammaln", 1.5), -0.12078223763524522, 1e-14);
        assert_rel(call1("lgamma", 3.7), 1.4280723266653883, 1e-14);
        assert_rel(call1("gammaln", 1e-300), 690.7755278982137, 1e-15);
        assert_rel(call1("gammaln", 1.0 + 1e-8), -5.772156531688512e-9, 1e-12);
        assert_rel(call1("gammaln", -1.5), 0.8600470153764810, 1e-14);
        assert_eq!(call1("gammaln", 1.0), 0.0);
        assert_eq!(call1("gammaln", 2.0), 0.0);
        assert_eq!(call1("gammaln", -2.0), f64::INFINITY);
        assert_eq!(call1("gammaln", 0.0), f64::INFINITY);
        assert!(dispatch("gammaln", &[scalar(-0.5)], 1).is_err());
    }

    #[test]
    fn incomplete_gamma() {
        assert_rel(call("gammainc", &[1.0, 2.0]), 1.0 - 2.0 / 1f64.exp(), 1e-14);
        assert_rel(call("gammainc", &[10.0, 3.0]), 0.9972306042844884, 1e-14);
        assert_rel(call("gammainc", &[0.5, 0.5]), erf_scalar(0.5f64.sqrt()), 1e-14);
        let q = gammainc_tail(&scalar(10.0), &scalar(3.0), true).unwrap()[[0, 0]];
        assert_rel(q, 61.0 * (-10.0f64).exp(), 1e-13);
        // Small-a upper tail: Q(0.001, 1) without cancellation against P.
        let q = gammainc_tail(&scalar(1.0), &scalar(1e-3), true).unwrap()[[0, 0]];
        assert_rel(q, 2.196083575855564e-4, 1e-13);
        assert_rel(call("gammainc", &[1e-5, 30.0]), 3.769951145241386e-183, 1e-12);
        // Q(100, 100) = sum_{k<100} e^-100 100^k / k!.
        let mut sum = 0.0;
        let mut ln_term = -100.0;
        for k in 0..100 {
            if k > 0 {
                ln_term += (100.0f64).ln() - (k as f64).ln();
            }
            sum += ln_term.exp();
        }
        let q = gammainc_tail(&scalar(100.0), &scalar(100.0), true).unwrap()[[0, 0]];
        assert_rel(q, sum, 1e-12);
        let p = gammainc_tail(&row(vec![0.0, f64::INFINITY]), &scalar(2.0), false).unwrap();
        assert_eq!(p, row(vec![0.0, 1.0]));
        assert_eq!(call("gammainc", &[3.0, 0.0]), 1.0);
        assert!(dispatch("gammainc", &[scalar(-1.0), scalar(1.0)], 1).is_err());
        assert!(dispatch("gammainc", &[row(vec![1.0, 2.0]), row(vec![1.0, 2.0, 3.0])], 1).is_err());
    }

    #[test]
    fn beta_functions() {
        assert_rel(call("beta", &[2.0, 3.0]), 1.0 / 12.0, 1e-14);
        assert_rel(call("beta", &[0.5, 0.5]), PI, 1e-14);
        assert_rel(call("betaln", &[0.5, 0.5]), PI.ln(), 1e-14);
        let lf = |n: u32| (1..=n).map(|k| f64::from(k).ln()).sum::<f64>();
        assert_rel(call("betaln", &[20.0, 30.0]), lf(19) + lf(29) - lf(49), 1e-13);
        assert_rel(call("betaln", &[3.0, 40.0]), lf(2) + lf(39) - lf(42), 1e-13);
        assert_rel(call("beta", &[-0.5, 2.0]), -4.0, 1e-13);
        let m = dispatch("beta", &[row(vec![1.0, 2.0]), scalar(1.0)], 1).unwrap().unwrap();
        assert_rel(m[0][[0, 1]], 0.5, 1e-14);
    }

    #[test]
    fn incomplete_beta() {
        assert_rel(call("betainc", &[0.5, 2.0, 3.0]), 0.6875, 1e-14);
        assert_rel(call("betainc", &[0.2, 1.0, 1.0]), 0.2, 1e-14);
        let exact = 2.0 / PI * 0.3f64.sqrt().asin();
        assert_rel(call("betainc", &[0.3, 0.5, 0.5]), exact, 1e-13);
        let u = betainc_tail(&scalar(0.5), &scalar(2.0), &scalar(3.0), true).unwrap()[[0, 0]];
        assert_rel(u, 0.3125, 1e-14);
        // I_x(a, 1) = x^a; tiny upper tails are computed directly.
        assert_rel(call("betainc", &[1e-3, 3.0, 1.0]), 1e-9, 1e-13);
        let u = betainc_tail(&scalar(1e-3), &scalar(1.0), &scalar(3.0), true).unwrap()[[0, 0]];
        assert_rel(u, 0.999f64.powi(3), 1e-14);
        assert!(dispatch("betainc", &[scalar(1.5), scalar(1.0), scalar(1.0)], 1).is_err());
    }

    #[test]
    fn incomplete_beta_inverse() {
        assert_rel(call("betaincinv", &[0.6875, 2.0, 3.0]), 0.5, 1e-13);
        for &(a, b) in &[(0.5, 0.5), (2.0, 5.0), (0.1, 3.0), (50.0, 20.0)] {
            for &y in &[1e-10, 0.01, 0.5, 0.9, 0.999] {
                let x = call("betaincinv", &[y, a, b]);
                assert_rel(betainc_pair(x, a, b).0, y, 1e-11);
                let xu = betaincinv_tail(&scalar(y), &scalar(a), &scalar(b), true).unwrap()[[0, 0]];
                // Skip roots that are not representable below 1 (e.g. 1 - 2.5e-20).
                if xu < 1.0 - 1e-15 {
                    assert_rel(betainc_pair(xu, a, b).1, y, 1e-11);
                }
            }
        }
        assert_eq!(call("betaincinv", &[1.0, 2.0, 3.0]), 1.0);
    }

    #[test]
    fn exponential_integral() {
        assert_rel(call1("expint", 1.0), 0.21938393439552029, 1e-14);
        assert_rel(call1("expint", 0.1), 1.8229239584193906, 1e-14);
        assert_rel(call1("expint", 5.0), 0.001148295591275326, 1e-13);
        assert_rel(call1("expint", 10.0), 4.156968929685324e-06, 1e-13);
        assert_eq!(call1("expint", 0.0), f64::INFINITY);
        assert!(dispatch("expint", &[scalar(-1.0)], 1).is_err());
    }

    #[test]
    fn digamma_and_polygamma() {
        assert_rel(call1("psi", 1.0), -EULER_GAMMA, 1e-15);
        assert_rel(call1("psi", 0.5), -1.9635100260214235, 1e-15);
        assert_rel(call1("psi", -0.5), 0.03648997397857652, 1e-13);
        assert_rel(call1("psi", 10.0), 2.251752589066721, 1e-15);
        assert_rel(call1("psi", 1.4616321449683622), -9.241265521729427e-17, 1e-10);
        assert_rel(call1("psi", 1.5), 0.03648997397857652, 1e-15);
        assert_eq!(call1("psi", -3.0), f64::NEG_INFINITY);
        assert_rel(call("psi", &[1.0, 1.0]), PI * PI / 6.0, 1e-14);
        assert_rel(call("psi", &[1.0, 0.5]), PI * PI / 2.0, 1e-14);
        assert_rel(call("psi", &[2.0, 1.0]), -2.4041138063191885, 1e-14);
        assert_rel(call("psi", &[3.0, 1.0]), PI.powi(4) / 15.0, 1e-14);
        assert_rel(call("psi", &[0.0, 2.0]), 1.0 - EULER_GAMMA, 1e-15);
        assert!(dispatch("psi", &[scalar(1.0), scalar(-1.0)], 1).is_err());
        assert!(dispatch("psi", &[scalar(1.5), scalar(1.0)], 1).is_err());
    }

    #[test]
    fn binomial_coefficients() {
        assert_eq!(call("bincoeff", &[5.0, 2.0]), 10.0);
        assert_eq!(call("bincoeff", &[-1.0, 3.0]), -1.0);
        assert_rel(call("bincoeff", &[0.5, 2.0]), -0.125, 1e-15);
        assert_eq!(call("bincoeff", &[5.0, -1.0]), 0.0);
        assert_eq!(call("bincoeff", &[5.0, 7.0]), 0.0);
        assert_rel(call("bincoeff", &[100.0, 50.0]), 1.0089134454556419e29, 1e-13);
        assert_rel(call("bincoeff", &[1000.0, 500.0]), 2.7028824094543655e299, 1e-11);
        assert!(call("bincoeff", &[5.0, 2.5]).is_nan());
        let r = dispatch("bincoeff", &[scalar(4.0), row(vec![0.0, 1.0, 2.0])], 1).unwrap().unwrap();
        assert_eq!(r[0], row(vec![1.0, 4.0, 6.0]));
    }

    #[test]
    fn complete_elliptic_integrals() {
        let ke = |m: f64| {
            let r = dispatch("ellipke", &[scalar(m)], 2).unwrap().unwrap();
            (r[0][[0, 0]], r[1][[0, 0]])
        };
        let (k, e) = ke(0.5);
        assert_rel(k, 1.8540746773013719, 1e-14);
        assert_rel(e, 1.3506438810476755, 1e-14);
        let (k, e) = ke(0.9);
        assert_rel(k, 2.5780921133481733, 1e-14);
        assert_rel(e, 1.1047747327040733, 1e-14);
        let (k, e) = ke(-1.0);
        assert_rel(k, 1.3110287771460600, 1e-14);
        assert_rel(e, 1.9100988945138560, 1e-14);
        let (k, e) = ke(0.0);
        assert_rel(k, PI / 2.0, 1e-15);
        assert_rel(e, PI / 2.0, 1e-15);
        assert_eq!(ke(1.0), (f64::INFINITY, 1.0));
        assert!(dispatch("ellipke", &[scalar(1.5)], 1).is_err());
    }

    #[test]
    fn jacobi_elliptic_functions() {
        for &m in &[0.1, 0.5, 0.99] {
            let k = ellipke_scalar(m, EPS).unwrap().0;
            let r = dispatch("ellipj", &[scalar(k / 2.0), scalar(m)], 3).unwrap().unwrap();
            let mc: f64 = 1.0 - m;
            let root = 1.0 / (1.0 + mc.sqrt()).sqrt();
            assert_rel(r[0][[0, 0]], root, 1e-13);
            assert_rel(r[1][[0, 0]], mc.powf(0.25) * root, 1e-13);
            assert_rel(r[2][[0, 0]], mc.powf(0.25), 1e-13);
            let (sn, cn, dn) = ellipj_scalar(k, m);
            assert_rel(sn, 1.0, 1e-13);
            assert!(cn.abs() < 1e-7);
            assert_rel(dn, mc.sqrt(), 1e-7);
        }
        assert_eq!(ellipj_scalar(0.7, 0.0), (0.7f64.sin(), 0.7f64.cos(), 1.0));
        let (sn, cn, _) = ellipj_scalar(0.7, 1.0);
        assert_rel(sn, 0.7f64.tanh(), 1e-15);
        assert_rel(cn, 1.0 / 0.7f64.cosh(), 1e-15);
        let grid = dispatch("ellipj", &[crate::col(vec![0.1, 0.2]), row(vec![0.0, 0.5, 1.0])], 1)
            .unwrap()
            .unwrap();
        assert_eq!(grid[0].dim(), (2, 3));
        assert!(ellipj_scalar(0.5, 2.0).0.is_nan());
    }

    #[test]
    fn legendre_functions() {
        let p = dispatch("legendre", &[scalar(2.0), row(vec![0.5, -1.0])], 1).unwrap().unwrap();
        let p = &p[0];
        assert_eq!(p.dim(), (3, 2));
        assert_rel(p[[0, 0]], -0.125, 1e-15);
        assert_rel(p[[1, 0]], -1.299038105676658, 1e-14);
        assert_rel(p[[2, 0]], 2.25, 1e-14);
        assert_rel(p[[0, 1]], 1.0, 1e-15);
        assert_eq!(p[[1, 1]], 0.0);
        let s = legendre_norm(&scalar(2.0), &scalar(0.5), "sch").unwrap();
        assert_rel(s[[1, 0]], 0.75, 1e-14);
        assert_rel(s[[2, 0]], 2.25 * (2.0f64 / 24.0).sqrt(), 1e-14);
        let n = legendre_norm(&scalar(2.0), &scalar(0.5), "norm").unwrap();
        assert_rel(n[[0, 0]], -0.125 * 2.5f64.sqrt(), 1e-14);
        assert_rel(n[[1, 0]], 1.299038105676658 * (2.5f64 / 6.0).sqrt(), 1e-14);
        // P_10^0(0.3) from the explicit Legendre polynomial.
        let x: f64 = 0.3;
        let p10 = (46189.0 * x.powi(10) - 109395.0 * x.powi(8) + 90090.0 * x.powi(6)
            - 30030.0 * x.powi(4) + 3465.0 * x.powi(2) - 63.0)
            / 256.0;
        let l = legendre_norm(&scalar(10.0), &scalar(x), "unnorm").unwrap();
        assert_rel(l[[0, 0]], p10, 1e-13);
        assert!(dispatch("legendre", &[scalar(1.0), scalar(1.5)], 1).is_err());
        assert!(legendre_norm(&scalar(1.0), &scalar(0.5), "bogus").is_err());
    }

    #[test]
    fn dispatch_errors_and_shapes() {
        assert!(dispatch("not_special", &[], 1).unwrap().is_none());
        assert!(dispatch("erf", &[], 1).is_err());
        assert_eq!(dispatch("erf", &[scalar(1.0), scalar(2.0)], 1).unwrap_err().0, "Invalid call to erf");
        let m = Matrix::from_shape_vec((2, 2), vec![0.0, 0.5, 1.0, 2.0]).unwrap();
        assert_eq!(dispatch("erf", &[m], 1).unwrap().unwrap()[0].dim(), (2, 2));
    }
}
