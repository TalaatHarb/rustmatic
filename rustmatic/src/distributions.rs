//! Probability distributions and random number generators (Octave's "Distributions" and
//! "Random Number Generation" categories).
//!
//! For every supported family there are scalar `*pdf`, `*cdf` and `*inv` functions (probability
//! density or mass, cumulative distribution and quantile) and a matching sampler used by the
//! `*rnd` builtins. Matrix builtins broadcast parameters elementwise with scalar expansion;
//! invalid parameters produce NaN as in Octave. Random draws use the shared generator
//! [`crate::builtin::rand_f64`], so `rand('seed', ...)` makes them reproducible.

use crate::builtin::rand_f64;
use crate::special_functions::{
    betainc_tail, betaincinv_tail, betaln_checked, bincoeff_scalar, erfc_scalar, erfcinv_scalar,
    gammainc_tail, lgamma_signed,
};
use crate::{Error, Matrix, Result};
use std::f64::consts::{PI, SQRT_2};

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;
const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

// ---------------------------------------------------------------------------------------------
// Numerical helpers
// ---------------------------------------------------------------------------------------------

fn s1(v: f64) -> Matrix {
    Matrix::from_elem((1, 1), v)
}

fn lgamma(x: f64) -> f64 {
    lgamma_signed(x).0
}

fn gt0(x: f64) -> bool {
    x > 0.0
}

fn ge0(x: f64) -> bool {
    x >= 0.0
}

fn is_int(x: f64) -> bool {
    x.is_finite() && x == x.floor()
}

fn in_unit(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

/// `x * ln(1 + y)`, defined as 0 when `x = 0`.
fn xlog1py(x: f64, y: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x * y.ln_1p() }
}

/// `x * ln(y)`, defined as 0 when `x = 0`.
fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x * y.ln() }
}

/// ln C(n, k) for real `n >= k >= 0`.
fn ln_bincoeff(n: f64, k: f64) -> f64 {
    lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0)
}

/// Regularized incomplete gamma `P(a, x)` (or `Q(a, x)` when `upper`).
fn gammainc_s(x: f64, a: f64, upper: bool) -> f64 {
    if !ge0(x) || !ge0(a) {
        return NAN;
    }
    gammainc_tail(&s1(x), &s1(a), upper).map_or(NAN, |m| m[[0, 0]])
}

/// Regularized incomplete beta `I_x(a, b)` (or `1 - I_x(a, b)` when `upper`).
fn betainc_s(x: f64, a: f64, b: f64, upper: bool) -> f64 {
    if x.is_nan() || !ge0(a) || !ge0(b) {
        return NAN;
    }
    betainc_tail(&s1(x.clamp(0.0, 1.0)), &s1(a), &s1(b), upper).map_or(NAN, |m| m[[0, 0]])
}

/// Inverse of the regularized incomplete beta function in its lower (or upper) tail.
fn betaincinv_s(y: f64, a: f64, b: f64, upper: bool) -> f64 {
    if !in_unit(y) || !gt0(a) || !gt0(b) {
        return NAN;
    }
    betaincinv_tail(&s1(y), &s1(a), &s1(b), upper).map_or(NAN, |m| m[[0, 0]])
}

fn lbeta(a: f64, b: f64) -> f64 {
    betaln_checked(a, b).unwrap_or(NAN)
}

/// Smallest integer `k` in `[lo_b, hi_b]` with `cdf(k) >= y`, found by exponential search from
/// `guess` followed by bisection. `cdf` must be non-decreasing and reach 1 at `hi_b`.
fn discrete_search(y: f64, lo_b: f64, hi_b: f64, guess: f64, cdf: impl Fn(f64) -> f64) -> f64 {
    let k = if guess.is_finite() { guess.round() } else { lo_b };
    let k = k.max(lo_b).min(hi_b);
    let (mut lo, mut hi);
    if cdf(k) >= y {
        hi = k;
        let mut step = 1.0;
        loop {
            let t = hi - step;
            if t < lo_b {
                lo = lo_b - 1.0;
                break;
            }
            if cdf(t) >= y {
                hi = t;
                step *= 2.0;
            } else {
                lo = t;
                break;
            }
        }
    } else {
        lo = k;
        let mut step = 1.0;
        loop {
            let t = lo + step;
            if t >= hi_b {
                hi = hi_b;
                break;
            }
            if cdf(t) >= y {
                hi = t;
                break;
            }
            lo = t;
            step *= 2.0;
            if step > 1e300 {
                return INF;
            }
        }
    }
    while hi - lo > 1.0 {
        let mid = ((lo + hi) / 2.0).floor();
        if cdf(mid) >= y {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Standard normal quantile.
fn z_of(p: f64) -> f64 {
    -SQRT_2 * erfcinv_scalar(2.0 * p)
}

// ---------------------------------------------------------------------------------------------
// Normal, log-normal
// ---------------------------------------------------------------------------------------------

fn sigma_ok(sigma: f64) -> bool {
    sigma > 0.0 && sigma < INF
}

/// Normal density `exp(-(x-mu)^2 / (2 sigma^2)) / (sigma sqrt(2 pi))`; NaN unless
/// `0 < sigma < Inf`.
pub fn normpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    if !sigma_ok(sigma) || x.is_nan() || mu.is_nan() {
        return NAN;
    }
    let z = (x - mu) / sigma;
    FRAC_1_SQRT_2PI * (-0.5 * z * z).exp() / sigma
}

/// Normal cumulative distribution `P(X <= x) = erfc(-(x-mu) / (sigma sqrt 2)) / 2`; NaN unless
/// `0 < sigma < Inf`.
pub fn normcdf(x: f64, mu: f64, sigma: f64) -> f64 {
    if !sigma_ok(sigma) || x.is_nan() || mu.is_nan() {
        return NAN;
    }
    0.5 * erfc_scalar(-(x - mu) / (sigma * SQRT_2))
}

/// Normal quantile `mu - sigma sqrt(2) erfcinv(2 p)` for `p` in `[0, 1]` (`±Inf` at the ends).
pub fn norminv(p: f64, mu: f64, sigma: f64) -> f64 {
    if !sigma_ok(sigma) || !in_unit(p) || mu.is_nan() {
        return NAN;
    }
    mu + sigma * z_of(p)
}

/// Log-normal density: `ln X ~ N(mu, sigma^2)`, so
/// `f(x) = exp(-(ln x - mu)^2 / (2 sigma^2)) / (x sigma sqrt(2 pi))` for `x > 0`, else 0.
pub fn lognpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    if !sigma_ok(sigma) || x.is_nan() || mu.is_nan() {
        NAN
    } else if x <= 0.0 || x.is_infinite() {
        0.0
    } else {
        normpdf(x.ln(), mu, sigma) / x
    }
}

/// Log-normal cumulative distribution `normcdf(ln x, mu, sigma)` for `x > 0`, else 0.
pub fn logncdf(x: f64, mu: f64, sigma: f64) -> f64 {
    if !sigma_ok(sigma) || x.is_nan() || mu.is_nan() {
        NAN
    } else if x <= 0.0 {
        0.0
    } else {
        normcdf(x.ln(), mu, sigma)
    }
}

/// Log-normal quantile `exp(norminv(p, mu, sigma))`.
pub fn logninv(p: f64, mu: f64, sigma: f64) -> f64 {
    norminv(p, mu, sigma).exp()
}

// ---------------------------------------------------------------------------------------------
// Exponential, gamma, chi-square, Weibull
// ---------------------------------------------------------------------------------------------

/// Exponential density with mean `mu`: `exp(-x/mu) / mu` for `x >= 0`; NaN unless `mu > 0`.
pub fn exppdf(x: f64, mu: f64) -> f64 {
    if !gt0(mu) || x.is_nan() {
        NAN
    } else if x < 0.0 {
        0.0
    } else {
        (-x / mu).exp() / mu
    }
}

/// Exponential cumulative distribution `1 - exp(-x/mu)` for `x >= 0`.
pub fn expcdf(x: f64, mu: f64) -> f64 {
    if !gt0(mu) || x.is_nan() {
        NAN
    } else if x <= 0.0 {
        0.0
    } else {
        -(-x / mu).exp_m1()
    }
}

/// Exponential quantile `-mu ln(1 - p)`.
pub fn expinv(p: f64, mu: f64) -> f64 {
    if !gt0(mu) || !in_unit(p) { NAN } else { -mu * (-p).ln_1p() }
}

fn gam_ok(a: f64, b: f64) -> bool {
    a > 0.0 && a < INF && b > 0.0 && b < INF
}

/// Gamma density with shape `a` and scale `b`:
/// `x^(a-1) exp(-x/b) / (Gamma(a) b^a)` for `x >= 0`; NaN unless `a, b` are positive and finite.
pub fn gampdf(x: f64, a: f64, b: f64) -> f64 {
    if !gam_ok(a, b) || x.is_nan() {
        return NAN;
    }
    if x < 0.0 || x == INF {
        0.0
    } else if x == 0.0 {
        if a < 1.0 {
            INF
        } else if a == 1.0 {
            1.0 / b
        } else {
            0.0
        }
    } else {
        let y = x / b;
        ((a - 1.0) * y.ln() - y - lgamma(a)).exp() / b
    }
}

/// Gamma cumulative distribution `P(a, x/b)` (regularized lower incomplete gamma).
pub fn gamcdf(x: f64, a: f64, b: f64) -> f64 {
    if !gam_ok(a, b) || x.is_nan() {
        NAN
    } else if x <= 0.0 {
        0.0
    } else {
        gammainc_s(x / b, a, false)
    }
}

/// Solves `P(a, x) = p` for `x >= 0` (unit scale) by safeguarded Newton iteration.
fn gaminv_unit(p: f64, a: f64) -> f64 {
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return INF;
    }
    let lga = lgamma(a);
    let mut x = if a >= 1.0 {
        let c = 1.0 / (9.0 * a);
        let t = 1.0 - c + z_of(p) * c.sqrt();
        a * t * t * t
    } else {
        NAN
    };
    if !(x > 0.0 && x.is_finite()) {
        // Small-x behaviour P(a, x) ~ x^a / Gamma(a + 1).
        x = ((p.ln() + lgamma(a + 1.0)) / a).exp();
        if !(x > 0.0 && x.is_finite()) {
            x = a.max(1.0);
        }
    }
    let (mut lo, mut hi) = (0.0f64, INF);
    for _ in 0..500 {
        // r > 0 means x is too large.
        let r = if p <= 0.5 {
            gammainc_s(x, a, false) - p
        } else {
            (1.0 - p) - gammainc_s(x, a, true)
        };
        if r > 0.0 {
            hi = x;
        } else if r < 0.0 {
            lo = x;
        } else {
            return x;
        }
        let pdf = ((a - 1.0) * x.ln() - x - lga).exp();
        let mut xn = x - r / pdf;
        if !(xn > lo && xn < hi) {
            xn = if hi.is_infinite() {
                2.0 * x
            } else if lo == 0.0 {
                hi / 16.0
            } else if hi / lo > 4.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            };
        }
        if (xn - x).abs() <= 2.0 * f64::EPSILON * xn || (hi.is_finite() && hi - lo <= 4.0 * f64::EPSILON * hi)
        {
            return xn;
        }
        x = xn;
    }
    x
}

/// Gamma quantile: the `x` with `gamcdf(x, a, b) = p` (Newton iteration on the incomplete gamma).
pub fn gaminv(p: f64, a: f64, b: f64) -> f64 {
    if !gam_ok(a, b) || !in_unit(p) { NAN } else { b * gaminv_unit(p, a) }
}

/// Chi-square density with `n` degrees of freedom: `gampdf(x, n/2, 2)`; NaN unless `n > 0`.
pub fn chi2pdf(x: f64, n: f64) -> f64 {
    gampdf(x, n / 2.0, 2.0)
}

/// Chi-square cumulative distribution `P(n/2, x/2)`.
pub fn chi2cdf(x: f64, n: f64) -> f64 {
    gamcdf(x, n / 2.0, 2.0)
}

/// Chi-square quantile `gaminv(p, n/2, 2)`.
pub fn chi2inv(p: f64, n: f64) -> f64 {
    gaminv(p, n / 2.0, 2.0)
}

fn wbl_ok(scale: f64, shape: f64) -> bool {
    scale > 0.0 && scale < INF && shape > 0.0 && shape < INF
}

/// Weibull density with scale `l` and shape `k`:
/// `(k/l) (x/l)^(k-1) exp(-(x/l)^k)` for `x >= 0`.
pub fn wblpdf(x: f64, scale: f64, shape: f64) -> f64 {
    if !wbl_ok(scale, shape) || x.is_nan() {
        return NAN;
    }
    if x < 0.0 || x == INF {
        0.0
    } else if x == 0.0 {
        if shape < 1.0 {
            INF
        } else if shape == 1.0 {
            1.0 / scale
        } else {
            0.0
        }
    } else {
        let y = x / scale;
        shape / scale * y.powf(shape - 1.0) * (-y.powf(shape)).exp()
    }
}

/// Weibull cumulative distribution `1 - exp(-(x/l)^k)` for `x >= 0`.
pub fn wblcdf(x: f64, scale: f64, shape: f64) -> f64 {
    if !wbl_ok(scale, shape) || x.is_nan() {
        NAN
    } else if x <= 0.0 {
        0.0
    } else {
        -(-(x / scale).powf(shape)).exp_m1()
    }
}

/// Weibull quantile `l (-ln(1 - p))^(1/k)`.
pub fn wblinv(p: f64, scale: f64, shape: f64) -> f64 {
    if !wbl_ok(scale, shape) || !in_unit(p) {
        NAN
    } else {
        scale * (-(-p).ln_1p()).powf(1.0 / shape)
    }
}

// ---------------------------------------------------------------------------------------------
// Beta, F, Student t
// ---------------------------------------------------------------------------------------------

fn beta_ok(a: f64, b: f64) -> bool {
    a > 0.0 && a < INF && b > 0.0 && b < INF
}

/// Beta density `x^(a-1) (1-x)^(b-1) / B(a, b)` on `[0, 1]` (0 outside); NaN unless
/// `a, b > 0`.
pub fn betapdf(x: f64, a: f64, b: f64) -> f64 {
    if !beta_ok(a, b) || x.is_nan() {
        return NAN;
    }
    if !(0.0..=1.0).contains(&x) {
        0.0
    } else if x == 0.0 {
        if a < 1.0 {
            INF
        } else if a == 1.0 {
            b
        } else {
            0.0
        }
    } else if x == 1.0 {
        if b < 1.0 {
            INF
        } else if b == 1.0 {
            a
        } else {
            0.0
        }
    } else {
        ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - lbeta(a, b)).exp()
    }
}

/// Beta cumulative distribution `I_x(a, b)` (regularized incomplete beta).
pub fn betacdf(x: f64, a: f64, b: f64) -> f64 {
    if !beta_ok(a, b) || x.is_nan() {
        NAN
    } else if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        betainc_s(x, a, b, false)
    }
}

/// Beta quantile: the `x` with `I_x(a, b) = p`.
pub fn betainv(p: f64, a: f64, b: f64) -> f64 {
    if !beta_ok(a, b) { NAN } else { betaincinv_s(p, a, b, false) }
}

/// F density with `m` numerator and `n` denominator degrees of freedom:
/// `(m/n)^(m/2) x^(m/2-1) (1 + m x/n)^(-(m+n)/2) / B(m/2, n/2)` for `x >= 0`.
pub fn fpdf(x: f64, m: f64, n: f64) -> f64 {
    if !beta_ok(m, n) || x.is_nan() {
        return NAN;
    }
    if x < 0.0 || x == INF {
        0.0
    } else if x == 0.0 {
        if m < 2.0 {
            INF
        } else if m == 2.0 {
            1.0
        } else {
            0.0
        }
    } else {
        let (hm, hn) = (m / 2.0, n / 2.0);
        (hm * (m / n).ln() + (hm - 1.0) * x.ln() - (hm + hn) * (m * x / n).ln_1p() - lbeta(hm, hn))
            .exp()
    }
}

/// F cumulative distribution `I_{m x/(m x + n)}(m/2, n/2)`.
pub fn fcdf(x: f64, m: f64, n: f64) -> f64 {
    if !beta_ok(m, n) || x.is_nan() {
        return NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x == INF {
        return 1.0;
    }
    let mx = m * x;
    if mx > n {
        betainc_s(n / (n + mx), n / 2.0, m / 2.0, true)
    } else {
        betainc_s(mx / (n + mx), m / 2.0, n / 2.0, false)
    }
}

/// F quantile: `x = n q / (m (1 - q))` where `I_q(m/2, n/2) = p`.
pub fn finv(p: f64, m: f64, n: f64) -> f64 {
    if !beta_ok(m, n) || !in_unit(p) {
        return NAN;
    }
    if p == 1.0 {
        return INF;
    }
    let q = betaincinv_s(p, m / 2.0, n / 2.0, false);
    let one_minus_q = betaincinv_s(p, n / 2.0, m / 2.0, true);
    n * q / (m * one_minus_q)
}

/// Student t density with `n` degrees of freedom:
/// `Gamma((n+1)/2) / (sqrt(n pi) Gamma(n/2)) (1 + x^2/n)^(-(n+1)/2)`; `n = Inf` gives the
/// standard normal. NaN unless `n > 0`.
pub fn tpdf(x: f64, n: f64) -> f64 {
    if !gt0(n) || x.is_nan() {
        return NAN;
    }
    if n == INF {
        return normpdf(x, 0.0, 1.0);
    }
    (lgamma((n + 1.0) / 2.0) - lgamma(n / 2.0) - 0.5 * (n * PI).ln()
        - (n + 1.0) / 2.0 * (x * x / n).ln_1p())
    .exp()
}

/// Student t cumulative distribution, via `P(|T| > |x|) = I_{n/(n+x^2)}(n/2, 1/2)`.
pub fn tcdf(x: f64, n: f64) -> f64 {
    if !gt0(n) || x.is_nan() {
        return NAN;
    }
    if n == INF {
        return normcdf(x, 0.0, 1.0);
    }
    let x2 = x * x;
    let tail = 0.5 * betainc_s(n / (n + x2), n / 2.0, 0.5, false);
    if tail < 0.25 {
        if x > 0.0 { 1.0 - tail } else { tail }
    } else {
        let s = 0.5 * betainc_s(x2 / (n + x2), 0.5, n / 2.0, false);
        if x < 0.0 { 0.5 - s } else { 0.5 + s }
    }
}

/// Student t quantile: inverse of [`tcdf`] via the inverse incomplete beta function.
pub fn tinv(p: f64, n: f64) -> f64 {
    if !gt0(n) || !in_unit(p) {
        return NAN;
    }
    if n == INF {
        return z_of(p);
    }
    if p == 0.0 {
        return -INF;
    }
    if p == 1.0 {
        return INF;
    }
    if n == 1.0 {
        return cauchy_inv(p, 0.0, 1.0);
    }
    let sign = if p < 0.5 { -1.0 } else { 1.0 };
    let mag = if (0.25..=0.75).contains(&p) {
        // s = x^2 / (n + x^2) with I_s(1/2, n/2) = |2p - 1|.
        let d = (2.0 * p - 1.0).abs();
        let s = betaincinv_s(d, 0.5, n / 2.0, false);
        let one_minus_s = betaincinv_s(d, n / 2.0, 0.5, true);
        (n * s / one_minus_s).sqrt()
    } else {
        // t = n / (n + x^2) with I_t(n/2, 1/2) = 2 min(p, 1-p).
        let q = 2.0 * p.min(1.0 - p);
        let t = betaincinv_s(q, n / 2.0, 0.5, false);
        let one_minus_t = betaincinv_s(q, 0.5, n / 2.0, true);
        (n * one_minus_t / t).sqrt()
    };
    sign * mag
}

// ---------------------------------------------------------------------------------------------
// Cauchy, Laplace, logistic, uniform
// ---------------------------------------------------------------------------------------------

fn loc_scale_ok(loc: f64, scale: f64) -> bool {
    loc.is_finite() && scale > 0.0 && scale < INF
}

/// Cauchy density `1 / (pi s (1 + ((x - l)/s)^2))` with location `l` and scale `s > 0`.
pub fn cauchy_pdf(x: f64, location: f64, scale: f64) -> f64 {
    if !loc_scale_ok(location, scale) || x.is_nan() {
        return NAN;
    }
    let z = (x - location) / scale;
    1.0 / (PI * scale * (1.0 + z * z))
}

/// Cauchy cumulative distribution `1/2 + atan((x - l)/s) / pi`.
pub fn cauchy_cdf(x: f64, location: f64, scale: f64) -> f64 {
    if !loc_scale_ok(location, scale) || x.is_nan() {
        return NAN;
    }
    0.5 + ((x - location) / scale).atan() / PI
}

/// Cauchy quantile `l + s tan(pi (p - 1/2))` (`±Inf` at `p = 0, 1`).
pub fn cauchy_inv(p: f64, location: f64, scale: f64) -> f64 {
    if !loc_scale_ok(location, scale) || !in_unit(p) {
        NAN
    } else if p == 0.0 {
        -INF
    } else if p == 1.0 {
        INF
    } else if p == 0.5 {
        location
    } else if p < 0.5 {
        location - scale / (PI * p).tan()
    } else {
        location + scale / (PI * (1.0 - p)).tan()
    }
}

/// Standard Laplace density `exp(-|x|) / 2`.
pub fn laplace_pdf(x: f64) -> f64 {
    0.5 * (-x.abs()).exp()
}

/// Standard Laplace cumulative distribution: `e^x / 2` for `x < 0`, `1 - e^-x / 2` otherwise.
pub fn laplace_cdf(x: f64) -> f64 {
    if x < 0.0 { 0.5 * x.exp() } else { 1.0 - 0.5 * (-x).exp() }
}

/// Standard Laplace quantile: `ln(2p)` for `p < 1/2`, `-ln(2(1-p))` otherwise.
pub fn laplace_inv(p: f64) -> f64 {
    if !in_unit(p) {
        NAN
    } else if p < 0.5 {
        (2.0 * p).ln()
    } else {
        -(2.0 * (1.0 - p)).ln()
    }
}

/// Standard logistic density `e^-x / (1 + e^-x)^2`.
pub fn logistic_pdf(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    e / ((1.0 + e) * (1.0 + e))
}

/// Standard logistic cumulative distribution `1 / (1 + e^-x)`.
pub fn logistic_cdf(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Standard logistic quantile `ln(p / (1 - p))`.
pub fn logistic_inv(p: f64) -> f64 {
    if !in_unit(p) { NAN } else { p.ln() - (-p).ln_1p() }
}

fn unif_ok(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && a < b
}

/// Continuous uniform density `1 / (b - a)` on `[a, b]` (0 outside); NaN unless `a < b`.
pub fn unifpdf(x: f64, a: f64, b: f64) -> f64 {
    if !unif_ok(a, b) || x.is_nan() {
        NAN
    } else if x >= a && x <= b {
        1.0 / (b - a)
    } else {
        0.0
    }
}

/// Continuous uniform cumulative distribution `(x - a) / (b - a)` clipped to `[0, 1]`.
pub fn unifcdf(x: f64, a: f64, b: f64) -> f64 {
    if !unif_ok(a, b) || x.is_nan() {
        NAN
    } else if x <= a {
        0.0
    } else if x >= b {
        1.0
    } else {
        (x - a) / (b - a)
    }
}

/// Continuous uniform quantile `a + p (b - a)`.
pub fn unifinv(p: f64, a: f64, b: f64) -> f64 {
    if !unif_ok(a, b) || !in_unit(p) { NAN } else { a + p * (b - a) }
}

// ---------------------------------------------------------------------------------------------
// Discrete parametric families
// ---------------------------------------------------------------------------------------------

fn bino_ok(n: f64, p: f64) -> bool {
    is_int(n) && n >= 0.0 && in_unit(p)
}

/// Binomial probability mass `C(n, x) p^x (1-p)^(n-x)` for integer `0 <= x <= n`; NaN unless
/// `n` is a non-negative integer and `0 <= p <= 1`.
pub fn binopdf(x: f64, n: f64, p: f64) -> f64 {
    if !bino_ok(n, p) || x.is_nan() {
        return NAN;
    }
    if !is_int(x) || x < 0.0 || x > n {
        return 0.0;
    }
    let tail = (xlogy(x, p) + xlog1py(n - x, -p)).exp();
    if n <= 1000.0 {
        bincoeff_scalar(n, x) * tail
    } else {
        (ln_bincoeff(n, x) + xlogy(x, p) + xlog1py(n - x, -p)).exp()
    }
}

/// Binomial cumulative distribution `sum_{k <= x} binopdf(k, n, p) = 1 - I_p(k+1, n-k)`,
/// `k = floor(x)`.
pub fn binocdf(x: f64, n: f64, p: f64) -> f64 {
    if !bino_ok(n, p) || x.is_nan() {
        NAN
    } else if x < 0.0 {
        0.0
    } else if x >= n {
        1.0
    } else {
        let k = x.floor();
        betainc_s(p, k + 1.0, n - k, true)
    }
}

/// Binomial quantile: the smallest integer `x` with `binocdf(x, n, p) >= y`.
pub fn binoinv(y: f64, n: f64, p: f64) -> f64 {
    if !bino_ok(n, p) || !in_unit(y) {
        return NAN;
    }
    if y == 1.0 {
        return n;
    }
    let guess = n * p + z_of(y) * (n * p * (1.0 - p)).sqrt();
    discrete_search(y, 0.0, n, guess, |k| binocdf(k, n, p))
}

/// Poisson probability mass `lambda^x e^-lambda / x!` for integer `x >= 0`; NaN unless
/// `lambda > 0`.
pub fn poisspdf(x: f64, lambda: f64) -> f64 {
    if !(lambda > 0.0 && lambda < INF) || x.is_nan() {
        NAN
    } else if !is_int(x) || x < 0.0 {
        0.0
    } else {
        (x * lambda.ln() - lambda - lgamma(x + 1.0)).exp()
    }
}

/// Poisson cumulative distribution `Q(floor(x) + 1, lambda)` (upper regularized gamma).
pub fn poisscdf(x: f64, lambda: f64) -> f64 {
    if !(lambda > 0.0 && lambda < INF) || x.is_nan() {
        NAN
    } else if x < 0.0 {
        0.0
    } else if x == INF {
        1.0
    } else {
        gammainc_s(lambda, x.floor() + 1.0, true)
    }
}

/// Poisson quantile: the smallest integer `x` with `poisscdf(x, lambda) >= y` (`Inf` at `y = 1`).
pub fn poissinv(y: f64, lambda: f64) -> f64 {
    if !(lambda > 0.0 && lambda < INF) || !in_unit(y) {
        return NAN;
    }
    if y == 1.0 {
        return INF;
    }
    let guess = lambda + z_of(y) * lambda.sqrt();
    discrete_search(y, 0.0, INF, guess, |k| poisscdf(k, lambda))
}

/// Geometric probability mass `p (1-p)^x`: probability of `x` failures before the first
/// success, integer `x >= 0`; NaN unless `0 <= p <= 1`.
pub fn geopdf(x: f64, p: f64) -> f64 {
    if !in_unit(p) || x.is_nan() {
        NAN
    } else if !is_int(x) || x < 0.0 {
        0.0
    } else {
        p * xlog1py(x, -p).exp()
    }
}

/// Geometric cumulative distribution `1 - (1-p)^(floor(x) + 1)`.
pub fn geocdf(x: f64, p: f64) -> f64 {
    if !in_unit(p) || x.is_nan() {
        NAN
    } else if x < 0.0 {
        0.0
    } else if x == INF {
        if p > 0.0 { 1.0 } else { 0.0 }
    } else {
        -((x.floor() + 1.0) * (-p).ln_1p()).exp_m1()
    }
}

/// Geometric quantile: the smallest integer `x` with `geocdf(x, p) >= y`.
pub fn geoinv(y: f64, p: f64) -> f64 {
    if !in_unit(p) || !in_unit(y) {
        return NAN;
    }
    if y == 1.0 {
        return INF;
    }
    if p == 0.0 {
        return NAN;
    }
    let guess = ((-y).ln_1p() / (-p).ln_1p() - 1.0).ceil().max(0.0);
    discrete_search(y, 0.0, INF, guess, |k| geocdf(k, p))
}

fn nbin_ok(n: f64, p: f64) -> bool {
    n > 0.0 && n < INF && p > 0.0 && p <= 1.0
}

/// Negative binomial probability mass `C(x+n-1, x) p^n (1-p)^x`: probability of `x` failures
/// before the `n`-th success (`n > 0` may be real, `0 < p <= 1`).
pub fn nbinpdf(x: f64, n: f64, p: f64) -> f64 {
    if !nbin_ok(n, p) || x.is_nan() {
        NAN
    } else if !is_int(x) || x < 0.0 {
        0.0
    } else {
        (lgamma(x + n) - lgamma(n) - lgamma(x + 1.0) + n * p.ln() + xlog1py(x, -p)).exp()
    }
}

/// Negative binomial cumulative distribution `I_p(n, floor(x) + 1)`.
pub fn nbincdf(x: f64, n: f64, p: f64) -> f64 {
    if !nbin_ok(n, p) || x.is_nan() {
        NAN
    } else if x < 0.0 {
        0.0
    } else if x == INF || p == 1.0 {
        1.0
    } else {
        betainc_s(p, n, x.floor() + 1.0, false)
    }
}

/// Negative binomial quantile: the smallest integer `x` with `nbincdf(x, n, p) >= y`.
pub fn nbininv(y: f64, n: f64, p: f64) -> f64 {
    if !nbin_ok(n, p) || !in_unit(y) {
        return NAN;
    }
    if p == 1.0 {
        return 0.0;
    }
    if y == 1.0 {
        return INF;
    }
    let mean = n * (1.0 - p) / p;
    let guess = mean + z_of(y) * (mean / p).sqrt();
    discrete_search(y, 0.0, INF, guess, |k| nbincdf(k, n, p))
}

fn hyge_ok(t: f64, m: f64, n: f64) -> bool {
    is_int(t) && is_int(m) && is_int(n) && t >= 0.0 && m >= 0.0 && n >= 0.0 && m <= t && n <= t
}

fn hyge_support(t: f64, m: f64, n: f64) -> (f64, f64) {
    ((n + m - t).max(0.0), n.min(m))
}

/// Hypergeometric probability mass `C(m, x) C(t-m, n-x) / C(t, n)`: probability of `x` marked
/// items when drawing `n` of `t` items without replacement, `m` of which are marked.
pub fn hygepdf(x: f64, t: f64, m: f64, n: f64) -> f64 {
    if !hyge_ok(t, m, n) || x.is_nan() {
        return NAN;
    }
    let (lo, hi) = hyge_support(t, m, n);
    if !is_int(x) || x < lo || x > hi {
        0.0
    } else {
        (ln_bincoeff(m, x) + ln_bincoeff(t - m, n - x) - ln_bincoeff(t, n)).exp()
    }
}

/// Hypergeometric cumulative distribution `sum_{k <= x} hygepdf(k, t, m, n)`.
pub fn hygecdf(x: f64, t: f64, m: f64, n: f64) -> f64 {
    if !hyge_ok(t, m, n) || x.is_nan() {
        return NAN;
    }
    let (lo, hi) = hyge_support(t, m, n);
    if x < lo {
        return 0.0;
    }
    if x >= hi {
        return 1.0;
    }
    let mut k = lo;
    let mut s = 0.0;
    while k <= x.floor() {
        s += hygepdf(k, t, m, n);
        k += 1.0;
    }
    s.min(1.0)
}

/// Hypergeometric quantile: the smallest integer `x` with `hygecdf(x, t, m, n) >= y`.
pub fn hygeinv(y: f64, t: f64, m: f64, n: f64) -> f64 {
    if !hyge_ok(t, m, n) || !in_unit(y) {
        return NAN;
    }
    let (lo, hi) = hyge_support(t, m, n);
    if y == 1.0 {
        return hi;
    }
    let guess = if t > 0.0 { n * m / t } else { 0.0 };
    discrete_search(y, lo, hi, guess, |k| hygecdf(k, t, m, n))
}

fn unid_ok(n: f64) -> bool {
    is_int(n) && n > 0.0
}

/// Discrete uniform probability mass `1/n` on `{1, ..., n}`; NaN unless `n` is a positive integer.
pub fn unidpdf(x: f64, n: f64) -> f64 {
    if !unid_ok(n) || x.is_nan() {
        NAN
    } else if is_int(x) && x >= 1.0 && x <= n {
        1.0 / n
    } else {
        0.0
    }
}

/// Discrete uniform cumulative distribution `floor(x) / n` clipped to `[0, 1]`.
pub fn unidcdf(x: f64, n: f64) -> f64 {
    if !unid_ok(n) || x.is_nan() {
        NAN
    } else if x < 1.0 {
        0.0
    } else if x >= n {
        1.0
    } else {
        x.floor() / n
    }
}

/// Discrete uniform quantile `max(ceil(n p), 1)`.
pub fn unidinv(p: f64, n: f64) -> f64 {
    if !unid_ok(n) || !in_unit(p) { NAN } else { (n * p).ceil().max(1.0) }
}

/// Kolmogorov–Smirnov limiting distribution
/// `K(x) = 1 + 2 sum_{k>=1} (-1)^k exp(-2 k^2 x^2)` for `x > 0` (0 otherwise), summed until
/// terms fall below `tol`. For `x < 1` the equivalent faster-converging series
/// `sqrt(2 pi)/x sum_{k>=1} exp(-(2k-1)^2 pi^2 / (8 x^2))` is used.
pub fn kolmogorov_smirnov_cdf(x: f64, tol: f64) -> f64 {
    if x.is_nan() {
        return NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x == INF {
        return 1.0;
    }
    let tol = if tol > 0.0 { tol } else { f64::EPSILON };
    let mut sum = 0.0;
    if x < 1.0 {
        for k in 1..10_000 {
            let j = (2 * k - 1) as f64;
            let t = (-j * j * PI * PI / (8.0 * x * x)).exp();
            sum += t;
            if t <= tol * sum.abs().max(f64::MIN_POSITIVE) {
                break;
            }
        }
        (2.0 * PI).sqrt() / x * sum
    } else {
        for k in 1..10_000 {
            let kf = k as f64;
            let t = (-2.0 * kf * kf * x * x).exp();
            sum += if k % 2 == 1 { -t } else { t };
            if t <= tol {
                break;
            }
        }
        1.0 + 2.0 * sum
    }
}

// ---------------------------------------------------------------------------------------------
// Discrete (V, P) and empirical distributions
// ---------------------------------------------------------------------------------------------

/// A finite discrete distribution over sorted unique values with normalized probabilities.
struct Discrete {
    values: Vec<f64>,
    probs: Vec<f64>,
    cum: Vec<f64>,
    valid: bool,
}

impl Discrete {
    fn new(name: &str, v: &Matrix, p: &Matrix) -> Result<Self> {
        if v.is_empty() || v.len() != p.len() {
            return Err(Error::new(format!(
                "{name}: V and P must be nonempty vectors of the same length"
            )));
        }
        let total: f64 = p.iter().sum();
        let valid = p.iter().all(|&q| q >= 0.0 && q.is_finite()) && total > 0.0;
        let mut pairs: Vec<(f64, f64)> = v.iter().copied().zip(p.iter().copied()).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut values: Vec<f64> = Vec::with_capacity(pairs.len());
        let mut probs: Vec<f64> = Vec::with_capacity(pairs.len());
        for (x, q) in pairs {
            if values.last() == Some(&x) {
                *probs.last_mut().unwrap() += q / total;
            } else {
                values.push(x);
                probs.push(q / total);
            }
        }
        let mut acc = 0.0;
        let cum = probs
            .iter()
            .map(|q| {
                acc += q;
                acc
            })
            .collect();
        Ok(Discrete { values, probs, cum, valid })
    }

    fn from_data(name: &str, data: &Matrix) -> Result<Self> {
        if data.is_empty() {
            return Err(Error::new(format!("{name}: DATA must be a nonempty vector")));
        }
        let ones = Matrix::from_elem(data.dim(), 1.0);
        Self::new(name, data, &ones)
    }

    fn pdf(&self, x: f64) -> f64 {
        if !self.valid || x.is_nan() {
            return NAN;
        }
        match self.values.binary_search_by(|v| v.total_cmp(&x)) {
            Ok(i) => self.probs[i],
            Err(_) => 0.0,
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if !self.valid || x.is_nan() {
            return NAN;
        }
        let i = self.values.partition_point(|&v| v <= x);
        if i == 0 {
            0.0
        } else if i == self.values.len() {
            1.0
        } else {
            self.cum[i - 1].min(1.0)
        }
    }

    fn inv(&self, y: f64) -> f64 {
        if !self.valid || !in_unit(y) {
            return NAN;
        }
        let i = self.cum.partition_point(|&c| c < y);
        self.values[i.min(self.values.len() - 1)]
    }
}

fn map_x(x: &Matrix, f: impl Fn(f64) -> f64) -> Matrix {
    x.mapv(f)
}

/// Probability mass of the finite discrete distribution taking value `v(i)` with probability
/// `p(i) / sum(p)`, evaluated elementwise at `x`. Negative or non-finite `p` gives NaN.
pub fn discrete_pdf(x: &Matrix, v: &Matrix, p: &Matrix) -> Result<Matrix> {
    let d = Discrete::new("discrete_pdf", v, p)?;
    Ok(map_x(x, |t| d.pdf(t)))
}

/// Cumulative distribution `sum_{v(i) <= x} p(i) / sum(p)` of a finite discrete distribution.
pub fn discrete_cdf(x: &Matrix, v: &Matrix, p: &Matrix) -> Result<Matrix> {
    let d = Discrete::new("discrete_cdf", v, p)?;
    Ok(map_x(x, |t| d.cdf(t)))
}

/// Quantile of a finite discrete distribution: the smallest value `v(i)` whose cumulative
/// probability is at least `y` (NaN for `y` outside `[0, 1]`).
pub fn discrete_inv(y: &Matrix, v: &Matrix, p: &Matrix) -> Result<Matrix> {
    let d = Discrete::new("discrete_inv", v, p)?;
    Ok(map_x(y, |t| d.inv(t)))
}

/// Empirical probability mass: the fraction of `data` entries equal to `x`, elementwise.
pub fn empirical_pdf(x: &Matrix, data: &Matrix) -> Result<Matrix> {
    let d = Discrete::from_data("empirical_pdf", data)?;
    Ok(map_x(x, |t| d.pdf(t)))
}

/// Empirical cumulative distribution: the fraction of `data` entries `<= x`, elementwise.
pub fn empirical_cdf(x: &Matrix, data: &Matrix) -> Result<Matrix> {
    let d = Discrete::from_data("empirical_cdf", data)?;
    Ok(map_x(x, |t| d.cdf(t)))
}

/// Empirical quantile: the smallest data value whose empirical cdf is at least `y`.
pub fn empirical_inv(y: &Matrix, data: &Matrix) -> Result<Matrix> {
    let d = Discrete::from_data("empirical_inv", data)?;
    Ok(map_x(y, |t| d.inv(t)))
}

// ---------------------------------------------------------------------------------------------
// Random samplers
// ---------------------------------------------------------------------------------------------

/// Uniform draw on the open interval `(0, 1)` from the shared generator.
pub fn rand_open() -> f64 {
    loop {
        let u = rand_f64();
        if u > 0.0 {
            return u;
        }
    }
}

/// Standard normal draw (Box–Muller transform of two shared-generator uniforms).
pub fn randn_f64() -> f64 {
    let u1 = rand_open();
    let u2 = rand_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// Gamma(shape `a`, scale 1) draw by Marsaglia–Tsang (with the `U^(1/a)` boost for `a < 1`);
/// NaN unless `a > 0`.
pub fn randg_f64(a: f64) -> f64 {
    if !gt0(a) {
        return NAN;
    }
    if a == INF {
        return INF;
    }
    if a < 1.0 {
        let u = rand_open();
        return randg_f64(a + 1.0) * u.powf(1.0 / a);
    }
    let d = a - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let (x, v) = loop {
            let x = randn_f64();
            let v = 1.0 + c * x;
            if v > 0.0 {
                break (x, v);
            }
        };
        let v = v * v * v;
        let u = rand_open();
        if u < 1.0 - 0.0331 * x * x * x * x || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

fn poisson_raw(lambda: f64) -> f64 {
    if lambda == 0.0 {
        0.0
    } else if lambda < 30.0 {
        let l = (-lambda).exp();
        let mut k = 0.0;
        let mut p = rand_f64();
        while p > l {
            k += 1.0;
            p *= rand_f64();
        }
        k
    } else {
        poissinv(rand_open(), lambda)
    }
}

/// Poisson(`lambda`) draw: multiplication of uniforms for `lambda < 30`, CDF inversion
/// otherwise. NaN unless `0 < lambda < Inf`.
pub fn poisson_sample(lambda: f64) -> f64 {
    if !(lambda > 0.0 && lambda < INF) { NAN } else { poisson_raw(lambda) }
}

/// Binomial(`n`, `p`) draw: Bernoulli counting for `n <= 64`, CDF inversion otherwise.
pub fn binomial_sample(n: f64, p: f64) -> f64 {
    if !bino_ok(n, p) {
        NAN
    } else if n <= 64.0 {
        (0..n as u32).filter(|_| rand_f64() < p).count() as f64
    } else {
        binoinv(rand_open(), n, p)
    }
}

// ---------------------------------------------------------------------------------------------
// Matrix plumbing
// ---------------------------------------------------------------------------------------------

fn join_labels(labels: &[&str]) -> String {
    match labels {
        [] => String::new(),
        [a] => (*a).to_string(),
        [a, b] => format!("{a} and {b}"),
        _ => format!("{}, and {}", labels[..labels.len() - 1].join(", "), labels[labels.len() - 1]),
    }
}

fn common_shape(name: &str, labels: &[&str], args: &[&Matrix]) -> Result<(usize, usize)> {
    let mut shape: Option<(usize, usize)> = None;
    for a in args {
        if a.dim() == (1, 1) {
            continue;
        }
        match shape {
            None => shape = Some(a.dim()),
            Some(s) if s == a.dim() => {}
            Some(_) => {
                return Err(Error::new(format!(
                    "{name}: {} must be of common size or scalars",
                    join_labels(labels)
                )));
            }
        }
    }
    Ok(shape.unwrap_or((1, 1)))
}

fn elem(m: &Matrix, i: usize, j: usize) -> f64 {
    if m.dim() == (1, 1) { m[[0, 0]] } else { m[[i, j]] }
}

/// Fills a `(rows, cols)` matrix in column-major order, passing each element's parameters.
fn fill_shape(
    shape: (usize, usize),
    args: &[&Matrix],
    mut f: impl FnMut(&[f64]) -> f64,
) -> Matrix {
    let mut out = Matrix::zeros(shape);
    let mut buf = vec![0.0; args.len()];
    for j in 0..shape.1 {
        for i in 0..shape.0 {
            for (b, a) in buf.iter_mut().zip(args) {
                *b = elem(a, i, j);
            }
            out[[i, j]] = f(&buf);
        }
    }
    out
}

fn invalid(name: &str) -> Error {
    Error::new(format!("Invalid call to {name}"))
}

/// Evaluates a pdf/cdf/inv with `labels.len()` arguments, the first `min` required and the
/// rest defaulting to `defaults`.
fn eval_call(
    name: &str,
    args: &[Matrix],
    labels: &[&str],
    min: usize,
    defaults: &[f64],
    f: impl Fn(&[f64]) -> f64,
) -> Result<Matrix> {
    if args.len() < min || args.len() > labels.len() {
        return Err(invalid(name));
    }
    let extra: Vec<Matrix> = defaults[args.len().max(min) - min..].iter().map(|&d| s1(d)).collect();
    let all: Vec<&Matrix> = args.iter().chain(extra.iter()).collect();
    let shape = common_shape(name, labels, &all)?;
    Ok(fill_shape(shape, &all, |v| if v.iter().any(|x| x.is_nan()) { NAN } else { f(v) }))
}

fn dim_value(name: &str, v: f64) -> Result<usize> {
    if is_int(v) && v >= 0.0 {
        Ok(v as usize)
    } else {
        Err(Error::new(format!("{name}: dimensions must be non-negative integers")))
    }
}

/// Output size from Octave-style size arguments: none (use `default`), `n` (n x n), `[r c]`,
/// or `r, c` (trailing singleton dimensions allowed).
fn size_from_args(name: &str, size_args: &[Matrix], default: (usize, usize)) -> Result<(usize, usize)> {
    let dims: Vec<f64> = match size_args {
        [] => return Ok(default),
        [s] if s.len() == 1 => {
            let n = dim_value(name, s[[0, 0]])?;
            return Ok((n, n));
        }
        [s] => {
            if s.nrows() != 1 {
                return Err(Error::new(format!(
                    "{name}: SZ must be a scalar or a row vector of non-negative integers"
                )));
            }
            s.iter().copied().collect()
        }
        many => {
            let mut d = Vec::with_capacity(many.len());
            for m in many {
                if m.len() != 1 {
                    return Err(Error::new(format!("{name}: dimensions must be scalars")));
                }
                d.push(m[[0, 0]]);
            }
            d
        }
    };
    let r = dim_value(name, dims[0])?;
    let c = dim_value(name, dims[1])?;
    for &extra in &dims[2..] {
        if dim_value(name, extra)? != 1 {
            return Err(Error::new(format!("{name}: N-dimensional arrays are not supported")));
        }
    }
    Ok((r, c))
}

/// Random generator with `labels.len()` required parameters followed by size arguments.
fn rnd_call(
    name: &str,
    args: &[Matrix],
    labels: &[&str],
    f: impl FnMut(&[f64]) -> f64,
) -> Result<Matrix> {
    let np = labels.len();
    if args.len() < np || (np == 0 && args.is_empty()) {
        return Err(invalid(name));
    }
    let params: Vec<&Matrix> = args[..np].iter().collect();
    let base = common_shape(name, labels, &params)?;
    let shape = size_from_args(name, &args[np..], base)?;
    if args.len() > np {
        for p in &params {
            if p.dim() != (1, 1) && p.dim() != shape {
                return Err(Error::new(format!(
                    "{name}: {} must be scalar or of size SZ",
                    join_labels(labels)
                )));
            }
        }
    }
    Ok(fill_shape(shape, &params, f))
}

/// Draws from a finite discrete distribution with the given output size arguments.
fn discrete_rnd_impl(name: &str, d: &Discrete, size_args: &[Matrix]) -> Result<Matrix> {
    let shape = size_from_args(name, size_args, (1, 1))?;
    Ok(fill_shape(shape, &[], |_| d.inv(rand_open())))
}

/// Simulated realization of a `d`-dimensional Wiener process on `[0, t]` with `n` steps per
/// unit interval. Column 1 holds the times `k/n`; columns `2..=d+1` hold cumulative sums of
/// independent `N(0, 1/n)` increments.
pub fn wienrnd(t: f64, d: f64, n: f64) -> Result<Matrix> {
    let rows = n * t;
    if !gt0(t) || !is_int(d) || d < 1.0 || !is_int(n) || n < 1.0 || !is_int(rows) {
        return Err(Error::new("wienrnd: T, D and N must all be positive integers"));
    }
    let (rows, cols) = (rows as usize, d as usize);
    let mut out = Matrix::zeros((rows, cols + 1));
    for i in 0..rows {
        out[[i, 0]] = (i + 1) as f64 / n;
    }
    let scale = 1.0 / n.sqrt();
    for j in 1..=cols {
        let mut acc = 0.0;
        for i in 0..rows {
            acc += randn_f64() * scale;
            out[[i, j]] = acc;
        }
    }
    Ok(out)
}

const NAMES: &[&str] = &[
    "betapdf", "betacdf", "betainv", "binopdf", "binocdf", "binoinv", "cauchy_pdf", "cauchy_cdf",
    "cauchy_inv", "chi2pdf", "chi2cdf", "chi2inv", "discrete_pdf", "discrete_cdf", "discrete_inv",
    "empirical_pdf", "empirical_cdf", "empirical_inv", "exppdf", "expcdf", "expinv", "fpdf",
    "fcdf", "finv", "gampdf", "gamcdf", "gaminv", "geopdf", "geocdf", "geoinv", "hygepdf",
    "hygecdf", "hygeinv", "kolmogorov_smirnov_cdf", "laplace_pdf", "laplace_cdf", "laplace_inv",
    "logistic_pdf", "logistic_cdf", "logistic_inv", "lognpdf", "logncdf", "logninv", "nbinpdf",
    "nbincdf", "nbininv", "normpdf", "normcdf", "norminv", "poisspdf", "poisscdf", "poissinv",
    "stdnormal_pdf", "stdnormal_cdf", "stdnormal_inv", "tpdf", "tcdf", "tinv", "unidpdf",
    "unidcdf", "unidinv", "unifpdf", "unifcdf", "unifinv", "wblpdf", "wblcdf", "wblinv",
    "betarnd", "binornd", "cauchy_rnd", "chi2rnd", "discrete_rnd", "empirical_rnd", "exprnd",
    "frnd", "gamrnd", "geornd", "hygernd", "laplace_rnd", "logistic_rnd", "lognrnd", "nbinrnd",
    "normrnd", "poissrnd", "stdnormal_rnd", "trnd", "unidrnd", "unifrnd", "wblrnd", "wienrnd",
];

const L_BETA: &[&str] = &["X", "A", "B"];
const L_BINO: &[&str] = &["X", "N", "P"];
const L_CAUCHY: &[&str] = &["X", "LOCATION", "SCALE"];
const L_CHI2: &[&str] = &["X", "N"];
const L_EXP: &[&str] = &["X", "MU"];
const L_F: &[&str] = &["X", "M", "N"];
const L_GAM: &[&str] = &["X", "A", "B"];
const L_GEO: &[&str] = &["X", "P"];
const L_HYGE: &[&str] = &["X", "T", "M", "N"];
const L_NORM: &[&str] = &["X", "MU", "SIGMA"];
const L_POISS: &[&str] = &["X", "LAMBDA"];
const L_T: &[&str] = &["X", "N"];
const L_UNIF: &[&str] = &["X", "A", "B"];
const L_WBL: &[&str] = &["X", "SCALE", "SHAPE"];
const L_X: &[&str] = &["X"];

fn scalar_arg(name: &str, m: &Matrix, what: &str) -> Result<f64> {
    if m.len() == 1 {
        Ok(m.iter().next().copied().unwrap_or(NAN))
    } else {
        Err(Error::new(format!("{name}: {what} must be a scalar")))
    }
}

/// Dispatches the distribution builtins; returns `Ok(None)` when `name` is not handled.
///
/// Handled: `*pdf`/`*cdf`/`*inv` for the beta, binomial, Cauchy, chi-square, discrete,
/// empirical, exponential, F, gamma, geometric, hypergeometric, Laplace, logistic, log-normal,
/// negative binomial, normal, Poisson, standard normal, Student t, discrete uniform, uniform
/// and Weibull families, `kolmogorov_smirnov_cdf`, and the generators `betarnd`, `binornd`,
/// `cauchy_rnd`, `chi2rnd`, `discrete_rnd`, `empirical_rnd`, `exprnd`, `frnd`, `gamrnd`,
/// `geornd`, `hygernd`, `laplace_rnd`, `logistic_rnd`, `lognrnd`, `nbinrnd`, `normrnd`,
/// `poissrnd`, `stdnormal_rnd`, `trnd`, `unidrnd`, `unifrnd`, `wblrnd` and `wienrnd`.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    if !NAMES.contains(&name) {
        return Ok(None);
    }
    if nargout > 1 {
        return Err(Error::new(format!("{name}: function called with too many outputs")));
    }
    let a = args;
    let r = match name {
        "betapdf" => eval_call(name, a, L_BETA, 3, &[], |v| betapdf(v[0], v[1], v[2]))?,
        "betacdf" => eval_call(name, a, L_BETA, 3, &[], |v| betacdf(v[0], v[1], v[2]))?,
        "betainv" => eval_call(name, a, L_BETA, 3, &[], |v| betainv(v[0], v[1], v[2]))?,
        "binopdf" => eval_call(name, a, L_BINO, 3, &[], |v| binopdf(v[0], v[1], v[2]))?,
        "binocdf" => eval_call(name, a, L_BINO, 3, &[], |v| binocdf(v[0], v[1], v[2]))?,
        "binoinv" => eval_call(name, a, L_BINO, 3, &[], |v| binoinv(v[0], v[1], v[2]))?,
        "cauchy_pdf" => {
            eval_call(name, a, L_CAUCHY, 1, &[0.0, 1.0], |v| cauchy_pdf(v[0], v[1], v[2]))?
        }
        "cauchy_cdf" => {
            eval_call(name, a, L_CAUCHY, 1, &[0.0, 1.0], |v| cauchy_cdf(v[0], v[1], v[2]))?
        }
        "cauchy_inv" => {
            eval_call(name, a, L_CAUCHY, 1, &[0.0, 1.0], |v| cauchy_inv(v[0], v[1], v[2]))?
        }
        "chi2pdf" => eval_call(name, a, L_CHI2, 2, &[], |v| chi2pdf(v[0], v[1]))?,
        "chi2cdf" => eval_call(name, a, L_CHI2, 2, &[], |v| chi2cdf(v[0], v[1]))?,
        "chi2inv" => eval_call(name, a, L_CHI2, 2, &[], |v| chi2inv(v[0], v[1]))?,
        "discrete_pdf" | "discrete_cdf" | "discrete_inv" => {
            let [x, v, p] = a else { return Err(invalid(name)) };
            match name {
                "discrete_pdf" => discrete_pdf(x, v, p)?,
                "discrete_cdf" => discrete_cdf(x, v, p)?,
                _ => discrete_inv(x, v, p)?,
            }
        }
        "empirical_pdf" | "empirical_cdf" | "empirical_inv" => {
            let [x, data] = a else { return Err(invalid(name)) };
            match name {
                "empirical_pdf" => empirical_pdf(x, data)?,
                "empirical_cdf" => empirical_cdf(x, data)?,
                _ => empirical_inv(x, data)?,
            }
        }
        "exppdf" => eval_call(name, a, L_EXP, 1, &[1.0], |v| exppdf(v[0], v[1]))?,
        "expcdf" => eval_call(name, a, L_EXP, 1, &[1.0], |v| expcdf(v[0], v[1]))?,
        "expinv" => eval_call(name, a, L_EXP, 1, &[1.0], |v| expinv(v[0], v[1]))?,
        "fpdf" => eval_call(name, a, L_F, 3, &[], |v| fpdf(v[0], v[1], v[2]))?,
        "fcdf" => eval_call(name, a, L_F, 3, &[], |v| fcdf(v[0], v[1], v[2]))?,
        "finv" => eval_call(name, a, L_F, 3, &[], |v| finv(v[0], v[1], v[2]))?,
        "gampdf" => eval_call(name, a, L_GAM, 2, &[1.0], |v| gampdf(v[0], v[1], v[2]))?,
        "gamcdf" => eval_call(name, a, L_GAM, 2, &[1.0], |v| gamcdf(v[0], v[1], v[2]))?,
        "gaminv" => eval_call(name, a, L_GAM, 2, &[1.0], |v| gaminv(v[0], v[1], v[2]))?,
        "geopdf" => eval_call(name, a, L_GEO, 2, &[], |v| geopdf(v[0], v[1]))?,
        "geocdf" => eval_call(name, a, L_GEO, 2, &[], |v| geocdf(v[0], v[1]))?,
        "geoinv" => eval_call(name, a, L_GEO, 2, &[], |v| geoinv(v[0], v[1]))?,
        "hygepdf" => eval_call(name, a, L_HYGE, 4, &[], |v| hygepdf(v[0], v[1], v[2], v[3]))?,
        "hygecdf" => eval_call(name, a, L_HYGE, 4, &[], |v| hygecdf(v[0], v[1], v[2], v[3]))?,
        "hygeinv" => eval_call(name, a, L_HYGE, 4, &[], |v| hygeinv(v[0], v[1], v[2], v[3]))?,
        "kolmogorov_smirnov_cdf" => {
            let tol = match a {
                [_] => f64::EPSILON,
                [_, t] => scalar_arg(name, t, "TOL")?,
                _ => return Err(invalid(name)),
            };
            a[0].mapv(|x| kolmogorov_smirnov_cdf(x, tol))
        }
        "laplace_pdf" => eval_call(name, a, L_X, 1, &[], |v| laplace_pdf(v[0]))?,
        "laplace_cdf" => eval_call(name, a, L_X, 1, &[], |v| laplace_cdf(v[0]))?,
        "laplace_inv" => eval_call(name, a, L_X, 1, &[], |v| laplace_inv(v[0]))?,
        "logistic_pdf" => eval_call(name, a, L_X, 1, &[], |v| logistic_pdf(v[0]))?,
        "logistic_cdf" => eval_call(name, a, L_X, 1, &[], |v| logistic_cdf(v[0]))?,
        "logistic_inv" => eval_call(name, a, L_X, 1, &[], |v| logistic_inv(v[0]))?,
        "lognpdf" => eval_call(name, a, L_NORM, 1, &[0.0, 1.0], |v| lognpdf(v[0], v[1], v[2]))?,
        "logncdf" => eval_call(name, a, L_NORM, 1, &[0.0, 1.0], |v| logncdf(v[0], v[1], v[2]))?,
        "logninv" => eval_call(name, a, L_NORM, 1, &[0.0, 1.0], |v| logninv(v[0], v[1], v[2]))?,
        "nbinpdf" => eval_call(name, a, L_BINO, 3, &[], |v| nbinpdf(v[0], v[1], v[2]))?,
        "nbincdf" => eval_call(name, a, L_BINO, 3, &[], |v| nbincdf(v[0], v[1], v[2]))?,
        "nbininv" => eval_call(name, a, L_BINO, 3, &[], |v| nbininv(v[0], v[1], v[2]))?,
        "normpdf" => eval_call(name, a, L_NORM, 1, &[0.0, 1.0], |v| normpdf(v[0], v[1], v[2]))?,
        "normcdf" => eval_call(name, a, L_NORM, 1, &[0.0, 1.0], |v| normcdf(v[0], v[1], v[2]))?,
        "norminv" => eval_call(name, a, L_NORM, 1, &[0.0, 1.0], |v| norminv(v[0], v[1], v[2]))?,
        "poisspdf" => eval_call(name, a, L_POISS, 2, &[], |v| poisspdf(v[0], v[1]))?,
        "poisscdf" => eval_call(name, a, L_POISS, 2, &[], |v| poisscdf(v[0], v[1]))?,
        "poissinv" => eval_call(name, a, L_POISS, 2, &[], |v| poissinv(v[0], v[1]))?,
        "stdnormal_pdf" => eval_call(name, a, L_X, 1, &[], |v| normpdf(v[0], 0.0, 1.0))?,
        "stdnormal_cdf" => eval_call(name, a, L_X, 1, &[], |v| normcdf(v[0], 0.0, 1.0))?,
        "stdnormal_inv" => eval_call(name, a, L_X, 1, &[], |v| norminv(v[0], 0.0, 1.0))?,
        "tpdf" => eval_call(name, a, L_T, 2, &[], |v| tpdf(v[0], v[1]))?,
        "tcdf" => eval_call(name, a, L_T, 2, &[], |v| tcdf(v[0], v[1]))?,
        "tinv" => eval_call(name, a, L_T, 2, &[], |v| tinv(v[0], v[1]))?,
        "unidpdf" => eval_call(name, a, L_CHI2, 2, &[], |v| unidpdf(v[0], v[1]))?,
        "unidcdf" => eval_call(name, a, L_CHI2, 2, &[], |v| unidcdf(v[0], v[1]))?,
        "unidinv" => eval_call(name, a, L_CHI2, 2, &[], |v| unidinv(v[0], v[1]))?,
        "unifpdf" => eval_call(name, a, L_UNIF, 1, &[0.0, 1.0], |v| unifpdf(v[0], v[1], v[2]))?,
        "unifcdf" => eval_call(name, a, L_UNIF, 1, &[0.0, 1.0], |v| unifcdf(v[0], v[1], v[2]))?,
        "unifinv" => eval_call(name, a, L_UNIF, 1, &[0.0, 1.0], |v| unifinv(v[0], v[1], v[2]))?,
        "wblpdf" => eval_call(name, a, L_WBL, 1, &[1.0, 1.0], |v| wblpdf(v[0], v[1], v[2]))?,
        "wblcdf" => eval_call(name, a, L_WBL, 1, &[1.0, 1.0], |v| wblcdf(v[0], v[1], v[2]))?,
        "wblinv" => eval_call(name, a, L_WBL, 1, &[1.0, 1.0], |v| wblinv(v[0], v[1], v[2]))?,
        "betarnd" => rnd_call(name, a, &["A", "B"], |v| {
            if !beta_ok(v[0], v[1]) {
                return NAN;
            }
            let x = randg_f64(v[0]);
            let y = randg_f64(v[1]);
            x / (x + y)
        })?,
        "binornd" => rnd_call(name, a, &["N", "P"], |v| binomial_sample(v[0], v[1]))?,
        "cauchy_rnd" => rnd_call(name, a, &["LOCATION", "SCALE"], |v| {
            if loc_scale_ok(v[0], v[1]) {
                v[0] + v[1] * (PI * (rand_open() - 0.5)).tan()
            } else {
                NAN
            }
        })?,
        "chi2rnd" => rnd_call(name, a, &["N"], |v| {
            if v[0] > 0.0 && v[0] < INF { 2.0 * randg_f64(v[0] / 2.0) } else { NAN }
        })?,
        "discrete_rnd" => {
            if a.len() < 2 {
                return Err(invalid(name));
            }
            let d = Discrete::new(name, &a[0], &a[1])?;
            discrete_rnd_impl(name, &d, &a[2..])?
        }
        "empirical_rnd" => {
            if a.is_empty() {
                return Err(invalid(name));
            }
            let d = Discrete::from_data(name, &a[0])?;
            discrete_rnd_impl(name, &d, &a[1..])?
        }
        "exprnd" => rnd_call(name, a, &["MU"], |v| {
            if v[0] > 0.0 && v[0] < INF { -v[0] * rand_open().ln() } else { NAN }
        })?,
        "frnd" => rnd_call(name, a, &["M", "N"], |v| {
            if !beta_ok(v[0], v[1]) {
                return NAN;
            }
            (randg_f64(v[0] / 2.0) / v[0]) / (randg_f64(v[1] / 2.0) / v[1])
        })?,
        "gamrnd" => rnd_call(name, a, &["A", "B"], |v| {
            if gam_ok(v[0], v[1]) { v[1] * randg_f64(v[0]) } else { NAN }
        })?,
        "geornd" => rnd_call(name, a, &["P"], |v| {
            let p = v[0];
            if !(p > 0.0 && p <= 1.0) {
                NAN
            } else if p == 1.0 {
                0.0
            } else {
                (rand_open().ln() / (-p).ln_1p()).floor()
            }
        })?,
        "hygernd" => rnd_call(name, a, &["T", "M", "N"], |v| {
            hygeinv(rand_open(), v[0], v[1], v[2])
        })?,
        "laplace_rnd" => rnd_call(name, a, &[], |_| laplace_inv(rand_open()))?,
        "logistic_rnd" => rnd_call(name, a, &[], |_| logistic_inv(rand_open()))?,
        "lognrnd" => rnd_call(name, a, &["MU", "SIGMA"], |v| {
            if v[0].is_finite() && v[1] >= 0.0 && v[1] < INF {
                (v[0] + v[1] * randn_f64()).exp()
            } else {
                NAN
            }
        })?,
        "nbinrnd" => rnd_call(name, a, &["N", "P"], |v| {
            let (n, p) = (v[0], v[1]);
            if !nbin_ok(n, p) {
                NAN
            } else if p == 1.0 {
                0.0
            } else {
                poisson_raw(randg_f64(n) * (1.0 - p) / p)
            }
        })?,
        "normrnd" => rnd_call(name, a, &["MU", "SIGMA"], |v| {
            if v[0].is_finite() && v[1] >= 0.0 && v[1] < INF {
                v[0] + v[1] * randn_f64()
            } else {
                NAN
            }
        })?,
        "poissrnd" => rnd_call(name, a, &["LAMBDA"], |v| poisson_sample(v[0]))?,
        "stdnormal_rnd" => rnd_call(name, a, &[], |_| randn_f64())?,
        "trnd" => rnd_call(name, a, &["N"], |v| {
            let n = v[0];
            if !gt0(n) {
                NAN
            } else if n == INF {
                randn_f64()
            } else {
                randn_f64() / (2.0 * randg_f64(n / 2.0) / n).sqrt()
            }
        })?,
        "unidrnd" => rnd_call(name, a, &["N"], |v| {
            if unid_ok(v[0]) { (v[0] * rand_f64()).floor() + 1.0 } else { NAN }
        })?,
        "unifrnd" => rnd_call(name, a, &["A", "B"], |v| {
            if v[0].is_finite() && v[1].is_finite() && v[0] <= v[1] {
                v[0] + (v[1] - v[0]) * rand_f64()
            } else {
                NAN
            }
        })?,
        "wblrnd" => rnd_call(name, a, &["SCALE", "SHAPE"], |v| {
            if wbl_ok(v[0], v[1]) {
                v[0] * (-rand_open().ln()).powf(1.0 / v[1])
            } else {
                NAN
            }
        })?,
        "wienrnd" => {
            if a.is_empty() || a.len() > 3 {
                return Err(invalid(name));
            }
            let t = scalar_arg(name, &a[0], "T")?;
            let d = if a.len() > 1 { scalar_arg(name, &a[1], "D")? } else { 1.0 };
            let n = if a.len() > 2 { scalar_arg(name, &a[2], "N")? } else { 1000.0 };
            wienrnd(t, d, n)?
        }
        _ => return Ok(None),
    };
    Ok(Some(vec![r]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1e-300)
    }

    fn call(name: &str, args: &[Matrix]) -> Result<Matrix> {
        dispatch(name, args, 1).map(|r| r.unwrap().remove(0))
    }

    #[test]
    fn known_values() {
        assert!(close(normcdf(1.96, 0.0, 1.0), 0.975_002_104_851_779_5, 1e-14));
        assert!(close(norminv(0.975, 0.0, 1.0), 1.959_963_984_540_054, 1e-13));
        assert!(close(chi2inv(0.95, 1.0), 3.841_458_820_694_124, 1e-11));
        assert!(close(tinv(0.975, 10.0), 2.228_138_851_986_274, 1e-11));
        assert!(close(tcdf(2.228_138_851_986_274, 10.0), 0.975, 1e-12));
        assert!(close(poisscdf(2.0, 3.0), 0.423_190_081_126_843_5, 1e-13));
        assert!(close(binopdf(3.0, 10.0, 0.5), 0.117_187_5, 1e-14));
        assert!(close(gaminv(0.5, 2.0, 1.0), 1.678_346_990_016_661, 1e-12));
        assert!(close(finv(0.95, 5.0, 10.0), 3.325_834_530_413_011, 1e-9));
        assert!(close(hygepdf(1.0, 10.0, 4.0, 3.0), 0.5, 1e-12));
        assert!(close(nbinpdf(2.0, 3.0, 0.5), 0.1875, 1e-12));
        assert!(close(geocdf(2.0, 0.5), 0.875, 1e-14));
        assert!(close(expinv(0.5, 2.0), 2.0 * 2f64.ln(), 1e-14));
        assert!(close(wblcdf(1.0, 1.0, 1.0), 1.0 - (-1f64).exp(), 1e-14));
        assert!(close(logncdf(1.0, 0.0, 1.0), 0.5, 1e-14));
        assert!(close(kolmogorov_smirnov_cdf(1.0, f64::EPSILON), 0.730_000_328_322_645, 1e-9));
        assert_eq!(unidcdf(3.0, 6.0), 0.5);
        assert_eq!(unifinv(0.25, 2.0, 6.0), 3.0);
        assert_eq!(norminv(0.0, 0.0, 1.0), -INF);
    }

    #[test]
    fn inverses_round_trip() {
        for &p in &[1e-10, 0.01, 0.3, 0.5, 0.7, 0.999] {
            assert!(close(gamcdf(gaminv(p, 0.3, 2.0), 0.3, 2.0), p, 1e-10));
            assert!(close(gamcdf(gaminv(p, 50.0, 1.0), 50.0, 1.0), p, 1e-10));
            assert!(close(betacdf(betainv(p, 2.0, 3.0), 2.0, 3.0), p, 1e-10));
            assert!(close(fcdf(finv(p, 3.0, 7.0), 3.0, 7.0), p, 1e-10));
            assert!(close(tcdf(tinv(p, 3.5), 3.5), p, 1e-10));
        }
        assert_eq!(poissinv(poisscdf(5.0, 3.0), 3.0), 5.0);
        assert_eq!(binoinv(0.5, 10.0, 0.5), 5.0);
        assert_eq!(nbininv(nbincdf(4.0, 3.0, 0.4), 3.0, 0.4), 4.0);
        assert_eq!(geoinv(0.875, 0.5), 2.0);
        assert_eq!(hygeinv(0.5, 10.0, 4.0, 3.0), 1.0);
        assert_eq!(poissinv(1.0, 3.0), INF);
    }

    #[test]
    fn kolmogorov_series_agree() {
        // Both series are valid everywhere; compare them near the switch point.
        let x: f64 = 0.999;
        let mut alt = 0.0;
        for k in 1..50 {
            let kf = k as f64;
            let t = (-2.0 * kf * kf * x * x).exp();
            alt += if k % 2 == 1 { -t } else { t };
        }
        assert!(close(kolmogorov_smirnov_cdf(x, f64::EPSILON), 1.0 + 2.0 * alt, 1e-12));
    }

    #[test]
    fn invalid_parameters_give_nan() {
        assert!(normpdf(0.0, 0.0, -1.0).is_nan());
        assert!(binopdf(1.0, 2.5, 0.5).is_nan());
        assert!(gamcdf(1.0, 0.0, 1.0).is_nan());
        assert!(poissinv(0.5, -1.0).is_nan());
        assert!(betainv(1.5, 2.0, 3.0).is_nan());
        let r = call("normcdf", &[array![[0.0, 1.0]], s1(0.0), array![[1.0, -1.0]]]).unwrap();
        assert!(close(r[[0, 0]], 0.5, 1e-15) && r[[0, 1]].is_nan());
    }

    #[test]
    fn broadcasting_and_errors() {
        let r = call("normpdf", &[array![[0.0, 1.0, 2.0]]]).unwrap();
        assert_eq!(r.dim(), (1, 3));
        let e = call("betapdf", &[array![[0.1, 0.2]], array![[1.0, 2.0, 3.0]], s1(1.0)]);
        assert_eq!(e.unwrap_err().0, "betapdf: X, A, and B must be of common size or scalars");
        assert_eq!(call("binopdf", &[s1(1.0)]).unwrap_err().0, "Invalid call to binopdf");
        assert_eq!(
            dispatch("normcdf", &[s1(0.0)], 2).unwrap_err().0,
            "normcdf: function called with too many outputs"
        );
        assert!(dispatch("not_a_dist", &[], 1).unwrap().is_none());
    }

    #[test]
    fn discrete_and_empirical() {
        let v = array![[1.0, 2.0, 3.0]];
        let p = array![[1.0, 1.0, 2.0]];
        assert_eq!(discrete_cdf(&s1(2.0), &v, &p).unwrap()[[0, 0]], 0.5);
        assert_eq!(discrete_pdf(&s1(3.0), &v, &p).unwrap()[[0, 0]], 0.5);
        assert_eq!(discrete_inv(&s1(0.6), &v, &p).unwrap()[[0, 0]], 3.0);
        let bad = array![[1.0, -1.0, 2.0]];
        assert!(discrete_pdf(&s1(1.0), &v, &bad).unwrap()[[0, 0]].is_nan());
        let data = array![[1.0, 2.0, 2.0, 3.0]];
        assert_eq!(empirical_pdf(&s1(2.0), &data).unwrap()[[0, 0]], 0.5);
        assert_eq!(empirical_cdf(&s1(2.5), &data).unwrap()[[0, 0]], 0.75);
        assert_eq!(empirical_inv(&s1(0.3), &data).unwrap()[[0, 0]], 2.0);
        let r = call("discrete_rnd", &[v, p, s1(2.0), s1(5.0)]).unwrap();
        assert_eq!(r.dim(), (2, 5));
        assert!(r.iter().all(|x| [1.0, 2.0, 3.0].contains(x)));
    }

    #[test]
    fn rnd_sizes() {
        let sz = |args: &[Matrix]| call("normrnd", args).unwrap().dim();
        assert_eq!(sz(&[s1(0.0), s1(1.0)]), (1, 1));
        assert_eq!(sz(&[array![[1.0, 2.0]], s1(1.0)]), (1, 2));
        assert_eq!(sz(&[s1(0.0), s1(1.0), s1(3.0)]), (3, 3));
        assert_eq!(sz(&[s1(0.0), s1(1.0), s1(2.0), s1(4.0)]), (2, 4));
        assert_eq!(sz(&[s1(0.0), s1(1.0), array![[2.0, 3.0]]]), (2, 3));
        assert!(call("normrnd", &[array![[1.0, 2.0]], s1(1.0), s1(3.0)]).is_err());
        assert_eq!(call("laplace_rnd", &[s1(2.0), s1(3.0)]).unwrap().dim(), (2, 3));
        assert!(call("normrnd", &[s1(0.0), s1(-1.0)]).unwrap()[[0, 0]].is_nan());
        let w = call("wienrnd", &[s1(2.0), s1(3.0), s1(10.0)]).unwrap();
        assert_eq!(w.dim(), (20, 4));
        assert_eq!(w[[19, 0]], 2.0);
    }

    #[test]
    fn sample_means() {
        let mean = |name: &str, params: &[f64]| {
            let mut args: Vec<Matrix> = params.iter().map(|&p| s1(p)).collect();
            args.push(s1(1.0));
            args.push(s1(20_000.0));
            let m = call(name, &args).unwrap();
            m.sum() / m.len() as f64
        };
        assert!((mean("normrnd", &[3.0, 2.0]) - 3.0).abs() < 0.1);
        assert!((mean("gamrnd", &[3.0, 2.0]) - 6.0).abs() < 0.15);
        assert!((mean("gamrnd", &[0.4, 1.0]) - 0.4).abs() < 0.03);
        assert!((mean("poissrnd", &[4.0]) - 4.0).abs() < 0.1);
        assert!((mean("poissrnd", &[80.0]) - 80.0).abs() < 0.5);
        assert!((mean("binornd", &[100.0, 0.3]) - 30.0).abs() < 0.3);
        assert!((mean("exprnd", &[2.0]) - 2.0).abs() < 0.1);
        assert!((mean("betarnd", &[2.0, 3.0]) - 0.4).abs() < 0.01);
        assert!((mean("nbinrnd", &[3.0, 0.5]) - 3.0).abs() < 0.15);
        assert!((mean("geornd", &[0.25]) - 3.0).abs() < 0.15);
        assert!((mean("unidrnd", &[6.0]) - 3.5).abs() < 0.05);
        assert!((mean("hygernd", &[20.0, 8.0, 5.0]) - 2.0).abs() < 0.05);
    }
}
