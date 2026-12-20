//! Numerical integration of caller-supplied closures (`quad`, `quadgk`, `quadl`, `quadv`,
//! `integral`, `dblquad`, `triplequad`, `integral2`).
//!
//! Integrands are `FnMut` closures that may fail; any error they return is propagated
//! unchanged. Non-convergence is not an error: the best estimate is returned with a
//! non-zero `ier` code (see [`QuadResult`]).

use crate::{Error, Matrix, Result};

/// Absolute and relative error tolerances. Integration stops once the estimated error is
/// at most `max(abs_tol, rel_tol * |value|)`.
#[derive(Debug, Clone, Copy)]
pub struct QuadTol {
    pub abs_tol: f64,
    pub rel_tol: f64,
}

/// Outcome of a scalar quadrature.
///
/// * `value` – integral estimate.
/// * `err` – estimated absolute error.
/// * `evaluations` – number of integrand evaluations (abscissae).
/// * `ier` – `0` on success, `1` when the tolerance could not be met within the
///   subdivision/evaluation limits, `2` when the integrand produced non-finite values
///   (the estimate is then `NaN`/`Inf`, as Octave would return).
#[derive(Debug, Clone)]
pub struct QuadResult {
    pub value: f64,
    pub err: f64,
    pub evaluations: usize,
    pub ier: i32,
}

impl QuadResult {
    fn zero() -> Self {
        QuadResult { value: 0.0, err: 0.0, evaluations: 0, ier: 0 }
    }

    fn negated(mut self) -> Self {
        self.value = -self.value;
        self
    }
}

/// Default Octave `quadgk` maximum number of live subintervals.
const MAX_INTERVAL_COUNT: usize = 650;
const MAX_GK_ITERATIONS: usize = 400;
const QUADV_MAX_EVALS: usize = 10_000;
const QUADL_MAX_EVALS: usize = 100_000;

/// Gauss–Kronrod 7-15 abscissae (non-negative half, descending; last is 0).
const XGK: [f64; 8] = [
    0.991_455_371_120_812_639_206_854_697_526_329,
    0.949_107_912_342_758_524_526_189_684_047_851,
    0.864_864_423_359_769_072_789_712_788_640_926,
    0.741_531_185_599_394_439_863_864_773_280_788,
    0.586_087_235_467_691_130_294_144_845_693_013,
    0.405_845_151_377_397_166_906_606_412_076_961,
    0.207_784_955_007_898_467_600_689_403_773_245,
    0.0,
];
/// Kronrod 15-point weights matching [`XGK`].
const WGK: [f64; 8] = [
    0.022_935_322_010_529_224_963_732_008_058_970,
    0.063_092_092_629_978_553_290_700_663_189_204,
    0.104_790_010_322_250_183_839_876_322_541_518,
    0.140_653_259_715_525_918_745_189_590_510_238,
    0.169_004_726_639_267_902_826_583_426_598_550,
    0.190_350_578_064_785_409_913_256_402_421_014,
    0.204_432_940_075_298_892_414_161_999_234_649,
    0.209_482_141_084_727_828_012_999_174_891_714,
];
/// Gauss 7-point weights for the abscissae `XGK[1], XGK[3], XGK[5], XGK[7]`.
const WG: [f64; 4] = [
    0.129_484_966_168_869_693_270_611_432_679_082,
    0.279_705_391_489_276_667_901_467_771_423_780,
    0.381_830_050_505_118_944_950_369_775_488_975,
    0.417_959_183_673_469_387_755_102_040_816_327,
];

/// Variable transformation of one integration segment onto a finite parameter interval
/// (Shampine, "Vectorized adaptive quadrature in MATLAB", 2008, as used by Octave `quadgk`).
#[derive(Debug, Clone, Copy)]
enum Transform {
    /// `[a, b]`, `t ∈ [-1, 1]`: `x = (b-a)/4 · t(3 - t²) + (b+a)/2`; weakens endpoint
    /// singularities because `dx/dt` vanishes at `t = ±1`.
    Finite { a: f64, b: f64 },
    /// `[a, ∞)`, `t ∈ [0, 1]`: `x = a + (t/(1-t))²`.
    Upper { a: f64 },
    /// `(-∞, b]`, `t ∈ [-1, 0]`: `x = b - (t/(1+t))²`.
    Lower { b: f64 },
    /// `(-∞, ∞)`, `t ∈ [-1, 1]`: `x = t/(1-t²)`.
    Both,
}

impl Transform {
    fn new(lo: f64, hi: f64) -> Self {
        match (lo.is_finite(), hi.is_finite()) {
            (true, true) => Transform::Finite { a: lo, b: hi },
            (true, false) => Transform::Upper { a: lo },
            (false, true) => Transform::Lower { b: hi },
            (false, false) => Transform::Both,
        }
    }

    fn range(&self) -> (f64, f64) {
        match self {
            Transform::Finite { .. } | Transform::Both => (-1.0, 1.0),
            Transform::Upper { .. } => (0.0, 1.0),
            Transform::Lower { .. } => (-1.0, 0.0),
        }
    }

    /// Returns `(x(t), dx/dt)`.
    fn map(&self, t: f64) -> (f64, f64) {
        match *self {
            Transform::Finite { a, b } => {
                let x = (b - a) / 4.0 * t * (3.0 - t * t) + (b + a) / 2.0;
                (x, 3.0 * (b - a) / 4.0 * (1.0 - t * t))
            }
            Transform::Upper { a } => {
                let u = t / (1.0 - t);
                (a + u * u, 2.0 * u / ((1.0 - t) * (1.0 - t)))
            }
            Transform::Lower { b } => {
                let u = t / (1.0 + t);
                (b - u * u, -2.0 * u / ((1.0 + t) * (1.0 + t)))
            }
            Transform::Both => {
                let d = 1.0 - t * t;
                (t / d, (1.0 + t * t) / (d * d))
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Sub {
    seg: usize,
    t1: f64,
    t2: f64,
}

fn check_len(name: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(Error::new(format!(
            "{name}: integrand F must return a single, real-valued vector of the same size as the input (expected {want} values, got {got})"
        )));
    }
    Ok(())
}

/// Shared globally adaptive Gauss–Kronrod (7-15) engine following Octave `quadgk`.
///
/// Requires `a < b` (possibly infinite) and sorted interior `waypoints`.
fn gk_adaptive<F>(
    name: &str,
    f: &mut F,
    a: f64,
    b: f64,
    tol: QuadTol,
    waypoints: &[f64],
) -> Result<QuadResult>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let mut breaks = Vec::with_capacity(waypoints.len() + 2);
    breaks.push(a);
    breaks.extend_from_slice(waypoints);
    breaks.push(b);
    let segs: Vec<Transform> = breaks.windows(2).map(|w| Transform::new(w[0], w[1])).collect();
    let total_t: f64 = segs.iter().map(|s| s.range().1 - s.range().0).sum();

    let pieces = 10usize.div_ceil(segs.len()).max(1);
    let mut subs = Vec::new();
    for (seg, tr) in segs.iter().enumerate() {
        let (lo, hi) = tr.range();
        for k in 0..pieces {
            let t1 = lo + (hi - lo) * k as f64 / pieces as f64;
            let t2 = if k + 1 == pieces { hi } else { lo + (hi - lo) * (k + 1) as f64 / pieces as f64 };
            subs.push(Sub { seg, t1, t2 });
        }
    }

    let (mut q_ok, mut err_ok, mut evaluations) = (0.0, 0.0, 0usize);
    let mut last = QuadResult { value: 0.0, err: f64::INFINITY, evaluations: 0, ier: 1 };
    for _ in 0..MAX_GK_ITERATIONS {
        let mut xs = Vec::with_capacity(subs.len() * 15);
        let mut jac = Vec::with_capacity(subs.len() * 15);
        for s in &subs {
            let c = 0.5 * (s.t1 + s.t2);
            let h = 0.5 * (s.t2 - s.t1);
            for k in 0..15 {
                let node = if k < 7 { -XGK[k] } else if k == 7 { 0.0 } else { XGK[14 - k] };
                let (x, j) = segs[s.seg].map(c + h * node);
                xs.push(x);
                jac.push(j * h);
            }
        }
        let ys = f(&xs)?;
        check_len(name, ys.len(), xs.len())?;
        evaluations += xs.len();

        let mut qs = Vec::with_capacity(subs.len());
        let mut es = Vec::with_capacity(subs.len());
        for i in 0..subs.len() {
            let v = |k: usize| ys[15 * i + k] * jac[15 * i + k];
            let mut qk = WGK[7] * v(7);
            let mut qg = WG[3] * v(7);
            for k in 0..7 {
                let pair = v(k) + v(14 - k);
                qk += WGK[k] * pair;
                if k % 2 == 1 {
                    qg += WG[k / 2] * pair;
                }
            }
            qs.push(qk);
            es.push((qk - qg).abs());
        }
        let q0 = q_ok + qs.iter().sum::<f64>();
        let err0 = err_ok + es.iter().sum::<f64>();
        let done = |ier| Ok(QuadResult { value: q0, err: err0, evaluations, ier });
        last = QuadResult { value: q0, err: err0, evaluations, ier: 1 };
        if !q0.is_finite() || !err0.is_finite() {
            return done(2);
        }
        let tolerance = tol.abs_tol.max(tol.rel_tol * q0.abs());
        if err0 <= tolerance {
            return done(0);
        }

        let mut keep = Vec::new();
        for (i, s) in subs.iter().enumerate() {
            if es[i] <= tolerance * (s.t2 - s.t1) / total_t {
                q_ok += qs[i];
                err_ok += es[i];
            } else {
                keep.push(*s);
            }
        }
        if keep.is_empty() || keep.len() * 2 > MAX_INTERVAL_COUNT {
            return done(1);
        }
        subs.clear();
        for s in keep {
            let m = 0.5 * (s.t1 + s.t2);
            if m <= s.t1 || m >= s.t2 {
                return done(1);
            }
            subs.push(Sub { seg: s.seg, t1: s.t1, t2: m });
            subs.push(Sub { seg: s.seg, t1: m, t2: s.t2 });
        }
    }
    Ok(last)
}

/// Handles `a == b`, reversed limits and NaN limits, then calls `g(lo, hi, flipped)`.
fn oriented<G>(a: f64, b: f64, g: G) -> Result<QuadResult>
where
    G: FnOnce(f64, f64, bool) -> Result<QuadResult>,
{
    if a.is_nan() || b.is_nan() {
        return Ok(QuadResult { value: f64::NAN, err: f64::NAN, evaluations: 0, ier: 2 });
    }
    if a == b {
        return Ok(QuadResult::zero());
    }
    if b < a { g(b, a, true).map(QuadResult::negated) } else { g(a, b, false) }
}

/// Octave `quad`: integral of a scalar integrand evaluated one point at a time.
///
/// Octave delegates to QUADPACK QAGS/QAGI; here the same job is done by the globally
/// adaptive Gauss–Kronrod 7-15 engine used by [`quadgk`], including its variable
/// transformations, so either or both limits may be infinite and weak endpoint
/// singularities are handled without evaluating the endpoints.
///
/// Defaults (Octave): `abs_tol = rel_tol = sqrt(eps) ≈ 1.5e-8`. Reversed limits negate the
/// result; `a == b` yields 0. Non-convergence is reported via `ier != 0`.
pub fn quad<F: FnMut(f64) -> Result<f64>>(
    mut f: F,
    a: f64,
    b: f64,
    tol: Option<QuadTol>,
) -> Result<QuadResult> {
    let eps_sqrt = f64::EPSILON.sqrt();
    let tol = tol.unwrap_or(QuadTol { abs_tol: eps_sqrt, rel_tol: eps_sqrt });
    let mut vf = |xs: &[f64]| xs.iter().map(|&x| f(x)).collect::<Result<Vec<f64>>>();
    oriented(a, b, |lo, hi, _| gk_adaptive("quad", &mut vf, lo, hi, tol, &[]))
}

/// Octave `quadgk`: adaptive Gauss–Kronrod 7-15 quadrature of a vectorized integrand.
///
/// `f` receives a slice of abscissae and must return exactly one value per abscissa.
/// The interval (split at the optional interior `waypoints`) is mapped onto finite
/// parameter intervals with Shampine's transformations: `x = ((b-a)/4) t (3 - t²) + (b+a)/2`
/// for finite segments (weakening endpoint singularities such as `1/sqrt(x)`), and
/// `x = a + (t/(1-t))²`, `x = b - (t/(1+t))²`, `x = t/(1-t²)` for semi-infinite and
/// infinite segments. The parameter domain starts with 10 subintervals; all subintervals
/// are evaluated in one vectorized call per iteration, those whose error is below their
/// share of the tolerance are accepted and the rest bisected. At most 650 subintervals
/// (Octave's `MaxIntervalCount`) may be live; beyond that the current estimate is
/// returned with `ier = 1`.
///
/// Defaults: `abs_tol = 1e-10`, `rel_tol = 1e-6`. Reversed limits negate the result,
/// `a == b` yields 0. Waypoints must be finite and lie strictly inside the interval.
pub fn quadgk<F: FnMut(&[f64]) -> Result<Vec<f64>>>(
    mut f: F,
    a: f64,
    b: f64,
    tol: Option<QuadTol>,
    waypoints: &[f64],
) -> Result<QuadResult> {
    let tol = tol.unwrap_or(QuadTol { abs_tol: 1e-10, rel_tol: 1e-6 });
    if tol.abs_tol < 0.0 || tol.rel_tol < 0.0 || tol.abs_tol.is_nan() || tol.rel_tol.is_nan() {
        return Err(Error::new("quadgk: AbsTol and RelTol must be non-negative"));
    }
    oriented(a, b, |lo, hi, _| {
        let mut wp: Vec<f64> = waypoints.to_vec();
        if wp.iter().any(|&w| !(w.is_finite() && w > lo && w < hi)) {
            return Err(Error::new("quadgk: waypoints must lie within the integration interval"));
        }
        wp.sort_by(f64::total_cmp);
        wp.dedup();
        gk_adaptive("quadgk", &mut f, lo, hi, tol, &wp)
    })
}

/// Octave `integral` for a scalar-valued vectorized integrand: [`quadgk`] with
/// `abs_tol = 1e-10`, `rel_tol = 1e-6` by default, returning only the value.
pub fn integral<F: FnMut(&[f64]) -> Result<Vec<f64>>>(
    f: F,
    a: f64,
    b: f64,
    tol: Option<QuadTol>,
) -> Result<f64> {
    Ok(quadgk(f, a, b, tol, &[])?.value)
}

struct Lobatto<'a, F> {
    f: &'a mut F,
    is: f64,
    evaluations: usize,
    err: f64,
    capped: bool,
}

impl<F: FnMut(&[f64]) -> Result<Vec<f64>>> Lobatto<'_, F> {
    fn eval(&mut self, xs: &[f64]) -> Result<Vec<f64>> {
        let ys = (self.f)(xs)?;
        check_len("quadl", ys.len(), xs.len())?;
        self.evaluations += xs.len();
        Ok(ys)
    }

    fn step(&mut self, a: f64, b: f64, fa: f64, fb: f64) -> Result<f64> {
        let h = (b - a) / 2.0;
        let m = (a + b) / 2.0;
        let alpha = (2.0f64 / 3.0).sqrt();
        let beta = 1.0 / 5.0f64.sqrt();
        let (mll, ml, mr, mrr) = (m - alpha * h, m - beta * h, m + beta * h, m + alpha * h);
        let y = self.eval(&[mll, ml, m, mr, mrr])?;
        let (fmll, fml, fm, fmr, fmrr) = (y[0], y[1], y[2], y[3], y[4]);
        let i2 = h / 6.0 * (fa + fb + 5.0 * (fml + fmr));
        let i1 = h / 1470.0
            * (77.0 * (fa + fb) + 432.0 * (fmll + fmrr) + 625.0 * (fml + fmr) + 672.0 * fm);
        let converged = self.is + (i1 - i2) == self.is || !(i1 - i2).is_finite();
        if converged || mll <= a || b <= mrr || self.evaluations >= QUADL_MAX_EVALS {
            if !converged && self.evaluations >= QUADL_MAX_EVALS {
                self.capped = true;
            }
            self.err += (i1 - i2).abs();
            return Ok(i1);
        }
        Ok(self.step(a, mll, fa, fmll)?
            + self.step(mll, ml, fmll, fml)?
            + self.step(ml, m, fml, fm)?
            + self.step(m, mr, fm, fmr)?
            + self.step(mr, mrr, fmr, fmrr)?
            + self.step(mrr, b, fmrr, fb)?)
    }
}

/// Octave `quadl`: adaptive Gauss–Lobatto quadrature of a vectorized integrand
/// (Gander & Gautschi, "Adaptive Quadrature – Revisited", BIT 40, 2000).
///
/// Each subinterval is evaluated with the 4-point Gauss–Lobatto rule and its 7-point
/// Kronrod extension; a subinterval is accepted when the two agree to the absolute
/// tolerance `tol` (default `1e-6`, scaled by Gander–Gautschi's convergence-ratio
/// heuristic from a 13-point initial estimate), otherwise it is split into six parts at the
/// Kronrod nodes. Limits must be finite. The endpoints are evaluated, so endpoint
/// singularities are not supported. Recursion also stops when no machine numbers remain
/// inside a subinterval; after 100000 evaluations every pending subinterval is accepted and
/// `ier = 1` is reported.
pub fn quadl<F: FnMut(&[f64]) -> Result<Vec<f64>>>(
    mut f: F,
    a: f64,
    b: f64,
    tol: Option<f64>,
) -> Result<QuadResult> {
    let mut tol = tol.unwrap_or(1e-6);
    if !(tol >= 0.0) {
        return Err(Error::new("quadl: TOL must be a non-negative scalar"));
    }
    if a.is_infinite() || b.is_infinite() {
        return Err(Error::new("quadl: integration limits A and B must be finite"));
    }
    oriented(a, b, |a, b, _| {
        let m = (a + b) / 2.0;
        let h = (b - a) / 2.0;
        let alpha = (2.0f64 / 3.0).sqrt();
        let beta = 1.0 / 5.0f64.sqrt();
        let (x1, x2, x3) = (0.942_882_415_695_480, 0.641_853_342_345_781, 0.236_383_199_662_150);
        let x = [
            a, m - x1 * h, m - alpha * h, m - x2 * h, m - beta * h, m - x3 * h, m,
            m + x3 * h, m + beta * h, m + x2 * h, m + alpha * h, m + x1 * h, b,
        ];
        let mut st = Lobatto { f: &mut f, is: 0.0, evaluations: 0, err: 0.0, capped: false };
        let y = st.eval(&x)?;
        let (fa, fb) = (y[0], y[12]);
        let i2 = h / 6.0 * (y[0] + y[12] + 5.0 * (y[4] + y[8]));
        let i1 = h / 1470.0
            * (77.0 * (y[0] + y[12]) + 432.0 * (y[2] + y[10]) + 625.0 * (y[4] + y[8])
                + 672.0 * y[6]);
        let is = h
            * (0.015_827_191_973_480_2 * (y[0] + y[12])
                + 0.094_273_840_218_850_0 * (y[1] + y[11])
                + 0.155_071_987_336_585 * (y[2] + y[10])
                + 0.188_821_573_960_182 * (y[3] + y[9])
                + 0.199_773_405_226_859 * (y[4] + y[8])
                + 0.224_926_465_333_340 * (y[5] + y[7])
                + 0.242_611_071_901_408 * y[6]);
        if !is.is_finite() {
            return Ok(QuadResult { value: is, err: f64::NAN, evaluations: st.evaluations, ier: 2 });
        }
        let (e1, e2) = ((i1 - is).abs(), (i2 - is).abs());
        let r = if e2 != 0.0 { e1 / e2 } else { 1.0 };
        if r > 0.0 && r < 1.0 {
            tol /= r;
        }
        // Absolute test: `is + d == is` holds roughly when |d| < tol.
        st.is = if tol > 0.0 { tol / f64::EPSILON } else { is.abs().max(f64::MIN_POSITIVE) };
        let value = st.step(a, b, fa, fb)?;
        let ier = if !value.is_finite() { 2 } else if st.capped { 1 } else { 0 };
        Ok(QuadResult { value, err: st.err, evaluations: st.evaluations, ier })
    })
}

/// Octave `quadv`: adaptive Simpson quadrature of an array-valued integrand.
///
/// `f` is evaluated at scalar abscissae and must always return a matrix of the same shape.
/// Each interval's Simpson estimate is compared with the sum over its two halves; it is
/// accepted when every element differs by at most the absolute tolerance `tol` (default
/// `1e-6`, as in Octave), otherwise both halves are refined with the same tolerance. As in
/// Octave, a non-finite value at an endpoint is replaced by the value at `endpoint ±
/// eps·(b-a)`. Refinement stops after 10000 evaluations (accepting the current estimates)
/// or when no machine numbers remain inside an interval. Limits must be finite.
///
/// Returns the integral matrix and the number of evaluations.
pub fn quadv<F: FnMut(f64) -> Result<Matrix>>(
    mut f: F,
    a: f64,
    b: f64,
    tol: Option<f64>,
) -> Result<(Matrix, usize)> {
    let tol = tol.unwrap_or(1e-6);
    if !(tol >= 0.0) {
        return Err(Error::new("quadv: TOL must be a non-negative scalar"));
    }
    if a.is_infinite() || b.is_infinite() {
        return Err(Error::new("quadv: integration limits A and B must be finite"));
    }
    let c = (a + b) / 2.0;
    let mut fa = f(a)?;
    let shape = fa.dim();
    let mut nfev = 1usize;
    let mut eval = |x: f64, nfev: &mut usize| -> Result<Matrix> {
        let v = f(x)?;
        *nfev += 1;
        if v.dim() != shape {
            return Err(Error::new("quadv: integrand F must return a value of constant size"));
        }
        Ok(v)
    };
    if a == b {
        return Ok((Matrix::zeros(shape), nfev));
    }
    let fc = eval(c, &mut nfev)?;
    let mut fb = eval(b, &mut nfev)?;
    if fa.iter().any(|v| v.is_infinite()) {
        fa = eval(a + f64::EPSILON * (b - a), &mut nfev)?;
    }
    if fb.iter().any(|v| v.is_infinite()) {
        fb = eval(b - f64::EPSILON * (b - a), &mut nfev)?;
    }
    let q0 = (&fa + &(&fc * 4.0) + &fb) * ((b - a) / 6.0);

    let mut total = Matrix::zeros(shape);
    let mut stack = vec![(a, b, c, fa, fb, fc, q0)];
    while let Some((a, b, c, fa, fb, fc, q0)) = stack.pop() {
        let d = (a + c) / 2.0;
        let e = (c + b) / 2.0;
        if nfev >= QUADV_MAX_EVALS || !(a < d && d < c && c < e && e < b) {
            total += &q0;
            continue;
        }
        let fd = eval(d, &mut nfev)?;
        let fe = eval(e, &mut nfev)?;
        let q1 = (&fa + &(&fd * 4.0) + &fc) * ((c - a) / 6.0);
        let q2 = (&fc + &(&fe * 4.0) + &fb) * ((b - c) / 6.0);
        let q = &q1 + &q2;
        let close = q.iter().zip(q0.iter()).all(|(x, y)| (x - y).abs() <= tol);
        let nonfinite = q.iter().any(|v| !v.is_finite());
        if close || nonfinite {
            total += &q;
        } else {
            stack.push((c, b, e, fc.clone(), fb, fe, q2));
            stack.push((a, c, d, fa, fc, fd, q1));
        }
    }
    Ok((total, nfev))
}

/// Octave `dblquad(f, xa, xb, ya, yb, tol)`: iterated integral of `f(x, y)` over a
/// rectangle.
///
/// `f` receives a vector of `x` values and a scalar `y` and returns one value per `x`.
/// The inner integral over `x` (for each `y`) and the outer integral over `y` are both
/// computed with the adaptive Gauss–Kronrod engine of [`quadgk`] (Octave's default inner
/// integrator is `quadcc`, which is not provided) using `abs_tol = tol` (default `1e-6`)
/// and `rel_tol = 1e-6`.
#[allow(clippy::too_many_arguments)]
pub fn dblquad<F: FnMut(&[f64], f64) -> Result<Vec<f64>>>(
    mut f: F,
    xa: f64,
    xb: f64,
    ya: f64,
    yb: f64,
    tol: Option<f64>,
) -> Result<f64> {
    let t = QuadTol { abs_tol: tol.unwrap_or(1e-6), rel_tol: 1e-6 };
    let outer = |ys: &[f64]| {
        ys.iter()
            .map(|&y| Ok(quadgk(|xs: &[f64]| f(xs, y), xa, xb, Some(t), &[])?.value))
            .collect::<Result<Vec<f64>>>()
    };
    Ok(quadgk(outer, ya, yb, Some(t), &[])?.value)
}

/// Octave `triplequad(f, xa, xb, ya, yb, za, zb, tol)`: iterated integral of `f(x, y, z)`
/// over a box.
///
/// `f` receives a vector of `x` values and scalars `y`, `z`, returning one value per `x`.
/// The three nested one-dimensional integrals (x innermost, z outermost) use the adaptive
/// Gauss–Kronrod engine of [`quadgk`] with `abs_tol = tol` (default `1e-6`) and
/// `rel_tol = 1e-6`.
#[allow(clippy::too_many_arguments)]
pub fn triplequad<F: FnMut(&[f64], f64, f64) -> Result<Vec<f64>>>(
    mut f: F,
    xa: f64,
    xb: f64,
    ya: f64,
    yb: f64,
    za: f64,
    zb: f64,
    tol: Option<f64>,
) -> Result<f64> {
    let t = QuadTol { abs_tol: tol.unwrap_or(1e-6), rel_tol: 1e-6 };
    let outer = |zs: &[f64]| {
        zs.iter()
            .map(|&z| {
                let middle = |ys: &[f64]| {
                    ys.iter()
                        .map(|&y| {
                            Ok(quadgk(|xs: &[f64]| f(xs, y, z), xa, xb, Some(t), &[])?.value)
                        })
                        .collect::<Result<Vec<f64>>>()
                };
                Ok(quadgk(middle, ya, yb, Some(t), &[])?.value)
            })
            .collect::<Result<Vec<f64>>>()
    };
    Ok(quadgk(outer, za, zb, Some(t), &[])?.value)
}

/// Octave `integral2(f, xa, xb, ya, yb)` with constant limits.
///
/// `f` receives equally long `x` and `y` slices (elementwise pairs) and returns one value
/// per pair. Computed as nested adaptive Gauss–Kronrod 7-15 quadrature (inner over `x`
/// for each outer `y` node, outer over `y`), so infinite limits and weak edge
/// singularities are handled by [`quadgk`]'s transformations. Defaults:
/// `abs_tol = 1e-10`, `rel_tol = 1e-6`.
pub fn integral2<F: FnMut(&[f64], &[f64]) -> Result<Vec<f64>>>(
    mut f: F,
    xa: f64,
    xb: f64,
    ya: f64,
    yb: f64,
    tol: Option<QuadTol>,
) -> Result<f64> {
    let t = tol.unwrap_or(QuadTol { abs_tol: 1e-10, rel_tol: 1e-6 });
    let outer = |ys: &[f64]| {
        ys.iter()
            .map(|&y| {
                let inner = |xs: &[f64]| {
                    let yv = vec![y; xs.len()];
                    let v = f(xs, &yv)?;
                    check_len("integral2", v.len(), xs.len())?;
                    Ok(v)
                };
                Ok(quadgk(inner, xa, xb, Some(t), &[])?.value)
            })
            .collect::<Result<Vec<f64>>>()
    };
    Ok(quadgk(outer, ya, yb, Some(t), &[])?.value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn vmap(g: impl Fn(f64) -> f64) -> impl FnMut(&[f64]) -> Result<Vec<f64>> {
        move |xs: &[f64]| Ok(xs.iter().map(|&x| g(x)).collect())
    }

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} vs {b}");
    }

    #[test]
    fn polynomials_exact() {
        let r = quadgk(vmap(|x| 3.0 * x * x + 2.0 * x + 1.0), 0.0, 2.0, None, &[]).unwrap();
        close(r.value, 14.0, 1e-12);
        assert_eq!(r.ier, 0);
        close(quad(|x| Ok(x.powi(3)), -1.0, 3.0, None).unwrap().value, 20.0, 1e-10);
        close(quadl(vmap(|x| x.powi(4)), 0.0, 1.0, None).unwrap().value, 0.2, 1e-12);
        close(integral(vmap(|x| x), 0.0, 4.0, None).unwrap(), 8.0, 1e-12);
    }

    #[test]
    fn exp_on_unit_interval() {
        let e1 = 1f64.exp() - 1.0;
        close(quadgk(vmap(f64::exp), 0.0, 1.0, None, &[]).unwrap().value, e1, 1e-10);
        close(quad(|x| Ok(x.exp()), 0.0, 1.0, None).unwrap().value, e1, 1e-10);
        close(quadl(vmap(f64::exp), 0.0, 1.0, None).unwrap().value, e1, 1e-6);
        let (q, n) = quadv(|x| Ok(crate::scalar(x.exp())), 0.0, 1.0, None).unwrap();
        close(q[[0, 0]], e1, 1e-6);
        assert!(n > 3);
    }

    #[test]
    fn endpoint_singularity() {
        let r = quadgk(vmap(|x| 1.0 / x.sqrt()), 0.0, 1.0, None, &[]).unwrap();
        close(r.value, 2.0, 1e-6);
        close(quad(|x| Ok(1.0 / x.sqrt()), 0.0, 1.0, None).unwrap().value, 2.0, 1e-6);
    }

    #[test]
    fn infinite_limits() {
        let r = quadgk(vmap(|x| (-x * x).exp()), f64::NEG_INFINITY, f64::INFINITY, None, &[])
            .unwrap();
        close(r.value, PI.sqrt(), 1e-8);
        close(integral(vmap(|x| 1.0 / (1.0 + x * x)), 0.0, f64::INFINITY, None).unwrap(), PI / 2.0, 1e-8);
        close(quad(|x| Ok(x.exp()), f64::NEG_INFINITY, 0.0, None).unwrap().value, 1.0, 1e-8);
        let w = quadgk(vmap(|x| 1.0 / (1.0 + x * x)), f64::NEG_INFINITY, f64::INFINITY, None, &[0.0, 1.0])
            .unwrap();
        close(w.value, PI, 1e-8);
    }

    #[test]
    fn reversed_and_empty_limits() {
        close(quadgk(vmap(|x| x), 2.0, 0.0, None, &[]).unwrap().value, -2.0, 1e-12);
        close(quad(|x| Ok(x), 1.0, 0.0, None).unwrap().value, -0.5, 1e-12);
        close(quadl(vmap(|x| x), 1.0, 0.0, None).unwrap().value, -0.5, 1e-12);
        close(quadv(|x| Ok(crate::scalar(x)), 1.0, 0.0, None).unwrap().0[[0, 0]], -0.5, 1e-12);
        close(integral(vmap(|x| 1.0 / (1.0 + x * x)), f64::INFINITY, 0.0, None).unwrap(), -PI / 2.0, 1e-8);
        assert_eq!(quadgk(vmap(|x| x), 1.0, 1.0, None, &[]).unwrap().value, 0.0);
    }

    #[test]
    fn waypoints_and_discontinuity() {
        let r = quadgk(vmap(f64::signum), -0.5, 1.0, None, &[0.0]).unwrap();
        close(r.value, 0.5, 1e-12);
        assert!(quadgk(vmap(|x| x), 0.0, 1.0, None, &[2.0]).is_err());
    }

    #[test]
    fn quadv_matrix_integrand() {
        let (q, _) = quadv(
            |x| Ok(crate::array![[1.0, x], [x * x, x.powi(3)]]),
            0.0,
            2.0,
            None,
        )
        .unwrap();
        close(q[[0, 0]], 2.0, 1e-9);
        close(q[[0, 1]], 2.0, 1e-9);
        close(q[[1, 0]], 8.0 / 3.0, 1e-9);
        close(q[[1, 1]], 4.0, 1e-9);
        let mut k = 0;
        let bad = quadv(
            |_| {
                k += 1;
                Ok(if k > 2 { Matrix::zeros((1, 2)) } else { crate::scalar(1.0) })
            },
            0.0,
            1.0,
            None,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn multiple_integrals() {
        close(dblquad(|xs, y| Ok(xs.iter().map(|x| x * y).collect()), 0.0, 1.0, 0.0, 1.0, None).unwrap(), 0.25, 1e-8);
        let t = triplequad(
            |xs, y, z| Ok(xs.iter().map(|x| x + y + z).collect()),
            0.0, 1.0, 0.0, 1.0, 0.0, 1.0, None,
        )
        .unwrap();
        close(t, 1.5, 1e-8);
        let i2 = integral2(
            |xs, ys| Ok(xs.iter().zip(ys).map(|(x, y)| x * x + y).collect()),
            0.0, 1.0, 0.0, 2.0, None,
        )
        .unwrap();
        close(i2, 2.0 / 3.0 + 2.0, 1e-9);
        let g = integral2(
            |xs, ys| Ok(xs.iter().zip(ys).map(|(x, y)| (-x * x - y * y).exp()).collect()),
            f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, None,
        )
        .unwrap();
        close(g, PI, 1e-7);
    }

    #[test]
    fn closure_errors_propagate() {
        let fail = |_: &[f64]| -> Result<Vec<f64>> { Err(Error::new("boom")) };
        assert_eq!(quadgk(fail, 0.0, 1.0, None, &[]).unwrap_err().0, "boom");
        assert_eq!(quadl(fail, 0.0, 1.0, None).unwrap_err().0, "boom");
        assert_eq!(integral(fail, 0.0, 1.0, None).unwrap_err().0, "boom");
        assert_eq!(quad(|_| Err(Error::new("q")), 0.0, 1.0, None).unwrap_err().0, "q");
        assert_eq!(quadv(|_| Err(Error::new("v")), 0.0, 1.0, None).unwrap_err().0, "v");
        assert_eq!(dblquad(|_, _| Err(Error::new("d")), 0.0, 1.0, 0.0, 1.0, None).unwrap_err().0, "d");
        assert_eq!(
            triplequad(|_, _, _| Err(Error::new("t")), 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, None).unwrap_err().0,
            "t"
        );
        assert_eq!(integral2(|_, _| Err(Error::new("i")), 0.0, 1.0, 0.0, 1.0, None).unwrap_err().0, "i");
        assert!(quadgk(|xs: &[f64]| Ok(vec![0.0; xs.len() + 1]), 0.0, 1.0, None, &[]).is_err());
    }

    #[test]
    fn nonfinite_and_nonconvergent() {
        let r = quadgk(vmap(|_| f64::NAN), 0.0, 1.0, None, &[]).unwrap();
        assert!(r.value.is_nan());
        assert_eq!(r.ier, 2);
        let tight = QuadTol { abs_tol: 0.0, rel_tol: 0.0 };
        let r = quadgk(vmap(|x| (1.0 / x).sin()), 0.0, 1.0, Some(tight), &[]).unwrap();
        assert_eq!(r.ier, 1);
        assert!(r.value.is_finite());
        close(r.value, 0.504_067_061_906_928, 1e-3);
    }
}
