//! Explicit Runge-Kutta solvers for ordinary differential equations (`ode45`, `ode23`) driven by caller-supplied closures.
//!
//! Both solvers follow the structure of Octave's `integrate_adaptive.m`:
//!
//! * an embedded explicit Runge–Kutta pair with the FSAL ("first same as last") property
//!   (Dormand–Prince 5(4) for [`ode45`], Bogacki–Shampine 3(2) for [`ode23`]) advanced with
//!   local extrapolation, i.e. the higher-order solution is propagated;
//! * the mixed absolute/relative max-norm of Octave's `AbsRel_norm.m` for the local error;
//! * Octave's step-size controller `h *= min(1.5, max(0.8, 0.38^(1/(p+1)) * err^(-1/(p+1))))`
//!   with `p` the order of the propagated solution;
//! * the Hairer–Wanner starting step heuristic of `starting_stepsize.m`;
//! * dense output (Dormand–Prince continuous extension / cubic Hermite interpolation) for
//!   `Refine` points and for output at user-requested times.

use crate::{Error, Matrix, Result};

/// Hard cap on attempted steps (accepted + rejected) to avoid unbounded loops.
const MAX_ATTEMPTS: usize = 1_000_000;

/// Integration options, a subset of Octave's `odeset` fields.
///
/// * `rel_tol` – `RelTol`, relative tolerance (Octave default `1e-3`).
/// * `abs_tol` – `AbsTol`, absolute tolerance; either one value applied to every component or one
///   value per component (Octave default `1e-6`).
/// * `initial_step` – `InitialStep`; when `None` the Hairer–Wanner heuristic is used.
/// * `max_step` – `MaxStep`; when `None` it is `0.1 * |tf - t0|`.
/// * `refine` – `Refine`; number of output points per step when `tspan` has two elements. When
///   `None` the solver default is used (4 for `ode45`, 1 for `ode23`).
#[derive(Debug, Clone)]
pub struct OdeOptions {
    pub rel_tol: f64,
    pub abs_tol: Vec<f64>,
    pub initial_step: Option<f64>,
    pub max_step: Option<f64>,
    pub refine: Option<usize>,
}

impl Default for OdeOptions {
    /// Octave defaults: `RelTol = 1e-3`, `AbsTol = 1e-6`, other options unset.
    fn default() -> Self {
        OdeOptions {
            rel_tol: 1e-3,
            abs_tol: vec![1e-6],
            initial_step: None,
            max_step: None,
            refine: None,
        }
    }
}

/// Solver statistics: accepted steps, rejected (failed) steps and right-hand-side evaluations.
#[derive(Debug, Clone, Default)]
pub struct OdeStats {
    pub steps: usize,
    pub failed: usize,
    pub evaluations: usize,
}

/// Result of an integration: output times `t` and the states `y[i]` at `t[i]`.
#[derive(Debug, Clone)]
pub struct OdeSolution {
    pub t: Vec<f64>,
    pub y: Vec<Vec<f64>>,
    pub stats: OdeStats,
}

impl OdeSolution {
    /// Output times as a `numel(t) x 1` column matrix (Octave's `t` output).
    pub fn t_column(&self) -> Matrix {
        Matrix::from_shape_fn((self.t.len(), 1), |(i, _)| self.t[i])
    }

    /// States as a `numel(t) x n` matrix whose row `i` is the state at `t[i]` (Octave's `y`).
    pub fn y_matrix(&self) -> Matrix {
        let n = self.y.first().map_or(0, Vec::len);
        Matrix::from_shape_fn((self.y.len(), n), |(i, j)| self.y[i][j])
    }
}

/// Butcher tableau `(c, a, b, e)`.
type Tableau = (&'static [f64], &'static [&'static [f64]], &'static [f64], &'static [f64]);

#[derive(Clone, Copy)]
enum Method {
    DormandPrince,
    BogackiShampine,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Method::DormandPrince => "ode45",
            Method::BogackiShampine => "ode23",
        }
    }

    /// Order of the propagated solution.
    fn order(self) -> usize {
        match self {
            Method::DormandPrince => 5,
            Method::BogackiShampine => 3,
        }
    }

    fn default_refine(self) -> usize {
        match self {
            Method::DormandPrince => 4,
            Method::BogackiShampine => 1,
        }
    }

    /// Butcher tableau `(c, a, b, e)`; `b` are the weights of the propagated solution (also the
    /// last row of `a`, giving FSAL) and `e` the error-estimate weights over all stages.
    fn tableau(self) -> Tableau {
        match self {
            Method::DormandPrince => (
                &[0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0],
                &[
                    &[],
                    &[1.0 / 5.0],
                    &[3.0 / 40.0, 9.0 / 40.0],
                    &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
                    &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
                    &[
                        9017.0 / 3168.0,
                        -355.0 / 33.0,
                        46732.0 / 5247.0,
                        49.0 / 176.0,
                        -5103.0 / 18656.0,
                    ],
                ],
                &[35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
                &[
                    71.0 / 57600.0,
                    0.0,
                    -71.0 / 16695.0,
                    71.0 / 1920.0,
                    -17253.0 / 339200.0,
                    22.0 / 525.0,
                    -1.0 / 40.0,
                ],
            ),
            Method::BogackiShampine => (
                &[0.0, 0.5, 0.75, 1.0],
                &[&[], &[0.5], &[0.0, 0.75]],
                &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0],
                &[-5.0 / 72.0, 1.0 / 12.0, 1.0 / 9.0, -1.0 / 8.0],
            ),
        }
    }
}

/// Data of one accepted step, sufficient for dense output on `[t0, t0 + h]`.
struct Step<'a> {
    t0: f64,
    h: f64,
    y0: &'a [f64],
    y1: &'a [f64],
    k: &'a [Vec<f64>],
}

impl Step<'_> {
    /// Evaluates the continuous extension at `t`.
    ///
    /// Dormand–Prince uses Hairer's 4th-order dense output (`contd5`); Bogacki–Shampine uses
    /// cubic Hermite interpolation of `y0, y1, f(t0, y0), f(t1, y1)`.
    fn interpolate(&self, method: Method, t: f64) -> Vec<f64> {
        let s = (t - self.t0) / self.h;
        let s1 = 1.0 - s;
        let h = self.h;
        let k = self.k;
        let last = k.len() - 1;
        (0..self.y0.len())
            .map(|i| {
                let y0 = self.y0[i];
                let dy = self.y1[i] - y0;
                let r3 = h * k[0][i] - dy;
                let r4 = dy - h * k[last][i] - r3;
                match method {
                    Method::DormandPrince => {
                        const D: [f64; 7] = [
                            -12715105075.0 / 11282082432.0,
                            0.0,
                            87487479700.0 / 32700410799.0,
                            -10690763975.0 / 1880347072.0,
                            701980252875.0 / 199316789632.0,
                            -1453857185.0 / 822651844.0,
                            69997945.0 / 29380423.0,
                        ];
                        let r5 = h * D.iter().zip(k).map(|(d, kj)| d * kj[i]).sum::<f64>();
                        y0 + s * (dy + s1 * (r3 + s * (r4 + s1 * r5)))
                    }
                    Method::BogackiShampine => y0 + s * (dy + s1 * (r3 + s * r4)),
                }
            })
            .collect()
    }
}

/// Mixed error norm of Octave's `AbsRel_norm.m`:
/// `max_i |x_i - est_i| / max(AbsTol_i, RelTol * max(|x_i|, |x_old_i|))`.
fn abs_rel_norm(diff: &[f64], x: &[f64], x_old: &[f64], abs_tol: &[f64], rel_tol: f64) -> f64 {
    diff.iter()
        .enumerate()
        .map(|(i, d)| {
            let atol = if abs_tol.len() == 1 { abs_tol[0] } else { abs_tol[i] };
            let sc = atol.max(rel_tol * x[i].abs().max(x_old[i].abs()));
            d.abs() / sc
        })
        .fold(0.0, |m: f64, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) })
}

/// Distance from `t` to the next representable double (Octave's `eps(t)`).
fn eps_of(t: f64) -> f64 {
    let a = t.abs();
    if a < f64::MIN_POSITIVE {
        f64::MIN_POSITIVE * f64::EPSILON
    } else {
        f64::from_bits(a.to_bits() + 1) - a
    }
}

/// Wraps the user closure: counts evaluations, propagates errors and checks the output length.
fn eval<F: FnMut(f64, &[f64]) -> Result<Vec<f64>>>(
    f: &mut F,
    name: &str,
    stats: &mut OdeStats,
    t: f64,
    y: &[f64],
) -> Result<Vec<f64>> {
    stats.evaluations += 1;
    let dy = f(t, y)?;
    if dy.len() != y.len() {
        return Err(Error::new(format!(
            "{name}: FCN must return a vector of length {} (got {})",
            y.len(),
            dy.len()
        )));
    }
    Ok(dy)
}

/// Solves `y' = f(t, y)` with the Dormand–Prince 5(4) embedded pair (Octave's `ode45`).
///
/// The method has 7 stages, 6 effective evaluations per step thanks to FSAL, propagates the
/// 5th-order solution and estimates the local error by its difference to the embedded 4th-order
/// solution. The error is measured with the max-norm `max |e_i| / max(AbsTol_i, RelTol *
/// max(|y_old_i|, |y_new_i|))`; a step is accepted when this is `<= 1`. The new step size is
/// `h * min(1.5, max(0.8, 0.38^(1/6) * err^(-1/6)))`, limited by `MaxStep` (default
/// `0.1 * |tf - t0|`) and clipped to land exactly on `tf`. The initial step follows the
/// Hairer–Wanner heuristic of Octave's `starting_stepsize.m` unless `InitialStep` is given.
///
/// Output: if `tspan` has two elements, every accepted step is returned together with
/// `Refine - 1` (default `Refine = 4`) points interpolated by the 4th-order continuous
/// extension inside each step; `t0` and `tf` are included exactly. If `tspan` has more elements
/// the solution is returned exactly at those times (dense output). `tspan` may be increasing or
/// decreasing but must be strictly monotonic.
///
/// Errors from `f` are propagated; `f` returning a vector of the wrong length, a too-small step
/// size (reported with the current time) or more than one million attempted steps are errors.
pub fn ode45<F: FnMut(f64, &[f64]) -> Result<Vec<f64>>>(
    f: F,
    tspan: &[f64],
    y0: &[f64],
    opts: &OdeOptions,
) -> Result<OdeSolution> {
    integrate(Method::DormandPrince, f, tspan, y0, opts)
}

/// Solves `y' = f(t, y)` with the Bogacki–Shampine 3(2) embedded pair (Octave's `ode23`).
///
/// The method has 4 stages, 3 effective evaluations per step thanks to FSAL, propagates the
/// 3rd-order solution and estimates the local error against the embedded 2nd-order solution.
/// Error norm, acceptance test, step-size control (`h * min(1.5, max(0.8, 0.38^(1/4) *
/// err^(-1/4)))`), `MaxStep` default and starting step heuristic are as in [`ode45`]. Dense
/// output uses cubic Hermite interpolation between the step endpoints and their derivatives.
///
/// Output: with a two-element `tspan`, every accepted step plus `Refine - 1` interpolated points
/// per step (default `Refine = 1`, i.e. only the steps); with more elements, exactly the
/// requested times.
pub fn ode23<F: FnMut(f64, &[f64]) -> Result<Vec<f64>>>(
    f: F,
    tspan: &[f64],
    y0: &[f64],
    opts: &OdeOptions,
) -> Result<OdeSolution> {
    integrate(Method::BogackiShampine, f, tspan, y0, opts)
}

fn integrate<F: FnMut(f64, &[f64]) -> Result<Vec<f64>>>(
    method: Method,
    mut f: F,
    tspan: &[f64],
    y0: &[f64],
    opts: &OdeOptions,
) -> Result<OdeSolution> {
    let name = method.name();
    let err = |msg: &str| Err(Error::new(format!("{name}: {msg}")));
    if tspan.len() < 2 {
        return err("TRANGE must contain at least 2 elements");
    }
    if tspan.iter().any(|t| !t.is_finite()) {
        return err("TRANGE must contain only finite values");
    }
    if tspan[0] == tspan[1] {
        return err("invalid time span, TRANGE(1) == TRANGE(2)");
    }
    let dir = (tspan[1] - tspan[0]).signum();
    if tspan.windows(2).any(|w| (w[1] - w[0]) * dir <= 0.0) {
        return err("TRANGE must be strictly monotonic");
    }
    let n = y0.len();
    if n == 0 {
        return err("INIT must be a non-empty numeric vector");
    }
    if y0.iter().any(|v| !v.is_finite()) {
        return err("INIT must contain only finite values");
    }
    let rel_tol = opts.rel_tol;
    if !(rel_tol > 0.0 && rel_tol.is_finite()) {
        return err("RelTol must be a positive scalar");
    }
    let abs_tol = &opts.abs_tol;
    if !(abs_tol.len() == 1 || abs_tol.len() == n) {
        return err("AbsTol must be a scalar or a vector of length numel (INIT)");
    }
    if abs_tol.iter().any(|a| !(*a > 0.0 && a.is_finite())) {
        return err("AbsTol must be positive");
    }
    let t0 = tspan[0];
    let tf = tspan[tspan.len() - 1];
    let max_step = match opts.max_step {
        Some(m) if m > 0.0 => m,
        Some(_) => return err("MaxStep must be a positive scalar"),
        None => 0.1 * (tf - t0).abs(),
    };
    if matches!(opts.initial_step, Some(h) if !(h > 0.0 && h.is_finite())) {
        return err("InitialStep must be a positive scalar");
    }
    let refine = opts.refine.unwrap_or(method.default_refine()).max(1);
    let fixed_output = tspan.len() > 2;

    let order = method.order();
    let (c, a, b, e) = method.tableau();
    let stages = c.len();
    let mut stats = OdeStats::default();

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut k0 = eval(&mut f, name, &mut stats, t, &y)?;

    let mut h = match opts.initial_step {
        Some(h) => h,
        None => {
            // Hairer–Wanner starting step heuristic (Octave's starting_stepsize.m).
            let d0 = abs_rel_norm(&y, &y, &y, abs_tol, rel_tol);
            let d1 = abs_rel_norm(&k0, &k0, &k0, abs_tol, rel_tol);
            let h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 };
            let y1: Vec<f64> = y.iter().zip(&k0).map(|(yi, ki)| yi + h0 * dir * ki).collect();
            let k1 = eval(&mut f, name, &mut stats, t + h0 * dir, &y1)?;
            let dk: Vec<f64> = k1.iter().zip(&k0).map(|(a, b)| a - b).collect();
            let d2 = abs_rel_norm(&dk, &dk, &dk, abs_tol, rel_tol) / h0;
            let h1 = if d1.max(d2) <= 1e-15 {
                (h0 * 1e-3).max(1e-6)
            } else {
                (1e-2 / d1.max(d2)).powf(1.0 / (order as f64 + 1.0))
            };
            let h = (100.0 * h0).min(h1);
            if h.is_finite() { h } else { h0 }
        }
    };
    h = h.min(max_step);

    let mut out_t = vec![t0];
    let mut out_y = vec![y.clone()];
    let mut next_out = 1;

    let fac = 0.38f64.powf(1.0 / (order as f64 + 1.0));
    let (facmin, facmax) = (0.8, 1.5);
    let mut k: Vec<Vec<f64>> = vec![Vec::new(); stages];
    let mut ytmp = vec![0.0; n];

    while dir * (tf - t) > 0.0 {
        if stats.steps + stats.failed >= MAX_ATTEMPTS {
            return Err(Error::new(format!(
                "{name}: maximum number of steps ({MAX_ATTEMPTS}) exceeded at time t = {t} before the endpoint at tend = {tf} was reached"
            )));
        }
        if h.is_nan() || h <= eps_of(t) {
            return Err(Error::new(format!(
                "{name}: Solving was not successful. The iterative integration loop exited at time t = {t} before the endpoint at tend = {tf} was reached. This may happen if the stepsize becomes too small. Try to reduce the value of 'InitialStep' and/or 'MaxStep'"
            )));
        }
        let last = dir * (t + dir * h - tf) >= 0.0;
        let hs = if last { tf - t } else { dir * h };
        let t_new = if last { tf } else { t + hs };

        k[0] = k0.clone();
        for s in 1..stages - 1 {
            for i in 0..n {
                ytmp[i] = y[i] + hs * a[s].iter().enumerate().map(|(j, aj)| aj * k[j][i]).sum::<f64>();
            }
            k[s] = eval(&mut f, name, &mut stats, t + c[s] * hs, &ytmp)?;
        }
        let y_new: Vec<f64> = (0..n)
            .map(|i| y[i] + hs * b.iter().enumerate().map(|(j, bj)| bj * k[j][i]).sum::<f64>())
            .collect();
        k[stages - 1] = eval(&mut f, name, &mut stats, t_new, &y_new)?;
        let est: Vec<f64> = (0..n)
            .map(|i| hs * e.iter().enumerate().map(|(j, ej)| ej * k[j][i]).sum::<f64>())
            .collect();
        let errn = abs_rel_norm(&est, &y_new, &y, abs_tol, rel_tol);

        if errn.is_finite() && errn <= 1.0 {
            stats.steps += 1;
            let step = Step { t0: t, h: hs, y0: &y, y1: &y_new, k: &k };
            if fixed_output {
                while next_out < tspan.len() && dir * (tspan[next_out] - t_new) <= 0.0 {
                    let tq = tspan[next_out];
                    out_t.push(tq);
                    out_y.push(if tq == t_new { y_new.clone() } else { step.interpolate(method, tq) });
                    next_out += 1;
                }
            } else {
                for r in 1..refine {
                    let tq = t + hs * r as f64 / refine as f64;
                    out_t.push(tq);
                    out_y.push(step.interpolate(method, tq));
                }
                out_t.push(t_new);
                out_y.push(y_new.clone());
            }
            t = t_new;
            y = y_new;
            k0 = k[stages - 1].clone();
        } else {
            stats.failed += 1;
        }

        let factor = if errn.is_finite() {
            let errn = errn + f64::EPSILON;
            (fac * (1.0 / errn).powf(1.0 / (order as f64 + 1.0))).clamp(facmin, facmax)
        } else {
            0.25
        };
        h = (hs.abs() * factor).min(max_step);
    }

    Ok(OdeSolution { t: out_t, y: out_y, stats })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decay(_t: f64, y: &[f64]) -> Result<Vec<f64>> {
        Ok(vec![-y[0]])
    }

    fn oscillator(_t: f64, y: &[f64]) -> Result<Vec<f64>> {
        Ok(vec![y[1], -y[0]])
    }

    fn max_err(sol: &OdeSolution, exact: impl Fn(f64) -> Vec<f64>) -> f64 {
        sol.t
            .iter()
            .zip(&sol.y)
            .flat_map(|(t, y)| {
                let ex = exact(*t);
                y.iter().zip(ex).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn exponential_decay_default_tolerances() {
        for solve in [ode45::<fn(f64, &[f64]) -> Result<Vec<f64>>>, ode23] {
            let sol = solve(decay, &[0.0, 2.0], &[1.0], &OdeOptions::default()).unwrap();
            assert_eq!(sol.t[0], 0.0);
            assert_eq!(*sol.t.last().unwrap(), 2.0);
            assert!(sol.t.windows(2).all(|w| w[1] > w[0]));
            assert!(max_err(&sol, |t| vec![(-t).exp()]) < 1e-3);
        }
        let sol = ode45(decay, &[0.0, 2.0], &[1.0], &OdeOptions::default()).unwrap();
        assert!(max_err(&sol, |t| vec![(-t).exp()]) < 1e-4);
        // Refine = 4: number of outputs is 4 * steps + 1.
        assert_eq!(sol.t.len(), 4 * sol.stats.steps + 1);
        let sol23 = ode23(decay, &[0.0, 2.0], &[1.0], &OdeOptions::default()).unwrap();
        assert_eq!(sol23.t.len(), sol23.stats.steps + 1);
    }

    #[test]
    fn tight_tolerances() {
        let opts = OdeOptions { rel_tol: 1e-8, abs_tol: vec![1e-10], ..Default::default() };
        let sol = ode45(decay, &[0.0, 2.0], &[1.0], &opts).unwrap();
        assert!(max_err(&sol, |t| vec![(-t).exp()]) < 1e-8);
        let sol = ode23(decay, &[0.0, 2.0], &[1.0], &opts).unwrap();
        assert!(max_err(&sol, |t| vec![(-t).exp()]) < 1e-7);
    }

    #[test]
    fn harmonic_oscillator_system() {
        let opts = OdeOptions { rel_tol: 1e-6, abs_tol: vec![1e-8, 1e-8], ..Default::default() };
        let sol = ode45(oscillator, &[0.0, 10.0], &[1.0, 0.0], &opts).unwrap();
        assert!(max_err(&sol, |t| vec![t.cos(), -t.sin()]) < 1e-5);
        let m = sol.y_matrix();
        assert_eq!(m.dim(), (sol.t.len(), 2));
        assert_eq!(sol.t_column().dim(), (sol.t.len(), 1));
    }

    #[test]
    fn decreasing_tspan() {
        let sol = ode45(decay, &[1.0, 0.0], &[(-1.0f64).exp()], &OdeOptions::default()).unwrap();
        assert_eq!(*sol.t.last().unwrap(), 0.0);
        assert!(sol.t.windows(2).all(|w| w[1] < w[0]));
        assert!((sol.y.last().unwrap()[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn multipoint_tspan_returns_requested_times() {
        let tspan = [0.0, 0.3, 0.7, 1.1, 2.5, 3.0];
        let opts = OdeOptions { rel_tol: 1e-6, abs_tol: vec![1e-8], ..Default::default() };
        for solve in [ode45::<fn(f64, &[f64]) -> Result<Vec<f64>>>, ode23] {
            let sol = solve(oscillator, &tspan, &[1.0, 0.0], &opts).unwrap();
            assert_eq!(sol.t, tspan);
            assert!(max_err(&sol, |t| vec![t.cos(), -t.sin()]) < 1e-4);
        }
        let back = [2.0, 1.5, 0.25, -1.0];
        let sol = ode45(oscillator, &back, &[2.0f64.cos(), -2.0f64.sin()], &opts).unwrap();
        assert_eq!(sol.t, back);
        assert!(max_err(&sol, |t| vec![t.cos(), -t.sin()]) < 1e-5);
    }

    #[test]
    fn lotka_volterra_stays_positive_and_periodic() {
        let lv = |_t: f64, y: &[f64]| -> Result<Vec<f64>> {
            Ok(vec![y[0] - 0.1 * y[0] * y[1], -1.5 * y[1] + 0.075 * y[0] * y[1]])
        };
        let invariant = |y: &[f64]| 0.075 * y[0] - 1.5 * y[0].ln() + 0.1 * y[1] - y[1].ln();
        let opts = OdeOptions { rel_tol: 1e-8, abs_tol: vec![1e-10], ..Default::default() };
        let sol = ode45(lv, &[0.0, 15.0], &[20.0, 20.0], &opts).unwrap();
        let v0 = invariant(&sol.y[0]);
        for y in &sol.y {
            assert!(y[0] > 0.0 && y[1] > 0.0);
            assert!((invariant(y) - v0).abs() < 1e-5);
        }
    }

    #[test]
    fn closure_errors_propagate() {
        let mut calls = 0;
        let f = |t: f64, y: &[f64]| -> Result<Vec<f64>> {
            calls += 1;
            if t > 0.5 { Err(Error::new("boom")) } else { Ok(vec![-y[0]]) }
        };
        let e = ode45(f, &[0.0, 1.0], &[1.0], &OdeOptions::default()).unwrap_err();
        assert_eq!(e.0, "boom");
        assert!(calls > 0);
        let e = ode23(|_t, _y| Ok(vec![1.0, 2.0]), &[0.0, 1.0], &[1.0], &OdeOptions::default())
            .unwrap_err();
        assert!(e.0.starts_with("ode23: FCN must return"));
    }

    #[test]
    fn invalid_inputs() {
        let o = OdeOptions::default();
        assert_eq!(
            ode45(decay, &[0.0], &[1.0], &o).unwrap_err().0,
            "ode45: TRANGE must contain at least 2 elements"
        );
        assert!(ode45(decay, &[0.0, 0.0], &[1.0], &o).is_err());
        assert!(ode45(decay, &[0.0, 1.0, 0.5], &[1.0], &o).is_err());
        let bad = OdeOptions { abs_tol: vec![1e-6, 1e-6], ..Default::default() };
        assert!(ode45(decay, &[0.0, 1.0], &[1.0, 2.0, 3.0], &bad).is_err());
    }

    #[test]
    fn step_size_underflow_reports_time() {
        // y' = y^2, y(0) = 1 blows up at t = 1.
        let e = ode45(|_t, y| Ok(vec![y[0] * y[0]]), &[0.0, 2.0], &[1.0], &OdeOptions::default())
            .unwrap_err();
        assert!(e.0.contains("at time t ="), "{}", e.0);
    }
}
