//! Scalar root finding and minimization driven by caller-supplied closures (`fzero`, `fminbnd`, `fminsearch`, `fminunc`, `fsolve`) plus `lsqnonneg`.
//!
//! Every solver takes an [`OptimOptions`]; fields left as `None` fall back to the
//! defaults Octave uses for that particular solver. Closures may fail and their
//! errors are always propagated unchanged.

use crate::{Error, Matrix, Result};
use ndarray::ShapeBuilder;

/// Subset of Octave `optimset` options understood by the solvers in this module.
///
/// `None` means "use the solver's Octave default" (documented on each solver).
#[derive(Debug, Clone, Default)]
pub struct OptimOptions {
    /// Termination tolerance on `x` (`TolX`).
    pub tol_x: Option<f64>,
    /// Termination tolerance on the function value / residual (`TolFun`).
    pub tol_fun: Option<f64>,
    /// Maximum number of iterations (`MaxIter`).
    pub max_iter: Option<usize>,
    /// Maximum number of function evaluations (`MaxFunEvals`).
    pub max_fun_evals: Option<usize>,
}

/// Result of a scalar solver (`fzero`, `fminbnd`).
#[derive(Debug, Clone)]
pub struct ScalarResult {
    /// Solution point.
    pub x: f64,
    /// Function value at `x`.
    pub fval: f64,
    /// Octave exit flag (`1` converged, `0` iteration/evaluation limit, negative on failure).
    pub exitflag: i32,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Number of function evaluations.
    pub func_count: usize,
}

/// Result of a multivariate minimizer (`fminsearch`, `fminunc`); `x` has the shape of `x0`.
#[derive(Debug, Clone)]
pub struct VectorResult {
    /// Minimizer, with the same shape as the starting point.
    pub x: Matrix,
    /// Objective value at `x`.
    pub fval: f64,
    /// Octave exit flag.
    pub exitflag: i32,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Number of function evaluations.
    pub func_count: usize,
}

/// Result of `fsolve`; `x` has the shape of `x0` and `fval` the shape returned by the closure.
#[derive(Debug, Clone)]
pub struct SystemResult {
    /// Approximate solution, with the same shape as the starting point.
    pub x: Matrix,
    /// Residual `f(x)` with the shape returned by the closure.
    pub fval: Matrix,
    /// Octave exit flag.
    pub exitflag: i32,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Number of function evaluations.
    pub func_count: usize,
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

/// Column-major (Octave linear index order) elements of `m`.
fn flat(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

/// Rebuilds a matrix of shape `shape` from column-major elements.
fn unflat(v: Vec<f64>, shape: (usize, usize)) -> Matrix {
    Matrix::from_shape_vec(shape.f(), v).expect("element count matches shape")
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m: f64, x| {
        if x.is_nan() || m.is_nan() {
            f64::NAN
        } else {
            m.max(x.abs())
        }
    })
}

fn dotv(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Orders NaN as larger than every number so it never wins a minimization comparison.
fn key(f: f64) -> f64 {
    if f.is_nan() { f64::INFINITY } else { f }
}

/// Finds a root of a scalar function, like Octave `fzero`.
///
/// If `x0` has one element a bracket is searched for by evaluating
/// `b = aa*(1 + s)` for `s` in `[-.01 .025 -.05 .1 -.25 .5 -1 2.5 -5 10 -50 100 -500 1000]`
/// (with `aa = x0`, or `±0.1` when `|x0| < 0.001`); if no sign change is found the
/// result has `x = fval = NaN` and `exitflag = -6`. With two elements `[a, b]` the
/// interval must contain a sign change, otherwise the error
/// `fzero: not a valid initial bracketing` is returned. Endpoint values must be finite.
///
/// The root is refined with the Alefeld–Potra–Shi enclosing method (ACM TOMS
/// algorithm 748) as structured in Octave's `fzero.m`: inverse cubic and quadratic
/// interpolation with Newton steps, double-secant steps and bisection safeguards,
/// always keeping a sign-change bracket.
///
/// Defaults: `TolX = eps`, `MaxIter = MaxFunEvals = Inf`. Exit flags: `1` converged
/// (the returned `x` is the bracket end with smaller `|f|`), `0` iteration or
/// evaluation limit, `-5` apparently converged to a singular point (pole), `-6`
/// no bracket found.
pub fn fzero<F: FnMut(f64) -> Result<f64>>(
    mut f: F,
    x0: &[f64],
    opts: &OptimOptions,
) -> Result<ScalarResult> {
    if x0.is_empty() {
        return Err(Error::new("fzero: X0 must be a scalar or 2-element vector"));
    }
    let tolx = opts.tol_x.unwrap_or(f64::EPSILON);
    let maxiter = opts.max_iter.unwrap_or(usize::MAX);
    let maxfev = opts.max_fun_evals.unwrap_or(usize::MAX);
    let macheps = f64::EPSILON;
    let mu = 0.5;

    let mut info = 0;
    let mut niter = 0usize;
    let mut a = x0[0];
    let mut fa = f(a)?;
    let mut nfev = 1usize;
    let mut b;
    let mut fb;
    if x0.len() > 1 {
        b = x0[1];
        fb = f(b)?;
        nfev += 1;
    } else {
        let aa = if a.abs() < 0.001 {
            if a == 0.0 { 0.1 } else { sign(a) * 0.1 }
        } else {
            a
        };
        info = -6;
        b = f64::NAN;
        fb = f64::NAN;
        for srch in [
            -0.01, 0.025, -0.05, 0.10, -0.25, 0.50, -1.0, 2.5, -5.0, 10.0, -50.0, 100.0, -500.0,
            1000.0,
        ] {
            b = aa + aa * srch;
            fb = f(b)?;
            nfev += 1;
            if sign(fa) * sign(fb) <= 0.0 {
                info = 0;
                break;
            }
        }
    }
    if !fa.is_finite() || !fb.is_finite() {
        return Err(Error::new(
            "fzero: function must be real and finite at bracketing endpoints",
        ));
    }
    if b < a {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    if info == 0 && (sign(fa) * sign(fb) > 0.0 || sign(fa).is_nan() || sign(fb).is_nan()) {
        return Err(Error::new("fzero: not a valid initial bracketing"));
    }
    if info == -6 {
        return Ok(ScalarResult {
            x: f64::NAN,
            fval: f64::NAN,
            exitflag: -6,
            iterations: 0,
            func_count: nfev,
        });
    }

    let slope0 = (fb - fa) / (b - a);
    if fa == 0.0 {
        b = a;
        fb = fa;
    } else if fb == 0.0 {
        a = b;
        fa = fb;
    }
    let (mut u, mut fu) = if fa.abs() < fb.abs() {
        (a, fa)
    } else {
        (b, fb)
    };
    let mut itype = 1;
    let (mut d, mut e) = (u, u);
    let (mut fd, mut fe) = (fu, fu);
    let mut mba = mu * (b - a);
    let mut c = f64::NAN;
    let (mut x, mut fval) = (f64::NAN, f64::NAN);

    while niter < maxiter && nfev < maxfev {
        match itype {
            1 => {
                if b - a <= 2.0 * (2.0 * u.abs() * macheps + tolx) {
                    x = u;
                    fval = fu;
                    info = 1;
                    break;
                }
                c = if fa.abs() <= 1e3 * fb.abs() && fb.abs() <= 1e3 * fa.abs() {
                    u - (a - b) / (fa - fb) * fu
                } else {
                    0.5 * (a + b)
                };
                d = u;
                fd = fu;
                itype = 5;
            }
            2 | 3 => {
                let mut uniq = [fa, fb, fd, fe];
                uniq.sort_by(f64::total_cmp);
                let l = 1 + uniq.windows(2).filter(|w| w[0] != w[1]).count();
                if l == 4 {
                    let q11 = (d - e) * fd / (fe - fd);
                    let q21 = (b - d) * fb / (fd - fb);
                    let q31 = (a - b) * fa / (fb - fa);
                    let d21 = (b - d) * fd / (fd - fb);
                    let d31 = (a - b) * fb / (fb - fa);
                    let q22 = (d21 - q11) * fb / (fe - fb);
                    let q32 = (d31 - q21) * fa / (fd - fa);
                    let d32 = (d31 - q21) * fd / (fd - fa);
                    let q33 = (d32 - q22) * fa / (fe - fa);
                    c = a + q31 + q32 + q33;
                }
                if l < 4 || sign(c - a) * sign(c - b) > 0.0 {
                    let a0 = fa;
                    let a1 = (fb - fa) / (b - a);
                    let a2 = ((fd - fb) / (d - b) - a1) / (d - a);
                    c = a - a0 / a1;
                    if a2 != 0.0 {
                        for _ in 0..itype {
                            let pc = a0 + (a1 + a2 * (c - b)) * (c - a);
                            let pdc = a1 + a2 * (2.0 * c - a - b);
                            if pdc == 0.0 {
                                c = a - a0 / a1;
                                break;
                            }
                            c -= pc / pdc;
                        }
                    }
                }
                itype += 1;
            }
            4 => {
                c = u - 2.0 * (b - a) / (fb - fa) * fu;
                if (c - u).abs() > 0.5 * (b - a) {
                    c = 0.5 * (a + b);
                }
                itype = 5;
            }
            _ => {
                c = 0.5 * (a + b);
                itype = 2;
            }
        }

        // Keep c away from the bracket ends (NaN from degenerate interpolation bisects).
        let delta = 2.0 * 0.7 * (2.0 * u.abs() * macheps + tolx);
        if b - a <= 2.0 * delta || c.is_nan() {
            c = 0.5 * (a + b);
        } else {
            c = (a + delta).max((b - delta).min(c));
        }

        x = c;
        let fc = f(c)?;
        fval = fc;
        niter += 1;
        nfev += 1;

        if sign(fc - fa) * sign(fc - fb) >= 0.0 {
            fe = fc;
        } else {
            e = d;
            fe = fd;
        }

        if sign(fa) * sign(fc) < 0.0 {
            d = b;
            fd = fb;
            b = c;
            fb = fc;
        } else if sign(fb) * sign(fc) < 0.0 {
            d = a;
            fd = fa;
            a = c;
            fa = fc;
        } else if fc == 0.0 {
            a = c;
            b = c;
            fa = fc;
            fb = fc;
            info = 1;
            break;
        } else {
            return Err(Error::new("fzero: zero point is not bracketed"));
        }

        if fa.abs() < fb.abs() {
            u = a;
            fu = fa;
        } else {
            u = b;
            fu = fb;
        }
        if b - a <= 2.0 * (2.0 * u.abs() * macheps + tolx) {
            info = 1;
            break;
        }
        if itype == 5 && (b - a) <= mba {
            itype = 2;
        }
        if itype == 2 {
            mba = mu * (b - a);
        }
    }

    if info == 1 {
        if fa.abs() < fb.abs() {
            x = a;
            fval = fa;
        } else {
            x = b;
            fval = fb;
        }
        if b - a != 0.0 && ((fb - fa) / (b - a) / slope0).abs() > 1e6f64.max(0.5 / (macheps + tolx))
        {
            info = -5;
        }
    }
    Ok(ScalarResult {
        x,
        fval,
        exitflag: info,
        iterations: niter,
        func_count: nfev,
    })
}

/// Minimizes a scalar function on the closed interval `[a, b]`, like Octave `fminbnd`.
///
/// Uses Brent's method (Netlib `fmin`): golden-section search combined with
/// successive inverse parabolic interpolation, never evaluating closer than
/// `tol = 2*sqrt(eps)*|x| + TolX/3` to a previous point. Stops when
/// `|x - (a+b)/2| <= 2*tol - (b-a)/2`.
///
/// Defaults: `TolX = 1e-4`, `MaxIter = 500`, `MaxFunEvals = 500`. Exit flags: `1`
/// converged, `0` iteration/evaluation limit. `a` and `b` must be finite with `a <= b`.
pub fn fminbnd<F: FnMut(f64) -> Result<f64>>(
    mut f: F,
    a: f64,
    b: f64,
    opts: &OptimOptions,
) -> Result<ScalarResult> {
    if !a.is_finite() {
        return Err(Error::new(
            "fminbnd: endpoint A must be a finite floating point scalar",
        ));
    }
    if !b.is_finite() {
        return Err(Error::new(
            "fminbnd: endpoint B must be a finite floating point scalar",
        ));
    }
    if a > b {
        return Err(Error::new(
            "fminbnd: the lower bound cannot be greater than the upper one",
        ));
    }
    let tolx = opts.tol_x.unwrap_or(1e-4);
    let maxiter = opts.max_iter.unwrap_or(500);
    let maxfev = opts.max_fun_evals.unwrap_or(500);
    let (mut a, mut b) = (a, b);

    let mut info = 0;
    let mut niter = 0usize;
    let c = 0.5 * (3.0 - 5f64.sqrt());
    let mut v = a + c * (b - a);
    let mut w = v;
    let mut x = v;
    let mut e: f64 = 0.0;
    let mut d: f64 = 0.0;
    let mut fval = f(x)?;
    let (mut fv, mut fw) = (fval, fval);
    let mut nfev = 1usize;
    let sqrteps = f64::EPSILON.sqrt();

    while niter < maxiter && nfev < maxfev {
        let xm = 0.5 * (a + b);
        let tol = 2.0 * sqrteps * x.abs() + tolx / 3.0;
        if (x - xm).abs() <= 2.0 * tol - 0.5 * (b - a) {
            info = 1;
            break;
        }
        let mut golden = true;
        if e.abs() > tol {
            let mut r = (x - w) * (fval - fv);
            let mut q = (x - v) * (fval - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            p *= -sign(q);
            q = q.abs();
            r = e;
            e = d;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - x) && p < q * (b - x) {
                golden = false;
                d = p / q;
                let u = x + d;
                if (u - a).min(b - u) < 2.0 * tol {
                    d = tol * (sign(xm - x) + if xm == x { 1.0 } else { 0.0 });
                }
            }
        }
        if golden {
            e = if x >= xm { a - x } else { b - x };
            d = c * e;
        }
        let u = x + d.abs().max(tol) * (sign(d) + if d == 0.0 { 1.0 } else { 0.0 });
        let fu = f(u)?;
        niter += 1;
        nfev += 1;

        if fu < fval {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fval;
            x = u;
            fval = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    Ok(ScalarResult {
        x,
        fval,
        exitflag: info,
        iterations: niter,
        func_count: nfev,
    })
}

/// Unconstrained derivative-free minimization, like Octave `fminsearch`.
///
/// Uses the Nelder–Mead simplex method with the standard coefficients
/// (reflection 1, expansion 2, contraction 1/2, shrink 1/2; Lagarias et al. 1998).
/// The initial simplex perturbs each nonzero component of `x0` by 5% and each zero
/// component by `0.00025`. Iteration stops when every vertex is within `TolX` of the
/// best vertex (max-norm) and every function value is within `TolFun` of the best one.
/// NaN function values are treated as `+Inf`.
///
/// The closure always receives a matrix with the shape of `x0`, and the returned `x`
/// has that shape too. Defaults: `TolX = TolFun = 1e-4`,
/// `MaxIter = MaxFunEvals = 200*numel(x0)`. Exit flags: `1` converged, `0` limit reached.
pub fn fminsearch<F: FnMut(&Matrix) -> Result<f64>>(
    mut f: F,
    x0: &Matrix,
    opts: &OptimOptions,
) -> Result<VectorResult> {
    let shape = x0.dim();
    let n = x0.len();
    let tolx = opts.tol_x.unwrap_or(1e-4);
    let tolf = opts.tol_fun.unwrap_or(1e-4);
    let maxiter = opts.max_iter.unwrap_or(200 * n.max(1));
    let maxfev = opts.max_fun_evals.unwrap_or(200 * n.max(1));
    let mut eval = |v: &[f64]| f(&unflat(v.to_vec(), shape));

    let start = flat(x0);
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    let f0 = eval(&start)?;
    let mut nfev = 1usize;
    if n == 0 {
        return Ok(VectorResult {
            x: x0.clone(),
            fval: f0,
            exitflag: 1,
            iterations: 0,
            func_count: 1,
        });
    }
    simplex.push((start.clone(), f0));
    for j in 0..n {
        let mut y = start.clone();
        y[j] = if y[j] != 0.0 { 1.05 * y[j] } else { 0.00025 };
        let fy = eval(&y)?;
        nfev += 1;
        simplex.push((y, fy));
    }
    let sort = |s: &mut Vec<(Vec<f64>, f64)>| s.sort_by(|p, q| key(p.1).total_cmp(&key(q.1)));
    sort(&mut simplex);

    let mut niter = 1usize;
    let mut info = 0;
    loop {
        let best = &simplex[0];
        let fspread = simplex[1..]
            .iter()
            .map(|v| (v.1 - best.1).abs())
            .fold(
                0.0,
                |m: f64, d| if d.is_nan() { f64::INFINITY } else { m.max(d) },
            );
        let xspread = simplex[1..]
            .iter()
            .flat_map(|v| v.0.iter().zip(&best.0).map(|(p, q)| (p - q).abs()))
            .fold(0.0, f64::max);
        let fscale = 10.0 * eps_of(best.1);
        let xscale = 10.0 * eps_of(best.0.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        if fspread <= tolf.max(fscale) && xspread <= tolx.max(xscale) {
            info = 1;
            break;
        }
        if niter >= maxiter || nfev >= maxfev {
            break;
        }
        niter += 1;

        let centroid: Vec<f64> = (0..n)
            .map(|j| simplex[..n].iter().map(|v| v.0[j]).sum::<f64>() / n as f64)
            .collect();
        let worst = simplex[n].clone();
        let along = |t: f64| -> Vec<f64> {
            centroid
                .iter()
                .zip(&worst.0)
                .map(|(c, w)| c + t * (c - w))
                .collect()
        };
        let xr = along(1.0);
        let fr = eval(&xr)?;
        nfev += 1;
        let (f_best, f_second) = (key(simplex[0].1), key(simplex[n - 1].1));
        let mut shrink = false;
        if key(fr) < f_best {
            let xe = along(2.0);
            let fe = eval(&xe)?;
            nfev += 1;
            simplex[n] = if key(fe) < key(fr) {
                (xe, fe)
            } else {
                (xr, fr)
            };
        } else if key(fr) < f_second {
            simplex[n] = (xr, fr);
        } else if key(fr) < key(worst.1) {
            let xc = along(0.5);
            let fc = eval(&xc)?;
            nfev += 1;
            if key(fc) <= key(fr) {
                simplex[n] = (xc, fc);
            } else {
                shrink = true;
            }
        } else {
            let xcc = along(-0.5);
            let fcc = eval(&xcc)?;
            nfev += 1;
            if key(fcc) < key(worst.1) {
                simplex[n] = (xcc, fcc);
            } else {
                shrink = true;
            }
        }
        if shrink {
            let b = simplex[0].0.clone();
            for v in simplex.iter_mut().skip(1) {
                let y: Vec<f64> = b.iter().zip(&v.0).map(|(p, q)| p + 0.5 * (q - p)).collect();
                let fy = eval(&y)?;
                nfev += 1;
                *v = (y, fy);
            }
        }
        sort(&mut simplex);
    }
    let (xb, fb) = simplex.swap_remove(0);
    Ok(VectorResult {
        x: unflat(xb, shape),
        fval: fb,
        exitflag: info,
        iterations: niter,
        func_count: nfev,
    })
}

/// Spacing of floating-point numbers at `x` (Octave `eps(x)`).
fn eps_of(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax < f64::MIN_POSITIVE {
        return f64::from_bits(1);
    }
    2f64.powi(ax.log2().floor() as i32) * f64::EPSILON
}

/// Central-difference gradient of `f` at `x`.
fn fd_gradient<F: FnMut(&[f64]) -> Result<f64>>(
    f: &mut F,
    x: &[f64],
    nfev: &mut usize,
) -> Result<Vec<f64>> {
    let h0 = f64::EPSILON.cbrt();
    let mut g = vec![0.0; x.len()];
    let mut y = x.to_vec();
    for j in 0..x.len() {
        let h = h0 * x[j].abs().max(1.0);
        y[j] = x[j] + h;
        let fp = f(&y)?;
        y[j] = x[j] - h;
        let fm = f(&y)?;
        y[j] = x[j];
        *nfev += 2;
        g[j] = (fp - fm) / (2.0 * h);
    }
    Ok(g)
}

fn set_scaled_identity(h: &mut [Vec<f64>], scale: f64) {
    for (i, row) in h.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = if i == j { scale } else { 0.0 };
        }
    }
}

/// Unconstrained gradient-based minimization, like Octave `fminunc`.
///
/// Quasi-Newton BFGS method: the inverse Hessian approximation starts as the
/// identity (rescaled by `s'y / y'y` before the first update) and is updated with the
/// BFGS formula whenever the curvature condition `s'y > 0` holds. Gradients are
/// approximated by central finite differences, and each step uses a backtracking
/// line search (safeguarded quadratic interpolation) enforcing the Armijo
/// sufficient-decrease condition. Non-finite trial values are rejected by the line search.
///
/// The closure receives matrices with the shape of `x0`. Defaults: `TolX = 1e-6`,
/// `TolFun = 1e-6`, `MaxIter = 400`, `MaxFunEvals = Inf`. Exit flags: `1` gradient
/// infinity norm `<= TolFun*(1+|f|)`, `2` relative step `<= TolX`, `3` relative change
/// in `f` `<= TolFun`, `0` limit reached, `-3` no descent step could be found.
/// Returns an error if `f(x0)` is not finite.
pub fn fminunc<F: FnMut(&Matrix) -> Result<f64>>(
    mut f: F,
    x0: &Matrix,
    opts: &OptimOptions,
) -> Result<VectorResult> {
    let shape = x0.dim();
    let n = x0.len();
    let tolx = opts.tol_x.unwrap_or(1e-6);
    let tolf = opts.tol_fun.unwrap_or(1e-6);
    let maxiter = opts.max_iter.unwrap_or(400);
    let maxfev = opts.max_fun_evals.unwrap_or(usize::MAX);
    let mut eval = |v: &[f64]| f(&unflat(v.to_vec(), shape));

    let mut x = flat(x0);
    let mut fx = eval(&x)?;
    let mut nfev = 1usize;
    if !fx.is_finite() {
        return Err(Error::new("fminunc: initial function value is not finite"));
    }
    let done = |x: Vec<f64>, fval, exitflag, iterations, func_count| VectorResult {
        x: unflat(x, shape),
        fval,
        exitflag,
        iterations,
        func_count,
    };
    if n == 0 {
        return Ok(done(x, fx, 1, 0, nfev));
    }
    let mut h = vec![vec![0.0; n]; n];
    set_scaled_identity(&mut h, 1.0);
    let mut h_is_identity = true;
    let mut first_update = true;
    let mut g = fd_gradient(&mut eval, &x, &mut nfev)?;
    let mut niter = 0usize;

    loop {
        if norm_inf(&g) <= tolf * (1.0 + fx.abs()) {
            return Ok(done(x, fx, 1, niter, nfev));
        }
        if niter >= maxiter || nfev >= maxfev {
            return Ok(done(x, fx, 0, niter, nfev));
        }
        let mut p: Vec<f64> = h.iter().map(|row| -dotv(row, &g)).collect();
        let mut slope = dotv(&g, &p);
        if slope >= 0.0 || slope.is_nan() {
            set_scaled_identity(&mut h, 1.0);
            h_is_identity = true;
            p = g.iter().map(|v| -v).collect();
            slope = dotv(&g, &p);
        }
        let mut alpha = 1.0;
        let mut accepted = None;
        for _ in 0..60 {
            let xt: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + alpha * b).collect();
            let ft = eval(&xt)?;
            nfev += 1;
            if ft.is_finite() && ft <= fx + 1e-4 * alpha * slope {
                accepted = Some((xt, ft));
                break;
            }
            if nfev >= maxfev {
                return Ok(done(x, fx, 0, niter, nfev));
            }
            alpha *= if ft.is_finite() {
                // Minimizer of the quadratic through f(0), f'(0) and f(alpha), safeguarded.
                let q = -slope * alpha / (2.0 * (ft - fx - slope * alpha));
                (q / alpha).clamp(0.1, 0.5)
            } else {
                0.1
            };
        }
        let Some((xn, fnew)) = accepted else {
            if !h_is_identity {
                set_scaled_identity(&mut h, 1.0);
                h_is_identity = true;
                first_update = true;
                continue;
            }
            return Ok(done(x, fx, -3, niter, nfev));
        };
        niter += 1;
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let gn = fd_gradient(&mut eval, &xn, &mut nfev)?;
        let y: Vec<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
        let fold = fx;
        let xnorm = norm2(&x);
        x = xn;
        fx = fnew;
        g = gn;
        if norm_inf(&g) <= tolf * (1.0 + fx.abs()) {
            return Ok(done(x, fx, 1, niter, nfev));
        }
        if norm2(&s) <= tolx * (tolx + xnorm) {
            return Ok(done(x, fx, 2, niter, nfev));
        }
        if (fold - fx).abs() <= tolf * fold.abs() {
            return Ok(done(x, fx, 3, niter, nfev));
        }
        let sy = dotv(&s, &y);
        if sy > 1e-12 * norm2(&s) * norm2(&y) {
            if first_update {
                set_scaled_identity(&mut h, sy / dotv(&y, &y));
                first_update = false;
            }
            // H+ = (I - rho s y') H (I - rho y s') + rho s s', with H symmetric.
            let rho = 1.0 / sy;
            let hy: Vec<f64> = h.iter().map(|row| dotv(row, &y)).collect();
            let yhy = dotv(&y, &hy);
            for i in 0..n {
                for j in 0..n {
                    h[i][j] += -rho * (s[i] * hy[j] + hy[i] * s[j])
                        + (rho * rho * yhy + rho) * s[i] * s[j];
                }
            }
            h_is_identity = false;
        }
    }
}

/// Solves a nonlinear system `f(x) = 0`, like Octave `fsolve`.
///
/// Uses the Levenberg–Marquardt method on `||f(x)||^2` with Marquardt diagonal
/// scaling: each step solves `(J'J + λ·diag(J'J)) δ = -J'f`, accepting the step and
/// shrinking `λ` when the sum of squares decreases and growing `λ` otherwise. The
/// Jacobian `J` is formed by forward differences with step
/// `sqrt(eps)*max(|x_j|, 1)`. Rectangular (over/under-determined) systems are allowed.
///
/// The closure receives matrices with the shape of `x0`; `fval` keeps the shape the
/// closure returns, and every call must return the same number of elements.
/// Defaults: `TolX = 1e-6`, `TolFun = 1e-6`, `MaxIter = 400`, `MaxFunEvals = Inf`.
/// Exit flags: `1` `max|f| <= TolFun`, `2` relative step `<= TolX`, `0` limit reached,
/// `-3` no step reduces the residual (stuck).
pub fn fsolve<F: FnMut(&Matrix) -> Result<Matrix>>(
    mut f: F,
    x0: &Matrix,
    opts: &OptimOptions,
) -> Result<SystemResult> {
    let shape = x0.dim();
    let n = x0.len();
    let tolx = opts.tol_x.unwrap_or(1e-6);
    let tolf = opts.tol_fun.unwrap_or(1e-6);
    let maxiter = opts.max_iter.unwrap_or(400);
    let maxfev = opts.max_fun_evals.unwrap_or(usize::MAX);

    let mut x = flat(x0);
    let fm0 = f(x0)?;
    let fshape = fm0.dim();
    let m = fm0.len();
    let mut fv = flat(&fm0);
    let mut nfev = 1usize;
    let mut eval = |v: &[f64], nfev: &mut usize| -> Result<Vec<f64>> {
        let r = f(&unflat(v.to_vec(), shape))?;
        *nfev += 1;
        if r.len() != m {
            return Err(Error::new(
                "fsolve: function returned a result of inconsistent size",
            ));
        }
        Ok(flat(&r))
    };
    let done = |x: Vec<f64>, fv: Vec<f64>, exitflag, iterations, func_count| SystemResult {
        x: unflat(x, shape),
        fval: unflat(fv, fshape),
        exitflag,
        iterations,
        func_count,
    };
    let ss = |v: &[f64]| v.iter().map(|t| t * t).sum::<f64>();
    let mut fss = ss(&fv);
    if norm_inf(&fv) <= tolf {
        return Ok(done(x, fv, 1, 0, nfev));
    }
    if n == 0 {
        return Ok(done(x, fv, -3, 0, nfev));
    }

    let mut lambda = 1e-3;
    let mut niter = 0usize;
    loop {
        if niter >= maxiter || nfev >= maxfev {
            return Ok(done(x, fv, 0, niter, nfev));
        }
        // Forward-difference Jacobian stored by columns: jac[j][i] = df_i/dx_j.
        let mut jac = Vec::with_capacity(n);
        let mut y = x.clone();
        for j in 0..n {
            let h = f64::EPSILON.sqrt() * x[j].abs().max(1.0);
            y[j] = x[j] + h;
            let fp = eval(&y, &mut nfev)?;
            y[j] = x[j];
            jac.push(
                fp.iter()
                    .zip(&fv)
                    .map(|(a, b)| (a - b) / h)
                    .collect::<Vec<f64>>(),
            );
        }
        let mut jtj = Matrix::zeros((n, n));
        for i in 0..n {
            for j in 0..=i {
                let v = dotv(&jac[i], &jac[j]);
                jtj[[i, j]] = v;
                jtj[[j, i]] = v;
            }
        }
        let neg_grad = crate::col(jac.iter().map(|c| -dotv(c, &fv)).collect());
        let scale: Vec<f64> = (0..n)
            .map(|i| if jtj[[i, i]] > 0.0 { jtj[[i, i]] } else { 1.0 })
            .collect();

        let (delta, xt, ft, fts) = loop {
            let mut a = jtj.clone();
            for i in 0..n {
                a[[i, i]] += lambda * scale[i];
            }
            let delta = match crate::linalg::solve(&a, &neg_grad) {
                Ok(d) if d.iter().all(|v| v.is_finite()) => d.iter().copied().collect::<Vec<f64>>(),
                _ => {
                    lambda *= 10.0;
                    if lambda > 1e16 {
                        return Ok(done(x, fv, -3, niter, nfev));
                    }
                    continue;
                }
            };
            let xt: Vec<f64> = x.iter().zip(&delta).map(|(a, b)| a + b).collect();
            let ft = eval(&xt, &mut nfev)?;
            let fts = ss(&ft);
            if fts.is_finite() && fts < fss {
                lambda = (lambda / 10.0).max(1e-12);
                break (delta, xt, ft, fts);
            }
            lambda *= 10.0;
            if lambda > 1e16 {
                return Ok(done(x, fv, -3, niter, nfev));
            }
            if nfev >= maxfev {
                return Ok(done(x, fv, 0, niter, nfev));
            }
        };
        niter += 1;
        let xnorm = norm2(&x);
        x = xt;
        fv = ft;
        fss = fts;
        if norm_inf(&fv) <= tolf {
            return Ok(done(x, fv, 1, niter, nfev));
        }
        if norm2(&delta) <= tolx * (tolx + xnorm) {
            return Ok(done(x, fv, 2, niter, nfev));
        }
    }
}

/// Least-squares solution of `a(:, cols) * z ≈ b` by Householder QR. Numerically
/// dependent columns get a zero coefficient.
fn lstsq_cols(a: &Matrix, b: &[f64], cols: &[usize]) -> Vec<f64> {
    let m = a.nrows();
    let k = cols.len();
    let mut r: Vec<Vec<f64>> = cols.iter().map(|&j| a.column(j).to_vec()).collect();
    let mut qtb = b.to_vec();
    let scale = r.iter().map(|c| norm2(c)).fold(0.0, f64::max);
    let mut row = 0;
    let mut pivots = Vec::new();
    for j in 0..k {
        if row >= m {
            break;
        }
        let alpha = norm2(&r[j][row..]);
        if alpha <= 1e-13 * scale {
            continue;
        }
        let alpha = if r[j][row] > 0.0 { -alpha } else { alpha };
        let mut v: Vec<f64> = r[j][row..].to_vec();
        v[0] -= alpha;
        let vv = dotv(&v, &v);
        if vv > 0.0 {
            for col in r.iter_mut().skip(j) {
                let t = 2.0 * dotv(&v, &col[row..]) / vv;
                col[row..]
                    .iter_mut()
                    .zip(&v)
                    .for_each(|(c, vi)| *c -= t * vi);
            }
            let t = 2.0 * dotv(&v, &qtb[row..]) / vv;
            qtb[row..]
                .iter_mut()
                .zip(&v)
                .for_each(|(c, vi)| *c -= t * vi);
        }
        pivots.push((j, row));
        row += 1;
    }
    let mut z = vec![0.0; k];
    for idx in (0..pivots.len()).rev() {
        let (j, rw) = pivots[idx];
        let s: f64 = pivots[idx + 1..]
            .iter()
            .map(|&(l, _)| r[l][rw] * z[l])
            .sum();
        z[j] = (qtb[rw] - s) / r[j][rw];
    }
    z
}

/// Non-negative linear least squares, like Octave `lsqnonneg`.
///
/// Minimizes `||c*x - d||_2` subject to `x >= 0` with the Lawson–Hanson active-set
/// algorithm: variables move from the active (zero) set to the passive set while
/// the dual vector `w = c'(d - c*x)` has an entry above the tolerance
/// `10*eps*norm(c,1)*max(size(c))`; each passive-set least-squares subproblem is
/// solved by Householder QR, interpolating back to the feasible region whenever a
/// passive variable would become non-positive.
///
/// Returns `(x, resnorm, residual)` where `x` is an `n x 1` column, `resnorm` is
/// the squared 2-norm of the residual and `residual = d - c*x` (an `m x 1` column).
/// `d` must be a vector with `rows(c)` elements.
pub fn lsqnonneg(c: &Matrix, d: &Matrix) -> Result<(Matrix, f64, Matrix)> {
    let (m, n) = c.dim();
    if d.len() != m || (m > 0 && d.nrows() != 1 && d.ncols() != 1) {
        return Err(Error::new(format!(
            "lsqnonneg: D must be a vector with {m} elements (rows of C)"
        )));
    }
    let dv = flat(d);
    let resid = |x: &[f64]| -> Vec<f64> {
        (0..m)
            .map(|i| dv[i] - (0..n).map(|j| c[[i, j]] * x[j]).sum::<f64>())
            .collect()
    };
    let dual = |r: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| (0..m).map(|i| c[[i, j]] * r[i]).sum())
            .collect()
    };
    let norm1 = (0..n)
        .map(|j| c.column(j).iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let tol = 10.0 * f64::EPSILON * norm1 * m.max(n) as f64;

    let mut x = vec![0.0; n];
    let mut passive = vec![false; n];
    let mut r = resid(&x);
    let mut w = dual(&r);
    for _ in 0..3 * n + 10 {
        let cand = (0..n)
            .filter(|&j| !passive[j] && w[j] > tol)
            .max_by(|&i, &j| w[i].total_cmp(&w[j]));
        let Some(t) = cand else { break };
        passive[t] = true;
        for _ in 0..3 * n + 10 {
            let pidx: Vec<usize> = (0..n).filter(|&j| passive[j]).collect();
            let zp = lstsq_cols(c, &dv, &pidx);
            let mut z = vec![0.0; n];
            for (&j, &v) in pidx.iter().zip(&zp) {
                z[j] = v;
            }
            if pidx.iter().all(|&j| z[j] > tol) {
                x = z;
                break;
            }
            let alpha = pidx
                .iter()
                .filter(|&&j| z[j] <= tol)
                .map(|&j| x[j] / (x[j] - z[j]))
                .filter(|a| a.is_finite())
                .fold(f64::INFINITY, f64::min);
            let alpha = if alpha.is_finite() { alpha } else { 0.0 };
            for j in 0..n {
                x[j] += alpha * (z[j] - x[j]);
            }
            for &j in &pidx {
                if x[j] <= tol {
                    passive[j] = false;
                    x[j] = 0.0;
                }
            }
            if !passive.iter().any(|&p| p) {
                break;
            }
        }
        r = resid(&x);
        w = dual(&r);
    }
    let resnorm = r.iter().map(|v| v * v).sum();
    Ok((crate::col(x), resnorm, crate::col(r)))
}

/// The final `fzero` bracket `[a b]` with function values `[fa fb]`, from the root `x`
/// (`fx = f(x)`) and the evaluated points: the root itself when it is exact, otherwise the
/// root and the nearest evaluated point with the opposite sign (NaN when there is none).
pub fn fzero_bracket(x: f64, fx: f64, evals: &[(f64, f64)]) -> ([f64; 2], [f64; 2]) {
    if fx == 0.0 {
        return ([x, x], [fx, fx]);
    }
    let other = evals
        .iter()
        .filter(|(_, y)| y.signum() != fx.signum() && !y.is_nan())
        .min_by(|p, q| (p.0 - x).abs().partial_cmp(&(q.0 - x).abs()).unwrap_or(std::cmp::Ordering::Equal));
    match other {
        Some(&(o, fo)) if o < x => ([o, x], [fo, fx]),
        Some(&(o, fo)) => ([x, o], [fx, fo]),
        None => ([f64::NAN; 2], [f64::NAN; 2]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{col, row, scalar};

    #[test]
    fn fzero_bracket_picks_nearest_sign_change() {
        assert_eq!(fzero_bracket(1.0, 0.0, &[]), ([1.0, 1.0], [0.0, 0.0]));
        let evals = [(0.0, -1.0), (2.0, 3.0), (1.5, 0.5), (0.8, -0.1)];
        assert_eq!(fzero_bracket(1.0, 0.1, &evals), ([0.8, 1.0], [-0.1, 0.1]));
        assert_eq!(fzero_bracket(1.0, -0.1, &evals), ([1.0, 1.5], [-0.1, 0.5]));
        assert!(fzero_bracket(1.0, 0.1, &[(2.0, 1.0)]).0[0].is_nan());
    }

    fn opts() -> OptimOptions {
        OptimOptions::default()
    }

    fn fail<T>() -> Result<T> {
        Err(Error::new("boom"))
    }

    #[test]
    fn fzero_bracket_and_search() {
        let r = fzero(|x| Ok(x.cos() - x), &[0.0, 1.0], &opts()).unwrap();
        assert!((r.x - 0.739_085_133_215_160_6).abs() < 1e-14);
        assert_eq!(r.exitflag, 1);
        let r = fzero(|x| Ok(x * x - 2.0), &[0.0, 2.0], &opts()).unwrap();
        assert!((r.x - 2f64.sqrt()).abs() < 1e-15);
        let r = fzero(|x| Ok(x.cos()), &[1.0], &opts()).unwrap();
        assert!((r.x - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
        assert!(r.func_count > r.iterations);
        assert_eq!(fzero(Ok, &[0.0], &opts()).unwrap().x, 0.0);
        assert!((fzero(|x| Ok(x + 1.0), &[0.0], &opts()).unwrap().x + 1.0).abs() < 1e-15);
    }

    #[test]
    fn fzero_failures_and_limits() {
        let e = fzero(|x| Ok(x * x + 1.0), &[0.0, 1.0], &opts()).unwrap_err();
        assert_eq!(e.0, "fzero: not a valid initial bracketing");
        let r = fzero(|x| Ok(x * x + 1.0), &[1.0], &opts()).unwrap();
        assert_eq!(r.exitflag, -6);
        assert!(r.x.is_nan());
        let o = OptimOptions {
            max_iter: Some(1),
            ..opts()
        };
        assert_eq!(
            fzero(|x| Ok(x.sin()), &[-2.0, 1.0], &o).unwrap().exitflag,
            0
        );
        assert_eq!(
            fzero(|x| Ok(1.0 / x), &[-1.0, 2.0], &opts())
                .unwrap()
                .exitflag,
            -5
        );
        let mut calls = 0;
        let e = fzero(
            |x| {
                calls += 1;
                if calls > 3 {
                    fail()
                } else {
                    Ok(x.powi(3) - 0.3)
                }
            },
            &[0.0, 1.0],
            &opts(),
        );
        assert_eq!(e.unwrap_err().0, "boom");
    }

    #[test]
    fn fminbnd_problems() {
        let r = fminbnd(|x| Ok(x.cos()), 3.0, 4.0, &opts()).unwrap();
        assert!((r.x - std::f64::consts::PI).abs() < 1e-4);
        assert_eq!(r.exitflag, 1);
        let o = OptimOptions {
            tol_x: Some(0.0),
            ..opts()
        };
        let r = fminbnd(|x| Ok(x.cos()), 1.5, 4.5, &o).unwrap();
        assert!((r.x - std::f64::consts::PI).abs() < 10.0 * f64::EPSILON.sqrt());
        let step = |x: f64| Ok(if x > 0.3 { 1.0 } else { 0.0 });
        assert!(fminbnd(step, 0.0, 1.0, &opts()).unwrap().x < 0.3);
        assert_eq!(fminbnd(|x| Ok(x.sin()), 0.0, 0.0, &opts()).unwrap().x, 0.0);
        assert!(fminbnd(Ok, 2.0, 1.0, &opts()).is_err());
        assert_eq!(
            fminbnd(|_| fail(), 0.0, 1.0, &opts()).unwrap_err().0,
            "boom"
        );
        let o = OptimOptions {
            max_iter: Some(2),
            ..opts()
        };
        assert_eq!(fminbnd(|x| Ok(x.cos()), 3.0, 4.0, &o).unwrap().exitflag, 0);
    }

    fn rosen(x: &Matrix) -> Result<f64> {
        let (a, b) = (x[[0, 0]], x[[0, 1]]);
        Ok(100.0 * (b - a * a).powi(2) + (1.0 - a).powi(2))
    }

    #[test]
    fn fminsearch_rosenbrock_and_shape() {
        let r = fminsearch(rosen, &row(vec![-1.2, 1.0]), &opts()).unwrap();
        assert_eq!(r.exitflag, 1);
        assert_eq!(r.x.dim(), (1, 2));
        assert!((r.x[[0, 0]] - 1.0).abs() < 1e-3 && (r.x[[0, 1]] - 1.0).abs() < 1e-3);
        let r = fminsearch(
            |x| {
                assert_eq!(x.dim(), (2, 1));
                Ok((x[[0, 0]] - 5.0).powi(2) + (x[[1, 0]] - 8.0).powi(4))
            },
            &col(vec![0.0, 0.0]),
            &opts(),
        )
        .unwrap();
        assert!((r.x[[0, 0]] - 5.0).abs() < 1e-2 && (r.x[[1, 0]] - 8.0).abs() < 0.1);
        let nan_left = |x: &Matrix| {
            Ok(if x[[0, 0]] < 0.0 {
                f64::NAN
            } else {
                (x[[0, 0]] - 2.0).powi(2)
            })
        };
        let r = fminsearch(nan_left, &col(vec![1.0]), &opts()).unwrap();
        assert!((r.x[[0, 0]] - 2.0).abs() < 1e-3);
        let o = OptimOptions {
            max_fun_evals: Some(10),
            ..opts()
        };
        assert_eq!(
            fminsearch(rosen, &row(vec![-1.2, 1.0]), &o)
                .unwrap()
                .exitflag,
            0
        );
        assert_eq!(
            fminsearch(|_| fail(), &row(vec![1.0]), &opts())
                .unwrap_err()
                .0,
            "boom"
        );
    }

    #[test]
    fn fminunc_rosenbrock() {
        let r = fminunc(rosen, &row(vec![-1.2, 1.0]), &opts()).unwrap();
        assert!(r.exitflag > 0, "{r:?}");
        assert_eq!(r.x.dim(), (1, 2));
        assert!(
            (r.x[[0, 0]] - 1.0).abs() < 1e-5 && (r.x[[0, 1]] - 1.0).abs() < 1e-5,
            "{r:?}"
        );
        let quad = |x: &Matrix| Ok(x.iter().map(|v| (v - 3.0).powi(2)).sum());
        let r = fminunc(quad, &col(vec![0.0, 1.0, 2.0]), &opts()).unwrap();
        assert!(r.x.iter().all(|v| (v - 3.0).abs() < 1e-6), "{r:?}");
        let mut n = 0;
        let e = fminunc(
            |x| {
                n += 1;
                if n > 5 { fail() } else { rosen(x) }
            },
            &row(vec![-1.2, 1.0]),
            &opts(),
        );
        assert_eq!(e.unwrap_err().0, "boom");
    }

    #[test]
    fn fsolve_systems() {
        let sys = |x: &Matrix| -> Result<Matrix> {
            let (a, b) = (x[[0, 0]], x[[1, 0]]);
            Ok(col(vec![a * a + b * b - 4.0, a - b]))
        };
        let r = fsolve(sys, &col(vec![1.0, 0.5]), &opts()).unwrap();
        assert_eq!(r.exitflag, 1);
        let s2 = 2f64.sqrt();
        assert!((r.x[[0, 0]] - s2).abs() < 1e-6 && (r.x[[1, 0]] - s2).abs() < 1e-6);
        assert_eq!(r.fval.dim(), (2, 1));
        let exp_sys = |x: &Matrix| {
            let (a, b) = (x[[0, 0]], x[[0, 1]]);
            Ok(row(vec![
                2.0 * a - b - (-a).exp(),
                -a + 2.0 * b - (-b).exp(),
            ]))
        };
        let r = fsolve(exp_sys, &row(vec![-5.0, -5.0]), &opts()).unwrap();
        assert_eq!(r.exitflag, 1);
        assert_eq!((r.x.dim(), r.fval.dim()), ((1, 2), (1, 2)));
        assert!((r.x[[0, 0]] - 0.567_143_290_409_8).abs() < 1e-5);
        let r = fsolve(
            |x| Ok(scalar(x[[0, 0]] * x[[0, 0]] + 1.0)),
            &scalar(1.0),
            &opts(),
        )
        .unwrap();
        assert!(r.exitflag != 1);
        let mut k = 0;
        let e = fsolve(
            |x| {
                k += 1;
                if k > 2 { fail() } else { sys(x) }
            },
            &col(vec![1.0, 0.5]),
            &opts(),
        );
        assert_eq!(e.unwrap_err().0, "boom");
        let bad = fsolve(
            |x| {
                Ok(if x[[0, 0]] == 1.0 {
                    scalar(1.0)
                } else {
                    col(vec![1.0, 2.0])
                })
            },
            &scalar(1.0),
            &opts(),
        );
        assert!(bad.is_err());
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn lsqnonneg_known_example() {
        let c = crate::from_rows(vec![
            vec![0.0372, 0.2869],
            vec![0.6861, 0.7071],
            vec![0.6233, 0.6245],
            vec![0.6344, 0.6170],
        ])
        .unwrap();
        let d = col(vec![0.8587, 0.1781, 0.0747, 0.8405]);
        let (x, resnorm, resid) = lsqnonneg(&c, &d).unwrap();
        assert!(
            x[[0, 0]].abs() < 1e-12 && (x[[1, 0]] - 0.6929).abs() < 1e-4,
            "{x:?}"
        );
        assert!((resnorm - 0.8315).abs() < 1e-4, "{resnorm}");
        assert_eq!(resid.dim(), (4, 1));
        let eye = crate::from_rows(vec![vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
        let (x, resnorm, _) = lsqnonneg(&eye, &col(vec![2.0, -3.0])).unwrap();
        assert!(
            (x[[0, 0]] - 2.0).abs() < 1e-12 && x[[1, 0]] == 0.0 && (resnorm - 9.0).abs() < 1e-12
        );
        assert!(lsqnonneg(&c, &col(vec![1.0])).is_err());
        let dup = crate::from_rows(vec![
            vec![1.0, 1.0, 0.0],
            vec![1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0],
        ])
        .unwrap();
        let (x, resnorm, _) = lsqnonneg(&dup, &col(vec![1.0, 3.0, 2.0])).unwrap();
        assert!(x.iter().all(|&v| v >= 0.0) && resnorm < 1e-20, "{x:?}");
    }
}
