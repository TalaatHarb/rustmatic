//! Mathematical programming: linear programming (`glpk`), quadratic programming (`qp`,
//! `pqpnonneg`), nonlinear programming (`sqp`), linear least squares (`ols`, `gls`,
//! `lscov`) and orthogonal collocation weights (`colloc`).
//!
//! All solvers are dense and self-contained: the LP solver is a two-phase tableau simplex
//! with Bland's anti-cycling rule (plus branch and bound for integer variables), the QP
//! solver is a primal active-set method working in the null space of the active
//! constraints, and `sqp` is a damped-BFGS sequential quadratic programming method with an
//! L1 merit line search that uses the QP solver for its subproblems.

use ndarray::{Array1, Axis};

use crate::{Error, Matrix, Result};

type Vector = Array1<f64>;

// ---------------------------------------------------------------------------------------
// Small dense helpers
// ---------------------------------------------------------------------------------------

/// Column-major flattening (Octave's `x(:)`).
fn flat(m: &Matrix) -> Vector {
    m.t().iter().copied().collect()
}

fn to_col(v: &Vector) -> Matrix {
    Matrix::from_shape_vec((v.len(), 1), v.to_vec()).expect("column shape")
}

fn norm2(v: &Vector) -> f64 {
    v.dot(v).sqrt()
}

fn is_vector(m: &Matrix) -> bool {
    m.nrows() == 1 || m.ncols() == 1
}

fn too_many(name: &str) -> Error {
    Error::new(format!("{name}: function called with too many outputs"))
}

/// Stacks the rows of `parts` (all with `n` columns) into one matrix.
fn vstack(parts: &[&Matrix], n: usize) -> Matrix {
    let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
    if views.is_empty() {
        return Matrix::zeros((0, n));
    }
    ndarray::concatenate(Axis(0), &views).expect("row stacking with equal widths")
}

/// Cyclic Jacobi eigen-decomposition of the symmetric part of `a`.
/// Returns the eigenvalues and the orthonormal eigenvectors (as columns).
fn sym_eig(a: &Matrix) -> (Vector, Matrix) {
    let n = a.nrows();
    let mut m = (a + &a.t()) * 0.5;
    let mut v = Matrix::eye(n);
    for _ in 0..100 {
        let mut off = 0.0;
        let mut total = 0.0;
        for i in 0..n {
            for j in 0..n {
                total += m[[i, j]] * m[[i, j]];
                if i != j {
                    off += m[[i, j]] * m[[i, j]];
                }
            }
        }
        if off <= 1e-30 * total || off == 0.0 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[[p, q]];
                if apq == 0.0 {
                    continue;
                }
                let theta = (m[[q, q]] - m[[p, p]]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (m[[k, p]], m[[k, q]]);
                    m[[k, p]] = c * x - s * y;
                    m[[k, q]] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (m[[p, k]], m[[q, k]]);
                    m[[p, k]] = c * x - s * y;
                    m[[q, k]] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (v[[k, p]], v[[k, q]]);
                    v[[k, p]] = c * x - s * y;
                    v[[k, q]] = s * x + c * y;
                }
            }
        }
    }
    ((0..n).map(|i| m[[i, i]]).collect(), v)
}

/// Thin SVD by one-sided (Hestenes) Jacobi: `a = U diag(s) V'` with `k = min(m, n)`.
fn svd(a: &Matrix) -> (Matrix, Vector, Matrix) {
    let (m, n) = a.dim();
    if m < n {
        let (u, s, v) = svd(&a.t().to_owned());
        return (v, s, u);
    }
    let mut w = a.clone();
    let mut v = Matrix::eye(n);
    for _ in 0..100 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    alpha += w[[i, p]] * w[[i, p]];
                    beta += w[[i, q]] * w[[i, q]];
                    gamma += w[[i, p]] * w[[i, q]];
                }
                if gamma == 0.0 || gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..m {
                    let (x, y) = (w[[i, p]], w[[i, q]]);
                    w[[i, p]] = c * x - s * y;
                    w[[i, q]] = s * x + c * y;
                }
                for i in 0..n {
                    let (x, y) = (v[[i, p]], v[[i, q]]);
                    v[[i, p]] = c * x - s * y;
                    v[[i, q]] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let s: Vector = (0..n).map(|j| w.column(j).dot(&w.column(j)).sqrt()).collect();
    let mut u = w;
    for j in 0..n {
        if s[j] > 0.0 {
            u.column_mut(j).mapv_inplace(|x| x / s[j]);
        }
    }
    (u, s, v)
}

fn svd_tol(a: &Matrix, s: &Vector) -> f64 {
    let smax = s.iter().copied().fold(0.0, f64::max);
    a.nrows().max(a.ncols()) as f64 * smax * f64::EPSILON
}

/// Moore–Penrose pseudo-inverse via the SVD.
fn pinv(a: &Matrix) -> Matrix {
    let (m, n) = a.dim();
    if m == 0 || n == 0 {
        return Matrix::zeros((n, m));
    }
    let (u, s, v) = svd(a);
    let tol = svd_tol(a, &s);
    let mut out = Matrix::zeros((n, m));
    for k in 0..s.len() {
        if s[k] > tol {
            for i in 0..n {
                for j in 0..m {
                    out[[i, j]] += v[[i, k]] * u[[j, k]] / s[k];
                }
            }
        }
    }
    out
}

fn rank(a: &Matrix) -> usize {
    if a.is_empty() {
        return 0;
    }
    let (_, s, _) = svd(a);
    let tol = svd_tol(a, &s);
    s.iter().filter(|&&x| x > tol).count()
}

/// Orthonormal basis of the null space of `a` (rows are constraints), `n x (n - rank)`.
fn null_space(a: &Matrix) -> Matrix {
    let n = a.ncols();
    if a.nrows() == 0 {
        return Matrix::eye(n);
    }
    let proj = Matrix::eye(n) - pinv(a).dot(a);
    let (vals, vecs) = sym_eig(&proj);
    let keep: Vec<usize> = (0..n).filter(|&i| vals[i] > 0.5).collect();
    vecs.select(Axis(1), &keep)
}

/// Lower Cholesky factor `L` with `a = L L'`, or `None` if `a` is not positive definite.
fn chol_lower(a: &Matrix) -> Option<Matrix> {
    let n = a.nrows();
    let mut l = Matrix::zeros((n, n));
    for j in 0..n {
        let s = a[[j, j]] - (0..j).map(|k| l[[j, k]] * l[[j, k]]).sum::<f64>();
        if s <= 0.0 || !s.is_finite() {
            return None;
        }
        l[[j, j]] = s.sqrt();
        for i in j + 1..n {
            let t = a[[i, j]] - (0..j).map(|k| l[[i, k]] * l[[j, k]]).sum::<f64>();
            l[[i, j]] = t / l[[j, j]];
        }
    }
    Some(l)
}

/// Solves `l * x = b` for lower-triangular `l`.
fn lower_solve(l: &Matrix, b: &Matrix) -> Matrix {
    let n = l.nrows();
    let mut x = b.clone();
    for c in 0..x.ncols() {
        for i in 0..n {
            let s: f64 = (0..i).map(|k| l[[i, k]] * x[[k, c]]).sum();
            x[[i, c]] = (x[[i, c]] - s) / l[[i, i]];
        }
    }
    x
}

/// Solves a square system, falling back to the minimum-norm least-squares solution when
/// the matrix is singular.
fn solve_or_pinv(a: &Matrix, b: &Matrix) -> Matrix {
    crate::linalg::solve(a, b).unwrap_or_else(|_| pinv(a).dot(b))
}

/// Decodes a matrix of character codes (how strings reach numeric dispatch) into a string.
fn decode_str(m: &Matrix) -> Option<String> {
    m.t()
        .iter()
        .map(|&v| {
            if v.fract() == 0.0 && (1.0..=127.0).contains(&v) {
                Some(v as u8 as char)
            } else {
                None
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------
// Linear programming
// ---------------------------------------------------------------------------------------

const LP_TOL: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq)]
enum LpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    IterLimit,
}

struct LpOut {
    status: LpStatus,
    x: Vec<f64>,
    lambda: Vec<f64>,
}

fn pivot(t: &mut [Vec<f64>], r: &mut [f64], pr: usize, pc: usize) {
    let piv = t[pr][pc];
    for v in t[pr].iter_mut() {
        *v /= piv;
    }
    let prow = t[pr].clone();
    for (i, row) in t.iter_mut().enumerate() {
        if i == pr {
            continue;
        }
        let f = row[pc];
        if f != 0.0 {
            for (v, p) in row.iter_mut().zip(&prow) {
                *v -= f * p;
            }
            row[pc] = 0.0;
        }
    }
    let f = r[pc];
    if f != 0.0 {
        for (v, p) in r.iter_mut().zip(&prow) {
            *v -= f * p;
        }
        r[pc] = 0.0;
    }
}

/// Primal simplex iterations with Bland's rule; only columns `< allowed` may enter.
fn run_simplex(
    t: &mut [Vec<f64>],
    basis: &mut [usize],
    r: &mut [f64],
    allowed: usize,
    max_iter: usize,
) -> LpStatus {
    let rhs = r.len() - 1;
    for _ in 0..max_iter {
        let Some(e) = (0..allowed).find(|&j| r[j] < -LP_TOL) else {
            return LpStatus::Optimal;
        };
        let mut best: Option<(usize, f64)> = None;
        for i in 0..t.len() {
            let a = t[i][e];
            if a > LP_TOL {
                let ratio = t[i][rhs] / a;
                best = match best {
                    None => Some((i, ratio)),
                    Some((bi, br)) => {
                        if ratio < br - 1e-12 || (ratio <= br + 1e-12 && basis[i] < basis[bi]) {
                            Some((i, ratio))
                        } else {
                            Some((bi, br))
                        }
                    }
                };
            }
        }
        let Some((pr, _)) = best else {
            return LpStatus::Unbounded;
        };
        pivot(t, r, pr, e);
        basis[pr] = e;
    }
    LpStatus::IterLimit
}

fn reduced_row(t: &[Vec<f64>], basis: &[usize], cost: &[f64]) -> Vec<f64> {
    let cols = cost.len() + 1;
    let mut r: Vec<f64> = cost.to_vec();
    r.push(0.0);
    for (i, row) in t.iter().enumerate() {
        let cb = cost[basis[i]];
        if cb != 0.0 {
            for j in 0..cols {
                r[j] -= cb * row[j];
            }
        }
    }
    r
}

/// Two-phase simplex for the standard form `min c'x  s.t.  A x = b, x >= 0`.
/// Returns the status, the primal solution and the duals `y = B^-T c_B`.
fn simplex_std(a: &[Vec<f64>], b: &[f64], c: &[f64]) -> (LpStatus, Vec<f64>, Vec<f64>) {
    let m = b.len();
    let n = c.len();
    let rhs = n + m;
    let max_iter = 50_000 + 100 * (m + n);
    let mut flip = vec![false; m];
    let mut t: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            let sgn = if b[i] < 0.0 {
                flip[i] = true;
                -1.0
            } else {
                1.0
            };
            let mut row = vec![0.0; n + m + 1];
            for j in 0..n {
                row[j] = sgn * a[i][j];
            }
            row[n + i] = 1.0;
            row[rhs] = sgn * b[i];
            row
        })
        .collect();
    let mut basis: Vec<usize> = (n..n + m).collect();

    // Phase 1: minimise the sum of the artificial variables.
    let mut cost = vec![0.0; n + m];
    for v in cost.iter_mut().skip(n) {
        *v = 1.0;
    }
    let mut r = reduced_row(&t, &basis, &cost);
    let st = run_simplex(&mut t, &mut basis, &mut r, n + m, max_iter);
    if st == LpStatus::IterLimit {
        return (st, vec![f64::NAN; n], vec![f64::NAN; m]);
    }
    let bmax = b.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    if -r[rhs] > 1e-8 * (1.0 + bmax) {
        return (LpStatus::Infeasible, vec![f64::NAN; n], vec![f64::NAN; m]);
    }
    // Drive remaining (zero-valued) artificials out of the basis where possible.
    for i in 0..m {
        if basis[i] >= n
            && let Some(j) = (0..n).find(|&j| t[i][j].abs() > LP_TOL)
        {
            pivot(&mut t, &mut r, i, j);
            basis[i] = j;
        }
    }

    // Phase 2: original objective, artificials may not re-enter.
    cost[n..].fill(0.0);
    cost[..n].copy_from_slice(c);
    let mut r = reduced_row(&t, &basis, &cost);
    let st = run_simplex(&mut t, &mut basis, &mut r, n, max_iter);
    let mut x = vec![0.0; n];
    for (i, &bi) in basis.iter().enumerate() {
        if bi < n {
            x[bi] = t[i][rhs].max(0.0);
        }
    }
    let y = (0..m)
        .map(|k| if flip[k] { r[n + k] } else { -r[n + k] })
        .collect();
    (st, x, y)
}

/// Standard-form row: coefficients over the std columns, rhs, kind and (original row, sign).
type StdRow = (Vec<(usize, f64)>, f64, u8, Option<(usize, f64)>);

/// Minimises `c'x` subject to row constraints of kind `ctype` and `lb <= x <= ub`.
fn lp_general(c: &[f64], a: &Matrix, b: &[f64], lb: &[f64], ub: &[f64], ctype: &[u8]) -> LpOut {
    let (m, n) = a.dim();
    let fail = |status| LpOut {
        status,
        x: vec![f64::NAN; n],
        lambda: vec![f64::NAN; m],
    };
    // Variable substitution x_j = off_j + sum coef * x'_k with x' >= 0.
    let mut cols: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    let mut off = vec![0.0; n];
    let mut nstd = 0;
    // (coefficients over the std columns, rhs, kind, original row, sign)
    let mut rows: Vec<StdRow> = Vec::new();
    for j in 0..n {
        if lb[j] > ub[j] {
            return fail(LpStatus::Infeasible);
        }
        if lb[j].is_finite() {
            cols.push(vec![(nstd, 1.0)]);
            off[j] = lb[j];
            if ub[j].is_finite() {
                rows.push((vec![(nstd, 1.0)], ub[j] - lb[j], b'U', None));
            }
            nstd += 1;
        } else if ub[j].is_finite() {
            cols.push(vec![(nstd, -1.0)]);
            off[j] = ub[j];
            nstd += 1;
        } else {
            cols.push(vec![(nstd, 1.0), (nstd + 1, -1.0)]);
            nstd += 2;
        }
    }
    for i in 0..m {
        let mut coef = Vec::new();
        let mut shift = 0.0;
        for j in 0..n {
            let aij = a[[i, j]];
            if aij != 0.0 {
                shift += aij * off[j];
                for &(k, s) in &cols[j] {
                    coef.push((k, aij * s));
                }
            }
        }
        match ctype[i] {
            b'U' | b'L' | b'S' => rows.push((coef, b[i] - shift, ctype[i], Some((i, 1.0)))),
            b'D' => {
                rows.push((coef.clone(), b[i] - shift, b'U', Some((i, 1.0))));
                rows.push((coef, -b[i] - shift, b'L', Some((i, -1.0))));
            }
            _ => {}
        }
    }
    let nslack = rows.iter().filter(|r| r.2 != b'S').count();
    let ntot = nstd + nslack;
    let mut amat = vec![vec![0.0; ntot]; rows.len()];
    let mut rhs = Vec::with_capacity(rows.len());
    let mut s = nstd;
    for (i, (coef, bi, kind, _)) in rows.iter().enumerate() {
        for &(k, v) in coef {
            amat[i][k] += v;
        }
        match kind {
            b'U' => {
                amat[i][s] = 1.0;
                s += 1;
            }
            b'L' => {
                amat[i][s] = -1.0;
                s += 1;
            }
            _ => {}
        }
        rhs.push(*bi);
    }
    let mut cstd = vec![0.0; ntot];
    for j in 0..n {
        for &(k, sg) in &cols[j] {
            cstd[k] += c[j] * sg;
        }
    }
    let (status, xs, y) = simplex_std(&amat, &rhs, &cstd);
    if status != LpStatus::Optimal {
        return fail(status);
    }
    let x = (0..n)
        .map(|j| off[j] + cols[j].iter().map(|&(k, sg)| sg * xs[k]).sum::<f64>())
        .collect();
    let mut lambda = vec![0.0; m];
    for (r, yr) in rows.iter().zip(&y) {
        if let Some((i, sg)) = r.3 {
            lambda[i] += sg * yr;
        }
    }
    LpOut {
        status,
        x,
        lambda,
    }
}

/// Result of [`glpk`].
#[derive(Clone, Debug)]
pub struct GlpkResult {
    /// Optimizer (column vector); `NaN` when no optimum was found.
    pub xopt: Matrix,
    /// Optimal objective value `c'*xopt`; `NaN` when no optimum was found.
    pub fmin: f64,
    /// Error code: `0` on normal termination, `8` (`GLP_EITLIM`) when the simplex
    /// iteration or branch-and-bound node limit was exceeded.
    pub errnum: i32,
    /// GLPK solution status: `1` undefined, `2` feasible (non-optimal integer solution
    /// after the node limit), `4` no feasible solution, `5` optimal, `6` unbounded.
    pub status: i32,
    /// Dual values (shadow prices `d fmin / d b`) of the constraints, one per row of `A`.
    pub lambda: Matrix,
    /// Reduced costs `c - A' * lambda`, one per variable.
    pub redcosts: Matrix,
}

/// Solves the (mixed-integer) linear program
///
/// ```text
///   min / max   c' x
///   subject to  A(i,:) x  {<=, >=, =, free, -b <= . <= b}  b(i)   (by ctype(i))
///               lb <= x <= ub,   x(j) integer where vartype(j) == 'I'
/// ```
///
/// `ctype` characters: `'U'` upper bound (`A x <= b`), `'L'` lower bound (`A x >= b`),
/// `'S'` equality, `'F'` free (ignored) and `'D'` double bounded (`-b <= A x <= b`); an
/// empty string means all `'S'`. `vartype` characters are `'C'` continuous or `'I'`
/// integer; empty means all continuous. `lb`/`ub` default to `0`/`+Inf`. `sense` is `1`
/// (or any non-negative value) to minimise and `-1` to maximise.
///
/// Bounds are removed by the substitutions `x = lb + x'`, `x = ub - x'` or `x = x+ - x-`,
/// inequalities receive slack variables and the resulting standard form
/// `min c'x, A x = b, x >= 0` is solved by a dense two-phase simplex method using Bland's
/// smallest-index rule (which cannot cycle). Integer variables are handled by depth-first
/// branch and bound on the LP relaxations (`x_j <= floor(v)` / `x_j >= ceil(v)`).
///
/// At an optimum the KKT conditions hold with `lambda` the dual values of the rows and
/// `redcosts = c - A' lambda` the reduced costs. For integer problems they are those of
/// the LP relaxation at the optimal branch-and-bound node.
#[allow(clippy::too_many_arguments)]
pub fn glpk(
    c: &Matrix,
    a: &Matrix,
    b: &Matrix,
    lb: Option<&Matrix>,
    ub: Option<&Matrix>,
    ctype: &str,
    vartype: &str,
    sense: i32,
) -> Result<GlpkResult> {
    let cv = flat(c).to_vec();
    let n = cv.len();
    if n == 0 || !is_vector(c) {
        return Err(Error::new("glpk: C must be a real vector"));
    }
    let bv = flat(b).to_vec();
    let m = bv.len();
    let a = if a.is_empty() && m == 0 {
        Matrix::zeros((0, n))
    } else {
        a.clone()
    };
    if a.ncols() != n {
        return Err(Error::new(format!(
            "glpk: A must be a matrix with {n} columns (the length of C)"
        )));
    }
    if a.nrows() != m || (m > 0 && !is_vector(b)) {
        return Err(Error::new(format!(
            "glpk: B must be a vector with {} elements (rows of A)",
            a.nrows()
        )));
    }
    let bound = |v: Option<&Matrix>, def: f64, what: &str| -> Result<Vec<f64>> {
        match v {
            Some(v) if !v.is_empty() => {
                if v.len() != n || !is_vector(v) {
                    return Err(Error::new(format!(
                        "glpk: {what} must be a real vector with {n} elements"
                    )));
                }
                Ok(flat(v).to_vec())
            }
            _ => Ok(vec![def; n]),
        }
    };
    let lbv = bound(lb, 0.0, "LB")?;
    let ubv = bound(ub, f64::INFINITY, "UB")?;
    let ct: Vec<u8> = if ctype.is_empty() {
        vec![b'S'; m]
    } else {
        ctype.bytes().map(|ch| ch.to_ascii_uppercase()).collect()
    };
    if ct.len() != m || ct.iter().any(|ch| !b"FULSD".contains(ch)) {
        return Err(Error::new(format!(
            "glpk: CTYPE must be a char valued vector of length {m} with entries F, U, L, S or D"
        )));
    }
    let vt: Vec<u8> = if vartype.is_empty() {
        vec![b'C'; n]
    } else {
        vartype.bytes().map(|ch| ch.to_ascii_uppercase()).collect()
    };
    if vt.len() != n || vt.iter().any(|ch| !b"CI".contains(ch)) {
        return Err(Error::new(format!(
            "glpk: VARTYPE must be a char valued vector of length {n} with entries C or I"
        )));
    }
    let sgn = if sense >= 0 { 1.0 } else { -1.0 };
    let cm: Vec<f64> = cv.iter().map(|v| sgn * v).collect();
    let ints: Vec<bool> = vt.iter().map(|&ch| ch == b'I').collect();

    let (sol, errnum, status) = if ints.iter().any(|&i| i) {
        branch_and_bound(&cm, &a, &bv, &lbv, &ubv, &ct, &ints)
    } else {
        let sol = lp_general(&cm, &a, &bv, &lbv, &ubv, &ct);
        let (e, s) = match sol.status {
            LpStatus::Optimal => (0, 5),
            LpStatus::Infeasible => (0, 4),
            LpStatus::Unbounded => (0, 6),
            LpStatus::IterLimit => (8, 1),
        };
        (sol, e, s)
    };
    let lambda: Vec<f64> = sol.lambda.iter().map(|v| sgn * v).collect();
    let redcosts: Vec<f64> = (0..n)
        .map(|j| cv[j] - (0..m).map(|i| a[[i, j]] * lambda[i]).sum::<f64>())
        .collect();
    let fmin = cv.iter().zip(&sol.x).map(|(c, x)| c * x).sum();
    Ok(GlpkResult {
        xopt: crate::col(sol.x),
        fmin,
        errnum,
        status,
        lambda: crate::col(lambda),
        redcosts: crate::col(redcosts),
    })
}

/// Depth-first branch and bound; returns the best solution, `errnum` and `status`.
fn branch_and_bound(
    c: &[f64],
    a: &Matrix,
    b: &[f64],
    lb: &[f64],
    ub: &[f64],
    ct: &[u8],
    ints: &[bool],
) -> (LpOut, i32, i32) {
    let n = c.len();
    let m = b.len();
    let mut best: Option<LpOut> = None;
    let mut best_obj = f64::INFINITY;
    let mut stack = vec![(lb.to_vec(), ub.to_vec())];
    let mut nodes = 0usize;
    let none = || LpOut {
        status: LpStatus::Infeasible,
        x: vec![f64::NAN; n],
        lambda: vec![f64::NAN; m],
    };
    while let Some((l, u)) = stack.pop() {
        nodes += 1;
        if nodes > 200_000 {
            return match best {
                Some(s) => (s, 8, 2),
                None => (none(), 8, 1),
            };
        }
        let sol = lp_general(c, a, b, &l, &u, ct);
        match sol.status {
            LpStatus::Infeasible => continue,
            LpStatus::Unbounded => return (none(), 0, 6),
            LpStatus::IterLimit => return (none(), 8, 1),
            LpStatus::Optimal => {}
        }
        let obj: f64 = c.iter().zip(&sol.x).map(|(c, x)| c * x).sum();
        if obj >= best_obj - 1e-9 * (1.0 + best_obj.abs()) {
            continue;
        }
        let frac = (0..n).find(|&j| ints[j] && (sol.x[j] - sol.x[j].round()).abs() > 1e-7);
        match frac {
            None => {
                let mut sol = sol;
                for j in 0..n {
                    if ints[j] {
                        sol.x[j] = sol.x[j].round();
                    }
                }
                best_obj = obj;
                best = Some(sol);
            }
            Some(j) => {
                let v = sol.x[j];
                let mut up_l = l.clone();
                up_l[j] = v.ceil();
                stack.push((up_l, u.clone()));
                let mut down_u = u;
                down_u[j] = v.floor();
                stack.push((l, down_u));
            }
        }
    }
    match best {
        Some(s) => (s, 0, 5),
        None => (none(), 0, 4),
    }
}

// ---------------------------------------------------------------------------------------
// Quadratic programming
// ---------------------------------------------------------------------------------------

struct QpCore {
    x: Vector,
    lambda: Vector,
    info: i32,
    iter: usize,
}

/// Solves `min 0.5 x'Hx + q'x  s.t.  Aeq x = beq, Ain x >= bin` from `x0`.
/// Finds a feasible start (closest in the L1 norm, via LP) when `x0` is infeasible.
#[allow(clippy::too_many_arguments)]
fn qp_core(
    x0: &Vector,
    h: &Matrix,
    q: &Vector,
    aeq: &Matrix,
    beq: &Vector,
    ain: &Matrix,
    bin: &Vector,
    maxit: usize,
    rtol: f64,
) -> QpCore {
    let n = x0.len();
    let n_eq = beq.len();
    let n_in = bin.len();
    let mut x = x0.clone();
    let eq_infeasible = n_eq > 0 && norm2(&(aeq.dot(&x) - beq)) > rtol * (1.0 + norm2(beq));
    let in_infeasible = n_in > 0
        && (ain.dot(&x) - bin)
            .iter()
            .zip(bin)
            .any(|(r, b)| *r < -rtol * (1.0 + b.abs()));
    if eq_infeasible || in_infeasible {
        // min sum t  s.t.  x - t <= x0, x + t >= x0, Aeq x = beq, Ain x >= bin, t >= 0.
        let rows = 2 * n + n_eq + n_in;
        let mut a = Matrix::zeros((rows, 2 * n));
        let mut b = vec![0.0; rows];
        let mut ct = vec![b'S'; rows];
        for j in 0..n {
            a[[2 * j, j]] = 1.0;
            a[[2 * j, n + j]] = -1.0;
            b[2 * j] = x0[j];
            ct[2 * j] = b'U';
            a[[2 * j + 1, j]] = 1.0;
            a[[2 * j + 1, n + j]] = 1.0;
            b[2 * j + 1] = x0[j];
            ct[2 * j + 1] = b'L';
        }
        for i in 0..n_eq {
            for j in 0..n {
                a[[2 * n + i, j]] = aeq[[i, j]];
            }
            b[2 * n + i] = beq[i];
        }
        for i in 0..n_in {
            for j in 0..n {
                a[[2 * n + n_eq + i, j]] = ain[[i, j]];
            }
            b[2 * n + n_eq + i] = bin[i];
            ct[2 * n + n_eq + i] = b'L';
        }
        let mut c = vec![0.0; 2 * n];
        c[n..].fill(1.0);
        let mut lb = vec![f64::NEG_INFINITY; 2 * n];
        lb[n..].fill(0.0);
        let ub = vec![f64::INFINITY; 2 * n];
        let sol = lp_general(&c, &a, &b, &lb, &ub, &ct);
        if sol.status != LpStatus::Optimal {
            return QpCore {
                x,
                lambda: Vector::zeros(0),
                info: 6,
                iter: 0,
            };
        }
        x = sol.x[..n].iter().copied().collect();
    }

    let (hev, _) = sym_eig(h);
    let hscale = hev.iter().fold(1.0f64, |acc, v| acc.max(v.abs()));
    let nonconvex = hev.iter().any(|&v| v < -1e-12 * hscale);
    let act_tol = |i: usize| rtol * (1.0 + bin[i].abs());

    // Initial working set: linearly independent active inequalities.
    let mut work: Vec<usize> = Vec::new();
    let mut cur_rank = rank(aeq);
    for i in 0..n_in {
        if (ain.row(i).dot(&x) - bin[i]).abs() <= act_tol(i) {
            let mut idx = work.clone();
            idx.push(i);
            let trial = vstack(&[aeq, &ain.select(Axis(0), &idx)], n);
            let r = rank(&trial);
            if r > cur_rank {
                cur_rank = r;
                work.push(i);
            }
        }
    }
    // Remove tolerated residuals of the working constraints (min-norm correction), since
    // the null-space iterations preserve `Aw x - bw` exactly.
    if n_eq + work.len() > 0 {
        let aw = vstack(&[aeq, &ain.select(Axis(0), &work)], n);
        let bw: Vector = beq.iter().copied().chain(work.iter().map(|&i| bin[i])).collect();
        let res = &bw - &aw.dot(&x);
        if res.iter().any(|&v| v != 0.0) {
            x = &x + &pinv(&aw).dot(&res);
        }
    }

    let mut lambda = Vector::zeros(n_eq + n_in);
    let mut iter = 0;
    while iter < maxit {
        iter += 1;
        let g = h.dot(&x) + q;
        let aw = vstack(&[aeq, &ain.select(Axis(0), &work)], n);
        let z = null_space(&aw);
        // Search direction: `step` is a Newton step (capped at 1), `ray` a descent
        // direction of non-positive curvature (step length limited only by constraints).
        let mut step: Option<Vector> = None;
        let mut ray: Option<Vector> = None;
        if z.ncols() > 0 {
            let hz = z.t().dot(h).dot(&z);
            let gz = z.t().dot(&g);
            let (vals, vecs) = sym_eig(&hz);
            let scale = vals.iter().fold(1.0f64, |acc, v| acc.max(v.abs()));
            let small = 1e-12 * scale;
            let gnorm = 1.0 + norm2(&gz);
            if let Some(k) = (0..vals.len()).find(|&k| vals[k] < -small) {
                let mut d = z.dot(&vecs.column(k));
                if d.dot(&g) > 0.0 {
                    d = -d;
                }
                ray = Some(d);
            } else {
                let mut gn = Vector::zeros(vals.len());
                let mut pz = Vector::zeros(vals.len());
                for k in 0..vals.len() {
                    let vk = vecs.column(k);
                    let coef = vk.dot(&gz);
                    if vals[k] <= small {
                        gn = gn + &vk * coef;
                    } else {
                        pz = pz - &vk * (coef / vals[k]);
                    }
                }
                if norm2(&gn) > 1e-10 * gnorm {
                    ray = Some(-z.dot(&gn));
                } else {
                    step = Some(z.dot(&pz));
                }
            }
        }
        let small_step = step
            .as_ref()
            .is_none_or(|p| norm2(p) <= 1e-12 * (1.0 + norm2(&x)));
        if ray.is_none() && small_step {
            // Stationary on the working set: check multipliers of g = Aw' lambda.
            let lw = if aw.nrows() > 0 {
                pinv(&aw.t().to_owned()).dot(&g)
            } else {
                Vector::zeros(0)
            };
            let lam_tol = rtol * (1.0 + norm2(&g));
            let worst = (0..work.len())
                .filter(|&k| lw[n_eq + k] < -lam_tol)
                .min_by(|&a, &b| lw[n_eq + a].total_cmp(&lw[n_eq + b]));
            match worst {
                Some(k) => {
                    work.remove(k);
                }
                None => {
                    lambda.fill(0.0);
                    for i in 0..n_eq {
                        lambda[i] = lw[i];
                    }
                    for (k, &i) in work.iter().enumerate() {
                        lambda[n_eq + i] = lw[n_eq + k];
                    }
                    return QpCore {
                        x,
                        lambda,
                        info: if nonconvex { 2 } else { 0 },
                        iter,
                    };
                }
            }
            continue;
        }
        let (dir, cap) = match (step, ray) {
            (_, Some(d)) => (d, f64::INFINITY),
            (Some(p), None) => (p, 1.0),
            (None, None) => unreachable!("handled above"),
        };
        let dnorm = norm2(&dir);
        let mut alpha = cap;
        let mut block = None;
        for i in 0..n_in {
            if work.contains(&i) {
                continue;
            }
            let ai = ain.row(i);
            let ap = ai.dot(&dir);
            if ap < -1e-12 * norm2(&ai.to_owned()) * dnorm {
                let t = ((bin[i] - ai.dot(&x)) / ap).max(0.0);
                if t < alpha {
                    alpha = t;
                    block = Some(i);
                }
            }
        }
        if !alpha.is_finite() {
            return QpCore {
                x,
                lambda,
                info: 3,
                iter,
            };
        }
        x = x + &dir * alpha;
        if let Some(i) = block {
            work.push(i);
        }
    }
    QpCore {
        x,
        lambda,
        info: 1,
        iter,
    }
}

/// Result of [`qp`] (Octave's `[x, obj, INFO, lambda]` with `INFO.solveiter`/`INFO.info`).
#[derive(Clone, Debug)]
pub struct QpResult {
    /// Solution (column vector).
    pub x: Matrix,
    /// Objective value `0.5 x'Hx + q'x` at `x`.
    pub obj: f64,
    /// Status: `0` global solution, `1` maximum iterations reached, `2` problem
    /// non-convex (local solution), `3` problem non-convex and unbounded (also used for
    /// unbounded semidefinite problems), `6` infeasible.
    pub info: i32,
    /// Number of active-set iterations.
    pub solveiter: usize,
    /// Lagrange multipliers ordered as `[equality; inequality]` constraints after Octave's
    /// internal assembly (empty when infeasible).
    pub lambda: Matrix,
}

/// Solves the quadratic program
///
/// ```text
///   min  0.5 x'Hx + q'x
///   s.t. A_eq x = b_eq,  lb <= x <= ub,  A_lb <= A_in x <= A_ub
/// ```
///
/// Empty matrices denote missing arguments (as Octave's `[]`). Constraint assembly follows
/// Octave's `qp.m`: bounds with both sides become interleaved rows `x_i >= lb_i`,
/// `-x_i >= -ub_i` (or an equality when `lb_i == ub_i`), likewise for `A_in`; rows with an
/// infinite bound are dropped. `lambda` is ordered as the resulting
/// `[equalities; inequalities]`, satisfying the KKT conditions
/// `H x + q = A_eq' lambda_eq + A_in' lambda_in`, `lambda_in >= 0`,
/// `lambda_in .* (A_in x - b_in) = 0`.
///
/// An infeasible `x0` is replaced by the L1-closest feasible point (an LP). The primal
/// active-set method then minimises over the null space `Z` of the working constraints
/// (`p = -Z (Z'HZ)^+ Z'g`), adds blocking constraints and drops the one with the most
/// negative multiplier. Positive semidefinite `H` is accepted (like Octave's
/// `AllowSemidefinite = true`). `maxit` is the iteration limit (`0` means Octave's 200).
#[allow(clippy::too_many_arguments)]
pub fn qp(
    x0: &Matrix,
    h: &Matrix,
    q: &Matrix,
    a_eq: &Matrix,
    b_eq: &Matrix,
    lb: &Matrix,
    ub: &Matrix,
    a_lb: &Matrix,
    a_in: &Matrix,
    a_ub: &Matrix,
    maxit: usize,
) -> Result<QpResult> {
    if h.nrows() != h.ncols() {
        return Err(Error::new("qp: quadratic penalty matrix must be square"));
    }
    let n = h.nrows();
    let h = (h + &h.t()) * 0.5;
    let rtol = f64::EPSILON.sqrt();
    let x0 = if x0.is_empty() {
        Vector::zeros(n)
    } else if !is_vector(x0) {
        return Err(Error::new("qp: the initial guess X0 must be a vector"));
    } else if x0.len() != n {
        return Err(Error::new("qp: the initial guess X0 has incorrect length"));
    } else {
        flat(x0)
    };
    let q = if q.is_empty() {
        Vector::zeros(n)
    } else if !is_vector(q) {
        return Err(Error::new("qp: Q must be a vector"));
    } else if q.len() != n {
        return Err(Error::new("qp: Q has incorrect length"));
    } else {
        flat(q)
    };
    let mut eq_rows: Vec<Vec<f64>> = Vec::new();
    let mut eq_b: Vec<f64> = Vec::new();
    if !a_eq.is_empty() && !b_eq.is_empty() {
        if a_eq.ncols() != n {
            return Err(Error::new(
                "qp: equality constraint matrix has incorrect column dimension",
            ));
        }
        if b_eq.len() != a_eq.nrows() {
            return Err(Error::new(
                "qp: equality constraint matrix and vector have inconsistent dimensions",
            ));
        }
        let bv = flat(b_eq);
        for i in 0..a_eq.nrows() {
            eq_rows.push(a_eq.row(i).to_vec());
            eq_b.push(bv[i]);
        }
    }
    let mut in_rows: Vec<Vec<f64>> = Vec::new();
    let mut in_b: Vec<f64> = Vec::new();
    let unit = |i: usize, s: f64| {
        let mut r = vec![0.0; n];
        r[i] = s;
        r
    };
    let close = |l: f64, u: f64| (l - u).abs() < rtol * (1.0 + (l + u).abs());
    if !lb.is_empty() && lb.len() != n {
        return Err(Error::new("qp: lower bound LB has incorrect length"));
    }
    if !ub.is_empty() && ub.len() != n {
        return Err(Error::new("qp: upper bound UB has incorrect length"));
    }
    let (lbv, ubv) = (flat(lb), flat(ub));
    match (lb.is_empty(), ub.is_empty()) {
        (false, true) => {
            for i in 0..n {
                in_rows.push(unit(i, 1.0));
                in_b.push(lbv[i]);
            }
        }
        (true, false) => {
            for i in 0..n {
                in_rows.push(unit(i, -1.0));
                in_b.push(-ubv[i]);
            }
        }
        (false, false) => {
            for i in 0..n {
                if close(lbv[i], ubv[i]) {
                    eq_rows.push(unit(i, 1.0));
                    eq_b.push(0.5 * (lbv[i] + ubv[i]));
                } else {
                    in_rows.push(unit(i, 1.0));
                    in_b.push(lbv[i]);
                    in_rows.push(unit(i, -1.0));
                    in_b.push(-ubv[i]);
                }
            }
        }
        (true, true) => {}
    }
    if !a_in.is_empty() {
        let dim = a_in.nrows();
        if a_in.ncols() != n {
            return Err(Error::new(format!(
                "qp: inequality constraint matrix has incorrect column dimension, expected {n}"
            )));
        }
        if !a_lb.is_empty() && a_lb.len() != dim {
            return Err(Error::new(format!(
                "qp: inequality constraint matrix and lower bound vector are inconsistent, {dim} != {}",
                a_lb.len()
            )));
        }
        if !a_ub.is_empty() && a_ub.len() != dim {
            return Err(Error::new(format!(
                "qp: inequality constraint matrix and upper bound vector are inconsistent, {dim} != {}",
                a_ub.len()
            )));
        }
        let (albv, aubv) = (flat(a_lb), flat(a_ub));
        let row = |i: usize, s: f64| a_in.row(i).iter().map(|v| s * v).collect::<Vec<f64>>();
        match (a_lb.is_empty(), a_ub.is_empty()) {
            (false, true) => {
                for i in 0..dim {
                    in_rows.push(row(i, 1.0));
                    in_b.push(albv[i]);
                }
            }
            (true, false) => {
                for i in 0..dim {
                    in_rows.push(row(i, -1.0));
                    in_b.push(-aubv[i]);
                }
            }
            (false, false) => {
                for i in 0..dim {
                    if close(albv[i], aubv[i]) {
                        eq_rows.push(row(i, 1.0));
                        eq_b.push(0.5 * (albv[i] + aubv[i]));
                    } else {
                        in_rows.push(row(i, 1.0));
                        in_b.push(albv[i]);
                        in_rows.push(row(i, -1.0));
                        in_b.push(-aubv[i]);
                    }
                }
            }
            (true, true) => {}
        }
    }
    let keep: Vec<usize> = (0..in_b.len()).filter(|&i| in_b[i] != f64::NEG_INFINITY).collect();
    let to_mat = |rows: &[Vec<f64>]| {
        Matrix::from_shape_fn((rows.len(), n), |(i, j)| rows[i][j])
    };
    let aeq = to_mat(&eq_rows);
    let beq = Vector::from(eq_b);
    let kept: Vec<Vec<f64>> = keep.iter().map(|&i| in_rows[i].clone()).collect();
    let ain = to_mat(&kept);
    let bin: Vector = keep.iter().map(|&i| in_b[i]).collect();
    let maxit = if maxit == 0 { 200 } else { maxit };
    let core = qp_core(&x0, &h, &q, &aeq, &beq, &ain, &bin, maxit, rtol);
    let obj = 0.5 * core.x.dot(&h.dot(&core.x)) + q.dot(&core.x);
    let lambda = if core.info == 6 {
        Matrix::zeros((0, 0))
    } else {
        to_col(&core.lambda)
    };
    Ok(QpResult {
        x: to_col(&core.x),
        obj,
        info: core.info,
        solveiter: core.iter,
        lambda,
    })
}

/// Minimises `0.5 x'Cx + d'x` subject to `x >= 0` for symmetric positive (semi)definite
/// `C`, returning `(x, minval, exitflag)`.
///
/// This is Octave's `pqpnonneg` active-set algorithm (analogous to Lawson–Hanson
/// `lsqnonneg`): on the passive set `P` the unconstrained minimiser
/// `x_P = -C_PP^-1 d_P` is taken, interpolating back to the feasible region and dropping
/// variables that would become negative; the variable with the largest positive
/// negative-gradient `w = -(d + Cx)` then joins `P`. The KKT conditions
/// `x >= 0, w <= 0, x .* w = 0` hold at the solution. `exitflag` is the number of
/// iterations, or `0` if `max_iter` (Octave default `1e5`) was reached. `x0` (if given)
/// is projected onto `x >= 0` and its positive entries form the initial passive set.
pub fn pqpnonneg(c: &Matrix, d: &Matrix, x0: Option<&Matrix>) -> Result<(Matrix, f64, usize)> {
    if c.nrows() != c.ncols() {
        return Err(Error::new("pqpnonneg: C must be a square matrix"));
    }
    let n = c.ncols();
    if d.len() != n {
        return Err(Error::new(format!(
            "pqpnonneg: D must be a vector with {n} elements"
        )));
    }
    let dv = flat(d);
    let mut x = match x0 {
        Some(x0) if !x0.is_empty() => {
            if x0.len() != n {
                return Err(Error::new(format!(
                    "pqpnonneg: X0 must be a vector with {n} elements"
                )));
            }
            flat(x0).mapv(|v| v.max(0.0))
        }
        _ => Vector::zeros(n),
    };
    let max_iter = 100_000usize;
    let mut p: Vec<usize> = (0..n).filter(|&i| x[i] > 0.0).collect();
    let mut iter = 0usize;
    let mut refined = false;
    while iter < max_iter {
        while iter < max_iter {
            iter += 1;
            let cpp = c.select(Axis(0), &p).select(Axis(1), &p);
            let dp: Matrix = Matrix::from_shape_fn((p.len(), 1), |(i, _)| dv[p[i]]);
            let xtmp: Vec<f64> = solve_or_pinv(&cpp, &dp).iter().map(|v| -v).collect();
            let neg: Vec<usize> = (0..p.len()).filter(|&k| xtmp[k] < 0.0).collect();
            if neg.is_empty() {
                x.fill(0.0);
                for (k, &j) in p.iter().enumerate() {
                    x[j] = xtmp[k];
                }
                break;
            }
            let sf: Vec<f64> = neg
                .iter()
                .map(|&k| x[p[k]] / (x[p[k]] - xtmp[k]))
                .collect();
            let alpha = sf.iter().copied().fold(f64::INFINITY, f64::min);
            let mut xx = Vector::zeros(n);
            for (k, &j) in p.iter().enumerate() {
                xx[j] = xtmp[k];
            }
            x = &x + &((&xx - &x) * alpha);
            let drop: Vec<usize> = neg
                .iter()
                .zip(&sf)
                .filter(|(_, s)| **s == alpha)
                .map(|(&k, _)| p[k])
                .collect();
            p.retain(|j| !drop.contains(j));
            for &j in &drop {
                x[j] = 0.0;
            }
        }
        let w = -(&dv + &c.dot(&x));
        let cand = (0..n)
            .filter(|j| !p.contains(j) && w[*j] > 0.0)
            .fold(None, |best: Option<usize>, j| match best {
                Some(b) if w[b] >= w[j] => Some(b),
                _ => Some(j),
            });
        match cand {
            None => {
                if refined {
                    break;
                }
                refined = true;
            }
            Some(j) => {
                let pos = p.partition_point(|&k| k < j);
                p.insert(pos, j);
            }
        }
    }
    let minval = 0.5 * x.dot(&c.dot(&x)) + dv.dot(&x);
    let exitflag = if iter >= max_iter { 0 } else { iter };
    Ok((to_col(&x), minval, exitflag))
}

// ---------------------------------------------------------------------------------------
// Nonlinear programming
// ---------------------------------------------------------------------------------------

/// Result of [`sqp`].
#[derive(Clone, Debug)]
pub struct SqpResult {
    /// Final iterate (column vector).
    pub x: Matrix,
    /// Objective value `phi(x)`.
    pub obj: f64,
    /// `101` normal termination (first-order KKT conditions met), `102` BFGS update
    /// failed, `103` maximum number of iterations reached, `104` step size too small (three
    /// consecutive steps below `tol * |x|` without meeting the KKT test).
    pub info: i32,
    /// Number of SQP iterations.
    pub iter: usize,
    /// Number of objective evaluations (including finite-difference evaluations).
    pub nf: usize,
    /// Lagrange multipliers `[equality g; inequality h; finite lb; finite ub]`.
    pub lambda: Matrix,
}

/// Fourth-order central difference `(-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / (12h)` of a
/// vector function along coordinate `j`, with `h = eps^(1/5) max(|x_j|, 1)`.
fn fd_column<E: FnMut(&Vector) -> Result<Vector>>(x: &Vector, j: usize, mut eval: E) -> Result<Vector> {
    let h0 = f64::EPSILON.powf(0.2) * x[j].abs().max(1.0);
    let h = (x[j] + h0) - x[j];
    let mut at = |k: f64| {
        let mut v = x.clone();
        v[j] += k * h;
        eval(&v)
    };
    let (p2, p1, m1, m2) = (at(2.0)?, at(1.0)?, at(-1.0)?, at(-2.0)?);
    Ok((&m2 - &p2 + (&p1 - &m1) * 8.0) / (12.0 * h))
}

struct NlProblem<F, G, H> {
    phi: F,
    g: Option<G>,
    h: Option<H>,
    lb: Vec<(usize, f64)>,
    ub: Vec<(usize, f64)>,
    nf: usize,
    n_g: Option<usize>,
    n_h: Option<usize>,
}

impl<F, G, H> NlProblem<F, G, H>
where
    F: FnMut(&Matrix) -> Result<f64>,
    G: FnMut(&Matrix) -> Result<Matrix>,
    H: FnMut(&Matrix) -> Result<Matrix>,
{
    fn obj(&mut self, x: &Vector) -> Result<f64> {
        self.nf += 1;
        let v = (self.phi)(&to_col(x))?;
        if !v.is_finite() {
            return Err(Error::new("sqp: objective function must return a finite real scalar"));
        }
        Ok(v)
    }

    fn checked(out: Matrix, count: &mut Option<usize>, what: &str) -> Result<Vector> {
        if !out.is_empty() && !is_vector(&out) {
            return Err(Error::new(format!("sqp: {what} constraint function must return a vector")));
        }
        let v = flat(&out);
        match count {
            Some(k) if *k != v.len() => Err(Error::new(format!(
                "sqp: {what} constraint function changed its output size"
            ))),
            _ => {
                *count = Some(v.len());
                Ok(v)
            }
        }
    }

    fn ce(&mut self, x: &Vector) -> Result<Vector> {
        match self.g.as_mut() {
            Some(g) => Self::checked(g(&to_col(x))?, &mut self.n_g, "equality"),
            None => Ok(Vector::zeros(0)),
        }
    }

    fn h_only(&mut self, x: &Vector) -> Result<Vector> {
        match self.h.as_mut() {
            Some(h) => Self::checked(h(&to_col(x))?, &mut self.n_h, "inequality"),
            None => Ok(Vector::zeros(0)),
        }
    }

    fn ci(&mut self, x: &Vector) -> Result<Vector> {
        let mut v = self.h_only(x)?.to_vec();
        v.extend(self.lb.iter().map(|&(i, l)| x[i] - l));
        v.extend(self.ub.iter().map(|&(i, u)| u - x[i]));
        Ok(Vector::from(v))
    }

    fn grad(&mut self, x: &Vector) -> Result<Vector> {
        let n = x.len();
        let mut g = Vector::zeros(n);
        for j in 0..n {
            g[j] = fd_column(x, j, |v| Ok(Vector::from_elem(1, self.obj(v)?)))?[0];
        }
        Ok(g)
    }

    fn jac_ce(&mut self, x: &Vector, m: usize) -> Result<Matrix> {
        let n = x.len();
        let mut jm = Matrix::zeros((m, n));
        for j in 0..n {
            let col = fd_column(x, j, |v| self.ce(v))?;
            jm.column_mut(j).assign(&col);
        }
        Ok(jm)
    }

    fn jac_ci(&mut self, x: &Vector, m_h: usize) -> Result<Matrix> {
        let n = x.len();
        let rows = m_h + self.lb.len() + self.ub.len();
        let mut jm = Matrix::zeros((rows, n));
        for j in 0..n {
            let col = fd_column(x, j, |v| self.h_only(v))?;
            for i in 0..m_h {
                jm[[i, j]] = col[i];
            }
        }
        for (k, &(i, _)) in self.lb.iter().enumerate() {
            jm[[m_h + k, i]] = 1.0;
        }
        for (k, &(i, _)) in self.ub.iter().enumerate() {
            jm[[m_h + self.lb.len() + k, i]] = -1.0;
        }
        Ok(jm)
    }
}

/// First-order KKT test used by `sqp`: `|c - A'lambda|`, `|g|` and `|lambda .* [g; h]|`
/// below `tol` with `h >= -tol` and `lambda_h >= 0`.
fn kkt_satisfied(c: &Vector, a: &Matrix, lambda: &Vector, ce: &Vector, ci: &Vector, tol: f64) -> bool {
    let n_eq = ce.len();
    let con: Vector = ce.iter().chain(ci.iter()).copied().collect();
    let t0 = norm2(&(c - &a.t().dot(lambda)));
    let t1 = norm2(ce);
    let t2 = ci.iter().all(|&v| v >= -tol);
    let t3 = lambda.iter().skip(n_eq).all(|&v| v >= 0.0);
    let t4 = norm2(&(lambda * &con));
    t2 && t3 && t0.max(t1).max(t4) < tol
}

/// Sequential quadratic programming for the nonlinear program
///
/// ```text
///   min phi(x)   s.t.   g(x) = 0,   h(x) >= 0,   lb <= x <= ub
/// ```
///
/// Each iteration solves (with [`qp`]'s active-set solver) the QP subproblem
/// `min 0.5 p'Bp + c'p  s.t.  F p = -g(x),  C p >= -h(x)` where `c`, `F`, `C` are fourth-order
/// central finite-difference gradients/Jacobians and bounds are appended to `h`. The step is
/// damped by a backtracking line search on the L1 merit function
/// `phi(x) + (|g(x)|_1 + sum max(0, -h(x))) / mu` with `mu = 1/(|lambda|_inf + sqrt(eps))`,
/// and `B` is updated by Powell's damped BFGS formula using the gradient of the
/// Lagrangian `L = phi - lambda' [g; h]`. Iteration stops (info 101) when the KKT
/// residuals `|c - A'lambda|`, `|g|`, `|lambda .* [g; h]|` are below `tol` with
/// `h >= 0` and `lambda_h >= 0`. As in Octave, `B` starts as the identity and the initial
/// multiplier estimate is `100`. `maxiter == 0` means 100 and `tol <= 0` means
/// `sqrt(eps)`.
#[allow(clippy::too_many_arguments)]
pub fn sqp<F, G, H>(
    x0: &Matrix,
    phi: F,
    g: Option<G>,
    h: Option<H>,
    lb: Option<&Matrix>,
    ub: Option<&Matrix>,
    maxiter: usize,
    tol: f64,
) -> Result<SqpResult>
where
    F: FnMut(&Matrix) -> Result<f64>,
    G: FnMut(&Matrix) -> Result<Matrix>,
    H: FnMut(&Matrix) -> Result<Matrix>,
{
    if x0.is_empty() || !is_vector(x0) {
        return Err(Error::new("sqp: X0 must be a vector"));
    }
    let mut x = flat(x0);
    let n = x.len();
    let bounds = |v: Option<&Matrix>, what: &str| -> Result<Vec<(usize, f64)>> {
        match v {
            Some(v) if !v.is_empty() => {
                if v.len() != n {
                    return Err(Error::new(format!(
                        "sqp: {what} must have the same size as X0"
                    )));
                }
                Ok(flat(v)
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.is_finite())
                    .map(|(i, &b)| (i, b))
                    .collect())
            }
            _ => Ok(Vec::new()),
        }
    };
    let maxiter = if maxiter == 0 { 100 } else { maxiter };
    let tol = if tol > 0.0 { tol } else { f64::EPSILON.sqrt() };
    let mut pb = NlProblem {
        phi,
        g,
        h,
        lb: bounds(lb, "LB")?,
        ub: bounds(ub, "UB")?,
        nf: 0,
        n_g: None,
        n_h: None,
    };

    let mut obj = pb.obj(&x)?;
    let mut c = pb.grad(&x)?;
    let mut ce = pb.ce(&x)?;
    let n_eq = ce.len();
    let mut f = pb.jac_ce(&x, n_eq)?;
    let mut ci = pb.ci(&x)?;
    let m_h = pb.n_h.unwrap_or(0);
    let mut cm = pb.jac_ci(&x, m_h)?;
    let n_in = ci.len();
    let mut a = vstack(&[&f, &cm], n);
    let mut b = Matrix::eye(n);
    let mut lambda = Vector::from_elem(n_eq + n_in, 100.0);
    let rtol = f64::EPSILON.sqrt();
    let mut info = 0;
    let mut iter = 0;
    let mut small_steps = 0;
    loop {
        iter += 1;
        if iter >= maxiter {
            break;
        }
        if kkt_satisfied(&c, &a, &lambda, &ce, &ci, tol) {
            info = 101;
            break;
        }

        let sub = qp_core(&Vector::zeros(n), &b, &c, &f, &(-&ce), &cm, &(-&ci), 200, rtol);
        let p = sub.x;
        if sub.lambda.len() == n_eq + n_in {
            lambda = sub.lambda;
        }

        // L1 merit line search.
        let mu = 1.0 / (lambda.iter().fold(0.0f64, |acc, v| acc.max(v.abs())) + rtol);
        let viol = |ce: &Vector, ci: &Vector| {
            ce.iter().map(|v| v.abs()).sum::<f64>()
                + ci.iter().map(|v| (-v).max(0.0)).sum::<f64>()
        };
        let merit0 = obj + viol(&ce, &ci) / mu;
        let dmerit = c.dot(&p) - viol(&ce, &ci) / mu;
        let mut alpha = 1.0;
        let mut x_new;
        let mut obj_new;
        let mut halvings = 0;
        loop {
            x_new = &x + &(&p * alpha);
            obj_new = pb.obj(&x_new)?;
            let m1 = obj_new + viol(&pb.ce(&x_new)?, &pb.ci(&x_new)?) / mu;
            if m1 <= merit0 + 0.25 * alpha * dmerit || halvings >= 60 {
                break;
            }
            alpha *= 0.5;
            halvings += 1;
        }

        let c_new = pb.grad(&x_new)?;
        let ce_new = pb.ce(&x_new)?;
        let f_new = pb.jac_ce(&x_new, n_eq)?;
        let ci_new = pb.ci(&x_new)?;
        let cm_new = pb.jac_ci(&x_new, m_h)?;
        let a_new = vstack(&[&f_new, &cm_new], n);

        let delx = &x_new - &x;
        if norm2(&delx) < tol * norm2(&x) {
            // The fresh QP multipliers may already certify optimality at `x`; otherwise
            // allow a few more (superlinearly shrinking) steps before giving up.
            if kkt_satisfied(&c, &a, &lambda, &ce, &ci, tol) {
                info = 101;
                break;
            }
            small_steps += 1;
            if small_steps >= 3 {
                info = 104;
                break;
            }
        } else {
            small_steps = 0;
        }
        // Damped BFGS update of the Lagrangian Hessian approximation.
        let y = &c_new - &c - &(&a_new - &a).t().dot(&lambda);
        let bd = b.dot(&delx);
        let d1 = delx.dot(&bd);
        let t2 = delx.dot(&y);
        let theta = if t2 < 0.2 * d1 { 0.8 * d1 / (d1 - t2) } else { 1.0 };
        let r = &y * theta + &bd * (1.0 - theta);
        let d2 = delx.dot(&r);
        if d1 == 0.0 || d2 == 0.0 {
            info = 102;
            break;
        }
        for i in 0..n {
            for j in 0..n {
                b[[i, j]] += -bd[i] * bd[j] / d1 + r[i] * r[j] / d2;
            }
        }
        x = x_new;
        obj = obj_new;
        c = c_new;
        ce = ce_new;
        f = f_new;
        ci = ci_new;
        cm = cm_new;
        a = a_new;
    }
    if iter >= maxiter {
        info = 103;
    }
    Ok(SqpResult {
        x: to_col(&x),
        obj,
        info,
        iter,
        nf: pb.nf,
        lambda: to_col(&lambda),
    })
}

// ---------------------------------------------------------------------------------------
// Linear least squares
// ---------------------------------------------------------------------------------------

/// Ordinary least squares estimate for the multivariate model `y = x*beta + e` with
/// `E(e) = 0`, `cov(vec(e)) = kron(s, I)`.
///
/// `beta` minimises `||y - x*beta||_F`: when `x'x` is positive definite it is obtained from
/// the normal equations by Cholesky (`beta = (x'x)^-1 x'y`), otherwise as the
/// minimum-norm solution `pinv(x)*y`. Returns `(beta, sigma, r)` with residuals
/// `r = y - x*beta` and `sigma = r'r / (rows(x) - rank(x))`.
pub fn ols(y: &Matrix, x: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let (nr, nc) = x.dim();
    if nr != y.nrows() {
        return Err(Error::new("ols: number of rows of X and Y must be equal"));
    }
    let z = x.t().dot(x);
    let (beta, rnk) = match chol_lower(&z) {
        Some(l) => {
            let w = lower_solve(&l, &x.t().dot(y));
            let lt = l.t().to_owned();
            // Back substitution with the upper factor L'.
            let mut b = w;
            for col in 0..b.ncols() {
                for i in (0..nc).rev() {
                    let s: f64 = (i + 1..nc).map(|k| lt[[i, k]] * b[[k, col]]).sum();
                    b[[i, col]] = (b[[i, col]] - s) / lt[[i, i]];
                }
            }
            (b, nc)
        }
        None => (pinv(x).dot(y), rank(&z)),
    };
    let r = y - &x.dot(&beta);
    let sigma = r.t().dot(&r) / (nr as f64 - rnk as f64);
    Ok((beta, sigma, r))
}

/// Generalized least squares estimate for `y = x*b + e` with `E(e) = 0` and
/// `cov(vec(e)) = (s^2) o` for a symmetric positive definite `o` of size
/// `rows(y)*cols(y)`.
///
/// With `W = o^(-1/2)` and `z = W kron(I, x)`, the estimate minimises
/// `||W (vec(y) - kron(I, x) vec(b))||`, i.e. `vec(b) = (z'z)^-1 z' W vec(y)` (or
/// `pinv(z) W vec(y)` when `z'z` is rank deficient). Returns `(beta, v, r)` with
/// `r = y - x*beta` and `v = vec(r)' o^-1 vec(r) / (rows(x)*cols(y) - rank(z'z))`.
/// (Octave's `gls.m` divides by the residual matrix here, an apparent bug; the rank is
/// used instead.)
pub fn gls(y: &Matrix, x: &Matrix, o: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let (rx, cx) = x.dim();
    let (ry, cy) = y.dim();
    if rx != ry {
        return Err(Error::new("gls: number of rows of X and Y must be equal"));
    }
    if o.nrows() != o.ncols() || o.nrows() != ry * cy {
        return Err(Error::new(
            "gls: matrix O must be square matrix with rows = rows (Y) * cols (Y)",
        ));
    }
    let (vals, vecs) = sym_eig(o);
    if vals.iter().any(|&v| v <= 0.0) {
        return Err(Error::new("gls: matrix O must be positive definite"));
    }
    let scaled = |p: f64| {
        let mut m = vecs.clone();
        for j in 0..vals.len() {
            let s = vals[j].powf(p);
            m.column_mut(j).mapv_inplace(|v| v * s);
        }
        m.dot(&vecs.t())
    };
    let w = scaled(-0.5);
    let oinv = scaled(-1.0);
    let mut kr = Matrix::zeros((rx * cy, cx * cy));
    for blk in 0..cy {
        for i in 0..rx {
            for j in 0..cx {
                kr[[blk * rx + i, blk * cx + j]] = x[[i, j]];
            }
        }
    }
    let z = w.dot(&kr);
    let y1 = w.dot(&to_col(&flat(y)));
    let u = z.t().dot(&z);
    let rk = rank(&u);
    let bvec = if rk == cx * cy {
        solve_or_pinv(&u, &z.t().dot(&y1))
    } else {
        pinv(&z).dot(&y1)
    };
    let beta = Matrix::from_shape_fn((cx, cy), |(i, j)| bvec[[j * cx + i, 0]]);
    let r = y - &x.dot(&beta);
    let rv = flat(&r);
    let v = rv.dot(&oinv.dot(&rv)) / (rx as f64 * cy as f64 - rk as f64);
    Ok((beta, crate::scalar(v), r))
}

/// Weighted / generalized least-squares solution of `A x = b` with covariance `V`.
///
/// `V` may be omitted (ordinary least squares), a vector of observation weights `w`
/// (rows are scaled by `sqrt(w)`, minimising `sum w_i r_i^2`) or a covariance matrix
/// (`V = B B'` by Cholesky, falling back to the eigen-decomposition of its positive part;
/// the system is whitened to `B\A x = B\b`). Then `x = pinv(A) b`,
/// `mse = ||b - A x||^2 / (n - p)` per column, `S = mse * pinv(A) pinv(A)'` (the estimated
/// covariance of `x`, only for a single right-hand side) and `stdx = sqrt(diag(S))`.
/// Returns `(x, stdx, mse, S)`; `S` is `None` for multiple right-hand sides.
pub fn lscov(a: &Matrix, b: &Matrix, v: Option<&Matrix>) -> Result<(Matrix, Matrix, Matrix, Option<Matrix>)> {
    let (n, p) = a.dim();
    if n != b.nrows() {
        return Err(Error::new("lscov: A and B must have the same number of rows"));
    }
    let (mut a, mut b) = (a.clone(), b.clone());
    if let Some(v) = v.filter(|v| !v.is_empty()) {
        if is_vector(v) && !(v.nrows() == n && v.ncols() == n && n > 1) {
            if v.len() != n {
                return Err(Error::new(
                    "lscov: vector V must have n (number of row in A) elements ",
                ));
            }
            let w = flat(v);
            for i in 0..n {
                let s = w[i].sqrt();
                a.row_mut(i).mapv_inplace(|x| x * s);
                b.row_mut(i).mapv_inplace(|x| x * s);
            }
        } else {
            if v.dim() != (n, n) {
                return Err(Error::new(
                    "lscov: matrix V must be square with the same number of rows as A",
                ));
            }
            match chol_lower(v) {
                Some(l) => {
                    a = lower_solve(&l, &a);
                    b = lower_solve(&l, &b);
                }
                None => {
                    let (vals, vecs) = sym_eig(v);
                    let keep: Vec<usize> = (0..n).filter(|&i| vals[i] > 0.0).collect();
                    let mut bm = vecs.select(Axis(1), &keep);
                    for (k, &i) in keep.iter().enumerate() {
                        let s = vals[i].sqrt();
                        bm.column_mut(k).mapv_inplace(|x| x * s);
                    }
                    let bp = pinv(&bm);
                    a = bp.dot(&a);
                    b = bp.dot(&b);
                }
            }
        }
    }
    let pa = pinv(&a);
    let x = pa.dot(&b);
    let res = &b - &a.dot(&x);
    let dof = n as f64 - p as f64;
    let mse = Matrix::from_shape_fn((1, b.ncols()), |(_, k)| {
        res.column(k).dot(&res.column(k)) / dof
    });
    let s = pa.dot(&pa.t());
    let stdx = Matrix::from_shape_fn((p, b.ncols()), |(i, k)| (s[[i, i]] * mse[[0, k]]).sqrt());
    let cov = (b.ncols() == 1).then(|| &s * mse[[0, 0]]);
    Ok((x, stdx, mse, cov))
}

// ---------------------------------------------------------------------------------------
// Orthogonal collocation
// ---------------------------------------------------------------------------------------

/// Result of [`colloc`].
#[derive(Clone, Debug)]
pub struct CollocResult {
    /// Collocation points (column vector of length `n + left + right`).
    pub r: Matrix,
    /// First-derivative weight matrix: `amat * f(r) ≈ f'(r)`.
    pub amat: Matrix,
    /// Second-derivative weight matrix: `bmat * f(r) ≈ f''(r)`.
    pub bmat: Matrix,
    /// Quadrature weights (normalized to sum to one): `q' * f(r) ≈ ∫_0^1 f`.
    pub q: Matrix,
}

/// Derivatives of the node polynomial `p(x) = prod (x - root_j)` at each root.
fn node_derivs(root: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nt = root.len();
    let (mut d1, mut d2, mut d3) = (vec![1.0; nt], vec![0.0; nt], vec![0.0; nt]);
    for i in 0..nt {
        for j in 0..nt {
            if j != i {
                let y = root[i] - root[j];
                d3[i] = y * d3[i] + 3.0 * d2[i];
                d2[i] = y * d2[i] + 2.0 * d1[i];
                d1[i] *= y;
            }
        }
    }
    (d1, d2, d3)
}

/// Zeros of the Jacobi polynomial `P_n^(alpha, beta)` on `[0, 1]` (Villadsen–Michelsen
/// `jcobi`), optionally with the end points 0 and 1 appended.
fn jcobi(n: usize, left: bool, right: bool, alpha: f64, beta: f64) -> Result<Vec<f64>> {
    let ab = alpha + beta;
    let ad = beta - alpha;
    let ap = beta * alpha;
    let mut c1 = vec![0.0; n.max(1)];
    let mut c2 = vec![0.0; n.max(1)];
    c1[0] = (ad / (ab + 2.0) + 1.0) / 2.0;
    for i in 1..n {
        let z1 = i as f64;
        let mut z = ab + 2.0 * z1;
        c1[i] = (ab * ad / z / (z + 2.0) + 1.0) / 2.0;
        if i == 1 {
            c2[i] = (ab + ap + z1) / z / z / (z + 1.0);
        } else {
            z *= z;
            let mut y = z1 * (ab + z1);
            y *= ap + y;
            c2[i] = y / z / (z - 1.0);
        }
    }
    let mut roots: Vec<f64> = Vec::with_capacity(n + 2);
    let mut x = 0.0;
    for i in 0..n {
        let mut k = 0;
        loop {
            let (mut xd, mut xn, mut xd1, mut xn1) = (0.0, 1.0, 0.0, 0.0);
            for j in 0..n {
                let xp = (c1[j] - x) * xn - c2[j] * xd;
                let xp1 = (c1[j] - x) * xn1 - c2[j] * xd1 - xn;
                xd = xn;
                xd1 = xn1;
                xn = xp;
                xn1 = xp1;
            }
            let mut zc = 1.0;
            let mut z = xn / xn1;
            for r in roots.iter().take(i) {
                zc -= z / (x - r);
            }
            z /= zc;
            x -= z;
            k += 1;
            if k > 100 || z.is_nan() {
                return Err(Error::new("colloc: jcobi: newton iteration failed"));
            }
            if z.abs() <= 100.0 * f64::EPSILON {
                break;
            }
        }
        roots.push(x);
        x += f64::EPSILON.sqrt();
    }
    if left {
        roots.insert(0, 0.0);
    }
    if right {
        roots.push(1.0);
    }
    Ok(roots)
}

/// Orthogonal collocation weights on `[0, 1]` (Villadsen & Michelsen, "Solution of
/// Differential Equation Models by Polynomial Approximation").
///
/// The interior points are the `n` zeros of the shifted Legendre polynomial (Jacobi
/// `alpha = beta = 0`); `left`/`right` add the end points 0 and 1. With the node polynomial
/// `p(x) = prod (x - r_j)`, the Lagrange interpolant derivative weights are
/// `A_ij = p'(r_i) / (p'(r_j) (r_i - r_j))` (`A_ii = p''(r_i) / (2 p'(r_i))`) and
/// `B_ij = A_ij (p''(r_i)/p'(r_i) - 2/(r_i - r_j))` (`B_ii = p'''(r_i) / (3 p'(r_i))`).
/// The quadrature weights are `q_j ∝ r_j (1 - r_j) / p'(r_j)^2` (dividing by `r_j^2` /
/// `(1 - r_j)^2` when the corresponding end point is excluded), normalised to sum to one;
/// end points therefore receive zero weight (Gauss quadrature on the interior points).
pub fn colloc(n: usize, left: bool, right: bool) -> Result<CollocResult> {
    let nt = n + left as usize + right as usize;
    if nt < 1 {
        return Err(Error::new(
            "colloc: the total number of roots (N + \"left\" + \"right\") must be >= 1",
        ));
    }
    let root = jcobi(n, left, right, 0.0, 0.0)?;
    let (d1, d2, d3) = node_derivs(&root);
    let mut amat = Matrix::zeros((nt, nt));
    let mut bmat = Matrix::zeros((nt, nt));
    for i in 0..nt {
        for j in 0..nt {
            if i == j {
                amat[[i, i]] = d2[i] / d1[i] / 2.0;
                bmat[[i, i]] = d3[i] / d1[i] / 3.0;
            } else {
                let y = root[i] - root[j];
                let v = d1[i] / d1[j] / y;
                amat[[i, j]] = v;
                bmat[[i, j]] = v * (d2[i] / d1[i] - 2.0 / y);
            }
        }
    }
    let mut q: Vec<f64> = (0..nt)
        .map(|j| {
            let x = root[j];
            let mut ax = x * (1.0 - x);
            if !left {
                ax = ax / x / x;
            }
            if !right {
                ax = ax / (1.0 - x) / (1.0 - x);
            }
            ax / (d1[j] * d1[j])
        })
        .collect();
    let s: f64 = q.iter().sum();
    for v in q.iter_mut() {
        *v /= s;
    }
    Ok(CollocResult {
        r: crate::col(root),
        amat,
        bmat,
        q: crate::col(q),
    })
}

// ---------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------

fn opt_str(m: &Matrix, name: &str, what: &str) -> Result<String> {
    if m.is_empty() {
        return Ok(String::new());
    }
    decode_str(m).ok_or_else(|| Error::new(format!("{name}: {what} must be a string")))
}

/// Name-based dispatch for this module's builtins; `Ok(None)` when `name` is not handled.
///
/// Handled forms (missing trailing arguments may also be `[]`):
/// `[xopt, fmin, errnum] = glpk(c, A, b[, lb, ub[, ctype, vartype, sense[, param]]])`
/// (strings as character-code vectors; `param` is ignored),
/// `[x, obj, info, lambda] = qp(x0, H[, q[, A, b[, lb, ub[, A_lb, A_in, A_ub]]]])`,
/// `[x, minval, exitflag] = pqpnonneg(c, d[, x0])`, `[beta, sigma, r] = ols(y, x)`,
/// `[beta, v, r] = gls(y, x, o)`, `[x, stdx, mse, S] = lscov(A, b[, V[, alg]])` and
/// `[r, amat, bmat, q] = colloc(n[, "left"][, "right"])`.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let (min_args, max_args, max_out) = match name {
        "glpk" => (3, 9, 3),
        "qp" => (2, 10, 4),
        "pqpnonneg" => (2, 3, 3),
        "ols" => (2, 2, 3),
        "gls" => (3, 3, 3),
        "lscov" => (2, 4, 4),
        "colloc" => (1, 3, 4),
        _ => return Ok(None),
    };
    if args.len() < min_args || args.len() > max_args {
        return Err(Error::new(format!("Invalid call to {name}")));
    }
    if nargout > max_out {
        return Err(too_many(name));
    }
    let empty = Matrix::zeros((0, 0));
    let arg = |i: usize| args.get(i).unwrap_or(&empty);
    let opt = |i: usize| args.get(i).filter(|m| !m.is_empty());
    let mut outs: Vec<Matrix> = match name {
        "glpk" => {
            let ctype = opt_str(arg(5), name, "CTYPE")?;
            let vartype = opt_str(arg(6), name, "VARTYPE")?;
            let sense = match opt(7) {
                Some(s) => {
                    if crate::as_scalar(s)? >= 0.0 {
                        1
                    } else {
                        -1
                    }
                }
                None => 1,
            };
            let r = glpk(&args[0], &args[1], &args[2], opt(3), opt(4), &ctype, &vartype, sense)?;
            vec![r.xopt, crate::scalar(r.fmin), crate::scalar(r.errnum as f64)]
        }
        "qp" => {
            let r = qp(
                arg(0),
                arg(1),
                arg(2),
                arg(3),
                arg(4),
                arg(5),
                arg(6),
                arg(7),
                arg(8),
                arg(9),
                0,
            )?;
            vec![r.x, crate::scalar(r.obj), crate::scalar(r.info as f64), r.lambda]
        }
        "pqpnonneg" => {
            let (x, minval, flag) = pqpnonneg(&args[0], &args[1], opt(2))?;
            vec![x, crate::scalar(minval), crate::scalar(flag as f64)]
        }
        "ols" => {
            let (b, s, r) = ols(&args[0], &args[1])?;
            vec![b, s, r]
        }
        "gls" => {
            let (b, v, r) = gls(&args[0], &args[1], &args[2])?;
            vec![b, v, r]
        }
        "lscov" => {
            let (x, stdx, mse, s) = lscov(&args[0], &args[1], opt(2))?;
            let mut v = vec![x, stdx, mse];
            if nargout > 3 {
                v.push(s.ok_or_else(|| {
                    Error::new("lscov: S output for multiple right-hand sides is not supported")
                })?);
            }
            v
        }
        "colloc" => {
            let nv = crate::as_scalar(&args[0])?;
            if nv < 0.0 || nv.fract() != 0.0 || !nv.is_finite() {
                return Err(Error::new("colloc: N must be a non-negative integer"));
            }
            let (mut left, mut right) = (false, false);
            for a in &args[1..] {
                let s = decode_str(a).ok_or_else(|| {
                    Error::new("colloc: optional arguments must be strings")
                })?;
                match s.as_str() {
                    "r" | "R" | "right" => right = true,
                    "l" | "L" | "left" => left = true,
                    _ => {
                        return Err(Error::new(
                            "colloc: string argument must be \"left\" or \"right\"",
                        ));
                    }
                }
            }
            let r = colloc(nv as usize, left, right)?;
            vec![r.r, r.amat, r.bmat, r.q]
        }
        _ => unreachable!(),
    };
    outs.truncate(nargout.max(1));
    Ok(Some(outs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col};

    fn close(a: &Matrix, b: &Matrix, tol: f64) -> bool {
        a.dim() == b.dim() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn lp_two_inequalities() {
        let c = col(vec![-1.0, -1.0]);
        let a = array![[1.0, 2.0], [3.0, 1.0]];
        let b = col(vec![4.0, 6.0]);
        let r = glpk(&c, &a, &b, None, None, "UU", "", 1).unwrap();
        assert_eq!((r.status, r.errnum), (5, 0));
        assert!(close(&r.xopt, &col(vec![1.6, 1.2]), 1e-10));
        assert!((r.fmin + 2.8).abs() < 1e-10);
        // Duals: c = A' lambda with lambda <= 0 for '<=' rows when minimising.
        assert!(close(&r.lambda, &col(vec![-0.4, -0.2]), 1e-10));
        assert!(close(&r.redcosts, &col(vec![0.0, 0.0]), 1e-10));
        // Maximisation of x + y gives the same point.
        let r = glpk(&col(vec![1.0, 1.0]), &a, &b, None, None, "UU", "CC", -1).unwrap();
        assert!(close(&r.xopt, &col(vec![1.6, 1.2]), 1e-10));
        assert!((r.fmin - 2.8).abs() < 1e-10);
    }

    #[test]
    fn lp_equality_and_dispatch_defaults() {
        // min x + 2y + 3z s.t. x + y + z = 1, x - y = 0, x,y,z >= 0 -> x = y = 0.5.
        let c = col(vec![1.0, 2.0, 3.0]);
        let a = array![[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]];
        let b = col(vec![1.0, 0.0]);
        let out = dispatch("glpk", &[c, a, b], 3).unwrap().unwrap();
        assert!(close(&out[0], &col(vec![0.5, 0.5, 0.0]), 1e-12));
        assert!((out[1][[0, 0]] - 1.5).abs() < 1e-12);
        assert_eq!(out[2][[0, 0]], 0.0);
        // Octave's documented glpk example (maximisation with U constraints).
        let c = col(vec![10.0, 6.0, 4.0]);
        let a = array![[1.0, 1.0, 1.0], [10.0, 4.0, 5.0], [2.0, 2.0, 6.0]];
        let b = col(vec![100.0, 600.0, 300.0]);
        let ct = col("UUU".bytes().map(f64::from).collect());
        let args = [c, a, b, col(vec![0.0; 3]), Matrix::zeros((0, 0)), ct, Matrix::zeros((0, 0)), crate::scalar(-1.0)];
        let out = dispatch("glpk", &args, 2).unwrap().unwrap();
        assert!(close(&out[0], &col(vec![100.0 / 3.0, 200.0 / 3.0, 0.0]), 1e-9));
        assert!((out[1][[0, 0]] - 2200.0 / 3.0).abs() < 1e-9);
        assert!(dispatch("glpk", &args[..2], 1).is_err());
        assert!(dispatch("glpk", &args, 4).is_err());
    }

    #[test]
    fn lp_unbounded_infeasible_and_bounds() {
        let a = array![[1.0, -1.0]];
        let r = glpk(&col(vec![-1.0, 0.0]), &a, &col(vec![1.0]), None, None, "L", "", 1).unwrap();
        assert_eq!(r.status, 6);
        let r = glpk(&col(vec![1.0, 1.0]), &array![[1.0, 1.0]], &col(vec![-1.0]), None, None, "U", "", 1)
            .unwrap();
        assert_eq!(r.status, 4);
        assert!(r.xopt[[0, 0]].is_nan());
        // Free and double-bounded variables: min x s.t. -3 <= x + y <= 3, y in [-1, 1].
        let lb = col(vec![f64::NEG_INFINITY, -1.0]);
        let ub = col(vec![f64::INFINITY, 1.0]);
        let r = glpk(&col(vec![1.0, 0.0]), &array![[1.0, 1.0]], &col(vec![3.0]), Some(&lb), Some(&ub), "D", "", 1)
            .unwrap();
        assert_eq!(r.status, 5);
        assert!((r.fmin + 4.0).abs() < 1e-10);
        assert!(close(&r.xopt, &col(vec![-4.0, 1.0]), 1e-10));
    }

    #[test]
    fn integer_lp_branch_and_bound() {
        // max 5x + 4y s.t. 6x + 4y <= 24, x + 2y <= 6; LP optimum (3, 1.5), integer (4, 0).
        let c = col(vec![5.0, 4.0]);
        let a = array![[6.0, 4.0], [1.0, 2.0]];
        let b = col(vec![24.0, 6.0]);
        let r = glpk(&c, &a, &b, None, None, "UU", "II", -1).unwrap();
        assert_eq!(r.status, 5);
        assert!(close(&r.xopt, &col(vec![4.0, 0.0]), 1e-9));
        assert!((r.fmin - 20.0).abs() < 1e-9);
        // max x + y s.t. 2x + 2y <= 3 with integers -> objective 1.
        let r = glpk(&col(vec![1.0, 1.0]), &array![[2.0, 2.0]], &col(vec![3.0]), None, None, "U", "II", -1)
            .unwrap();
        assert!((r.fmin - 1.0).abs() < 1e-9);
        // Integer infeasible: 2x = 1.
        let r = glpk(&col(vec![1.0]), &array![[2.0]], &col(vec![1.0]), None, None, "S", "I", 1).unwrap();
        assert_eq!(r.status, 4);
    }

    #[test]
    fn qp_equality_and_bounds() {
        // min 0.5|x|^2 - [1 2 3]x s.t. sum x = 1, 0 <= x <= 1 -> x = (0, 0, 1)?
        // KKT: x_i = q_i + mu clipped; x = (0, 0, 1) with mu = -2: x3 = 3 - 2 = 1.
        let h = Matrix::eye(3);
        let q = col(vec![-1.0, -2.0, -3.0]);
        let a = array![[1.0, 1.0, 1.0]];
        let b = col(vec![1.0]);
        let lb = col(vec![0.0; 3]);
        let ub = col(vec![1.0; 3]);
        let e = Matrix::zeros((0, 0));
        let r = qp(&e, &h, &q, &a, &b, &lb, &ub, &e, &e, &e, 0).unwrap();
        assert_eq!(r.info, 0);
        assert!(close(&r.x, &col(vec![0.0, 0.0, 1.0]), 1e-9));
        assert!((r.obj + 2.5).abs() < 1e-9);
        // Stationarity: Hx + q = A' lambda.
        let n_l = r.lambda.len();
        assert_eq!(n_l, 1 + 6);
        // Interior solution, equality only: min 0.5|x|^2 s.t. x1 + x2 = 2 -> (1, 1).
        let r = qp(&e, &Matrix::eye(2), &e, &array![[1.0, 1.0]], &col(vec![2.0]), &e, &e, &e, &e, &e, 0)
            .unwrap();
        assert!(close(&r.x, &col(vec![1.0, 1.0]), 1e-10));
        assert!(close(&r.lambda, &col(vec![1.0]), 1e-10));
    }

    #[test]
    fn qp_octave_cases_via_dispatch() {
        // Bug #40536: x >= 1 via A_in with infeasible start.
        let e = Matrix::zeros((0, 0));
        let s = crate::scalar;
        let args = [s(0.0), s(1.0), s(0.0), e.clone(), e.clone(), e.clone(), e.clone(), s(1.0), s(1.0), s(f64::INFINITY)];
        let out = dispatch("qp", &args, 4).unwrap().unwrap();
        assert!((out[0][[0, 0]] - 1.0).abs() < 1e-12);
        assert!((out[1][[0, 0]] - 0.5).abs() < 1e-12);
        assert_eq!(out[2][[0, 0]], 0.0);
        // Bug #64346 with AllowSemidefinite: x = [1/2; 1/2].
        let args = [e.clone(), array![[1.0, 1.0], [1.0, 1.0]], col(vec![-1.0, -1.0]), array![[1.0, -1.0]], s(0.0), col(vec![0.0, 0.0]), col(vec![10.0, 10.0])];
        let out = dispatch("qp", &args, 3).unwrap().unwrap();
        assert!(close(&out[0], &col(vec![0.5, 0.5]), 1e-10));
        // Infeasible constraints.
        let args = [e.clone(), s(1.0), e.clone(), s(1.0), s(2.0), s(0.0), s(1.0)];
        let out = dispatch("qp", &args, 3).unwrap().unwrap();
        assert_eq!(out[2][[0, 0]], 6.0);
        // Unbounded linear objective.
        let out = dispatch("qp", &[e.clone(), s(0.0), s(-1.0), e.clone(), e.clone(), s(0.0), e.clone()], 3)
            .unwrap()
            .unwrap();
        assert_eq!(out[2][[0, 0]], 3.0);
    }

    #[test]
    fn pqpnonneg_solution() {
        let c = array![[2.0, 1.0], [1.0, 2.0]];
        let d = col(vec![-1.0, 1.0]);
        let (x, minval, flag) = pqpnonneg(&c, &d, None).unwrap();
        assert!(close(&x, &col(vec![0.5, 0.0]), 1e-12));
        assert!((minval + 0.25).abs() < 1e-12);
        assert!(flag > 0);
        let out = dispatch("pqpnonneg", &[c, col(vec![-3.0, -3.0]), col(vec![5.0, 0.0])], 3).unwrap().unwrap();
        assert!(close(&out[0], &col(vec![1.0, 1.0]), 1e-12));
        assert!((out[1][[0, 0]] + 3.0).abs() < 1e-12);
    }

    type NoCon = fn(&Matrix) -> Result<Matrix>;

    #[test]
    fn sqp_rosenbrock_with_equality() {
        let phi = |x: &Matrix| Ok((1.0 - x[[0, 0]]).powi(2) + 100.0 * (x[[1, 0]] - x[[0, 0]].powi(2)).powi(2));
        let g = |x: &Matrix| Ok(crate::scalar(x[[0, 0]] + x[[1, 0]] - 1.0));
        let r = sqp(&col(vec![-1.0, 2.0]), phi, Some(g), None::<NoCon>, None, None, 0, 0.0).unwrap();
        let (x, y) = (r.x[[0, 0]], r.x[[1, 0]]);
        assert!((x + y - 1.0).abs() < 1e-8);
        // KKT: the objective gradient is parallel to (1, 1).
        let gx = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x);
        let gy = 200.0 * (y - x * x);
        assert!((gx - gy).abs() < 1e-5, "{gx} {gy} info {}", r.info);
        assert_eq!(r.info, 101);
        assert!((r.lambda[[0, 0]] - gy).abs() < 1e-4);
        // Bound constrained: min (x - 2)^2 with x <= 1.
        let r = sqp(
            &col(vec![0.0]),
            |x: &Matrix| Ok((x[[0, 0]] - 2.0).powi(2)),
            None::<NoCon>,
            None::<NoCon>,
            None,
            Some(&col(vec![1.0])),
            0,
            0.0,
        )
        .unwrap();
        assert!((r.x[[0, 0]] - 1.0).abs() < 1e-8);
    }

    #[test]
    fn sqp_octave_doc_example() {
        let phi = |x: &Matrix| {
            let p: f64 = x.iter().product();
            Ok(p.exp() - 0.5 * (x[[0, 0]].powi(3) + x[[1, 0]].powi(3) + 1.0).powi(2))
        };
        let g = |x: &Matrix| {
            let v: Vec<f64> = x.iter().copied().collect();
            Ok(col(vec![
                v.iter().map(|a| a * a).sum::<f64>() - 10.0,
                v[1] * v[2] - 5.0 * v[3] * v[4],
                v[0].powi(3) + v[1].powi(3) + 1.0,
            ]))
        };
        let x0 = col(vec![-1.8, 1.7, 1.9, -0.8, -0.8]);
        let r = sqp(&x0, phi, Some(g), None::<NoCon>, None, None, 0, 0.0).unwrap();
        let expect = col(vec![-1.71714, 1.59571, 1.82725, -0.76364, -0.76364]);
        assert!(close(&r.x, &expect, 1e-4), "{:?} info {}", r.x, r.info);
        assert!((r.obj - 0.053950).abs() < 1e-5);
        assert_eq!(r.info, 101);
    }

    #[test]
    fn ols_gls_lscov() {
        let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]];
        let y = col(vec![1.0, 3.0, 4.0, 7.0]);
        let (beta, sigma, r) = ols(&y, &x).unwrap();
        let direct = crate::linalg::solve(&x.t().dot(&x), &x.t().dot(&y)).unwrap();
        assert!(close(&beta, &direct, 1e-12));
        assert!(close(&r, &(&y - &x.dot(&beta)), 1e-12));
        let rss: f64 = r.iter().map(|v| v * v).sum();
        assert!((sigma[[0, 0]] - rss / 2.0).abs() < 1e-12);
        // gls with identity covariance equals ols.
        let (bg, v, _) = gls(&y, &x, &Matrix::eye(4)).unwrap();
        assert!(close(&bg, &beta, 1e-12));
        assert!((v[[0, 0]] - rss / 2.0).abs() < 1e-12);
        // lscov: Octave/Matlab documentation example.
        let x1 = [0.2, 0.5, 0.6, 0.8, 1.0, 1.1];
        let x2 = [0.1, 0.3, 0.4, 0.9, 1.1, 1.4];
        let xm = Matrix::from_shape_fn((6, 3), |(i, j)| [1.0, x1[i], x2[i]][j]);
        let yv = col(vec![0.17, 0.26, 0.28, 0.23, 0.27, 0.34]);
        let (b, se, mse, s) = lscov(&xm, &yv, None).unwrap();
        assert!(close(&b, &col(vec![0.1203, 0.3284, -0.1312]), 1e-4));
        assert!(close(&se, &col(vec![0.0643, 0.2267, 0.1488]), 1e-4));
        assert!((mse[[0, 0]] - 0.0015).abs() < 1e-4);
        let s_exp = array![[0.0041, -0.0130, 0.0075], [-0.0130, 0.0514, -0.0328], [0.0075, -0.0328, 0.0221]];
        assert!(close(&s.unwrap(), &s_exp, 1e-4));
        let w = col(vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.1]);
        let (bw, sew, _, _) = lscov(&xm, &yv, Some(&w)).unwrap();
        assert!(close(&bw, &col(vec![0.1046, 0.4614, -0.2621]), 1e-4));
        assert!(close(&sew, &col(vec![0.0309, 0.1152, 0.0814]), 1e-4));
        let vm = Matrix::from_elem((6, 6), 0.2) + Matrix::eye(6) * 0.8;
        let (bv, sev, msev, _) = lscov(&xm, &yv, Some(&vm)).unwrap();
        assert!(close(&bv, &col(vec![0.1203, 0.3284, -0.1312]), 1e-4));
        assert!(close(&sev, &col(vec![0.0672, 0.2267, 0.1488]), 1e-4));
        assert!((msev[[0, 0]] - 0.0019).abs() < 1e-4);
    }

    #[test]
    fn colloc_values() {
        let r = colloc(1, false, false).unwrap();
        assert!(close(&r.r, &col(vec![0.5]), 1e-15));
        assert!(close(&r.amat, &array![[0.0]], 1e-15));
        assert!(close(&r.bmat, &array![[0.0]], 1e-15));
        assert!(close(&r.q, &col(vec![1.0]), 1e-15));
        let r = colloc(1, true, true).unwrap();
        assert!(close(&r.r, &col(vec![0.0, 0.5, 1.0]), 1e-15));
        let a = array![[-3.0, 4.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -4.0, 3.0]];
        assert!(close(&r.amat, &a, 1e-12));
        assert!(close(&r.bmat, &array![[4.0, -8.0, 4.0], [4.0, -8.0, 4.0], [4.0, -8.0, 4.0]], 1e-12));
        // Two interior points: Gauss-Legendre nodes on [0, 1] with equal weights.
        let r = colloc(2, false, false).unwrap();
        let d = 0.5 / 3f64.sqrt();
        assert!(close(&r.r, &col(vec![0.5 - d, 0.5 + d]), 1e-14));
        assert!(close(&r.q, &col(vec![0.5, 0.5]), 1e-14));
        let left = col("left".bytes().map(f64::from).collect::<Vec<_>>()).t().to_owned();
        let out = dispatch("colloc", &[crate::scalar(1.0), left], 1).unwrap().unwrap();
        assert!(close(&out[0], &col(vec![0.0, 0.5]), 1e-15));
        assert!(dispatch("colloc", &[crate::scalar(0.0)], 1).is_err());
    }
}
