//! Matrix functions, factorizations, solvers and famous test matrices.
//!
//! Everything here works on real matrices. When the mathematically correct result of a matrix
//! function would be complex (for example `sqrtm` of a matrix with a negative eigenvalue), an
//! Octave-style error is returned instead of a wrong real result.

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result, decomp, scalar};
use ndarray::s;
use std::ops::Range;

const EPS: f64 = f64::EPSILON;

/// Dispatches the builtins implemented in this module. Returns Ok(None) for other names.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let two = nargout >= 2;
    let out = match name {
        "hess" => {
            check_args(name, args, 1, 1, nargout, 2)?;
            let (p, h) = hess(&args[0])?;
            if two { vec![p, h] } else { vec![h] }
        }
        "schur" => {
            if args.len() > 1 {
                return Err(Error::new("schur: options are not supported"));
            }
            check_args(name, args, 1, 1, nargout, 2)?;
            let (u, t) = schur(&args[0])?;
            if two { vec![u, t] } else { vec![t] }
        }
        "sqrtm" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            vec![sqrtm(&args[0])?]
        }
        "logm" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            vec![logm(&args[0])?]
        }
        "sylvester" => {
            check_args(name, args, 3, 3, nargout, 1)?;
            vec![sylvester(&args[0], &args[1], &args[2])?]
        }
        "rcond" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            vec![scalar(rcond(&args[0])?)]
        }
        "linsolve" => {
            if args.len() == 3 {
                return Err(Error::new(
                    "linsolve: the options argument is not supported",
                ));
            }
            check_args(name, args, 2, 2, nargout, 1)?;
            vec![linsolve(&args[0], &args[1])?]
        }
        "rref" => {
            check_args(name, args, 1, 2, nargout, 2)?;
            let tol = args
                .get(1)
                .map(|t| scalar_arg(name, t, "TOL"))
                .transpose()?;
            let (r, k) = rref(&args[0], tol)?;
            if two { vec![r, k] } else { vec![r] }
        }
        "givens" => {
            check_args(name, args, 2, 2, nargout, 2)?;
            let x = scalar_arg(name, &args[0], "X")?;
            let y = scalar_arg(name, &args[1], "Y")?;
            let (c, s) = givens(x, y);
            if two {
                vec![scalar(c), scalar(s)]
            } else {
                vec![givens_matrix(c, s)]
            }
        }
        "planerot" => {
            check_args(name, args, 1, 1, nargout, 2)?;
            let (g, y) = planerot(&args[0])?;
            if two { vec![g, y] } else { vec![g] }
        }
        "mgorth" => {
            check_args(name, args, 2, 2, nargout, 2)?;
            let (y, h) = mgorth(&args[0], &args[1])?;
            if two { vec![y, h] } else { vec![y] }
        }
        "balance" => {
            if args.len() > 1 {
                return Err(Error::new(
                    "balance: options and generalized balancing are not supported",
                ));
            }
            check_args(name, args, 1, 1, nargout, 2)?;
            let (dd, aa) = balance(&args[0])?;
            if two { vec![dd, aa] } else { vec![aa] }
        }
        "housh" => {
            check_args(name, args, 3, 3, nargout, 3)?;
            let j = int_arg(name, &args[1], "J")?;
            let z = scalar_arg(name, &args[2], "Z")?;
            let (v, beta, zer) = housh(&args[0], j, z)?;
            vec![v, scalar(beta), scalar(if zer { 1.0 } else { 0.0 })]
        }
        "cholinv" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            vec![cholinv(&args[0])?]
        }
        "chol2inv" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            vec![chol2inv(&args[0])?]
        }
        "subspace" => {
            check_args(name, args, 2, 2, nargout, 1)?;
            vec![subspace(&args[0], &args[1])?]
        }
        "condeig" => {
            check_args(name, args, 1, 1, nargout, 3)?;
            if nargout >= 2 {
                let (v, l, c) = condeig_full(&args[0])?;
                vec![v, l, c]
            } else {
                vec![condeig(&args[0])?]
            }
        }
        "pascal" => {
            check_args(name, args, 1, 2, nargout, 1)?;
            let n = int_arg(name, &args[0], "N")?;
            let t = args
                .get(1)
                .map(|t| int_arg(name, t, "T"))
                .transpose()?
                .unwrap_or(0);
            vec![pascal(n.max(0) as usize, t)?]
        }
        "rosser" => {
            check_args(name, args, 0, 0, nargout, 1)?;
            vec![rosser()]
        }
        "wilkinson" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            let n = int_arg(name, &args[0], "N")
                .ok()
                .filter(|&n| n >= 0)
                .ok_or_else(|| Error::new("wilkinson: N must be a non-negative integer"))?;
            vec![wilkinson(n as usize)]
        }
        "hadamard" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            vec![hadamard(int_arg(name, &args[0], "N")?)?]
        }
        "invhilb" => {
            check_args(name, args, 1, 1, nargout, 1)?;
            let n = int_arg(name, &args[0], "N")
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| Error::new("invhilb: N must be a scalar integer >= 1"))?;
            vec![invhilb(n as usize)]
        }
        _ => return Ok(None),
    };
    Ok(Some(out))
}

// ---------------------------------------------------------------------------------------------
// Argument helpers
// ---------------------------------------------------------------------------------------------

fn check_args(
    name: &str,
    args: &[Matrix],
    min: usize,
    max: usize,
    nargout: usize,
    max_out: usize,
) -> Result<()> {
    if args.len() < min || args.len() > max {
        return Err(Error::new(format!("Invalid call to {name}")));
    }
    if nargout > max_out {
        return Err(Error::new(format!(
            "{name}: function called with too many outputs"
        )));
    }
    Ok(())
}

fn scalar_arg(name: &str, m: &Matrix, what: &str) -> Result<f64> {
    if m.len() != 1 {
        return Err(Error::new(format!("{name}: {what} must be a scalar")));
    }
    Ok(m[[0, 0]])
}

fn int_arg(name: &str, m: &Matrix, what: &str) -> Result<i64> {
    let v = scalar_arg(name, m, what)?;
    if v.fract() != 0.0 || !v.is_finite() {
        return Err(Error::new(format!("{name}: {what} must be an integer")));
    }
    Ok(v as i64)
}

fn square(name: &str, a: &Matrix) -> Result<usize> {
    if a.nrows() != a.ncols() {
        return Err(Error::new(format!("{name}: A must be a square matrix")));
    }
    Ok(a.nrows())
}

fn finite(name: &str, a: &Matrix) -> Result<()> {
    if a.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::new(format!(
            "{name}: A must not contain Inf or NaN values"
        )))
    }
}

fn complex_err(name: &str) -> Error {
    Error::new(format!(
        "{name}: A has negative real eigenvalues; complex results are not supported"
    ))
}

// ---------------------------------------------------------------------------------------------
// Small dense kernels
// ---------------------------------------------------------------------------------------------

/// Maximum absolute column sum (the matrix 1-norm).
fn norm1(a: &Matrix) -> f64 {
    a.columns()
        .into_iter()
        .map(|c| c.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Maximum absolute row sum (the matrix infinity-norm).
fn norm_inf(a: &Matrix) -> f64 {
    a.rows()
        .into_iter()
        .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Gaussian elimination with partial pivoting. Returns `None` when a pivot is not larger than
/// `tol * max|a| * n` (with `tol = 0` only exactly zero pivots count as singular).
fn gauss_solve(a: &Matrix, b: &Matrix, tol: f64) -> Option<Matrix> {
    let n = a.nrows();
    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if n > 0 && scale == 0.0 {
        return None;
    }
    let thresh = tol * scale * n as f64;
    let (mut m, mut x) = (a.clone(), b.clone());
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| {
                m[[i, k]]
                    .abs()
                    .total_cmp(&m[[j, k]].abs())
                    .then_with(|| j.cmp(&i))
            })
            .unwrap();
        if m[[p, k]].abs() <= thresh || m[[p, k]] == 0.0 {
            return None;
        }
        if p != k {
            for j in 0..n {
                m.swap((p, j), (k, j));
            }
            for j in 0..x.ncols() {
                x.swap((p, j), (k, j));
            }
        }
        for i in k + 1..n {
            let f = m[[i, k]] / m[[k, k]];
            if f == 0.0 {
                continue;
            }
            for j in k..n {
                m[[i, j]] -= f * m[[k, j]];
            }
            for j in 0..x.ncols() {
                x[[i, j]] -= f * x[[k, j]];
            }
        }
    }
    for c in 0..x.ncols() {
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|j| m[[i, j]] * x[[j, c]]).sum();
            x[[i, c]] = (x[[i, c]] - s) / m[[i, i]];
        }
    }
    Some(x)
}

/// Householder vector `v` and `beta` with `(I - beta*v*v') * x = alpha * e1`.
fn householder(x: &[f64]) -> Option<(Vec<f64>, f64)> {
    let sigma = x.iter().fold(0.0f64, |acc, v| acc.hypot(*v));
    if sigma == 0.0 {
        return None;
    }
    let alpha = if x[0] >= 0.0 { -sigma } else { sigma };
    let mut v = x.to_vec();
    v[0] -= alpha;
    let vv: f64 = v.iter().map(|a| a * a).sum();
    (vv != 0.0).then(|| (v, 2.0 / vv))
}

/// Applies `I - beta*v*v'` from the left to rows `r0..r0+len(v)` over the given columns.
fn reflect_rows(m: &mut Matrix, v: &[f64], beta: f64, r0: usize, cols: Range<usize>) {
    for j in cols {
        let s = beta
            * v.iter()
                .enumerate()
                .map(|(i, vi)| vi * m[[r0 + i, j]])
                .sum::<f64>();
        for (i, vi) in v.iter().enumerate() {
            m[[r0 + i, j]] -= s * vi;
        }
    }
}

/// Applies `I - beta*v*v'` from the right to columns `c0..c0+len(v)` over the given rows.
fn reflect_cols(m: &mut Matrix, v: &[f64], beta: f64, c0: usize, rows: Range<usize>) {
    for i in rows {
        let s = beta
            * v.iter()
                .enumerate()
                .map(|(j, vj)| vj * m[[i, c0 + j]])
                .sum::<f64>();
        for (j, vj) in v.iter().enumerate() {
            m[[i, c0 + j]] -= s * vj;
        }
    }
}

/// Solves the small Sylvester equation `a*x + x*b = c` through its Kronecker form
/// `(I ⊗ a + b' ⊗ I) vec(x) = vec(c)`. Returns `None` when singular and `c` is non-zero.
fn small_sylvester(a: &Matrix, b: &Matrix, c: &Matrix) -> Option<Matrix> {
    let (p, q) = c.dim();
    let mut k = Matrix::zeros((p * q, p * q));
    let mut rhs = Matrix::zeros((p * q, 1));
    for col in 0..q {
        for r in 0..p {
            let row = col * p + r;
            rhs[[row, 0]] = c[[r, col]];
            for r2 in 0..p {
                k[[row, col * p + r2]] += a[[r, r2]];
            }
            for c2 in 0..q {
                k[[row, c2 * p + r]] += b[[c2, col]];
            }
        }
    }
    match gauss_solve(&k, &rhs, EPS) {
        Some(x) => Some(Matrix::from_shape_fn((p, q), |(r, col)| {
            x[[col * p + r, 0]]
        })),
        None if c.iter().all(|&v| v == 0.0) => Some(Matrix::zeros((p, q))),
        None => None,
    }
}

/// Diagonal blocks `(start, size)` of a quasi-upper-triangular matrix (sizes 1 or 2).
fn quasi_blocks(t: &Matrix) -> Vec<(usize, usize)> {
    let n = t.nrows();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < n {
        if i + 1 < n && t[[i + 1, i]] != 0.0 {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }
    blocks
}

/// Eigenvalues `(re, im)` of a real quasi-upper-triangular (Schur) matrix.
fn quasi_eigs(t: &Matrix) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for (i, sz) in quasi_blocks(t) {
        if sz == 1 {
            out.push((t[[i, i]], 0.0));
            continue;
        }
        let (a, b, c, d) = (t[[i, i]], t[[i, i + 1]], t[[i + 1, i]], t[[i + 1, i + 1]]);
        let (mid, p) = (0.5 * (a + d), 0.5 * (a - d));
        let disc = p * p + b * c;
        if disc < 0.0 {
            out.push((mid, (-disc).sqrt()));
            out.push((mid, -(-disc).sqrt()));
        } else {
            out.push((mid + disc.sqrt(), 0.0));
            out.push((mid - disc.sqrt(), 0.0));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Hessenberg and Schur decompositions
// ---------------------------------------------------------------------------------------------

/// Hessenberg decomposition `A = P*H*P'` by Householder reflections.
///
/// Returns `(P, H)` where `P` is orthogonal and `H` is upper Hessenberg (zero below the first
/// subdiagonal). `H` is orthogonally similar to `A`, so it has the same eigenvalues; it is the
/// standard first stage of the QR eigenvalue algorithm.
pub fn hess(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let n = square("hess", a)?;
    finite("hess", a)?;
    let mut h = a.clone();
    let mut p = Matrix::eye(n);
    for k in 0..n.saturating_sub(2) {
        if (k + 2..n).all(|i| h[[i, k]] == 0.0) {
            continue;
        }
        let x: Vec<f64> = (k + 1..n).map(|i| h[[i, k]]).collect();
        if let Some((v, beta)) = householder(&x) {
            reflect_rows(&mut h, &v, beta, k + 1, 0..n);
            reflect_cols(&mut h, &v, beta, k + 1, 0..n);
            reflect_cols(&mut p, &v, beta, k + 1, 0..n);
            for i in k + 2..n {
                h[[i, k]] = 0.0;
            }
        }
    }
    Ok((p, h))
}

/// Reduces the 2x2 diagonal block at `k` to upper triangular form when its eigenvalues are real.
fn standardize_block(h: &mut Matrix, u: &mut Matrix, k: usize) {
    let n = h.nrows();
    let (a, b, c, d) = (h[[k, k]], h[[k, k + 1]], h[[k + 1, k]], h[[k + 1, k + 1]]);
    if c == 0.0 {
        return;
    }
    let p = 0.5 * (a - d);
    let disc = p * p + b * c;
    if disc < 0.0 {
        return;
    }
    let sq = disc.sqrt();
    let lambda = 0.5 * (a + d) + if p >= 0.0 { sq } else { -sq };
    // Eigenvector for `lambda`; the first rotation column is chosen as that eigenvector.
    let v1 = [b, lambda - a];
    let v2 = [lambda - d, c];
    let v = if v1[0].hypot(v1[1]) > v2[0].hypot(v2[1]) {
        v1
    } else {
        v2
    };
    let nrm = v[0].hypot(v[1]);
    let (cs, sn) = (v[0] / nrm, v[1] / nrm);
    for j in k..n {
        let (x, y) = (h[[k, j]], h[[k + 1, j]]);
        h[[k, j]] = cs * x + sn * y;
        h[[k + 1, j]] = -sn * x + cs * y;
    }
    for i in 0..k + 2 {
        let (x, y) = (h[[i, k]], h[[i, k + 1]]);
        h[[i, k]] = cs * x + sn * y;
        h[[i, k + 1]] = -sn * x + cs * y;
    }
    for i in 0..n {
        let (x, y) = (u[[i, k]], u[[i, k + 1]]);
        u[[i, k]] = cs * x + sn * y;
        u[[i, k + 1]] = -sn * x + cs * y;
    }
    h[[k + 1, k]] = 0.0;
}

/// One implicit Francis double-shift QR step on the active block `p..=q` (`q - p >= 2`).
fn francis_step(h: &mut Matrix, u: &mut Matrix, p: usize, q: usize, exceptional: bool) {
    let n = h.nrows();
    let (s, t) = if exceptional {
        let w = h[[q, q - 1]].abs() + h[[q - 1, q - 2]].abs();
        (1.5 * w, w * w)
    } else {
        (
            h[[q - 1, q - 1]] + h[[q, q]],
            h[[q - 1, q - 1]] * h[[q, q]] - h[[q - 1, q]] * h[[q, q - 1]],
        )
    };
    let mut x = h[[p, p]] * h[[p, p]] + h[[p, p + 1]] * h[[p + 1, p]] - s * h[[p, p]] + t;
    let mut y = h[[p + 1, p]] * (h[[p, p]] + h[[p + 1, p + 1]] - s);
    let mut z = h[[p + 1, p]] * h[[p + 2, p + 1]];
    for k in p..=q - 2 {
        if let Some((v, beta)) = householder(&[x, y, z]) {
            let r = if k > p { k - 1 } else { p };
            reflect_rows(h, &v, beta, k, r..n);
            reflect_cols(h, &v, beta, k, 0..(k + 3).min(q) + 1);
            reflect_cols(u, &v, beta, k, 0..n);
            if k > p {
                h[[k + 1, k - 1]] = 0.0;
                h[[k + 2, k - 1]] = 0.0;
            }
        }
        x = h[[k + 1, k]];
        y = h[[k + 2, k]];
        if k + 3 <= q {
            z = h[[k + 3, k]];
        }
    }
    if let Some((v, beta)) = householder(&[x, y]) {
        reflect_rows(h, &v, beta, q - 1, q - 2..n);
        reflect_cols(h, &v, beta, q - 1, 0..q + 1);
        reflect_cols(u, &v, beta, q - 1, 0..n);
        h[[q, q - 2]] = 0.0;
    }
}

/// Real Schur decomposition `A = U*S*U'`.
///
/// Returns `(U, S)` with `U` orthogonal and `S` quasi-upper-triangular: 1x1 diagonal blocks hold
/// real eigenvalues and 2x2 blocks hold complex-conjugate eigenvalue pairs (2x2 blocks with real
/// eigenvalues are split by a rotation). Computed by Householder reduction to Hessenberg form
/// followed by implicit Francis double-shift QR iterations.
pub fn schur(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let n = square("schur", a)?;
    finite("schur", a)?;
    let (mut u, mut h) = hess(a)?;
    if n < 2 {
        return Ok((u, h));
    }
    let anorm = h.iter().fold(0.0f64, |m, x| m.hypot(*x));
    let mut hi = n - 1;
    let mut iter = 0usize;
    while hi > 0 {
        let mut l = hi;
        while l > 0 {
            let mut s = h[[l - 1, l - 1]].abs() + h[[l, l]].abs();
            if s == 0.0 {
                s = anorm;
            }
            if h[[l, l - 1]].abs() <= EPS * s {
                h[[l, l - 1]] = 0.0;
                break;
            }
            l -= 1;
        }
        if l == hi {
            hi -= 1;
            iter = 0;
            continue;
        }
        if l + 1 == hi {
            standardize_block(&mut h, &mut u, l);
            if hi < 2 {
                break;
            }
            hi -= 2;
            iter = 0;
            continue;
        }
        iter += 1;
        if iter > 100 {
            return Err(Error::new("schur: QR iteration failed to converge"));
        }
        francis_step(&mut h, &mut u, l, hi, iter % 10 == 0);
    }
    for j in 0..n {
        for i in j + 2..n {
            h[[i, j]] = 0.0;
        }
    }
    Ok((u, h))
}

// ---------------------------------------------------------------------------------------------
// Matrix square root and logarithm
// ---------------------------------------------------------------------------------------------

/// Square root of a quasi-upper-triangular matrix (Higham's real Schur method).
fn sqrt_quasi(t: &Matrix, name: &str) -> Result<Matrix> {
    let n = t.nrows();
    let blocks = quasi_blocks(t);
    let mut r = Matrix::zeros((n, n));
    for &(i, sz) in &blocks {
        if sz == 1 {
            if t[[i, i]] < 0.0 {
                return Err(complex_err(name));
            }
            r[[i, i]] = t[[i, i]].sqrt();
            continue;
        }
        let (a, b, c, d) = (t[[i, i]], t[[i, i + 1]], t[[i + 1, i]], t[[i + 1, i + 1]]);
        let theta = 0.5 * (a + d);
        let p = 0.5 * (a - d);
        let disc = p * p + b * c;
        if disc >= 0.0 {
            return Err(Error::new(format!(
                "{name}: failed to compute the real Schur form"
            )));
        }
        // Block eigenvalues are theta ± i*mu; alpha = Re(sqrt(theta + i*mu)) > 0.
        let mu = (-disc).sqrt();
        let alpha = ((theta.hypot(mu) + theta) / 2.0).sqrt();
        let f = 1.0 / (2.0 * alpha);
        r[[i, i]] = alpha + (a - theta) * f;
        r[[i, i + 1]] = b * f;
        r[[i + 1, i]] = c * f;
        r[[i + 1, i + 1]] = alpha + (d - theta) * f;
    }
    for (jb, &(j, q)) in blocks.iter().enumerate() {
        for ib in (0..jb).rev() {
            let (i, p) = blocks[ib];
            let mut rhs = t.slice(s![i..i + p, j..j + q]).to_owned();
            for &(k, kk) in &blocks[ib + 1..jb] {
                rhs -= &r
                    .slice(s![i..i + p, k..k + kk])
                    .dot(&r.slice(s![k..k + kk, j..j + q]));
            }
            let rii = r.slice(s![i..i + p, i..i + p]).to_owned();
            let rjj = r.slice(s![j..j + q, j..j + q]).to_owned();
            let x = small_sylvester(&rii, &rjj, &rhs).ok_or_else(|| {
                Error::new(format!(
                    "{name}: matrix is singular; a square root may not exist"
                ))
            })?;
            r.slice_mut(s![i..i + p, j..j + q]).assign(&x);
        }
    }
    Ok(r)
}

/// Principal matrix square root `X` with `X*X = A`.
///
/// The principal root is the unique root whose eigenvalues all have positive real part (or are
/// zero). It is computed with Higham's real Schur method: `A = U*T*U'`, the quasi-triangular
/// root `R` of `T` is built block by block, and `X = U*R*U'`. Matrices with negative real
/// eigenvalues have only complex principal roots, so they are rejected; singular matrices with a
/// non-existent root also produce an error.
pub fn sqrtm(a: &Matrix) -> Result<Matrix> {
    square("sqrtm", a)?;
    finite("sqrtm", a)?;
    let (u, t) = schur(a)?;
    let r = sqrt_quasi(&t, "sqrtm")?;
    Ok(u.dot(&r).dot(&u.t()))
}

/// Gauss–Legendre nodes and weights on `[0, 1]`.
fn gauss_legendre(m: usize) -> Vec<(f64, f64)> {
    (0..m)
        .map(|i| {
            let mut t = (std::f64::consts::PI * (i as f64 + 0.75) / (m as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, t);
                for k in 2..=m {
                    let p2 = ((2 * k - 1) as f64 * t * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = m as f64 * (t * p1 - p0) / (t * t - 1.0);
                let dt = p1 / dp;
                t -= dt;
                if dt.abs() < 1e-16 {
                    break;
                }
            }
            ((t + 1.0) / 2.0, 1.0 / ((1.0 - t * t) * dp * dp))
        })
        .collect()
}

/// Principal matrix logarithm `L` with `expm(L) = A`.
///
/// The principal logarithm has eigenvalues with imaginary parts in `(-pi, pi)`. It is computed by
/// inverse scaling and squaring on the real Schur form: `A = U*T*U'`, `T` is replaced by
/// `T^(1/2^k)` until `||T - I||_1 <= 1/4`, then `log(I + X) = ∫₀¹ X (I + tX)⁻¹ dt` is evaluated
/// with 12-point Gauss–Legendre quadrature (the diagonal Padé approximant) and scaled back by
/// `2^k`. Singular matrices and matrices with negative real eigenvalues (complex logarithm) error.
pub fn logm(a: &Matrix) -> Result<Matrix> {
    let n = square("logm", a)?;
    finite("logm", a)?;
    if n == 0 {
        return Ok(Matrix::zeros((0, 0)));
    }
    let (u, mut t) = schur(a)?;
    for (re, im) in quasi_eigs(&t) {
        if im == 0.0 && re == 0.0 {
            return Err(Error::new(
                "logm: A is singular; the logarithm is not defined",
            ));
        }
        if im == 0.0 && re < 0.0 {
            return Err(complex_err("logm"));
        }
    }
    let eye = Matrix::eye(n);
    let mut k = 0;
    while norm1(&(&t - &eye)) > 0.25 {
        if k >= 100 {
            return Err(Error::new(
                "logm: inverse scaling and squaring failed to converge",
            ));
        }
        t = sqrt_quasi(&t, "logm")?;
        k += 1;
    }
    let x = &t - &eye;
    let mut l = Matrix::zeros((n, n));
    for (node, w) in gauss_legendre(12) {
        let m = &eye + &(&x * node);
        let y = gauss_solve(&m, &x, 0.0)
            .ok_or_else(|| Error::new("logm: matrix is singular to machine precision"))?;
        l = l + y * w;
    }
    l *= 2f64.powi(k);
    Ok(u.dot(&l).dot(&u.t()))
}

// ---------------------------------------------------------------------------------------------
// Solvers and conditioning
// ---------------------------------------------------------------------------------------------

/// Solves the Sylvester equation `A*X + X*B = C` by the Bartels–Stewart algorithm.
///
/// `A` (n x n) and `B` (m x m) are reduced to real Schur form, the transformed equation is solved
/// by block back-substitution and the result transformed back. A unique solution exists exactly
/// when `A` and `-B` have no eigenvalue in common; otherwise an error is returned.
pub fn sylvester(a: &Matrix, b: &Matrix, c: &Matrix) -> Result<Matrix> {
    let na =
        square("sylvester", a).map_err(|_| Error::new("sylvester: A must be a square matrix"))?;
    let nb =
        square("sylvester", b).map_err(|_| Error::new("sylvester: B must be a square matrix"))?;
    if c.dim() != (na, nb) {
        return Err(Error::new("sylvester: nonconformant matrices"));
    }
    if na == 0 || nb == 0 {
        return Ok(Matrix::zeros((na, nb)));
    }
    let (u, sa) = schur(a)?;
    let (v, tb) = schur(b)?;
    let f = u.t().dot(c).dot(&v);
    let mut y = Matrix::zeros((na, nb));
    let bi = quasi_blocks(&sa);
    for (j, q) in quasi_blocks(&tb) {
        let mut col = f.slice(s![.., j..j + q]).to_owned();
        if j > 0 {
            col -= &y.slice(s![.., 0..j]).dot(&tb.slice(s![0..j, j..j + q]));
        }
        for &(i, p) in bi.iter().rev() {
            let mut rhs = col.slice(s![i..i + p, ..]).to_owned();
            if i + p < na {
                rhs -= &sa
                    .slice(s![i..i + p, i + p..])
                    .dot(&y.slice(s![i + p.., j..j + q]));
            }
            let sii = sa.slice(s![i..i + p, i..i + p]).to_owned();
            let tjj = tb.slice(s![j..j + q, j..j + q]).to_owned();
            let x = small_sylvester(&sii, &tjj, &rhs).ok_or_else(|| {
                Error::new(
                    "sylvester: A and -B have a common eigenvalue; the solution is not unique",
                )
            })?;
            y.slice_mut(s![i..i + p, j..j + q]).assign(&x);
        }
    }
    Ok(u.dot(&y).dot(&v.t()))
}

/// Reciprocal condition number in the 1-norm, `1 / (‖A‖₁ ‖A⁻¹‖₁)`.
///
/// Values near 1 indicate a well-conditioned matrix and values near `eps` a numerically singular
/// one. Computed exactly through the inverse (LU with partial pivoting). Exactly singular
/// matrices give 0, the empty matrix gives `Inf`, and NaN entries give NaN.
pub fn rcond(a: &Matrix) -> Result<f64> {
    let n = square("rcond", a)?;
    if n == 0 {
        return Ok(f64::INFINITY);
    }
    if a.iter().any(|x| x.is_nan()) {
        return Ok(f64::NAN);
    }
    if a.iter().any(|x| x.is_infinite()) {
        return Ok(0.0);
    }
    let an = norm1(a);
    if an == 0.0 {
        return Ok(0.0);
    }
    Ok(match gauss_solve(a, &Matrix::eye(n), 0.0) {
        Some(inv) => {
            let r = 1.0 / (an * norm1(&inv));
            if r.is_finite() { r } else { 0.0 }
        }
        None => 0.0,
    })
}

/// Solves `A*x = b`, identical to `A \ b`: LU with partial pivoting for square `A` and the
/// least-squares (minimum-norm) solution otherwise.
pub fn linsolve(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    Ok(decomp::solve(
        &CMatrix::from_real(a.clone()),
        &CMatrix::from_real(b.clone()),
    )?
    .re)
}

/// Reduced row echelon form by Gauss–Jordan elimination with partial pivoting.
///
/// Returns `(R, k)` where `k` is a 1-based row vector of pivot column indices; `length(k)` is
/// the numerical rank. Column entries with magnitude `<= tol` are treated as zero; the default
/// tolerance is `eps * max(size(A)) * norm(A, inf)`.
pub fn rref(a: &Matrix, tol: Option<f64>) -> Result<(Matrix, Matrix)> {
    let (rows, cols) = a.dim();
    let mut a = a.clone();
    let tol = tol.unwrap_or_else(|| EPS * rows.max(cols) as f64 * norm_inf(&a));
    let mut used = Vec::new();
    if rows == 0 {
        return Ok((a, Matrix::zeros((1, 0))));
    }
    let mut r = 0;
    for c in 0..cols {
        let (mut pivot, mut m) = (r, a[[r, c]].abs());
        for i in r + 1..rows {
            if a[[i, c]].abs() > m {
                pivot = i;
                m = a[[i, c]].abs();
            }
        }
        if m <= tol {
            for i in r..rows {
                a[[i, c]] = 0.0;
            }
            continue;
        }
        used.push((c + 1) as f64);
        for j in c..cols {
            a.swap((pivot, j), (r, j));
        }
        let d = a[[r, c]];
        for j in c..cols {
            a[[r, j]] /= d;
        }
        for i in (0..rows).filter(|&i| i != r) {
            let f = a[[i, c]];
            for j in c..cols {
                a[[i, j]] -= f * a[[r, j]];
            }
        }
        if r == rows - 1 {
            break;
        }
        r += 1;
    }
    Ok((a, crate::row(used)))
}

// ---------------------------------------------------------------------------------------------
// Rotations, reflections and orthogonalization
// ---------------------------------------------------------------------------------------------

/// Givens rotation coefficients `(c, s)` with `[c s; -s c] * [x; y] = [r; 0]`.
///
/// `c = |x|/hypot(x,y) >= 0` and `s = sign(x)*y/hypot(x,y)` (LAPACK 3.10 `dlartg` convention);
/// `y = 0` gives the identity and `x = 0` gives `c = 0, s = sign(y)`.
pub fn givens(x: f64, y: f64) -> (f64, f64) {
    if y == 0.0 {
        (1.0, 0.0)
    } else if x == 0.0 {
        (0.0, if y < 0.0 { -1.0 } else { 1.0 })
    } else {
        let h = x.hypot(y);
        (x.abs() / h, x.signum() * y / h)
    }
}

/// The 2x2 rotation matrix `[c s; -s c]`.
pub fn givens_matrix(c: f64, s: f64) -> Matrix {
    crate::array![[c, s], [-s, c]]
}

/// Plane rotation of a 2-element vector: returns `(G, y)` with `G = givens(x(1), x(2))` and
/// `y = G * x(:)`, so that `y(2) = 0` and `|y(1)| = norm(x)`.
pub fn planerot(x: &Matrix) -> Result<(Matrix, Matrix)> {
    if x.len() != 2 {
        return Err(Error::new("planerot: X must be a 2-element vector"));
    }
    let v: Vec<f64> = x.iter().copied().collect();
    let (c, s) = givens(v[0], v[1]);
    let g = givens_matrix(c, s);
    let y = g.dot(&crate::col(v));
    Ok((g, y))
}

/// Modified Gram–Schmidt orthogonalization of the column `x` against the orthonormal columns
/// of `v`.
///
/// Returns `(y, h)` where `y` is a unit vector (or zero if `x` lies in the span of `v`) with
/// `v'*y = 0`, and `h` is a row vector of the projection coefficients followed by the residual
/// norm, such that `x = [v, y] * h'`.
pub fn mgorth(x: &Matrix, v: &Matrix) -> Result<(Matrix, Matrix)> {
    if x.ncols() != 1 || x.nrows() != v.nrows() {
        return Err(Error::new(
            "mgorth: V should be a matrix, and X a column vector with the same number of rows as V.",
        ));
    }
    let k = v.ncols();
    let mut y = x.clone();
    let mut h = Matrix::zeros((1, k + 1));
    for j in 0..k {
        let vj = v.column(j);
        let hj = vj.dot(&y.column(0));
        y.column_mut(0).scaled_add(-hj, &vj);
        h[[0, j]] = hj;
    }
    let nrm = y.iter().fold(0.0f64, |m, x| m.hypot(*x));
    h[[0, k]] = nrm;
    if nrm > 0.0 {
        y /= nrm;
    }
    Ok((y, h))
}

/// Householder reflection vector for `x` relative to the `j`-th unit vector (1-based `j`).
///
/// Returns `(housv, beta, zer)` such that `(I - beta*housv*housv') * x = -sign(x(j))*norm(x)*e_j`
/// (with `sign(0) = 1`). `x` is pre-scaled by `max(abs(x))`; if the scaled norm is not greater
/// than the threshold `z`, no reflection is needed, `beta = 0` and `zer` is true.
pub fn housh(x: &Matrix, j: i64, z: f64) -> Result<(Matrix, f64, bool)> {
    if j < 1 || j as usize > x.len() {
        return Err(Error::new("housh: index J out of bound"));
    }
    let j = j as usize - 1;
    let mut v = x.clone();
    let m = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let mut beta = 0.0;
    if m != 0.0 {
        v /= m;
        let alpha = v.iter().fold(0.0f64, |acc, x| acc.hypot(*x));
        if alpha > z {
            let xj = v.iter_mut().nth(j).unwrap();
            beta = 1.0 / (alpha * (alpha + xj.abs()));
            let sg = if *xj < 0.0 { -1.0 } else { 1.0 };
            *xj += alpha * sg;
        }
    }
    Ok((v, beta, beta == 0.0))
}

// ---------------------------------------------------------------------------------------------
// Balancing
// ---------------------------------------------------------------------------------------------

/// Balances `A` to improve the accuracy of eigenvalue computations (LAPACK `dgebal`, job `'B'`).
///
/// Returns `(DD, AA)` with `AA = DD \ A * DD`. First rows/columns that isolate eigenvalues are
/// permuted to the bottom/top (EISPACK `balanc` search order); then the remaining block is
/// scaled by powers of two so that row and column 1-norms are nearly equal. `DD = P*D` combines
/// the permutation `P` and the diagonal power-of-two scaling `D`, so `AA` is exactly similar to
/// `A` and its entries are free of rounding error from the scaling.
pub fn balance(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let n = square("balance", a)?;
    finite("balance", a)?;
    let mut m = a.clone();
    let mut t = Matrix::eye(n);
    let swap = |m: &mut Matrix, t: &mut Matrix, i: usize, j: usize| {
        if i != j {
            for k in 0..n {
                m.swap((i, k), (j, k));
            }
            for k in 0..n {
                m.swap((k, i), (k, j));
                t.swap((k, i), (k, j));
            }
        }
    };
    let (mut low, mut high) = (0usize, n);
    while high > 0 {
        let row = (0..high)
            .rev()
            .find(|&j| (0..high).all(|i| i == j || m[[j, i]] == 0.0));
        match row {
            Some(j) => {
                swap(&mut m, &mut t, j, high - 1);
                high -= 1;
            }
            None => break,
        }
    }
    while low < high {
        let column = (low..high).find(|&j| (low..high).all(|i| i == j || m[[i, j]] == 0.0));
        match column {
            Some(j) => {
                swap(&mut m, &mut t, j, low);
                low += 1;
            }
            None => break,
        }
    }
    loop {
        let mut noconv = false;
        for i in low..high {
            let mut c: f64 = (low..high)
                .filter(|&j| j != i)
                .map(|j| m[[j, i]].abs())
                .sum();
            let r: f64 = (low..high)
                .filter(|&j| j != i)
                .map(|j| m[[i, j]].abs())
                .sum();
            if c == 0.0 || r == 0.0 {
                continue;
            }
            let s = c + r;
            let mut f = 1.0;
            while c < r / 2.0 {
                f *= 2.0;
                c *= 4.0;
            }
            while c >= r * 2.0 {
                f /= 2.0;
                c /= 4.0;
            }
            if (c + r) / f < 0.95 * s {
                noconv = true;
                for k in 0..n {
                    m[[i, k]] /= f;
                    m[[k, i]] *= f;
                    t[[k, i]] *= f;
                }
            }
        }
        if !noconv {
            break;
        }
    }
    Ok((t, m))
}

// ---------------------------------------------------------------------------------------------
// Cholesky-based inverses, subspace angles and eigenvalue conditioning
// ---------------------------------------------------------------------------------------------

/// Upper triangular Cholesky factor `R` with `R'*R = A`, using the upper triangle of `A`.
fn chol_upper(a: &Matrix) -> Option<Matrix> {
    let n = a.nrows();
    let mut r = Matrix::zeros((n, n));
    for j in 0..n {
        let d = a[[j, j]] - (0..j).map(|k| r[[k, j]] * r[[k, j]]).sum::<f64>();
        if d.is_nan() || d <= 0.0 {
            return None;
        }
        r[[j, j]] = d.sqrt();
        for i in j + 1..n {
            let v = a[[j, i]] - (0..j).map(|k| r[[k, j]] * r[[k, i]]).sum::<f64>();
            r[[j, i]] = v / r[[j, j]];
        }
    }
    Some(r)
}

/// Inverse of a symmetric positive definite matrix through its Cholesky factorization:
/// `A = R'*R` gives `inv(A) = inv(R)*inv(R)'`. Errors if `A` is not positive definite.
pub fn cholinv(a: &Matrix) -> Result<Matrix> {
    square("cholinv", a)?;
    let r = chol_upper(a).ok_or_else(|| Error::new("cholinv: A must be positive definite"))?;
    chol2inv(&r)
}

/// Inverse of `R'*R` from an upper triangular Cholesky factor `R` (only the upper triangle of
/// `R` is used), i.e. the inverse of the matrix whose Cholesky factor is `R`.
pub fn chol2inv(r: &Matrix) -> Result<Matrix> {
    let n = r.nrows();
    if r.ncols() != n {
        return Err(Error::new("chol2inv: R must be a square matrix"));
    }
    if (0..n).any(|i| r[[i, i]] == 0.0) {
        return Err(Error::new("chol2inv: R is singular"));
    }
    let mut ri = Matrix::zeros((n, n));
    for j in 0..n {
        ri[[j, j]] = 1.0 / r[[j, j]];
        for i in (0..j).rev() {
            let s: f64 = (i + 1..=j).map(|k| r[[i, k]] * ri[[k, j]]).sum();
            ri[[i, j]] = -s / r[[i, i]];
        }
    }
    let mut x = ri.dot(&ri.t());
    for i in 0..n {
        for j in 0..i {
            x[[i, j]] = x[[j, i]];
        }
    }
    Ok(x)
}

/// Largest principal angle (in radians) between the column spaces of `A` and `B`.
///
/// Both are orthonormalized with `orth`; the angle is `acos` of the smallest singular value of
/// `orth(A)'*orth(B)`, switching to the more accurate `asin` formulation for small angles
/// (as Octave's `subspace.m`). Returns an empty matrix when either column space is trivial.
pub fn subspace(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.nrows() != b.nrows() {
        return Err(Error::new(
            "subspace: A and B must have the same number of rows",
        ));
    }
    let oa = decomp::orth(&CMatrix::from_real(a.clone()))?.re;
    let ob = decomp::orth(&CMatrix::from_real(b.clone()))?.re;
    if oa.ncols() == 0 || ob.ncols() == 0 {
        return Ok(Matrix::zeros((0, 0)));
    }
    let svals = |m: &Matrix| decomp::singular_values(&CMatrix::from_real(m.clone()));
    let c = oa.t().dot(&ob);
    let scos = svals(&c)?.iter().copied().fold(f64::INFINITY, f64::min);
    let angle = if scos * scos > 0.5 {
        let d = if oa.ncols() >= ob.ncols() {
            &ob - &oa.dot(&c)
        } else {
            &oa - &ob.dot(&c.t())
        };
        let ssin = svals(&d)?.iter().copied().fold(0.0, f64::max);
        ssin.min(1.0).asin()
    } else {
        scos.min(1.0).acos()
    };
    Ok(scalar(angle))
}

fn condeig_parts(a: &Matrix) -> Result<(CMatrix, CMatrix, Matrix)> {
    let n = square("condeig", a)?;
    finite("condeig", a)?;
    if n == 0 {
        let e = CMatrix::from_real(Matrix::zeros((0, 0)));
        return Ok((e.clone(), e, Matrix::zeros((0, 1))));
    }
    let (v, d) = decomp::eig(&CMatrix::from_real(a.clone()))?;
    let w = decomp::inv(&v)
        .map_err(|_| Error::new("condeig: A is defective; eigenvectors are linearly dependent"))?;
    let c = Matrix::from_shape_fn((n, 1), |(j, _)| {
        let wn = (0..n).fold(0.0f64, |m, i| m.hypot(w.re[[j, i]]).hypot(w.im[[j, i]]));
        let vn = (0..n).fold(0.0f64, |m, i| m.hypot(v.re[[i, j]]).hypot(v.im[[i, j]]));
        wn * vn
    });
    Ok((v, d, c))
}

/// Condition numbers of the eigenvalues of `A` as a column vector.
///
/// For eigenvalue `λ_j` with right eigenvector `v_j` and left eigenvector `w_j`,
/// `c_j = ‖w_j‖‖v_j‖ / |w_j' v_j|`: the first-order sensitivity of `λ_j` to perturbations of
/// `A`. Normal matrices give all ones. Works for complex eigenvalues too (the result is real).
pub fn condeig(a: &Matrix) -> Result<Matrix> {
    Ok(condeig_parts(a)?.2)
}

/// `[V, LAMBDA, C] = condeig(A)`: eigenvectors, diagonal eigenvalue matrix and eigenvalue
/// condition numbers. Only real eigen decompositions are supported.
pub fn condeig_full(a: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let (v, d, c) = condeig_parts(a)?;
    if v.im.iter().chain(d.im.iter()).any(|&x| x != 0.0) {
        return Err(Error::new(
            "condeig: A has complex eigenvalues; complex results are not supported",
        ));
    }
    Ok((v.re, d.re, c))
}

// ---------------------------------------------------------------------------------------------
// Famous matrices
// ---------------------------------------------------------------------------------------------

/// Pascal matrix of order `n`.
///
/// * `t = 0`: symmetric positive definite `P(i,j) = C(i+j-2, j-1)` with `det(P) = 1`;
/// * `t = 1`: lower-triangular Cholesky factor with alternating column signs (involutory,
///   `L*L = I`), with `L*L' = pascal(n)`;
/// * `t = -1`: absolute value of the `t = 1` factor (Pascal's triangle);
/// * `t = 2`: transposed and permuted `t = 1` factor, a cube root of the identity.
pub fn pascal(n: usize, t: i64) -> Result<Matrix> {
    if !matches!(t, -1..=2) {
        return Err(Error::new(format!(
            "pascal: T must be -1, 0, 1, or 2, found {t}"
        )));
    }
    let mut p = Matrix::zeros((n, n));
    for i in 0..n {
        p[[i, 0]] = 1.0;
    }
    for j in 1..n {
        let mut acc = 0.0;
        for i in j..n {
            acc += p[[i - 1, j - 1]];
            p[[i, j]] = if t == -1 { acc } else { -acc };
        }
    }
    Ok(match t {
        0 => p.dot(&p.t()),
        2 => {
            let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
            Matrix::from_shape_fn((n, n), |(i, j)| sign * p[[n - 1 - j, i]])
        }
        _ => p,
    })
}

/// The 8x8 Rosser matrix, a classic symmetric eigenvalue test case with a double eigenvalue
/// (1000), three nearly equal eigenvalues, a zero eigenvalue and a tiny one.
pub fn rosser() -> Matrix {
    crate::array![
        [611.0, 196.0, -192.0, 407.0, -8.0, -52.0, -49.0, 29.0],
        [196.0, 899.0, 113.0, -192.0, -71.0, -43.0, -8.0, -44.0],
        [-192.0, 113.0, 899.0, 196.0, 61.0, 49.0, 8.0, 52.0],
        [407.0, -192.0, 196.0, 611.0, 8.0, 44.0, 59.0, -23.0],
        [-8.0, -71.0, 61.0, 8.0, 411.0, -599.0, 208.0, 208.0],
        [-52.0, -43.0, 49.0, 44.0, -599.0, 411.0, 208.0, 208.0],
        [-49.0, -8.0, 8.0, 59.0, 208.0, 208.0, 99.0, -911.0],
        [29.0, -44.0, 52.0, -23.0, 208.0, 208.0, -911.0, 99.0],
    ]
}

/// Wilkinson's symmetric tridiagonal eigenvalue test matrix of order `n`: ones on the off
/// diagonals and `abs(-(n-1)/2 : (n-1)/2)` on the diagonal (nearly equal eigenvalue pairs).
pub fn wilkinson(n: usize) -> Matrix {
    let half = (n as f64 - 1.0) / 2.0;
    Matrix::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            (i as f64 - half).abs()
        } else if i.abs_diff(j) == 1 {
            1.0
        } else {
            0.0
        }
    })
}

fn bordered(tu: &[f64], tl: &[f64], flip: bool) -> Matrix {
    let m = tu.len();
    let toe = |i: usize, j: usize| if i >= j { tu[i - j] } else { tl[j - i] };
    Matrix::from_shape_fn((m + 1, m + 1), |(i, j)| {
        if i == 0 || j == 0 {
            1.0
        } else if flip {
            toe(i - 1, m - j)
        } else {
            toe(i - 1, j - 1)
        }
    })
}

/// Normalized Hadamard matrix `H` of order `n` (entries ±1 with `H*H' = n*I`, first row and
/// column all ones), for `n = 2^k * p` with `p` in {1, 12, 20}; built as `kron(H(2^k), H(p))`
/// with the same base matrices as Octave's `hadamard.m`.
pub fn hadamard(n: i64) -> Result<Matrix> {
    let err = || Error::new("hadamard: N must be 2^k*p, for p = 1, 12, or 20");
    if n < 1 {
        return Err(err());
    }
    let (mut m, mut k) = (n, 0i64);
    while m > 1 && m % 2 == 0 {
        k += 1;
        m /= 2;
    }
    if m != 1 {
        k -= 2;
    }
    if k < 0 {
        return Err(err());
    }
    let mut h = match m {
        1 => scalar(1.0),
        3 => bordered(
            &[-1., 1., -1., 1., 1., 1., -1., -1., -1., 1., -1.],
            &[-1., -1., 1., -1., -1., -1., 1., 1., 1., -1., 1.],
            false,
        ),
        5 => bordered(
            &[
                1., -1., -1., 1., 1., 1., 1., -1., 1., -1., 1., -1., -1., -1., -1., 1., 1., -1.,
                -1.,
            ],
            &[
                1., -1., -1., 1., 1., -1., -1., -1., -1., 1., -1., 1., -1., 1., 1., 1., 1., -1.,
                -1.,
            ],
            true,
        ),
        _ => return Err(err()),
    };
    for _ in 0..k {
        let s = h.nrows();
        h = Matrix::from_shape_fn((2 * s, 2 * s), |(i, j)| {
            let v = h[[i % s, j % s]];
            if i >= s && j >= s { -v } else { v }
        });
    }
    Ok(h)
}

fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    (0..k)
        .fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
        .round()
}

/// Exact inverse of the order-`n` Hilbert matrix from the closed form
/// `(-1)^(i+j) (i+j-1) C(n+i-1, n-j) C(n+j-1, n-i) C(i+j-2, i-1)^2` (1-based `i`, `j`).
/// Entries are integers; they are exact in `f64` for moderate `n` (about `n <= 13`).
pub fn invhilb(n: usize) -> Matrix {
    Matrix::from_shape_fn((n, n), |(i, j)| {
        let (i, j) = (i + 1, j + 1);
        let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
        let c = binomial(i + j - 2, i - 1);
        sign * (i + j - 1) as f64 * binomial(n + i - 1, n - j) * binomial(n + j - 1, n - i) * c * c
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn close(a: &Matrix, b: &Matrix, tol: f64) -> bool {
        a.dim() == b.dim() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
    }

    fn call(name: &str, args: &[Matrix], nargout: usize) -> Result<Vec<Matrix>> {
        dispatch(name, args, nargout).map(|r| r.expect("handled"))
    }

    fn test_matrix() -> Matrix {
        array![
            [4.0, 1.0, -2.0, 2.0],
            [1.0, 2.0, 0.0, 1.0],
            [-2.0, 3.0, 3.0, -2.0],
            [2.0, -5.0, -2.0, -1.0]
        ]
    }

    #[test]
    fn schur_handles_larger_and_hard_matrices() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let a = Matrix::from_shape_fn((15, 15), |_| rnd());
        let companion = Matrix::from_shape_fn((8, 8), |(i, j)| match (i, j) {
            (0, _) => -1.0,
            _ if i == j + 1 => 1.0,
            _ => 0.0,
        });
        for m in [a, companion, wilkinson(9), rosser()] {
            let (u, s) = schur(&m).unwrap();
            let scale = norm1(&m);
            assert!(close(&u.dot(&s).dot(&u.t()), &m, 1e-12 * scale * 10.0));
        }
    }

    #[test]
    fn hessenberg_reconstructs() {
        let a = test_matrix();
        let (p, h) = hess(&a).unwrap();
        assert!(close(&p.dot(&h).dot(&p.t()), &a, 1e-12));
        assert!(close(&p.t().dot(&p), &Matrix::eye(4), 1e-12));
        assert!((0..4).all(|j| (j + 2..4).all(|i| h[[i, j]] == 0.0)));
    }

    #[test]
    fn schur_reconstructs_and_is_quasi_triangular() {
        let rot = array![
            [0.0, 1.0, 2.0, 0.5],
            [-1.0, 0.0, 1.0, 3.0],
            [0.2, -0.3, 1.0, 1.0],
            [1.0, 2.0, -4.0, 2.0]
        ];
        for a in [test_matrix(), rot, array![[0.0, 1.0], [-2.0, -3.0]]] {
            let n = a.nrows();
            let (u, s) = schur(&a).unwrap();
            assert!(close(&u.dot(&s).dot(&u.t()), &a, 1e-10));
            assert!(close(&u.t().dot(&u), &Matrix::eye(n), 1e-12));
            for j in 0..n {
                for i in j + 2..n {
                    assert_eq!(s[[i, j]], 0.0);
                }
            }
            for j in 0..n.saturating_sub(2) {
                assert!(s[[j + 1, j]] == 0.0 || s[[j + 2, j + 1]] == 0.0);
            }
        }
        let (_, s) = schur(&array![[0.0, 1.0], [-2.0, -3.0]]).unwrap();
        assert_eq!(s[[1, 0]], 0.0);
        let mut d = [s[[0, 0]], s[[1, 1]]];
        d.sort_by(f64::total_cmp);
        assert!((d[0] + 2.0).abs() < 1e-12 && (d[1] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn matrix_square_roots() {
        let a = array![[4.0, 1.0], [0.0, 9.0]];
        let x = sqrtm(&a).unwrap();
        assert!(close(&x, &array![[2.0, 0.2], [0.0, 3.0]], 1e-12));
        let b = array![[1.0, -2.0, 0.5], [2.0, 1.0, 0.0], [0.3, 0.1, 5.0]];
        let y = sqrtm(&b).unwrap();
        assert!(close(&y.dot(&y), &b, 1e-10));
        let spd = array![[5.0, 2.0, 0.0], [2.0, 5.0, 2.0], [0.0, 2.0, 5.0]];
        let z = sqrtm(&spd).unwrap();
        assert!(close(&z.dot(&z), &spd, 1e-10));
        assert!(close(
            &sqrtm(&Matrix::zeros((2, 2))).unwrap(),
            &Matrix::zeros((2, 2)),
            0.0
        ));
        assert!(
            sqrtm(&array![[-1.0, 0.0], [0.0, 2.0]])
                .unwrap_err()
                .0
                .contains("complex")
        );
    }

    #[test]
    fn matrix_logarithm_inverts_expm() {
        let b = array![[0.1, 0.8, -0.3], [-0.5, 0.2, 0.4], [0.3, 0.0, -0.4]];
        let e = decomp::expm(&CMatrix::from_real(b.clone())).unwrap().re;
        assert!(close(&logm(&e).unwrap(), &b, 1e-10));
        let big = array![[10.0, 3.0], [1.0, 20.0]];
        let l = logm(&big).unwrap();
        let back = decomp::expm(&CMatrix::from_real(l)).unwrap().re;
        assert!(close(&back, &big, 1e-9));
        assert!(close(
            &logm(&Matrix::eye(3)).unwrap(),
            &Matrix::zeros((3, 3)),
            1e-15
        ));
        assert!(logm(&array![[1.0, 2.0], [2.0, 4.0]]).is_err());
        assert!(
            logm(&array![[-1.0, 0.0], [0.0, 1.0]])
                .unwrap_err()
                .0
                .contains("complex")
        );
    }

    #[test]
    fn sylvester_matches_octave_example() {
        let (a, b, c) = (
            array![[1.0, 2.0], [3.0, 4.0]],
            array![[5.0, 6.0], [7.0, 8.0]],
            array![[9.0, 10.0], [11.0, 12.0]],
        );
        let x = sylvester(&a, &b, &c).unwrap();
        assert!(close(
            &x,
            &array![[0.5, 2.0 / 3.0], [2.0 / 3.0, 0.5]],
            1e-12
        ));
        let a3 = test_matrix();
        let b2 = array![[0.0, 1.0], [-2.0, 0.5]];
        let c2 = Matrix::from_shape_fn((4, 2), |(i, j)| (i + 2 * j) as f64 - 1.5);
        let x2 = sylvester(&a3, &b2, &c2).unwrap();
        assert!(close(&(a3.dot(&x2) + x2.dot(&b2)), &c2, 1e-10));
        assert!(sylvester(&Matrix::eye(2), &(-Matrix::eye(2)), &Matrix::eye(2)).is_err());
    }

    #[test]
    fn reciprocal_condition() {
        assert_eq!(rcond(&Matrix::eye(3)).unwrap(), 1.0);
        assert_eq!(rcond(&array![[1.0, 1.0], [1.0, 1.0]]).unwrap(), 0.0);
        assert_eq!(rcond(&Matrix::zeros((0, 0))).unwrap(), f64::INFINITY);
        assert!((rcond(&array![[1.0, 2.0], [3.0, 4.0]]).unwrap() - 1.0 / 21.0).abs() < 1e-15);
    }

    #[test]
    fn row_reduction_and_linsolve() {
        let out = call(
            "rref",
            &[array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]],
            2,
        )
        .unwrap();
        assert!(close(
            &out[0],
            &array![[1.0, 0.0, -1.0], [0.0, 1.0, 2.0], [0.0, 0.0, 0.0]],
            1e-12
        ));
        assert_eq!(out[1], crate::row(vec![1.0, 2.0]));
        let x = linsolve(&array![[2.0, 1.0], [1.0, 3.0]], &crate::col(vec![3.0, 5.0])).unwrap();
        assert!(close(&x, &crate::col(vec![0.8, 1.4]), 1e-12));
        assert_eq!(
            call("linsolve", &[Matrix::eye(1)], 1).unwrap_err().0,
            "Invalid call to linsolve"
        );
    }

    #[test]
    fn rotations_and_reflections() {
        let r = std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(givens(0.0, -2.0), (0.0, -1.0));
        let g = call("givens", &[scalar(1.0), scalar(1.0)], 1).unwrap();
        assert!(close(&g[0], &array![[r, r], [-r, r]], 1e-15));
        let (g, y) = planerot(&crate::col(vec![3.0, -4.0])).unwrap();
        assert!(close(&y, &crate::col(vec![5.0, 0.0]), 1e-12));
        assert!(close(&g.dot(&g.t()), &Matrix::eye(2), 1e-15));
        let (_, y) = planerot(&crate::col(vec![-3.0, 4.0])).unwrap();
        assert!(y[[1, 0]].abs() < 1e-15 && (y[[0, 0]].abs() - 5.0).abs() < 1e-12);
        let (v, beta, zer) = housh(&crate::col(vec![3.0, 4.0]), 1, 0.0).unwrap();
        assert!(
            close(&v, &crate::col(vec![2.0, 1.0]), 1e-15) && (beta - 0.4).abs() < 1e-15 && !zer
        );
        let (_, beta, zer) = housh(&Matrix::zeros((3, 1)), 1, 0.0).unwrap();
        assert!(beta == 0.0 && zer);
        let (y, h) = mgorth(
            &crate::col(vec![1.0, 2.0, 2.0]),
            &crate::col(vec![1.0, 0.0, 0.0]),
        )
        .unwrap();
        assert!(close(&y, &crate::col(vec![0.0, r, r]), 1e-15));
        assert!(close(&h, &crate::row(vec![1.0, 8f64.sqrt()]), 1e-15));
    }

    #[test]
    fn balancing_is_a_similarity() {
        let a = array![[1.0, 100.0, 1e4], [0.01, 1.0, 100.0], [1e-4, 0.01, 1.0]];
        let (dd, aa) = balance(&a).unwrap();
        assert!(close(&linsolve(&dd, &a.dot(&dd)).unwrap(), &aa, 1e-9));
        assert!(norm1(&aa) < norm1(&a) / 100.0);
        assert!(dd.iter().all(|&d| d == 0.0 || d.log2().fract() == 0.0));
        let p = array![[1.0, 0.0, 0.0], [2.0, 3.0, 4.0], [5.0, 0.0, 6.0]];
        let (dd, aa) = balance(&p).unwrap();
        assert!(close(&dd.dot(&aa), &p.dot(&dd), 1e-12));
        assert!((0..3).all(|j| (j + 1..3).all(|i| aa[[i, j]] == 0.0)));
    }

    #[test]
    fn cholesky_inverses() {
        let a = array![[4.0, 2.0, 0.4], [2.0, 3.0, 0.5], [0.4, 0.5, 2.0]];
        let x = cholinv(&a).unwrap();
        assert!(close(&x.dot(&a), &Matrix::eye(3), 1e-12));
        let r = chol_upper(&a).unwrap();
        assert!(close(&chol2inv(&r).unwrap(), &x, 1e-14));
        assert!(cholinv(&array![[1.0, 2.0], [2.0, 1.0]]).is_err());
    }

    #[test]
    fn subspace_angles() {
        let quarter = std::f64::consts::FRAC_PI_4;
        let a = subspace(&crate::col(vec![1.0, 0.0]), &crate::col(vec![1.0, 1.0])).unwrap();
        assert!((a[[0, 0]] - quarter).abs() < 1e-12);
        let b = subspace(
            &crate::col(vec![1.0, 0.0, 0.0]),
            &crate::col(vec![0.0, 1.0, 0.0]),
        )
        .unwrap();
        assert!((b[[0, 0]] - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let c = subspace(&crate::col(vec![1.0, 1e-9]), &crate::col(vec![1.0, 0.0])).unwrap();
        assert!((c[[0, 0]] - 1e-9).abs() < 1e-15);
    }

    #[test]
    fn eigenvalue_condition_numbers() {
        let c = condeig(&array![[1.0, 2.0], [3.0, 4.0]]).unwrap();
        assert!(c.iter().all(|&x| (x - 1.0150).abs() < 1e-4));
        assert!(close(
            &condeig(&array![[2.0, 1.0], [1.0, 2.0]]).unwrap(),
            &Matrix::ones((2, 1)),
            1e-12
        ));
        assert!(condeig(&array![[0.0, 1.0], [-1.0, 0.0]]).is_ok());
        assert!(call("condeig", &[array![[0.0, 1.0], [-1.0, 0.0]]], 3).is_err());
    }

    #[test]
    fn famous_matrices() {
        let p = pascal(4, 0).unwrap();
        assert_eq!(
            p,
            array![
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 2.0, 3.0, 4.0],
                [1.0, 3.0, 6.0, 10.0],
                [1.0, 4.0, 10.0, 20.0]
            ]
        );
        let l = pascal(3, 1).unwrap();
        assert_eq!(
            l,
            array![[1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [1.0, -2.0, 1.0]]
        );
        assert_eq!(l.dot(&l), Matrix::eye(3));
        assert_eq!(pascal(3, -1).unwrap(), l.mapv(f64::abs));
        for n in [3, 4] {
            let c = pascal(n, 2).unwrap();
            assert_eq!(c.dot(&c).dot(&c), Matrix::eye(n));
        }
        assert!(pascal(3, 3).is_err());

        let r = rosser();
        assert_eq!(r, r.t());
        assert_eq!((0..8).map(|i| r[[i, i]]).sum::<f64>(), 4040.0);
        let shifted = &r - &(Matrix::eye(8) * 1000.0);
        let (_, k) = rref(&shifted, Some(1e-6)).unwrap();
        assert_eq!(k.len(), 6);

        assert_eq!(
            wilkinson(3),
            array![[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
        );
        assert_eq!(wilkinson(4)[[0, 0]], 1.5);

        for n in [1, 2, 8, 12, 20, 24, 40] {
            let h = hadamard(n).unwrap();
            assert_eq!(h.dot(&h.t()), Matrix::eye(n as usize) * n as f64);
            assert!(h.row(0).iter().chain(h.column(0).iter()).all(|&x| x == 1.0));
        }
        assert!(hadamard(6).is_err() && hadamard(5).is_err());

        assert_eq!(
            invhilb(3),
            array![
                [9.0, -36.0, 30.0],
                [-36.0, 192.0, -180.0],
                [30.0, -180.0, 180.0]
            ]
        );
        let h = crate::matrix_extra::hilb(6).unwrap();
        assert!(close(&invhilb(6).dot(&h), &Matrix::eye(6), 1e-6));
    }

    #[test]
    fn arity_errors_and_unknown_names() {
        assert_eq!(call("hess", &[], 1).unwrap_err().0, "Invalid call to hess");
        assert_eq!(
            call("rosser", &[scalar(1.0)], 1).unwrap_err().0,
            "Invalid call to rosser"
        );
        assert!(dispatch("not_a_function", &[], 1).unwrap().is_none());
        let out = call("schur", &[array![[1.0, 2.0], [3.0, 4.0]]], 2).unwrap();
        assert_eq!(out.len(), 2);
    }
}
