//! Matrix-factorization updates, special matrices and matrix predicates.
//!
//! The Cholesky and QR updates apply Givens rotations with the LAPACK 3.10 sign convention
//! (`c >= 0`), which reproduces the factor signs of Octave.

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result, decomp, matfun_extra, matrix_extra, ops, scalar};

const EPS: f64 = f64::EPSILON;

fn fail<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::new(msg.into()))
}

/// Name-based dispatcher used by [crate::builtin::call]. Returns `Ok(None)` for names or
/// argument forms this module does not implement.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let (nargs, max_out) = match name {
        "cholupdate" => (2..=2, 2),
        "cholinsert" => (3..=3, 2),
        "choldelete" => (2..=2, 1),
        "cholshift" => (3..=3, 1),
        "qrupdate" => (4..=4, 2),
        "qrinsert" => (4..=4, 2),
        "qrdelete" => (3..=3, 2),
        "qrshift" => (4..=4, 2),
        "luupdate" => (4..=5, 3),
        "krylov" => (3..=5, 3),
        "qzhess" => (2..=2, 4),
        "isdefinite" => (1..=2, 1),
        "issymmetric" | "ishermitian" => (1..=3, 1),
        "commutation_matrix" => (1..=2, 1),
        "duplication_matrix" | "hadamard" => (1..=1, 1),
        "blkmm" => (2..=2, 1),
        "dot" => (2..=3, 1),
        "bandwidth" => (1..=2, 2),
        "linsolve" => (2..=3, 2),
        _ => return Ok(None),
    };
    let invalid = || Error::new(format!("Invalid call to {name}"));
    if !nargs.contains(&args.len()) || nargout > max_out {
        return Err(invalid());
    }
    let index = |i: usize| match args[i].len() {
        1 => Ok(args[i][[0, 0]].trunc() as i64),
        _ => Err(invalid()),
    };
    let complex = |i: usize| CMatrix::from_real(args[i].clone());
    Ok(Some(match name {
        "cholupdate" => {
            let (r, info) = cholupdate(&args[0], &args[1], false)?;
            vec![r, scalar(info as f64)]
        }
        "cholinsert" => {
            let (r, info) = cholinsert(&args[0], index(1)?, &args[2])?;
            if nargout < 2 && info > 0 {
                return fail(match info {
                    1 => "cholinsert: insertion violates positiveness",
                    _ => "cholinsert: singular matrix",
                });
            }
            vec![r, scalar(info as f64)]
        }
        "choldelete" => vec![choldelete(&args[0], index(1)?)?],
        "cholshift" => vec![cholshift(&args[0], index(1)?, index(2)?)?],
        "qrupdate" => pair(qrupdate(&args[0], &args[1], &args[2], &args[3])?),
        "qrinsert" => pair(qrinsert(&args[0], &args[1], &args[2], &args[3], false)?),
        "qrdelete" => pair(qrdelete(&args[0], &args[1], &args[2], false)?),
        "qrshift" => pair(qrshift(&args[0], &args[1], index(2)?, index(3)?)?),
        "luupdate" if args.len() == 4 => {
            if nargout > 2 {
                return fail("element number 3 undefined in return list");
            }
            pair(luupdate(&args[0], &args[1], &args[2], &args[3])?)
        }
        "luupdate" => {
            let (l, u, p) = luupdate_pivoted(&args[0], &args[1], &args[2], &args[3], &args[4])?;
            vec![l, u, p]
        }
        "krylov" => {
            let eps1 = args.get(3).and_then(|m| m.iter().next().copied()).unwrap_or(1e-12);
            let pivot = args.get(4).is_some_and(crate::is_true);
            let (n, m) = args[0].dim();
            if n != m || n == 0 {
                return fail(format!("krylov: A({n} x {m}) must be a non-empty square matrix"));
            }
            if args[1].nrows() != n {
                let (r, c) = args[1].dim();
                return fail(format!("krylov: A({n} x {n}), V({r} x {c}): argument dimensions do not match"));
            }
            if args[2].len() != 1 || args[2][[0, 0]].fract() != 0.0 {
                return fail("krylov: K must be a scalar integer");
            }
            if args[2][[0, 0]] < 1.0 {
                return fail("krylov: K must be a positive integer");
            }
            let (u, h) = krylov(&args[0], &args[1], args[2][[0, 0]] as usize, eps1, pivot);
            let nu = scalar(u.ncols() as f64);
            vec![u, h, nu]
        }
        "qzhess" => {
            let (aa, bb, q, z) = qzhess(&args[0], &args[1])?;
            vec![aa, bb, q, z]
        }
        "isdefinite" => vec![ops::from_bool(isdefinite(&complex(0), args.get(1))?)],
        "issymmetric" | "ishermitian" => {
            if args.len() == 3 {
                return fail(format!("{name}: SKEWOPT must be 'skew' or 'nonskew'"));
            }
            let tol = tolerance(name, args.get(1))?;
            vec![ops::from_bool(is_symmetric(&complex(0), false, false, tol))]
        }
        "commutation_matrix" => {
            let m = positive(&args[0], "commutation_matrix: M")?;
            let n = args.get(1).map_or(Ok(m), |n| positive(n, "commutation_matrix: N"))?;
            vec![commutation_matrix(m, n)]
        }
        "duplication_matrix" => vec![duplication_matrix(positive(&args[0], "duplication_matrix: N")?)],
        "hadamard" => vec![hadamard(&args[0])?],
        "blkmm" => vec![blkmm(&complex(0), &complex(1))?.re],
        "dot" => vec![dot(&complex(0), &complex(1), args.get(2))?.re],
        "bandwidth" if args.len() == 2 => return fail(BANDWIDTH_TYPE),
        "linsolve" if args.len() == 3 => return fail("linsolve: OPTS must be a structure"),
        "linsolve" => {
            let x = matfun_extra::linsolve(&args[0], &args[1])?;
            if nargout < 2 { vec![x] } else { vec![x, scalar(rcond_or_zero(&args[0]))] }
        }
        _ => return Ok(None),
    }))
}

/// Error text for an invalid `bandwidth` type.
pub const BANDWIDTH_TYPE: &str = "bandwidth: TYPE must be \"lower\" or \"upper\"";

fn pair((a, b): (Matrix, Matrix)) -> Vec<Matrix> {
    vec![a, b]
}

fn positive(m: &Matrix, what: &str) -> Result<usize> {
    match m.iter().next() {
        Some(&x) if m.len() == 1 && x >= 1.0 && x.fract() == 0.0 => Ok(x as usize),
        _ => fail(format!("{what} must be a positive integer")),
    }
}

// ---------------------------------------------------------------------------------------------
// Givens rotations
// ---------------------------------------------------------------------------------------------

/// `(c, s)` with `[c s; -s c] * [f; g] = [r; 0]`, `c >= 0` and `r` signed like `f`.
fn rot(f: f64, g: f64) -> (f64, f64) {
    if g == 0.0 {
        (1.0, 0.0)
    } else if f == 0.0 {
        (0.0, g.signum())
    } else {
        let h = f.hypot(g);
        (f.abs() / h, g / h.copysign(f))
    }
}

/// Applies `[c s; -s c]` to rows `i` and `k`.
fn rot_rows(m: &mut Matrix, i: usize, k: usize, (c, s): (f64, f64)) {
    for j in 0..m.ncols() {
        let (a, b) = (m[[i, j]], m[[k, j]]);
        m[[i, j]] = c * a + s * b;
        m[[k, j]] = c * b - s * a;
    }
}

/// Applies `[c s; -s c]'` from the right to columns `i` and `k`.
fn rot_cols(m: &mut Matrix, i: usize, k: usize, (c, s): (f64, f64)) {
    for j in 0..m.nrows() {
        let (a, b) = (m[[j, i]], m[[j, k]]);
        m[[j, i]] = c * a + s * b;
        m[[j, k]] = c * b - s * a;
    }
}

/// Zeroes `r(k+1, col)` with a rotation of rows `k`, `k+1`, keeping `q*r` unchanged.
fn eliminate(q: Option<&mut Matrix>, r: &mut Matrix, k: usize, col: usize) {
    let g = rot(r[[k, col]], r[[k + 1, col]]);
    rot_rows(r, k, k + 1, g);
    r[[k + 1, col]] = 0.0;
    if let Some(q) = q {
        rot_cols(q, k, k + 1, g);
    }
}

fn triu(r: &Matrix) -> Matrix {
    Matrix::from_shape_fn(r.dim(), |(i, j)| if i <= j { r[[i, j]] } else { 0.0 })
}

fn leading(m: &Matrix, rows: usize, cols: usize) -> Matrix {
    m.slice(ndarray::s![..rows, ..cols]).to_owned()
}

fn without_col(m: &Matrix, j: usize) -> Matrix {
    Matrix::from_shape_fn((m.nrows(), m.ncols() - 1), |(r, c)| m[[r, c + (c >= j) as usize]])
}

fn with_col(m: &Matrix, j: usize, x: &[f64]) -> Matrix {
    Matrix::from_shape_fn((m.nrows(), m.ncols() + 1), |(r, c)| match c.cmp(&j) {
        std::cmp::Ordering::Less => m[[r, c]],
        std::cmp::Ordering::Equal => x[r],
        std::cmp::Ordering::Greater => m[[r, c - 1]],
    })
}

fn with_zero_row(r: &Matrix) -> Matrix {
    Matrix::from_shape_fn((r.nrows() + 1, r.ncols()), |(i, j)| if i < r.nrows() { r[[i, j]] } else { 0.0 })
}

/// Moves column `i` of the triangular factor `r` to position `j` and retriangularizes.
fn shift_columns(mut q: Option<&mut Matrix>, r: &Matrix, i: usize, j: usize) -> Matrix {
    let mut r = with_col(&without_col(r, i), j, &r.column(i).to_vec());
    let last = r.nrows().saturating_sub(1);
    if i < j {
        for k in i..j.min(last) {
            eliminate(q.as_deref_mut(), &mut r, k, k);
        }
    } else {
        for k in (j..i.min(last)).rev() {
            eliminate(q.as_deref_mut(), &mut r, k, j);
        }
    }
    r
}

// ---------------------------------------------------------------------------------------------
// Cholesky updates
// ---------------------------------------------------------------------------------------------

/// Solves `r' * w = u` by forward substitution; `None` when a diagonal entry is zero.
fn solve_rt(r: &Matrix, u: &[f64]) -> Option<Vec<f64>> {
    let mut w: Vec<f64> = Vec::with_capacity(u.len());
    for (k, &uk) in u.iter().enumerate() {
        if r[[k, k]] == 0.0 {
            return None;
        }
        let s: f64 = w.iter().enumerate().map(|(i, wi)| r[[i, k]] * wi).sum();
        w.push((uk - s) / r[[k, k]]);
    }
    Some(w)
}

/// Factor `R1` with `R1'*R1 = R'*R + x*x'`, or `R'*R - x*x'` when `downdate` is set.
///
/// The second value is 0 on success, 1 when the downdate is not positive definite and 2 when `R`
/// is singular; `R` is then returned unchanged.
pub fn cholupdate(r: &Matrix, x: &Matrix, downdate: bool) -> Result<(Matrix, usize)> {
    let n = r.nrows();
    if r.ncols() != n || x.dim() != (n, 1) {
        return fail("cholupdate: dimension mismatch between R and U");
    }
    let mut r1 = r.clone();
    let mut u: Vec<f64> = x.iter().copied().collect();
    if !downdate {
        for k in 0..n {
            let (c, s) = rot(r1[[k, k]], u[k]);
            for j in k..n {
                let (a, b) = (r1[[k, j]], u[j]);
                r1[[k, j]] = c * a + s * b;
                u[j] = c * b - s * a;
            }
        }
        return Ok((r1, 0));
    }
    let Some(w) = solve_rt(r, &u) else { return Ok((r1, 2)) };
    let rho2 = 1.0 - w.iter().map(|v| v * v).sum::<f64>();
    if rho2 <= 0.0 {
        return Ok((r1, 1));
    }
    let mut rho = rho2.sqrt();
    let mut z = vec![0.0; n];
    for k in (0..n).rev() {
        let (c, s) = rot(rho, w[k]);
        rho = c * rho + s * w[k];
        for j in k..n {
            let (a, b) = (r1[[k, j]], z[j]);
            r1[[k, j]] = c * a - s * b;
            z[j] = s * a + c * b;
        }
    }
    Ok((r1, 0))
}

/// Cholesky factor after inserting row/column `x` at 1-based position `j`:
/// `A1(p,p) = R'*R`, `A1(:,j) = A1(j,:)' = x` with `p = [1:j-1, j+1:n+1]`.
///
/// The second value is 0 on success, 1 when `A1` is not positive definite and 2 when `R` is
/// singular; `R` padded with zeros is then returned.
pub fn cholinsert(r: &Matrix, j: i64, x: &Matrix) -> Result<(Matrix, usize)> {
    let n = r.nrows();
    if r.ncols() != n || x.dim() != (n + 1, 1) {
        return fail("cholinsert: dimension mismatch between R and U");
    }
    if j < 1 || j as usize > n + 1 {
        return fail("cholinsert: index J out of range");
    }
    let j = j as usize - 1;
    let r = triu(r);
    let pad = with_zero_row(&r);
    let failed = |info| Ok((with_col(&pad, n, &vec![0.0; n + 1]), info));
    let mut v: Vec<f64> = x.iter().copied().collect();
    let d = v.remove(j);
    let Some(mut w) = solve_rt(&r, &v) else { return failed(2) };
    let rho2 = d - w.iter().map(|v| v * v).sum::<f64>();
    if rho2 <= 0.0 {
        return failed(1);
    }
    w.push(rho2.sqrt());
    let mut r1 = with_col(&pad, j, &w);
    for k in (j..n).rev() {
        eliminate(None, &mut r1, k, j);
    }
    Ok((r1, 0))
}

/// Cholesky factor of `A` with row and column `j` (1-based) removed, where `A = R'*R`.
pub fn choldelete(r: &Matrix, j: i64) -> Result<Matrix> {
    let n = r.nrows();
    if r.ncols() != n {
        return fail("choldelete: R must be a square matrix");
    }
    if j < 1 || j as usize > n {
        return fail("choldelete: index out of range");
    }
    let j = j as usize - 1;
    let mut r1 = without_col(&triu(r), j);
    for k in j..n - 1 {
        eliminate(None, &mut r1, k, k);
    }
    Ok(leading(&r1, n - 1, n - 1))
}

/// Cholesky factor of `A(p,p)`, `A = R'*R`, where `p` moves the 1-based index `i` to position `j`.
pub fn cholshift(r: &Matrix, i: i64, j: i64) -> Result<Matrix> {
    let n = r.nrows() as i64;
    if r.ncols() as i64 != n {
        return fail("cholshift: R must be a square matrix");
    }
    if i.min(j) < 1 || i.max(j) > n {
        return fail("cholshift: index out of range");
    }
    Ok(if i == j { r.clone() } else { shift_columns(None, &triu(r), i as usize - 1, j as usize - 1) })
}

// ---------------------------------------------------------------------------------------------
// QR updates
// ---------------------------------------------------------------------------------------------

/// Whether `(q, r)` is a full (`Some(false)`) or economized (`Some(true)`) factorization.
fn economized(q: &Matrix, r: &Matrix) -> Option<bool> {
    let (m, k) = q.dim();
    match (k == r.nrows(), m == k) {
        (true, true) => Some(false),
        (true, false) if k < m && k == r.ncols() => Some(true),
        _ => None,
    }
}

/// `Q' * x`; for an economized `q` a unit vector orthogonal to its columns is appended to `q` so
/// that `Q*w = x` holds exactly.
fn project(q: &mut Matrix, x: &[f64], economy: bool) -> Vec<f64> {
    let coeffs = |q: &Matrix, v: &[f64]| -> Vec<f64> {
        q.columns().into_iter().map(|c| c.iter().zip(v).map(|(a, b)| a * b).sum()).collect()
    };
    let mut w = coeffs(q, x);
    if !economy {
        return w;
    }
    let norm = |v: &[f64]| v.iter().fold(0.0, |s: f64, a| s.hypot(*a));
    let residual = |q: &Matrix, v: &mut [f64]| {
        let h = coeffs(q, v);
        for (i, vi) in v.iter_mut().enumerate() {
            *vi -= h.iter().enumerate().map(|(k, hk)| q[[i, k]] * hk).sum::<f64>();
        }
        h
    };
    let mut v = x.to_vec();
    residual(q, &mut v);
    for (wk, dk) in w.iter_mut().zip(residual(q, &mut v)) {
        *wk += dk;
    }
    let mut rho = norm(&v);
    if rho <= 10.0 * EPS * norm(x) {
        // `x` is in the range of `q`: any orthogonal unit vector completes the basis.
        rho = 0.0;
        let gap = |i: usize| 1.0 - q.row(i).iter().map(|a| a * a).sum::<f64>();
        let i = (0..q.nrows()).max_by(|&a, &b| gap(a).total_cmp(&gap(b))).unwrap_or(0);
        v = vec![0.0; q.nrows()];
        v[i] = 1.0;
        residual(q, &mut v);
        residual(q, &mut v);
    }
    let scale = norm(&v);
    v.iter_mut().for_each(|a| *a /= scale);
    *q = with_col(q, q.ncols(), &v);
    w.push(rho);
    w
}

/// QR factorization of `Q*R + u*v'` for full or economized factors; `u` and `v` may have several
/// columns, applied as successive rank-1 updates.
pub fn qrupdate(q: &Matrix, r: &Matrix, u: &Matrix, v: &Matrix) -> Result<(Matrix, Matrix)> {
    let Some(economy) = economized(q, r) else { return fail("qrupdate: Q and R dimensions don't match") };
    let ((m, k), n) = (q.dim(), r.ncols());
    if u.nrows() != m || v.nrows() != n || u.ncols() != v.ncols() {
        return fail("qrupdate: dimensions mismatch");
    }
    let (mut q, mut r) = (q.clone(), triu(r));
    if k == 0 {
        return Ok((q, r));
    }
    for p in 0..u.ncols() {
        let mut w = project(&mut q, &u.column(p).to_vec(), economy);
        // First `Q'*(Q*R + u*v')`, then the part of `u` outside the range of an economized `Q`,
        // which is one more row `rho*v'` of the triangle.
        for i in (1..k).rev() {
            let g = rot(w[i - 1], w[i]);
            w[i - 1] = g.0 * w[i - 1] + g.1 * w[i];
            rot_rows(&mut r, i - 1, i, g);
            rot_cols(&mut q, i - 1, i, g);
        }
        for j in 0..n {
            r[[0, j]] += w[0] * v[[j, p]];
        }
        for i in 0..(k - 1).min(n) {
            eliminate(Some(&mut q), &mut r, i, i);
        }
        if economy {
            r = with_zero_row(&r);
            for j in 0..n {
                r[[k, j]] = w[k] * v[[j, p]];
            }
            for i in 0..k {
                let g = rot(r[[i, i]], r[[k, i]]);
                rot_rows(&mut r, i, k, g);
                rot_cols(&mut q, i, k, g);
                r[[k, i]] = 0.0;
            }
            (q, r) = (leading(&q, m, k), leading(&r, k, n));
        }
    }
    Ok((q, r))
}

/// QR factorization of `A = Q*R` with `x` inserted as column (or row, `row = true`) `j`.
///
/// An economized `Q` gains one column when a column is inserted; row insertion needs the full
/// factorization.
pub fn qrinsert(q: &Matrix, r: &Matrix, j: &Matrix, x: &Matrix, row: bool) -> Result<(Matrix, Matrix)> {
    let ((m, k), n) = (q.dim(), r.ncols());
    let economy = match economized(q, r) {
        Some(e) if !(row && e) => e,
        _ => return fail("qrinsert: dimension mismatch"),
    };
    if row && x.dim() != (1, n) {
        return fail("qrinsert: dimension mismatch");
    }
    if j.len() != 1 || (!row && x.dim() != (m, 1)) {
        return fail("qrinsert: dimensions mismatch");
    }
    let j = j[[0, 0]].trunc();
    if !(1.0..=(if row { m } else { n } + 1) as f64).contains(&j) {
        return fail("qrinsert: index out of range");
    }
    let j = j as usize - 1;
    let r = triu(r);
    if row {
        let mut q1 = Matrix::from_shape_fn((m + 1, m + 1), |(i, c)| match (i == j, c) {
            (true, c) => (c == 0) as u8 as f64,
            (_, 0) => 0.0,
            (_, c) => q[[i - (i > j) as usize, c - 1]],
        });
        let mut r1 = Matrix::from_shape_fn((m + 1, n), |(i, c)| if i == 0 { x[[0, c]] } else { r[[i - 1, c]] });
        for i in 0..m.min(n) {
            eliminate(Some(&mut q1), &mut r1, i, i);
        }
        return Ok((q1, r1));
    }
    let mut q1 = q.clone();
    let w = project(&mut q1, &x.iter().copied().collect::<Vec<_>>(), economy);
    let rows = k + economy as usize;
    let mut r1 = with_col(&if economy { with_zero_row(&r) } else { r }, j, &w);
    for i in (j..rows.saturating_sub(1)).rev() {
        eliminate(Some(&mut q1), &mut r1, i, j);
    }
    Ok((q1, r1))
}

/// QR factorization of `A = Q*R` with column(s) (or row, `row = true`) `j` removed.
///
/// An economized `Q` loses one column per deleted column; row deletion needs the full
/// factorization and a scalar `j`.
pub fn qrdelete(q: &Matrix, r: &Matrix, j: &Matrix, row: bool) -> Result<(Matrix, Matrix)> {
    let ((m, _), n) = (q.dim(), r.ncols());
    let economy = match economized(q, r) {
        Some(e) if !(row && e) => e,
        _ => return fail("qrdelete: dimension mismatch"),
    };
    let (mut q1, mut r1) = (q.clone(), triu(r));
    if row {
        if j.len() != 1 {
            return fail("qrdelete: invalid index J");
        }
        let j = j[[0, 0]].trunc();
        if !(1.0..=m as f64).contains(&j) {
            return fail("qrdelete: index out of range");
        }
        let j = j as usize - 1;
        for i in (1..m).rev() {
            let g = rot(q1[[j, i - 1]], q1[[j, i]]);
            rot_cols(&mut q1, i - 1, i, g);
            rot_rows(&mut r1, i - 1, i, g);
        }
        let q1 = Matrix::from_shape_fn((m - 1, m - 1), |(i, c)| q1[[i + (i >= j) as usize, c + 1]]);
        return Ok((q1, r1.slice(ndarray::s![1.., ..]).to_owned()));
    }
    let mut cols: Vec<f64> = j.iter().map(|x| x.trunc()).collect();
    cols.sort_by(|a, b| b.total_cmp(a));
    if cols.windows(2).any(|w| w[0] == w[1]) {
        return fail("qrdelete: invalid index J");
    }
    if cols.iter().any(|j| !(1.0..=n as f64).contains(j)) {
        // Octave reports this error under the name of the insertion function.
        return fail("qrinsert: index out of range");
    }
    for j in cols.iter().map(|&j| j as usize - 1) {
        r1 = without_col(&r1, j);
        for i in j..r1.nrows().saturating_sub(1).min(r1.ncols()) {
            eliminate(Some(&mut q1), &mut r1, i, i);
        }
        if economy {
            (q1, r1) = (leading(&q1, m, r1.ncols()), leading(&r1, r1.ncols(), r1.ncols()));
        }
    }
    Ok((q1, r1))
}

/// QR factorization of `A(:,p)`, `A = Q*R`, where `p` moves the 1-based column `i` to position `j`.
pub fn qrshift(q: &Matrix, r: &Matrix, i: i64, j: i64) -> Result<(Matrix, Matrix)> {
    if economized(q, r).is_none() {
        return fail("qrshift: dimensions mismatch");
    }
    if i.min(j) < 1 || i.max(j) > r.ncols() as i64 {
        return fail("qrshift: index out of range");
    }
    let mut q1 = q.clone();
    let r1 = if i == j { r.clone() } else { shift_columns(Some(&mut q1), &triu(r), i as usize - 1, j as usize - 1) };
    Ok((q1, r1))
}

// ---------------------------------------------------------------------------------------------
// LU updates
// ---------------------------------------------------------------------------------------------

fn check_lu(l: &Matrix, u: &Matrix, x: &Matrix, y: &Matrix) -> Result<()> {
    let (m, n) = (l.nrows(), u.ncols());
    if l.ncols() != u.nrows() || l.ncols() != m.min(n) {
        return fail("luupdate: dimension mismatch");
    }
    if x.nrows() != m || y.nrows() != n || x.ncols() != y.ncols() {
        return fail("luupdate: dimensions mismatch");
    }
    Ok(())
}

/// Unpivoted LU factorization of `L*U + x*y.'` by Bennett's recurrence; a zero pivot gives
/// NaN or Inf entries, use [`luupdate_pivoted`] for stability.
pub fn luupdate(l: &Matrix, u: &Matrix, x: &Matrix, y: &Matrix) -> Result<(Matrix, Matrix)> {
    check_lu(l, u, x, y)?;
    let (mut l, mut u) = (l.clone(), u.clone());
    let (m, k, n) = (l.nrows(), l.ncols(), u.ncols());
    for p in 0..x.ncols() {
        let (mut x, mut y) = (x.column(p).to_vec(), y.column(p).to_vec());
        for i in 0..k {
            let xi = x[i];
            for j in i..n {
                u[[i, j]] += xi * y[j];
            }
            let f = y[i] / u[[i, i]];
            for j in i + 1..n {
                y[j] -= f * u[[i, j]];
            }
            for r in i + 1..m {
                x[r] -= l[[r, i]] * xi;
                l[[r, i]] += x[r] * f;
            }
        }
    }
    Ok((l, u))
}

/// Working state `p'*l*(u + w*y') = A` of a pivoted LU update.
#[derive(Clone)]
struct PivotedLu {
    l: Matrix,
    u: Matrix,
    p: Matrix,
    w: Vec<f64>,
}

fn swap_rows(m: &mut Matrix, i: usize, k: usize) {
    for j in 0..m.ncols() {
        m.swap((i, j), (k, j));
    }
}

impl PivotedLu {
    /// Exchanges rows `i`, `i+1` and restores the unit lower triangular shape of `l`.
    fn swap(&mut self, i: usize) {
        let f = self.l[[i + 1, i]];
        swap_rows(&mut self.l, i, i + 1);
        swap_rows(&mut self.p, i, i + 1);
        for r in 0..self.l.nrows() {
            let a = self.l[[r, i + 1]];
            self.l[[r, i + 1]] = self.l[[r, i]] - f * a;
            self.l[[r, i]] = a;
        }
        self.l[[i, i + 1]] = 0.0;
        swap_rows(&mut self.u, i, i + 1);
        for c in 0..self.u.ncols() {
            self.u[[i, c]] += f * self.u[[i + 1, c]];
        }
        self.w.swap(i, i + 1);
        self.w[i] += f * self.w[i + 1];
    }

    /// Eliminates `b` below the pivot `a` (entries `i+1` and `i` of `w` or of a column of `u`),
    /// exchanging rows first when `a` is less than a tenth of the alternative pivot.
    fn reduce(&mut self, i: usize, entry: impl Fn(&Self, usize) -> f64) {
        let (a, b) = (entry(self, i), entry(self, i + 1));
        if b == 0.0 {
            return;
        }
        if a.abs() < 0.1 * (b + self.l[[i + 1, i]] * a).abs() {
            self.swap(i);
        }
        let t = entry(self, i + 1) / entry(self, i);
        for r in 0..self.l.nrows() {
            self.l[[r, i]] += t * self.l[[r, i + 1]];
        }
        for c in 0..self.u.ncols() {
            self.u[[i + 1, c]] -= t * self.u[[i, c]];
        }
    }

    /// Replaces `u` by `u + w*y'`: `w` is reduced to a multiple of `e1`, then `u` to a triangle.
    fn update(&mut self, w: Vec<f64>, y: ndarray::ArrayView1<f64>) {
        let last = w.len() - 1;
        self.w = w;
        for i in (0..last).rev() {
            self.reduce(i, |s, r| s.w[r]);
            self.w[i + 1] = 0.0;
        }
        for (j, e) in y.iter().enumerate() {
            self.u[[0, j]] += self.w[0] * e;
        }
        for i in 0..last.min(y.len()) {
            self.reduce(i, |s, r| s.u[[r, i]]);
            self.u[[i + 1, i]] = 0.0;
        }
    }
}

/// Row-pivoted LU factorization `P1'*L1*U1 = P'*L*U + x*y.'`.
///
/// Rows are exchanged only when a pivot is less than a tenth of the alternative one, so entries
/// of `L1` may exceed 1.
pub fn luupdate_pivoted(l: &Matrix, u: &Matrix, p: &Matrix, x: &Matrix, y: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let m = l.nrows();
    let is_perm = p.iter().all(|&v| v == 0.0 || v == 1.0)
        && p.rows().into_iter().all(|r| r.sum() == 1.0)
        && p.columns().into_iter().all(|c| c.sum() == 1.0);
    if !is_perm {
        return fail("luupdate: P must be a permutation matrix");
    }
    if p.dim() != (m, m) {
        return fail("luupdate: dimension mismatch");
    }
    check_lu(l, u, x, y)?;
    let (k, n) = (l.ncols(), u.ncols());
    let mut s = PivotedLu { l: l.clone(), u: u.clone(), p: p.clone(), w: Vec::new() };
    if k == 0 {
        return Ok((s.l, s.u, s.p));
    }
    for c in 0..x.ncols() {
        let mut w: Vec<f64> = s.p.dot(&x.column(c)).to_vec();
        for i in 0..k {
            for r in i + 1..m {
                w[r] -= s.l[[r, i]] * w[i];
            }
        }
        // For a tall `l`, the part `tail` of `x` outside its range is first left out of the update
        // and then added as `l += tail*(y'/u)`, so its rows are never chosen as pivots.
        let tail = w.split_off(k);
        if tail.iter().all(|&e| e == 0.0) {
            s.update(w, y.column(c));
            continue;
        }
        let mut trial = s.clone();
        trial.update(w.clone(), y.column(c));
        let mut z = y.column(c).to_vec();
        for j in 0..n {
            for i in 0..j {
                z[j] -= z[i] * trial.u[[i, j]];
            }
            z[j] /= trial.u[[j, j]];
        }
        if z.iter().all(|e| e.is_finite()) {
            for (r, e) in tail.iter().enumerate() {
                for (j, f) in z.iter().enumerate() {
                    trial.l[[k + r, j]] += e * f;
                }
            }
            s = trial;
            continue;
        }
        // The new leading rows are dependent: append the tail as one more column of `l` instead.
        let big = (0..tail.len()).fold(0, |b, r| if tail[r].abs() > tail[b].abs() { r } else { b });
        let mut extra: Vec<f64> = vec![0.0; k];
        extra.extend(tail.iter().map(|e| e / tail[big]));
        extra.swap(k, k + big);
        swap_rows(&mut s.l, k, k + big);
        swap_rows(&mut s.p, k, k + big);
        s.l = with_col(&s.l, k, &extra);
        s.u = with_zero_row(&s.u);
        w.push(tail[big]);
        s.update(w, y.column(c));
        (s.l, s.u) = (leading(&s.l, m, k), leading(&s.u, k, n));
    }
    Ok((s.l, s.u, s.p))
}

// ---------------------------------------------------------------------------------------------
// Krylov subspaces, matrix pencils and Schur forms
// ---------------------------------------------------------------------------------------------

/// Orthonormal basis `u` of `span [v, a*v, ..., a^(k-1)*v]` by Householder reflections, and
/// `h = u'*a*u`. Directions with a remaining norm of at most `eps1` are dropped; `pivot` selects
/// the largest component as the pivot of each reflection.
pub fn krylov(a: &Matrix, v: &Matrix, k: usize, eps1: f64, pivot: bool) -> (Matrix, Matrix) {
    let n = a.nrows();
    let mut q = Matrix::eye(n);
    let (mut nu, mut block) = (0, v.clone());
    for _ in 0..k {
        let first = nu;
        for x in block.columns() {
            if nu == n {
                break;
            }
            let mut w = q.t().dot(&x);
            w.iter_mut().take(nu).for_each(|e| *e = 0.0);
            let norm = w.iter().fold(0.0, |s: f64, e| s.hypot(*e));
            if norm.is_nan() || norm <= eps1 {
                continue;
            }
            if pivot {
                let p = (nu..n).fold(nu, |b, i| if w[i].abs() > w[b].abs() { i } else { b });
                w.swap(nu, p);
                for i in 0..n {
                    q.swap((i, nu), (i, p));
                }
            }
            w[nu] += norm.copysign(w[nu]);
            let beta = 2.0 / w.dot(&w);
            let qw = q.dot(&w);
            for ((i, j), e) in q.indexed_iter_mut() {
                *e -= beta * qw[i] * w[j];
            }
            nu += 1;
        }
        if nu == first {
            break;
        }
        block = a.dot(&q.slice(ndarray::s![.., first..nu]));
    }
    if nu == 0 {
        return (Matrix::zeros((0, 0)), Matrix::zeros((0, 0)));
    }
    let u = leading(&q, n, nu);
    let mut h = u.t().dot(a).dot(&u);
    if v.ncols() == 1 {
        for ((i, j), e) in h.indexed_iter_mut() {
            if i > j + 1 {
                *e = 0.0;
            }
        }
    }
    (u, h)
}

/// Hessenberg-triangular form of the pencil `(a, b)`: `aa = q*a*z` is upper Hessenberg and
/// `bb = q*b*z` upper triangular with orthogonal `q`, `z`. Returns `(aa, bb, q, z)`.
pub fn qzhess(a: &Matrix, b: &Matrix) -> Result<(Matrix, Matrix, Matrix, Matrix)> {
    let n = a.nrows();
    if a.dim() != (n, n) || b.dim() != (n, n) {
        return fail("qzhess: incompatible dimensions");
    }
    let (q, bb) = decomp::qr(&CMatrix::from_real(b.clone()), false);
    let (mut q, mut bb) = (ops::transpose(&q.re), triu(&bb.re));
    let mut aa = q.dot(a);
    let mut z = Matrix::eye(n);
    for j in 0..n.saturating_sub(2) {
        for i in (j + 2..n).rev() {
            let g = rot(aa[[i - 1, j]], aa[[i, j]]);
            for m in [&mut aa, &mut bb, &mut q] {
                rot_rows(m, i - 1, i, g);
            }
            aa[[i, j]] = 0.0;
            let g = rot(bb[[i, i]], bb[[i, i - 1]]);
            for m in [&mut aa, &mut bb, &mut z] {
                rot_cols(m, i, i - 1, g);
            }
            bb[[i, i - 1]] = 0.0;
        }
    }
    Ok((aa, bb, q, z))
}

/// Converts the real Schur form `a = ur*tr*ur'` to the complex one, `a = u*t*u'` with unitary `u`
/// and upper triangular `t`.
///
/// Each 2x2 block `[a b; c d]` is reduced by the unitary `G = [p, -conj(q); q, p]` built from the
/// eigenvector `(b, lambda - a)` scaled so that `p > 0`; `lambda` is the eigenvalue whose
/// imaginary part has the sign of `b`.
pub fn rsf2csf(ur: &Matrix, tr: &Matrix) -> Result<(CMatrix, CMatrix)> {
    let n = tr.nrows();
    if tr.ncols() != n || ur.dim() != (n, n) {
        return fail("rsf2csf: inconsistent matrix dimensions");
    }
    let (mut u, mut t) = (CMatrix::from_real(ur.clone()), CMatrix::from_real(tr.clone()));
    for k in 0..n.saturating_sub(1) {
        let (a, b, c, d) = (tr[[k, k]], tr[[k, k + 1]], tr[[k + 1, k]], tr[[k + 1, k + 1]]);
        if c == 0.0 {
            continue;
        }
        let half = (d - a) / 2.0;
        let disc = half * half + b * c;
        let (re, im) = if disc < 0.0 { (half, (-disc).sqrt().copysign(b)) } else { (half + disc.sqrt(), 0.0) };
        let h = b.hypot(re.hypot(im)).copysign(b);
        // The eigenvector is (0, 1) for a lower triangular block.
        let (p, qr, qi) = if b == 0.0 { (0.0, 1.0, 0.0) } else { (b / h, re / h, im / h) };
        // Multiplies the complex pair (x, y) by G from the right.
        let apply = |m: &mut CMatrix, i: [usize; 2], j: [usize; 2], qi: f64| {
            let (x, y) = ((m.re[i], m.im[i]), (m.re[j], m.im[j]));
            m.re[i] = x.0 * p + y.0 * qr - y.1 * qi;
            m.im[i] = x.1 * p + y.0 * qi + y.1 * qr;
            m.re[j] = y.0 * p - x.0 * qr - x.1 * qi;
            m.im[j] = y.1 * p + x.0 * qi - x.1 * qr;
        };
        for i in 0..n {
            apply(&mut u, [i, k], [i, k + 1], qi);
            apply(&mut t, [i, k], [i, k + 1], qi);
        }
        // The left factor G' is the same operation with conj(q).
        for j in 0..n {
            apply(&mut t, [k, j], [k + 1, j], -qi);
        }
        t.re[[k + 1, k]] = 0.0;
        t.im[[k + 1, k]] = 0.0;
    }
    Ok((u, t))
}

// ---------------------------------------------------------------------------------------------
// Matrix predicates
// ---------------------------------------------------------------------------------------------

/// Structure of a dense matrix as reported by Octave: `"Diagonal"` (scalars), `"Upper"`,
/// `"Lower"`, `"Positive Definite"` (Hermitian, positive diagonal and
/// `|a(i,j)|^2 < a(i,i)*a(j,j)`: probable, not proven), `"Rectangular"` or `"Full"`.
pub fn matrix_type(a: &CMatrix) -> &'static str {
    let (n, m) = a.dim();
    if n != m {
        return "Rectangular";
    }
    if n == 1 {
        return "Diagonal";
    }
    let zero = |i: usize, j: usize| a.re[[i, j]] == 0.0 && a.im[[i, j]] == 0.0;
    let pairs = || (0..n).flat_map(|i| (0..i).map(move |j| (i, j)));
    if (0..n).all(|i| !zero(i, i)) {
        if pairs().all(|(i, j)| zero(i, j)) {
            return "Upper";
        }
        if pairs().all(|(i, j)| zero(j, i)) {
            return "Lower";
        }
    }
    let positive = (0..n).all(|i| a.re[[i, i]] > 0.0 && a.im[[i, i]] == 0.0);
    let bounded = |(i, j): (usize, usize)| {
        let (x, y) = (a.re[[i, j]], a.im[[i, j]]);
        x == a.re[[j, i]] && y == -a.im[[j, i]] && x * x + y * y < a.re[[i, i]] * a.re[[j, j]]
    };
    if positive && pairs().all(bounded) { "Positive Definite" } else { "Full" }
}

/// Validates an optional tolerance argument (default 0).
pub fn tolerance(name: &str, tol: Option<&Matrix>) -> Result<f64> {
    match tol {
        None => Ok(0.0),
        Some(t) if t.len() == 1 && t[[0, 0]] >= 0.0 => Ok(t[[0, 0]]),
        Some(_) => fail(format!("{name}: TOL must be a scalar >= 0")),
    }
}

/// Tests `a == op(a)`, or `a == -op(a)` with `skew`, where `op` is the plain or the conjugate
/// (`hermitian`) transpose. A nonzero `tol` tests `norm(a -/+ op(a), inf) <= tol*norm(a, inf)`.
pub fn is_symmetric(a: &CMatrix, hermitian: bool, skew: bool, tol: f64) -> bool {
    let (n, m) = a.dim();
    if n != m {
        return false;
    }
    let (sr, si) = (if skew { -1.0 } else { 1.0 }, if hermitian != skew { -1.0 } else { 1.0 });
    if tol == 0.0 {
        return a.re.indexed_iter().all(|((i, j), &x)| x == sr * a.re[[j, i]] && a.im[[i, j]] == si * a.im[[j, i]]);
    }
    let (mut diff, mut size) = (0.0f64, 0.0f64);
    for i in 0..n {
        let (mut d, mut s) = (0.0, 0.0);
        for j in 0..n {
            let (x, y) = (a.re[[i, j]], a.im[[i, j]]);
            d += (x - sr * a.re[[j, i]]).hypot(y - si * a.im[[j, i]]);
            s += x.hypot(y);
        }
        if d.is_nan() {
            return false;
        }
        (diff, size) = (diff.max(d), size.max(s));
    }
    diff <= tol * size
}

/// True when `a` is Hermitian within `tol` and `a - tol*I` has a Cholesky factorization. The
/// default tolerance is `100*eps*norm(a, "fro")`.
pub fn isdefinite(a: &CMatrix, tol: Option<&Matrix>) -> Result<bool> {
    let (n, m) = a.dim();
    let tol = match tol {
        Some(_) => tolerance("isdefinite", tol)?,
        None => 100.0 * EPS * a.abs().iter().fold(0.0, |s: f64, x| s.hypot(*x)),
    };
    if n != m {
        return Ok(false);
    }
    if tol.is_nan() {
        return fail("ishermitian: TOL must be a scalar >= 0");
    }
    if !is_symmetric(a, true, false, tol) {
        return Ok(false);
    }
    let mut shifted = a.clone();
    for i in 0..n {
        shifted.re[[i, i]] -= tol;
    }
    Ok(decomp::chol(&shifted)?.1 == 0)
}

// ---------------------------------------------------------------------------------------------
// Special matrices
// ---------------------------------------------------------------------------------------------

/// The `mn x mn` permutation matrix `K` with `K*vec(A) = vec(A.')` for every `m x n` matrix `A`.
pub fn commutation_matrix(m: usize, n: usize) -> Matrix {
    let mut k = Matrix::zeros((m * n, m * n));
    for i in 0..m {
        for j in 0..n {
            k[[i * n + j, j * m + i]] = 1.0;
        }
    }
    k
}

/// The `n^2 x n(n+1)/2` matrix `D` with `D*vech(A) = vec(A)` for every symmetric `n x n` matrix `A`.
pub fn duplication_matrix(n: usize) -> Matrix {
    let mut d = Matrix::zeros((n * n, n * (n + 1) / 2));
    let mut c = 0;
    for j in 0..n {
        for i in j..n {
            d[[j * n + i, c]] = 1.0;
            d[[i * n + j, c]] = 1.0;
            c += 1;
        }
    }
    d
}

/// Signs of the normalized Hadamard matrix of order 28 used by Octave; bit `j` of row `i` marks a -1.
const HADAMARD_28: [u32; 28] = [
    0x0000000, 0xa841dfc, 0x053d97a, 0x5fc1076, 0xea3826e, 0x81ce65e, 0x5422ebe, 0x86f1ec2, 0x585df06, 0x18fa3f0,
    0x664e5e2, 0x9b269c6, 0x61f318e, 0x69a7e60, 0xb56d2a4, 0xc29f8b4, 0x2f7ac14, 0xf4b4554, 0xbcd682a, 0xd3e8d28,
    0x0f947ac, 0xce67318, 0x368bb4c, 0x3aad49a, 0xdd1b4c8, 0xed88b92, 0x7354ad8, 0xb313732,
];

/// Hadamard matrix of order `n = 2^k*p` with `p` in {1, 12, 20, 28}: `H*H' = n*I`, entries ±1.
pub fn hadamard(n: &Matrix) -> Result<Matrix> {
    let err = || Error::new("hadamard: N must be 2^k*p, for p = 1, 12, 20 or 28");
    let x = match n.iter().next() {
        Some(&x) if n.len() == 1 && x >= 1.0 && x.fract() == 0.0 && x < 1e9 => x as u32,
        _ => return Err(err()),
    };
    if x < 28 || x >> x.trailing_zeros() != 7 {
        return matfun_extra::hadamard(x as i64).map_err(|_| err());
    }
    Ok(Matrix::from_shape_fn((x as usize, x as usize), |(i, j)| {
        let flips = ((i / 28) & (j / 28)).count_ones() + (HADAMARD_28[i % 28] >> (j % 28) & 1);
        if flips.is_multiple_of(2) { 1.0 } else { -1.0 }
    }))
}

// ---------------------------------------------------------------------------------------------
// Products and solvers
// ---------------------------------------------------------------------------------------------

/// Page-wise product `a(:,:,i) * b(:,:,i)`, restricted to the single page of 2-D arrays.
pub fn blkmm(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    let ((m, k), (l, n)) = (a.dim(), b.dim());
    if k != l {
        return fail(format!("blkmm: A and B dimensions don't match: ({m}x{k}) and ({l}x{n})"));
    }
    if a.is_real() && b.is_real() {
        return Ok(CMatrix::from_real(a.re.dot(&b.re)));
    }
    crate::complex::mul(a, b)
}

/// Scalar product `sum(conj(x) .* y, dim)`. Two vectors of equal length give a scalar whatever
/// their orientation; otherwise the sizes must match and `dim` defaults to the first
/// non-singleton dimension.
pub fn dot(x: &CMatrix, y: &CMatrix, dim: Option<&Matrix>) -> Result<CMatrix> {
    let dim = match dim.map(|d| d.iter().next().copied()) {
        None => None,
        Some(Some(d)) if d.fract() != 0.0 => return fail(format!("conversion of {d} to int value failed")),
        Some(Some(d)) if d >= 1.0 => Some(d as usize),
        Some(_) => return fail("dot: DIM must be a valid dimension"),
    };
    let ((m, n), (p, q)) = (x.dim(), y.dim());
    if dim.is_none() && (m == 1 || n == 1) && (p == 1 || q == 1) && m * n == p * q {
        let column = |m: &Matrix| crate::col(m.iter().copied().collect());
        let flat = |c: &CMatrix| CMatrix { re: column(&c.re), im: column(&c.im) };
        return dot(&flat(x), &flat(y), Some(&scalar(1.0)));
    }
    if (m, n) != (p, q) {
        return fail("dot: sizes of X and Y must match");
    }
    let dim = dim.unwrap_or(if m == 1 { 2 } else { 1 });
    let mut out = CMatrix::from_real(Matrix::zeros(match dim {
        1 => (1, n),
        2 => (m, 1),
        _ => (m, n),
    }));
    for i in 0..m {
        for j in 0..n {
            let (a, b, c, d) = (x.re[[i, j]], x.im[[i, j]], y.re[[i, j]], y.im[[i, j]]);
            let k = [if dim == 1 { 0 } else { i }, if dim == 2 { 0 } else { j }];
            out.re[k] += a * c + b * d;
            out.im[k] += a * d - b * c;
        }
    }
    Ok(out)
}

/// Lower (`upper = false`) or upper bandwidth of `a`, including nonzero imaginary parts.
pub fn bandwidth(a: &CMatrix, upper: bool) -> usize {
    let (l, u) = matrix_extra::bandwidth(&a.nonzero());
    if upper { u } else { l }
}

/// Options of [`linsolve_with`]: solve with `a'`, and use only the lower or upper triangle of `a`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LinsolveOptions {
    pub transposed: bool,
    pub lower: bool,
    pub upper: bool,
}

/// Solves `a*x = b` or `a'*x = b`; `lower` (which takes precedence) and `upper` restrict `a` to a
/// triangle. Returns `x` and the reciprocal condition number of the whole matrix `a`.
pub fn linsolve_with(a: &Matrix, b: &Matrix, opts: LinsolveOptions) -> Result<(Matrix, f64)> {
    let part = match opts {
        LinsolveOptions { lower: true, .. } => ops::transpose(&triu(&ops::transpose(a))),
        LinsolveOptions { upper: true, .. } => triu(a),
        _ => a.clone(),
    };
    let part = if opts.transposed { ops::transpose(&part) } else { part };
    Ok((matfun_extra::linsolve(&part, b)?, rcond_or_zero(a)))
}

/// Reciprocal condition number, 0 for non-square matrices.
fn rcond_or_zero(a: &Matrix) -> f64 {
    matfun_extra::rcond(a).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn close(a: &Matrix, b: &Matrix, tol: f64) {
        assert_eq!(a.dim(), b.dim(), "{a}\n{b}");
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol), "{a}\n{b}");
    }

    fn tall() -> Matrix {
        array![[1., 2., 3.], [4., 5., 6.], [7., 8., 10.], [2., 1., 1.]]
    }

    fn qr(a: &Matrix, economy: bool) -> (Matrix, Matrix) {
        let (q, r) = decomp::qr(&CMatrix::from_real(a.clone()), economy);
        (q.re, r.re)
    }

    fn check_qr((q, r): &(Matrix, Matrix), a: &Matrix) {
        close(&q.dot(r), a, 1e-12);
        close(&q.t().dot(q), &Matrix::eye(q.ncols()), 1e-13);
        close(&triu(r), r, 0.0);
    }

    #[test]
    fn cholesky_updates_reproduce_the_modified_matrix() {
        let a = array![[4., 1., 2.], [1., 5., 3.], [2., 3., 6.]];
        let r = decomp::chol(&CMatrix::from_real(a.clone())).unwrap().0.re;
        let x = array![[1.], [-1.], [0.5]];
        let gram = |r: &Matrix| r.t().dot(r);
        let (up, _) = cholupdate(&r, &x, false).unwrap();
        close(&gram(&up), &(&a + &x.dot(&x.t())), 1e-13);
        let (down, info) = cholupdate(&up, &x, true).unwrap();
        assert_eq!(info, 0);
        close(&down, &r, 1e-13);
        assert_eq!(cholupdate(&r, &array![[9.], [0.], [0.]], true).unwrap(), (r.clone(), 1));
        let (ins, _) = cholinsert(&r, 2, &array![[1.], [9.], [2.], [1.]]).unwrap();
        close(&gram(&choldelete(&ins, 2).unwrap()), &a, 1e-13);
        let moved = array![[6., 2., 3.], [2., 4., 1.], [3., 1., 5.]];
        close(&gram(&cholshift(&r, 3, 1).unwrap()), &moved, 1e-13);
    }

    #[test]
    fn qr_updates_reproduce_the_modified_matrix() {
        let a = tall();
        let (u, v) = (array![[1., 3.], [2., 1.], [0., 4.], [1., 1.]], array![[1., 1.], [-1., 0.], [2., 1.]]);
        let x = array![[3.], [1.], [4.], [1.]];
        for economy in [false, true] {
            let (q, r) = qr(&a, economy);
            check_qr(&qrupdate(&q, &r, &u, &v).unwrap(), &(&a + &u.dot(&v.t())));
            for j in 1..=4usize {
                let (q1, r1) = qrinsert(&q, &r, &scalar(j as f64), &x, false).unwrap();
                check_qr(&(q1.clone(), r1.clone()), &with_col(&a, j - 1, &[3., 1., 4., 1.]));
                check_qr(&qrdelete(&q1, &r1, &scalar(j as f64), false).unwrap(), &a);
            }
            // A vector in the range of an economized Q.
            let sum = a.dot(&array![[1.], [1.], [1.]]);
            check_qr(&qrinsert(&q, &r, &scalar(2.), &sum, false).unwrap(), &with_col(&a, 1, &[6., 15., 25., 4.]));
            let moved = with_col(&without_col(&a, 2), 0, &a.column(2).to_vec());
            check_qr(&qrshift(&q, &r, 3, 1).unwrap(), &moved);
        }
        let (q, r) = qr(&a, false);
        for j in 1..=5 {
            let (q1, r1) = qrinsert(&q, &r, &scalar(j as f64), &array![[1., 2., 3.]], true).unwrap();
            let (q2, r2) = qrdelete(&q1, &r1, &scalar(j as f64), true).unwrap();
            close(&q2.dot(&r2), &a, 1e-12);
        }
        let wide = a.t().to_owned();
        let (q, r) = qr(&wide, false);
        let moved = with_col(&without_col(&wide, 0), 3, &wide.column(0).to_vec());
        check_qr(&qrshift(&q, &r, 1, 4).unwrap(), &moved);
        check_qr(&qrdelete(&q, &r, &array![[3., 1.]], false).unwrap(), &without_col(&without_col(&wide, 2), 0));
    }

    #[test]
    fn lu_updates_reproduce_the_modified_matrix() {
        for a in [tall(), tall().t().to_owned(), leading(&tall(), 3, 3)] {
            let (l, u, p) = decomp::lu(&CMatrix::from_real(a.clone()));
            let (l, u, p) = (l.re, u.re, p.re);
            let (m, n) = a.dim();
            let x = Matrix::from_shape_fn((m, 2), |(i, j)| [1., -20., 3., 1., 0.5][i + j]);
            let y = Matrix::from_shape_fn((n, 2), |(i, j)| [1., 2., 0., 4., 1.][i + j]);
            let (l1, u1, p1) = luupdate_pivoted(&l, &u, &p, &x, &y).unwrap();
            close(&p1.t().dot(&l1).dot(&u1), &(&a + &x.dot(&y.t())), 1e-10);
            close(&triu(&l1), &leading(&Matrix::eye(m.max(n)), m, l1.ncols()), 1e-13);
            let (l2, u2) = luupdate(&l, &u, &x, &y).unwrap();
            close(&l2.dot(&u2), &(&l.dot(&u) + &x.dot(&y.t())), 1e-10);
        }
    }

    #[test]
    fn krylov_basis_and_hessenberg_triangular_form() {
        let a = array![[4., 1., 2., 0.], [1., 5., 3., 1.], [2., 3., 6., 2.], [0., 1., 2., 7.]];
        for pivot in [false, true] {
            let (u, h) = krylov(&a, &array![[1.], [2.], [3.], [4.]], 9, 1e-12, pivot);
            assert_eq!(u.ncols(), 4);
            close(&a.dot(&u), &u.dot(&h), 1e-12);
        }
        assert_eq!(krylov(&Matrix::eye(3), &array![[1.], [1.], [0.]], 3, 1e-12, false).0.ncols(), 1);
        let b = array![[2., 1., 0., 1.], [1., 3., 1., 2.], [5., 1., 1., 1.], [1., 1., 1., 9.]];
        let (aa, bb, q, z) = qzhess(&a, &b).unwrap();
        close(&q.dot(&a).dot(&z), &aa, 1e-12);
        close(&q.dot(&b).dot(&z), &bb, 1e-12);
        close(&triu(&bb), &bb, 0.0);
        assert_eq!((aa[[2, 0]], aa[[3, 0]], aa[[3, 1]]), (0., 0., 0.));
    }

    #[test]
    fn rsf2csf_reduces_every_kind_of_block() {
        // Standardized, general, lower triangular and real-eigenvalue blocks.
        for t in [array![[1., 2.], [-3., 1.]], array![[1., -2.], [3., 2.]], array![[1., 0.], [3., 2.]], array![[1., 2.], [2., 1.]]] {
            let (u, tc) = rsf2csf(&Matrix::eye(2), &t).unwrap();
            let back = crate::complex::mul(&crate::complex::mul(&u, &tc).unwrap(), &u.ctranspose()).unwrap();
            close(&back.re, &t, 1e-14);
            close(&back.im, &Matrix::zeros((2, 2)), 1e-14);
        }
    }

    #[test]
    fn hadamard_28_is_orthogonal() {
        for n in [28., 112.] {
            let h = hadamard(&scalar(n)).unwrap();
            close(&h.dot(&h.t()), &(Matrix::eye(n as usize) * n), 0.0);
        }
        assert!(hadamard(&scalar(14.)).is_err());
    }

    #[test]
    fn vectorization_matrices() {
        let a = array![[1., 2., 3.], [4., 5., 6.]];
        let vec = |a: &Matrix| crate::col(a.t().iter().copied().collect());
        assert_eq!(commutation_matrix(2, 3).dot(&vec(&a)), vec(&a.t().to_owned()));
        let s = array![[1., 2., 3.], [2., 4., 5.], [3., 5., 6.]];
        assert_eq!(duplication_matrix(3).dot(&crate::col(vec![1., 2., 3., 4., 5., 6.])), vec(&s));
    }
}
