//! Dense complex linear algebra: LU, QR, Cholesky, eigen decomposition (via the complex Schur form),
//! SVD and the functions derived from them (`rank`, `pinv`, `null`, `orth`, `expm`, matrix powers).
//!
//! All algorithms work on complex matrices; real inputs simply have zero imaginary parts, which stay
//! exactly zero for everything except `eig` of non-symmetric matrices (cleaned up explicitly).

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result};
use std::ops::{Add, Index, IndexMut, Mul, Neg, Sub};

const EPS: f64 = f64::EPSILON;

#[derive(Clone, Copy, Debug, PartialEq)]
struct C {
    re: f64,
    im: f64,
}

const ZERO: C = C { re: 0.0, im: 0.0 };
const ONE: C = C { re: 1.0, im: 0.0 };

impl C {
    fn new(re: f64, im: f64) -> C {
        C { re, im }
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    fn conj(self) -> C {
        C::new(self.re, -self.im)
    }
    fn scale(self, k: f64) -> C {
        C::new(self.re * k, self.im * k)
    }
    /// Unit-modulus factor of the number (1 for zero).
    fn phase(self) -> C {
        let a = self.abs();
        if a == 0.0 { ONE } else { self.scale(1.0 / a) }
    }
    fn sqrt(self) -> C {
        let r = self.abs();
        let re = ((r + self.re) / 2.0).sqrt();
        let im = ((r - self.re) / 2.0).max(0.0).sqrt();
        C::new(re, if self.im < 0.0 { -im } else { im })
    }
    fn div(self, o: C) -> C {
        let d = o.norm_sqr();
        C::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

impl Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Neg for C {
    type Output = C;
    fn neg(self) -> C {
        C::new(-self.re, -self.im)
    }
}

#[derive(Clone, Debug)]
struct Mat {
    r: usize,
    c: usize,
    d: Vec<C>,
}

impl Index<(usize, usize)> for Mat {
    type Output = C;
    fn index(&self, (i, j): (usize, usize)) -> &C {
        &self.d[i * self.c + j]
    }
}
impl IndexMut<(usize, usize)> for Mat {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut C {
        &mut self.d[i * self.c + j]
    }
}

impl Mat {
    fn zeros(r: usize, c: usize) -> Mat {
        Mat {
            r,
            c,
            d: vec![ZERO; r * c],
        }
    }
    fn eye(n: usize) -> Mat {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = ONE;
        }
        m
    }
    fn from_cm(a: &CMatrix) -> Mat {
        let (r, c) = a.dim();
        let mut m = Mat::zeros(r, c);
        for i in 0..r {
            for j in 0..c {
                m[(i, j)] = C::new(a.re[[i, j]], a.im[[i, j]]);
            }
        }
        m
    }
    fn to_cm(&self) -> CMatrix {
        CMatrix {
            re: Matrix::from_shape_fn((self.r, self.c), |(i, j)| self[(i, j)].re),
            im: Matrix::from_shape_fn((self.r, self.c), |(i, j)| self[(i, j)].im),
        }
    }
    fn from_cols(cols: &[Vec<C>], rows: usize) -> Mat {
        let mut m = Mat::zeros(rows, cols.len());
        for (j, col) in cols.iter().enumerate() {
            for (i, &z) in col.iter().enumerate() {
                m[(i, j)] = z;
            }
        }
        m
    }
    fn col(&self, j: usize) -> Vec<C> {
        (0..self.r).map(|i| self[(i, j)]).collect()
    }
    fn h(&self) -> Mat {
        let mut t = Mat::zeros(self.c, self.r);
        for i in 0..self.r {
            for j in 0..self.c {
                t[(j, i)] = self[(i, j)].conj();
            }
        }
        t
    }
    fn mul(&self, o: &Mat) -> Mat {
        let mut p = Mat::zeros(self.r, o.c);
        for i in 0..self.r {
            for k in 0..self.c {
                let a = self[(i, k)];
                if a == ZERO {
                    continue;
                }
                for j in 0..o.c {
                    p[(i, j)] = p[(i, j)] + a * o[(k, j)];
                }
            }
        }
        p
    }
    fn max_abs(&self) -> f64 {
        self.d.iter().map(|z| z.abs()).fold(0.0, f64::max)
    }
    fn norm1(&self) -> f64 {
        (0..self.c)
            .map(|j| (0..self.r).map(|i| self[(i, j)].abs()).sum::<f64>())
            .fold(0.0, f64::max)
    }
    fn is_real(&self) -> bool {
        self.d.iter().all(|z| z.im == 0.0)
    }
    fn square(&self, what: &str) -> Result<usize> {
        if self.r != self.c {
            return Err(Error::new(format!(
                "{what}: argument must be a square matrix"
            )));
        }
        Ok(self.r)
    }
}

/// Applies `I - 2vv^H` from the left to the rows `row0..` of `m`, for the given columns.
fn reflect_left(m: &mut Mat, row0: usize, v: &[C], cols: std::ops::Range<usize>) {
    for j in cols {
        let mut s = ZERO;
        for (l, &vl) in v.iter().enumerate() {
            s = s + vl.conj() * m[(row0 + l, j)];
        }
        for (l, &vl) in v.iter().enumerate() {
            m[(row0 + l, j)] = m[(row0 + l, j)] - (vl * s).scale(2.0);
        }
    }
}

/// Applies `I - 2vv^H` from the right to the columns `col0..` of `m`.
fn reflect_right(m: &mut Mat, col0: usize, v: &[C]) {
    for i in 0..m.r {
        let mut s = ZERO;
        for (l, &vl) in v.iter().enumerate() {
            s = s + m[(i, col0 + l)] * vl;
        }
        for (l, &vl) in v.iter().enumerate() {
            m[(i, col0 + l)] = m[(i, col0 + l)] - (s * vl.conj()).scale(2.0);
        }
    }
}

/// Householder vector mapping `x` to a multiple of the first unit vector, or `None` when `x[1..]` is zero.
fn householder(x: &[C]) -> Option<Vec<C>> {
    let tail: f64 = x[1..].iter().map(|z| z.norm_sqr()).sum();
    if tail == 0.0 {
        return None;
    }
    let nrm = (x[0].norm_sqr() + tail).sqrt();
    let alpha = x[0].phase().scale(-nrm);
    let mut v = x.to_vec();
    v[0] = v[0] - alpha;
    let vn = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    for z in &mut v {
        *z = z.scale(1.0 / vn);
    }
    Some(v)
}

/// Packed LU with partial pivoting: unit-lower `L` below the diagonal, `U` on and above it.
fn lu_factor(a: &Mat) -> (Mat, Vec<usize>, f64) {
    let (m, n) = (a.r, a.c);
    let mut w = a.clone();
    let mut perm: Vec<usize> = (0..m).collect();
    let mut sign = 1.0;
    for k in 0..m.min(n) {
        let p = (k..m)
            .max_by(|&i, &j| {
                w[(i, k)]
                    .abs()
                    .total_cmp(&w[(j, k)].abs())
                    .then_with(|| j.cmp(&i))
            })
            .unwrap();
        if w[(p, k)].abs() == 0.0 {
            continue;
        }
        if p != k {
            for j in 0..n {
                let t = w[(p, j)];
                w[(p, j)] = w[(k, j)];
                w[(k, j)] = t;
            }
            perm.swap(p, k);
            sign = -sign;
        }
        for i in k + 1..m {
            let f = w[(i, k)].div(w[(k, k)]);
            w[(i, k)] = f;
            for j in k + 1..n {
                let v = w[(k, j)];
                w[(i, j)] = w[(i, j)] - f * v;
            }
        }
    }
    (w, perm, sign)
}

fn solve_sq(a: &Mat, b: &Mat) -> Result<Mat> {
    let n = a.r;
    if a.r != a.c || b.r != n {
        return Err(Error::new(format!(
            "operator \\: nonconformant arguments (op1 is {}x{}, op2 is {}x{})",
            a.r, a.c, b.r, b.c
        )));
    }
    let (w, perm, _) = lu_factor(a);
    let scale = a.max_abs();
    if (0..n).any(|k| w[(k, k)].abs() <= 1e-14 * scale) {
        return Err(Error::new("matrix singular to machine precision"));
    }
    let mut x = Mat::zeros(n, b.c);
    for j in 0..b.c {
        for i in 0..n {
            let mut s = b[(perm[i], j)];
            for k in 0..i {
                s = s - w[(i, k)] * x[(k, j)];
            }
            x[(i, j)] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[(i, j)];
            for k in i + 1..n {
                s = s - w[(i, k)] * x[(k, j)];
            }
            x[(i, j)] = s.div(w[(i, i)]);
        }
    }
    Ok(x)
}

/// QR by Householder reflections: `a = q * r` with square unitary `q` (`m x m`) and `r` (`m x n`).
fn qr_full(a: &Mat) -> (Mat, Mat) {
    let (m, n) = (a.r, a.c);
    let mut r = a.clone();
    let mut q = Mat::eye(m);
    for k in 0..n.min(m.saturating_sub(1)) {
        let x: Vec<C> = (k..m).map(|i| r[(i, k)]).collect();
        let Some(v) = householder(&x) else { continue };
        reflect_left(&mut r, k, &v, k..n);
        reflect_right(&mut q, k, &v);
        for i in k + 1..m {
            r[(i, k)] = ZERO;
        }
    }
    (q, r)
}

/// Reduces to upper Hessenberg form: `a = q * h * q^H`.
fn hessenberg(a: &Mat) -> (Mat, Mat) {
    let n = a.r;
    let mut h = a.clone();
    let mut q = Mat::eye(n);
    for k in 0..n.saturating_sub(2) {
        let x: Vec<C> = (k + 1..n).map(|i| h[(i, k)]).collect();
        let Some(v) = householder(&x) else { continue };
        reflect_left(&mut h, k + 1, &v, 0..n);
        reflect_right(&mut h, k + 1, &v);
        reflect_right(&mut q, k + 1, &v);
        for i in k + 2..n {
            h[(i, k)] = ZERO;
        }
    }
    (h, q)
}

/// Givens rotation `[[c, s], [-conj(s), c]]` that maps `(x, y)` to `(r, 0)`.
fn givens(x: C, y: C) -> (f64, C) {
    let r = (x.norm_sqr() + y.norm_sqr()).sqrt();
    if r == 0.0 {
        return (1.0, ZERO);
    }
    (x.abs() / r, (x.phase() * y.conj()).scale(1.0 / r))
}

/// Complex Schur decomposition `a = q * t * q^H` with upper-triangular `t`.
fn schur(a: &Mat) -> Result<(Mat, Mat)> {
    let n = a.r;
    let (mut h, mut q) = hessenberg(a);
    if n == 0 {
        return Ok((h, q));
    }
    let anorm = h.max_abs().max(f64::MIN_POSITIVE);
    let (mut hi, mut iter) = (n - 1, 0);
    while hi > 0 {
        let mut l = hi;
        while l > 0 {
            let s = h[(l - 1, l - 1)].abs() + h[(l, l)].abs();
            let s = if s == 0.0 { anorm } else { s };
            if h[(l, l - 1)].abs() <= EPS * s {
                h[(l, l - 1)] = ZERO;
                break;
            }
            l -= 1;
        }
        if l == hi {
            hi -= 1;
            iter = 0;
            continue;
        }
        iter += 1;
        if iter > 300 {
            return Err(Error::new("eig: failed to converge"));
        }
        let (a0, b0, c0, d0) = (
            h[(hi - 1, hi - 1)],
            h[(hi - 1, hi)],
            h[(hi, hi - 1)],
            h[(hi, hi)],
        );
        let mu = if iter % 10 == 0 {
            d0 + C::new(c0.abs(), 0.0)
        } else {
            let half = (a0 - d0).scale(0.5);
            let disc = (half * half + b0 * c0).sqrt();
            let t = (a0 + d0).scale(0.5);
            let (m1, m2) = (t + disc, t - disc);
            if (m1 - d0).abs() < (m2 - d0).abs() {
                m1
            } else {
                m2
            }
        };
        for k in l..=hi {
            h[(k, k)] = h[(k, k)] - mu;
        }
        let mut rots = Vec::with_capacity(hi - l);
        for k in l..hi {
            let (c, s) = givens(h[(k, k)], h[(k + 1, k)]);
            for j in k..n {
                let (p, r) = (h[(k, j)], h[(k + 1, j)]);
                h[(k, j)] = p.scale(c) + s * r;
                h[(k + 1, j)] = r.scale(c) - s.conj() * p;
            }
            h[(k + 1, k)] = ZERO;
            rots.push((c, s));
        }
        for (idx, &(c, s)) in rots.iter().enumerate() {
            let k = l + idx;
            for i in 0..=(k + 1).min(hi) {
                let (p, r) = (h[(i, k)], h[(i, k + 1)]);
                h[(i, k)] = p.scale(c) + r * s.conj();
                h[(i, k + 1)] = r.scale(c) - p * s;
            }
            for i in 0..n {
                let (p, r) = (q[(i, k)], q[(i, k + 1)]);
                q[(i, k)] = p.scale(c) + r * s.conj();
                q[(i, k + 1)] = r.scale(c) - p * s;
            }
        }
        for k in l..=hi {
            h[(k, k)] = h[(k, k)] + mu;
        }
    }
    for i in 1..n {
        for j in 0..i {
            h[(i, j)] = ZERO;
        }
    }
    Ok((h, q))
}

fn is_hermitian(a: &Mat) -> bool {
    let tol = 4.0 * EPS * a.max_abs();
    (0..a.r).all(|i| (0..=i).all(|j| (a[(i, j)] - a[(j, i)].conj()).abs() <= tol))
}

/// Eigenvalues (sorted ascending by real part, conjugate pairs with positive imaginary part first)
/// and, optionally, unit-norm eigenvectors as columns.
fn eig_mat(a: &Mat, vectors: bool) -> Result<(Vec<C>, Mat)> {
    let n = a.square("eig")?;
    if a.d.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(Error::new("eig: matrix contains Inf or NaN values"));
    }
    let scale = a.max_abs().max(1.0);
    let herm = is_hermitian(a);
    let real_input = a.is_real();
    let sym = if herm {
        let mut s = a.clone();
        for i in 0..n {
            for j in 0..n {
                s[(i, j)] = (a[(i, j)] + a[(j, i)].conj()).scale(0.5);
            }
        }
        s
    } else {
        a.clone()
    };
    let (t, q) = schur(&sym)?;
    let mut vals: Vec<C> = (0..n).map(|i| t[(i, i)]).collect();
    let mut vecs = Mat::zeros(n, if vectors { n } else { 0 });
    if vectors {
        let smin = (EPS * t.max_abs()).max(f64::MIN_POSITIVE);
        for k in 0..n {
            let mut y = vec![ZERO; n];
            if herm {
                y[k] = ONE;
            } else {
                y[k] = ONE;
                for i in (0..k).rev() {
                    let mut s = ZERO;
                    for j in i + 1..=k {
                        s = s + t[(i, j)] * y[j];
                    }
                    let mut den = t[(i, i)] - t[(k, k)];
                    if den.abs() < smin {
                        den = C::new(smin, 0.0);
                    }
                    y[i] = (-s).div(den);
                }
            }
            let mut v = vec![ZERO; n];
            for (i, vi) in v.iter_mut().enumerate() {
                for (j, &yj) in y.iter().enumerate().take(k + 1) {
                    *vi = *vi + q[(i, j)] * yj;
                }
            }
            let nrm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            let big = v.iter().copied().fold(ZERO, |b, z| {
                if z.abs() > b.abs() * (1.0 + 1e-12) {
                    z
                } else {
                    b
                }
            });
            // Rotate the phase so the dominant component is real (non-Hermitian case only).
            let rot = if herm { ONE } else { big.phase().conj() };
            for (i, z) in v.iter().enumerate() {
                vecs[(i, k)] = (*z * rot).scale(1.0 / nrm);
            }
        }
    }
    for (k, z) in vals.iter_mut().enumerate() {
        if herm || (real_input && z.im.abs() <= 1e-12 * scale) {
            z.im = 0.0;
            if vectors {
                for i in 0..n {
                    if herm && !real_input {
                        continue;
                    }
                    if vecs[(i, k)].im.abs() <= 1e-10 {
                        vecs[(i, k)].im = 0.0;
                    }
                }
            }
        }
    }
    // Sort by real part; entries whose real parts agree to rounding form a group ordered by -imag.
    let snap = 10.0 * EPS * a.max_abs();
    for z in &mut vals {
        if z.re.abs() <= snap {
            z.re = 0.0;
        }
        if z.im.abs() <= snap {
            z.im = 0.0;
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| vals[i].re.total_cmp(&vals[j].re));
    let tol = 1e-10 * scale;
    let mut s = 0;
    while s < n {
        let mut e = s + 1;
        while e < n && (vals[idx[e]].re - vals[idx[s]].re).abs() <= tol {
            e += 1;
        }
        idx[s..e].sort_by(|&i, &j| vals[j].im.total_cmp(&vals[i].im));
        s = e;
    }
    let sorted: Vec<C> = idx.iter().map(|&i| vals[i]).collect();
    let mut out = Mat::zeros(n, vecs.c);
    for (new, &old) in idx.iter().enumerate().filter(|_| vectors) {
        for i in 0..out.r {
            out[(i, new)] = vecs[(i, old)];
        }
    }
    Ok((sorted, out))
}

/// Extends an orthonormal set of columns of length `m` to a full orthonormal basis.
fn complete_basis(mut cols: Vec<Vec<C>>, m: usize) -> Vec<Vec<C>> {
    while cols.len() < m {
        let mut best: Option<(f64, Vec<C>)> = None;
        for e in 0..m {
            let mut v = vec![ZERO; m];
            v[e] = ONE;
            for _ in 0..2 {
                for c in &cols {
                    let mut dot = ZERO;
                    for i in 0..m {
                        dot = dot + c[i].conj() * v[i];
                    }
                    for i in 0..m {
                        v[i] = v[i] - c[i] * dot;
                    }
                }
            }
            let nrm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            if best.as_ref().is_none_or(|b| nrm > b.0) {
                best = Some((nrm, v));
            }
        }
        let (nrm, v) = best.unwrap();
        cols.push(v.into_iter().map(|z| z.scale(1.0 / nrm)).collect());
    }
    cols
}

/// Full SVD `a = u * diag(s) * v^H` with square unitary `u` (`m x m`), `v` (`n x n`), `s` descending.
fn svd_full(a: &Mat) -> Result<(Mat, Vec<f64>, Mat)> {
    if a.r < a.c {
        let (u, s, v) = svd_full(&a.h())?;
        return Ok((v, s, u));
    }
    let (m, n) = (a.r, a.c);
    if a.d.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(Error::new("svd: matrix contains Inf or NaN values"));
    }
    let mut u = a.clone();
    let mut v = Mat::eye(n);
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, ZERO);
                for i in 0..m {
                    alpha += u[(i, p)].norm_sqr();
                    beta += u[(i, q)].norm_sqr();
                    gamma = gamma + u[(i, p)].conj() * u[(i, q)];
                }
                let g = gamma.abs();
                if g == 0.0 || g <= EPS * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let ec = gamma.phase().conj();
                let zeta = (beta - alpha) / (2.0 * g);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for w in [&mut u, &mut v] {
                    for i in 0..w.r {
                        let (x, y) = (w[(i, p)], w[(i, q)] * ec);
                        w[(i, p)] = x.scale(c) - y.scale(s);
                        w[(i, q)] = x.scale(s) + y.scale(c);
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<f64> = (0..n)
        .map(|j| (0..m).map(|i| u[(i, j)].norm_sqr()).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
    let smax = order.first().map_or(0.0, |&i| norms[i]);
    let tol = m as f64 * smax * EPS;
    let mut ucols = vec![];
    let mut vcols = vec![];
    let mut s = vec![];
    for &j in &order {
        vcols.push(v.col(j));
        if norms[j] > tol {
            ucols.push(
                u.col(j)
                    .into_iter()
                    .map(|z| z.scale(1.0 / norms[j]))
                    .collect(),
            );
            s.push(norms[j]);
        } else {
            s.push(0.0);
        }
    }
    let ucols = complete_basis(ucols, m);
    Ok((Mat::from_cols(&ucols, m), s, Mat::from_cols(&vcols, n)))
}

fn rank_tol(s: &[f64], r: usize, c: usize) -> f64 {
    r.max(c) as f64 * s.first().copied().unwrap_or(0.0) * EPS
}

fn real_col(v: &[f64]) -> Matrix {
    Matrix::from_shape_fn((v.len(), 1), |(i, _)| v[i])
}

fn diag_of(vals: &[C], r: usize, c: usize) -> Mat {
    let mut d = Mat::zeros(r, c);
    for (i, &z) in vals.iter().enumerate().take(r.min(c)) {
        d[(i, i)] = z;
    }
    d
}

fn empty_check(a: &CMatrix, what: &str) -> Result<()> {
    if a.re.is_empty() {
        return Err(Error::new(format!("{what}: argument must not be empty")));
    }
    Ok(())
}

/// Determinant of a square complex matrix.
pub fn det(a: &CMatrix) -> Result<CMatrix> {
    let a = Mat::from_cm(a);
    let n = a.square("det")?;
    let (w, _, sign) = lu_factor(&a);
    let d = (0..n).fold(C::new(sign, 0.0), |d, k| d * w[(k, k)]);
    Ok(CMatrix::scalar(d.re, d.im))
}

/// Solves `a * x = b`; non-square systems are solved in the least-squares sense via the pseudo-inverse.
pub fn solve(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    let (am, bm) = (Mat::from_cm(a), Mat::from_cm(b));
    if am.r == am.c {
        return Ok(solve_sq(&am, &bm)?.to_cm());
    }
    if am.r != bm.r {
        return Err(Error::new(format!(
            "operator \\: nonconformant arguments (op1 is {}x{}, op2 is {}x{})",
            am.r, am.c, bm.r, bm.c
        )));
    }
    Ok(least_squares_qr(&am, &bm)
        .map_or_else(|| pinv_mat(&am, None).map(|p| p.mul(&bm)), Ok)?
        .to_cm())
}

/// Least-squares (`m > n`) or minimum-norm (`m < n`) solution of a full-rank non-square system via
/// Householder QR, which keeps exactly solvable systems exact; `None` when `a` is rank deficient.
fn least_squares_qr(a: &Mat, b: &Mat) -> Option<Mat> {
    let k = a.r.min(a.c);
    let s = svd_full(a).ok()?.1;
    if k == 0 || s.iter().filter(|&&x| x > rank_tol(&s, a.r, a.c)).count() < k {
        return None;
    }
    let (q, r) = qr_full(&if a.r > a.c { a.clone() } else { a.h() });
    // One step of iterative refinement removes most of the rounding left by the factorization.
    let x = qr_solve(a, &q, &r, b);
    let ax = a.mul(&x);
    let mut res = Mat::zeros(b.r, b.c);
    for (i, z) in res.d.iter_mut().enumerate() {
        *z = b.d[i] - ax.d[i];
    }
    let dx = qr_solve(a, &q, &r, &res);
    let mut out = x;
    for (i, z) in out.d.iter_mut().enumerate() {
        *z = *z + dx.d[i];
    }
    Some(out)
}

/// Solves with the QR factors of `a` (`m > n`) or of `a^H` (`m < n`) from [`least_squares_qr`].
fn qr_solve(a: &Mat, q: &Mat, r: &Mat, b: &Mat) -> Mat {
    let k = a.r.min(a.c);
    if a.r > a.c {
        // a = q r, so x = r[..k, ..k] \ (q^H b)[..k].
        let qb = q.h().mul(b);
        let mut x = Mat::zeros(k, b.c);
        for j in 0..b.c {
            for i in (0..k).rev() {
                let mut s = qb[(i, j)];
                for l in i + 1..k {
                    s = s - r[(i, l)] * x[(l, j)];
                }
                x[(i, j)] = s.div(r[(i, i)]);
            }
        }
        return x;
    }
    // a^H = q r, so the minimum-norm solution is q[.., ..k] * (r[..k, ..k]^H \ b).
    let mut y = Mat::zeros(k, b.c);
    for j in 0..b.c {
        for i in 0..k {
            let mut s = b[(i, j)];
            for l in 0..i {
                s = s - r[(l, i)].conj() * y[(l, j)];
            }
            y[(i, j)] = s.div(r[(i, i)].conj());
        }
    }
    let mut x = Mat::zeros(a.c, b.c);
    for i in 0..a.c {
        for j in 0..b.c {
            for l in 0..k {
                x[(i, j)] = x[(i, j)] + q[(i, l)] * y[(l, j)];
            }
        }
    }
    x
}

/// Matrix inverse.
pub fn inv(a: &CMatrix) -> Result<CMatrix> {
    let a = Mat::from_cm(a);
    let n = a.square("inverse")?;
    Ok(solve_sq(&a, &Mat::eye(n))?.to_cm())
}

/// `a / b` for matrices, i.e. `(b' \ a')'`.
pub fn rdivide(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    Ok(solve(&b.ctranspose(), &a.ctranspose())?.ctranspose())
}

/// Packed LU: `L + U - I` for square input (Octave's single-output `lu`).
pub fn lu_packed(a: &CMatrix) -> CMatrix {
    lu_factor(&Mat::from_cm(a)).0.to_cm()
}

/// `P * a = L * U` with unit-lower `L`, upper `U` and permutation matrix `P`.
pub fn lu(a: &CMatrix) -> (CMatrix, CMatrix, CMatrix) {
    let a = Mat::from_cm(a);
    let (m, n) = (a.r, a.c);
    let k = m.min(n);
    let (w, perm, _) = lu_factor(&a);
    let mut l = Mat::zeros(m, k);
    let mut u = Mat::zeros(k, n);
    for i in 0..m {
        for j in 0..k {
            l[(i, j)] = if i == j {
                ONE
            } else if i > j {
                w[(i, j)]
            } else {
                ZERO
            };
        }
    }
    for i in 0..k {
        for j in i..n {
            u[(i, j)] = w[(i, j)];
        }
    }
    let mut p = Mat::zeros(m, m);
    for (i, &src) in perm.iter().enumerate() {
        p[(i, src)] = ONE;
    }
    (l.to_cm(), u.to_cm(), p.to_cm())
}

/// QR factorisation; `economy` returns `q` as `m x min(m, n)` and `r` as `min(m, n) x n`.
pub fn qr(a: &CMatrix, economy: bool) -> (CMatrix, CMatrix) {
    let a = Mat::from_cm(a);
    let (q, r) = qr_full(&a);
    if !economy || a.r <= a.c {
        return (q.to_cm(), r.to_cm());
    }
    let k = a.c;
    let mut qe = Mat::zeros(a.r, k);
    let mut re = Mat::zeros(k, k);
    for i in 0..a.r {
        for j in 0..k {
            qe[(i, j)] = q[(i, j)];
        }
    }
    for i in 0..k {
        for j in 0..k {
            re[(i, j)] = r[(i, j)];
        }
    }
    (qe.to_cm(), re.to_cm())
}

/// Upper-triangular `r` with `r' * r = a`, and `0`. When `a` is not positive definite, `r` covers only
/// the leading block that could be factored and the second value is the 1-based failing index.
pub fn chol(a: &CMatrix) -> Result<(CMatrix, usize)> {
    let a = Mat::from_cm(a);
    let n = a.square("chol")?;
    let mut r = Mat::zeros(n, n);
    for j in 0..n {
        let mut s = a[(j, j)].re;
        for k in 0..j {
            s -= r[(k, j)].norm_sqr();
        }
        if s <= 0.0 || a[(j, j)].im.abs() > 1e-12 * a.max_abs() {
            let mut part = Mat::zeros(j, j);
            for p in 0..j {
                for q in 0..j {
                    part[(p, q)] = r[(p, q)];
                }
            }
            return Ok((part.to_cm(), j + 1));
        }
        let d = s.sqrt();
        r[(j, j)] = C::new(d, 0.0);
        for i in j + 1..n {
            let mut s = a[(j, i)];
            for k in 0..j {
                s = s - r[(k, j)].conj() * r[(k, i)];
            }
            r[(j, i)] = s.scale(1.0 / d);
        }
    }
    Ok((r.to_cm(), 0))
}

/// Eigenvalues as a column vector.
pub fn eigenvalues(a: &CMatrix) -> Result<CMatrix> {
    let (vals, _) = eig_mat(&Mat::from_cm(a), false)?;
    Ok(diag_of_col(&vals))
}

fn diag_of_col(vals: &[C]) -> CMatrix {
    let mut m = Mat::zeros(vals.len(), 1);
    for (i, &z) in vals.iter().enumerate() {
        m[(i, 0)] = z;
    }
    m.to_cm()
}

/// Eigenvectors (columns) and the diagonal matrix of eigenvalues: `a * v = v * d`.
pub fn eig(a: &CMatrix) -> Result<(CMatrix, CMatrix)> {
    let (vals, vecs) = eig_mat(&Mat::from_cm(a), true)?;
    Ok((vecs.to_cm(), diag_of(&vals, vals.len(), vals.len()).to_cm()))
}

/// Singular values in descending order as a column vector.
pub fn singular_values(a: &CMatrix) -> Result<Matrix> {
    empty_check(a, "svd")?;
    let (_, s, _) = svd_full(&Mat::from_cm(a))?;
    Ok(real_col(&s))
}

/// `a = u * s * v'`; with `economy` the factors are trimmed to `min(m, n)` columns.
pub fn svd(a: &CMatrix, economy: bool) -> Result<(CMatrix, CMatrix, CMatrix)> {
    empty_check(a, "svd")?;
    let am = Mat::from_cm(a);
    let (m, n) = (am.r, am.c);
    let (u, s, v) = svd_full(&am)?;
    let k = m.min(n);
    let sv: Vec<C> = s.iter().map(|&x| C::new(x, 0.0)).collect();
    if economy {
        let trim = |x: &Mat, rows: usize| {
            let mut t = Mat::zeros(rows, k);
            for i in 0..rows {
                for j in 0..k {
                    t[(i, j)] = x[(i, j)];
                }
            }
            t
        };
        return Ok((
            trim(&u, m).to_cm(),
            diag_of(&sv, k, k).to_cm(),
            trim(&v, n).to_cm(),
        ));
    }
    Ok((u.to_cm(), diag_of(&sv, m, n).to_cm(), v.to_cm()))
}

/// Numerical rank; `tol` defaults to `max(m, n) * sigma_max * eps`.
pub fn rank(a: &CMatrix, tol: Option<f64>) -> Result<usize> {
    if a.re.is_empty() {
        return Ok(0);
    }
    let am = Mat::from_cm(a);
    let (_, s, _) = svd_full(&am)?;
    let tol = tol.unwrap_or_else(|| rank_tol(&s, am.r, am.c));
    Ok(s.iter().filter(|&&x| x > tol).count())
}

/// The `p` argument of [`norm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormType {
    P(f64),
    Fro,
}

/// Octave's `norm(a, p)`. Vectors support any `p` (`Inf`/`-Inf` give the largest/smallest
/// magnitude and `0` counts non-zeros); matrices support `p = 1` (largest column sum), `2` (largest
/// singular value), `Inf` (largest row sum) and the Frobenius norm. Empty input gives 0.
pub fn norm(a: &CMatrix, p: NormType) -> Result<f64> {
    let m = a.abs();
    if m.is_empty() {
        return Ok(0.0);
    }
    if m.iter().any(|x| x.is_nan()) {
        return Ok(f64::NAN);
    }
    let fro = || m.iter().map(|x| x * x).sum::<f64>().sqrt();
    let largest = |it: &mut dyn Iterator<Item = f64>| it.fold(0.0, f64::max);
    if m.nrows() == 1 || m.ncols() == 1 {
        let p = match p {
            NormType::Fro => return Ok(fro()),
            NormType::P(p) => p,
        };
        return Ok(if p == 2.0 {
            fro()
        } else if p == f64::INFINITY {
            largest(&mut m.iter().copied())
        } else if p == f64::NEG_INFINITY {
            m.iter().copied().fold(f64::INFINITY, f64::min)
        } else if p == 0.0 {
            m.iter().filter(|&&x| x != 0.0).count() as f64
        } else {
            m.iter().map(|x| x.powf(p)).sum::<f64>().powf(1.0 / p)
        });
    }
    match p {
        NormType::Fro => Ok(fro()),
        NormType::P(p) if p == 1.0 => Ok(largest(&mut m.columns().into_iter().map(|c| c.sum()))),
        NormType::P(p) if p == 2.0 => Ok(singular_values(a)?[[0, 0]]),
        NormType::P(p) if p == f64::INFINITY => {
            Ok(largest(&mut m.rows().into_iter().map(|r| r.sum())))
        }
        NormType::P(_) => Err(Error::new(
            "norm: only p = 1, 2, Inf and 'fro' are supported for matrices",
        )),
    }
}
/// 2-norm condition number (infinite for singular matrices).
pub fn cond(a: &CMatrix) -> Result<f64> {
    let s = singular_values(a)?;
    let (max, min) = (s[[0, 0]], s[[s.nrows() - 1, 0]]);
    Ok(if min == 0.0 { f64::INFINITY } else { max / min })
}

fn pinv_mat(a: &Mat, tol: Option<f64>) -> Result<Mat> {
    let (u, s, v) = svd_full(a)?;
    let tol = tol.unwrap_or_else(|| rank_tol(&s, a.r, a.c));
    let mut p = Mat::zeros(a.c, a.r);
    for (k, &sk) in s.iter().enumerate() {
        if sk <= tol {
            continue;
        }
        for i in 0..a.c {
            let vi = v[(i, k)].scale(1.0 / sk);
            for j in 0..a.r {
                p[(i, j)] = p[(i, j)] + vi * u[(j, k)].conj();
            }
        }
    }
    Ok(p)
}

/// Moore-Penrose pseudo-inverse.
pub fn pinv(a: &CMatrix, tol: Option<f64>) -> Result<CMatrix> {
    let am = Mat::from_cm(a);
    if am.d.is_empty() {
        return Ok(Mat::zeros(am.c, am.r).to_cm());
    }
    Ok(pinv_mat(&am, tol)?.to_cm())
}

fn basis(a: &CMatrix, null_space: bool) -> Result<CMatrix> {
    let am = Mat::from_cm(a);
    if am.d.is_empty() {
        return Ok(Mat::zeros(if null_space { am.c } else { am.r }, 0).to_cm());
    }
    let (u, s, v) = svd_full(&am)?;
    let tol = rank_tol(&s, am.r, am.c);
    let r = s.iter().filter(|&&x| x > tol).count();
    let (src, range) = if null_space {
        (&v, r..am.c)
    } else {
        (&u, 0..r)
    };
    let cols: Vec<Vec<C>> = range.map(|j| src.col(j)).collect();
    Ok(Mat::from_cols(&cols, src.r).to_cm())
}

/// Orthonormal basis of the null space.
pub fn null(a: &CMatrix) -> Result<CMatrix> {
    basis(a, true)
}

/// Orthonormal basis of the range.
pub fn orth(a: &CMatrix) -> Result<CMatrix> {
    basis(a, false)
}

/// Matrix exponential by scaling and squaring with a diagonal Pade approximant.
pub fn expm(a: &CMatrix) -> Result<CMatrix> {
    let a = Mat::from_cm(a);
    let n = a.square("expm")?;
    if a.d.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(Error::new("expm: matrix contains Inf or NaN values"));
    }
    let norm = a.norm1();
    let s = if norm > 0.5 {
        (norm / 0.5).log2().ceil() as i32
    } else {
        0
    };
    let mut sa = a.clone();
    let f = 0.5f64.powi(s);
    for z in &mut sa.d {
        *z = z.scale(f);
    }
    const Q: usize = 8;
    let mut c = 1.0;
    let mut x = sa.clone();
    let mut num = Mat::eye(n);
    let mut den = Mat::eye(n);
    c *= 0.5;
    for (nz, (xz, dz)) in num.d.iter_mut().zip(x.d.iter().zip(den.d.iter_mut())) {
        *nz = *nz + xz.scale(c);
        *dz = *dz - xz.scale(c);
    }
    for k in 2..=Q {
        c = c * (Q - k + 1) as f64 / (k * (2 * Q - k + 1)) as f64;
        x = sa.mul(&x);
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        for (nz, (xz, dz)) in num.d.iter_mut().zip(x.d.iter().zip(den.d.iter_mut())) {
            *nz = *nz + xz.scale(c);
            *dz = *dz + xz.scale(sign * c);
        }
    }
    let mut e = solve_sq(&den, &num)?;
    for _ in 0..s {
        e = e.mul(&e);
    }
    Ok(e.to_cm())
}

/// Matrix power `a ^ p` for square `a`: repeated multiplication/inversion for integer `p`,
/// eigen decomposition otherwise.
pub fn mpower(a: &CMatrix, p: (f64, f64)) -> Result<CMatrix> {
    let am = Mat::from_cm(a);
    let n = am.square("operator ^")?;
    if p.1 == 0.0 && p.0.fract() == 0.0 {
        let mut base = if p.0 < 0.0 {
            solve_sq(&am, &Mat::eye(n))?
        } else {
            am
        };
        let mut e = p.0.abs() as u64;
        let mut result = Mat::eye(n);
        while e > 0 {
            if e & 1 == 1 {
                result = result.mul(&base);
            }
            base = base.mul(&base);
            e >>= 1;
        }
        return Ok(result.to_cm());
    }
    let (vals, vecs) = eig_mat(&am, true)?;
    let powered: Vec<C> = vals
        .iter()
        .map(|&z| {
            let w = CMatrix::scalar(z.re, z.im)
                .epow(&CMatrix::scalar(p.0, p.1))
                .unwrap();
            C::new(w.re[[0, 0]], w.im[[0, 0]])
        })
        .collect();
    let d = diag_of(&powered, n, n);
    Ok(rdivide_mat(&vecs.mul(&d), &vecs)?.to_cm())
}

/// `a / b` for square `b`.
fn rdivide_mat(a: &Mat, b: &Mat) -> Result<Mat> {
    Ok(solve_sq(&b.h(), &a.h())?.h())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Matrix, array};

    #[test]
    fn lu_pivot_ties_keep_the_first_row() {
        let a = CMatrix::from_real(array![[1.0, 0.0], [1.0, 1.0]]);
        let (_, _, permutation) = lu(&a);
        assert_eq!(permutation.re, Matrix::eye(2));
    }

    #[test]
    fn norms_follow_octave() {
        let n = |m: Matrix, p: NormType| norm(&CMatrix::from_real(m), p).unwrap();
        let v = array![[1.0, -2.0, 3.0]];
        assert_eq!(n(v.clone(), NormType::P(1.0)), 6.0);
        assert_eq!(n(v.clone(), NormType::P(f64::INFINITY)), 3.0);
        assert_eq!(n(v.clone(), NormType::P(f64::NEG_INFINITY)), 1.0);
        assert_eq!(n(array![[1.0, 0.0, 3.0]], NormType::P(0.0)), 2.0);
        assert!((n(v, NormType::P(3.0)) - 36f64.powf(1.0 / 3.0)).abs() < 1e-12);
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        assert!((n(a.clone(), NormType::P(2.0)) - 5.464985704219043).abs() < 1e-12);
        assert_eq!(n(a.clone(), NormType::P(1.0)), 6.0);
        assert_eq!(n(a.clone(), NormType::P(f64::INFINITY)), 7.0);
        assert!((n(a.clone(), NormType::Fro) - 30f64.sqrt()).abs() < 1e-12);
        assert!(norm(&CMatrix::from_real(a), NormType::P(3.0)).is_err());
        assert_eq!(n(Matrix::zeros((0, 0)), NormType::P(2.0)), 0.0);
        let z = CMatrix::new(
            array![[3.0, 0.0], [0.0, 1.0]],
            array![[4.0, 0.0], [0.0, 0.0]],
        )
        .unwrap();
        assert!((norm(&z, NormType::P(2.0)).unwrap() - 5.0).abs() < 1e-12);
    }
}
