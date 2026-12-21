//! Polynomial roots and products, partial fractions, 2-D convolution, piecewise
//! polynomials (splines and PCHIP) and 1-D/2-D interpolation.
//!
//! Polynomials are coefficient vectors ordered from the highest to the lowest
//! power, as in Octave. Piecewise polynomials use Octave's `pp` layout: each
//! piece is expressed in the local variable `x - breaks[i]`.

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result, col, row, scalar};
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Cx {
    re: f64,
    im: f64,
}

impl Cx {
    const ZERO: Cx = Cx { re: 0.0, im: 0.0 };
    const ONE: Cx = Cx { re: 1.0, im: 0.0 };
    fn new(re: f64, im: f64) -> Cx {
        Cx { re, im }
    }
    fn real(re: f64) -> Cx {
        Cx { re, im: 0.0 }
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl Add for Cx {
    type Output = Cx;
    fn add(self, o: Cx) -> Cx {
        Cx::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for Cx {
    type Output = Cx;
    fn sub(self, o: Cx) -> Cx {
        Cx::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for Cx {
    type Output = Cx;
    fn mul(self, o: Cx) -> Cx {
        Cx::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}
impl Div for Cx {
    type Output = Cx;
    fn div(self, o: Cx) -> Cx {
        let d = o.re * o.re + o.im * o.im;
        Cx::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }
}
impl Neg for Cx {
    type Output = Cx;
    fn neg(self) -> Cx {
        Cx::new(-self.re, -self.im)
    }
}

fn cconv(a: &[Cx], b: &[Cx]) -> Vec<Cx> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![Cx::ZERO; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] = out[i + j] + x * y;
        }
    }
    out
}

fn cpolyval(p: &[Cx], x: Cx) -> Cx {
    p.iter().fold(Cx::ZERO, |acc, &c| acc * x + c)
}

fn is_vector(m: &Matrix) -> bool {
    m.nrows() == 1 || m.ncols() == 1
}

fn vector_arg(m: &Matrix, what: &str) -> Result<Vec<f64>> {
    if !m.is_empty() && !is_vector(m) {
        return Err(Error::new(format!("{what} must be a vector")));
    }
    Ok(m.iter().copied().collect())
}

fn scalar_arg(m: &Matrix, name: &str, what: &str) -> Result<f64> {
    crate::as_scalar(m).map_err(|_| Error::new(format!("{name}: {what} must be a scalar")))
}

fn count_arg(m: &Matrix, name: &str, what: &str) -> Result<usize> {
    let v = scalar_arg(m, name, what)?;
    if !(v.is_finite() && v >= 0.0 && v.fract() == 0.0) {
        return Err(Error::new(format!("{name}: {what} must be a non-negative integer")));
    }
    Ok(v as usize)
}

// ---------------------------------------------------------------------------
// Roots and polynomial products
// ---------------------------------------------------------------------------

fn roots_cx(p: &Matrix) -> Result<Vec<Cx>> {
    let v = vector_arg(p, "roots: P")?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::new("roots: inputs must not contain Inf or NaN"));
    }
    let n = v.len();
    let Some(first) = v.iter().position(|&x| x != 0.0) else {
        return Ok(Vec::new());
    };
    let last = v.iter().rposition(|&x| x != 0.0).unwrap_or(first);
    let core = &v[first..=last];
    let trailing = n - 1 - last;
    let l = core.len();
    let mut out = Vec::with_capacity(l - 1 + trailing);
    if l > 1 {
        let m = l - 1;
        let mut a = Matrix::zeros((m, m));
        for j in 0..m {
            a[[0, j]] = -core[j + 1] / core[0];
        }
        for i in 1..m {
            a[[i, i - 1]] = 1.0;
        }
        let ev = crate::decomp::eigenvalues(&CMatrix::from_real(a))?;
        let mut ev: Vec<Cx> = ev.re.iter().zip(ev.im.iter()).map(|(&re, &im)| Cx::new(re, im)).collect();
        // LAPACK-like order: descending magnitude, positive imaginary part first in conjugate pairs.
        ev.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
        let mut i = 0;
        while i + 1 < ev.len() {
            let (a, b) = (ev[i], ev[i + 1]);
            let scale = a.abs().max(1.0) * 1e-10;
            if a.im < 0.0 && (a.re - b.re).abs() <= scale && (a.im + b.im).abs() <= scale {
                ev.swap(i, i + 1);
                i += 2;
            } else {
                i += 1;
            }
        }
        out.extend(ev);
    }
    out.extend(std::iter::repeat_n(Cx::ZERO, trailing));
    Ok(out)
}

/// Roots of the polynomial `p` as `(re, im)` parts, in Octave order.
///
/// Leading zero coefficients are dropped and every trailing zero coefficient
/// contributes a root at zero (appended last). The remaining roots are the
/// eigenvalues of the companion matrix `A` whose first row is
/// `-p(2:end) / p(1)` and whose subdiagonal is ones, so
/// `det(x I - A) = p(x) / p(1)`. Eigenvalues are ordered by descending
/// magnitude with the positive-imaginary member of a conjugate pair first
/// (matching LAPACK's typical order for companion matrices). An all-zero or
/// empty `p` has no roots.
pub fn roots_complex(p: &Matrix) -> Result<(Vec<f64>, Vec<f64>)> {
    let r = roots_cx(p)?;
    Ok((r.iter().map(|z| z.re).collect(), r.iter().map(|z| z.im).collect()))
}

/// Real roots of `p` as a column vector (see [`roots_complex`]).
///
/// Errors when any companion-matrix eigenvalue has a non-zero imaginary part,
/// because the result would be complex. An all-zero polynomial yields `[]`.
pub fn roots(p: &Matrix) -> Result<Matrix> {
    let v = vector_arg(p, "roots: P")?;
    if v.iter().all(|&x| x == 0.0) && v.iter().all(|x| x.is_finite()) {
        return Ok(Matrix::zeros((0, 0)));
    }
    let r = roots_cx(p)?;
    if r.iter().any(|z| z.im != 0.0) {
        return Err(Error::new("roots: polynomial has complex roots; the result would be complex"));
    }
    Ok(col(r.iter().map(|z| z.re).collect()))
}

/// Coefficients `(re, im)` of the monic polynomial `prod_j (x - z_j)` whose
/// roots are `z_j = re[j] + i*im[j]`, built by repeated convolution with
/// `[1, -z_j]`. An empty root list gives the constant polynomial `1`.
pub fn poly_complex(re: &[f64], im: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if re.len() != im.len() {
        return Err(Error::new("poly: real and imaginary parts must have equal length"));
    }
    let mut y = vec![Cx::ONE];
    for (&a, &b) in re.iter().zip(im) {
        y = cconv(&y, &[Cx::ONE, -Cx::new(a, b)]);
    }
    Ok((y.iter().map(|z| z.re).collect(), y.iter().map(|z| z.im).collect()))
}

/// Real coefficients (row vector) of the monic polynomial with the given roots.
///
/// Roots with a non-zero imaginary part must occur in exact complex-conjugate
/// pairs, in which case the product is real and its (round-off) imaginary part
/// is discarded, as Octave's `poly` does; otherwise an error is returned.
pub fn poly_from_roots(re: &[f64], im: &[f64]) -> Result<Matrix> {
    let (yr, _) = poly_complex(re, im)?;
    let mut neg: Vec<(f64, f64)> = re.iter().zip(im).filter(|(_, b)| **b < 0.0).map(|(&a, &b)| (a, -b)).collect();
    for (&a, &b) in re.iter().zip(im) {
        if b > 0.0 {
            match neg.iter().position(|&z| z == (a, b)) {
                Some(i) => {
                    neg.swap_remove(i);
                }
                None => return Err(Error::new("poly: roots are not complex-conjugate pairs; the result would be complex")),
            }
        }
    }
    if !neg.is_empty() {
        return Err(Error::new("poly: roots are not complex-conjugate pairs; the result would be complex"));
    }
    Ok(row(yr))
}

/// Octave `poly(A)`: for a vector, the monic polynomial whose roots are its
/// elements; for a square matrix, the characteristic polynomial
/// `det(x I - A)`, computed from the eigenvalues of `A` (real for real `A`).
/// An empty input yields `1`.
pub fn poly(a: &Matrix) -> Result<Matrix> {
    let (r, c) = a.dim();
    if r.min(c) == 0 {
        return Ok(scalar(1.0));
    }
    if r.min(c) == 1 {
        let v: Vec<f64> = a.iter().copied().collect();
        let (y, _) = poly_complex(&v, &vec![0.0; v.len()])?;
        return Ok(row(y));
    }
    if r != c {
        return Err(Error::new("poly: input must be a vector or a square matrix"));
    }
    let ev = crate::decomp::eigenvalues(&CMatrix::from_real(a.clone()))?;
    let re: Vec<f64> = ev.re.iter().copied().collect();
    let im: Vec<f64> = ev.im.iter().copied().collect();
    let (y, _) = poly_complex(&re, &im)?;
    Ok(row(y))
}

fn mpoles_cx(p: &[Cx], tol: f64, reorder: bool) -> (Vec<usize>, Vec<usize>) {
    let np = p.len();
    let mut ordr: Vec<usize> = (0..np).collect();
    if reorder {
        ordr.sort_by(|&i, &j| p[j].abs().partial_cmp(&p[i].abs()).unwrap_or(std::cmp::Ordering::Equal));
    }
    let ps: Vec<Cx> = ordr.iter().map(|&i| p[i]).collect();
    let mut multp = vec![0usize; np];
    let mut idxp: Vec<usize> = Vec::with_capacity(np);
    while let Some(n) = multp.iter().position(|&m| m == 0) {
        let p0 = if ps[n] == Cx::ZERO {
            let nz: Vec<f64> = ps.iter().map(|z| z.abs()).filter(|a| *a > 0.0 && a.is_finite()).collect();
            if nz.is_empty() { 1.0 } else { nz.iter().sum::<f64>() / nz.len() as f64 }
        } else {
            ps[n].abs()
        };
        let mut m = 0;
        for k in 0..np {
            if multp[k] == 0 && (k == n || (ps[k] - ps[n]).abs() < tol * p0) {
                m += 1;
                multp[k] = m;
                idxp.push(k);
            }
        }
    }
    let mult = idxp.iter().map(|&k| multp[k]).collect();
    let idx = idxp.iter().map(|&k| ordr[k]).collect();
    (mult, idx)
}

/// Octave `[multp, indx] = mpoles(p, tol, reorder)`: groups poles that agree
/// within the relative tolerance `|p_k - p_n| < tol * |p_n|` (the mean nonzero
/// magnitude is used when `p_n = 0`) and numbers each group member `1, 2, ...`.
///
/// With `reorder`, poles are first sorted by descending magnitude (stable).
/// `indx` holds 1-based indices such that `p(indx)` lists groups contiguously;
/// both outputs are column vectors. Octave's defaults are `tol = 0.001`,
/// `reorder = true`.
pub fn mpoles(p: &Matrix, tol: f64, reorder: bool) -> Result<(Matrix, Matrix)> {
    let v = vector_arg(p, "mpoles: P")?;
    let pc: Vec<Cx> = v.iter().map(|&x| Cx::real(x)).collect();
    let (m, idx) = mpoles_cx(&pc, tol, reorder);
    Ok((col(m.iter().map(|&k| k as f64).collect()), col(idx.iter().map(|&k| k as f64 + 1.0).collect())))
}

fn deconv_rem(b: &[f64], a: &[f64]) -> Vec<f64> {
    let mut r = b.to_vec();
    if b.len() < a.len() {
        return r;
    }
    for i in 0..=(b.len() - a.len()) {
        let q = r[i] / a[0];
        r[i] = 0.0;
        for j in 1..a.len() {
            r[i + j] -= q * a[j];
        }
    }
    r
}

/// Greatest common divisor of polynomials `b` and `a` (Euclid's algorithm).
///
/// `a` is normalized to be monic; the remainder of `b / a` is computed and its
/// leading coefficients with `|c| <= tol` are dropped, until the remainder
/// vanishes. Octave's default tolerance is `sqrt(eps)`. When either input is a
/// scalar, the result is the other input if the scalar is zero, else `1`.
pub fn polygcd(b: &Matrix, a: &Matrix, tol: f64) -> Result<Matrix> {
    let mut bv = vector_arg(b, "polygcd: B")?;
    let mut av = vector_arg(a, "polygcd: A")?;
    if av.is_empty() || bv.is_empty() {
        return Err(Error::new("polygcd: inputs must be non-empty"));
    }
    if av.len() == 1 || bv.len() == 1 {
        let zero = |v: &[f64]| v.iter().all(|&x| x == 0.0);
        return Ok(if zero(&av) {
            row(bv)
        } else if zero(&bv) {
            row(av)
        } else {
            scalar(1.0)
        });
    }
    if av[0] == 0.0 {
        return Err(Error::new("polygcd: leading coefficient of A must be nonzero"));
    }
    let lead = av[0];
    av.iter_mut().for_each(|x| *x /= lead);
    for _ in 0..10_000 {
        let r = deconv_rem(&bv, &av);
        match r.iter().position(|x| x.abs() > tol) {
            None => return Ok(row(av)),
            Some(i) => {
                let rest = r[i..].to_vec();
                bv = std::mem::replace(&mut av, rest.iter().map(|x| x / rest[0]).collect());
            }
        }
    }
    Err(Error::new("polygcd: no convergence"))
}

// ---------------------------------------------------------------------------
// Partial fractions
// ---------------------------------------------------------------------------

/// Complex-capable partial-fraction expansion returned by [`residue_complex`].
#[derive(Debug, Clone, PartialEq)]
pub struct Residue {
    /// Real parts of the residues.
    pub r_re: Vec<f64>,
    /// Imaginary parts of the residues.
    pub r_im: Vec<f64>,
    /// Real parts of the poles.
    pub p_re: Vec<f64>,
    /// Imaginary parts of the poles.
    pub p_im: Vec<f64>,
    /// Direct polynomial term (empty when `deg b < deg a`).
    pub k: Vec<f64>,
    /// Pole multiplicities (the power of `(x - p_j)` for each residue).
    pub e: Vec<usize>,
}

fn reduce(v: &[f64]) -> Vec<f64> {
    match v.iter().position(|&x| x != 0.0) {
        Some(i) => v[i..].to_vec(),
        None => vec![0.0],
    }
}

/// Partial-fraction expansion of `b(x)/a(x)` following Octave's `residue`:
///
/// `b/a = sum_j r_j / (x - p_j)^e_j + k(x)`.
///
/// Poles are the roots of `a`, grouped by [`mpoles`] (tolerance `0.001`, no
/// reordering) and averaged within each multiplicity group; poles (or their
/// real/imaginary parts) below a small round-off threshold are set to zero. The
/// direct term `k` is the quotient of `b / a`. The residues solve the linear
/// system obtained by matching the numerator `sum_j r_j a(x) / (x - p_j)^e_j`
/// with the remainder of `b / a`.
pub fn residue_complex(b: &Matrix, a: &Matrix) -> Result<Residue> {
    let b0 = vector_arg(b, "residue: B")?;
    let a0 = vector_arg(a, "residue: A")?;
    if b0.iter().chain(&a0).any(|x| !x.is_finite()) {
        return Err(Error::new("residue: inputs must be finite"));
    }
    let empty = Residue { r_re: vec![], r_im: vec![], p_re: vec![], p_im: vec![], k: vec![], e: vec![] };
    if a0.is_empty() || b0.is_empty() {
        return Ok(empty);
    }
    let a1 = reduce(&a0);
    let mut bv = reduce(&b0);
    if a1[0] == 0.0 {
        return Err(Error::new("residue: denominator must be nonzero"));
    }
    let lead = a1[0];
    let av: Vec<f64> = a1.iter().map(|x| x / lead).collect();
    bv.iter_mut().for_each(|x| *x /= lead);
    let la = av.len();
    if la == 1 {
        return Ok(Residue { k: bv, ..empty });
    }
    let raw = roots_cx(&row(av.clone()))?;
    let (e, indx) = mpoles_cx(&raw, 0.001, false);
    let mut p: Vec<Cx> = indx.iter().map(|&i| raw[i]).collect();
    let mut group = vec![0usize; p.len()];
    let mut g = 0;
    for (j, &m) in e.iter().enumerate() {
        if m == 1 && j > 0 {
            g += 1;
        }
        group[j] = g;
    }
    for gi in 0..=g {
        let members: Vec<usize> = (0..p.len()).filter(|&j| group[j] == gi).collect();
        let n = members.len() as f64;
        let mean = members.iter().fold(Cx::ZERO, |acc, &j| acc + p[j]);
        for &j in &members {
            p[j] = Cx::new(mean.re / n, mean.im / n);
        }
    }
    let mut k = Vec::new();
    if bv.len() >= la {
        let qlen = bv.len() - la + 1;
        let mut rem = bv.clone();
        for i in 0..qlen {
            let q = rem[i];
            k.push(q);
            rem[i] = 0.0;
            for j in 1..la {
                rem[i + j] -= q * av[j];
            }
        }
        bv = rem;
    }
    let maxabs = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let pmax = p.iter().fold(0.0f64, |m, z| m.max(z.abs()));
    let small = maxabs(&av).max(maxabs(&bv)).max(pmax).max(1.0) * f64::EPSILON * 1e4 * ((1 + p.len()) as f64).powi(2);
    for z in p.iter_mut() {
        if z.abs() < small {
            *z = Cx::ZERO;
        }
        if z.im.abs() < small {
            z.im = 0.0;
        }
        if z.re.abs() < small {
            z.re = 0.0;
        }
    }
    let bc: Vec<Cx> = bv.iter().map(|&x| Cx::real(x)).collect();
    let r: Vec<Cx> = if p.len() == 1 {
        vec![cpolyval(&bc, p[0])]
    } else {
        let m = la - 1;
        let mut are = Matrix::zeros((m, m));
        let mut aim = Matrix::zeros((m, m));
        for ip in 0..p.len() {
            let mut skip = e[ip];
            let mut pn = vec![Cx::ONE];
            for j in 0..p.len() {
                if group[j] == group[ip] && skip > 0 {
                    skip -= 1;
                    continue;
                }
                pn = cconv(&pn, &[Cx::ONE, -p[j]]);
            }
            let off = m - pn.len();
            for (t, z) in pn.iter().enumerate() {
                are[[off + t, ip]] = z.re;
                aim[[off + t, ip]] = z.im;
            }
        }
        let mut rhs = Matrix::zeros((m, 1));
        for t in 0..m.min(bv.len()) {
            rhs[[m - 1 - t, 0]] = bv[bv.len() - 1 - t];
        }
        let sol = crate::decomp::solve(&CMatrix::new(are, aim)?, &CMatrix::from_real(rhs))?;
        let mut r: Vec<Cx> = (0..m).map(|i| Cx::new(sol.re[[i, 0]], sol.im[[i, 0]])).collect();
        let rmax = r.iter().fold(0.0f64, |acc, z| acc.max(z.abs()));
        let tiny = maxabs(&bv).max(rmax) * f64::EPSILON * 1e4;
        for z in r.iter_mut() {
            if z.abs() < tiny {
                *z = Cx::ZERO;
            }
        }
        r
    };
    Ok(Residue {
        r_re: r.iter().map(|z| z.re).collect(),
        r_im: r.iter().map(|z| z.im).collect(),
        p_re: p.iter().map(|z| z.re).collect(),
        p_im: p.iter().map(|z| z.im).collect(),
        k,
        e,
    })
}

/// Real partial-fraction expansion `[r, p, k, e] = residue(b, a)` (see
/// [`residue_complex`]). `r`, `p` and `e` are column vectors and `k` is a row
/// vector (`[]` when there is no direct term). Errors when a pole or residue
/// is complex.
pub fn residue(b: &Matrix, a: &Matrix) -> Result<(Matrix, Matrix, Matrix, Matrix)> {
    let res = residue_complex(b, a)?;
    if res.r_im.iter().chain(&res.p_im).any(|&x| x != 0.0) {
        return Err(Error::new("residue: complex poles or residues are not supported for real results"));
    }
    let k = if res.k.is_empty() { Matrix::zeros((0, 0)) } else { row(res.k) };
    let colv = |v: Vec<f64>| if v.is_empty() { Matrix::zeros((0, 0)) } else { col(v) };
    Ok((colv(res.r_re), colv(res.p_re), k, colv(res.e.iter().map(|&m| m as f64).collect())))
}

/// Inverse partial fractions `[b, a] = residue(r, p, k)`: rebuilds
/// `b(x)/a(x) = sum_j r_j / (x - p_j)^e_j + k(x)` for real residues and poles,
/// where the multiplicities `e_j` come from [`mpoles`] (tolerance `0.001`, no
/// reordering). `a = prod_j (x - p_j)`; leading zeros of both results are
/// removed. Outputs are row vectors.
pub fn residue_inverse(r: &Matrix, p: &Matrix, k: &Matrix) -> Result<(Matrix, Matrix)> {
    let rv = vector_arg(r, "residue: R")?;
    let pv = vector_arg(p, "residue: P")?;
    let kv = vector_arg(k, "residue: K")?;
    if rv.len() != pv.len() {
        return Err(Error::new("residue: R and P must have the same length"));
    }
    if pv.is_empty() {
        return Ok((row(if kv.is_empty() { vec![0.0] } else { reduce(&kv) }), scalar(1.0)));
    }
    let pc: Vec<Cx> = pv.iter().map(|&x| Cx::real(x)).collect();
    let (multp, indx) = mpoles_cx(&pc, 0.001, false);
    let ps: Vec<Cx> = indx.iter().map(|&i| pc[i]).collect();
    let rs: Vec<f64> = indx.iter().map(|&i| rv[i]).collect();
    let mut group = vec![0usize; ps.len()];
    let mut g = 0;
    for (j, &m) in multp.iter().enumerate() {
        if m == 1 && j > 0 {
            g += 1;
        }
        group[j] = g;
    }
    let mut pden = vec![Cx::ONE];
    for &z in &ps {
        pden = cconv(&pden, &[Cx::ONE, -z]);
    }
    let d = pden.len() - 1;
    let nlen = if kv.is_empty() { d } else { d + kv.len() };
    let mut pnum = vec![Cx::ZERO; nlen];
    for n in 0..ps.len() {
        if rs[n] == 0.0 {
            continue;
        }
        let mut skip = multp[n];
        let mut pn = vec![Cx::ONE];
        for j in 0..ps.len() {
            if group[j] == group[n] && skip > 0 {
                skip -= 1;
                continue;
            }
            pn = cconv(&pn, &[Cx::ONE, -ps[j]]);
        }
        let off = nlen - pn.len();
        for (t, z) in pn.iter().enumerate() {
            pnum[off + t] = pnum[off + t] + *z * Cx::real(rs[n]);
        }
    }
    if !kv.is_empty() {
        let kc: Vec<Cx> = kv.iter().map(|&x| Cx::real(x)).collect();
        for (t, z) in cconv(&pden, &kc).iter().enumerate() {
            pnum[t] = pnum[t] + *z;
        }
    }
    let num: Vec<f64> = pnum.iter().map(|z| z.re).collect();
    let den: Vec<f64> = pden.iter().map(|z| z.re).collect();
    Ok((row(reduce(&num)), row(reduce(&den))))
}

// ---------------------------------------------------------------------------
// 2-D convolution
// ---------------------------------------------------------------------------

/// Two-dimensional convolution `C(i,j) = sum_{k,l} A(k,l) B(i-k, j-l)` with an
/// Octave shape: `"full"` (size `size(A) + size(B) - 1`), `"same"` (the central
/// part with the size of `A`, starting at offset `floor(size(B)/2)`), or
/// `"valid"` (only parts computed without zero padding, size
/// `max(size(A) - size(B) + 1, 0)`). Shapes are ASCII case-insensitive.
pub fn conv2_shape(a: &Matrix, b: &Matrix, shape: &str) -> Result<Matrix> {
    let (ma, na) = a.dim();
    let (mb, nb) = b.dim();
    let mut full = Matrix::zeros(((ma + mb).saturating_sub(1), (na + nb).saturating_sub(1)));
    if !a.is_empty() && !b.is_empty() {
        for ((i, j), &x) in a.indexed_iter() {
            if x == 0.0 {
                continue;
            }
            for ((k, l), &y) in b.indexed_iter() {
                full[[i + k, j + l]] += x * y;
            }
        }
    }
    let slice = |r0: usize, c0: usize, r: usize, c: usize| {
        Matrix::from_shape_fn((r, c), |(i, j)| full.get((r0 + i, c0 + j)).copied().unwrap_or(0.0))
    };
    if shape.eq_ignore_ascii_case("full") {
        Ok(full)
    } else if shape.eq_ignore_ascii_case("same") {
        Ok(slice(mb / 2, nb / 2, ma, na))
    } else if shape.eq_ignore_ascii_case("valid") {
        let r = (ma + 1).saturating_sub(mb.max(1));
        let c = (na + 1).saturating_sub(nb.max(1));
        Ok(slice(mb.saturating_sub(1), nb.saturating_sub(1), r, c))
    } else {
        Err(Error::new("conv2: SHAPE type not valid"))
    }
}

/// Separable convolution `conv2(v1, v2, M, shape)`: convolves the columns of
/// `M` with `v1` and then the rows with `v2`, which equals
/// `conv2(M, v1(:) * v2(:).', shape)`.
pub fn conv2_separable(v1: &Matrix, v2: &Matrix, m: &Matrix, shape: &str) -> Result<Matrix> {
    let a = vector_arg(v1, "conv2: V1")?;
    let b = vector_arg(v2, "conv2: V2")?;
    let kernel = Matrix::from_shape_fn((a.len(), b.len()), |(i, j)| a[i] * b[j]);
    conv2_shape(m, &kernel, shape)
}

// ---------------------------------------------------------------------------
// Piecewise polynomials
// ---------------------------------------------------------------------------

/// Octave piecewise polynomial (`pp` struct, form `"pp"`).
///
/// Piece `i` (0-based) covers `[breaks[i], breaks[i+1]]` and component `k` of
/// the `dim`-valued function is `sum_j coefs[i*dim + k, j] * (x - breaks[i])^(order-1-j)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PiecewisePoly {
    /// Break points (`pieces + 1` non-decreasing values).
    pub breaks: Vec<f64>,
    /// Coefficients, `(pieces * dim) x order`, highest power first.
    pub coefs: Matrix,
    /// Polynomial order (degree + 1).
    pub order: usize,
    /// Number of components of the (vector-valued) function.
    pub dim: usize,
}

impl PiecewisePoly {
    /// Number of polynomial pieces, `breaks.len() - 1`.
    pub fn pieces(&self) -> usize {
        self.breaks.len().saturating_sub(1)
    }

    fn piece_of(&self, x: f64) -> usize {
        let n = self.pieces();
        self.breaks[1..n].partition_point(|&b| b <= x)
    }

    fn eval(&self, x: f64, k: usize) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let i = self.piece_of(x);
        let dx = x - self.breaks[i];
        let r = i * self.dim + k;
        (0..self.order).fold(0.0, |acc, j| acc * dx + self.coefs[[r, j]])
    }
}

/// Octave `mkpp(breaks, coefs, d)`: builds a piecewise polynomial with
/// `pieces = numel(breaks) - 1`. The coefficients are reshaped (column-major)
/// to `(d * pieces) x order` with `order = numel(coefs) / (d * pieces)`.
pub fn mkpp(breaks: &[f64], coefs: &Matrix, d: usize) -> Result<PiecewisePoly> {
    if breaks.len() < 2 {
        return Err(Error::new("mkpp: at least one interval is needed"));
    }
    if breaks.iter().any(|x| x.is_nan()) || breaks.windows(2).any(|w| w[1] < w[0]) {
        return Err(Error::new("mkpp: BREAKS must be non-decreasing"));
    }
    if d == 0 {
        return Err(Error::new("mkpp: D must be positive"));
    }
    let rows = d * (breaks.len() - 1);
    let n = coefs.len();
    if n == 0 || n % rows != 0 {
        return Err(Error::new("mkpp: num intervals in X doesn't match num polynomials in P"));
    }
    let order = n / rows;
    let flat: Vec<f64> = coefs.t().iter().copied().collect();
    let c = Matrix::from_shape_vec((order, rows), flat).map_err(|e| Error::new(e.to_string()))?.t().to_owned();
    Ok(PiecewisePoly { breaks: breaks.to_vec(), coefs: c, order, dim: d })
}

/// Octave `[x, P, n, k, d] = unmkpp(pp)`: breaks (row vector), coefficient
/// matrix, number of pieces, order and dimension.
pub fn unmkpp(pp: &PiecewisePoly) -> (Matrix, Matrix, usize, usize, usize) {
    (row(pp.breaks.clone()), pp.coefs.clone(), pp.pieces(), pp.order, pp.dim)
}

/// Octave `ppval(pp, xi)`: evaluates each piece in Horner form at
/// `xi - breaks[i]`, where `i` is the piece containing `xi` (points left of the
/// first break use the first piece, points right of the last break the last
/// piece, i.e. the end polynomials extrapolate). NaN maps to NaN.
///
/// For `dim == 1` the result has the shape of `xi`; otherwise it is
/// `dim x numel(xi)` (column-major order of `xi`).
pub fn ppval(pp: &PiecewisePoly, xi: &Matrix) -> Matrix {
    if pp.dim == 1 {
        return xi.mapv(|x| pp.eval(x, 0));
    }
    let xs: Vec<f64> = xi.t().iter().copied().collect();
    Matrix::from_shape_fn((pp.dim, xs.len()), |(k, j)| pp.eval(xs[j], k))
}

/// Octave `ppder(pp, m)`: the `m`-th derivative, differentiating each local
/// polynomial (`c x^p -> p c x^(p-1)`). Once the order drops to one the result
/// is the zero polynomial of order 1.
pub fn ppder(pp: &PiecewisePoly, m: usize) -> PiecewisePoly {
    let mut out = pp.clone();
    for _ in 0..m {
        let rows = out.coefs.nrows();
        if out.order <= 1 {
            out.coefs = Matrix::zeros((rows, 1));
            out.order = 1;
            break;
        }
        let k = out.order;
        out.coefs = Matrix::from_shape_fn((rows, k - 1), |(r, j)| out.coefs[[r, j]] * (k - 1 - j) as f64);
        out.order = k - 1;
    }
    out
}

/// Octave `ppint(pp, c)`: the antiderivative `F` with `F(breaks[0]) = c`.
/// Each piece is integrated term by term (`c x^p -> c x^(p+1)/(p+1)`) and its
/// constant term is `c` plus the integrals over all preceding pieces, which
/// makes `F` continuous.
pub fn ppint(pp: &PiecewisePoly, c: f64) -> PiecewisePoly {
    let rows = pp.coefs.nrows();
    let k = pp.order;
    let mut coefs = Matrix::zeros((rows, k + 1));
    for r in 0..rows {
        for j in 0..k {
            coefs[[r, j]] = pp.coefs[[r, j]] / (k - j) as f64;
        }
    }
    for comp in 0..pp.dim {
        let mut acc = c;
        for i in 0..pp.pieces() {
            let r = i * pp.dim + comp;
            coefs[[r, k]] = acc;
            let h = pp.breaks[i + 1] - pp.breaks[i];
            acc += (0..k).fold(0.0, |s, j| (s + coefs[[r, j]]) * h);
        }
    }
    PiecewisePoly { breaks: pp.breaks.clone(), coefs, order: k + 1, dim: pp.dim }
}

fn tridiag(sub: &[f64], diag: &[f64], sup: &[f64], rhs: &[f64]) -> Result<Vec<f64>> {
    let n = diag.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut beta = diag[0];
    if beta == 0.0 {
        return Err(Error::new("spline: singular system"));
    }
    d[0] = rhs[0] / beta;
    for i in 1..n {
        c[i - 1] = sup[i - 1] / beta;
        beta = diag[i] - sub[i] * c[i - 1];
        if beta == 0.0 {
            return Err(Error::new("spline: singular system"));
        }
        d[i] = (rhs[i] - sub[i] * d[i - 1]) / beta;
    }
    for i in (0..n - 1).rev() {
        d[i] -= c[i] * d[i + 1];
    }
    Ok(d)
}

fn hermite_pp(x: &[f64], ys: &[Vec<f64>], slopes: &[Vec<f64>]) -> PiecewisePoly {
    let pieces = x.len() - 1;
    let dim = ys.len();
    let mut coefs = Matrix::zeros((pieces * dim, 4));
    for i in 0..pieces {
        let h = x[i + 1] - x[i];
        for k in 0..dim {
            let (y, s) = (&ys[k], &slopes[k]);
            let del = (y[i + 1] - y[i]) / h;
            let r = i * dim + k;
            coefs[[r, 0]] = (s[i] + s[i + 1] - 2.0 * del) / (h * h);
            coefs[[r, 1]] = (3.0 * del - 2.0 * s[i] - s[i + 1]) / h;
            coefs[[r, 2]] = s[i];
            coefs[[r, 3]] = y[i];
        }
    }
    PiecewisePoly { breaks: x.to_vec(), coefs, order: 4, dim }
}

fn linear_pp(x: &[f64], ys: &[Vec<f64>]) -> PiecewisePoly {
    let pieces = x.len() - 1;
    let dim = ys.len();
    let mut coefs = Matrix::zeros((pieces * dim, 2));
    for i in 0..pieces {
        for (k, y) in ys.iter().enumerate() {
            coefs[[i * dim + k, 0]] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
            coefs[[i * dim + k, 1]] = y[i];
        }
    }
    PiecewisePoly { breaks: x.to_vec(), coefs, order: 2, dim }
}

fn spline_series(x: &[f64], ys: &[Vec<f64>], ends: Option<&[(f64, f64)]>) -> Result<PiecewisePoly> {
    let n = x.len();
    let dim = ys.len();
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    if ends.is_none() && n == 2 {
        return Ok(linear_pp(x, ys));
    }
    if ends.is_none() && n == 3 {
        let mut coefs = Matrix::zeros((dim, 3));
        for (k, y) in ys.iter().enumerate() {
            let d0 = (y[1] - y[0]) / h[0];
            let d1 = (y[2] - y[1]) / h[1];
            let c = (d1 - d0) / (x[2] - x[0]);
            coefs[[k, 0]] = c;
            coefs[[k, 1]] = d0 - c * h[0];
            coefs[[k, 2]] = y[0];
        }
        return Ok(PiecewisePoly { breaks: vec![x[0], x[2]], coefs, order: 3, dim });
    }
    let mut sub = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut sup = vec![0.0; n];
    for i in 1..n - 1 {
        sub[i] = h[i];
        diag[i] = 2.0 * (h[i - 1] + h[i]);
        sup[i] = h[i - 1];
    }
    if ends.is_some() {
        diag[0] = 1.0;
        diag[n - 1] = 1.0;
    } else {
        diag[0] = h[1];
        sup[0] = h[0] + h[1];
        sub[n - 1] = h[n - 3] + h[n - 2];
        diag[n - 1] = h[n - 3];
    }
    let mut slopes = Vec::with_capacity(dim);
    for (k, y) in ys.iter().enumerate() {
        let del: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
        let mut r = vec![0.0; n];
        for i in 1..n - 1 {
            r[i] = 3.0 * (h[i] * del[i - 1] + h[i - 1] * del[i]);
        }
        match ends {
            Some(e) => {
                r[0] = e[k].0;
                r[n - 1] = e[k].1;
            }
            None => {
                r[0] = ((h[0] + 2.0 * (h[0] + h[1])) * h[1] * del[0] + h[0] * h[0] * del[1]) / (h[0] + h[1]);
                let (ha, hb) = (h[n - 3], h[n - 2]);
                r[n - 1] = (hb * hb * del[n - 3] + (2.0 * (ha + hb) + hb) * ha * del[n - 2]) / (ha + hb);
            }
        }
        slopes.push(tridiag(&sub, &diag, &sup, &r)?);
    }
    Ok(hermite_pp(x, ys, &slopes))
}

fn pchip_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let del: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    if n == 2 {
        return vec![del[0], del[0]];
    }
    let sign = |a: f64, b: f64| (a.signum() * b.signum()) * if a == 0.0 || b == 0.0 { 0.0 } else { 1.0 };
    let mut d = vec![0.0; n];
    for i in 1..n - 1 {
        let (h1, h2, d1, d2) = (h[i - 1], h[i], del[i - 1], del[i]);
        if sign(d1, d2) > 0.0 {
            let hs = h1 + h2;
            let w1 = (hs + h1) / (3.0 * hs);
            let w2 = (hs + h2) / (3.0 * hs);
            let dmax = d1.abs().max(d2.abs());
            let dmin = d1.abs().min(d2.abs());
            d[i] = dmin / (w1 * d1 / dmax + w2 * d2 / dmax);
        }
    }
    let end = |h1: f64, h2: f64, d1: f64, d2: f64| {
        let hs = h1 + h2;
        let v = (h1 + hs) / hs * d1 - h1 / hs * d2;
        if sign(v, d1) <= 0.0 {
            0.0
        } else if sign(d1, d2) < 0.0 && v.abs() > (3.0 * d1).abs() {
            3.0 * d1
        } else {
            v
        }
    };
    d[0] = end(h[0], h[1], del[0], del[1]);
    d[n - 1] = end(h[n - 2], h[n - 3], del[n - 2], del[n - 3]);
    d
}

fn pchip_series(x: &[f64], ys: &[Vec<f64>]) -> PiecewisePoly {
    let slopes: Vec<Vec<f64>> = ys.iter().map(|y| pchip_slopes(x, y)).collect();
    hermite_pp(x, ys, &slopes)
}

/// Sorts abscissae (carrying the data series) and checks they are distinct.
fn sort_series(name: &str, x: &[f64], ys: &mut [Vec<f64>]) -> Result<Vec<f64>> {
    if x.len() < 2 {
        return Err(Error::new(format!("{name}: requires at least 2 points")));
    }
    if x.iter().any(|v| v.is_nan()) {
        return Err(Error::new(format!("{name}: X must not contain NaN")));
    }
    let mut perm: Vec<usize> = (0..x.len()).collect();
    perm.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
    let xs: Vec<f64> = perm.iter().map(|&i| x[i]).collect();
    if xs.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::new(format!("{name}: X must contain distinct values")));
    }
    for y in ys.iter_mut() {
        *y = perm.iter().map(|&i| y[i]).collect();
    }
    Ok(xs)
}

/// Splits `y` into series along its last dimension: a vector is one series,
/// a `d x m` matrix gives `d` series of length `m`.
fn row_series(y: &Matrix) -> Vec<Vec<f64>> {
    if is_vector(y) {
        vec![y.iter().copied().collect()]
    } else {
        y.rows().into_iter().map(|r| r.to_vec()).collect()
    }
}

/// Cubic spline interpolant of the data `(x, y)` as a piecewise polynomial.
///
/// `y` is a vector or a `d x n` matrix (one series per row). With `n` values per
/// series the spline uses not-a-knot end conditions: the third derivative is
/// continuous at `x(2)` and `x(n-1)`, i.e. the first two and the last two
/// pieces are the same cubic. Interior slopes satisfy second-derivative
/// continuity `h_i s_{i-1} + 2(h_{i-1}+h_i) s_i + h_{i-1} s_{i+1} =
/// 3(h_i delta_{i-1} + h_{i-1} delta_i)` (a tridiagonal system). With two
/// points the result is the line, with three the interpolating parabola (one
/// piece). With `n + 2` values per series the first and last are end slopes
/// and a complete (clamped) spline is built. Unsorted `x` is sorted.
pub fn spline_pp(x: &Matrix, y: &Matrix) -> Result<PiecewisePoly> {
    let xv = vector_arg(x, "spline: X")?;
    let n = xv.len();
    let mut ys = row_series(y);
    let m = ys.first().map_or(0, Vec::len);
    let ends = if m == n + 2 {
        let e: Vec<(f64, f64)> = ys.iter().map(|s| (s[0], s[m - 1])).collect();
        for s in ys.iter_mut() {
            *s = s[1..m - 1].to_vec();
        }
        Some(e)
    } else if m == n {
        None
    } else {
        return Err(Error::new("spline: X and Y must have the same number of points"));
    };
    let xs = sort_series("spline", &xv, &mut ys)?;
    spline_series(&xs, &ys, ends.as_deref())
}

/// Octave `yi = spline(x, y, xi)`: evaluates [`spline_pp`] at `xi` (end
/// pieces extrapolate). Output shape follows [`ppval`].
pub fn spline(x: &Matrix, y: &Matrix, xi: &Matrix) -> Result<Matrix> {
    Ok(ppval(&spline_pp(x, y)?, xi))
}

/// Shape-preserving piecewise cubic Hermite interpolant (Octave `pchip`, SLATEC
/// PCHIM / Fritsch–Carlson). Interior slopes are zero where consecutive
/// secants change sign or vanish, else the weighted harmonic mean
/// `s_i = min|d| / (w1 d_{i-1}/max|d| + w2 d_i/max|d|)` with
/// `w1 = (2h_{i-1}+h_i)/(3(h_{i-1}+h_i))`, `w2 = (h_{i-1}+2h_i)/(3(h_{i-1}+h_i))`.
/// End slopes use a shape-preserving three-point formula. `y` is a vector or a
/// `d x n` matrix (one series per row); unsorted `x` is sorted.
pub fn pchip_pp(x: &Matrix, y: &Matrix) -> Result<PiecewisePoly> {
    let xv = vector_arg(x, "pchip: X")?;
    let mut ys = row_series(y);
    if ys.first().map_or(0, Vec::len) != xv.len() {
        return Err(Error::new("pchip: X and Y must have the same number of points"));
    }
    let xs = sort_series("pchip", &xv, &mut ys)?;
    Ok(pchip_series(&xs, &ys))
}

/// Octave `yi = pchip(x, y, xi)`: evaluates [`pchip_pp`] at `xi`.
pub fn pchip(x: &Matrix, y: &Matrix, xi: &Matrix) -> Result<Matrix> {
    Ok(ppval(&pchip_pp(x, y)?, xi))
}

// ---------------------------------------------------------------------------
// 1-D and 2-D interpolation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Outside {
    Nan,
    Value(f64),
    Extrapolate,
}

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Linear,
    Nearest,
    Previous,
    Next,
    Pchip,
    Spline,
}

fn parse_method(name: &str, method: &str) -> Result<Method> {
    let m = method.trim_start_matches('*').to_ascii_lowercase();
    Ok(match m.as_str() {
        "linear" => Method::Linear,
        "nearest" => Method::Nearest,
        "previous" => Method::Previous,
        "next" => Method::Next,
        "pchip" | "cubic" => Method::Pchip,
        "spline" => Method::Spline,
        _ => return Err(Error::new(format!("{name}: invalid METHOD '{method}'"))),
    })
}

/// Interpolates sorted samples `(x, ys[s])` at `v`.
struct Interp1 {
    x: Vec<f64>,
    ys: Vec<Vec<f64>>,
    method: Method,
    pp: Option<PiecewisePoly>,
}

impl Interp1 {
    fn new(x: Vec<f64>, ys: Vec<Vec<f64>>, method: Method) -> Result<Self> {
        let pp = match method {
            Method::Linear => Some(linear_pp(&x, &ys)),
            Method::Pchip => Some(pchip_series(&x, &ys)),
            Method::Spline => Some(spline_series(&x, &ys, None)?),
            _ => None,
        };
        Ok(Interp1 { x, ys, method, pp })
    }

    fn eval(&self, v: f64, s: usize, outside: Outside) -> f64 {
        let n = self.x.len();
        if v.is_nan() {
            return f64::NAN;
        }
        if v < self.x[0] || v > self.x[n - 1] {
            match outside {
                Outside::Nan => return f64::NAN,
                Outside::Value(c) => return c,
                Outside::Extrapolate => {}
            }
        }
        let y = &self.ys[s];
        match self.method {
            Method::Nearest => {
                let i = self.x.windows(2).take_while(|w| 0.5 * (w[0] + w[1]) <= v).count();
                y[i]
            }
            Method::Previous => match self.x.partition_point(|&b| b <= v) {
                0 => f64::NAN,
                i => y[i - 1],
            },
            Method::Next => y.get(self.x.partition_point(|&b| b < v)).copied().unwrap_or(f64::NAN),
            _ => self.pp.as_ref().map_or(f64::NAN, |pp| pp.eval(v, s)),
        }
    }
}

fn interp1_impl(x: &Matrix, y: &Matrix, xi: &Matrix, method: &str, outside: Outside) -> Result<Matrix> {
    let method = parse_method("interp1", method)?;
    let xv = vector_arg(x, "interp1: X")?;
    let n = xv.len();
    let vector_y = is_vector(y) && y.len() == n;
    let mut ys: Vec<Vec<f64>> = if vector_y {
        vec![y.iter().copied().collect()]
    } else if y.nrows() == n {
        y.columns().into_iter().map(|c| c.to_vec()).collect()
    } else {
        return Err(Error::new("interp1: length of X and Y must match"));
    };
    let xs = sort_series("interp1", &xv, &mut ys)?;
    let it = Interp1::new(xs, ys, method)?;
    if vector_y {
        return Ok(xi.mapv(|v| it.eval(v, 0, outside)));
    }
    if !xi.is_empty() && !is_vector(xi) {
        return Err(Error::new("interp1: XI must be a vector when Y is a matrix"));
    }
    let q: Vec<f64> = xi.iter().copied().collect();
    Ok(Matrix::from_shape_fn((q.len(), it.ys.len()), |(i, s)| it.eval(q[i], s, outside)))
}

/// Octave `interp1(x, y, xi, method[, extrap])` with out-of-range queries set
/// to `extrap` (default `NaN`).
///
/// Methods: `"linear"` (piecewise linear), `"nearest"` (ties go to the larger
/// sample), `"previous"`, `"next"`, `"pchip"`/`"cubic"` (shape-preserving
/// Hermite, see [`pchip_pp`]) and `"spline"` (not-a-knot cubic spline, see
/// [`spline_pp`]); a leading `*` is accepted. `y` is a vector matching `x`
/// (result shaped like `xi`) or a matrix with one row per sample, whose columns
/// are interpolated (result `numel(xi) x columns`). `x` is sorted if needed and
/// must have distinct values.
pub fn interp1_method(x: &Matrix, y: &Matrix, xi: &Matrix, method: &str, extrap: Option<f64>) -> Result<Matrix> {
    interp1_impl(x, y, xi, method, extrap.map_or(Outside::Nan, Outside::Value))
}

/// Octave `interp1(x, y, xi, method, "extrap")`: like [`interp1_method`] but
/// out-of-range queries are extrapolated by the method itself (end line or end
/// cubic; nearest end sample; `"previous"` beyond the last sample and `"next"`
/// before the first take the end value, the other side stays `NaN`).
pub fn interp1_method_extrap(x: &Matrix, y: &Matrix, xi: &Matrix, method: &str) -> Result<Matrix> {
    interp1_impl(x, y, xi, method, Outside::Extrapolate)
}

fn grid_vector(g: &Matrix, len: usize, along_rows: bool, what: &str) -> Result<Vec<f64>> {
    let v: Vec<f64> = if is_vector(g) {
        g.iter().copied().collect()
    } else if along_rows {
        g.row(0).to_vec()
    } else {
        g.column(0).to_vec()
    };
    if v.len() != len {
        return Err(Error::new(format!("interp2: {what} must match the size of Z")));
    }
    Ok(v)
}

/// Octave `interp2(X, Y, Z, XI, YI, method[, extrap])` on a rectangular grid.
///
/// `X` (length `columns(Z)`) and `Y` (length `rows(Z)`) are vectors or
/// `meshgrid` matrices; decreasing grids are flipped. If `XI` and `YI` are
/// vectors of different sizes they are expanded with `meshgrid` (result
/// `numel(YI) x numel(XI)`), otherwise they must have equal size. Methods:
/// `"linear"` (bilinear: `(1-t)(1-u) z00 + t(1-u) z01 + (1-t)u z10 + t u z11`),
/// `"nearest"`, and the tensor-product `"pchip"`/`"cubic"` and `"spline"`
/// (1-D interpolation along x for every row, then along y). Queries outside
/// the grid give `extrap` (default `NaN`).
pub fn interp2_method(
    x: &Matrix,
    y: &Matrix,
    z: &Matrix,
    xi: &Matrix,
    yi: &Matrix,
    method: &str,
    extrap: Option<f64>,
) -> Result<Matrix> {
    let method_name = method;
    let method = parse_method("interp2", method_name)?;
    if matches!(method, Method::Previous | Method::Next) {
        let method = method_name;
        return Err(Error::new(format!("interp2: invalid METHOD '{method}'")));
    }
    let (nr, nc) = z.dim();
    if nr < 2 || nc < 2 {
        return Err(Error::new("interp2: Z must be at least 2-by-2"));
    }
    let mut xv = grid_vector(x, nc, true, "X")?;
    let mut yv = grid_vector(y, nr, false, "Y")?;
    let mut zz = z.clone();
    if xv[0] > xv[nc - 1] {
        xv.reverse();
        zz.invert_axis(ndarray::Axis(1));
    }
    if yv[0] > yv[nr - 1] {
        yv.reverse();
        zz.invert_axis(ndarray::Axis(0));
    }
    if xv.iter().chain(&yv).any(|v| v.is_nan()) || xv.windows(2).any(|w| w[1] <= w[0]) || yv.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::new("interp2: X and Y must be strictly monotonic"));
    }
    let (qx, qy) = if is_vector(xi) && is_vector(yi) && xi.dim() != yi.dim() {
        let (a, b): (Vec<f64>, Vec<f64>) = (xi.iter().copied().collect(), yi.iter().copied().collect());
        (
            Matrix::from_shape_fn((b.len(), a.len()), |(_, j)| a[j]),
            Matrix::from_shape_fn((b.len(), a.len()), |(i, _)| b[i]),
        )
    } else if xi.dim() == yi.dim() {
        (xi.clone(), yi.clone())
    } else {
        return Err(Error::new("interp2: XI and YI must be matrices of equal size"));
    };
    let fill = extrap.unwrap_or(f64::NAN);
    let row_pp = match method {
        Method::Pchip => Some(pchip_series(&xv, &zz.rows().into_iter().map(|r| r.to_vec()).collect::<Vec<_>>())),
        Method::Spline => Some(spline_series(&xv, &zz.rows().into_iter().map(|r| r.to_vec()).collect::<Vec<_>>(), None)?),
        _ => None,
    };
    let locate = |g: &[f64], v: f64| -> (usize, f64) {
        let i = g[1..g.len() - 1].partition_point(|&b| b <= v);
        (i, (v - g[i]) / (g[i + 1] - g[i]))
    };
    let nearest = |g: &[f64], v: f64| g.windows(2).take_while(|w| 0.5 * (w[0] + w[1]) <= v).count();
    let mut out = Matrix::zeros(qx.dim());
    for ((idx, &px), &py) in qx.indexed_iter().zip(qy.iter()) {
        if px.is_nan() || py.is_nan() {
            out[idx] = f64::NAN;
            continue;
        }
        if px < xv[0] || px > xv[nc - 1] || py < yv[0] || py > yv[nr - 1] {
            out[idx] = fill;
            continue;
        }
        out[idx] = match method {
            Method::Nearest => zz[[nearest(&yv, py), nearest(&xv, px)]],
            Method::Linear => {
                let (j, t) = locate(&xv, px);
                let (i, u) = locate(&yv, py);
                let mut v = 0.0;
                for (di, wu) in [(0, 1.0 - u), (1, u)] {
                    for (dj, wt) in [(0, 1.0 - t), (1, t)] {
                        let w = wu * wt;
                        if w != 0.0 {
                            v += w * zz[[i + di, j + dj]];
                        }
                    }
                }
                v
            }
            _ => {
                let pp = row_pp.as_ref().map_or_else(|| unreachable!(), |p| p);
                let colvals: Vec<f64> = (0..nr).map(|r| pp.eval(px, r)).collect();
                let inner = if method == Method::Pchip {
                    pchip_series(&yv, &[colvals])
                } else {
                    spline_series(&yv, &[colvals], None)?
                };
                inner.eval(py, 0)
            }
        };
    }
    Ok(out)
}

fn index_grid(n: usize) -> Matrix {
    row((1..=n).map(|v| v as f64).collect())
}

/// Octave `interp2(Z, XI, YI)`: [`interp2_method`] on the grid `X = 1:columns(Z)`,
/// `Y = 1:rows(Z)` with bilinear interpolation.
pub fn interp2_index(z: &Matrix, xi: &Matrix, yi: &Matrix, method: &str) -> Result<Matrix> {
    interp2_method(&index_grid(z.ncols()), &index_grid(z.nrows()).t().to_owned(), z, xi, yi, method, None)
}

/// Octave `interp2(Z, n)`: refines the grid by inserting `2^n - 1` points
/// between samples (`XI = 1:2^-n:columns(Z)`, `YI = (1:2^-n:rows(Z))'`).
pub fn interp2_refine(z: &Matrix, n: usize, method: &str) -> Result<Matrix> {
    let step = 0.5f64.powi(n as i32);
    let grid = |m: usize| row((0..=((m - 1) << n)).map(|k| 1.0 + k as f64 * step).collect());
    if z.nrows() < 2 || z.ncols() < 2 {
        return Err(Error::new("interp2: Z must be at least 2-by-2"));
    }
    interp2_index(z, &grid(z.ncols()), &grid(z.nrows()).t().to_owned(), method)
}

/// Octave `interpft(x, n[, dim])`: Fourier (band-limited) interpolation of the
/// periodic samples along `dim` (1 = columns, 2 = rows; default: 2 for a row
/// vector, else 1) to `n` equally spaced points.
///
/// With `m` input points the DFT `X_k / m` is zero-padded in the middle to
/// length `N = n * ceil(m/n)` (for even `m` the Nyquist term is split equally
/// between the positive and negative frequency), inverse transformed (scaled
/// by `N`) and every `ceil(m/n)`-th sample is kept. The real part is returned.
pub fn interpft(x: &Matrix, n: usize, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or(if x.nrows() == 1 { 2 } else { 1 });
    if !(dim == 1 || dim == 2) {
        return Err(Error::new("interpft: DIM must be 1 or 2"));
    }
    if n == 0 {
        return Err(Error::new("interpft: N must be a positive integer"));
    }
    let data = if dim == 1 { x.clone() } else { x.t().to_owned() };
    let m = data.nrows();
    if m == 0 {
        return Ok(if dim == 1 { Matrix::zeros((n, x.ncols())) } else { Matrix::zeros((x.nrows(), n)) });
    }
    let inc = m.div_ceil(n);
    let big = n * inc;
    let k0 = m.div_ceil(2);
    let tau = std::f64::consts::TAU;
    let mut out = Matrix::zeros((n, data.ncols()));
    for c in 0..data.ncols() {
        let xs = data.column(c);
        let spec: Vec<Cx> = (0..m)
            .map(|k| {
                let s = xs.iter().enumerate().fold(Cx::ZERO, |acc, (j, &v)| {
                    let a = -tau * ((j * k) % m) as f64 / m as f64;
                    acc + Cx::new(v * a.cos(), v * a.sin())
                });
                Cx::new(s.re / m as f64, s.im / m as f64)
            })
            .collect();
        let mut zs = vec![Cx::ZERO; big];
        zs[..k0].copy_from_slice(&spec[..k0]);
        for t in k0..m {
            zs[big - m + t] = spec[t];
        }
        if m % 2 == 0 && big > m {
            let half = Cx::new(spec[k0].re / 2.0, spec[k0].im / 2.0);
            zs[k0] = half;
            zs[big - m + k0] = half;
        }
        for j in 0..n {
            let jj = j * inc;
            let v = zs.iter().enumerate().fold(0.0, |acc, (k, z)| {
                let a = tau * ((jj * k) % big) as f64 / big as f64;
                acc + z.re * a.cos() - z.im * a.sin()
            });
            out[[j, c]] = v;
        }
    }
    Ok(if dim == 1 { out } else { out.t().to_owned() })
}

/// Octave `[num, den] = padecoef(T, N)`: the order-`(N, N)` Padé approximant of
/// the time delay `exp(-s T)`. With `c_k = (2N-k)! N! / ((2N)! k! (N-k)!)`,
/// `num(s) = sum_k c_k (-s T)^k` and `den(s) = sum_k c_k (s T)^k`; both are row
/// vectors in descending powers of `s`, normalized so that `den(1) = 1`
/// (no normalization when `T = 0`).
pub fn padecoef(t: f64, n: usize) -> Result<(Matrix, Matrix)> {
    if !(t.is_finite() && t >= 0.0) {
        return Err(Error::new("padecoef: T must be a non-negative scalar"));
    }
    let mut c = vec![1.0; n + 1];
    for k in 0..n {
        c[k + 1] = c[k] * (n - k) as f64 / ((2 * n - k) as f64 * (k + 1) as f64);
    }
    let mut num = vec![0.0; n + 1];
    let mut den = vec![0.0; n + 1];
    for k in 0..=n {
        let tk = t.powi(k as i32);
        num[n - k] = c[k] * tk * if k % 2 == 1 { -1.0 } else { 1.0 };
        den[n - k] = c[k] * tk;
    }
    let lead = den[0];
    if lead != 0.0 {
        num.iter_mut().for_each(|v| *v /= lead);
        den.iter_mut().for_each(|v| *v /= lead);
    }
    Ok((row(num), row(den)))
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

fn check(name: &str, args: &[Matrix], nargout: usize, nargs: std::ops::RangeInclusive<usize>, maxout: usize) -> Result<()> {
    if !nargs.contains(&args.len()) {
        return Err(Error::new(format!("Invalid call to {name}")));
    }
    if nargout > maxout {
        return Err(Error::new(format!("{name}: function called with too many outputs")));
    }
    Ok(())
}

/// Name-based dispatch for the numeric-only call forms of this module; returns
/// `Ok(None)` for names (or call forms) handled elsewhere.
///
/// Handled: `roots(p)`, `poly(A)`, `[m, i] = mpoles(p[, tol[, reorder]])`,
/// `polygcd(b, a[, tol])`, `[r, p, k, e] = residue(b, a)`,
/// `[b, a] = residue(r, p, k[, e])`, `conv2(A, B)`, `conv2(v1, v2, M)`,
/// `convn(A, B)`, `spline(x, y, xi)`, `pchip(x, y, xi)`, `interp1(y, xi)`,
/// `interp1(x, y, xi, extrapval)`, `interp2(Z)`, `interp2(Z, n)`,
/// `interp2(Z, XI, YI)`, `interp2(X, Y, Z, XI, YI)`, `interpft(x, n[, dim])`
/// and `[num, den] = padecoef(T[, N])`.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let one = |m: Matrix| Ok(Some(vec![m]));
    match name {
        "roots" => {
            check(name, args, nargout, 1..=1, 1)?;
            one(roots(&args[0])?)
        }
        "poly" => {
            check(name, args, nargout, 1..=1, 1)?;
            one(poly(&args[0])?)
        }
        "mpoles" => {
            check(name, args, nargout, 1..=3, 2)?;
            let tol = match args.get(1) {
                Some(t) if !t.is_empty() => scalar_arg(t, name, "TOL")?,
                _ => 0.001,
            };
            let reorder = match args.get(2) {
                Some(r) if !r.is_empty() => crate::is_true(r),
                _ => true,
            };
            let (m, i) = mpoles(&args[0], tol, reorder)?;
            Ok(Some(vec![m, i]))
        }
        "polygcd" => {
            check(name, args, nargout, 2..=3, 1)?;
            let tol = match args.get(2) {
                Some(t) => scalar_arg(t, name, "TOL")?,
                None => f64::EPSILON.sqrt(),
            };
            one(polygcd(&args[0], &args[1], tol)?)
        }
        "residue" => {
            if args.len() == 2 {
                check(name, args, nargout, 2..=2, 4)?;
                let (r, p, k, e) = residue(&args[0], &args[1])?;
                Ok(Some(vec![r, p, k, e]))
            } else {
                check(name, args, nargout, 3..=4, 2)?;
                let (b, a) = residue_inverse(&args[0], &args[1], &args[2])?;
                Ok(Some(vec![b, a]))
            }
        }
        "conv2" => {
            check(name, args, nargout, 2..=3, 1)?;
            if args.len() == 3 {
                one(conv2_separable(&args[0], &args[1], &args[2], "full")?)
            } else {
                one(conv2_shape(&args[0], &args[1], "full")?)
            }
        }
        "convn" => {
            check(name, args, nargout, 2..=2, 1)?;
            one(conv2_shape(&args[0], &args[1], "full")?)
        }
        "spline" | "pchip" => {
            if args.len() == 2 {
                return Ok(None);
            }
            check(name, args, nargout, 3..=3, 1)?;
            one(if name == "spline" { spline(&args[0], &args[1], &args[2])? } else { pchip(&args[0], &args[1], &args[2])? })
        }
        "interp1" => match args.len() {
            2 => {
                check(name, args, nargout, 2..=2, 1)?;
                let y = &args[0];
                let n = if is_vector(y) { y.len() } else { y.nrows() };
                one(interp1_method(&index_grid(n), y, &args[1], "linear", None)?)
            }
            4 => {
                check(name, args, nargout, 4..=4, 1)?;
                let e = scalar_arg(&args[3], name, "EXTRAP")?;
                one(interp1_method(&args[0], &args[1], &args[2], "linear", Some(e))?)
            }
            _ => Ok(None),
        },
        "interp2" => {
            check(name, args, nargout, 1..=5, 1)?;
            one(match args.len() {
                1 => interp2_refine(&args[0], 1, "linear")?,
                2 => interp2_refine(&args[0], count_arg(&args[1], name, "N")?, "linear")?,
                3 => interp2_index(&args[0], &args[1], &args[2], "linear")?,
                5 => interp2_method(&args[0], &args[1], &args[2], &args[3], &args[4], "linear", None)?,
                _ => return Err(Error::new(format!("Invalid call to {name}"))),
            })
        }
        "interpft" => {
            check(name, args, nargout, 2..=3, 1)?;
            let n = count_arg(&args[1], name, "N")?;
            let dim = args.get(2).map(|d| count_arg(d, name, "DIM")).transpose()?;
            one(interpft(&args[0], n, dim)?)
        }
        "padecoef" => {
            check(name, args, nargout, 1..=2, 2)?;
            let t = scalar_arg(&args[0], name, "T")?;
            let n = args.get(1).map(|v| count_arg(v, name, "N")).transpose()?.unwrap_or(1);
            let (num, den) = padecoef(t, n)?;
            Ok(Some(vec![num, den]))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn close(a: &Matrix, b: &Matrix, tol: f64) {
        assert_eq!(a.dim(), b.dim(), "{a} vs {b}");
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() <= tol || (x.is_nan() && y.is_nan()), "{a} vs {b}");
        }
    }

    #[test]
    fn roots_and_poly() {
        close(&roots(&row(vec![1.0, -3.0, 2.0])).unwrap(), &col(vec![2.0, 1.0]), 1e-12);
        close(&roots(&row(vec![0.0, 1.0, -1.0, 0.0])).unwrap(), &col(vec![1.0, 0.0]), 1e-12);
        assert!(roots(&row(vec![1.0, 0.0, 1.0])).is_err());
        let (re, im) = roots_complex(&row(vec![1.0, 0.0, 1.0])).unwrap();
        assert!(re.iter().all(|x| x.abs() < 1e-12));
        let mut im = im;
        im.sort_by(f64::total_cmp);
        assert!((im[0] + 1.0).abs() < 1e-12 && (im[1] - 1.0).abs() < 1e-12);
        close(&poly(&row(vec![1.0, 2.0])).unwrap(), &row(vec![1.0, -3.0, 2.0]), 0.0);
        close(&poly(&array![[1.0, 2.0], [3.0, 4.0]]).unwrap(), &row(vec![1.0, -5.0, -2.0]), 1e-12);
        close(&poly_from_roots(&[0.0, 0.0], &[1.0, -1.0]).unwrap(), &row(vec![1.0, 0.0, 1.0]), 0.0);
        assert!(poly_from_roots(&[0.0], &[1.0]).is_err());
    }

    #[test]
    fn mpoles_and_polygcd() {
        let (m, i) = mpoles(&row(vec![2.0, 3.0, 1.0, 1.0, 2.0]), 0.001, true).unwrap();
        close(&m, &col(vec![1.0, 1.0, 2.0, 1.0, 2.0]), 0.0);
        close(&i, &col(vec![2.0, 1.0, 5.0, 3.0, 4.0]), 0.0);
        let g = polygcd(&poly(&row(vec![1.0, 2.0, 3.0])).unwrap(), &poly(&row(vec![2.0, 3.0, 4.0])).unwrap(), 1e-8).unwrap();
        close(&g, &row(vec![1.0, -5.0, 6.0]), 1e-8);
    }

    #[test]
    fn residue_forward_and_inverse() {
        let (r, p, k, e) = residue(&row(vec![1.0]), &row(vec![1.0, 3.0, 2.0])).unwrap();
        close(&r, &col(vec![-1.0, 1.0]), 1e-12);
        close(&p, &col(vec![-2.0, -1.0]), 1e-12);
        assert!(k.is_empty());
        close(&e, &col(vec![1.0, 1.0]), 0.0);
        // (x^2 + 1) / (x - 1)^2 = 1 + 2/(x-1) + 2/(x-1)^2
        let (r, p, k, e) = residue(&row(vec![1.0, 0.0, 1.0]), &row(vec![1.0, -2.0, 1.0])).unwrap();
        close(&r, &col(vec![2.0, 2.0]), 1e-6);
        close(&p, &col(vec![1.0, 1.0]), 1e-6);
        close(&k, &row(vec![1.0]), 1e-12);
        close(&e, &col(vec![1.0, 2.0]), 0.0);
        let (b, a) = residue_inverse(&r, &p, &k).unwrap();
        close(&b, &row(vec![1.0, 0.0, 1.0]), 1e-6);
        close(&a, &row(vec![1.0, -2.0, 1.0]), 1e-6);
    }

    #[test]
    fn conv2_shapes() {
        let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let b = array![[1.0, 1.0], [1.0, 1.0]];
        let full = conv2_shape(&a, &b, "full").unwrap();
        assert_eq!(full.dim(), (4, 4));
        assert_eq!(full[[1, 1]], 12.0);
        close(&conv2_shape(&a, &b, "same").unwrap(), &array![[12.0, 16.0, 9.0], [24.0, 28.0, 15.0], [15.0, 17.0, 9.0]], 0.0);
        close(&conv2_shape(&a, &b, "valid").unwrap(), &array![[12.0, 16.0], [24.0, 28.0]], 0.0);
        assert!(conv2_shape(&a, &b, "bogus").is_err());
        close(&conv2_separable(&row(vec![1.0, 1.0]), &row(vec![1.0, 1.0]), &a, "full").unwrap(), &full, 0.0);
    }

    #[test]
    fn spline_reproduces_cubic() {
        let f = |x: f64| x * x * x - 2.0 * x + 1.0;
        let x = row(vec![0.0, 0.5, 1.5, 2.0, 3.0]);
        let y = x.mapv(f);
        let xi = row(vec![-0.5, 0.2, 1.0, 2.7, 3.5]);
        close(&spline(&x, &y, &xi).unwrap(), &xi.mapv(f), 1e-10);
        // complete spline with exact end slopes also reproduces it
        let df = |x: f64| 3.0 * x * x - 2.0;
        let yc = crate::hcat(&[scalar(df(0.0)), y.clone(), scalar(df(3.0))]).unwrap();
        close(&spline(&x, &yc, &xi).unwrap(), &xi.mapv(f), 1e-10);
        // three points: interpolating parabola
        let pp = spline_pp(&row(vec![0.0, 1.0, 2.0]), &row(vec![0.0, 1.0, 4.0])).unwrap();
        assert_eq!((pp.pieces(), pp.order), (1, 3));
        close(&ppval(&pp, &scalar(1.5)), &scalar(2.25), 1e-12);
    }

    #[test]
    fn pchip_is_monotone() {
        let x = row(vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let y = row(vec![0.0, 0.1, 0.2, 5.0, 5.1]);
        let xi = crate::linspace(0.0, 4.0, 201);
        let yi = pchip(&x, &y, &xi).unwrap();
        assert!(yi.iter().zip(yi.iter().skip(1)).all(|(a, b)| b >= a));
        close(&pchip(&x, &y, &x).unwrap(), &y, 1e-12);
    }

    #[test]
    fn interp1_methods() {
        let x = row(vec![1.0, 2.0, 3.0]);
        let y = row(vec![10.0, 20.0, 40.0]);
        let xi = row(vec![0.0, 1.5, 2.5, 3.0, 4.0]);
        let nan = f64::NAN;
        close(&interp1_method(&x, &y, &xi, "linear", None).unwrap(), &row(vec![nan, 15.0, 30.0, 40.0, nan]), 1e-12);
        close(&interp1_method(&x, &y, &xi, "nearest", Some(0.0)).unwrap(), &row(vec![0.0, 20.0, 40.0, 40.0, 0.0]), 0.0);
        close(&interp1_method(&x, &y, &xi, "previous", None).unwrap(), &row(vec![nan, 10.0, 20.0, 40.0, nan]), 0.0);
        close(&interp1_method(&x, &y, &xi, "next", None).unwrap(), &row(vec![nan, 20.0, 40.0, 40.0, nan]), 0.0);
        close(&interp1_method_extrap(&x, &y, &xi, "linear").unwrap(), &row(vec![0.0, 15.0, 30.0, 40.0, 60.0]), 1e-12);
        let sp = interp1_method(&x, &y, &row(vec![2.5]), "spline", None).unwrap();
        close(&sp, &spline(&x, &y, &scalar(2.5)).unwrap(), 1e-12);
        let ym = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        close(&interp1_method(&x, &ym, &row(vec![1.5, 2.5]), "pchip", None).unwrap(), &array![[2.0, 3.0], [4.0, 5.0]], 1e-12);
        assert!(interp1_method(&x, &y, &xi, "bogus", None).is_err());
    }

    #[test]
    fn interp2_bilinear() {
        let z = array![[1.0, 2.0], [3.0, 4.0]];
        close(&interp2_index(&z, &scalar(1.5), &scalar(1.5), "linear").unwrap(), &scalar(2.5), 1e-12);
        let out = dispatch("interp2", &[row(vec![0.0, 10.0]), row(vec![0.0, 1.0]), z.clone(), row(vec![5.0, 10.0, 11.0]), col(vec![0.0, 0.5])], 1)
            .unwrap()
            .unwrap();
        close(&out[0], &array![[1.5, 2.0, f64::NAN], [2.5, 3.0, f64::NAN]], 1e-12);
        assert_eq!(interp2_refine(&z, 1, "linear").unwrap().dim(), (3, 3));
        close(&interp2_index(&z, &scalar(1.4), &scalar(1.6), "nearest").unwrap(), &scalar(3.0), 0.0);
        let zz = Matrix::from_shape_fn((4, 4), |(i, j)| (i * i) as f64 + (j * j * j) as f64);
        let s = interp2_index(&zz, &scalar(2.5), &scalar(3.5), "spline").unwrap();
        close(&s, &scalar(2.5 * 2.5 + 1.5f64.powi(3)), 1e-10);
    }

    #[test]
    fn pp_derivative_and_integral() {
        let x = row(vec![0.0, 1.0, 2.0, 4.0]);
        let y = row(vec![1.0, 3.0, 2.0, 5.0]);
        let pp = spline_pp(&x, &y).unwrap();
        let back = ppder(&ppint(&pp, 2.0), 1);
        let xi = crate::linspace(-1.0, 5.0, 13);
        close(&ppval(&back, &xi), &ppval(&pp, &xi), 1e-12);
        let int = ppint(&pp, 2.0);
        close(&ppval(&int, &scalar(0.0)), &scalar(2.0), 1e-12);
        // continuity of the integral at interior breaks
        for &b in &[1.0, 2.0] {
            let l = ppval(&int, &scalar(b - 1e-9))[[0, 0]];
            let r = ppval(&int, &scalar(b))[[0, 0]];
            assert!((l - r).abs() < 1e-7);
        }
        let mk = mkpp(&[0.0, 1.0, 2.0], &array![[1.0, 0.0], [2.0, 1.0]], 1).unwrap();
        close(&ppval(&mk, &row(vec![0.5, 1.5])), &row(vec![0.5, 2.0]), 1e-12);
        let (b, c, n, k, d) = unmkpp(&mk);
        assert_eq!((b.len(), c.dim(), n, k, d), (3, (2, 2), 2, 2, 1));
        assert_eq!(ppder(&mk, 3).order, 1);
    }

    #[test]
    fn interpft_and_padecoef() {
        let x = row((0..4).map(|k| (std::f64::consts::TAU * k as f64 / 4.0).cos()).collect());
        let y = interpft(&x, 8, None).unwrap();
        let expect = row((0..8).map(|k| (std::f64::consts::TAU * k as f64 / 8.0).cos()).collect());
        close(&y, &expect, 1e-12);
        let (n, d) = padecoef(1.0, 2).unwrap();
        close(&n, &row(vec![1.0, -6.0, 12.0]), 1e-12);
        close(&d, &row(vec![1.0, 6.0, 12.0]), 1e-12);
    }

    #[test]
    fn dispatch_forms() {
        assert!(dispatch("polyval", &[row(vec![1.0]), scalar(1.0)], 1).unwrap().is_none());
        assert!(dispatch("interp1", &[row(vec![1.0, 2.0]), row(vec![1.0, 2.0]), scalar(1.5)], 1).unwrap().is_none());
        assert!(dispatch("spline", &[row(vec![1.0, 2.0]), row(vec![1.0, 2.0])], 1).unwrap().is_none());
        let r = dispatch("interp1", &[row(vec![1.0, 2.0]), row(vec![1.0, 2.0]), scalar(3.0), scalar(-1.0)], 1).unwrap().unwrap();
        assert_eq!(r[0][[0, 0]], -1.0);
        assert_eq!(dispatch("roots", &[], 1).unwrap_err().0, "Invalid call to roots");
        assert_eq!(dispatch("roots", &[row(vec![1.0, 1.0])], 2).unwrap_err().0, "roots: function called with too many outputs");
    }
}
