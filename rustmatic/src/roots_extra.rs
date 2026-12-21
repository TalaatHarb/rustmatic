//! Root finding beyond `roots`: polynomial eigenvalue problems (`polyeig`) and related helpers.

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result};

/// Name-based dispatcher used by [crate::builtin::call]. Returns Ok(None) for names this
/// module does not implement.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let _ = (name, args, nargout);
    Ok(None)
}

fn cpart(m: &CMatrix, i: usize, j: usize) -> (f64, f64) {
    (m.re[[i, j]], m.im[[i, j]])
}

fn czeros(r: usize, c: usize) -> CMatrix {
    CMatrix::from_real(Matrix::zeros((r, c)))
}

fn well_conditioned(a: &CMatrix) -> Result<bool> {
    Ok(crate::decomp::cond(a)? < 1.0 / f64::EPSILON)
}

/// Octave `polyeig(C0, C1, ..., Cl)`: solves `(C0 + C1 λ + ... + Cl λ^l) x = 0` through the
/// companion linearisation `C x = λ D x` with `C = [0 I; -C0 ... -C(l-1)]` and
/// `D = blkdiag(I, Cl)`. Returns the `n*l` eigenvalues as a column and, when `vectors` is
/// set, the `n x n*l` eigenvectors, each column scaled so its largest-magnitude entry is 1.
/// Eigenvalues at infinity (singular `Cl`) are reported as `Inf`.
pub fn polyeig(coeffs: &[CMatrix], vectors: bool) -> Result<(CMatrix, Option<CMatrix>)> {
    if coeffs.len() < 2 {
        return Err(Error::new("Invalid call to polyeig"));
    }
    let n = coeffs[0].dim().0;
    for c in coeffs {
        let (r, k) = c.dim();
        if r != k {
            return Err(Error::new("polyeig: coefficients must be square matrices"));
        }
        if r != n {
            return Err(Error::new("polyeig: coefficients must have the same dimensions"));
        }
    }
    let l = coeffs.len() - 1;
    let size = n * l;
    if size == 0 {
        return Ok((czeros(0, 1), vectors.then(|| czeros(0, 0))));
    }
    let mut c = czeros(size, size);
    let mut d = czeros(size, size);
    for i in 0..n * (l - 1) {
        c.re[[i, i + n]] = 1.0;
        d.re[[i, i]] = 1.0;
    }
    for (k, ck) in coeffs[..l].iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                let (re, im) = cpart(ck, i, j);
                c.re[[n * (l - 1) + i, k * n + j]] = -re;
                c.im[[n * (l - 1) + i, k * n + j]] = -im;
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            let (re, im) = cpart(&coeffs[l], i, j);
            d.re[[n * (l - 1) + i, n * (l - 1) + j]] = re;
            d.im[[n * (l - 1) + i, n * (l - 1) + j]] = im;
        }
    }
    let (vals, vecs) = if well_conditioned(&d)? {
        let m = crate::decomp::solve(&d, &c)?;
        eig_of(&m, vectors)?
    } else {
        // Shift-and-invert: eigenvalues μ of (C - σD)⁻¹ D satisfy λ = σ + 1/μ.
        let shifts = [0.0, 1.618_033_988_749_895, -0.754_877_666_246_693, 2.718_281_828_459_045, -3.141_592_653_589_793];
        let mut found = None;
        for &s in &shifts {
            let shifted = crate::complex::sub(&c, &CMatrix { re: &d.re * s, im: &d.im * s })?;
            if well_conditioned(&shifted)? {
                found = Some((s, shifted));
                break;
            }
        }
        let Some((sigma, shifted)) = found else {
            return Err(Error::new("polyeig: matrix pencil is singular"));
        };
        let m = crate::decomp::solve(&shifted, &d)?;
        let (mut mu, v) = eig_of(&m, vectors)?;
        let scale = mu.abs().iter().fold(0.0_f64, |a, &b| a.max(b));
        for i in 0..size {
            let (re, im) = cpart(&mu, i, 0);
            let norm = re * re + im * im;
            if norm.sqrt() <= scale * f64::EPSILON * size as f64 {
                mu.re[[i, 0]] = f64::INFINITY;
                mu.im[[i, 0]] = 0.0;
            } else {
                mu.re[[i, 0]] = sigma + re / norm;
                mu.im[[i, 0]] = -im / norm;
            }
        }
        (mu, v)
    };
    let vecs = vecs.map(|v| normalize_columns(&v, n));
    Ok((vals, vecs))
}

fn eig_of(m: &CMatrix, vectors: bool) -> Result<(CMatrix, Option<CMatrix>)> {
    if vectors {
        let (v, d) = crate::decomp::eig(m)?;
        let k = d.dim().0;
        let mut vals = czeros(k, 1);
        for i in 0..k {
            vals.re[[i, 0]] = d.re[[i, i]];
            vals.im[[i, 0]] = d.im[[i, i]];
        }
        Ok((vals, Some(v)))
    } else {
        Ok((crate::decomp::eigenvalues(m)?, None))
    }
}

/// Keeps the top `n` rows and divides each column by its largest-magnitude entry.
fn normalize_columns(v: &CMatrix, n: usize) -> CMatrix {
    let cols = v.dim().1;
    let mut out = czeros(n, cols);
    for j in 0..cols {
        let mut best = (0.0, 0.0);
        let mut best_abs = -1.0;
        for i in 0..n {
            let (re, im) = cpart(v, i, j);
            let a = re.hypot(im);
            if a > best_abs {
                best_abs = a;
                best = (re, im);
            }
        }
        let norm = best.0 * best.0 + best.1 * best.1;
        for i in 0..n {
            let (re, im) = cpart(v, i, j);
            if norm == 0.0 {
                out.re[[i, j]] = re;
                out.im[[i, j]] = im;
            } else {
                out.re[[i, j]] = (re * best.0 + im * best.1) / norm;
                out.im[[i, j]] = (im * best.0 - re * best.1) / norm;
            }
        }
    }
    out
}

/// Octave `poly(A)` for complex `A` (a vector of roots or a square matrix). The coefficients
/// are made real when the roots with positive imaginary part are the conjugates of those with
/// negative imaginary part (as in Octave; up to a few ulps so computed root pairs qualify).
pub fn poly_cx(a: &CMatrix) -> Result<CMatrix> {
    let (r, c) = a.dim();
    if r.min(c) == 0 {
        return Ok(CMatrix::scalar(1.0, 0.0));
    }
    let (re, im): (Vec<f64>, Vec<f64>) = if r.min(c) == 1 {
        (a.re.iter().copied().collect(), a.im.iter().copied().collect())
    } else if r == c {
        let ev = crate::decomp::eigenvalues(a)?;
        (ev.re.iter().copied().collect(), ev.im.iter().copied().collect())
    } else {
        return Err(Error::new("poly: input must be a vector or a square matrix"));
    };
    let (yr, yi) = crate::poly_interp::poly_complex(&re, &im)?;
    let mut pos: Vec<(f64, f64)> = re.iter().zip(&im).filter(|(_, b)| **b > 0.0).map(|(&x, &y)| (x, y)).collect();
    let mut neg: Vec<(f64, f64)> = re.iter().zip(&im).filter(|(_, b)| **b < 0.0).map(|(&x, &y)| (x, -y)).collect();
    let key = |p: &(f64, f64), q: &(f64, f64)| p.partial_cmp(q).unwrap_or(std::cmp::Ordering::Equal);
    pos.sort_by(key);
    neg.sort_by(key);
    let paired = pos.len() == neg.len()
        && pos.iter().zip(&neg).all(|(p, q)| {
            let tol = 64.0 * f64::EPSILON * p.0.hypot(p.1).max(1.0);
            (p.0 - q.0).abs() <= tol && (p.1 - q.1).abs() <= tol
        });
    let im_row = if paired { vec![0.0; yi.len()] } else { yi };
    CMatrix::new(crate::row(yr), crate::row(im_row))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9 * (1.0 + b.abs())
    }

    fn sorted_re(m: &CMatrix) -> Vec<f64> {
        let mut v: Vec<f64> = m.re.iter().copied().collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    }

    #[test]
    fn polyeig_linear_problem() {
        let c0 = CMatrix::from_real(array![[8.0, 0.0], [0.0, 4.0]]);
        let c1 = CMatrix::from_real(array![[1.0, 0.0], [0.0, 1.0]]);
        let (z, v) = polyeig(&[c0, c1], true).unwrap();
        let vals = sorted_re(&z);
        assert!(close(vals[0], -8.0) && close(vals[1], -4.0));
        assert!(z.im.iter().all(|x| x.abs() < 1e-12));
        let v = v.unwrap();
        assert_eq!(v.dim(), (2, 2));
        for j in 0..2 {
            let maxabs = (0..2).map(|i| v.re[[i, j]].hypot(v.im[[i, j]])).fold(0.0, f64::max);
            assert!(close(maxabs, 1.0));
        }
    }

    #[test]
    fn polyeig_quadratic_matches_roots() {
        // Scalar quadratic 2 - 3λ + λ² has roots 1 and 2.
        let s = |x: f64| CMatrix::from_real(array![[x]]);
        let (z, _) = polyeig(&[s(2.0), s(-3.0), s(1.0)], false).unwrap();
        let vals = sorted_re(&z);
        assert!(close(vals[0], 1.0) && close(vals[1], 2.0));
        // Complex roots of 1 + λ²
        let (z, _) = polyeig(&[s(1.0), s(0.0), s(1.0)], false).unwrap();
        let mut im: Vec<f64> = z.im.iter().copied().collect();
        im.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(close(im[0], -1.0) && close(im[1], 1.0));
    }

    #[test]
    fn polyeig_singular_leading_coefficient_gives_infinite_eigenvalue() {
        let s = |x: f64| CMatrix::from_real(array![[x]]);
        let (z, _) = polyeig(&[s(2.0), s(1.0), s(0.0)], false).unwrap();
        let vals = sorted_re(&z);
        assert!(close(vals[0], -2.0));
        assert!(vals[1].is_infinite());
    }

    #[test]
    fn polyeig_validates_arguments() {
        let a = CMatrix::from_real(Matrix::zeros((2, 3)));
        let b = CMatrix::from_real(Matrix::zeros((2, 2)));
        let c = CMatrix::from_real(Matrix::zeros((3, 3)));
        assert_eq!(polyeig(&[a, b.clone()], false).unwrap_err().to_string(), "polyeig: coefficients must be square matrices");
        assert_eq!(polyeig(&[b, c], false).unwrap_err().to_string(), "polyeig: coefficients must have the same dimensions");
    }

    #[test]
    fn poly_of_conjugate_roots_is_real() {
        let r = CMatrix::new(array![[1.0, 1.0, 3.0]], array![[2.0, -2.0, 0.0]]).unwrap();
        let p = poly_cx(&r).unwrap();
        assert!(p.im.iter().all(|&x| x == 0.0));
        let expected = [1.0, -5.0, 11.0, -15.0];
        for (a, b) in p.re.iter().zip(expected) {
            assert!(close(*a, b));
        }
        let lone = CMatrix::new(array![[0.0]], array![[1.0]]).unwrap();
        let p = poly_cx(&lone).unwrap();
        assert_eq!(p.im, array![[0.0, -1.0]]);
    }
}