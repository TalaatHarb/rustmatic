//! Complex matrices, stored as a pair of equally shaped real matrices.

use crate::{Error, Matrix, Result, ops};

#[derive(Debug, Clone, PartialEq)]
pub struct CMatrix {
    pub re: Matrix,
    pub im: Matrix,
}

fn zip(a: &Matrix, b: &Matrix, f: impl Fn(f64, f64) -> f64) -> Matrix {
    ndarray::Zip::from(a).and(b).map_collect(|&x, &y| f(x, y))
}

impl CMatrix {
    /// Pairs real and imaginary parts; a scalar part is expanded to the other part's shape.
    pub fn new(re: Matrix, im: Matrix) -> Result<Self> {
        match (re.dim() == im.dim(), re.len() == 1, im.len() == 1) {
            (true, ..) => Ok(Self { re, im }),
            (_, true, _) => Ok(Self { im: im.clone(), re: Matrix::from_elem(im.dim(), re[[0, 0]]) }),
            (_, _, true) => Ok(Self { re: re.clone(), im: Matrix::from_elem(re.dim(), im[[0, 0]]) }),
            _ => Err(Error::new("complex: dimension mismatch")),
        }
    }

    /// Constructs a real-only complex matrix with every imaginary entry set to zero.
    pub fn from_real(re: Matrix) -> Self {
        let im = Matrix::zeros(re.dim());
        Self { re, im }
    }

    /// Creates a 1x1 complex scalar `re + im*i`.
    pub fn scalar(re: f64, im: f64) -> Self {
        Self { re: crate::scalar(re), im: crate::scalar(im) }
    }

    /// Returns the matrix dimensions as `(rows, columns)`.
    pub fn dim(&self) -> (usize, usize) {
        self.re.dim()
    }

    /// True when every imaginary part is zero, so the value can be narrowed to a real matrix.
    pub fn is_real(&self) -> bool {
        self.im.iter().all(|&x| x == 0.0)
    }

    fn map2(&self, f: impl Fn(f64, f64) -> (f64, f64)) -> Self {
        let mut out = Self::from_real(Matrix::zeros(self.dim()));
        for ((idx, &r), &i) in self.re.indexed_iter().zip(self.im.iter()) {
            let (a, b) = f(r, i);
            out.re[idx] = a;
            out.im[idx] = b;
        }
        out
    }

    /// Negates the complex value elementwise: `-z = -re - im*i`.
    pub fn neg(&self) -> Self {
        Self { re: ops::neg(&self.re), im: ops::neg(&self.im) }
    }

    /// Computes the complex conjugate `conj(z) = re - im*i`.
    pub fn conj(&self) -> Self {
        Self { re: self.re.clone(), im: ops::neg(&self.im) }
    }

    /// Plain transpose (`.'`).
    pub fn transpose(&self) -> Self {
        Self { re: ops::transpose(&self.re), im: ops::transpose(&self.im) }
    }

    /// Conjugate transpose (`'`).
    pub fn ctranspose(&self) -> Self {
        self.transpose().conj()
    }

    /// Returns the magnitude `|z| = hypot(re, im)` elementwise.
    pub fn abs(&self) -> Matrix {
        zip(&self.re, &self.im, f64::hypot)
    }

    /// Returns the principal argument `angle(z) = atan2(im, re)` in radians.
    pub fn angle(&self) -> Matrix {
        zip(&self.im, &self.re, f64::atan2)
    }

    /// Applies Euler's formula elementwise: `exp(re + im*i) = exp(re)*(cos(im) + i*sin(im))`.
    pub fn exp(&self) -> Self {
        self.map2(|r, i| (r.exp() * i.cos(), r.exp() * i.sin()))
    }

    /// Applies the principal complex logarithm:
    /// `log(z) = log(|z|) + i*arg(z)`, with `arg(z) = atan2(im, re)`.
    pub fn log(&self) -> Self {
        self.map2(|r, i| (r.hypot(i).ln(), i.atan2(r)))
    }

    /// Applies the principal square root, satisfying `sqrt(z)^2 = z`.
    pub fn sqrt(&self) -> Self {
        self.map2(|r, i| {
            let m = r.hypot(i);
            let re = ((m + r) / 2.0).sqrt();
            let im = ((m - r) / 2.0).sqrt();
            (re, if i < 0.0 { -im } else { im })
        })
    }

    /// Elementwise `self .^ rhs`. Integer exponents use repeated multiplication so results stay exact.
    pub fn epow(&self, rhs: &Self) -> Result<Self> {
        let pick = |a: &Matrix, b: &Matrix, left: bool| ops::broadcast(a, b, "^", move |x, y| if left { x } else { y });
        let (ar, ai) = (pick(&self.re, &rhs.re, true)?, pick(&self.im, &rhs.re, true)?);
        let (br, bi) = (pick(&self.re, &rhs.re, false)?, pick(&self.re, &rhs.im, false)?);
        let mut out = Self::from_real(Matrix::zeros(ar.dim()));
        for (idx, &x) in ar.indexed_iter() {
            let (y, bre, bim) = (ai[idx], br[idx], bi[idx]);
            let (r, i) = if bim == 0.0 && bre.fract() == 0.0 && bre.abs() <= 1024.0 {
                let (mut acc, mut base, mut n) = ((1.0, 0.0), (x, y), bre.abs() as u32);
                let mul = |p: (f64, f64), q: (f64, f64)| (p.0 * q.0 - p.1 * q.1, p.0 * q.1 + p.1 * q.0);
                while n > 0 {
                    if n & 1 == 1 {
                        acc = mul(acc, base);
                    }
                    base = mul(base, base);
                    n >>= 1;
                }
                if bre < 0.0 {
                    let d = acc.0 * acc.0 + acc.1 * acc.1;
                    (acc.0 / d, -acc.1 / d)
                } else {
                    acc
                }
            } else if x == 0.0 && y == 0.0 {
                (if bre > 0.0 { 0.0 } else { f64::NAN }, 0.0)
            } else {
                let (lr, li) = (x.hypot(y).ln(), y.atan2(x));
                let (er, ei) = (bre * lr - bim * li, bre * li + bim * lr);
                (er.exp() * ei.cos(), er.exp() * ei.sin())
            };
            out.re[idx] = r;
            out.im[idx] = i;
        }
        Ok(out)
    }

    /// Elementwise mask of non-zero entries.
    pub fn nonzero(&self) -> Matrix {
        zip(&self.re, &self.im, |r, i| (r != 0.0 || i != 0.0) as u8 as f64)
    }
}

/// Adds complex matrices elementwise: `(re1 + re2) + i*(im1 + im2)`.
pub fn add(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    Ok(CMatrix { re: ops::add(&a.re, &b.re)?, im: ops::add(&a.im, &b.im)? })
}

/// Subtracts complex matrices elementwise: `(re1 - re2) + i*(im1 - im2)`.
pub fn sub(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    Ok(CMatrix { re: ops::sub(&a.re, &b.re)?, im: ops::sub(&a.im, &b.im)? })
}

/// Elementwise product.
pub fn emul(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    Ok(CMatrix {
        re: ops::sub(&ops::emul(&a.re, &b.re)?, &ops::emul(&a.im, &b.im)?)?,
        im: ops::add(&ops::emul(&a.re, &b.im)?, &ops::emul(&a.im, &b.re)?)?,
    })
}

/// Elementwise quotient `a ./ b`.
pub fn ediv(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    let num = emul(a, &b.conj())?;
    let den = ops::add(&ops::emul(&b.re, &b.re)?, &ops::emul(&b.im, &b.im)?)?;
    Ok(CMatrix { re: ops::ediv(&num.re, &den)?, im: ops::ediv(&num.im, &den)? })
}

/// Matrix product; a scalar operand degrades to elementwise multiplication.
pub fn mul(a: &CMatrix, b: &CMatrix) -> Result<CMatrix> {
    if a.re.len() == 1 || b.re.len() == 1 {
        return emul(a, b);
    }
    Ok(CMatrix {
        re: ops::sub(&ops::mul(&a.re, &b.re)?, &ops::mul(&a.im, &b.im)?)?,
        im: ops::add(&ops::mul(&a.re, &b.im)?, &ops::mul(&a.im, &b.re)?)?,
    })
}

/// `a == b` (or `a != b` when `negate`).
pub fn eq(a: &CMatrix, b: &CMatrix, negate: bool) -> Result<Matrix> {
    let both = ops::and(&ops::eq(&a.re, &b.re)?, &ops::eq(&a.im, &b.im)?)?;
    Ok(if negate { ops::not(&both) } else { both })
}

/// Horizontal (`axis == 1`) or vertical concatenation of complex matrices.
pub fn cat(parts: &[CMatrix], horizontal: bool) -> Result<CMatrix> {
    let res: Vec<Matrix> = parts.iter().map(|p| p.re.clone()).collect();
    let ims: Vec<Matrix> = parts.iter().map(|p| p.im.clone()).collect();
    if horizontal {
        Ok(CMatrix { re: crate::hcat(&res)?, im: crate::hcat(&ims)? })
    } else {
        Ok(CMatrix { re: crate::vcat(&res)?, im: crate::vcat(&ims)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row;

    fn c(re: Vec<f64>, im: Vec<f64>) -> CMatrix {
        CMatrix::new(row(re), row(im)).unwrap()
    }

    #[test]
    fn arithmetic() {
        let a = c(vec![1.0, 0.0], vec![2.0, 1.0]);
        let b = c(vec![3.0, 0.0], vec![-1.0, 1.0]);
        assert_eq!(emul(&a, &b).unwrap(), c(vec![5.0, -1.0], vec![5.0, 0.0]));
        let q = ediv(&emul(&a, &b).unwrap(), &b).unwrap();
        assert!((q.re[[0, 0]] - 1.0).abs() < 1e-12 && (q.im[[0, 0]] - 2.0).abs() < 1e-12);
        assert_eq!(a.ctranspose().dim(), (2, 1));
        assert_eq!(a.ctranspose().im[[0, 0]], -2.0);
    }

    #[test]
    fn functions() {
        let i = CMatrix::scalar(0.0, 1.0);
        let sq = i.epow(&CMatrix::scalar(2.0, 0.0)).unwrap();
        assert!((sq.re[[0, 0]] + 1.0).abs() < 1e-12 && sq.im[[0, 0]].abs() < 1e-12);
        let r = CMatrix::scalar(-4.0, 0.0).sqrt();
        assert!(r.re[[0, 0]].abs() < 1e-12 && (r.im[[0, 0]] - 2.0).abs() < 1e-12);
        assert_eq!(CMatrix::scalar(3.0, 4.0).abs()[[0, 0]], 5.0);
        let z = CMatrix::scalar(0.0, 0.0).epow(&CMatrix::scalar(2.0, 0.0)).unwrap();
        assert_eq!((z.re[[0, 0]], z.im[[0, 0]]), (0.0, 0.0));
        assert!(CMatrix::scalar(1.0, 0.0).is_real() && !i.is_real());
    }
}
