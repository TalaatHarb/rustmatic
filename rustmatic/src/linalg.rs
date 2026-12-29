//! Basic dense linear algebra via Gaussian elimination with partial pivoting.

use crate::{Error, Matrix, Result};

fn square(a: &Matrix, what: &str) -> Result<usize> {
    if a.nrows() != a.ncols() {
        return Err(Error::new(format!(
            "{what}: argument must be a square matrix"
        )));
    }
    Ok(a.nrows())
}

/// Returns the determinant of a square matrix, the signed volume scaling factor of the linear
/// map represented by `a`. A determinant of zero means the matrix is singular.
pub fn det(a: &Matrix) -> Result<f64> {
    let n = square(a, "det")?;
    let mut m = a.clone();
    let mut d = 1.0;
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| {
                m[[i, k]]
                    .abs()
                    .total_cmp(&m[[j, k]].abs())
                    .then_with(|| j.cmp(&i))
            })
            .unwrap();
        if m[[p, k]] == 0.0 {
            return Ok(0.0);
        }
        if p != k {
            for j in 0..n {
                m.swap((p, j), (k, j));
            }
            d = -d;
        }
        d *= m[[k, k]];
        for i in k + 1..n {
            let f = m[[i, k]] / m[[k, k]];
            for j in k..n {
                let v = m[[k, j]];
                m[[i, j]] -= f * v;
            }
        }
    }
    Ok(d)
}

/// Solves the square linear system `a * x = b` using partial-pivoted elimination.
pub fn solve(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    let n = square(a, "operator \\")?;
    if b.nrows() != n {
        return Err(Error::new(format!(
            "operator \\: nonconformant arguments (op1 is {}x{}, op2 is {}x{})",
            n,
            n,
            b.nrows(),
            b.ncols()
        )));
    }
    let mut m = a.clone();
    let mut x = b.clone();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| {
                m[[i, k]]
                    .abs()
                    .total_cmp(&m[[j, k]].abs())
                    .then_with(|| j.cmp(&i))
            })
            .unwrap();
        if m[[p, k]].abs() < 1e-14 {
            return Err(Error::new("matrix singular to machine precision"));
        }
        for j in 0..n {
            m.swap((p, j), (k, j));
        }
        for j in 0..x.ncols() {
            x.swap((p, j), (k, j));
        }
        for i in k + 1..n {
            let f = m[[i, k]] / m[[k, k]];
            for j in k..n {
                let v = m[[k, j]];
                m[[i, j]] -= f * v;
            }
            for j in 0..x.ncols() {
                let v = x[[k, j]];
                x[[i, j]] -= f * v;
            }
        }
    }
    for c in 0..x.ncols() {
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|j| m[[i, j]] * x[[j, c]]).sum();
            x[[i, c]] = (x[[i, c]] - s) / m[[i, i]];
        }
    }
    Ok(x)
}

/// Returns `a^-1`, the unique matrix satisfying `a * a^-1 = a^-1 * a = I` for nonsingular `a`.
pub fn inv(a: &Matrix) -> Result<Matrix> {
    let n = square(a, "inverse")?;
    solve(a, &Matrix::eye(n))
}

/// Returns the sum of the diagonal entries, `trace(A) = sum(A[i,i])`.
pub fn trace(a: &Matrix) -> Result<f64> {
    let n = square(a, "trace")?;
    Ok((0..n).map(|i| a[[i, i]]).sum())
}

/// Returns the vector Euclidean norm or matrix Frobenius norm:
/// `sqrt(sum(|x|^2))` over all entries.
pub fn norm(a: &Matrix) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Returns the inner product `sum(a[i] * b[i])` of two equally sized vectors.
pub fn dot(a: &Matrix, b: &Matrix) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::new("dot: sizes of X and Y must match"));
    }
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

/// Returns the 3-D cross product `a x b`. The result is perpendicular to both inputs and has
/// magnitude `|a||b|sin(theta)`.
pub fn cross(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.len() != 3 || b.len() != 3 {
        return Err(Error::new("cross: both X and Y must have 3 elements"));
    }
    let (x, y): (Vec<f64>, Vec<f64>) = (a.iter().copied().collect(), b.iter().copied().collect());
    let v = vec![
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    Ok(if a.nrows() == 1 {
        crate::row(v)
    } else {
        crate::col(v)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn determinant_and_inverse() {
        let a = array![[4.0, 7.0], [2.0, 6.0]];
        assert!((det(&a).unwrap() - 10.0).abs() < 1e-12);
        let p = a.dot(&inv(&a).unwrap());
        assert!((p - Matrix::eye(2)).iter().all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn singular_matrix_errors() {
        assert!(inv(&array![[1.0, 2.0], [2.0, 4.0]]).is_err());
    }

    #[test]
    fn cross_product() {
        let r = cross(
            &crate::row(vec![1.0, 0.0, 0.0]),
            &crate::row(vec![0.0, 1.0, 0.0]),
        )
        .unwrap();
        assert_eq!(r, crate::row(vec![0.0, 0.0, 1.0]));
    }
}
