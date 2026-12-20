//! Additional real polynomial operations.
//!
//! Coefficients are ordered from highest to lowest power.

use crate::{Error, Matrix, Result, col, row, scalar};

fn vector(a: &Matrix, name: &str) -> Result<(Vec<f64>, bool)> {
    if a.is_empty() || (a.nrows() != 1 && a.ncols() != 1) {
        return Err(Error::new(format!("{name} must be a non-empty vector")));
    }
    let is_row = a.nrows() == 1;
    Ok((a.iter().copied().collect(), is_row))
}

fn oriented(values: Vec<f64>, is_row: bool) -> Matrix {
    if is_row { row(values) } else { col(values) }
}

/// Divides polynomial `y` by `a`, returning `(quotient, remainder)`.
///
/// Both inputs must be nonempty real coefficient vectors with finite entries;
/// the first coefficient of `a` must be nonzero. Leading zeros are not
/// removed. The remainder is padded to the length and oriented like `y`. The
/// quotient also follows `y`'s orientation, except that it is scalar zero
/// when `y` is shorter than `a`. In exact arithmetic,
/// `y = conv(a, quotient) + remainder`; floating-point roundoff applies.
/// Non-finite intermediate results are rejected.
pub fn deconv(y: &Matrix, a: &Matrix) -> Result<(Matrix, Matrix)> {
    let (dividend, is_row) = vector(y, "deconv: dividend")?;
    let (divisor, _) = vector(a, "deconv: divisor")?;
    if dividend.iter().chain(&divisor).any(|x| !x.is_finite()) {
        return Err(Error::new("deconv: coefficients must be finite"));
    }
    if divisor[0] == 0.0 {
        return Err(Error::new(
            "deconv: divisor leading coefficient must be nonzero",
        ));
    }
    if dividend.len() < divisor.len() {
        return Ok((scalar(0.0), y.clone()));
    }
    let quotient_len = dividend.len() - divisor.len() + 1;
    let mut remainder = dividend;
    let mut quotient = Vec::with_capacity(quotient_len);
    for i in 0..quotient_len {
        let coefficient = remainder[i] / divisor[0];
        if !coefficient.is_finite() {
            return Err(Error::new("deconv: non-finite intermediate result"));
        }
        quotient.push(coefficient);
        remainder[i] = 0.0;
        for j in 1..divisor.len() {
            remainder[i + j] -= coefficient * divisor[j];
            if !remainder[i + j].is_finite() {
                return Err(Error::new("deconv: non-finite intermediate result"));
            }
        }
    }
    Ok((oriented(quotient, is_row), oriented(remainder, is_row)))
}

/// Evaluates a real polynomial in a square matrix using matrix Horner steps.
///
/// For coefficients `[a, b, c]`, computes `a*X*X + b*X + c*I`.
/// The coefficient input may be a row or column vector, or any empty matrix
/// for the zero polynomial. `x` must be square, including the 0-by-0 case.
/// Non-finite inputs are rejected; intermediate arithmetic may still overflow.
pub fn polyvalm(p: &Matrix, x: &Matrix) -> Result<Matrix> {
    if x.nrows() != x.ncols() {
        return Err(Error::new(
            "polyvalm: second argument must be a square matrix",
        ));
    }
    let coefficients = if p.is_empty() {
        Vec::new()
    } else {
        vector(p, "polyvalm: polynomial coefficients")?.0
    };
    if coefficients.iter().chain(x.iter()).any(|v| !v.is_finite()) {
        return Err(Error::new("polyvalm: inputs must be finite"));
    }
    let n = x.nrows();
    let mut result = Matrix::zeros((n, n));
    if let Some((&first, rest)) = coefficients.split_first() {
        for i in 0..n {
            result[[i, i]] = first;
        }
        for &coefficient in rest {
            result = result.dot(x);
            for i in 0..n {
                result[[i, i]] += coefficient;
            }
        }
    }
    Ok(result)
}

/// Removes exactly zero leading coefficients from a nonempty vector.
///
/// The remaining coefficients retain the input orientation. An all-zero
/// polynomial becomes scalar zero. NaN is not treated as zero.
pub fn polyreduce(p: &Matrix) -> Result<Matrix> {
    let (coefficients, is_row) = vector(p, "polyreduce: coefficients")?;
    match coefficients.iter().position(|&x| x != 0.0) {
        Some(i) => Ok(oriented(coefficients[i..].to_vec(), is_row)),
        None => Ok(scalar(0.0)),
    }
}

/// Returns coefficients of `g(x) = p((x - mu[0]) / mu[1])`.
///
/// `p` must be a nonempty coefficient vector and `mu` a two-element vector;
/// the output is always a row vector of the same length as `p`. Finite inputs
/// and a nonzero scale are required; intermediate arithmetic may overflow.
pub fn polyaffine(p: &Matrix, mu: &Matrix) -> Result<Matrix> {
    let (coefficients, _) = vector(p, "polyaffine: polynomial coefficients")?;
    let (mu, _) = vector(mu, "polyaffine: mu")?;
    if mu.len() != 2 {
        return Err(Error::new("polyaffine: mu must be a two-element vector"));
    }
    if coefficients.iter().chain(&mu).any(|x| !x.is_finite()) {
        return Err(Error::new("polyaffine: inputs must be finite"));
    }
    if mu[1] == 0.0 {
        return Err(Error::new("polyaffine: scale must be nonzero"));
    }
    // Horner composition, in ascending degree order.
    let mut result = vec![coefficients[0]];
    for &coefficient in &coefficients[1..] {
        let mut next = vec![0.0; result.len() + 1];
        for (i, &value) in result.iter().enumerate() {
            next[i] += value * (-mu[0] / mu[1]);
            next[i + 1] += value / mu[1];
        }
        next[0] += coefficient;
        result = next;
    }
    result.reverse();
    Ok(row(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, polynomial};

    #[test]
    fn division_and_remainder_preserve_orientation() {
        let (q, r) = deconv(&col(vec![1.0, -3.0, 5.0, -3.0]), &row(vec![1.0, -1.0])).unwrap();
        assert_eq!(q, col(vec![1.0, -2.0, 3.0]));
        assert_eq!(r, col(vec![0.0, 0.0, 0.0, 0.0]));
        let (q, r) = deconv(&row(vec![3.0, 6.0, 9.0, 9.0]), &col(vec![1.0, 2.0, 3.0])).unwrap();
        assert_eq!(q, row(vec![3.0, 0.0]));
        assert_eq!(r, row(vec![0.0, 0.0, 0.0, 9.0]));
        let (q, r) = deconv(&col(vec![3.0, 6.0]), &row(vec![1.0, 2.0, 3.0])).unwrap();
        assert_eq!(q, scalar(0.0));
        assert_eq!(r, col(vec![3.0, 6.0]));
        let (q, r) = deconv(&row(vec![1.0, 2.0]), &scalar(2.0)).unwrap();
        assert_eq!(q, row(vec![0.5, 1.0]));
        assert_eq!(r, row(vec![0.0, 0.0]));
    }

    #[test]
    fn division_rejects_bad_inputs() {
        let matrix = array![[1.0, 2.0], [3.0, 4.0]];
        for divisor in [
            row(vec![]),
            row(vec![0.0]),
            row(vec![0.0, 1.0]),
            matrix.clone(),
            row(vec![f64::NAN]),
        ] {
            assert!(deconv(&scalar(1.0), &divisor).is_err());
        }
        assert!(deconv(&row(vec![]), &scalar(1.0)).is_err());
        assert!(deconv(&matrix, &scalar(1.0)).is_err());
        assert!(deconv(&scalar(f64::INFINITY), &scalar(1.0)).is_err());
        assert!(deconv(&scalar(f64::MAX), &scalar(0.5)).is_err());
    }

    #[test]
    fn matrix_polynomial_uses_matrix_products() {
        let x = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(
            polyvalm(&col(vec![1.0, 2.0, 3.0]), &x).unwrap(),
            array![[12.0, 14.0], [21.0, 33.0]]
        );
        assert_eq!(
            polyvalm(&scalar(5.0), &x).unwrap(),
            array![[5.0, 0.0], [0.0, 5.0]]
        );
        assert_eq!(
            polyvalm(&Matrix::zeros((0, 0)), &x).unwrap(),
            Matrix::zeros((2, 2))
        );
        assert_eq!(
            polyvalm(&row(vec![1.0, 2.0]), &Matrix::zeros((0, 0)))
                .unwrap()
                .dim(),
            (0, 0)
        );
        assert!(polyvalm(&x, &x).is_err());
        assert!(polyvalm(&scalar(1.0), &row(vec![1.0, 2.0])).is_err());
        assert!(polyvalm(&scalar(f64::NAN), &x).is_err());
        assert!(polyvalm(&scalar(1.0), &scalar(f64::INFINITY)).is_err());
    }

    #[test]
    fn reduction_keeps_orientation_and_exact_nonzeros() {
        assert_eq!(
            polyreduce(&col(vec![0.0, 0.0, 1.0, 0.0])).unwrap(),
            col(vec![1.0, 0.0])
        );
        assert_eq!(polyreduce(&row(vec![-0.0, 0.0])).unwrap(), scalar(0.0));
        assert!(polyreduce(&row(vec![0.0, f64::NAN])).unwrap()[[0, 0]].is_nan());
        assert!(polyreduce(&row(vec![])).is_err());
        assert!(polyreduce(&array![[1.0, 2.0], [3.0, 4.0]]).is_err());
    }

    #[test]
    fn affine_composition_and_validation() {
        let p = col(vec![2.0, 3.0, 4.0]);
        let g = polyaffine(&p, &col(vec![1.0, 2.0])).unwrap();
        assert_eq!(g, row(vec![0.5, 0.5, 3.0]));
        let x = row(vec![-2.0, 0.0, 3.0]);
        let transformed = x.mapv(|v| (v - 1.0) / 2.0);
        assert_eq!(
            polynomial::polyval(&g, &x).unwrap(),
            polynomial::polyval(&p, &transformed).unwrap()
        );
        assert_eq!(
            polyaffine(&scalar(7.0), &row(vec![1.0, 2.0])).unwrap(),
            scalar(7.0)
        );
        assert!(polyaffine(&row(vec![]), &row(vec![0.0, 1.0])).is_err());
        assert!(polyaffine(&p, &row(vec![0.0])).is_err());
        assert!(polyaffine(&p, &row(vec![0.0, 0.0])).is_err());
        assert!(polyaffine(&p, &row(vec![0.0, f64::INFINITY])).is_err());
    }
}
