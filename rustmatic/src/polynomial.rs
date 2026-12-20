//! Foundational real-polynomial operations over [`Matrix`].
//!
//! Polynomials use coefficient vectors in descending degree order, so
//! `[a, b, c]` represents `a*x^2 + b*x + c`. Coefficient inputs to
//! [`polyder`], [`polyint`], and [`polyval`] must be row or column vectors;
//! [`polyval`] accepts an arbitrary matrix of evaluation points and preserves
//! its shape. [`conv`] computes full, non-circular convolution of two vectors.
//! These helpers cover real coefficients only and do not implement polynomial
//! roots, division, or complex-valued evaluation.

use crate::{Error, Matrix, Result};

fn vector_values(a: &Matrix, name: &str) -> Result<(Vec<f64>, bool)> {
    let is_row = a.nrows() == 1;
    if !is_row && a.ncols() != 1 {
        return Err(Error::new(format!("{name} must be a vector")));
    }

    let values = if is_row {
        a.row(0).to_vec()
    } else {
        a.column(0).to_vec()
    };
    Ok((values, is_row))
}

fn make_vector(values: Vec<f64>, is_row: bool) -> Result<Matrix> {
    let len = values.len();
    let shape = if is_row { (1, len) } else { (len, 1) };
    Matrix::from_shape_vec(shape, values)
        .map_err(|_| Error::new("polynomial result dimensions are too large"))
}

/// Evaluates a polynomial at every element of `x` using Horner's method.
///
/// `p` contains coefficients in descending degree order and must be a row or
/// column vector. `x` may have any shape; the result has exactly that shape.
/// An empty coefficient array represents the zero polynomial and returns
/// zeros shaped like `x`. Non-finite real inputs follow normal IEEE arithmetic.
pub fn polyval(p: &Matrix, x: &Matrix) -> Result<Matrix> {
    if p.is_empty() {
        return Ok(Matrix::zeros(x.dim()));
    }
    let (coefficients, _) = vector_values(p, "polyval: polynomial coefficients")?;
    Ok(x.mapv(|value| {
        coefficients
            .iter()
            .skip(1)
            .fold(coefficients[0], |acc, &coefficient| {
                acc * value + coefficient
            })
    }))
}

/// Returns the coefficient vector of the derivative of one polynomial.
///
/// Coefficients are in descending degree order. The result is a row vector.
/// A constant differentiates to `[0]`; an empty vector returns an empty matrix.
pub fn polyder(p: &Matrix) -> Result<Matrix> {
    let (coefficients, _) = vector_values(p, "polyder: polynomial coefficients")?;
    if coefficients.is_empty() {
        return Ok(Matrix::zeros((0, 0)));
    }
    let degree = coefficients.len().saturating_sub(1);
    let derivative = if coefficients.len() == 1 {
        vec![0.0]
    } else {
        coefficients[..degree]
            .iter()
            .enumerate()
            .map(|(i, &coefficient)| coefficient * (degree - i) as f64)
            .collect()
    };
    make_vector(derivative, true)
}

/// Returns an antiderivative with the explicitly supplied constant `k`.
///
/// Coefficients are in descending degree order, and the result is a row vector.
/// An empty input returns an empty matrix.
pub fn polyint(p: &Matrix, k: f64) -> Result<Matrix> {
    if p.is_empty() {
        return Ok(Matrix::zeros((0, 0)));
    }
    let (coefficients, _) = vector_values(p, "polyint: polynomial coefficients")?;
    let len = coefficients
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::new("polyint: result dimensions are too large"))?;
    let mut integral = Vec::new();
    integral
        .try_reserve_exact(len)
        .map_err(|_| Error::new("polyint: unable to allocate result"))?;
    let degree = coefficients.len();
    for (i, coefficient) in coefficients.into_iter().enumerate() {
        integral.push(coefficient / (degree - i) as f64);
    }
    integral.push(k);
    make_vector(integral, true)
}

/// Constructs the companion matrix for a real polynomial.
///
/// `p` is a nonempty coefficient vector in descending degree order. For a
/// degree-`n` polynomial the result is `n`-by-`n`, with the negated normalized
/// coefficients in its first row and ones on its first subdiagonal. Its
/// eigenvalues are the polynomial's roots when the leading coefficient is
/// nonzero. A constant polynomial yields a `0`-by-`0` matrix. Division by a
/// zero leading coefficient follows IEEE floating-point arithmetic.
pub fn compan(p: &Matrix) -> Result<Matrix> {
    let (coefficients, _) = vector_values(p, "compan: polynomial coefficients")?;
    let n = coefficients
        .len()
        .checked_sub(1)
        .ok_or_else(|| Error::new("compan: polynomial coefficients must not be empty"))?;
    let len = n
        .checked_mul(n)
        .ok_or_else(|| Error::new("compan: result dimensions are too large"))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::new("compan: unable to allocate result"))?;
    values.resize(len, 0.0);
    for j in 0..n {
        values[j] = -coefficients[j + 1] / coefficients[0];
    }
    for i in 1..n {
        values[i * n + i - 1] = 1.0;
    }
    Matrix::from_shape_vec((n, n), values)
        .map_err(|_| Error::new("compan: result dimensions are too large"))
}

/// Computes the full, non-circular convolution of two real vectors.
///
/// The result has `a.len() + b.len() - 1` coefficients when both inputs are
/// nonempty. Its orientation follows the longer input, or `b` on a tie.
/// If either input is empty, the result is an empty vector.
pub fn conv(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    let (a, a_is_row) = vector_values(a, "conv: first argument")?;
    let (b, b_is_row) = vector_values(b, "conv: second argument")?;
    let is_row = if a.len() > b.len() {
        a_is_row
    } else {
        b_is_row
    };

    if a.is_empty() || b.is_empty() {
        return make_vector(Vec::new(), is_row);
    }
    let output_len = a
        .len()
        .checked_add(b.len())
        .and_then(|len| len.checked_sub(1))
        .ok_or_else(|| Error::new("conv: result dimensions are too large"))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(output_len)
        .map_err(|_| Error::new("conv: unable to allocate result"))?;
    output.resize(output_len, 0.0);
    for (i, &a_value) in a.iter().enumerate() {
        for (j, &b_value) in b.iter().enumerate() {
            output[i + j] += a_value * b_value;
        }
    }
    make_vector(output, is_row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{col, row};
    use ndarray::array;

    #[test]
    fn polyval_uses_descending_coefficients_and_keeps_x_shape() {
        let p = row(vec![2.0, -3.0, 4.0]);
        let x = array![[0.0, 1.0], [2.0, -1.0]];
        assert_eq!(polyval(&p, &x).unwrap(), array![[4.0, 3.0], [6.0, 9.0]]);
        assert_eq!(polyval(&row(vec![]), &x).unwrap(), Matrix::zeros((2, 2)));
        assert_eq!(
            polyval(&Matrix::zeros((0, 0)), &x).unwrap(),
            Matrix::zeros((2, 2))
        );
        assert_eq!(
            polyval(&row(vec![5.0]), &crate::scalar(f64::INFINITY)).unwrap(),
            crate::scalar(5.0)
        );
        assert_eq!(polyval(&p, &row(vec![])).unwrap().dim(), (1, 0));
    }

    #[test]
    fn derivatives_and_integrals_return_row_vectors() {
        assert_eq!(
            polyder(&row(vec![3.0, 2.0, 1.0])).unwrap(),
            row(vec![6.0, 2.0])
        );
        assert_eq!(polyder(&col(vec![5.0])).unwrap(), col(vec![0.0]));
        assert_eq!(
            polyint(&col(vec![6.0, 4.0, 2.0]), 7.0).unwrap(),
            row(vec![2.0, 2.0, 2.0, 7.0])
        );
        assert_eq!(polyint(&row(vec![]), -3.0).unwrap().dim(), (0, 0));
        assert_eq!(polyder(&row(vec![])).unwrap().dim(), (0, 0));
        assert_eq!(polyder(&col(vec![3.0, 2.0])).unwrap(), row(vec![3.0]));
    }

    #[test]
    fn companion_matrix_normalizes_coefficients_and_handles_constants() {
        assert_eq!(
            compan(&col(vec![2.0, -6.0, 4.0, -8.0])).unwrap(),
            array![[3.0, -2.0, 4.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(compan(&row(vec![4.0])).unwrap().dim(), (0, 0));
        assert!(compan(&row(vec![])).is_err());
        assert!(compan(&array![[1.0, 2.0], [3.0, 4.0]]).is_err());
        assert_eq!(
            compan(&row(vec![0.0, 1.0])).unwrap()[[0, 0]],
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn convolution_is_full_and_obeys_vector_orientation() {
        assert_eq!(
            conv(&row(vec![1.0, 2.0, 3.0]), &row(vec![4.0, 5.0])).unwrap(),
            row(vec![4.0, 13.0, 22.0, 15.0])
        );
        assert_eq!(
            conv(&col(vec![1.0, 2.0]), &row(vec![3.0, 4.0])).unwrap(),
            row(vec![3.0, 10.0, 8.0])
        );
        assert_eq!(
            conv(&row(vec![1.0, 2.0]), &col(vec![3.0, 4.0])).unwrap(),
            col(vec![3.0, 10.0, 8.0])
        );
        assert_eq!(conv(&row(vec![]), &row(vec![1.0])).unwrap().dim(), (1, 0));
    }

    #[test]
    fn rejects_non_vector_coefficient_and_convolution_inputs() {
        let matrix = array![[1.0, 2.0], [3.0, 4.0]];
        assert!(polyval(&matrix, &crate::scalar(1.0)).is_err());
        assert!(polyder(&matrix).is_err());
        assert!(polyint(&matrix, 0.0).is_err());
        assert!(conv(&matrix, &row(vec![1.0])).is_err());
        assert!(conv(&row(vec![1.0]), &matrix).is_err());
    }
}
