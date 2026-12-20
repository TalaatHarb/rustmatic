//! Additional real polynomial forms built on the core polynomial helpers.
//!
//! Coefficients are ordered from highest to lowest degree. These functions
//! operate on two-dimensional real matrices, not complex or N-D arrays.

use crate::{Error, Matrix, Result, polynomial, scalar};

fn vector(a: &Matrix, name: &str) -> Result<()> {
    if a.nrows() != 1 && a.ncols() != 1 {
        return Err(Error::new(format!("{name} must be a vector")));
    }
    Ok(())
}

/// Computes the convolution of vectors `a` and `b` with an Octave shape.
///
/// `"full"` returns all `a.len() + b.len() - 1` coefficients and follows the
/// longer input's orientation, or `b`'s on a tie. `"same"` returns `a.len()`
/// coefficients starting at index `b.len() / 2` in the full convolution.
/// `"valid"` starts at `b.len() - 1` and has
/// `max(a.len() - b.len() + 1, 0)` coefficients. Both `"same"` and `"valid"`
/// follow `a`'s orientation. Shapes are ASCII case-insensitive.
///
/// Each argument must be a row or column vector, including a scalar. If either
/// is an empty vector, the result is 0-by-0. Other empty matrix shapes, invalid
/// shapes, and non-vector matrices are rejected.
pub fn conv_shape(a: &Matrix, b: &Matrix, shape: &str) -> Result<Matrix> {
    vector(a, "conv: first argument")?;
    vector(b, "conv: second argument")?;
    let full = shape.eq_ignore_ascii_case("full");
    let same = shape.eq_ignore_ascii_case("same");
    let valid = shape.eq_ignore_ascii_case("valid");
    if !full && !same && !valid {
        return Err(Error::new(
            "conv: shape must be \"full\", \"same\", or \"valid\"",
        ));
    }
    if a.is_empty() || b.is_empty() {
        return Ok(Matrix::zeros((0, 0)));
    }
    let result = polynomial::conv(a, b)?;
    if full {
        return Ok(result);
    }
    let (start, len) = if same {
        (b.len() / 2, a.len())
    } else if a.len() >= b.len() {
        (b.len() - 1, a.len() - b.len() + 1)
    } else {
        (0, 0)
    };
    let values: Vec<f64> = result.iter().skip(start).take(len).copied().collect();
    let dimensions = if a.nrows() == 1 { (1, len) } else { (len, 1) };
    Matrix::from_shape_vec(dimensions, values)
        .map_err(|_| Error::new("conv: result dimensions are too large"))
}

/// Returns the derivative of the product `a(x) b(x)`.
///
/// The result is a row vector, calculated as the derivative of the full
/// convolution. Inputs must be nonempty real row or column coefficient
/// vectors. Empty and non-vector inputs are rejected.
pub fn polyder_product(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    vector(a, "polyder: first argument")?;
    vector(b, "polyder: second argument")?;
    if a.is_empty() || b.is_empty() {
        return Err(Error::new("polyder: arguments must be nonempty vectors"));
    }
    polynomial::polyder(&polynomial::conv(a, b)?)
}

/// Returns `(q, d)` such that `(p(x) / a(x))' = q(x) / d(x)`.
///
/// This implements the reduced, monic-denominator Octave form for either a
/// nonzero constant `a`, or a nonzero constant `p` and linear `a` with
/// nonzero leading coefficient. In the first case `d = [1]`; in the second,
/// `q = -p * a' / a[0]^2` and `d = conv(a,a) / a[0]^2`. The numerator is a
/// row vector and the denominator follows `a`'s orientation.
///
/// Inputs must be nonempty finite real vectors. General polynomial
/// denominators require polynomial GCD reduction and are not supported;
/// they, zero denominators, and overflow or underflow that would make the
/// normalization invalid are rejected instead of returning an unreduced
/// quotient.
pub fn polyder_quotient(p: &Matrix, a: &Matrix) -> Result<(Matrix, Matrix)> {
    vector(p, "polyder: numerator")?;
    vector(a, "polyder: denominator")?;
    if p.is_empty() || a.is_empty() {
        return Err(Error::new("polyder: arguments must be nonempty vectors"));
    }
    if p.iter().chain(a.iter()).any(|x| !x.is_finite()) {
        return Err(Error::new("polyder: coefficients must be finite"));
    }
    let leading = a[[0, 0]];
    if leading == 0.0 {
        return Err(Error::new(
            "polyder: denominator leading coefficient must be nonzero",
        ));
    }
    let linear = a.len() == 2 && p.len() == 1 && p[[0, 0]] != 0.0;
    if a.len() != 1 && !linear {
        return Err(Error::new(
            "polyder: quotient requires unsupported polynomial GCD reduction",
        ));
    }
    let mut denominator = polynomial::conv(a, a)?;
    let scale = denominator[[0, 0]];
    if !scale.is_finite() || scale == 0.0 || denominator.iter().any(|x| !x.is_finite()) {
        return Err(Error::new("polyder: invalid denominator normalization"));
    }
    let mut numerator = if linear {
        polynomial::polyder(a)?.mapv(|x| -p[[0, 0]] * x)
    } else if p.len() == 1 {
        scalar(-p[[0, 0]] * 0.0)
    } else {
        polynomial::polyder(p)?.mapv(|x| leading * x)
    };
    if numerator.iter().any(|x| !x.is_finite()) || (linear && numerator[[0, 0]] == 0.0) {
        return Err(Error::new("polyder: invalid numerator"));
    }
    numerator.mapv_inplace(|x| x / scale);
    denominator.mapv_inplace(|x| x / scale);
    if numerator
        .iter()
        .chain(denominator.iter())
        .any(|x| !x.is_finite())
        || (linear && numerator[[0, 0]] == 0.0)
    {
        return Err(Error::new("polyder: invalid normalized result"));
    }
    Ok((numerator, denominator))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, row};

    #[test]
    fn convolution_shapes_crop_and_orient_like_octave() {
        let a = col(vec![1.0, 2.0, 3.0]);
        let b = row(vec![4.0, 5.0]);
        assert_eq!(
            conv_shape(&a, &b, "FULL").unwrap(),
            col(vec![4.0, 13.0, 22.0, 15.0])
        );
        assert_eq!(
            conv_shape(&a, &b, "same").unwrap(),
            col(vec![13.0, 22.0, 15.0])
        );
        assert_eq!(conv_shape(&a, &b, "valid").unwrap(), col(vec![13.0, 22.0]));
        assert_eq!(conv_shape(&b, &a, "same").unwrap(), row(vec![13.0, 22.0]));
        assert_eq!(conv_shape(&b, &a, "valid").unwrap().dim(), (1, 0));
        assert_eq!(
            conv_shape(&col(vec![1.0]), &a, "valid").unwrap().dim(),
            (1, 0)
        );
        assert_eq!(
            conv_shape(&col(vec![1.0, 2.0]), &a, "valid").unwrap().dim(),
            (0, 1)
        );
        assert_eq!(
            conv_shape(&row(vec![1.0, 2.0]), &col(vec![3.0, 4.0]), "full").unwrap(),
            col(vec![3.0, 10.0, 8.0])
        );
    }

    #[test]
    fn convolution_empty_and_invalid_inputs() {
        assert_eq!(
            conv_shape(&row(vec![]), &col(vec![1.0]), "same")
                .unwrap()
                .dim(),
            (0, 0)
        );
        assert_eq!(
            conv_shape(&col(vec![]), &row(vec![1.0]), "valid")
                .unwrap()
                .dim(),
            (0, 0)
        );
        assert!(conv_shape(&Matrix::zeros((0, 0)), &scalar(1.0), "full").is_err());
        assert!(conv_shape(&array![[1.0, 2.0], [3.0, 4.0]], &scalar(1.0), "full").is_err());
        assert!(conv_shape(&scalar(1.0), &scalar(1.0), "middle").is_err());
    }

    #[test]
    fn product_derivative_uses_full_polynomial_product() {
        assert_eq!(
            polyder_product(&col(vec![1.0, 2.0, 3.0]), &row(vec![2.0, 2.0])).unwrap(),
            row(vec![6.0, 12.0, 10.0])
        );
        assert_eq!(
            polyder_product(&scalar(3.0), &scalar(5.0)).unwrap(),
            scalar(0.0)
        );
        assert!(polyder_product(&row(vec![]), &scalar(1.0)).is_err());
    }

    #[test]
    fn quotient_derivative_supports_provably_reduced_cases() {
        assert_eq!(
            polyder_quotient(&col(vec![2.0, 3.0, 4.0]), &scalar(2.0)).unwrap(),
            (row(vec![2.0, 1.5]), scalar(1.0))
        );
        assert_eq!(
            polyder_quotient(&scalar(6.0), &col(vec![2.0, 4.0])).unwrap(),
            (scalar(-3.0), col(vec![1.0, 4.0, 4.0]))
        );
        assert_eq!(
            polyder_quotient(&scalar(5.0), &scalar(-2.0)).unwrap(),
            (scalar(0.0), scalar(1.0))
        );
    }

    #[test]
    fn quotient_rejects_unsupported_and_invalid_inputs() {
        assert!(polyder_quotient(&row(vec![1.0, 2.0]), &row(vec![1.0, 1.0])).is_err());
        assert!(polyder_quotient(&scalar(0.0), &row(vec![1.0, 1.0])).is_err());
        assert!(polyder_quotient(&scalar(1.0), &row(vec![0.0, 1.0])).is_err());
        assert!(polyder_quotient(&scalar(1.0), &scalar(0.0)).is_err());
        assert!(polyder_quotient(&row(vec![]), &scalar(1.0)).is_err());
        assert!(polyder_quotient(&scalar(f64::NAN), &scalar(1.0)).is_err());
        assert!(polyder_quotient(&scalar(1.0), &scalar(f64::MAX)).is_err());
        assert!(polyder_quotient(&scalar(1.0), &scalar(f64::MIN_POSITIVE)).is_err());
    }
}
