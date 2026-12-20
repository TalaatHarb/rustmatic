//! Elementwise numeric operations on [`crate::dense::DenseArray`].
//!
//! Broadcasting aligns dimensions from the first (fastest-varying) axis.
//! Missing trailing dimensions are treated as singleton dimensions, and each
//! pair of extents must be equal or have one extent equal to one.

use crate::dense::DenseArray;
use crate::{Error, Result};

/// Applies `f` elementwise using Octave-compatible broadcasting.
///
/// Shapes are aligned from their first axis; dimensions missing from the end
/// of either shape are treated as singleton dimensions. Equal dimensions
/// match, and a singleton dimension expands to the other dimension (including
/// expansion from one to zero). The result retains all dimensions up to the
/// greater input rank. A rank-zero array is a scalar and broadcasts across
/// every dimension of the other input.
///
/// Values are traversed and returned in column-major order, with the first
/// axis varying fastest. If any aligned dimensions are incompatible, or the
/// output element count overflows `usize`, this returns an error.
pub fn broadcast(
    a: &DenseArray,
    b: &DenseArray,
    op: &str,
    f: impl Fn(f64, f64) -> f64,
) -> Result<DenseArray> {
    let rank = a.ndim().max(b.ndim());
    let mut shape = Vec::with_capacity(rank);

    for axis in 0..rank {
        let a_extent = a.shape().get(axis).copied().unwrap_or(1);
        let b_extent = b.shape().get(axis).copied().unwrap_or(1);
        let extent = if a_extent == b_extent {
            Some(a_extent)
        } else if a_extent == 1 {
            Some(b_extent)
        } else if b_extent == 1 {
            Some(a_extent)
        } else {
            None
        };

        let Some(extent) = extent else {
            return Err(Error::new(format!(
                "operator {op}: nonconformant arguments (op1 has shape {}, op2 has shape {})",
                format_shape(a.shape()),
                format_shape(b.shape())
            )));
        };
        shape.push(extent);
    }

    let output_len = checked_element_count(&shape)?;
    if output_len == 0 {
        return DenseArray::new(shape, Vec::new());
    }

    let a_strides = column_major_strides(a.shape())?;
    let b_strides = column_major_strides(b.shape())?;
    let output_strides = column_major_strides(&shape)?;
    let mut data = Vec::new();
    data.try_reserve_exact(output_len)
        .map_err(|_| Error::new("unable to allocate dense array broadcast output"))?;

    for linear_index in 0..output_len {
        let mut a_offset = 0usize;
        let mut b_offset = 0usize;
        for axis in 0..rank {
            let coordinate = (linear_index / output_strides[axis]) % shape[axis];
            let a_extent = a.shape().get(axis).copied().unwrap_or(1);
            let b_extent = b.shape().get(axis).copied().unwrap_or(1);
            if a_extent != 1 {
                a_offset += coordinate * a_strides[axis];
            }
            if b_extent != 1 {
                b_offset += coordinate * b_strides[axis];
            }
        }
        data.push(f(a.as_slice()[a_offset], b.as_slice()[b_offset]));
    }

    DenseArray::new(shape, data)
}

/// Adds two arrays elementwise with broadcasting.
pub fn add(a: &DenseArray, b: &DenseArray) -> Result<DenseArray> {
    broadcast(a, b, "+", |x, y| x + y)
}

/// Subtracts `b` from `a` elementwise with broadcasting.
pub fn sub(a: &DenseArray, b: &DenseArray) -> Result<DenseArray> {
    broadcast(a, b, "-", |x, y| x - y)
}

/// Multiplies two arrays elementwise (Hadamard product) with broadcasting.
pub fn emul(a: &DenseArray, b: &DenseArray) -> Result<DenseArray> {
    broadcast(a, b, ".*", |x, y| x * y)
}

/// Divides two arrays elementwise with broadcasting.
pub fn ediv(a: &DenseArray, b: &DenseArray) -> Result<DenseArray> {
    broadcast(a, b, "./", |x, y| x / y)
}

fn checked_element_count(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |count, &extent| {
        count
            .checked_mul(extent)
            .ok_or_else(|| Error::new("dense array broadcast output size overflow"))
    })
}

fn column_major_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for &extent in shape {
        strides.push(stride);
        stride = stride
            .checked_mul(extent)
            .ok_or_else(|| Error::new("dense array broadcast stride overflow"))?;
    }
    Ok(strides)
}

fn format_shape(shape: &[usize]) -> String {
    if shape.is_empty() {
        "scalar".to_owned()
    } else {
        format!(
            "[{}]",
            shape
                .iter()
                .map(|extent| extent.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_three_dimensional_broadcast_keeps_first_axis_fastest() {
        let a = DenseArray::new(vec![2, 1, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = DenseArray::new(vec![1, 3, 1], vec![10., 20., 30.]).unwrap();

        let result = add(&a, &b).unwrap();
        assert_eq!(result.shape(), &[2, 3, 3]);
        assert_eq!(
            result.as_slice(),
            &[
                11., 12., 21., 22., 31., 32., 13., 14., 23., 24., 33., 34., 15., 16., 25., 26.,
                35., 36.
            ]
        );
    }

    #[test]
    fn trailing_missing_axes_and_singleton_axes_broadcast() {
        let a = DenseArray::new(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = DenseArray::new(vec![1], vec![10.]).unwrap();
        let result = add(&a, &b).unwrap();
        assert_eq!(result.shape(), &[2, 3]);
        assert_eq!(result.as_slice(), &[11., 12., 13., 14., 15., 16.]);

        let rows = DenseArray::new(vec![1, 3], vec![10., 20., 30.]).unwrap();
        assert_eq!(
            add(&a, &rows).unwrap().as_slice(),
            &[11., 12., 23., 24., 35., 36.]
        );
    }

    #[test]
    fn rank_zero_scalar_broadcasts_and_arithmetic_helpers_are_elementwise() {
        let scalar = DenseArray::new(vec![], vec![2.]).unwrap();
        let values = DenseArray::new(vec![2], vec![6., 8.]).unwrap();

        assert_eq!(sub(&values, &scalar).unwrap().as_slice(), &[4., 6.]);
        assert_eq!(emul(&values, &scalar).unwrap().as_slice(), &[12., 16.]);
        assert_eq!(ediv(&values, &scalar).unwrap().as_slice(), &[3., 4.]);
        assert_eq!(add(&scalar, &scalar).unwrap().shape(), &[]);
        assert_eq!(add(&scalar, &scalar).unwrap().as_slice(), &[4.]);
    }

    #[test]
    fn empty_dimensions_broadcast_to_empty_results() {
        let empty = DenseArray::new(vec![0, 3], vec![]).unwrap();
        let singleton = DenseArray::new(vec![1, 3], vec![1., 2., 3.]).unwrap();
        let result = add(&empty, &singleton).unwrap();

        assert_eq!(result.shape(), &[0, 3]);
        assert!(result.is_empty());
        assert_eq!(add(&empty, &empty).unwrap().shape(), &[0, 3]);
    }

    #[test]
    fn incompatible_dimensions_return_a_descriptive_error() {
        let a = DenseArray::new(vec![2, 3, 4], vec![0.; 24]).unwrap();
        let b = DenseArray::new(vec![2, 5], vec![0.; 10]).unwrap();

        let error = add(&a, &b).unwrap_err().to_string();
        assert!(error.contains("nonconformant arguments"));
        assert!(error.contains("[2 3 4]"));
        assert!(error.contains("[2 5]"));
    }
}
