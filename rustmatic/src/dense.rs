//! A dense, real-valued array with an explicit N-dimensional shape.
//!
//! Elements are stored in column-major order: the first axis varies fastest,
//! matching Octave's linear element ordering. This representation is additive;
//! the existing [`crate::Matrix`] type remains a two-dimensional `ndarray`
//! array and is not changed by this module.

use crate::{Error, Matrix, Result};
use ndarray::ShapeBuilder;

/// An N-dimensional dense array of `f64` values.
///
/// The shape is immutable from outside this type, and construction and
/// reshaping validate that its element count matches the data. A shape of
/// `[]` represents a scalar and therefore has one element. Any shape
/// containing a zero extent has no elements. No implicit singleton axes are
/// added or removed.
///
/// `data` is always in column-major order: for example, shape `[2, 3]` stores
/// coordinates `(0,0), (1,0), (0,1), (1,1), (0,2), (1,2)` consecutively.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseArray {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl DenseArray {
    /// Creates an array after validating its shape and data length.
    ///
    /// `shape` is ordered from the first (fastest-varying) axis to the last.
    /// The empty shape denotes a scalar; a shape with any zero extent denotes
    /// an empty array.
    pub fn new(shape: impl Into<Vec<usize>>, data: Vec<f64>) -> Result<Self> {
        let shape = shape.into();
        let expected = element_count(&shape)?;
        if expected != data.len() {
            return Err(Error::new(format!(
                "array data length {} does not match shape element count {expected}",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// Copies a 2-D matrix into this type, preserving its shape and values.
    ///
    /// The resulting storage is column-major regardless of the matrix's
    /// underlying `ndarray` memory layout.
    pub fn from_matrix(matrix: &Matrix) -> Result<Self> {
        let shape = vec![matrix.nrows(), matrix.ncols()];
        let mut data = Vec::with_capacity(matrix.len());
        for col in 0..matrix.ncols() {
            for row in 0..matrix.nrows() {
                data.push(matrix[[row, col]]);
            }
        }
        Self::new(shape, data)
    }

    /// Converts this array to a 2-D matrix.
    ///
    /// Conversion is only defined when the rank is exactly two; arrays of
    /// other ranks are rejected rather than having dimensions silently
    /// discarded or inserted. The returned matrix has the same values and
    /// shape, with its ordinary `ndarray` layout.
    pub fn to_matrix(&self) -> Result<Matrix> {
        if self.shape.len() != 2 {
            return Err(Error::new(
                "only 2-D dense arrays can be converted to Matrix",
            ));
        }
        let rows = self.shape[0];
        let cols = self.shape[1];
        Matrix::from_shape_vec((rows, cols).f(), self.data.clone())
            .map_err(|error| Error::new(format!("cannot convert dense array to Matrix: {error}")))
    }

    /// Returns the array shape, ordered from fastest-varying to
    /// slowest-varying axis.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the number of axes. A scalar has rank zero.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns whether the array contains no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the elements in column-major order.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Gets an element by zero-based coordinates, or `None` for invalid
    /// coordinates (including a coordinate list with the wrong rank).
    pub fn get(&self, indices: &[usize]) -> Option<f64> {
        self.offset(indices).map(|offset| self.data[offset])
    }

    /// Gets a mutable element by zero-based coordinates, or `None` for
    /// invalid coordinates (including a coordinate list with the wrong rank).
    pub fn get_mut(&mut self, indices: &[usize]) -> Option<&mut f64> {
        let offset = self.offset(indices)?;
        self.data.get_mut(offset)
    }

    /// Returns a new array with a different shape and the same column-major
    /// element sequence.
    ///
    /// The new shape must have exactly the current element count. Rank is not
    /// otherwise restricted, and an empty array can be reshaped to any shape
    /// whose element count is zero. The original array is not modified.
    pub fn reshape(&self, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        let expected = element_count(&shape)?;
        if expected != self.len() {
            return Err(Error::new(format!(
                "cannot reshape {} elements into a shape with {expected} elements",
                self.len()
            )));
        }
        Ok(Self {
            shape,
            data: self.data.clone(),
        })
    }

    fn offset(&self, indices: &[usize]) -> Option<usize> {
        if indices.len() != self.ndim()
            || indices
                .iter()
                .zip(&self.shape)
                .any(|(&index, &extent)| index >= extent)
        {
            return None;
        }

        let mut offset = 0usize;
        let mut stride = 1usize;
        for (&index, &extent) in indices.iter().zip(&self.shape) {
            offset = offset.checked_add(index.checked_mul(stride)?)?;
            stride = stride.checked_mul(extent)?;
        }
        Some(offset)
    }
}

impl TryFrom<&Matrix> for DenseArray {
    type Error = Error;

    fn try_from(matrix: &Matrix) -> Result<Self> {
        Self::from_matrix(matrix)
    }
}

impl TryFrom<&DenseArray> for Matrix {
    type Error = Error;

    fn try_from(array: &DenseArray) -> Result<Self> {
        array.to_matrix()
    }
}

fn element_count(shape: &[usize]) -> Result<usize> {
    // A zero extent makes the mathematical product zero regardless of the
    // other extents; checking it first also avoids irrelevant intermediate
    // overflow for empty shapes.
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |count, &extent| {
        count
            .checked_mul(extent)
            .ok_or_else(|| Error::new("dense array shape element count overflow"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn empty_shapes_and_scalar_shape_are_well_defined() {
        let empty = DenseArray::new(vec![2, 0, 3], vec![]).unwrap();
        assert_eq!(empty.shape(), &[2, 0, 3]);
        assert_eq!(empty.ndim(), 3);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.get(&[0, 0, 0]), None);

        let scalar = DenseArray::new(vec![], vec![7.0]).unwrap();
        assert_eq!(scalar.ndim(), 0);
        assert_eq!(scalar.get(&[]), Some(7.0));
        assert!(scalar.to_matrix().is_err());
    }

    #[test]
    fn construction_and_reshape_reject_overflow_or_mismatched_counts() {
        assert!(DenseArray::new(vec![usize::MAX, 2], vec![]).is_err());
        assert!(DenseArray::new(vec![2, 2], vec![1.0, 2.0, 3.0]).is_err());

        let array = DenseArray::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(array.reshape(vec![3, 2]).is_err());
        assert_eq!(array.shape(), &[2, 2]);
        assert_eq!(array.reshape(vec![4]).unwrap().as_slice(), array.as_slice());
    }

    #[test]
    fn non_square_matrix_round_trip_preserves_column_major_values() {
        let matrix = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let dense = DenseArray::from_matrix(&matrix).unwrap();
        assert_eq!(dense.shape(), &[2, 3]);
        assert_eq!(dense.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(dense.to_matrix().unwrap(), matrix);
        assert_eq!(Matrix::try_from(&dense).unwrap(), matrix);
        assert_eq!(DenseArray::try_from(&matrix).unwrap(), dense);
    }

    #[test]
    fn rank_three_coordinates_follow_first_axis_fastest_order() {
        let array = DenseArray::new(vec![2, 3, 2], (0..12).map(f64::from).collect()).unwrap();
        assert_eq!(array.shape(), &[2, 3, 2]);
        assert_eq!(
            array.as_slice(),
            &(0..12).map(f64::from).collect::<Vec<_>>()
        );
        assert_eq!(array.get(&[1, 0, 0]), Some(1.0));
        assert_eq!(array.get(&[0, 1, 0]), Some(2.0));
        assert_eq!(array.get(&[0, 0, 1]), Some(6.0));
        assert_eq!(array.get(&[1, 2, 1]), Some(11.0));
        assert_eq!(array.get(&[2, 0, 0]), None);
        assert_eq!(array.get(&[0, 0]), None);
        assert!(array.to_matrix().is_err());
    }

    #[test]
    fn mutable_access_and_empty_reshape_are_checked() {
        let mut array = DenseArray::new(vec![2], vec![3.0, 4.0]).unwrap();
        *array.get_mut(&[1]).unwrap() = 9.0;
        assert_eq!(array.get(&[1]), Some(9.0));
        assert!(array.get_mut(&[2]).is_none());

        let empty = DenseArray::new(vec![0], vec![]).unwrap();
        assert_eq!(empty.reshape(vec![4, 0, 8]).unwrap().shape(), &[4, 0, 8]);
    }
}
