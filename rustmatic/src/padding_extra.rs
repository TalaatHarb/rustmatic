//! Additional real two-dimensional matrix resizing, shifting, and padding.
//!
//! Dimensions passed to these functions are zero-based Rust extents except
//! `dim`, which follows Octave's one-based dimension numbering (1 for rows,
//! 2 for columns). Only real 2-D matrices are represented by [`crate::Matrix`];
//! higher-dimensional Octave arrays and nonnumeric padding values are not
//! supported.

use crate::{Error, Matrix, Result};

/// Resize a real matrix to `rows`-by-`cols`, copying its upper-left region.
///
/// Elements outside the source extent are zero-filled; elements outside the
/// requested extent are truncated. This is the 2-D equivalent of Octave's
/// `resize(x, [rows, cols])`. Dimensions are nonnegative by virtue of their
/// `usize` type. Returns an error if dimensions overflow or allocation fails.
pub fn resize(matrix: &Matrix, rows: usize, cols: usize) -> Result<Matrix> {
    let len = checked_len(rows, cols, "resize")?;
    let mut values = allocated_values(len, 0.0, "resize")?;
    for row in 0..rows.min(matrix.nrows()) {
        for col in 0..cols.min(matrix.ncols()) {
            values[row * cols + col] = matrix[[row, col]];
        }
    }
    matrix_from_vec((rows, cols), values, "resize")
}

/// Circularly shift a matrix by `amount` along `dim`.
///
/// Positive amounts move elements toward larger indices (down for rows,
/// right for columns); negative amounts move them toward smaller indices.
/// Values wrap around at the edge. `dim` is one-based and must be 1 or 2.
/// When omitted, vectors shift along their vector orientation, while a
/// non-vector matrix shifts each column vertically, matching Octave's
/// `shift` default. Empty extents remain empty. Returns an error for an
/// unsupported dimension or allocation failure.
pub fn shift(matrix: &Matrix, amount: isize, dim: Option<usize>) -> Result<Matrix> {
    let axis = shift_axis(matrix, dim)?;
    let (rows, cols) = matrix.dim();
    let extent = if axis == 1 { rows } else { cols };
    let mut values = allocated_values(matrix.len(), 0.0, "shift")?;

    if extent != 0 {
        let extent_signed =
            isize::try_from(extent).map_err(|_| Error::new("shift: dimension is too large"))?;
        let offset = amount.rem_euclid(extent_signed) as usize;
        for row in 0..rows {
            for col in 0..cols {
                let (out_row, out_col) = if axis == 1 {
                    ((row + offset) % rows, col)
                } else {
                    (row, (col + offset) % cols)
                };
                values[out_row * cols + out_col] = matrix[[row, col]];
            }
        }
    }

    matrix_from_vec((rows, cols), values, "shift")
}

/// Prepend `value` to reach `length` along `dim`.
///
/// The padding value defaults to zero. If the requested length is shorter
/// than the current extent, values are removed from the beginning, retaining
/// the trailing portion. For a row or column vector, the default dimension
/// follows its orientation; for a non-vector matrix, the default is 2,
/// operating on each row as in Octave's `prepad`. An explicit `dim` is
/// one-based and must be 1 or 2. Returns an error if allocation fails.
pub fn prepad(
    matrix: &Matrix,
    length: usize,
    value: Option<f64>,
    dim: Option<usize>,
) -> Result<Matrix> {
    pad(matrix, length, value.unwrap_or(0.0), dim, true)
}

/// Append `value` to reach `length` along `dim`.
///
/// The padding value defaults to zero. If the requested length is shorter
/// than the current extent, values are removed from the end, retaining the
/// leading portion. For a row or column vector, the default dimension
/// follows its orientation; for a non-vector matrix, the default is 2,
/// operating on each row as in Octave's `postpad`. An explicit `dim` is
/// one-based and must be 1 or 2. Returns an error if allocation fails.
pub fn postpad(
    matrix: &Matrix,
    length: usize,
    value: Option<f64>,
    dim: Option<usize>,
) -> Result<Matrix> {
    pad(matrix, length, value.unwrap_or(0.0), dim, false)
}

fn pad(
    matrix: &Matrix,
    length: usize,
    value: f64,
    dim: Option<usize>,
    prepend: bool,
) -> Result<Matrix> {
    let axis = pad_axis(matrix, dim)?;
    let (old_rows, old_cols) = matrix.dim();
    let old_length = if axis == 1 { old_rows } else { old_cols };
    let (rows, cols) = if axis == 1 {
        (length, old_cols)
    } else {
        (old_rows, length)
    };
    let operation = if prepend { "prepad" } else { "postpad" };
    let mut values = allocated_values(checked_len(rows, cols, operation)?, value, operation)?;
    let copied = old_length.min(length);
    let source_start = if prepend { old_length - copied } else { 0 };
    let destination_start = if prepend { length - copied } else { 0 };

    for index in 0..copied {
        let source_index = source_start + index;
        let destination_index = destination_start + index;
        if axis == 1 {
            for col in 0..old_cols {
                values[destination_index * cols + col] = matrix[[source_index, col]];
            }
        } else {
            for row in 0..old_rows {
                values[row * cols + destination_index] = matrix[[row, source_index]];
            }
        }
    }

    matrix_from_vec((rows, cols), values, operation)
}

fn shift_axis(matrix: &Matrix, dim: Option<usize>) -> Result<usize> {
    match dim {
        Some(1) => Ok(1),
        Some(2) => Ok(2),
        Some(_) => Err(Error::new("shift: dimension must be 1 or 2")),
        None if matrix.nrows() == 1 && matrix.ncols() != 1 => Ok(2),
        None if matrix.ncols() == 1 && matrix.nrows() != 1 => Ok(1),
        None if matrix.nrows() == 1 && matrix.ncols() == 1 => Ok(1),
        None => Ok(1),
    }
}

fn pad_axis(matrix: &Matrix, dim: Option<usize>) -> Result<usize> {
    match dim {
        Some(1) => Ok(1),
        Some(2) => Ok(2),
        Some(_) => Err(Error::new(
            "prepad/postpad: dimension must be 1 or 2 for a 2-D matrix",
        )),
        None if matrix.nrows() == 1 => Ok(2),
        None if matrix.ncols() == 1 => Ok(1),
        None => Ok(2),
    }
}

fn checked_len(rows: usize, cols: usize, operation: &str) -> Result<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| Error::new(format!("{operation}: matrix dimensions are too large")))
}

fn allocated_values(len: usize, fill: f64, operation: &str) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::new(format!("{operation}: unable to allocate matrix")))?;
    values.resize(len, fill);
    Ok(values)
}

fn matrix_from_vec(
    dimensions: (usize, usize),
    values: Vec<f64>,
    operation: &str,
) -> Result<Matrix> {
    Matrix::from_shape_vec(dimensions, values)
        .map_err(|_| Error::new(format!("{operation}: matrix dimensions are too large")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn resize_copies_upper_left_and_zero_fills_or_truncates() {
        let matrix = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        assert_eq!(
            resize(&matrix, 3, 2).unwrap(),
            array![[1.0, 2.0], [4.0, 5.0], [0.0, 0.0]]
        );
        assert_eq!(resize(&matrix, 1, 4).unwrap(), array![[1.0, 2.0, 3.0, 0.0]]);
        assert_eq!(resize(&matrix, 0, 4).unwrap().dim(), (0, 4));
        assert!(resize(&matrix, usize::MAX, 2).is_err());
    }

    #[test]
    fn shift_honors_default_orientation_sign_and_explicit_axis() {
        let row = array![[1.0, 2.0, 3.0]];
        assert_eq!(shift(&row, 1, None).unwrap(), array![[3.0, 1.0, 2.0]]);
        assert_eq!(shift(&row, -1, None).unwrap(), array![[2.0, 3.0, 1.0]]);
        assert_eq!(shift(&row, isize::MIN, None).unwrap().dim(), (1, 3));

        let matrix = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        assert_eq!(
            shift(&matrix, 1, None).unwrap(),
            array![[5.0, 6.0], [1.0, 2.0], [3.0, 4.0]]
        );
        assert_eq!(
            shift(&matrix, -1, Some(2)).unwrap(),
            array![[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]]
        );
        assert_eq!(
            shift(&Matrix::zeros((0, 3)), 4, None).unwrap().dim(),
            (0, 3)
        );
        assert!(shift(&matrix, 1, Some(3)).is_err());
    }

    #[test]
    fn prepad_postpad_preserve_orientation_and_truncate_correct_ends() {
        let row = array![[1.0, 2.0, 3.0]];
        assert_eq!(
            prepad(&row, 5, Some(-1.0), None).unwrap(),
            array![[-1.0, -1.0, 1.0, 2.0, 3.0]]
        );
        assert_eq!(postpad(&row, 2, None, None).unwrap(), array![[1.0, 2.0]]);

        let column = array![[1.0], [2.0], [3.0]];
        assert_eq!(
            prepad(&column, 5, None, None).unwrap(),
            array![[0.0], [0.0], [1.0], [2.0], [3.0]]
        );
        assert_eq!(
            postpad(&column, 2, Some(9.0), None).unwrap(),
            array![[1.0], [2.0]]
        );
    }

    #[test]
    fn padding_matrix_defaults_to_columns_and_explicit_rows_work() {
        let matrix = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(
            prepad(&matrix, 3, Some(9.0), None).unwrap(),
            array![[9.0, 1.0, 2.0], [9.0, 3.0, 4.0]]
        );
        assert_eq!(
            postpad(&matrix, 3, None, Some(1)).unwrap(),
            array![[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]]
        );
        assert_eq!(
            prepad(&matrix, 1, None, Some(2)).unwrap(),
            array![[2.0], [4.0]]
        );
        assert!(postpad(&matrix, 2, None, Some(3)).is_err());
    }
}
