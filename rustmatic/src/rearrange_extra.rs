//! Additional real matrix rearrangement operations.
//!
//! The functions in this module operate on the crate's two-dimensional
//! [`crate::Matrix`] type. Linearized results follow Octave's column-major
//! ordering.

use crate::{Error, Matrix, Result};
use std::cmp::Ordering;

/// Sort the rows of `matrix` lexicographically.
///
/// If `columns` is `None`, all columns are compared from left to right in
/// ascending order. Otherwise, each element of `columns` selects a one-based
/// column to compare, in the supplied order; negative selectors sort their
/// column in descending order. Unselected columns do not break ties. Values
/// in a column sort in ascending order with NaNs last (and descending with
/// NaNs first), and equal rows retain their original order.
///
/// Returns `(sorted_matrix, row_indices)`, where `row_indices` is a column
/// vector of one-based source row indices. `columns` must be a nonempty row or
/// column vector of finite, nonzero integer selectors in the range of the
/// matrix's columns. Complex selectors, strings, and nonnumeric types are not
/// represented by [`crate::Matrix`] and are unsupported.
pub fn sortrows(matrix: &Matrix, columns: Option<&Matrix>) -> Result<(Matrix, Matrix)> {
    let (rows, cols) = matrix.dim();
    let selectors = if let Some(columns) = columns {
        if columns.is_empty() || (columns.nrows() != 1 && columns.ncols() != 1) {
            return Err(Error::new("sortrows: C must be a nonempty numeric vector"));
        }

        let mut selectors = Vec::new();
        selectors
            .try_reserve_exact(columns.len())
            .map_err(|_| Error::new("sortrows: unable to allocate column selectors"))?;
        for &selector in columns {
            if !selector.is_finite()
                || selector.fract() != 0.0
                || selector == 0.0
                || selector.abs() > cols as f64
            {
                return Err(Error::new(
                    "sortrows: all elements of C must be in the range [1, columns (A)]",
                ));
            }
            let column = selector.abs() as usize - 1;
            selectors.push((column, selector.is_sign_negative()));
        }
        selectors
    } else {
        let mut selectors = Vec::new();
        selectors
            .try_reserve_exact(cols)
            .map_err(|_| Error::new("sortrows: unable to allocate column selectors"))?;
        selectors.extend((0..cols).map(|column| (column, false)));
        selectors
    };

    let mut order = Vec::new();
    order
        .try_reserve_exact(rows)
        .map_err(|_| Error::new("sortrows: unable to allocate row indices"))?;
    order.extend(0..rows);
    order.sort_unstable_by(|&left, &right| {
        for &(column, descending) in &selectors {
            let comparison = compare_values(matrix[[left, column]], matrix[[right, column]]);
            let comparison = if descending {
                comparison.reverse()
            } else {
                comparison
            };
            if comparison != Ordering::Equal {
                return comparison;
            }
        }
        // Make an unstable sort reproduce stable sorting for equal keys.
        left.cmp(&right)
    });

    let output_len = checked_len(rows, cols)?;
    let mut values = allocated_zeros(output_len)?;
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(rows)
        .map_err(|_| Error::new("sortrows: unable to allocate row indices"))?;
    for (output_row, &source_row) in order.iter().enumerate() {
        for column in 0..cols {
            values[output_row * cols + column] = matrix[[source_row, column]];
        }
        indices.push((source_row + 1) as f64);
    }

    Ok((
        matrix_from_vec((rows, cols), values)?,
        matrix_from_vec((rows, 1), indices)?,
    ))
}

/// Stack the columns of `matrix` into a column vector.
///
/// This is equivalent to Octave's `vec(matrix)` without its optional
/// dimension argument. Elements are read in column-major order; an empty
/// matrix produces a `0`-by-`1` result.
///
/// Returns an error if the output allocation fails or its dimensions cannot
/// be represented.
pub fn vec(matrix: &Matrix) -> Result<Matrix> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(matrix.len())
        .map_err(|_| Error::new("vec: unable to allocate output"))?;
    for column in 0..matrix.ncols() {
        for row in 0..matrix.nrows() {
            values.push(matrix[[row, column]]);
        }
    }
    matrix_from_vec((matrix.len(), 1), values)
}

/// Stack the lower triangle of a square matrix into a column vector.
///
/// The main diagonal is included. Values are emitted one column at a time,
/// from the diagonal downward, matching Octave's `vech`. Nonsquare inputs
/// return an error; a `0`-by-`0` input produces a `0`-by-`1` vector.
///
/// Returns an error if the output dimensions overflow or allocation fails.
pub fn vech(matrix: &Matrix) -> Result<Matrix> {
    let (rows, cols) = matrix.dim();
    if rows != cols {
        return Err(Error::new("vech: X must be square"));
    }
    let len = triangular_len(rows)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::new("vech: unable to allocate output"))?;
    for column in 0..cols {
        for row in column..rows {
            values.push(matrix[[row, column]]);
        }
    }
    matrix_from_vec((len, 1), values)
}

/// Construct a block-diagonal matrix from the supplied matrices.
///
/// Each argument occupies a diagonal block in input order; off-diagonal
/// blocks are zero. At least one block is required. Empty blocks contribute
/// their dimensions just like any other block.
///
/// Returns an error if the summed dimensions overflow or the result cannot be
/// allocated.
pub fn blkdiag(blocks: &[Matrix]) -> Result<Matrix> {
    if blocks.is_empty() {
        return Err(Error::new("blkdiag: expected at least one matrix"));
    }

    let mut rows = 0usize;
    let mut cols = 0usize;
    for block in blocks {
        rows = rows
            .checked_add(block.nrows())
            .ok_or_else(|| Error::new("blkdiag: matrix dimensions are too large"))?;
        cols = cols
            .checked_add(block.ncols())
            .ok_or_else(|| Error::new("blkdiag: matrix dimensions are too large"))?;
    }

    let mut values = allocated_zeros(checked_len(rows, cols)?)?;
    let (mut row_offset, mut col_offset) = (0usize, 0usize);
    for block in blocks {
        for row in 0..block.nrows() {
            for col in 0..block.ncols() {
                values[(row_offset + row) * cols + col_offset + col] = block[[row, col]];
            }
        }
        row_offset += block.nrows();
        col_offset += block.ncols();
    }
    matrix_from_vec((rows, cols), values)
}

fn compare_values(left: f64, right: f64) -> Ordering {
    match (left.is_nan(), right.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => left
            .partial_cmp(&right)
            .expect("non-NaN values are comparable"),
    }
}

fn triangular_len(n: usize) -> Result<usize> {
    let next = n
        .checked_add(1)
        .ok_or_else(|| Error::new("vech: matrix dimensions are too large"))?;
    if n % 2 == 0 {
        (n / 2)
            .checked_mul(next)
            .ok_or_else(|| Error::new("vech: matrix dimensions are too large"))
    } else {
        n.checked_mul(next / 2)
            .ok_or_else(|| Error::new("vech: matrix dimensions are too large"))
    }
}

fn checked_len(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| Error::new("matrix dimensions are too large"))
}

fn allocated_zeros(len: usize) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::new("unable to allocate matrix"))?;
    values.resize(len, 0.0);
    Ok(values)
}

fn matrix_from_vec(dim: (usize, usize), values: Vec<f64>) -> Result<Matrix> {
    Matrix::from_shape_vec(dim, values).map_err(|_| Error::new("matrix dimensions are too large"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn sortrows_orders_default_keys_and_returns_one_based_permutation() {
        let input = array![[3.0, 1.0], [1.0, 2.0], [1.0, 1.0], [1.0, 1.0]];
        let (sorted, indices) = sortrows(&input, None).unwrap();
        assert_eq!(
            sorted,
            array![[1.0, 1.0], [1.0, 1.0], [1.0, 2.0], [3.0, 1.0]]
        );
        assert_eq!(indices, array![[3.0], [4.0], [2.0], [1.0]]);
    }

    #[test]
    fn sortrows_honors_signed_selected_columns_and_nan_order() {
        let input = array![[1.0, 2.0], [3.0, 2.0], [2.0, 1.0], [4.0, f64::NAN]];
        let (sorted, indices) = sortrows(&input, Some(&array![[-2.0]])).unwrap();
        assert_eq!(indices, array![[4.0], [1.0], [2.0], [3.0]]);
        assert!(sorted[[0, 1]].is_nan());
        assert_eq!(sorted[[1, 1]], 2.0);
        assert_eq!(sorted[[2, 1]], 2.0);
        assert_eq!(sorted[[3, 1]], 1.0);

        let (selected_only, selected_indices) =
            sortrows(&array![[2.0, 1.0], [1.0, 1.0]], Some(&array![[2.0]])).unwrap();
        assert_eq!(selected_only, array![[2.0, 1.0], [1.0, 1.0]]);
        assert_eq!(selected_indices, array![[1.0], [2.0]]);
    }

    #[test]
    fn sortrows_rejects_invalid_selectors_and_preserves_empty_shapes() {
        let input = array![[1.0, 2.0]];
        for invalid in [
            array![[0.0]],
            array![[1.5]],
            array![[3.0]],
            array![[f64::NAN]],
            array![[1.0, 2.0], [1.0, 2.0]],
            Matrix::zeros((1, 0)),
        ] {
            assert!(sortrows(&input, Some(&invalid)).is_err());
        }

        let empty = Matrix::zeros((0, 3));
        let (sorted, indices) = sortrows(&empty, None).unwrap();
        assert_eq!(sorted.dim(), (0, 3));
        assert_eq!(indices.dim(), (0, 1));
    }

    #[test]
    fn vec_stacks_column_major_and_handles_empty_matrices() {
        let input = array![[1.0, 3.0], [2.0, 4.0]];
        assert_eq!(vec(&input).unwrap(), array![[1.0], [2.0], [3.0], [4.0]]);
        assert_eq!(vec(&Matrix::zeros((0, 3))).unwrap().dim(), (0, 1));
    }

    #[test]
    fn vech_extracts_lower_triangle_and_rejects_nonsquare_inputs() {
        let input = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        assert_eq!(
            vech(&input).unwrap(),
            array![[1.0], [4.0], [7.0], [5.0], [8.0], [9.0]]
        );
        assert_eq!(vech(&Matrix::zeros((0, 0))).unwrap().dim(), (0, 1));
        assert!(vech(&Matrix::zeros((2, 3))).is_err());
    }

    #[test]
    fn blkdiag_places_blocks_and_handles_empty_argument_list() {
        let blocks = [
            array![[1.0, 2.0], [3.0, 4.0]],
            array![[5.0]],
            Matrix::zeros((0, 2)),
            array![[6.0, 7.0]],
        ];
        assert_eq!(
            blkdiag(&blocks).unwrap(),
            array![
                [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 7.0]
            ]
        );
        assert!(blkdiag(&[]).is_err());
        assert_eq!(blkdiag(&[Matrix::zeros((0, 3))]).unwrap().dim(), (0, 3));
    }
}
