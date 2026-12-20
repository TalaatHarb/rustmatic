//! Additional real, two-dimensional matrix constructors and transformations.
//!
//! These operations use the crate's public [`crate::Matrix`] type and return
//! [`crate::Result`] when their inputs or requested output sizes are invalid.

use crate::{Error, Matrix, Result};

/// Constructs the `n`-by-`n` Hilbert matrix.
///
/// Entries use zero-based row and column indices and are defined by
/// `H[i, j] = 1 / (i + j + 1)`. A size of zero returns a `0`-by-`0` matrix.
/// Returns an error if the requested matrix size overflows or cannot be
/// allocated.
pub fn hilb(n: usize) -> Result<Matrix> {
    let len = checked_len(n, n)?;
    let mut values = allocated_zeros(len)?;
    for i in 0..n {
        for j in 0..n {
            // n*n having passed checked_len ensures i+j+1 is representable.
            values[i * n + j] = 1.0 / (i + j + 1) as f64;
        }
    }
    matrix_from_vec((n, n), values)
}

/// Constructs a Vandermonde matrix from a row or column vector.
///
/// The output has one row per input element and `n` columns. Columns contain
/// descending powers: for input value `x`, the row is
/// `[x^(n-1), ..., x, 1]`. Thus `n == 0` returns a matrix with the input's
/// element count as its row count and zero columns. The input must have shape
/// `1`-by-`N` or `N`-by-`1` (including empty row or column vectors).
///
/// Returns an error for other input shapes, overflowing output dimensions, or
/// allocation failure.
pub fn vander(vector: &Matrix, n: usize) -> Result<Matrix> {
    let (rows, cols) = vector.dim();
    if rows != 1 && cols != 1 {
        return Err(Error::new("vander: input must be a row or column vector"));
    }
    let output_rows = vector.len();
    let len = checked_len(output_rows, n)?;
    let mut output = allocated_zeros(len)?;
    for (i, &value) in vector.iter().enumerate() {
        for j in 0..n {
            let exponent = n - j - 1;
            output[i * n + j] = value.powf(exponent as f64);
        }
    }
    matrix_from_vec((output_rows, n), output)
}

/// Constructs a real Toeplitz matrix, whose diagonals are constant.
///
/// `column` supplies the first column and `row` supplies the first row.
/// If `row` is omitted, the first row equals the first column. If both are
/// provided, the first element of `column` takes precedence on the diagonal.
/// Each argument must be a row or column vector.
pub fn toeplitz(column: &Matrix, row: Option<&Matrix>) -> Result<Matrix> {
    check_vector(column, "toeplitz")?;
    let row = row.unwrap_or(column);
    check_vector(row, "toeplitz")?;
    let (rows, cols) = (column.len(), row.len());
    let mut output = allocated_zeros(checked_len(rows, cols)?)?;
    for i in 0..rows {
        for j in 0..cols {
            output[i * cols + j] = if i >= j {
                vector_at(column, i - j)
            } else {
                vector_at(row, j - i)
            };
        }
    }
    matrix_from_vec((rows, cols), output)
}

/// Constructs a real Hankel matrix, whose anti-diagonals are constant.
///
/// `column` supplies the first column and `row` supplies the last row.
/// The last element of `column` takes precedence over the first element of
/// `row`. If `row` is omitted, the remaining anti-diagonals are zero and the
/// result is square. Each argument must be a row or column vector.
pub fn hankel(column: &Matrix, row: Option<&Matrix>) -> Result<Matrix> {
    check_vector(column, "hankel")?;
    if let Some(row) = row {
        check_vector(row, "hankel")?;
    }
    let rows = column.len();
    let cols = row.map_or(rows, Matrix::len);
    let mut output = allocated_zeros(checked_len(rows, cols)?)?;
    for i in 0..rows {
        for j in 0..cols {
            let diagonal = i + j;
            output[i * cols + j] = if diagonal < rows {
                vector_at(column, diagonal)
            } else {
                row.map_or(0.0, |row| vector_at(row, diagonal - rows + 1))
            };
        }
    }
    matrix_from_vec((rows, cols), output)
}

/// Returns the lower and upper bandwidth of a real matrix.
///
/// The lower bandwidth is the largest `i - j` among nonzero entries below
/// the diagonal; the upper bandwidth is the largest `j - i` above it.
/// A zero or empty matrix has both bandwidths equal to zero.
pub fn bandwidth(matrix: &Matrix) -> (usize, usize) {
    let (mut lower, mut upper) = (0, 0);
    for ((i, j), &value) in matrix.indexed_iter() {
        if value != 0.0 {
            lower = lower.max(i.saturating_sub(j));
            upper = upper.max(j.saturating_sub(i));
        }
    }
    (lower, upper)
}

fn check_vector(vector: &Matrix, name: &str) -> Result<()> {
    if vector.nrows() != 1 && vector.ncols() != 1 {
        return Err(Error::new(format!("{name}: inputs must be vectors")));
    }
    Ok(())
}

fn vector_at(vector: &Matrix, index: usize) -> f64 {
    if vector.nrows() == 1 {
        vector[[0, index]]
    } else {
        vector[[index, 0]]
    }
}

/// Rotates a matrix counter-clockwise by `k` quarter-turns.
///
/// Negative turns are supported, and the number of turns is reduced modulo
/// four. Rectangular inputs swap dimensions for odd turns. Empty matrices are
/// rotated while preserving the corresponding transformed dimensions.
pub fn rot90(matrix: &Matrix, k: i64) -> Result<Matrix> {
    let turns = k.rem_euclid(4);
    if turns == 0 {
        return Ok(matrix.clone());
    }

    let (rows, cols) = matrix.dim();
    let (out_rows, out_cols) = if turns % 2 == 0 {
        (rows, cols)
    } else {
        (cols, rows)
    };
    let len = checked_len(out_rows, out_cols)?;
    let mut output = allocated_zeros(len)?;

    for i in 0..rows {
        for j in 0..cols {
            let (out_i, out_j) = match turns {
                1 => (cols - 1 - j, i),
                2 => (rows - 1 - i, cols - 1 - j),
                3 => (j, rows - 1 - i),
                _ => unreachable!("turn count is reduced modulo four"),
            };
            output[out_i * out_cols + out_j] = matrix[[i, j]];
        }
    }

    matrix_from_vec((out_rows, out_cols), output)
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
    fn bandwidth_measures_farthest_nonzero_diagonals() {
        let a = array![[0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(bandwidth(&a), (1, 2));
        assert_eq!(bandwidth(&Matrix::zeros((0, 4))), (0, 0));
        assert_eq!(bandwidth(&array![[0.0, f64::NAN]]), (0, 1));
    }

    #[test]
    fn hilbert_values_and_empty_size() {
        assert_eq!(
            hilb(3).unwrap(),
            array![
                [1.0, 0.5, 1.0 / 3.0],
                [0.5, 1.0 / 3.0, 0.25],
                [1.0 / 3.0, 0.25, 0.2]
            ]
        );
        assert_eq!(hilb(0).unwrap().dim(), (0, 0));
        assert!(hilb(usize::MAX).is_err());
    }

    #[test]
    fn vandermonde_order_and_empty_cases() {
        assert_eq!(
            vander(&array![[2.0], [3.0]], 3).unwrap(),
            array![[4.0, 2.0, 1.0], [9.0, 3.0, 1.0]]
        );
        assert_eq!(
            vander(&array![[2.0, 3.0]], 2).unwrap(),
            array![[2.0, 1.0], [3.0, 1.0]]
        );
        assert_eq!(vander(&array![[2.0, 3.0]], 0).unwrap().dim(), (2, 0));
        assert_eq!(vander(&Matrix::zeros((1, 0)), 2).unwrap().dim(), (0, 2));
    }

    #[test]
    fn vandermonde_rejects_non_vector_shape() {
        assert!(vander(&array![[1.0, 2.0], [3.0, 4.0]], 2).is_err());
        assert!(vander(&Matrix::zeros((0, 0)), 2).is_err());
    }

    #[test]
    fn toeplitz_uses_column_on_diagonal_and_supports_rectangular_inputs() {
        let column = array![[1.0], [2.0], [3.0]];
        assert_eq!(
            toeplitz(&column, None).unwrap(),
            array![[1.0, 2.0, 3.0], [2.0, 1.0, 2.0], [3.0, 2.0, 1.0]]
        );
        assert_eq!(
            toeplitz(&column, Some(&array![[9.0, 4.0]])).unwrap(),
            array![[1.0, 4.0], [2.0, 1.0], [3.0, 2.0]]
        );
        assert_eq!(
            toeplitz(&Matrix::zeros((1, 0)), Some(&column))
                .unwrap()
                .dim(),
            (0, 3)
        );
        assert!(toeplitz(&array![[1.0, 2.0], [3.0, 4.0]], None).is_err());
    }

    #[test]
    fn hankel_uses_column_on_shared_antidiagonal_and_zero_default() {
        let column = array![[1.0, 2.0, 3.0]];
        assert_eq!(
            hankel(&column, None).unwrap(),
            array![[1.0, 2.0, 3.0], [2.0, 3.0, 0.0], [3.0, 0.0, 0.0]]
        );
        assert_eq!(
            hankel(&column, Some(&array![[9.0], [4.0], [5.0], [6.0]])).unwrap(),
            array![
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 3.0, 4.0, 5.0],
                [3.0, 4.0, 5.0, 6.0]
            ]
        );
        assert_eq!(
            hankel(&Matrix::zeros((0, 1)), Some(&column)).unwrap().dim(),
            (0, 3)
        );
        assert!(hankel(&column, Some(&array![[1.0, 2.0], [3.0, 4.0]])).is_err());
    }

    #[test]
    fn rotations_handle_rectangles_and_negative_turns() {
        let input = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        assert_eq!(
            rot90(&input, 1).unwrap(),
            array![[3.0, 6.0], [2.0, 5.0], [1.0, 4.0]]
        );
        assert_eq!(
            rot90(&input, -1).unwrap(),
            array![[4.0, 1.0], [5.0, 2.0], [6.0, 3.0]]
        );
        assert_eq!(rot90(&input, -4).unwrap(), input);
        assert_eq!(rot90(&Matrix::zeros((0, 3)), 1).unwrap().dim(), (3, 0));
    }
}
