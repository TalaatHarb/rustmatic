//! Real two-dimensional coordinate grids and logarithmic spacing.

use crate::{Error, Matrix, Result, scalar};

fn checked_grid_len(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| Error::new("grid dimensions are too large"))
}

fn reserve_grid(rows: usize, cols: usize) -> Result<Vec<f64>> {
    let len = checked_grid_len(rows, cols)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::new("unable to allocate grid"))?;
    Ok(values)
}

fn vector_values(input: &Matrix, name: &str) -> Result<Vec<f64>> {
    if input.is_empty() || input.nrows() == 1 || input.ncols() == 1 {
        let mut values = Vec::new();
        values
            .try_reserve_exact(input.len())
            .map_err(|_| Error::new("unable to allocate coordinate vector"))?;
        values.extend(input.iter().copied());
        Ok(values)
    } else {
        Err(Error::new(format!(
            "{name} must be a scalar or vector (got {}x{})",
            input.nrows(),
            input.ncols()
        )))
    }
}

/// Returns `n` points logarithmically spaced from `10^a` to `10^b`.
///
/// The returned values are a row vector. Zero points give an empty row;
/// one point gives the right-hand endpoint `10^b` (or π for `b == π`).
/// When `b` is exactly π and `n >= 2`, π is the final value rather than
/// `10^π`, matching Octave's compatibility special case. For other `b`, the
/// last value is `10^b`. Non-finite endpoints are not supported.
pub fn logspace(a: f64, b: f64, n: usize) -> Result<Matrix> {
    if !a.is_finite() || !b.is_finite() {
        return Err(Error::new(
            "logspace: non-finite endpoints are not supported",
        ));
    }
    let end = if b == std::f64::consts::PI {
        b
    } else {
        10.0_f64.powf(b)
    };
    match n {
        0 => Matrix::from_shape_vec((1, 0), Vec::new())
            .map_err(|_| Error::new("invalid logarithmic sequence dimensions")),
        1 => Ok(scalar(end)),
        _ => {
            let end_exponent = if b == std::f64::consts::PI {
                b.log10()
            } else {
                b
            };
            let mut values = Vec::new();
            values
                .try_reserve_exact(n)
                .map_err(|_| Error::new("unable to allocate logarithmic sequence"))?;
            for i in 0..n {
                let t = i as f64 / (n - 1) as f64;
                values.push(10.0_f64.powf((1.0 - t) * a + t * end_exponent));
            }
            values[n - 1] = end;
            Matrix::from_shape_vec((1, n), values)
                .map_err(|_| Error::new("invalid logarithmic sequence dimensions"))
        }
    }
}

fn coordinate_grids(
    x: &Matrix,
    y: Option<&Matrix>,
    meshgrid_order: bool,
) -> Result<(Matrix, Matrix)> {
    let x = vector_values(x, "first coordinate")?;
    let y = match y {
        Some(y) => vector_values(y, "second coordinate")?,
        None => {
            let mut y = Vec::new();
            y.try_reserve_exact(x.len())
                .map_err(|_| Error::new("unable to allocate coordinate vector"))?;
            y.extend_from_slice(&x);
            y
        }
    };

    let (rows, cols) = if meshgrid_order {
        (y.len(), x.len())
    } else {
        (x.len(), y.len())
    };
    let mut first = reserve_grid(rows, cols)?;
    let mut second = reserve_grid(rows, cols)?;

    if meshgrid_order {
        for &yv in &y {
            for &xv in &x {
                first.push(xv);
                second.push(yv);
            }
        }
    } else {
        for &xv in &x {
            for &yv in &y {
                first.push(xv);
                second.push(yv);
            }
        }
    }

    let first = Matrix::from_shape_vec((rows, cols), first)
        .map_err(|_| Error::new("invalid grid dimensions"))?;
    let second = Matrix::from_shape_vec((rows, cols), second)
        .map_err(|_| Error::new("invalid grid dimensions"))?;
    Ok((first, second))
}

/// Builds the two coordinate matrices using Octave's `meshgrid` orientation.
///
/// Inputs must be real scalars, row/column vectors, or empty matrices. With
/// `x` of length `m` and `y` of length `n`, both results have shape `n × m`;
/// the first repeats `x` across rows and the second repeats `y` down columns.
/// If `y` is absent, `x` supplies both coordinate vectors. Only one or two
/// coordinates are supported (not Octave's optional 3-D grids).
pub fn meshgrid(x: &Matrix, y: Option<&Matrix>) -> Result<(Matrix, Matrix)> {
    coordinate_grids(x, y, true)
}

/// Builds the two coordinate matrices using Octave's `ndgrid` orientation.
///
/// Inputs must be real scalars, row/column vectors, or empty matrices. With
/// `x` of length `m` and `y` of length `n`, both results have shape `m × n`;
/// the first repeats `x` down rows and the second repeats `y` across columns.
/// If `y` is absent, `x` supplies both coordinate vectors. Only one or two
/// coordinates are supported (not Octave's general N-dimensional grids).
pub fn ndgrid(x: &Matrix, y: Option<&Matrix>) -> Result<(Matrix, Matrix)> {
    coordinate_grids(x, y, false)
}

/// Returns the column vector produced by one-input, one-output `ndgrid`.
pub fn ndgrid_single(x: &Matrix) -> Result<Matrix> {
    let values = vector_values(x, "first coordinate")?;
    Matrix::from_shape_vec((values.len(), 1), values)
        .map_err(|_| Error::new("invalid grid dimensions"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, row};

    #[test]
    fn logspace_endpoints_and_octave_count_rules() {
        assert_eq!(logspace(0.0, 2.0, 3).unwrap(), row(vec![1.0, 10.0, 100.0]));
        assert_eq!(logspace(0.0, 2.0, 0).unwrap().dim(), (1, 0));
        assert_eq!(logspace(0.0, 2.0, 1).unwrap(), scalar(100.0));
        assert!(logspace(f64::INFINITY, 2.0, 3).is_err());

        let pi_points = logspace(0.0, std::f64::consts::PI, 3).unwrap();
        assert_eq!(pi_points[[0, 0]], 1.0);
        assert!(
            (pi_points[[0, 1]] - 10.0_f64.powf(std::f64::consts::PI.log10() / 2.0)).abs() < 1e-12
        );
        assert_eq!(pi_points[[0, 2]], std::f64::consts::PI);
        assert_eq!(
            logspace(0.0, std::f64::consts::PI, 1).unwrap(),
            scalar(std::f64::consts::PI)
        );
    }

    #[test]
    fn meshgrid_uses_x_columns_and_y_rows() {
        let (xg, yg) = meshgrid(&row(vec![1.0, 2.0, 3.0]), Some(&col(vec![4.0, 5.0]))).unwrap();
        assert_eq!(xg, array![[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]);
        assert_eq!(yg, array![[4.0, 4.0, 4.0], [5.0, 5.0, 5.0]]);
    }

    #[test]
    fn ndgrid_uses_x_rows_and_y_columns() {
        let (xg, yg) = ndgrid(&row(vec![1.0, 2.0]), Some(&col(vec![4.0, 5.0, 6.0]))).unwrap();
        assert_eq!(xg, array![[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]);
        assert_eq!(yg, array![[4.0, 5.0, 6.0], [4.0, 5.0, 6.0]]);
    }

    #[test]
    fn one_coordinate_and_empty_shapes_are_supported() {
        assert_eq!(
            ndgrid_single(&row(vec![2.0, 3.0])).unwrap(),
            col(vec![2.0, 3.0])
        );
        assert_eq!(ndgrid_single(&Matrix::zeros((0, 0))).unwrap().dim(), (0, 1));
        let (mx, my) = meshgrid(&row(vec![2.0, 3.0]), None).unwrap();
        assert_eq!(mx, array![[2.0, 3.0], [2.0, 3.0]]);
        assert_eq!(my, array![[2.0, 2.0], [3.0, 3.0]]);

        let (sx, sy) = ndgrid(&scalar(4.0), Some(&scalar(5.0))).unwrap();
        assert_eq!(sx, scalar(4.0));
        assert_eq!(sy, scalar(5.0));

        let empty = Matrix::zeros((1, 0));
        assert_eq!(
            meshgrid(&empty, Some(&row(vec![1.0, 2.0])))
                .unwrap()
                .0
                .dim(),
            (2, 0)
        );
        assert_eq!(
            ndgrid(&empty, Some(&row(vec![1.0, 2.0]))).unwrap().0.dim(),
            (0, 2)
        );
    }

    #[test]
    fn grid_rejects_non_vector_inputs() {
        let matrix = array![[1.0, 2.0], [3.0, 4.0]];
        assert!(meshgrid(&matrix, None).is_err());
        assert!(ndgrid(&row(vec![1.0]), Some(&matrix)).is_err());
    }
}
