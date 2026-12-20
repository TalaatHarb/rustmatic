//! Areas of real polygons and intersections of axis-aligned boxes.

use crate::{Error, Matrix, Result};

/// Computes the unsigned area of polygons along dimension `dim`.
///
/// Corresponding entries of `x` and `y` are vertices. The area is half the
/// absolute shoelace sum, with the last vertex implicitly joined to the first.
/// Dimension 1 treats columns as polygons; dimension 2 treats rows as
/// polygons. Coordinate matrices must have the same shape.
pub fn polyarea(x: &Matrix, y: &Matrix, dim: usize) -> Result<Matrix> {
    if x.dim() != y.dim() {
        return Err(Error::new("polyarea: X and Y must have the same shape"));
    }
    if dim != 1 && dim != 2 {
        return Err(Error::new("polyarea: dimension must be 1 or 2"));
    }
    if x.dim() == (0, 0) {
        return Ok(crate::scalar(0.0));
    }
    let (vertices, polygons) = if dim == 1 {
        (x.nrows(), x.ncols())
    } else {
        (x.ncols(), x.nrows())
    };
    let mut result = if dim == 1 {
        Matrix::zeros((1, polygons))
    } else {
        Matrix::zeros((polygons, 1))
    };
    for polygon in 0..polygons {
        if vertices == 0 {
            continue;
        }
        let coord = |m: &Matrix, vertex| {
            if dim == 1 {
                m[[vertex, polygon]]
            } else {
                m[[polygon, vertex]]
            }
        };
        let (x0, y0) = (coord(x, 0), coord(y, 0));
        let mut sum = 0.0;
        for i in 0..vertices {
            let j = (i + 1) % vertices;
            sum +=
                (coord(x, i) - x0) * (coord(y, j) - y0) - (coord(x, j) - x0) * (coord(y, i) - y0);
        }
        if dim == 1 {
            result[[0, polygon]] = sum.abs() / 2.0;
        } else {
            result[[polygon, 0]] = sum.abs() / 2.0;
        }
    }
    Ok(result)
}

/// Computes pairwise intersection volumes of axis-aligned boxes.
///
/// Each row contains the coordinates of a corner followed by one width per
/// dimension. The result at `(i, j)` is the product of the overlap lengths of
/// row `i` of `a` and row `j` of `b`; disjoint or negative-width overlaps are
/// zero. Both inputs must have the same even number of columns.
pub fn rectint(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.ncols() != b.ncols() || a.ncols() % 2 != 0 {
        return Err(Error::new(
            "rectint: inputs must have the same even number of columns",
        ));
    }
    let len = a
        .nrows()
        .checked_mul(b.nrows())
        .ok_or_else(|| Error::new("rectint: result dimensions are too large"))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(len)
        .map_err(|_| Error::new("rectint: unable to allocate result"))?;
    let dimensions = a.ncols() / 2;
    for i in 0..a.nrows() {
        for j in 0..b.nrows() {
            let mut volume = 1.0;
            for d in 0..dimensions {
                let start = a[[i, d]].max(b[[j, d]]);
                let end =
                    (a[[i, d]] + a[[i, d + dimensions]]).min(b[[j, d]] + b[[j, d + dimensions]]);
                volume *= (end - start).max(0.0);
            }
            output.push(volume);
        }
    }
    Matrix::from_shape_vec((a.nrows(), b.nrows()), output)
        .map_err(|_| Error::new("rectint: result dimensions are too large"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, row};

    #[test]
    fn polygon_areas_support_both_axes_and_orientation() {
        let x = row(vec![0.0, 2.0, 2.0, 0.0]);
        let y = row(vec![0.0, 0.0, 3.0, 3.0]);
        assert_eq!(polyarea(&x, &y, 2).unwrap(), crate::scalar(6.0));
        assert_eq!(
            polyarea(&x.t().to_owned(), &y.t().to_owned(), 1).unwrap(),
            crate::scalar(6.0)
        );
        assert_eq!(
            polyarea(
                &array![[0.0, 0.0], [1.0, 2.0], [1.0, 2.0]],
                &array![[0.0, 0.0], [0.0, 0.0], [1.0, 2.0]],
                1
            )
            .unwrap(),
            row(vec![0.5, 2.0])
        );
        assert!(polyarea(&x, &y.t().to_owned(), 2).is_err());
        assert!(polyarea(&x, &y, 3).is_err());
    }

    #[test]
    fn intersection_volumes_support_rectangles_and_boxes() {
        let a = array![[0.0, 0.0, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0]];
        let b = row(vec![1.0, 1.0, 2.0, 2.0]);
        assert_eq!(rectint(&a, &b).unwrap(), array![[0.0], [0.25]]);
        assert_eq!(
            rectint(
                &row(vec![0.0, 0.0, 0.0, 2.0, 2.0, 2.0]),
                &row(vec![1.0, 1.0, 1.0, 3.0, 3.0, 3.0])
            )
            .unwrap(),
            crate::scalar(1.0)
        );
        assert!(rectint(&a, &row(vec![0.0, 1.0])).is_err());
    }
}
