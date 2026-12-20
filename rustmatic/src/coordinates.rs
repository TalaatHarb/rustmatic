//! Real Cartesian, polar, cylindrical and spherical coordinate conversions.

use crate::{Error, Matrix, Result};

fn common_shape(inputs: &[&Matrix]) -> Result<(usize, usize)> {
    let mut shape = None;
    for input in inputs {
        if input.len() != 1 {
            if let Some(previous) = shape {
                if previous != input.dim() {
                    return Err(Error::new(
                        "coordinate inputs must have the same size or be scalars",
                    ));
                }
            } else {
                shape = Some(input.dim());
            }
        }
    }
    Ok(shape.unwrap_or((1, 1)))
}

fn at(input: &Matrix, i: usize, j: usize) -> f64 {
    if input.len() == 1 {
        input[[0, 0]]
    } else {
        input[[i, j]]
    }
}

/// Converts Cartesian coordinates to polar coordinates.
///
/// The returned angle is `atan2(y, x)` in radians and the radius is
/// `sqrt(x² + y²)`. Inputs must have identical shapes or be scalars.
pub fn cart2pol(x: &Matrix, y: &Matrix) -> Result<(Matrix, Matrix)> {
    let shape = common_shape(&[x, y])?;
    let theta = Matrix::from_shape_fn(shape, |(i, j)| at(y, i, j).atan2(at(x, i, j)));
    let radius = Matrix::from_shape_fn(shape, |(i, j)| at(x, i, j).hypot(at(y, i, j)));
    Ok((theta, radius))
}

/// Converts polar angle in radians and radius into Cartesian coordinates.
///
/// Returns `(r cos(theta), r sin(theta))`. Inputs must have identical shapes
/// or be scalars.
pub fn pol2cart(theta: &Matrix, radius: &Matrix) -> Result<(Matrix, Matrix)> {
    let shape = common_shape(&[theta, radius])?;
    let x = Matrix::from_shape_fn(shape, |(i, j)| at(radius, i, j) * at(theta, i, j).cos());
    let y = Matrix::from_shape_fn(shape, |(i, j)| at(radius, i, j) * at(theta, i, j).sin());
    Ok((x, y))
}

/// Converts Cartesian to cylindrical coordinates, preserving and expanding `z`.
pub fn cart2cyl(x: &Matrix, y: &Matrix, z: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let shape = common_shape(&[x, y, z])?;
    let (theta, radius) = cart2pol(&expand(x, shape)?, &expand(y, shape)?)?;
    Ok((theta, radius, expand(z, shape)?))
}

/// Converts cylindrical to Cartesian coordinates, preserving and expanding `z`.
pub fn cyl2cart(theta: &Matrix, radius: &Matrix, z: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let shape = common_shape(&[theta, radius, z])?;
    let (x, y) = pol2cart(&expand(theta, shape)?, &expand(radius, shape)?)?;
    Ok((x, y, expand(z, shape)?))
}

/// Converts Cartesian coordinates to spherical `(azimuth, elevation, radius)`.
///
/// Azimuth is measured from the positive x-axis and elevation from the xy
/// plane, both in radians. Radius is distance from the origin. Inputs must
/// have identical shapes or be scalars.
pub fn cart2sph(x: &Matrix, y: &Matrix, z: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let shape = common_shape(&[x, y, z])?;
    let theta = Matrix::from_shape_fn(shape, |(i, j)| at(y, i, j).atan2(at(x, i, j)));
    let phi = Matrix::from_shape_fn(shape, |(i, j)| {
        at(z, i, j).atan2(at(x, i, j).hypot(at(y, i, j)))
    });
    let radius = Matrix::from_shape_fn(shape, |(i, j)| {
        at(x, i, j).hypot(at(y, i, j)).hypot(at(z, i, j))
    });
    Ok((theta, phi, radius))
}

/// Converts spherical `(azimuth, elevation, radius)` to Cartesian coordinates.
///
/// Angles are in radians; elevation is measured from the xy plane. Inputs
/// must have identical shapes or be scalars.
pub fn sph2cart(theta: &Matrix, phi: &Matrix, radius: &Matrix) -> Result<(Matrix, Matrix, Matrix)> {
    let shape = common_shape(&[theta, phi, radius])?;
    let x = Matrix::from_shape_fn(shape, |(i, j)| {
        at(radius, i, j) * at(phi, i, j).cos() * at(theta, i, j).cos()
    });
    let y = Matrix::from_shape_fn(shape, |(i, j)| {
        at(radius, i, j) * at(phi, i, j).cos() * at(theta, i, j).sin()
    });
    let z = Matrix::from_shape_fn(shape, |(i, j)| at(radius, i, j) * at(phi, i, j).sin());
    Ok((x, y, z))
}

/// Expands a scalar coordinate to `shape`, or verifies an existing shape.
pub fn expand(coordinate: &Matrix, shape: (usize, usize)) -> Result<Matrix> {
    if coordinate.len() == 1 {
        Ok(Matrix::from_elem(shape, coordinate[[0, 0]]))
    } else if coordinate.dim() == shape {
        Ok(coordinate.clone())
    } else {
        Err(Error::new(
            "coordinate inputs must have the same size or be scalars",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, row, scalar};

    #[test]
    fn polar_roundtrip_and_scalar_expansion() {
        let x = row(vec![0.0, 3.0, -3.0]);
        let y = scalar(4.0);
        let (theta, r) = cart2pol(&x, &y).unwrap();
        assert_eq!(r, row(vec![4.0, 5.0, 5.0]));
        let (rx, ry) = pol2cart(&theta, &r).unwrap();
        assert!((rx - &x).iter().all(|v| v.abs() < 1e-12));
        assert!((ry - 4.0).iter().all(|v| v.abs() < 1e-12));
        assert!(cart2pol(&row(vec![1.0, 2.0]), &array![[1.0], [2.0]]).is_err());
        let (theta, radius, z) =
            cart2cyl(&scalar(0.0), &scalar(1.0), &row(vec![2.0, 3.0])).unwrap();
        assert_eq!(radius, row(vec![1.0, 1.0]));
        assert_eq!(z, row(vec![2.0, 3.0]));
        assert_eq!(theta, row(vec![std::f64::consts::FRAC_PI_2; 2]));
    }

    #[test]
    fn spherical_roundtrip_and_empty_shapes() {
        let x = row(vec![1.0, 0.0]);
        let y = row(vec![1.0, 0.0]);
        let z = scalar(1.0);
        let (theta, phi, radius) = cart2sph(&x, &y, &z).unwrap();
        let (rx, ry, rz) = sph2cart(&theta, &phi, &radius).unwrap();
        assert!((rx - x).iter().all(|v| v.abs() < 1e-12));
        assert!((ry - y).iter().all(|v| v.abs() < 1e-12));
        assert!((rz - 1.0).iter().all(|v| v.abs() < 1e-12));
        assert_eq!(
            cart2pol(&Matrix::zeros((0, 2)), &scalar(1.0))
                .unwrap()
                .0
                .dim(),
            (0, 2)
        );
        assert!(cart2sph(&scalar(0.0), &row(vec![1.0, 2.0]), &array![[1.0], [2.0]]).is_err());
    }
}
