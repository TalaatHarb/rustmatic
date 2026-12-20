//! Additional real trigonometric and hyperbolic functions.

/// Hyperbolic secant: `sech(x) = 1 / cosh(x)`.
pub fn sech(x: f64) -> f64 {
    1.0 / x.cosh()
}

/// Hyperbolic cosecant: `csch(x) = 1 / sinh(x)`.
pub fn csch(x: f64) -> f64 {
    1.0 / x.sinh()
}

/// Hyperbolic cotangent: `coth(x) = 1 / tanh(x)`.
pub fn coth(x: f64) -> f64 {
    1.0 / x.tanh()
}

/// Inverse cotangent in radians, using the principal value `atan(1 / x)`.
pub fn acot(x: f64) -> f64 {
    (1.0 / x).atan()
}

/// Inverse tangent in degrees.
pub fn atand(x: f64) -> f64 {
    x.atan().to_degrees()
}

/// Inverse cotangent in degrees, using the principal value `atan(1 / x)`.
pub fn acotd(x: f64) -> f64 {
    acot(x).to_degrees()
}

/// Secant of an angle in degrees, with exact poles at odd multiples of 90°.
pub fn secd(x: f64) -> f64 {
    1.0 / if (x - 90.0) % 180.0 == 0.0 {
        0.0
    } else {
        x.to_radians().cos()
    }
}

/// Cosecant of an angle in degrees, with exact poles at multiples of 180°.
pub fn cscd(x: f64) -> f64 {
    1.0 / if x % 180.0 == 0.0 {
        0.0
    } else {
        x.to_radians().sin()
    }
}

/// Cotangent of an angle in degrees, with exact quadrant zeros and poles.
pub fn cotd(x: f64) -> f64 {
    if (x - 90.0) % 180.0 == 0.0 {
        0.0
    } else if x % 180.0 == 0.0 {
        f64::INFINITY
    } else {
        1.0 / x.to_radians().tan()
    }
}

/// Two-argument inverse tangent in degrees; `y` and `x` determine the quadrant.
pub fn atan2d(y: f64, x: f64) -> f64 {
    y.atan2(x).to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_and_hyperbolic_functions_follow_real_principal_values() {
        assert_eq!(sech(0.0), 1.0);
        assert!(csch(0.0).is_infinite());
        assert_eq!(coth(f64::INFINITY), 1.0);
        assert_eq!(acotd(0.0), 90.0);
        assert_eq!(atand(1.0), 45.0);
        assert_eq!(atan2d(1.0, -1.0), 135.0);
        assert!(acot(f64::NAN).is_nan());
    }

    #[test]
    fn degree_reciprocals_preserve_exact_quadrants() {
        assert!(secd(90.0).is_infinite());
        assert!(cscd(180.0).is_infinite());
        assert_eq!(cotd(-90.0), 0.0);
        assert_eq!(cotd(180.0), f64::INFINITY);
        assert!((secd(60.0) - 2.0).abs() < 1e-12);
    }
}
