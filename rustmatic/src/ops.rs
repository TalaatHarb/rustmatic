//! Arithmetic, comparison, logical and elementwise math operations.

use crate::{Error, Matrix, Result, scalar};

/// Applies `f` elementwise with Octave broadcasting (scalars and singleton dimensions expand).
pub fn broadcast(a: &Matrix, b: &Matrix, op: &str, f: impl Fn(f64, f64) -> f64) -> Result<Matrix> {
    let (ar, ac) = a.dim();
    let (br, bc) = b.dim();
    let dim = |x: usize, y: usize| {
        if x == y || y == 1 {
            Some(x)
        } else if x == 1 {
            Some(y)
        } else {
            None
        }
    };
    let (Some(r), Some(c)) = (dim(ar, br), dim(ac, bc)) else {
        return Err(Error::new(format!(
            "operator {op}: nonconformant arguments (op1 is {ar}x{ac}, op2 is {br}x{bc})"
        )));
    };
    Ok(Matrix::from_shape_fn((r, c), |(i, j)| {
        f(a[[if ar == 1 { 0 } else { i }, if ac == 1 { 0 } else { j }]],
          b[[if br == 1 { 0 } else { i }, if bc == 1 { 0 } else { j }]])
    }))
}

/// Expands singleton dimensions of `a` and `b` to their common size (as `bsxfun` does).
pub fn expand_pair(a: &Matrix, b: &Matrix, fname: &str) -> Result<(Matrix, Matrix)> {
    let common = |x: usize, y: usize| -> Result<usize> {
        if x == y || y == 1 {
            Ok(x)
        } else if x == 1 {
            Ok(y)
        } else {
            Err(Error::new(format!(
                "{fname}: dimensions of A and B must match (A is {}x{}, B is {}x{})",
                a.nrows(), a.ncols(), b.nrows(), b.ncols()
            )))
        }
    };
    let dim = (common(a.nrows(), b.nrows())?, common(a.ncols(), b.ncols())?);
    let expand = |m: &Matrix| m.broadcast(dim).map_or_else(|| m.clone(), |v| v.to_owned());
    Ok((expand(a), expand(b)))
}

/// Broadcast elementwise addition, producing `c[i,j] = a[i,j] + b[i,j]`.
pub fn add(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "+", |x, y| x + y) }
/// Broadcast elementwise subtraction, producing `c[i,j] = a[i,j] - b[i,j]`.
pub fn sub(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "-", |x, y| x - y) }
/// Broadcast elementwise (Hadamard) multiplication, producing `c[i,j] = a[i,j] * b[i,j]`.
pub fn emul(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, ".*", |x, y| x * y) }
/// Broadcast elementwise division, producing `c[i,j] = a[i,j] / b[i,j]`.
pub fn ediv(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "./", |x, y| x / y) }
/// Applies elementwise real exponentiation `c[i,j] = a[i,j].powf(b[i,j])`.
pub fn epow(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, ".^", f64::powf) }
/// Returns 1 where corresponding elements are equal and 0 otherwise.
pub fn eq(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "==", |x, y| (x == y) as u8 as f64) }
/// Returns 1 where corresponding elements differ and 0 otherwise.
pub fn ne(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "!=", |x, y| (x != y) as u8 as f64) }
/// Returns an elementwise 0/1 result for the strict inequality `a[i,j] < b[i,j]`.
pub fn lt(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "<", |x, y| (x < y) as u8 as f64) }
/// Returns an elementwise 0/1 result for the inequality `a[i,j] <= b[i,j]`.
pub fn le(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "<=", |x, y| (x <= y) as u8 as f64) }
/// Returns an elementwise 0/1 result for the strict inequality `a[i,j] > b[i,j]`.
pub fn gt(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, ">", |x, y| (x > y) as u8 as f64) }
/// Returns an elementwise 0/1 result for the inequality `a[i,j] >= b[i,j]`.
pub fn ge(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, ">=", |x, y| (x >= y) as u8 as f64) }
/// Applies elementwise logical AND; a nonzero value is treated as true.
pub fn and(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "&", |x, y| (x != 0.0 && y != 0.0) as u8 as f64) }
/// Applies elementwise logical OR; a nonzero value is treated as true.
pub fn or(a: &Matrix, b: &Matrix) -> Result<Matrix> { broadcast(a, b, "|", |x, y| (x != 0.0 || y != 0.0) as u8 as f64) }
/// Applies elementwise logical negation: 1 for zero and 0 for nonzero.
pub fn not(a: &Matrix) -> Matrix { a.mapv(|x| (x == 0.0) as u8 as f64) }
/// Negates every matrix entry.
pub fn neg(a: &Matrix) -> Matrix { a.mapv(|x| -x) }
/// Returns the plain transpose `A^T`, swapping rows and columns.
pub fn transpose(a: &Matrix) -> Matrix { a.t().to_owned() }

/// Computes the elementwise natural logarithm, rejecting negative real inputs.
///
/// Zero maps to negative infinity; NaNs remain NaN. The input's shape is preserved.
pub fn reallog(a: &Matrix) -> Result<Matrix> {
    if a.iter().any(|&value| value < 0.0) {
        return Err(Error::new("reallog: produced complex result"));
    }
    Ok(a.mapv(f64::ln))
}

/// Computes the elementwise real square root, rejecting negative real inputs.
///
/// NaNs remain NaN and the input's shape is preserved.
pub fn realsqrt(a: &Matrix) -> Result<Matrix> {
    if a.iter().any(|&value| value < 0.0) {
        return Err(Error::new("realsqrt: produced complex result"));
    }
    Ok(a.mapv(f64::sqrt))
}

/// Octave `mod`: result has the sign of the divisor.
pub fn modulo(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    broadcast(a, b, "mod", |x, y| if y == 0.0 { x } else { x - (x / y).floor() * y })
}

/// Octave `rem`: result has the sign of the dividend.
pub fn rem(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    broadcast(a, b, "rem", |x, y| if y == 0.0 { x } else { x - (x / y).trunc() * y })
}

pub fn atan2(y: &Matrix, x: &Matrix) -> Result<Matrix> { broadcast(y, x, "atan2", f64::atan2) }

/// Matrix product; a scalar operand degrades to elementwise multiplication.
pub fn mul(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.len() == 1 || b.len() == 1 {
        return emul(a, b);
    }
    if a.ncols() != b.nrows() {
        return Err(Error::new(format!(
            "operator *: nonconformant arguments (op1 is {}x{}, op2 is {}x{})",
            a.nrows(), a.ncols(), b.nrows(), b.ncols()
        )));
    }
    Ok(a.dot(b))
}

/// `a / b`: elementwise for a scalar divisor, otherwise solves `x * b = a`.
pub fn div(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if b.len() == 1 {
        return ediv(a, b);
    }
    Ok(ldiv(&b.t().to_owned(), &a.t().to_owned())?.t().to_owned())
}

/// `a \ b`: solves `a * x = b`; non-square systems get the minimum-norm least-squares solution.
pub fn ldiv(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.len() == 1 {
        return ediv(b, a);
    }
    if a.nrows() != a.ncols() {
        use crate::complex::CMatrix;
        return Ok(crate::decomp::solve(&CMatrix::from_real(a.clone()), &CMatrix::from_real(b.clone()))?.re);
    }
    crate::linalg::solve(a, b)
}

/// Matrix power with an integer exponent (negative exponents use the inverse).
pub fn mpow(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.len() == 1 && b.len() == 1 {
        return epow(a, b);
    }
    if b.len() != 1 || b[[0, 0]].fract() != 0.0 {
        return Err(Error::new("operator ^: only integer matrix powers are supported"));
    }
    if a.nrows() != a.ncols() {
        return Err(Error::new("for x^y, only square matrix arguments are permitted"));
    }
    let mut n = b[[0, 0]] as i64;
    let mut base = if n < 0 { crate::linalg::inv(a)? } else { a.clone() };
    n = n.abs();
    let mut result = Matrix::eye(a.nrows());
    while n > 0 {
        if n & 1 == 1 {
            result = result.dot(&base);
        }
        base = base.dot(&base);
        n >>= 1;
    }
    Ok(result)
}

/// Elementwise unary math function lookup by Octave name.
pub fn unary(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "sin" => f64::sin,
        "cos" => f64::cos,
        "tan" => f64::tan,
        "asin" => f64::asin,
        "acos" => f64::acos,
        "atan" => f64::atan,
        "sinh" => f64::sinh,
        "cosh" => f64::cosh,
        "tanh" => f64::tanh,
        "asinh" => f64::asinh,
        "acosh" => f64::acosh,
        "atanh" => f64::atanh,
        "sec" => |x| 1.0 / x.cos(),
        "csc" => |x| 1.0 / x.sin(),
        "cot" => |x| 1.0 / x.tan(),
        "sind" => |x| if x % 180.0 == 0.0 { 0.0 } else { x.to_radians().sin() },
        "cosd" => |x| if (x - 90.0) % 180.0 == 0.0 { 0.0 } else { x.to_radians().cos() },
        "tand" => |x| if x % 180.0 == 0.0 { 0.0 } else if (x - 90.0) % 180.0 == 0.0 { if (x - 90.0) % 360.0 == 0.0 { f64::INFINITY } else { f64::NEG_INFINITY } } else { x.to_radians().tan() },
        "deg2rad" => f64::to_radians,
        "rad2deg" => f64::to_degrees,
        "exp" => f64::exp,
        "log" => f64::ln,
        "log2" => f64::log2,
        "log10" => f64::log10,
        "sqrt" => f64::sqrt,
        "abs" => f64::abs,
        "floor" => f64::floor,
        "ceil" => f64::ceil,
        "round" => f64::round,
        "fix" => f64::trunc,
        "sign" => |x| if x == 0.0 || x.is_nan() { x } else { x.signum() },
        "gamma" => gamma,
        "factorial" => |x| gamma(x + 1.0).round(),
        "isnan" => |x| x.is_nan() as u8 as f64,
        "isinf" => |x| x.is_infinite() as u8 as f64,
        "isfinite" => |x| x.is_finite() as u8 as f64,
        "cbrt" => f64::cbrt,
        "expm1" => f64::exp_m1,
        "log1p" => f64::ln_1p,
        "exp2" => f64::exp2,
        _ => return None,
    })
}

/// Lanczos approximation of the gamma function.
fn gamma(x: f64) -> f64 {
    if x == x.floor() && x > 0.0 && x < 171.0 {
        return (1..x as u64).map(|i| i as f64).product();
    }
    if x < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma(1.0 - x));
    }
    const G: [f64; 9] = [
        0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8,
        771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905,
        -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let t = x + 7.5;
    let s = G[0] + (1..9).map(|i| G[i] / (x + i as f64)).sum::<f64>();
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * s
}

/// Greatest common divisor / least common multiple helpers.
pub fn gcd(a: f64, b: f64) -> f64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0.0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Returns the least common multiple `|a*b| / gcd(a,b)`, or zero if either input is zero.
pub fn lcm(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 { 0.0 } else { (a * b).abs() / gcd(a, b) }
}

/// Returns whether a finite, integral `n >= 2` has no divisors other than 1 and itself.
pub fn is_prime(n: f64) -> bool {
    if n < 2.0 || n.fract() != 0.0 {
        return false;
    }
    let n = n as u64;
    (2..).take_while(|i| i * i <= n).all(|i| n % i != 0)
}

/// Converts a boolean into an Octave-style 1/0 scalar.
pub fn from_bool(b: bool) -> Matrix {
    scalar(b as u8 as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, row};

    #[test]
    fn expand_pair_broadcasts_singletons() {
        let (a, b) = expand_pair(&row(vec![1.0, 2.0]), &array![[10.0], [20.0]], "bsxfun").unwrap();
        assert_eq!(a, array![[1.0, 2.0], [1.0, 2.0]]);
        assert_eq!(b, array![[10.0, 10.0], [20.0, 20.0]]);
        let e = expand_pair(&row(vec![1.0, 2.0]), &row(vec![1.0, 2.0, 3.0]), "bsxfun").unwrap_err();
        assert_eq!(e.to_string(), "bsxfun: dimensions of A and B must match (A is 1x2, B is 1x3)");
    }

    #[test]
    fn broadcasting() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(add(&a, &scalar(1.0)).unwrap(), array![[2.0, 3.0], [4.0, 5.0]]);
        assert_eq!(add(&a, &row(vec![10.0, 20.0])).unwrap(), array![[11.0, 22.0], [13.0, 24.0]]);
        assert!(add(&a, &row(vec![1.0, 2.0, 3.0])).is_err());
    }

    #[test]
    fn mod_and_rem_signs() {
        assert_eq!(modulo(&scalar(-1.0), &scalar(3.0)).unwrap(), scalar(2.0));
        assert_eq!(rem(&scalar(-1.0), &scalar(3.0)).unwrap(), scalar(-1.0));
    }

    #[test]
    fn matrix_power_and_division() {
        let a = array![[1.0, 1.0], [0.0, 1.0]];
        assert_eq!(mpow(&a, &scalar(3.0)).unwrap(), array![[1.0, 3.0], [0.0, 1.0]]);
        let b = array![[2.0, 0.0], [0.0, 4.0]];
        let x = ldiv(&b, &array![[2.0], [8.0]]).unwrap();
        assert_eq!(x, array![[1.0], [2.0]]);
    }

    #[test]
    fn non_square_division_is_least_squares() {
        let close = |a: &Matrix, b: &Matrix| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
        let a = array![[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]];
        assert!(close(&ldiv(&a, &array![[1.0], [2.0], [2.0]]).unwrap(), &array![[2.0 / 3.0], [0.5]]));
        // Underdetermined and rank-deficient systems give the minimum-norm solution.
        assert!(close(&ldiv(&array![[1.0, 2.0, 3.0]], &scalar(6.0)).unwrap(), &array![[3.0 / 7.0], [6.0 / 7.0], [9.0 / 7.0]]));
        let r = array![[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]];
        assert!(close(&ldiv(&r, &array![[1.0], [2.0], [3.0]]).unwrap(), &array![[0.2], [0.4]]));
        let c = div(&array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &array![[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]).unwrap();
        assert!(close(&c, &array![[1.0, 2.0], [3.0, 4.0]]));
    }

    #[test]
    fn special_functions() {
        assert!((unary("factorial").unwrap()(5.0) - 120.0).abs() < 1e-9);
        assert_eq!(unary("sind").unwrap()(180.0), 0.0);
        assert_eq!(unary("tand").unwrap()(90.0), f64::INFINITY);
        assert_eq!(unary("tand").unwrap()(-90.0), f64::NEG_INFINITY);
        assert!(is_prime(13.0) && !is_prime(15.0));
        assert_eq!(lcm(4.0, 6.0), 12.0);
    }

    #[test]
    fn real_functions_preserve_shape_and_reject_negative_values() {
        assert_eq!(realsqrt(&array![[0.0, 4.0], [9.0, 16.0]]).unwrap(), array![[0.0, 2.0], [3.0, 4.0]]);
        assert_eq!(reallog(&scalar(0.0)).unwrap()[[0, 0]], f64::NEG_INFINITY);
        assert!(realsqrt(&array![[1.0, -1.0]]).is_err());
        assert!(reallog(&array![[1.0, -1.0]]).is_err());
        assert!(reallog(&scalar(f64::NAN)).unwrap()[[0, 0]].is_nan());
    }
}
