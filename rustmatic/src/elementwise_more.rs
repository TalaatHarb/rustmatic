//! Additional elementwise functions: degree-based trigonometry, inverse reciprocal trigonometry, bit manipulation and power helpers.

use crate::{Error, Matrix, Result, scalar};

/// Largest consecutive integer exactly representable as a double, `2^53`.
pub const FLINTMAX: f64 = 9_007_199_254_740_992.0;

const BIT_MASK_53: u64 = (1u64 << 53) - 1;

/// Dispatches the builtins implemented in this module. Returns Ok(None) for other names.
///
/// Handled names: `asind`, `acosd`, `asecd`, `acscd`, `asec`, `acsc`, `asech`, `acsch`,
/// `acoth`, `pow2`, `realpow`, `signbit`, `chop`, `bitand`, `bitor`, `bitxor`, `bitshift`,
/// `bitcmp`, `bitget`, `bitset`, `rat` (two-output form only), `perms`, `flintmax`,
/// `realmax` and `realmin`.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let result = match name {
        "asind" => map1(name, args, |x| real_domain(name, x, (-1.0..=1.0).contains(&x), x.asin().to_degrees()))?,
        "acosd" => map1(name, args, |x| real_domain(name, x, (-1.0..=1.0).contains(&x), x.acos().to_degrees()))?,
        "asecd" => map1(name, args, |x| asec(x).map(f64::to_degrees).ok_or_else(|| complex_err(name)))?,
        "acscd" => map1(name, args, |x| acsc(x).map(f64::to_degrees).ok_or_else(|| complex_err(name)))?,
        "asec" => map1(name, args, |x| asec(x).ok_or_else(|| complex_err(name)))?,
        "acsc" => map1(name, args, |x| acsc(x).ok_or_else(|| complex_err(name)))?,
        "asech" => map1(name, args, |x| asech(x).ok_or_else(|| complex_err(name)))?,
        "acsch" => map1(name, args, |x| Ok(acsch(x)))?,
        "acoth" => map1(name, args, |x| acoth(x).ok_or_else(|| complex_err(name)))?,
        "pow2" => match args {
            [x] => x.mapv(f64::exp2),
            [f, e] => zip2(name, f, e, |f, e| Ok(pow2(f, e)))?,
            _ => return Err(invalid(name)),
        },
        "realpow" => match args {
            [x, y] => zip2(name, x, y, |x, y| realpow(x, y).ok_or_else(|| Error::new("realpow: produced complex result")))?,
            _ => return Err(invalid(name)),
        },
        "signbit" => map1(name, args, |x| Ok(x.is_sign_negative() as u8 as f64))?,
        "chop" => match args {
            [x, n] => chop_matrix(x, n, &scalar(10.0))?,
            [x, n, b] => chop_matrix(x, n, b)?,
            _ => return Err(invalid(name)),
        },
        "bitand" | "bitor" | "bitxor" => match args {
            [a, b] => zip2(name, a, b, |a, b| {
                let (a, b) = (bit_int(name, a)?, bit_int(name, b)?);
                Ok(match name {
                    "bitand" => a & b,
                    "bitor" => a | b,
                    _ => a ^ b,
                } as f64)
            })?,
            _ => return Err(invalid(name)),
        },
        "bitshift" => match args {
            [a, n] => bitshift_matrix(a, n, 53)?,
            [a, n, bits] => {
                let bits = crate::as_scalar(bits)?;
                if bits < 1.0 || bits.fract() != 0.0 {
                    return Err(Error::new("bitshift: N must be a positive integer"));
                }
                bitshift_matrix(a, n, bits.min(53.0) as u32)?
            }
            _ => return Err(invalid(name)),
        },
        "bitcmp" => match args {
            [_] => map1(name, args, |x| Ok(bitcmp(bit_int(name, x)?, 53) as f64))?,
            [_, k] => {
                let k = crate::as_scalar(k).map_err(|_| Error::new("bitcmp: K must be a scalar"))?;
                if !(1.0..=53.0).contains(&k) || k.fract() != 0.0 {
                    return Err(Error::new("bitcmp: K must be in the range [1,53]"));
                }
                map1(name, &args[..1], |x| Ok(bitcmp(bit_int(name, x)?, k as u32) as f64))?
            }
            _ => return Err(invalid(name)),
        },
        "bitget" => match args {
            [a, n] => zip2(name, a, n, |a, n| Ok(((bit_int(name, a)? >> (bit_pos(name, n)? - 1)) & 1) as f64))?,
            _ => return Err(invalid(name)),
        },
        "bitset" => {
            let one = scalar(1.0);
            let (a, n, v) = match args {
                [a, n] => (a, n, &one),
                [a, n, v] => (a, n, v),
                _ => return Err(invalid(name)),
            };
            zip3(name, a, n, v, |a, n, v| {
                let (a, bit) = (bit_int(name, a)?, 1u64 << (bit_pos(name, n)? - 1));
                Ok(if v != 0.0 { a | bit } else { a & !bit } as f64)
            })?
        }
        "rat" => {
            if nargout < 2 {
                return Ok(None);
            }
            let (n, d) = match args {
                [x] => rat(x, None)?,
                [x, tol] => rat(x, Some(crate::as_scalar(tol)?))?,
                _ => return Err(invalid(name)),
            };
            return Ok(Some(vec![n, d]));
        }
        "perms" => match args {
            [v] => perms(v),
            _ => return Err(invalid(name)),
        },
        "flintmax" => match args {
            [] => scalar(FLINTMAX),
            _ => return Err(invalid(name)),
        },
        "realmax" => constant_dims(name, args, f64::MAX)?,
        "realmin" => constant_dims(name, args, f64::MIN_POSITIVE)?,
        _ => return Ok(None),
    };
    Ok(Some(vec![result]))
}

fn invalid(name: &str) -> Error {
    Error::new(format!("Invalid call to {name}"))
}

fn complex_err(name: &str) -> Error {
    Error::new(format!("{name}: complex results are not supported (argument outside the real domain)"))
}

fn real_domain(name: &str, x: f64, ok: bool, value: f64) -> Result<f64> {
    if ok || x.is_nan() { Ok(value) } else { Err(complex_err(name)) }
}

fn map1(name: &str, args: &[Matrix], f: impl Fn(f64) -> Result<f64>) -> Result<Matrix> {
    let [x] = args else { return Err(invalid(name)) };
    let v = x.iter().map(|&v| f(v)).collect::<Result<Vec<_>>>()?;
    Ok(Matrix::from_shape_vec(x.raw_dim(), v).unwrap())
}

fn common_shape(name: &str, ms: &[&Matrix]) -> Result<(usize, usize)> {
    let mut shape = (1, 1);
    for m in ms.iter().filter(|m| m.len() != 1) {
        if shape == (1, 1) {
            shape = m.dim();
        } else if m.dim() != shape {
            return Err(Error::new(format!("{name}: nonconformant arguments")));
        }
    }
    Ok(shape)
}

fn at(m: &Matrix, i: usize, j: usize) -> f64 {
    if m.len() == 1 { m[[0, 0]] } else { m[[i, j]] }
}

fn zip2(name: &str, a: &Matrix, b: &Matrix, f: impl Fn(f64, f64) -> Result<f64>) -> Result<Matrix> {
    zip3(name, a, b, &scalar(0.0), |x, y, _| f(x, y))
}

fn zip3(name: &str, a: &Matrix, b: &Matrix, c: &Matrix, f: impl Fn(f64, f64, f64) -> Result<f64>) -> Result<Matrix> {
    let (r, cols) = common_shape(name, &[a, b, c])?;
    let mut out = Matrix::zeros((r, cols));
    for i in 0..r {
        for j in 0..cols {
            out[[i, j]] = f(at(a, i, j), at(b, i, j), at(c, i, j))?;
        }
    }
    Ok(out)
}

fn constant_dims(name: &str, args: &[Matrix], value: f64) -> Result<Matrix> {
    let dim = |m: &Matrix| -> Result<usize> {
        let v = crate::as_scalar(m)?;
        if v < 0.0 || v.fract() != 0.0 {
            return Err(Error::new(format!("{name}: dimensions must be non-negative integers")));
        }
        Ok(v as usize)
    };
    let (r, c) = match args {
        [] => (1, 1),
        [n] if n.len() == 2 => (dim(&scalar(n[[0, 0]]))?, dim(&scalar(n[[0, 1]]))?),
        [n] => {
            let n = dim(n)?;
            (n, n)
        }
        [r, c] => (dim(r)?, dim(c)?),
        _ => return Err(invalid(name)),
    };
    Ok(Matrix::from_elem((r, c), value))
}

/// Inverse secant in radians: `asec(x) = acos(1/x)`.
///
/// Real only for `|x| >= 1` (including ±Inf, which map to `pi/2`); returns `None` where the
/// principal value would be complex. NaN propagates.
pub fn asec(x: f64) -> Option<f64> {
    (x.is_nan() || x.abs() >= 1.0).then(|| (1.0 / x).acos())
}

/// Inverse cosecant in radians: `acsc(x) = asin(1/x)`.
///
/// Real only for `|x| >= 1`; returns `None` where the principal value would be complex.
pub fn acsc(x: f64) -> Option<f64> {
    (x.is_nan() || x.abs() >= 1.0).then(|| (1.0 / x).asin())
}

/// Inverse hyperbolic secant: `asech(x) = acosh(1/x)`.
///
/// Real only for `0 <= x <= 1` (`asech(0) = Inf`); returns `None` otherwise.
pub fn asech(x: f64) -> Option<f64> {
    (x.is_nan() || (0.0..=1.0).contains(&x)).then(|| (1.0 / x).acosh())
}

/// Inverse hyperbolic cosecant: `acsch(x) = asinh(1/x)`, real for every real `x`
/// (`acsch(±0) = ±Inf`).
pub fn acsch(x: f64) -> f64 {
    (1.0 / x).asinh()
}

/// Inverse hyperbolic cotangent: `acoth(x) = atanh(1/x)`.
///
/// Real only for `|x| >= 1` (`acoth(±1) = ±Inf`); returns `None` for `|x| < 1`.
pub fn acoth(x: f64) -> Option<f64> {
    (x.is_nan() || x.abs() >= 1.0).then(|| (1.0 / x).atanh())
}

/// Scaled power of two: `pow2(f, e) = f * 2^e` (the inverse of `[f, e] = log2(x)`).
pub fn pow2(f: f64, e: f64) -> f64 {
    f * e.exp2()
}

/// Real power `x^y`; returns `None` when the result would be complex, i.e. a negative
/// finite or infinite base raised to a finite non-integer exponent.
pub fn realpow(x: f64, y: f64) -> Option<f64> {
    (!(x < 0.0 && y.is_finite() && y.fract() != 0.0)).then(|| x.powf(y))
}

/// Rounds `x` to `ndigits` significant digits in the given `base`, as Octave's `chop`:
/// `inc = base^(floor(log_base(|x|)) + 1 - ndigits)` and the result is `round(x / inc) * inc`.
pub fn chop(x: f64, ndigits: f64, base: f64) -> f64 {
    let magnitude = if x == 0.0 { 1.0 } else { x.abs() };
    let inc = base.powf((magnitude.ln() / base.ln()).floor() + 1.0 - ndigits);
    (x / inc).round() * inc
}

fn chop_matrix(x: &Matrix, n: &Matrix, b: &Matrix) -> Result<Matrix> {
    zip3("chop", x, n, b, |x, n, b| Ok(chop(x, n, b)))
}

fn bit_int(name: &str, x: f64) -> Result<u64> {
    if x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x <= FLINTMAX {
        Ok(x as u64)
    } else {
        Err(Error::new(format!("{name}: inputs must be non-negative integers no greater than flintmax")))
    }
}

fn bit_pos(name: &str, n: f64) -> Result<u32> {
    if (1.0..=53.0).contains(&n) && n.fract() == 0.0 {
        Ok(n as u32)
    } else {
        Err(Error::new(format!("{name}: N must be in the range [1,53]")))
    }
}

/// Shifts the bits of `a` by `n` places (left for positive `n`, right for negative `n`)
/// and keeps only the low `nbits` bits (at most 53, the double mantissa width): this is
/// `floor(a * 2^n) mod 2^nbits`.
pub fn bitshift(a: u64, n: i64, nbits: u32) -> u64 {
    let mask = BIT_MASK_53 >> (53 - nbits.clamp(1, 53));
    let shifted = match n {
        0.. if n < 64 => a << n,
        ..0 if n > -64 => a >> -n,
        _ => 0,
    };
    shifted & mask
}

fn bitshift_matrix(a: &Matrix, n: &Matrix, nbits: u32) -> Result<Matrix> {
    zip2("bitshift", a, n, |a, n| {
        if !n.is_finite() || n.fract() != 0.0 {
            return Err(Error::new("bitshift: N must be an integer"));
        }
        Ok(bitshift(bit_int("bitshift", a)?, n as i64, nbits) as f64)
    })
}

/// `k`-bit complement of `a`: flips the low `k` bits, i.e. `(2^k - 1) - (a mod 2^k)`.
/// Octave's default for doubles is `k = 53`.
pub fn bitcmp(a: u64, k: u32) -> u64 {
    let mask = BIT_MASK_53 >> (53 - k.clamp(1, 53));
    (a & mask) ^ mask
}

/// Continued-fraction terms `[a0, a1, a2, ...]` of `x` such that
/// `x ≈ a0 + 1/(a1 + 1/(a2 + ...))` within absolute tolerance `tol`, using Octave's
/// nearest-integer (`round`) expansion as in `rat`. Infinite inputs are treated as 0
/// (Octave substitutes 0 before expanding); NaN yields `[NaN]`.
pub fn rat_terms(x: f64, tol: f64) -> Vec<f64> {
    let y = if x.is_infinite() { 0.0 } else { x };
    let mut terms = vec![y.round()];
    expand(y, tol, |step| terms.push(step));
    terms
}

/// Runs Octave's `rat` continued-fraction loop; returns the convergent `(n, d)`.
fn expand(y: f64, tol: f64, mut on_step: impl FnMut(f64)) -> (f64, f64) {
    let (mut n, mut d) = (y.round(), 1.0);
    let (mut lastn, mut lastd) = (1.0, 0.0);
    let mut frac = y - n;
    for _ in 0..1000 {
        if !((y - n / d).abs() >= tol) {
            break;
        }
        let flip = 1.0 / frac;
        let step = flip.round();
        on_step(step);
        (n, lastn) = (n * step + lastn, n);
        (d, lastd) = (d * step + lastd, d);
        frac = flip - step;
    }
    (n, d)
}

/// Rational approximation `x ≈ n ./ d` (Octave `[n, d] = rat(x, tol)`), elementwise.
///
/// Each element is expanded as a continued fraction until `|x - n/d| < tol`; the default
/// tolerance is `1e-6 * norm(x(:), 1)` with infinite entries counted as 0. Signs are moved to
/// the numerator so `d >= 0`, and `±Inf` becomes `±1/0`. The output keeps the shape of `x`.
pub fn rat(x: &Matrix, tol: Option<f64>) -> Result<(Matrix, Matrix)> {
    let finite = |v: f64| if v.is_infinite() { 0.0 } else { v };
    let tol = tol.unwrap_or_else(|| 1e-6 * x.iter().map(|&v| finite(v).abs()).sum::<f64>());
    let mut num = Matrix::zeros(x.raw_dim());
    let mut den = Matrix::zeros(x.raw_dim());
    for ((idx, &v), out_d) in x.indexed_iter().zip(den.iter_mut()) {
        let (n, d) = if v.is_infinite() {
            (v.signum(), 0.0)
        } else {
            let (n, d) = expand(v, tol, |_| ());
            (n * sign(d), d.abs())
        };
        num[idx] = n;
        *out_d = d;
    }
    Ok((num, den))
}

fn sign(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() { x } else { x.signum() }
}

/// String rational approximation of a single value in at most `len` characters, following
/// Octave's `rats` algorithm: continued-fraction convergents are tried until the `n/d` text
/// would exceed `len` or the expansion converges. Integers print without a denominator.
fn rat_string(val: f64, len: usize) -> String {
    let imax = i32::MAX as f64;
    if val.is_infinite() {
        return if val > 0.0 { "Inf" } else { "-Inf" }.to_string();
    }
    if val.is_nan() {
        return "NaN".to_string();
    }
    if val.round() == val || val.abs() >= imax {
        return format!("{}", val.round());
    }
    let (mut lastn, mut lastd) = (1.0, 0.0);
    let (mut n, mut d) = (val.round(), 1.0);
    let mut frac = val - n;
    let mut s = format!("{}", n);
    let mut accepted = (n, d);
    loop {
        let flip = 1.0 / frac;
        let step = flip.round();
        let (nextn, nextd) = (n, d);
        if flip.abs() > imax {
            break;
        }
        frac = flip - step;
        n = step * n + lastn;
        d = step * d + lastd;
        (lastn, lastd) = (nextn, nextd);
        let candidate = format!("{}/{}", n, d);
        let limit = if n < 0.0 && d < 0.0 { len + 2 } else { len };
        if candidate.len() > limit || n.abs() >= imax || d.abs() >= imax {
            break;
        }
        s = candidate;
        accepted = (n, d);
    }
    if accepted.1 < 0.0 {
        s = format!("{}/{}", -accepted.0, -accepted.1);
    }
    s
}

/// Approximates Octave's `rats(x, len)` text: every element is converted to its best
/// rational approximation `n/d` fitting in `len` characters (default 10), right-aligned
/// in a field of width `len`; fields are separated by two spaces and rows by newlines.
/// Integers appear without a denominator; ±Inf and NaN print as `Inf`, `-Inf`, `NaN`.
pub fn rats_string(x: &Matrix, len: Option<usize>) -> String {
    let len = len.filter(|&l| l > 0).unwrap_or(10);
    x.rows()
        .into_iter()
        .map(|r| r.iter().map(|&v| format!("{:>len$}", rat_string(v, len))).collect::<Vec<_>>().join("  "))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Octave's continued-fraction text for `rat(x)` from the terms of [`rat_terms`]:
/// `[3, 7, 16]` becomes `3 + 1/(7 + 1/16)`; a negative final term is parenthesised, as in
/// `1 + 1/(-4)`.
pub fn rat_text(terms: &[f64]) -> String {
    let int = |t: f64| if t.is_nan() { "NaN".to_string() } else { format!("{}", t as i64) };
    let Some((&first, rest)) = terms.split_first() else { return String::new() };
    let mut s = int(first);
    let n = rest.len();
    for (k, &t) in rest.iter().enumerate() {
        let last = k + 1 == n;
        if last && t >= 0.0 {
            s += &format!(" + 1/{}", int(t));
        } else {
            s += &format!(" + 1/({}", int(t));
        }
    }
    let opens = if rest.last().is_some_and(|&t| t >= 0.0) { n - 1 } else { n };
    s + &")".repeat(opens)
}

/// All permutations of the elements of `v` (taken in column-major order) as rows, in
/// Octave's order: reverse lexicographic order of the element positions, so
/// `perms([1 2 3]) = [3 2 1; 3 1 2; 2 3 1; 2 1 3; 1 3 2; 1 2 3]`. An empty input gives a
/// 1x0 result; `n` elements give `n!` rows.
pub fn perms(v: &Matrix) -> Matrix {
    let vals: Vec<f64> = v.t().iter().copied().collect();
    let n = vals.len();
    if n == 0 {
        return Matrix::zeros((1, 0));
    }
    let mut idx: Vec<usize> = (0..n).rev().collect();
    let mut rows = Vec::new();
    loop {
        rows.extend(idx.iter().map(|&i| vals[i]));
        // Previous permutation in lexicographic order.
        let Some(i) = (1..n).rev().find(|&i| idx[i - 1] > idx[i]) else { break };
        let j = (i..n).rev().find(|&j| idx[j] < idx[i - 1]).unwrap();
        idx.swap(i - 1, j);
        idx[i..].reverse();
    }
    let r = rows.len() / n;
    Matrix::from_shape_vec((r, n), rows).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, row};

    fn call(name: &str, args: &[Matrix]) -> Result<Matrix> {
        Ok(dispatch(name, args, 1)?.unwrap().remove(0))
    }

    #[test]
    fn rat_text_nests_continued_fractions() {
        assert_eq!(rat_text(&[3.0, 7.0, 16.0]), "3 + 1/(7 + 1/16)");
        assert_eq!(rat_text(&[1.0, -4.0]), "1 + 1/(-4)");
        assert_eq!(rat_text(&[5.0]), "5");
        assert_eq!(rat_text(&[]), "");
        assert_eq!(rat_text(&rat_terms(std::f64::consts::PI, 1e-6)), "3 + 1/(7 + 1/16)");
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn degree_and_reciprocal_inverses() {
        assert!(close(call("asind", &[scalar(0.5)]).unwrap()[[0, 0]], 30.0));
        assert!(close(call("acosd", &[scalar(0.5)]).unwrap()[[0, 0]], 60.0));
        assert!(close(call("asecd", &[scalar(2.0)]).unwrap()[[0, 0]], 60.0));
        assert!(close(call("acscd", &[scalar(2.0)]).unwrap()[[0, 0]], 30.0));
        assert!(close(asec(-1.0).unwrap(), std::f64::consts::PI));
        assert!(close(acsc(1.0).unwrap(), std::f64::consts::FRAC_PI_2));
        assert_eq!(asech(0.0), Some(f64::INFINITY));
        assert_eq!(acsch(0.0), f64::INFINITY);
        assert_eq!(acoth(1.0), Some(f64::INFINITY));
        assert!(call("acosd", &[scalar(2.0)]).unwrap_err().0.contains("complex"));
        for name in ["asec", "acsc", "acoth"] {
            assert!(call(name, &[scalar(0.5)]).is_err());
        }
        assert!(call("asech", &[scalar(-0.5)]).is_err());
        assert!(call("asind", &[scalar(f64::NAN)]).unwrap()[[0, 0]].is_nan());
        assert_eq!(call("asec", &[]).unwrap_err().0, "Invalid call to asec");
    }

    #[test]
    fn powers_signbit_and_chop() {
        assert_eq!(call("pow2", &[row(vec![0.0, 3.0, -1.0])]).unwrap(), row(vec![1.0, 8.0, 0.5]));
        assert_eq!(call("pow2", &[row(vec![3.0, 0.5]), scalar(2.0)]).unwrap(), row(vec![12.0, 2.0]));
        assert_eq!(call("realpow", &[scalar(-2.0), row(vec![2.0, 3.0])]).unwrap(), row(vec![4.0, -8.0]));
        assert_eq!(call("realpow", &[scalar(-2.0), scalar(0.5)]).unwrap_err().0, "realpow: produced complex result");
        assert!(call("realpow", &[row(vec![1.0, 2.0]), row(vec![1.0, 2.0, 3.0])]).is_err());
        assert_eq!(
            call("signbit", &[row(vec![-1.0, -0.0, 0.0, f64::NEG_INFINITY, 2.0])]).unwrap(),
            row(vec![1.0, 1.0, 0.0, 1.0, 0.0])
        );
        assert!(close(call("chop", &[scalar(std::f64::consts::PI), scalar(3.0)]).unwrap()[[0, 0]], 3.14));
        assert_eq!(call("chop", &[scalar(0.0), scalar(2.0)]).unwrap()[[0, 0]], 0.0);
        assert_eq!(call("chop", &[scalar(13.0), scalar(2.0), scalar(2.0)]).unwrap()[[0, 0]], 12.0);
    }

    #[test]
    fn bit_operations() {
        assert_eq!(call("bitand", &[row(vec![12.0, 7.0]), scalar(10.0)]).unwrap(), row(vec![8.0, 2.0]));
        assert_eq!(call("bitor", &[scalar(12.0), scalar(10.0)]).unwrap()[[0, 0]], 14.0);
        assert_eq!(call("bitxor", &[scalar(12.0), scalar(10.0)]).unwrap()[[0, 0]], 6.0);
        assert!(call("bitand", &[scalar(1.5), scalar(1.0)]).is_err());
        assert!(call("bitor", &[scalar(-1.0), scalar(1.0)]).is_err());
        assert_eq!(call("bitshift", &[scalar(1.0), row(vec![3.0, -1.0])]).unwrap(), row(vec![8.0, 0.0]));
        assert_eq!(call("bitshift", &[scalar(10.0), scalar(-1.0)]).unwrap()[[0, 0]], 5.0);
        assert_eq!(call("bitshift", &[scalar(255.0), scalar(1.0), scalar(8.0)]).unwrap()[[0, 0]], 254.0);
        assert_eq!(call("bitshift", &[scalar(FLINTMAX / 2.0), scalar(1.0)]).unwrap()[[0, 0]], 0.0);
        assert_eq!(call("bitcmp", &[scalar(7.0), scalar(4.0)]).unwrap()[[0, 0]], 8.0);
        assert_eq!(call("bitcmp", &[scalar(11.0), scalar(6.0)]).unwrap()[[0, 0]], 52.0);
        assert_eq!(call("bitcmp", &[scalar(0.0)]).unwrap()[[0, 0]], FLINTMAX - 1.0);
        assert_eq!(call("bitget", &[scalar(10.0), row(vec![1.0, 2.0, 4.0])]).unwrap(), row(vec![0.0, 1.0, 1.0]));
        assert!(call("bitget", &[scalar(1.0), scalar(54.0)]).is_err());
        assert_eq!(call("bitset", &[scalar(10.0), scalar(1.0)]).unwrap()[[0, 0]], 11.0);
        assert_eq!(call("bitset", &[scalar(10.0), row(vec![2.0, 3.0]), scalar(0.0)]).unwrap(), row(vec![8.0, 10.0]));
    }

    #[test]
    fn rational_approximation() {
        let out = dispatch("rat", &[array![[0.5, -0.75], [f64::INFINITY, 3.0]]], 2).unwrap().unwrap();
        assert_eq!(out[0], array![[1.0, -3.0], [1.0, 3.0]]);
        assert_eq!(out[1], array![[2.0, 4.0], [0.0, 1.0]]);
        let out = dispatch("rat", &[scalar(std::f64::consts::PI), scalar(2e-3)], 2).unwrap().unwrap();
        assert_eq!((out[0][[0, 0]], out[1][[0, 0]]), (22.0, 7.0));
        let out = dispatch("rat", &[scalar(std::f64::consts::PI)], 2).unwrap().unwrap();
        assert_eq!((out[0][[0, 0]], out[1][[0, 0]]), (355.0, 113.0));
        assert!(dispatch("rat", &[scalar(0.5)], 1).unwrap().is_none());
        assert_eq!(rat_terms(std::f64::consts::PI, 1e-6 * std::f64::consts::PI), vec![3.0, 7.0, 16.0]);
        assert_eq!(rats_string(&array![[0.5, 0.25], [-1.0 / 3.0, 2.0]], Some(6)), "   1/2     1/4\n  -1/3       2");
        assert_eq!(rats_string(&scalar(std::f64::consts::PI), None), "   355/113");
    }

    #[test]
    fn permutations_and_constants() {
        assert_eq!(
            call("perms", &[row(vec![1.0, 2.0, 3.0])]).unwrap(),
            array![[3.0, 2.0, 1.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0], [2.0, 1.0, 3.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0]]
        );
        assert_eq!(call("perms", &[row(vec![5.0, 9.0])]).unwrap(), array![[9.0, 5.0], [5.0, 9.0]]);
        assert_eq!(call("perms", &[Matrix::zeros((0, 0))]).unwrap().dim(), (1, 0));
        assert_eq!(call("flintmax", &[]).unwrap()[[0, 0]], 2f64.powi(53));
        assert_eq!(call("realmax", &[scalar(2.0)]).unwrap(), Matrix::from_elem((2, 2), f64::MAX));
        assert_eq!(call("realmin", &[]).unwrap()[[0, 0]], f64::MIN_POSITIVE);
        assert!(dispatch("sin", &[scalar(1.0)], 1).unwrap().is_none());
    }
}
