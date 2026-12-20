//! Name-based dispatch of numeric builtins, shared by the interpreter and transpiled programs.

use crate::{Error, Matrix, Result, linalg, ops, reduce, row, scalar};
use std::cell::Cell;

thread_local! {
    static SEED: Cell<u64> = const { Cell::new(0x2545_F491_4F6C_DD1D) };
}

/// Uniform random number in [0, 1) (xorshift64*; deterministic unless reseeded).
pub fn rand_f64() -> f64 {
    SEED.with(|s| {
        let mut x = s.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s.set(x);
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    })
}

/// Reseeds the random generator.
pub fn seed(n: u64) {
    SEED.with(|s| s.set(n.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1));
}

/// True if `name` is a zero-argument constant such as `pi`.
pub fn constant(name: &str) -> Option<f64> {
    Some(match name {
        "pi" => std::f64::consts::PI,
        "e" => std::f64::consts::E,
        "Inf" | "inf" => f64::INFINITY,
        "NaN" | "nan" | "NA" => f64::NAN,
        "eps" => f64::EPSILON,
        "true" => 1.0,
        "false" => 0.0,
        _ => return None,
    })
}

fn usize_arg(m: &Matrix, fname: &str) -> Result<usize> {
    let v = crate::as_scalar(m)?;
    if v < 0.0 || v.fract() != 0.0 {
        return Err(Error::new(format!("{fname}: dimensions must be non-negative integers")));
    }
    Ok(v as usize)
}

fn dims(args: &[Matrix], fname: &str) -> Result<(usize, usize)> {
    match args {
        [] => Ok((1, 1)),
        [n] if n.len() == 2 => Ok((usize_arg(&scalar(n[[0, 0]]), fname)?, usize_arg(&scalar(n[[0, 1]]), fname)?)),
        [n] => { let n = usize_arg(n, fname)?; Ok((n, n)) }
        [r, c, ..] => Ok((usize_arg(r, fname)?, usize_arg(c, fname)?)),
    }
}

fn dim_arg(a: &Matrix, args: &[Matrix], at: usize) -> Result<usize> {
    match args.get(at) {
        Some(d) => Ok(crate::as_scalar(d)? as usize),
        None => Ok(reduce::default_dim(a)),
    }
}

fn need(name: &str, args: &[Matrix], n: usize) -> Result<()> {
    if args.len() < n {
        Err(Error::new(format!("Invalid call to {name}")))
    } else {
        Ok(())
    }
}

fn one(m: Matrix) -> Result<Option<Vec<Matrix>>> {
    Ok(Some(vec![m]))
}

fn bool_m(b: bool) -> Matrix {
    ops::from_bool(b)
}

/// Calls a numeric builtin. Returns `Ok(None)` when `name` is not a known numeric builtin.
pub fn call(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    if let Some(f) = ops::unary(name) {
        need(name, args, 1)?;
        return one(args[0].mapv(f));
    }
    if let Some(c) = constant(name) {
        let (r, cc) = dims(args, name)?;
        return one(Matrix::from_elem((r, cc), c));
    }
    match name {
        "polyval" | "polyder" | "polyint" | "conv" | "compan" => {
            let valid_arity = match name {
                "polyval" | "conv" => args.len() == 2,
                "compan" => args.len() == 1,
                _ => (1..=2).contains(&args.len()),
            };
            if !valid_arity || nargout > 1 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            match name {
                "polyval" => one(crate::polynomial::polyval(&args[0], &args[1])?),
                "polyder" => {
                    let p = if args.len() == 2 {
                        crate::polynomial::conv(&args[0], &args[1])?
                    } else {
                        args[0].clone()
                    };
                    one(crate::polynomial::polyder(&p)?)
                }
                "polyint" => {
                    let k = match args.get(1) {
                        Some(k) => crate::as_scalar(k)?,
                        None => 0.0,
                    };
                    one(crate::polynomial::polyint(&args[0], k)?)
                }
                "compan" => one(crate::polynomial::compan(&args[0])?),
                _ => one(crate::polynomial::conv(&args[0], &args[1])?),
            }
        }
        "hilb" | "vander" | "rot90" | "toeplitz" | "hankel" => {
            let valid_arity = match name {
                "hilb" => args.len() == 1,
                _ => (1..=2).contains(&args.len()),
            };
            if !valid_arity || nargout > 1 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            match name {
                "hilb" => one(crate::matrix_extra::hilb(usize_arg(&args[0], name)?)?),
                "vander" => {
                    let n = match args.get(1) {
                        Some(n) => usize_arg(n, name)?,
                        None => args[0].len(),
                    };
                    one(crate::matrix_extra::vander(&args[0], n)?)
                }
                "toeplitz" => one(crate::matrix_extra::toeplitz(&args[0], args.get(1))?),
                "hankel" => one(crate::matrix_extra::hankel(&args[0], args.get(1))?),
                _ => {
                    let turns = match args.get(1) {
                        Some(k) => {
                            let k = crate::as_scalar(k)?;
                            if !k.is_finite() || k.fract() != 0.0 || k < i64::MIN as f64 || k >= -(i64::MIN as f64) {
                                return Err(Error::new("rot90: K must be an integer"));
                            }
                            k as i64
                        }
                        None => 1,
                    };
                    one(crate::matrix_extra::rot90(&args[0], turns)?)
                }
            }
        }
        "zeros" | "ones" | "rand" | "randn" => {
            let (r, c) = dims(args, name)?;
            one(match name {
                "zeros" => Matrix::zeros((r, c)),
                "ones" => Matrix::ones((r, c)),
                "rand" => Matrix::from_shape_fn((r, c), |_| rand_f64()),
                _ => Matrix::from_shape_fn((r, c), |_| {
                    let (u1, u2) = (1.0 - rand_f64(), rand_f64());
                    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
                }),
            })
        }
        "eye" => {
            let (r, c) = dims(args, name)?;
            one(Matrix::from_shape_fn((r, c), |(i, j)| (i == j) as u8 as f64))
        }
        "randi" => {
            need(name, args, 1)?;
            let (lo, hi) = if args[0].len() >= 2 { (args[0][[0, 0]], args[0][[0, 1]]) } else { (1.0, args[0][[0, 0]]) };
            let (r, c) = dims(&args[1..], name)?;
            one(Matrix::from_shape_fn((r, c), |_| lo + (rand_f64() * (hi - lo + 1.0)).floor()))
        }
        "linspace" => {
            need(name, args, 2)?;
            let n = args.get(2).map_or(Ok(100), |n| usize_arg(n, name))?;
            one(crate::linspace(crate::as_scalar(&args[0])?, crate::as_scalar(&args[1])?, n))
        }
        "colon" => {
            need(name, args, 2)?;
            let (a, b) = (crate::as_scalar(&args[0])?, crate::as_scalar(&args[1])?);
            match args.get(2) {
                Some(c) => one(crate::range(a, b, crate::as_scalar(c)?)),
                None => one(crate::range(a, 1.0, b)),
            }
        }
        "fftfreq" | "rfftfreq" | "timevec" => {
            need(name, args, 2)?;
            let (n, fs) = (usize_arg(&args[0], name)?, crate::as_scalar(&args[1])?);
            one(match name {
                "fftfreq" => crate::fft::fftfreq(n, fs),
                "rfftfreq" => crate::fft::onesided_freq(n, fs),
                _ => crate::fft::timevec(n, fs),
            })
        }
        "fftshift" => { need(name, args, 1)?; one(crate::fft::fftshift(&args[0])) }
        "ifftshift" => { need(name, args, 1)?; one(crate::fft::ifftshift(&args[0])) }
        "nextpow2" => { need(name, args, 1)?; one(args[0].mapv(crate::fft::nextpow2)) }
        "numel" => { need(name, args, 1)?; one(scalar(args[0].len() as f64)) }
        "length" => { need(name, args, 1)?; one(scalar(if args[0].is_empty() { 0 } else { args[0].nrows().max(args[0].ncols()) } as f64)) }
        "rows" => { need(name, args, 1)?; one(scalar(args[0].nrows() as f64)) }
        "columns" => { need(name, args, 1)?; one(scalar(args[0].ncols() as f64)) }
        "ndims" => one(scalar(2.0)),
        "isempty" => { need(name, args, 1)?; one(bool_m(args[0].is_empty())) }
        "isscalar" => { need(name, args, 1)?; one(bool_m(args[0].len() == 1)) }
        "isvector" => { need(name, args, 1)?; one(bool_m((args[0].nrows() == 1 || args[0].ncols() == 1) && args[0].len() >= 1)) }
        "issquare" => { need(name, args, 1)?; one(bool_m(args[0].nrows() == args[0].ncols())) }
        "isrow" => { need(name, args, 1)?; one(bool_m(args[0].nrows() == 1)) }
        "iscolumn" => { need(name, args, 1)?; one(bool_m(args[0].ncols() == 1)) }
        "ismatrix" => { need(name, args, 1)?; one(bool_m(true)) }
        "nthroot" => {
            need(name, args, 2)?;
            one(ops::broadcast(&args[0], &args[1], name, |x, n| {
                if x < 0.0 && n % 2.0 != 0.0 { -(-x).powf(1.0 / n) } else { x.powf(1.0 / n) }
            })?)
        }
        "sumsq" => { need(name, args, 1)?; call("sum", &[args[0].mapv(|x| x * x)], 1) }
        "range" => {
            need(name, args, 1)?;
            let hi = call("max", &args[..1], 1)?.unwrap().remove(0);
            let lo = call("min", &args[..1], 1)?.unwrap().remove(0);
            one(ops::broadcast(&hi, &lo, name, |a, b| a - b)?)
        }
        "cummax" | "cummin" => {
            need(name, args, 1)?;
            let dim = dim_arg(&args[0], args, 1)?;
            one(reduce::cumulative(&args[0], dim, if name == "cummax" { f64::max } else { f64::min }))
        }
        "kron" => {
            need(name, args, 2)?;
            let ((ar, ac), (br, bc)) = (args[0].dim(), args[1].dim());
            one(Matrix::from_shape_fn((ar * br, ac * bc), |(i, j)| args[0][[i / br, j / bc]] * args[1][[i % br, j % bc]]))
        }
        "circshift" => {
            need(name, args, 2)?;
            let a = &args[0];
            let k = crate::as_scalar(&args[1])? as i64;
            let (r, c) = a.dim();
            let by_col = args.get(2).map_or(r == 1, |d| matches!(crate::as_scalar(d), Ok(d) if d == 2.0));
            if r * c == 0 { return one(a.clone()); }
            one(Matrix::from_shape_fn((r, c), |(i, j)| if by_col {
                a[[i, (j as i64 - k).rem_euclid(c as i64) as usize]]
            } else {
                a[[(i as i64 - k).rem_euclid(r as i64) as usize, j]]
            }))
        }
        "size" => {
            need(name, args, 1)?;
            let (r, c) = args[0].dim();
            if let Some(d) = args.get(1) {
                return one(scalar(match crate::as_scalar(d)? as usize { 1 => r as f64, 2 => c as f64, _ => 1.0 }));
            }
            if nargout >= 2 {
                Ok(Some(vec![scalar(r as f64), scalar(c as f64)]))
            } else {
                one(row(vec![r as f64, c as f64]))
            }
        }
        "reshape" => {
            need(name, args, 2)?;
            let a = &args[0];
            let (r, c) = if args.len() == 2 {
                dims(&args[1..], name)?
            } else if args[1].is_empty() {
                let c = usize_arg(&args[2], name)?;
                (a.len() / c.max(1), c)
            } else if args[2].is_empty() {
                let r = usize_arg(&args[1], name)?;
                (r, a.len() / r.max(1))
            } else {
                dims(&args[1..], name)?
            };
            one(reduce::reshape(a, r, c)?)
        }
        "repmat" => {
            need(name, args, 2)?;
            let (m, n) = if args.len() >= 3 { (usize_arg(&args[1], name)?, usize_arg(&args[2], name)?) } else { dims(&args[1..], name)? };
            one(reduce::repmat(&args[0], m, n))
        }
        "diag" => { need(name, args, 1)?; one(reduce::diag(&args[0])) }
        "transpose" => { need(name, args, 1)?; one(ops::transpose(&args[0])) }
        "fliplr" => { need(name, args, 1)?; let a = &args[0]; one(Matrix::from_shape_fn(a.dim(), |(i, j)| a[[i, a.ncols() - 1 - j]])) }
        "flipud" => { need(name, args, 1)?; let a = &args[0]; one(Matrix::from_shape_fn(a.dim(), |(i, j)| a[[a.nrows() - 1 - i, j]])) }
        "flip" => {
            need(name, args, 1)?;
            let a = &args[0];
            one(if a.nrows() == 1 { Matrix::from_shape_fn(a.dim(), |(i, j)| a[[i, a.ncols() - 1 - j]]) } else { Matrix::from_shape_fn(a.dim(), |(i, j)| a[[a.nrows() - 1 - i, j]]) })
        }
        "sum" | "prod" | "mean" | "median" | "std" | "var" | "any" | "all" => {
            need(name, args, 1)?;
            let a = &args[0];
            let dim = dim_arg(a, args, if matches!(name, "std" | "var") { 2 } else { 1 })?;
            if a.is_empty() && matches!(name, "any" | "all") {
                return one(bool_m(name == "all"));
            }
            one(match name {
                "sum" => reduce::sum(a, dim),
                "prod" => reduce::prod(a, dim),
                "mean" => reduce::mean(a, dim),
                "median" => reduce::median(a, dim),
                "std" => reduce::std(a, dim),
                "var" => reduce::var(a, dim),
                "any" => reduce::any(a, dim),
                _ => reduce::all(a, dim),
            })
        }
        "cumsum" | "cumprod" => {
            need(name, args, 1)?;
            let dim = dim_arg(&args[0], args, 1)?;
            one(reduce::cumulative(&args[0], dim, if name == "cumsum" { |a, b| a + b } else { |a, b| a * b }))
        }
        "max" | "min" => {
            need(name, args, 1)?;
            let is_max = name == "max";
            if args.len() >= 2 && !args[1].is_empty() {
                return one(ops::broadcast(&args[0], &args[1], name, if is_max { f64::max } else { f64::min })?);
            }
            let dim = dim_arg(&args[0], args, 2)?;
            let (v, i) = reduce::extreme(&args[0], dim, is_max);
            Ok(Some(if nargout >= 2 { vec![v, i] } else { vec![v] }))
        }
        "sort" => {
            need(name, args, 1)?;
            let (v, i) = reduce::sort(&args[0], false);
            Ok(Some(if nargout >= 2 { vec![v, i] } else { vec![v] }))
        }
        "find" => { need(name, args, 1)?; one(reduce::find(&args[0])) }
        "diff" => {
            need(name, args, 1)?;
            let a = &args[0];
            one(if a.nrows() == 1 {
                row(a.iter().copied().collect::<Vec<_>>().windows(2).map(|w| w[1] - w[0]).collect())
            } else {
                Matrix::from_shape_fn((a.nrows().saturating_sub(1), a.ncols()), |(i, j)| a[[i + 1, j]] - a[[i, j]])
            })
        }
        "trapz" => {
            need(name, args, 1)?;
            let (x, y) = if args.len() >= 2 { (args[0].iter().copied().collect::<Vec<_>>(), args[1].iter().copied().collect::<Vec<_>>()) } else { ((0..args[0].len()).map(|i| i as f64).collect(), args[0].iter().copied().collect()) };
            if x.len() != y.len() { return Err(Error::new("trapz: X and Y must have the same shape")); }
            one(scalar((1..x.len()).map(|i| (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0).sum()))
        }
        "det" => { need(name, args, 1)?; one(scalar(linalg::det(&args[0])?)) }
        "inv" => { need(name, args, 1)?; one(linalg::inv(&args[0])?) }
        "trace" => { need(name, args, 1)?; one(scalar(linalg::trace(&args[0])?)) }
        "norm" => { need(name, args, 1)?; one(scalar(linalg::norm(&args[0]))) }
        "dot" => { need(name, args, 2)?; one(scalar(linalg::dot(&args[0], &args[1])?)) }
        "cross" => { need(name, args, 2)?; one(linalg::cross(&args[0], &args[1])?) }
        "mod" => { need(name, args, 2)?; one(ops::modulo(&args[0], &args[1])?) }
        "rem" => { need(name, args, 2)?; one(ops::rem(&args[0], &args[1])?) }
        "atan2" => { need(name, args, 2)?; one(ops::atan2(&args[0], &args[1])?) }
        "power" => { need(name, args, 2)?; one(ops::epow(&args[0], &args[1])?) }
        "hypot" => { need(name, args, 2)?; one(ops::broadcast(&args[0], &args[1], "hypot", f64::hypot)?) }
        "gcd" => { need(name, args, 2)?; one(ops::broadcast(&args[0], &args[1], "gcd", ops::gcd)?) }
        "lcm" => { need(name, args, 2)?; one(ops::broadcast(&args[0], &args[1], "lcm", ops::lcm)?) }
        "isprime" => { need(name, args, 1)?; one(args[0].mapv(|x| ops::is_prime(x) as u8 as f64)) }
        "nchoosek" => {
            need(name, args, 2)?;
            let (n, k) = (crate::as_scalar(&args[0])?, crate::as_scalar(&args[1])?.min(crate::as_scalar(&args[0])? - crate::as_scalar(&args[1])?));
            one(scalar((0..k.max(0.0) as u64).fold(1.0, |acc, i| acc * (n - i as f64) / (i as f64 + 1.0)).round()))
        }
        "primes" => {
            need(name, args, 1)?;
            one(row((2..=crate::as_scalar(&args[0])?.floor() as u64).filter(|&n| ops::is_prime(n as f64)).map(|n| n as f64).collect()))
        }
        "magic" => {
            need(name, args, 1)?;
            one(magic(usize_arg(&args[0], name)?)?)
        }
        "triu" | "tril" => {
            need(name, args, 1)?;
            let a = &args[0];
            one(Matrix::from_shape_fn(a.dim(), |(i, j)| if (name == "triu" && j >= i) || (name == "tril" && j <= i) { a[[i, j]] } else { 0.0 }))
        }
        "double" => { need(name, args, 1)?; one(args[0].clone()) }
        "logical" => { need(name, args, 1)?; one(args[0].mapv(|x| (x != 0.0) as u8 as f64)) }
        "nnz" => { need(name, args, 1)?; one(scalar(args[0].iter().filter(|x| **x != 0.0).count() as f64)) }
        "xor" => { need(name, args, 2)?; one(ops::broadcast(&args[0], &args[1], "xor", |a, b| ((a != 0.0) != (b != 0.0)) as u8 as f64)?) }
        "isequal" => { need(name, args, 2)?; one(bool_m(args[0] == args[1])) }
        "horzcat" => one(crate::hcat(args)?),
        "vertcat" => one(crate::vcat(args)?),
        _ => Ok(None),
    }
}

/// Magic square: siamese method (odd), complement pattern (doubly-even), Strachey (singly-even).
fn magic(n: usize) -> Result<Matrix> {
    match n {
        0 => return Ok(Matrix::zeros((0, 0))),
        1 => return Ok(scalar(1.0)),
        2 => return Err(Error::new("magic: N must be greater than 2 or equal to 1")),
        _ => {}
    }
    let odd = |n: usize| {
        let mut m = Matrix::zeros((n, n));
        let (mut i, mut j) = (0usize, n / 2);
        for k in 1..=n * n {
            m[[i, j]] = k as f64;
            let (ni, nj) = ((i + n - 1) % n, (j + 1) % n);
            if m[[ni, nj]] != 0.0 { i = (i + 1) % n; } else { (i, j) = (ni, nj); }
        }
        m
    };
    Ok(if n % 2 == 1 {
        odd(n)
    } else if n % 4 == 0 {
        Matrix::from_shape_fn((n, n), |(i, j)| {
            let v = (i * n + j + 1) as f64;
            if (i % 4 == j % 4) || ((i % 4) + (j % 4) == 3) { (n * n + 1) as f64 - v } else { v }
        })
    } else {
        let h = n / 2;
        let q = odd(h);
        let mut m = Matrix::zeros((n, n));
        let add = [0.0, 2.0, 3.0, 1.0].map(|x| x * (h * h) as f64);
        for i in 0..h {
            for j in 0..h {
                m[[i, j]] = q[[i, j]] + add[0];
                m[[i + h, j + h]] = q[[i, j]] + add[3];
                m[[i, j + h]] = q[[i, j]] + add[1];
                m[[i + h, j]] = q[[i, j]] + add[2];
            }
        }
        let k = (n - 2) / 4;
        for i in 0..h {
            let cols: Vec<usize> = (0..k).chain(n - k + 1..n).collect();
            for &j in &cols {
                let j = if i == h / 2 && j < k { j + 1 } else { j };
                let t = m[[i, j]];
                m[[i, j]] = m[[i + h, j]];
                m[[i + h, j]] = t;
            }
        }
        m
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(name: &str, args: &[Matrix]) -> Matrix {
        call(name, args, 1).unwrap().unwrap().remove(0)
    }

    #[test]
    fn constructors() {
        assert_eq!(c("zeros", &[scalar(2.0), scalar(3.0)]).dim(), (2, 3));
        assert_eq!(c("eye", &[scalar(2.0)]), crate::array![[1.0, 0.0], [0.0, 1.0]]);
        assert_eq!(c("pi", &[]), scalar(std::f64::consts::PI));
        assert_eq!(c("ones", &[row(vec![2.0, 2.0])]).dim(), (2, 2));
    }

    #[test]
    fn trig_and_math() {
        assert!((c("sin", &[scalar(std::f64::consts::FRAC_PI_2)])[[0, 0]] - 1.0).abs() < 1e-12);
        assert_eq!(c("sqrt", &[row(vec![4.0, 9.0])]), row(vec![2.0, 3.0]));
        assert_eq!(c("max", &[row(vec![1.0, 5.0]), scalar(3.0)]), row(vec![3.0, 5.0]));
    }

    #[test]
    fn nargout_variants() {
        let r = call("size", &[Matrix::zeros((2, 3))], 2).unwrap().unwrap();
        assert_eq!(r, vec![scalar(2.0), scalar(3.0)]);
        let r = call("max", &[row(vec![1.0, 7.0])], 2).unwrap().unwrap();
        assert_eq!(r, vec![scalar(7.0), scalar(2.0)]);
    }

    #[test]
    fn roadmap_batch_one() {
        let v = |x: &[f64]| row(x.to_vec());
        let c = |n: &str, a: &[Matrix]| call(n, a, 1).unwrap().unwrap().remove(0);
        assert_eq!(c("circshift", &[v(&[1.0, 2.0, 3.0]), scalar(1.0)]), v(&[3.0, 1.0, 2.0]));
        assert_eq!(c("cummax", &[v(&[1.0, 3.0, 2.0])]), v(&[1.0, 3.0, 3.0]));
        assert_eq!(c("range", &[v(&[1.0, 5.0, 3.0])]), scalar(4.0));
        assert_eq!(c("sumsq", &[v(&[1.0, 2.0])]), scalar(5.0));
        assert_eq!(c("nthroot", &[scalar(-27.0), scalar(3.0)]), scalar(-3.0));
        assert_eq!(c("kron", &[v(&[1.0, 2.0]), Matrix::eye(2)]).dim(), (2, 4));
        assert_eq!(c("isrow", &[v(&[1.0, 2.0])]), scalar(1.0));
    }

    #[test]
    fn unknown_and_bad_calls() {
        assert!(call("nosuchfn", &[], 1).unwrap().is_none());
        assert!(call("sin", &[], 1).is_err());
    }

    #[test]
    fn magic_squares_have_equal_sums() {
        for n in [3, 4, 5, 6, 8] {
            let m = magic(n).unwrap();
            let target = (n * (n * n + 1) / 2) as f64;
            assert!(m.rows().into_iter().all(|r| r.sum() == target), "rows n={n}");
            assert!(m.columns().into_iter().all(|r| r.sum() == target), "cols n={n}");
            assert_eq!((0..n).map(|i| m[[i, i]]).sum::<f64>(), target, "diag n={n}");
        }
    }

    #[test]
    fn random_is_in_range() {
        seed(1);
        assert!((0..100).all(|_| (0.0..1.0).contains(&rand_f64())));
    }
}
