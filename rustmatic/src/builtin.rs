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

/// The raw generator state (for saving with `rng` and restoring via [`set_rand_state`]).
pub fn rand_state() -> u64 {
    SEED.with(Cell::get)
}

/// Restores a raw generator state returned by [`rand_state`] (a zero state is replaced by 1).
pub fn set_rand_state(state: u64) {
    SEED.with(|s| s.set(state.max(1)));
}

/// Folds the value of a legacy `rand('seed'|'state'|'twister', v)` call into one seed; vectors
/// such as `sum(100*clock)` variants combine every element.
pub fn legacy_seed(v: &Matrix) -> f64 {
    v.iter().fold(0.0f64, |acc, &x| {
        (acc * 31.0 + x.abs().floor()) % 4_294_967_296.0
    })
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
        return Err(Error::new(format!(
            "{fname}: dimensions must be non-negative integers"
        )));
    }
    Ok(v as usize)
}

fn dims(args: &[Matrix], fname: &str) -> Result<(usize, usize)> {
    match args {
        [] => Ok((1, 1)),
        [n] if n.len() == 2 => Ok((
            usize_arg(&scalar(n[[0, 0]]), fname)?,
            usize_arg(&scalar(n[[0, 1]]), fname)?,
        )),
        [n] => {
            let n = usize_arg(n, fname)?;
            Ok((n, n))
        }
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

fn coordinate_inputs(name: &str, args: &[Matrix]) -> Result<Vec<Matrix>> {
    let min = if matches!(name, "cart2sph" | "sph2cart") {
        3
    } else {
        2
    };
    if args.len() == 1 {
        let packed = &args[0];
        if (packed.nrows() == 1 || packed.ncols() == 1) && (min..=3).contains(&packed.len()) {
            return Ok(packed.iter().copied().map(scalar).collect());
        }
        if (min..=3).contains(&packed.ncols()) {
            return Ok((0..packed.ncols())
                .map(|column| crate::col(packed.column(column).to_vec()))
                .collect());
        }
        return Err(Error::new(format!(
            "{name}: invalid packed coordinate matrix"
        )));
    }
    if (min..=3).contains(&args.len()) {
        Ok(args.to_vec())
    } else {
        Err(Error::new(format!("Invalid call to {name}")))
    }
}

/// Calls a numeric builtin. Returns `Ok(None)` when `name` is not a known numeric builtin.
pub fn call(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    if let Some(r) = crate::common_extra::overrides(name, args, nargout)? {
        return Ok(Some(r));
    }
    if let Some(f) = ops::unary(name) {
        need(name, args, 1)?;
        return one(args[0].mapv(f));
    }
    if let Some(c) = constant(name) {
        let (r, cc) = dims(args, name)?;
        return one(Matrix::from_elem((r, cc), c));
    }
    for dispatch in [
        crate::linalg_more::dispatch,
        crate::signal_more::dispatch,
        crate::array_more::dispatch,
        crate::numeric_more::dispatch,
        crate::special_functions::dispatch,
        crate::elementwise_more::dispatch,
        crate::matfun_extra::dispatch,
        crate::array_utils::dispatch,
        crate::distributions::dispatch,
        crate::stat_tests::dispatch,
        crate::poly_interp::dispatch,
        crate::bessel::dispatch,
        crate::comp_geometry::dispatch,
        crate::sparse_dense::dispatch,
        crate::programming::dispatch,
        crate::fileio::dispatch,
        crate::common_extra::dispatch,
        crate::roots_extra::dispatch,
    ] {
        if let Some(r) = dispatch(name, args, nargout)? {
            return Ok(Some(r));
        }
    }
    match name {
        "quantile" | "prctile" => {
            if !(1..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new(format!(
                    "Invalid call to {name}: only default method and one output are supported"
                )));
            }
            let default = Matrix::zeros((0, 0));
            let probabilities = args.get(1).unwrap_or(&default);
            let dim = args.get(2).map(|d| usize_arg(d, name)).transpose()?;
            let result = match (name, dim) {
                ("quantile", Some(dim)) => {
                    crate::quantile_extra::quantile_dim(&args[0], probabilities, dim)?
                }
                ("quantile", None) => crate::quantile_extra::quantile(&args[0], probabilities)?,
                ("prctile", Some(dim)) => {
                    crate::quantile_extra::prctile_dim(&args[0], probabilities, dim)?
                }
                _ => crate::quantile_extra::prctile(&args[0], probabilities)?,
            };
            one(result)
        }
        "resize" => {
            if !(2..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to resize"));
            }
            let (rows, cols) = if args.len() == 3 {
                (usize_arg(&args[1], name)?, usize_arg(&args[2], name)?)
            } else if args[1].len() == 1 {
                let n = usize_arg(&args[1], name)?;
                (n, n)
            } else if args[1].len() == 2 && (args[1].nrows() == 1 || args[1].ncols() == 1) {
                let values: Vec<_> = args[1].iter().copied().collect();
                (
                    usize_arg(&scalar(values[0]), name)?,
                    usize_arg(&scalar(values[1]), name)?,
                )
            } else {
                return Err(Error::new(
                    "resize: dimensions must be a scalar or two-element vector",
                ));
            };
            one(crate::padding_extra::resize(&args[0], rows, cols)?)
        }
        "shift" => {
            if !(2..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to shift"));
            }
            let amount = crate::as_scalar(&args[1])?;
            if !amount.is_finite()
                || amount.fract() != 0.0
                || amount < isize::MIN as f64
                || amount >= -(isize::MIN as f64)
            {
                return Err(Error::new("shift: amount must be a representable integer"));
            }
            let dim = args.get(2).map(|d| usize_arg(d, name)).transpose()?;
            one(crate::padding_extra::shift(&args[0], amount as isize, dim)?)
        }
        "prepad" | "postpad" => {
            if !(2..=4).contains(&args.len()) || nargout > 1 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            let length = usize_arg(&args[1], name)?;
            let value = args.get(2).map(crate::as_scalar).transpose()?;
            let dim = args.get(3).map(|d| usize_arg(d, name)).transpose()?;
            one(if name == "prepad" {
                crate::padding_extra::prepad(&args[0], length, value, dim)?
            } else {
                crate::padding_extra::postpad(&args[0], length, value, dim)?
            })
        }
        "filter" => {
            if !matches!(args.len(), 3 | 4 | 5) || nargout > 1 {
                return Err(Error::new(
                    "filter: only one output and zero initial state are supported",
                ));
            }
            if args.len() >= 4 && !args[3].is_empty() {
                return Err(Error::new("filter: initial state is not supported"));
            }
            let result = if args.len() == 5 {
                crate::filter_extra::filter_dim(
                    &args[0],
                    &args[1],
                    &args[2],
                    usize_arg(&args[4], name)?,
                )?
            } else {
                crate::filter_extra::filter(&args[0], &args[1], &args[2])?
            };
            one(result)
        }
        "detrend" => {
            if !(1..=2).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to detrend"));
            }
            let order = args
                .get(1)
                .map(|d| usize_arg(d, name))
                .transpose()?
                .unwrap_or(1);
            one(crate::filter_extra::detrend_order(&args[0], order)?)
        }
        "sortrows" => {
            if !(1..=2).contains(&args.len()) || nargout > 2 {
                return Err(Error::new("Invalid call to sortrows"));
            }
            let (sorted, indices) = crate::rearrange_extra::sortrows(&args[0], args.get(1))?;
            Ok(Some(if nargout > 1 {
                vec![sorted, indices]
            } else {
                vec![sorted]
            }))
        }
        "vec" | "vech" => {
            if args.len() != 1 || nargout > 1 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            one(if name == "vec" {
                crate::rearrange_extra::vec(&args[0])?
            } else {
                crate::rearrange_extra::vech(&args[0])?
            })
        }
        "blkdiag" => {
            if args.is_empty() || nargout > 1 {
                return Err(Error::new("Invalid call to blkdiag"));
            }
            one(crate::rearrange_extra::blkdiag(args)?)
        }
        "mode" => {
            if !(1..=2).contains(&args.len()) || nargout > 2 {
                return Err(Error::new(
                    "mode: only one or two numeric outputs are supported",
                ));
            }
            let (values, counts) = match args.get(1) {
                Some(dim) => {
                    crate::descriptive_extra::mode_dim_with_count(&args[0], usize_arg(dim, name)?)?
                }
                None => crate::descriptive_extra::mode_with_count(&args[0]),
            };
            Ok(Some(if nargout > 1 {
                vec![values, counts]
            } else {
                vec![values]
            }))
        }
        "histc" => {
            if !(2..=3).contains(&args.len()) || nargout > 2 {
                return Err(Error::new("Invalid call to histc"));
            }
            let (counts, indices) = match args.get(2) {
                Some(dim) => {
                    crate::descriptive_extra::histc_dim(&args[0], &args[1], usize_arg(dim, name)?)?
                }
                None => crate::descriptive_extra::histc(&args[0], &args[1])?,
            };
            Ok(Some(if nargout > 1 {
                vec![counts, indices]
            } else {
                vec![counts]
            }))
        }
        "meansq" => {
            if !(1..=2).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to meansq"));
            }
            let value = match args.get(1) {
                Some(dim) => crate::descriptive_extra::meansq_dim(&args[0], usize_arg(dim, name)?)?,
                None => crate::descriptive_extra::meansq(&args[0]),
            };
            one(value)
        }
        "interp1" => {
            if args.len() != 3 || nargout > 1 {
                return Err(Error::new(
                    "interp1: only linear interpolation with three numeric inputs is supported",
                ));
            }
            one(crate::interpolation_extra::interp1(
                &args[0], &args[1], &args[2],
            )?)
        }
        "polyfit" => {
            if args.len() != 3 || nargout > 1 {
                return Err(Error::new("polyfit: only one output is supported"));
            }
            one(crate::interpolation_extra::polyfit(
                &args[0],
                &args[1],
                usize_arg(&args[2], name)?,
            )?)
        }
        "sinc" => {
            if args.len() != 1 || nargout > 1 {
                return Err(Error::new("Invalid call to sinc"));
            }
            one(crate::signal_extra::sinc(&args[0]))
        }
        "unwrap" => {
            if !(1..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to unwrap"));
            }
            let tol = match args.get(1) {
                Some(m) if !m.is_empty() => Some(crate::as_scalar(m)?),
                _ => None,
            };
            let dim = args.get(2).map(|d| usize_arg(d, name)).transpose()?;
            one(crate::signal_extra::unwrap_with_options(
                &args[0], tol, dim,
            )?)
        }
        "bartlett" | "blackman" | "hamming" | "hanning" => {
            if args.len() != 1 || nargout > 1 {
                return Err(Error::new(format!(
                    "Invalid call to {name}: only symmetric windows are supported"
                )));
            }
            let n = usize_arg(&args[0], name)?;
            let result = match name {
                "bartlett" => crate::signal_extra::bartlett(n),
                "blackman" => crate::signal_extra::blackman(n),
                "hamming" => crate::signal_extra::hamming(n),
                _ => crate::signal_extra::hanning(n),
            }?;
            one(result)
        }
        "polyarea" => {
            if !(2..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to polyarea"));
            }
            let dim = match args.get(2) {
                Some(dim) => usize_arg(dim, name)?,
                None => reduce::default_dim(&args[0]),
            };
            one(crate::geometry_extra::polyarea(&args[0], &args[1], dim)?)
        }
        "rectint" => {
            if args.len() != 2 || nargout > 1 {
                return Err(Error::new("Invalid call to rectint"));
            }
            one(crate::geometry_extra::rectint(&args[0], &args[1])?)
        }
        "sech" | "csch" | "coth" | "acot" | "atand" | "acotd" | "secd" | "cscd" | "cotd" => {
            if args.len() != 1 || nargout > 1 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            let f = match name {
                "sech" => crate::trig_extra::sech,
                "csch" => crate::trig_extra::csch,
                "coth" => crate::trig_extra::coth,
                "acot" => crate::trig_extra::acot,
                "atand" => crate::trig_extra::atand,
                "acotd" => crate::trig_extra::acotd,
                "secd" => crate::trig_extra::secd,
                "cscd" => crate::trig_extra::cscd,
                _ => crate::trig_extra::cotd,
            };
            one(args[0].mapv(f))
        }
        "atan2d" => {
            if args.len() != 2 || nargout > 1 {
                return Err(Error::new("Invalid call to atan2d"));
            }
            one(ops::broadcast(
                &args[0],
                &args[1],
                name,
                crate::trig_extra::atan2d,
            )?)
        }
        "cart2pol" | "pol2cart" | "cart2sph" | "sph2cart" => {
            if nargout > 3 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            let inputs = coordinate_inputs(name, args)?;
            let (a, b, c) = match (name, inputs.len()) {
                ("cart2pol", 2) => {
                    let (a, b) = crate::coordinates::cart2pol(&inputs[0], &inputs[1])?;
                    (a, b, Matrix::zeros((0, 0)))
                }
                ("pol2cart", 2) => {
                    let (a, b) = crate::coordinates::pol2cart(&inputs[0], &inputs[1])?;
                    (a, b, Matrix::zeros((0, 0)))
                }
                ("cart2pol", 3) => {
                    crate::coordinates::cart2cyl(&inputs[0], &inputs[1], &inputs[2])?
                }
                ("pol2cart", 3) => {
                    crate::coordinates::cyl2cart(&inputs[0], &inputs[1], &inputs[2])?
                }
                ("cart2sph", 3) => {
                    crate::coordinates::cart2sph(&inputs[0], &inputs[1], &inputs[2])?
                }
                ("sph2cart", 3) => {
                    crate::coordinates::sph2cart(&inputs[0], &inputs[1], &inputs[2])?
                }
                _ => return Err(Error::new(format!("Invalid call to {name}"))),
            };
            Ok(Some(match nargout {
                0 | 1 => vec![a],
                2 => vec![a, b],
                _ => vec![a, b, c],
            }))
        }
        "unique" | "union" | "intersect" | "setdiff" | "setxor" | "ismember" => {
            let required = if name == "unique" { 1 } else { 2 };
            let outputs = if matches!(name, "setdiff" | "ismember") {
                2
            } else {
                3
            };
            if args.len() != required || nargout > outputs {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            let opts = crate::set_extra::SetOptions::default();
            let mut out = crate::set_extra::set_op(name, &args[0], args.get(1), &opts)?;
            out.truncate(nargout.max(1));
            Ok(Some(out))
        }
        "cumtrapz" => {
            if !(1..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to cumtrapz"));
            }
            let result = match args {
                [y] => crate::statistics_extra::cumtrapz(y),
                [y, dim] if dim.len() == 1 && y.len() != 1 => {
                    crate::statistics_extra::cumtrapz_dim(y, usize_arg(dim, name)?)?
                }
                [x, y] => crate::statistics_extra::cumtrapz_xy(x, y)?,
                [x, y, dim] => {
                    crate::statistics_extra::cumtrapz_xy_dim(x, y, usize_arg(dim, name)?)?
                }
                _ => unreachable!(),
            };
            one(result)
        }
        "cov" => {
            if !(1..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to cov"));
            }
            let result = match args {
                [x] => crate::statistics_extra::cov(x)?,
                [x, opt] if opt.len() == 1 && matches!(crate::as_scalar(opt)?, 0.0 | 1.0) => {
                    crate::statistics_extra::cov_with_normalization(x, usize_arg(opt, name)?)?
                }
                [x, y] => crate::statistics_extra::cov_xy(x, y)?,
                [x, y, opt] => {
                    crate::statistics_extra::cov_xy_with_normalization(x, y, usize_arg(opt, name)?)?
                }
                _ => unreachable!(),
            };
            one(result)
        }
        "corr" => {
            if !(1..=2).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to corr"));
            }
            one(if let Some(y) = args.get(1) {
                crate::statistics_extra::corr_xy(&args[0], y)?
            } else {
                crate::statistics_extra::corr(&args[0])?
            })
        }
        "logspace" => {
            if !(2..=3).contains(&args.len()) || nargout > 1 {
                return Err(Error::new("Invalid call to logspace"));
            }
            let count = if let Some(value) = args.get(2) {
                let count = crate::as_scalar(value)?;
                if !count.is_finite() || count >= usize::MAX as f64 {
                    return Err(Error::new("logspace: invalid number of points"));
                }
                count.max(0.0).trunc() as usize
            } else {
                50
            };
            one(crate::grid_extra::logspace(
                crate::as_scalar(&args[0])?,
                crate::as_scalar(&args[1])?,
                count,
            )?)
        }
        "meshgrid" | "ndgrid" => {
            if !(1..=2).contains(&args.len()) || nargout > 2 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            if name == "ndgrid" && args.len() == 1 && nargout <= 1 {
                return one(crate::grid_extra::ndgrid_single(&args[0])?);
            }
            let (first, second) = if name == "meshgrid" {
                crate::grid_extra::meshgrid(&args[0], args.get(1))?
            } else {
                crate::grid_extra::ndgrid(&args[0], args.get(1))?
            };
            Ok(Some(if nargout >= 2 {
                vec![first, second]
            } else {
                vec![first]
            }))
        }
        "deconv" | "polyvalm" | "polyreduce" | "polyaffine" => {
            let required = if name == "polyreduce" { 1 } else { 2 };
            let outputs = if name == "deconv" { 2 } else { 1 };
            if args.len() != required || nargout > outputs {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            match name {
                "deconv" => {
                    let (quotient, remainder) =
                        crate::polynomial_extra::deconv(&args[0], &args[1])?;
                    Ok(Some(if nargout >= 2 {
                        vec![quotient, remainder]
                    } else {
                        vec![quotient]
                    }))
                }
                "polyvalm" => one(crate::polynomial_extra::polyvalm(&args[0], &args[1])?),
                "polyreduce" => one(crate::polynomial_extra::polyreduce(&args[0])?),
                _ => one(crate::polynomial_extra::polyaffine(&args[0], &args[1])?),
            }
        }
        "reallog" | "realsqrt" => {
            if args.len() != 1 || nargout > 1 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            one(if name == "reallog" {
                ops::reallog(&args[0])?
            } else {
                ops::realsqrt(&args[0])?
            })
        }
        "bandwidth" | "isdiag" | "istril" | "istriu" | "isbanded" => {
            let valid_arity = if name == "isbanded" {
                args.len() == 3
            } else {
                args.len() == 1
            };
            let max_outputs = if name == "bandwidth" { 2 } else { 1 };
            if !valid_arity || nargout > max_outputs {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            let (lower, upper) = crate::matrix_extra::bandwidth(&args[0]);
            match name {
                "bandwidth" => Ok(Some(if nargout >= 2 {
                    vec![scalar(lower as f64), scalar(upper as f64)]
                } else {
                    vec![scalar(lower as f64)]
                })),
                "isbanded" => {
                    let requested_lower = usize_arg(&args[1], name)?;
                    let requested_upper = usize_arg(&args[2], name)?;
                    if args[0].is_empty() {
                        one(Matrix::zeros((0, 0)))
                    } else {
                        one(bool_m(lower <= requested_lower && upper <= requested_upper))
                    }
                }
                "isdiag" => one(bool_m(lower == 0 && upper == 0)),
                "istril" => one(bool_m(upper == 0)),
                _ => one(bool_m(lower == 0)),
            }
        }
        "polyval" | "polyder" | "polyint" | "conv" | "compan" => {
            let valid_arity = match name {
                "polyval" | "conv" => args.len() == 2,
                "compan" => args.len() == 1,
                _ => (1..=2).contains(&args.len()),
            };
            if !valid_arity
                || (nargout > 1 && !(name == "polyder" && args.len() == 2 && nargout == 2))
            {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            match name {
                "polyval" => one(crate::polynomial::polyval(&args[0], &args[1])?),
                "polyder" => {
                    if nargout == 2 {
                        let (numerator, denominator) =
                            crate::polynomial_options::polyder_quotient(&args[0], &args[1])?;
                        return Ok(Some(vec![numerator, denominator]));
                    }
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
                            if !k.is_finite()
                                || k.fract() != 0.0
                                || k < i64::MIN as f64
                                || k >= -(i64::MIN as f64)
                            {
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
            one(Matrix::from_shape_fn((r, c), |(i, j)| {
                (i == j) as u8 as f64
            }))
        }
        "randi" => {
            need(name, args, 1)?;
            let (lo, hi) = if args[0].len() >= 2 {
                (args[0][[0, 0]], args[0][[0, 1]])
            } else {
                (1.0, args[0][[0, 0]])
            };
            let (r, c) = dims(&args[1..], name)?;
            one(Matrix::from_shape_fn((r, c), |_| {
                lo + (rand_f64() * (hi - lo + 1.0)).floor()
            }))
        }
        "linspace" => {
            need(name, args, 2)?;
            let n = args.get(2).map_or(Ok(100), |n| usize_arg(n, name))?;
            one(crate::linspace(
                crate::as_scalar(&args[0])?,
                crate::as_scalar(&args[1])?,
                n,
            ))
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
        "fftshift" => {
            need(name, args, 1)?;
            one(crate::fft::fftshift(&args[0]))
        }
        "ifftshift" => {
            need(name, args, 1)?;
            one(crate::fft::ifftshift(&args[0]))
        }
        "nextpow2" => {
            need(name, args, 1)?;
            one(args[0].mapv(crate::fft::nextpow2))
        }
        "numel" => {
            need(name, args, 1)?;
            one(scalar(args[0].len() as f64))
        }
        "length" => {
            need(name, args, 1)?;
            one(scalar(if args[0].is_empty() {
                0
            } else {
                args[0].nrows().max(args[0].ncols())
            } as f64))
        }
        "rows" => {
            need(name, args, 1)?;
            one(scalar(args[0].nrows() as f64))
        }
        "columns" => {
            need(name, args, 1)?;
            one(scalar(args[0].ncols() as f64))
        }
        "ndims" => one(scalar(2.0)),
        "isempty" => {
            need(name, args, 1)?;
            one(bool_m(args[0].is_empty()))
        }
        "isscalar" => {
            need(name, args, 1)?;
            one(bool_m(args[0].len() == 1))
        }
        "isvector" => {
            need(name, args, 1)?;
            one(bool_m(
                (args[0].nrows() == 1 || args[0].ncols() == 1) && args[0].len() >= 1,
            ))
        }
        "issquare" => {
            need(name, args, 1)?;
            one(bool_m(args[0].nrows() == args[0].ncols()))
        }
        "isrow" => {
            need(name, args, 1)?;
            one(bool_m(args[0].nrows() == 1))
        }
        "iscolumn" => {
            need(name, args, 1)?;
            one(bool_m(args[0].ncols() == 1))
        }
        "ismatrix" => {
            need(name, args, 1)?;
            one(bool_m(true))
        }
        "nthroot" => {
            need(name, args, 2)?;
            one(ops::broadcast(&args[0], &args[1], name, |x, n| {
                if x < 0.0 && n % 2.0 != 0.0 {
                    -(-x).powf(1.0 / n)
                } else {
                    x.powf(1.0 / n)
                }
            })?)
        }
        "sumsq" => {
            need(name, args, 1)?;
            call("sum", &[args[0].mapv(|x| x * x)], 1)
        }
        "range" => {
            need(name, args, 1)?;
            let hi = call("max", &args[..1], 1)?.unwrap().remove(0);
            let lo = call("min", &args[..1], 1)?.unwrap().remove(0);
            one(ops::broadcast(&hi, &lo, name, |a, b| a - b)?)
        }
        "cummax" | "cummin" => {
            need(name, args, 1)?;
            let dim = dim_arg(&args[0], args, 1)?;
            one(reduce::cumulative(
                &args[0],
                dim,
                if name == "cummax" { f64::max } else { f64::min },
            ))
        }
        "kron" => {
            need(name, args, 2)?;
            let ((ar, ac), (br, bc)) = (args[0].dim(), args[1].dim());
            one(Matrix::from_shape_fn((ar * br, ac * bc), |(i, j)| {
                args[0][[i / br, j / bc]] * args[1][[i % br, j % bc]]
            }))
        }
        "circshift" => {
            need(name, args, 2)?;
            let a = &args[0];
            let k = crate::as_scalar(&args[1])? as i64;
            let (r, c) = a.dim();
            let by_col = args
                .get(2)
                .map_or(r == 1, |d| matches!(crate::as_scalar(d), Ok(d) if d == 2.0));
            if r * c == 0 {
                return one(a.clone());
            }
            one(Matrix::from_shape_fn((r, c), |(i, j)| {
                if by_col {
                    a[[i, (j as i64 - k).rem_euclid(c as i64) as usize]]
                } else {
                    a[[(i as i64 - k).rem_euclid(r as i64) as usize, j]]
                }
            }))
        }
        "size" => {
            need(name, args, 1)?;
            let (r, c) = args[0].dim();
            if let Some(d) = args.get(1) {
                return one(scalar(match crate::as_scalar(d)? as usize {
                    1 => r as f64,
                    2 => c as f64,
                    _ => 1.0,
                }));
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
            let (m, n) = if args.len() >= 3 {
                (usize_arg(&args[1], name)?, usize_arg(&args[2], name)?)
            } else {
                dims(&args[1..], name)?
            };
            one(reduce::repmat(&args[0], m, n))
        }
        "diag" => {
            need(name, args, 1)?;
            one(reduce::diag(&args[0]))
        }
        "transpose" => {
            need(name, args, 1)?;
            one(ops::transpose(&args[0]))
        }
        "fliplr" => {
            need(name, args, 1)?;
            let a = &args[0];
            one(Matrix::from_shape_fn(a.dim(), |(i, j)| {
                a[[i, a.ncols() - 1 - j]]
            }))
        }
        "flipud" => {
            need(name, args, 1)?;
            let a = &args[0];
            one(Matrix::from_shape_fn(a.dim(), |(i, j)| {
                a[[a.nrows() - 1 - i, j]]
            }))
        }
        "flip" => {
            need(name, args, 1)?;
            let a = &args[0];
            one(if a.nrows() == 1 {
                Matrix::from_shape_fn(a.dim(), |(i, j)| a[[i, a.ncols() - 1 - j]])
            } else {
                Matrix::from_shape_fn(a.dim(), |(i, j)| a[[a.nrows() - 1 - i, j]])
            })
        }
        "var" | "std" => {
            need(name, args, 1)?;
            if args.len() > 3 {
                return Err(Error::new(format!("Invalid call to {name}")));
            }
            if nargout > 2 {
                return Err(Error::new(format!(
                    "{name}: function called with too many outputs"
                )));
            }
            let x = &args[0];
            let w = args.get(1).filter(|m| !m.is_empty());
            let explicit_dim = args.get(2).is_some_and(|d| !d.is_empty());
            let dim = match args.get(2) {
                None => reduce::VarDim::Dim(reduce::default_dim(x)),
                Some(d) if d.is_empty() => reduce::VarDim::Dim(reduce::default_dim(x)),
                Some(d) if d.len() == 1 => {
                    let value = crate::as_scalar(d)?;
                    if !value.is_finite() || value < 1.0 || value.fract() != 0.0 {
                        return Err(Error::new(format!(
                            "{name}: DIM must be a positive integer scalar, vector, or 'all'"
                        )));
                    }
                    reduce::VarDim::Dim(value as usize)
                }
                Some(d) if d.nrows() == 1 || d.ncols() == 1 => {
                    let vals: Vec<f64> = d.iter().copied().collect();
                    if vals
                        .iter()
                        .any(|v| !v.is_finite() || *v < 1.0 || v.fract() != 0.0)
                    {
                        return Err(Error::new(format!(
                            "{name}: DIM must be a positive integer scalar, vector, or 'all'"
                        )));
                    }
                    let mut dims: Vec<usize> = vals.iter().map(|v| *v as usize).collect();
                    let before = dims.len();
                    dims.sort_unstable();
                    dims.dedup();
                    if dims.len() != before {
                        return Err(Error::new(format!(
                            "{name}: vector DIM must contain non-repeating positive integers"
                        )));
                    }
                    if dims.contains(&1) && dims.contains(&2) {
                        reduce::VarDim::All
                    } else if dims.contains(&1) {
                        reduce::VarDim::Dim(1)
                    } else if dims.contains(&2) {
                        reduce::VarDim::Dim(2)
                    } else {
                        reduce::VarDim::Dim(dims[0])
                    }
                }
                Some(_) => {
                    return Err(Error::new(format!(
                        "{name}: DIM must be a positive integer scalar, vector, or 'all'"
                    )));
                }
            };
            if let Some(weights) = w {
                if matches!(dim, reduce::VarDim::All) && weights.len() != 1 {
                    return Err(Error::new(format!(
                        "{name}: W must be either 0 or 1 when using 'all' as dimension"
                    )));
                }
            }
            let (v, mu) = reduce::var_with_weights(x, w, dim, name)?;
            if x.is_empty() && x.dim() == (0, 0) && !explicit_dim {
                let values = [scalar(f64::NAN), scalar(f64::NAN)];
                return Ok(Some(if nargout >= 2 {
                    values.into()
                } else {
                    vec![values[0].clone()]
                }));
            }
            let v = if name == "std" { v.mapv(f64::sqrt) } else { v };
            Ok(Some(if nargout >= 2 { vec![v, mu] } else { vec![v] }))
        }
        "sum" | "prod" | "mean" | "median" | "any" | "all" => {
            need(name, args, 1)?;
            let a = &args[0];
            let dim = dim_arg(a, args, 1)?;
            if a.is_empty() && matches!(name, "any" | "all") {
                return one(bool_m(name == "all"));
            }
            one(match name {
                "sum" => reduce::sum(a, dim),
                "prod" => reduce::prod(a, dim),
                "mean" => reduce::mean(a, dim),
                "median" => reduce::median(a, dim),
                "any" => reduce::any(a, dim),
                _ => reduce::all(a, dim),
            })
        }
        "cumsum" | "cumprod" => {
            need(name, args, 1)?;
            let dim = dim_arg(&args[0], args, 1)?;
            one(reduce::cumulative(
                &args[0],
                dim,
                if name == "cumsum" {
                    |a, b| a + b
                } else {
                    |a, b| a * b
                },
            ))
        }
        "max" | "min" => {
            need(name, args, 1)?;
            let is_max = name == "max";
            if args.len() >= 2 && !args[1].is_empty() {
                return one(ops::broadcast(
                    &args[0],
                    &args[1],
                    name,
                    if is_max { f64::max } else { f64::min },
                )?);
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
        "find" => {
            need(name, args, 1)?;
            one(reduce::find(&args[0]))
        }
        "diff" => {
            need(name, args, 1)?;
            let a = &args[0];
            one(if a.nrows() == 1 {
                row(a
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .collect())
            } else {
                Matrix::from_shape_fn((a.nrows().saturating_sub(1), a.ncols()), |(i, j)| {
                    a[[i + 1, j]] - a[[i, j]]
                })
            })
        }
        "trapz" => {
            need(name, args, 1)?;
            let (x, y) = if args.len() >= 2 {
                (
                    args[0].iter().copied().collect::<Vec<_>>(),
                    args[1].iter().copied().collect::<Vec<_>>(),
                )
            } else {
                (
                    (0..args[0].len()).map(|i| i as f64).collect(),
                    args[0].iter().copied().collect(),
                )
            };
            if x.len() != y.len() {
                return Err(Error::new("trapz: X and Y must have the same shape"));
            }
            one(scalar(
                (1..x.len())
                    .map(|i| (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0)
                    .sum(),
            ))
        }
        "det" => {
            need(name, args, 1)?;
            one(scalar(linalg::det(&args[0])?))
        }
        "inv" => {
            need(name, args, 1)?;
            one(linalg::inv(&args[0])?)
        }
        "trace" => {
            need(name, args, 1)?;
            one(scalar(linalg::trace(&args[0])?))
        }
        "norm" => {
            if args.is_empty() || args.len() > 2 {
                return Err(Error::new("Invalid call to norm"));
            }
            let p = args
                .get(1)
                .map(crate::as_scalar)
                .transpose()?
                .unwrap_or(2.0);
            let a = crate::complex::CMatrix::from_real(args[0].clone());
            one(scalar(crate::decomp::norm(
                &a,
                crate::decomp::NormType::P(p),
            )?))
        }
        "dot" => {
            need(name, args, 2)?;
            one(scalar(linalg::dot(&args[0], &args[1])?))
        }
        "cross" => {
            need(name, args, 2)?;
            one(linalg::cross(&args[0], &args[1])?)
        }
        "mod" => {
            need(name, args, 2)?;
            one(ops::modulo(&args[0], &args[1])?)
        }
        "rem" => {
            need(name, args, 2)?;
            one(ops::rem(&args[0], &args[1])?)
        }
        "atan2" => {
            need(name, args, 2)?;
            one(ops::atan2(&args[0], &args[1])?)
        }
        "power" => {
            need(name, args, 2)?;
            one(ops::epow(&args[0], &args[1])?)
        }
        "hypot" => {
            need(name, args, 2)?;
            one(ops::broadcast(&args[0], &args[1], "hypot", f64::hypot)?)
        }
        "gcd" => {
            need(name, args, 2)?;
            one(ops::broadcast(&args[0], &args[1], "gcd", ops::gcd)?)
        }
        "lcm" => {
            need(name, args, 2)?;
            one(ops::broadcast(&args[0], &args[1], "lcm", ops::lcm)?)
        }
        "isprime" => {
            need(name, args, 1)?;
            one(args[0].mapv(|x| ops::is_prime(x) as u8 as f64))
        }
        "nchoosek" => {
            need(name, args, 2)?;
            let (n, k) = (
                crate::as_scalar(&args[0])?,
                crate::as_scalar(&args[1])?
                    .min(crate::as_scalar(&args[0])? - crate::as_scalar(&args[1])?),
            );
            one(scalar(
                (0..k.max(0.0) as u64)
                    .fold(1.0, |acc, i| acc * (n - i as f64) / (i as f64 + 1.0))
                    .round(),
            ))
        }
        "primes" => {
            need(name, args, 1)?;
            one(row((2..=crate::as_scalar(&args[0])?.floor() as u64)
                .filter(|&n| ops::is_prime(n as f64))
                .map(|n| n as f64)
                .collect()))
        }
        "magic" => {
            need(name, args, 1)?;
            one(magic(usize_arg(&args[0], name)?)?)
        }
        "triu" | "tril" => {
            need(name, args, 1)?;
            let a = &args[0];
            let k = match args {
                [_] => 0.0,
                [_, k] if k.len() == 1 && k[[0, 0]].fract() == 0.0 => k[[0, 0]],
                [_, _] => return Err(Error::new(format!("{name}: K must be an integer"))),
                _ => return Err(Error::new(format!("Invalid call to {name}"))),
            };
            one(Matrix::from_shape_fn(a.dim(), |(i, j)| {
                let d = j as f64 - i as f64;
                if (name == "triu" && d >= k) || (name == "tril" && d <= k) {
                    a[[i, j]]
                } else {
                    0.0
                }
            }))
        }
        "double" => {
            need(name, args, 1)?;
            one(args[0].clone())
        }
        "logical" => {
            need(name, args, 1)?;
            one(args[0].mapv(|x| (x != 0.0) as u8 as f64))
        }
        "nnz" => {
            need(name, args, 1)?;
            one(scalar(args[0].iter().filter(|x| **x != 0.0).count() as f64))
        }
        "xor" => {
            need(name, args, 2)?;
            one(ops::broadcast(&args[0], &args[1], "xor", |a, b| {
                ((a != 0.0) != (b != 0.0)) as u8 as f64
            })?)
        }
        "isequal" => {
            need(name, args, 2)?;
            one(bool_m(args[0] == args[1]))
        }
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
            if m[[ni, nj]] != 0.0 {
                i = (i + 1) % n;
            } else {
                (i, j) = (ni, nj);
            }
        }
        m
    };
    Ok(if n % 2 == 1 {
        odd(n)
    } else if n % 4 == 0 {
        Matrix::from_shape_fn((n, n), |(i, j)| {
            let v = (i * n + j + 1) as f64;
            if (i % 4 == j % 4) || ((i % 4) + (j % 4) == 3) {
                (n * n + 1) as f64 - v
            } else {
                v
            }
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
    fn legacy_seed_folds_vectors() {
        assert_eq!(legacy_seed(&scalar(42.0)), 42.0);
        assert_eq!(legacy_seed(&row(vec![1.0, -2.7])), 33.0);
        assert!(legacy_seed(&row(vec![1e12, 1e12])) < 4_294_967_296.0);
    }

    #[test]
    fn constructors() {
        assert_eq!(c("zeros", &[scalar(2.0), scalar(3.0)]).dim(), (2, 3));
        assert_eq!(
            c("eye", &[scalar(2.0)]),
            crate::array![[1.0, 0.0], [0.0, 1.0]]
        );
        assert_eq!(c("pi", &[]), scalar(std::f64::consts::PI));
        assert_eq!(c("ones", &[row(vec![2.0, 2.0])]).dim(), (2, 2));
    }

    #[test]
    fn trig_and_math() {
        assert!((c("sin", &[scalar(std::f64::consts::FRAC_PI_2)])[[0, 0]] - 1.0).abs() < 1e-12);
        assert_eq!(c("sqrt", &[row(vec![4.0, 9.0])]), row(vec![2.0, 3.0]));
        assert_eq!(
            c("max", &[row(vec![1.0, 5.0]), scalar(3.0)]),
            row(vec![3.0, 5.0])
        );
    }

    #[test]
    fn nargout_variants() {
        let r = call("size", &[Matrix::zeros((2, 3))], 2).unwrap().unwrap();
        assert_eq!(r, vec![scalar(2.0), scalar(3.0)]);
        let r = call("max", &[row(vec![1.0, 7.0])], 2).unwrap().unwrap();
        assert_eq!(r, vec![scalar(7.0), scalar(2.0)]);
    }

    #[test]
    fn variance_accepts_normalization_and_dimension_options() {
        let x = crate::col(vec![1.0, 3.0]);
        let values = call("var", &[x.clone(), scalar(1.0)], 2).unwrap().unwrap();
        assert_eq!(values, vec![scalar(1.0), scalar(2.0)]);
        assert_eq!(
            call("std", &[x.clone()], 1).unwrap().unwrap(),
            vec![scalar(2.0f64.sqrt())]
        );
        assert!(call("var", &[x.clone(), scalar(2.0)], 1).is_err());
        assert!(call("var", &[x, scalar(0.0)], 3).is_err());
        let empty = call("var", &[Matrix::zeros((0, 0))], 1).unwrap().unwrap();
        assert_eq!(empty.len(), 1);
        assert!(empty[0][[0, 0]].is_nan());
        assert!(call("var", &[Matrix::zeros((0, 0)), scalar(2.0)], 1).is_err());
    }

    #[test]
    fn roadmap_batch_one() {
        let v = |x: &[f64]| row(x.to_vec());
        let c = |n: &str, a: &[Matrix]| call(n, a, 1).unwrap().unwrap().remove(0);
        assert_eq!(
            c("circshift", &[v(&[1.0, 2.0, 3.0]), scalar(1.0)]),
            v(&[3.0, 1.0, 2.0])
        );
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
            assert!(
                m.rows().into_iter().all(|r| r.sum() == target),
                "rows n={n}"
            );
            assert!(
                m.columns().into_iter().all(|r| r.sum() == target),
                "cols n={n}"
            );
            assert_eq!((0..n).map(|i| m[[i, i]]).sum::<f64>(), target, "diag n={n}");
        }
    }

    #[test]
    fn random_is_in_range() {
        seed(1);
        assert!((0..100).all(|_| (0.0..1.0).contains(&rand_f64())));
    }
}
