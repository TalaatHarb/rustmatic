//! Interpreter support for statistical tests whose script forms take string options
//! (alternatives, correlation methods, distribution names) and for `manova`, which prints its
//! results like Octave's statistics-package implementation.

use super::*;
use rustmatic::complex::CMatrix;
use rustmatic::complex_stats;
use rustmatic::reduce::VarDim;
use rustmatic::scalar;
use rustmatic::stat_tests;
use rustmatic::statistics_extra::CovNanPolicy;

/// Builtins handled here that the core numeric dispatcher does not cover (used by `exist` and
/// `which`; the core dispatcher handles the numeric forms of the other tests).
pub(super) const STATS_BUILTINS: &[&str] = &["manova", "kolmogorov_smirnov_test"];

/// Statistical tests whose alternatives/method options can be given as strings.
const TEST_BUILTINS: &[&str] = &[
    "cor_test",
    "sign_test",
    "t_test",
    "t_test_2",
    "t_test_regression",
    "u_test",
    "var_test",
    "welch_test",
    "wilcoxon_test",
    "z_test",
    "z_test_2",
    "prop_test_2",
    "kolmogorov_smirnov_test_2",
];

fn err<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

fn real_arg(name: &str, v: &Value) -> RResult<Matrix> {
    match v {
        Value::Num(m) => Ok(m.clone()),
        Value::Cx(_) => err(format!("{name}: complex arguments are not supported")),
        Value::Str(_) => err(format!("{name}: string arguments are not supported")),
        other => err(format!(
            "{name}: wrong type argument '{}'",
            cells::type_desc(other)
        )),
    }
}

fn text_arg(name: &str, v: &Value, what: &str) -> RResult<String> {
    match v {
        Value::Str(s) => Ok(s.clone()),
        _ => err(format!("{name}: {what} must be a string")),
    }
}

fn scalar_value(m: &Matrix, name: &str, what: &str) -> RResult<f64> {
    if m.len() == 1 {
        Ok(m[[0, 0]])
    } else {
        err(format!("{name}: {what} must be a scalar"))
    }
}

fn nan_last(a: &f64, b: &f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(b).unwrap_or(Ordering::Equal),
    }
}

fn values(out: impl IntoIterator<Item = Matrix>, nargout: usize) -> Vec<Value> {
    out.into_iter()
        .take(nargout.max(1))
        .map(Value::Num)
        .collect()
}

/// The alternative string in `args[i]`, or the two-sided default when absent.
fn alt_arg<'a>(name: &str, args: &'a [Value], i: usize) -> RResult<&'a str> {
    match args.get(i) {
        None => Ok("!="),
        Some(Value::Str(s)) => Ok(s.as_str()),
        Some(_) => err(format!("{name}: ALT must be a string")),
    }
}

fn test_error(e: rustmatic::Error) -> ScriptError {
    ScriptError::runtime(e.to_string())
}

fn default_complex_dim(x: &CMatrix) -> usize {
    if x.dim().0 == 1 && x.dim().1 != 1 {
        2
    } else {
        1
    }
}

fn complex_all(x: &CMatrix) -> CMatrix {
    CMatrix {
        re: rustmatic::col(x.re.t().iter().copied().collect()),
        im: rustmatic::col(x.im.t().iter().copied().collect()),
    }
}

fn numeric_option(name: &str, value: &Value, what: &str) -> RResult<Matrix> {
    match value {
        Value::Num(m) => Ok(m.clone()),
        _ => err(format!("{name}: {what} must be a real numeric value")),
    }
}

fn complex_dim(name: &str, value: Option<&Value>, default: usize) -> RResult<usize> {
    let Some(value) = value else {
        return Ok(default);
    };
    if matches!(value, Value::Str(s) if s.eq_ignore_ascii_case("all")) {
        return Ok(0);
    }
    let m = numeric_option(name, value, "DIM")?;
    if m.is_empty() {
        return Ok(default);
    }
    if m.len() != 1 {
        return err(format!(
            "{name}: DIM must be a positive integer scalar or 'all'"
        ));
    }
    let dim = rustmatic::as_scalar(&m)?;
    if !dim.is_finite() || dim < 1.0 || dim.fract() != 0.0 {
        return err(format!(
            "{name}: DIM must be a positive integer scalar or 'all'"
        ));
    }
    Ok(dim as usize)
}

fn variance_dim(name: &str, value: Option<&Value>, default: usize) -> RResult<VarDim> {
    let Some(value) = value else {
        return Ok(VarDim::Dim(default));
    };
    if matches!(value, Value::Str(s) if s.eq_ignore_ascii_case("all")) {
        return Ok(VarDim::All);
    }
    let m = numeric_option(name, value, "DIM")?;
    if m.is_empty() {
        return Ok(VarDim::Dim(default));
    }
    if m.nrows() != 1 && m.ncols() != 1 {
        return err(format!(
            "{name}: DIM must be a positive integer scalar, vector, or 'all'"
        ));
    }
    let dims: Vec<f64> = m.iter().copied().collect();
    if dims
        .iter()
        .any(|d| !d.is_finite() || *d < 1.0 || d.fract() != 0.0)
    {
        return err(format!(
            "{name}: DIM must be a positive integer scalar, vector, or 'all'"
        ));
    }
    let mut dims: Vec<usize> = dims.into_iter().map(|d| d as usize).collect();
    let count = dims.len();
    dims.sort_unstable();
    dims.dedup();
    if count != dims.len() {
        return err(format!(
            "{name}: vector DIM must contain non-repeating positive integers"
        ));
    }
    if dims.contains(&1) && dims.contains(&2) {
        Ok(VarDim::All)
    } else {
        Ok(VarDim::Dim(dims[0]))
    }
}

fn covariance_mode(value: &Value) -> Option<CovNanPolicy> {
    match value {
        Value::Str(s) if s.eq_ignore_ascii_case("omitrows") => Some(CovNanPolicy::OmitRows),
        Value::Str(s) if s.eq_ignore_ascii_case("partialrows") => Some(CovNanPolicy::PartialRows),
        _ => None,
    }
}

fn normalization_arg(name: &str, value: &Value) -> RResult<usize> {
    let m = numeric_option(name, value, "normalization")?;
    if m.len() != 1 {
        return err(format!(
            "{name}: normalization must be 0 (sample) or 1 (population)"
        ));
    }
    let normalization = rustmatic::as_scalar(&m)?;
    if !normalization.is_finite() || !matches!(normalization, 0.0 | 1.0) {
        return err(format!(
            "{name}: normalization must be 0 (sample) or 1 (population)"
        ));
    }
    Ok(normalization as usize)
}

fn quantile_method_arg(name: &str, value: &Value) -> RResult<u8> {
    let m = numeric_option(name, value, "METHOD")?;
    let method = if m.len() == 1 {
        rustmatic::as_scalar(&m)?
    } else {
        f64::NAN
    };
    if !method.is_finite() || method.fract() != 0.0 || !(1.0..=9.0).contains(&method) {
        return err(format!("{name}: METHOD must be an integer from 1 to 9"));
    }
    Ok(method as u8)
}

fn complex_stat_call(name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
    const NAMES: &[&str] = &[
        "sort", "mean", "median", "mode", "range", "meansq", "std", "var", "cov", "corr",
        "skewness", "kurtosis", "moment", "iqr", "quantile", "prctile",
    ];
    if !NAMES.contains(&name) || !args.iter().any(|v| matches!(v, Value::Cx(_))) {
        return Ok(None);
    }
    let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
    let x = args.first().ok_or_else(bad)?.complex();
    let one = |value: Value| Ok(Some(vec![value]));
    let real = |matrix: Matrix| one(Value::Num(matrix));
    let dim_or_default = |value: Option<&Value>| complex_dim(name, value, default_complex_dim(&x));

    match name {
        "sort" => {
            if !(1..=3).contains(&args.len()) || nargout > 2 {
                return Err(bad());
            }
            let (mut dim, mut descending) = (0, false);
            for value in &args[1..] {
                match value {
                    Value::Str(s) if s.eq_ignore_ascii_case("ascend") => descending = false,
                    Value::Str(s) if s.eq_ignore_ascii_case("descend") => descending = true,
                    Value::Str(_) => {
                        return err("sort: MODE must be either \"ascend\" or \"descend\"");
                    }
                    _ => dim = complex_dim(name, Some(value), 0)?,
                }
            }
            let (sorted, indices) = complex_stats::sort(&x, dim, descending);
            Ok(Some(if nargout >= 2 {
                vec![Value::from_complex(sorted), Value::Num(indices)]
            } else {
                vec![Value::from_complex(sorted)]
            }))
        }
        "mean" | "median" | "mode" | "range" | "meansq" => {
            if !(1..=2).contains(&args.len())
                || (name == "mode" && nargout > 2)
                || nargout > 1 && name != "mode"
            {
                return Err(bad());
            }
            let dim = dim_or_default(args.get(1))?;
            let input = if dim == 0 { complex_all(&x) } else { x.clone() };
            let dim = if dim == 0 { 1 } else { dim };
            match name {
                "mean" => one(Value::from_complex(complex_stats::mean(&input, dim))),
                "median" => one(Value::from_complex(complex_stats::median(&input, dim))),
                "range" => one(Value::from_complex(complex_stats::range(&input, dim))),
                "meansq" => real(complex_stats::meansq(&input, dim)?),
                _ => {
                    let (value, count) = complex_stats::mode(&input, dim);
                    Ok(Some(if nargout >= 2 {
                        vec![Value::from_complex(value), Value::Num(count)]
                    } else {
                        vec![Value::from_complex(value)]
                    }))
                }
            }
        }
        "std" | "var" => {
            if !(1..=3).contains(&args.len()) || nargout > 2 {
                return Err(bad());
            }
            let all_second =
                matches!(args.get(1), Some(Value::Str(s)) if s.eq_ignore_ascii_case("all"));
            if all_second && args.len() != 2 {
                return Err(bad());
            }
            let weights = if all_second {
                None
            } else {
                args.get(1)
                    .map(|w| numeric_option(name, w, "W"))
                    .transpose()?
            };
            let dim = variance_dim(
                name,
                if all_second { args.get(1) } else { args.get(2) },
                default_complex_dim(&x),
            )?;
            let (value, mean) =
                complex_stats::var_std(&x, weights.as_ref(), dim, name, name == "std")?;
            Ok(Some(if nargout >= 2 {
                vec![Value::Num(value), Value::from_complex(mean)]
            } else {
                vec![Value::Num(value)]
            }))
        }
        "cov" => complex_covariance_call(name, &x, args, nargout),
        "corr" => {
            if !(1..=2).contains(&args.len()) || nargout > 1 {
                return Err(bad());
            }
            let value = if let Some(y) = args.get(1) {
                complex_stats::corr_xy(&x, &y.complex())?
            } else {
                complex_stats::corr(&x)?
            };
            one(Value::from_complex(value))
        }
        "skewness" | "kurtosis" => {
            if !(1..=3).contains(&args.len()) || nargout > 1 {
                return Err(bad());
            }
            let corrected = match args.get(1) {
                None => false,
                Some(value) => {
                    let flag = numeric_option(name, value, "FLAG")?;
                    let flag = if flag.len() == 1 {
                        rustmatic::as_scalar(&flag)?
                    } else {
                        f64::NAN
                    };
                    if !matches!(flag, 0.0 | 1.0) {
                        return err(format!("{name}: FLAG must be 0 or 1"));
                    }
                    flag == 0.0
                }
            };
            let (input, dim) = match complex_dim(name, args.get(2), default_complex_dim(&x))? {
                0 => (complex_all(&x), Some(1)),
                dim => (x.clone(), Some(dim)),
            };
            let value = if name == "skewness" {
                complex_stats::skewness(&input, corrected, dim)?
            } else {
                complex_stats::kurtosis(&input, corrected, dim)?
            };
            one(Value::from_complex(value))
        }
        "moment" => {
            if !(2..=4).contains(&args.len()) || nargout > 1 {
                return Err(bad());
            }
            let p = numeric_option(name, &args[1], "P")?;
            let p = rustmatic::as_scalar(&p)?;
            let type_str = match args.get(2) {
                None => "",
                Some(Value::Str(s)) => s.as_str(),
                Some(_) => return err("moment: TYPE must be a string"),
            };
            let (input, dim) = match complex_dim(name, args.get(3), default_complex_dim(&x))? {
                0 => (complex_all(&x), Some(1)),
                dim => (x, Some(dim)),
            };
            one(Value::from_complex(complex_stats::moment_type(
                &input, p, type_str, dim,
            )?))
        }
        "iqr" => {
            if !(1..=2).contains(&args.len()) || nargout > 1 {
                return Err(bad());
            }
            let (input, dim) = match complex_dim(name, args.get(1), default_complex_dim(&x))? {
                0 => (complex_all(&x), Some(1)),
                dim => (x, Some(dim)),
            };
            real(complex_stats::iqr(&input, dim)?)
        }
        "quantile" | "prctile" => {
            if !(1..=4).contains(&args.len()) || nargout > 1 {
                return Err(bad());
            }
            let default = Matrix::zeros((0, 0));
            let mut probabilities = args
                .get(1)
                .map(|v| numeric_option(name, v, "P"))
                .transpose()?
                .unwrap_or(default);
            if name == "quantile" && probabilities.len() == 1 {
                let count = probabilities[[0, 0]];
                if count.is_finite() && count > 1.0 && count.fract() == 0.0 {
                    if count >= usize::MAX as f64 {
                        return err("quantile: quantile count is too large to represent");
                    }
                    let count = count as usize;
                    let mut generated = Vec::new();
                    generated.try_reserve_exact(count).map_err(|_| {
                        ScriptError::runtime("quantile: unable to allocate quantile probabilities")
                    })?;
                    let denominator = count as f64 + 1.0;
                    generated.extend((1..=count).map(|k| k as f64 / denominator));
                    probabilities =
                        Matrix::from_shape_vec((1, count), generated).map_err(|_| {
                            ScriptError::runtime(
                                "quantile: unable to allocate quantile probabilities",
                            )
                        })?;
                }
            }
            if name == "prctile" && !probabilities.is_empty() {
                probabilities.mapv_inplace(|v| v / 100.0);
            }
            let dim = dim_or_default(args.get(2))?;
            let method = args
                .get(3)
                .map(|v| quantile_method_arg(name, v))
                .transpose()?
                .unwrap_or(5);
            if probabilities
                .iter()
                .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
            {
                return err(format!("{name}: probabilities must be in the range [0, 1]"));
            }
            let input = if dim == 0 { complex_all(&x) } else { x };
            let dim = if dim == 0 { 1 } else { dim };
            one(Value::from_complex(complex_stats::quantile_method(
                &input,
                &probabilities,
                dim,
                method,
            )?))
        }
        _ => Ok(None),
    }
}

fn complex_covariance_call(
    name: &str,
    x: &CMatrix,
    args: &[Value],
    nargout: usize,
) -> RResult<Option<Vec<Value>>> {
    if !(1..=4).contains(&args.len()) || nargout > 1 {
        return err(format!("Invalid call to {name}"));
    }
    let (mut y, mut normalization, mut policy) = (None, 0, CovNanPolicy::Include);
    match args {
        [_] => {}
        [_, Value::Str(_)] => {
            policy = covariance_mode(&args[1])
                .ok_or_else(|| ScriptError::runtime("cov: invalid NaN-row option"))?;
        }
        [_, Value::Num(m)] if m.len() == 1 && matches!(m[[0, 0]], 0.0 | 1.0) => {
            normalization = normalization_arg(name, &args[1])?;
        }
        [_, second] => y = Some(second.complex()),
        [_, second, third] if covariance_mode(third).is_some() => {
            if matches!(second, Value::Num(m) if m.len() == 1 && matches!(m[[0, 0]], 0.0 | 1.0)) {
                normalization = normalization_arg(name, second)?;
            } else {
                y = Some(second.complex());
            }
            policy = covariance_mode(third).unwrap();
        }
        [_, second, third] => {
            y = Some(second.complex());
            normalization = normalization_arg(name, third)?;
        }
        [_, second, third, fourth] => {
            y = Some(second.complex());
            normalization = normalization_arg(name, third)?;
            policy = covariance_mode(fourth)
                .ok_or_else(|| ScriptError::runtime("cov: invalid NaN-row option"))?;
        }
        _ => return err(format!("Invalid call to {name}")),
    }
    let result = if let Some(y) = y {
        complex_stats::cov_xy_with_nan_policy(x, &y, normalization, policy)?
    } else {
        complex_stats::cov_with_nan_policy(x, normalization, policy)?
    };
    Ok(Some(vec![Value::from_complex(result)]))
}

fn real_covariance_call(args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    if !(2..=4).contains(&args.len()) || nargout > 1 {
        return err("Invalid call to cov");
    }
    let (mut y, mut normalization, policy_index) = (None, 0, args.len() - 1);
    let Some(policy) = covariance_mode(&args[policy_index]) else {
        return err("cov: NaN-row option must be 'omitrows' or 'partialrows'");
    };
    match args {
        [_, Value::Str(_)] => {}
        [_, second, _] => {
            if matches!(second, Value::Num(m) if m.len() == 1 && matches!(m[[0, 0]], 0.0 | 1.0)) {
                normalization = normalization_arg("cov", second)?;
            } else {
                y = Some(real_arg("cov", second)?);
            }
        }
        [_, second, third, _] => {
            y = Some(real_arg("cov", second)?);
            normalization = normalization_arg("cov", third)?;
        }
        _ => return err("Invalid call to cov"),
    }
    let x = real_arg("cov", &args[0])?;
    let result = if let Some(y) = y {
        rustmatic::statistics_extra::cov_xy_with_nan_policy(&x, &y, normalization, policy)
    } else {
        rustmatic::statistics_extra::cov_with_nan_policy(&x, normalization, policy)
    }
    .map_err(test_error)?;
    Ok(vec![Value::Num(result)])
}

impl Interpreter {
    /// Whether `name` names a callable function (user function, built-in or `name.m` file).
    pub(super) fn is_known_function(&self, name: &str) -> bool {
        self.functions.contains_key(name) || matches!(self.exist_code(name), 2.0 | 5.0)
    }

    /// Finds a distribution function such as `unifcdf`/`unif_cdf`, trying `dist + suffix` then
    /// `dist + "_" + suffix`.
    pub(super) fn distribution_function(&self, dist: &str, suffix: &str) -> Option<String> {
        let first = format!("{dist}{suffix}");
        if self.is_known_function(&first) {
            return Some(first);
        }
        let second = format!("{dist}_{suffix}");
        self.is_known_function(&second).then_some(second)
    }

    /// Evaluates a vectorised distribution function (`cdf`/`inv`) at the entries of `input`.
    pub(super) fn call_distribution(
        &mut self,
        fname: &str,
        input: Matrix,
        params: &[Value],
        name: &str,
    ) -> RResult<Vec<f64>> {
        let len = input.len();
        let mut call_args = Vec::with_capacity(1 + params.len());
        call_args.push(Value::Num(input));
        call_args.extend_from_slice(params);
        let out = self.call(fname, call_args, 1)?;
        let Some(v) = out.into_iter().next() else {
            return err(format!("{name}: distribution function returned no value"));
        };
        let m = match v {
            Value::Num(m) => m,
            Value::Cx(c) if c.im.iter().all(|&x| x == 0.0) => c.re,
            _ => {
                return err(format!(
                    "{name}: distribution function must return a numeric array"
                ));
            }
        };
        if m.len() != len {
            return err(format!(
                "{name}: distribution function returned the wrong number of values"
            ));
        }
        Ok(m.t().iter().copied().collect())
    }

    /// Dispatches statistical tests with string options and `manova`. Returns `Ok(None)` for
    /// all-numeric calls of the core tests so the numeric dispatcher handles them.
    pub(super) fn call_stats(
        &mut self,
        name: &str,
        args: &[Value],
        nargout: usize,
    ) -> RResult<Option<Vec<Value>>> {
        if let Some(values) = complex_stat_call(name, args, nargout)? {
            return Ok(Some(values));
        }
        if name == "cov" && args.iter().skip(1).any(|a| covariance_mode(a).is_some()) {
            return real_covariance_call(args, nargout).map(Some);
        }
        if TEST_BUILTINS.contains(&name) && args.iter().any(|a| matches!(a, Value::Str(_))) {
            return self.call_test_with_strings(name, args, nargout).map(Some);
        }
        match name {
            "kolmogorov_smirnov_test" => self.kolmogorov_smirnov_test(args, nargout).map(Some),
            "manova" => self.manova(args, nargout).map(Some),
            _ => Ok(None),
        }
    }

    fn call_test_with_strings(
        &mut self,
        name: &str,
        args: &[Value],
        nargout: usize,
    ) -> RResult<Vec<Value>> {
        let out = match name {
            "cor_test" => {
                if !(2..=4).contains(&args.len()) {
                    return err("Invalid call to cor_test");
                }
                let x = real_arg(name, &args[0])?;
                let y = real_arg(name, &args[1])?;
                let alt = match args.get(2) {
                    None => "!=".to_string(),
                    Some(v) => text_arg(name, v, "ALT")?,
                };
                let method = match args.get(3) {
                    None => "pearson".to_string(),
                    Some(v) => text_arg(name, v, "METHOD")?,
                };
                let t = stat_tests::cor_test(&x, &y, &alt, &method).map_err(test_error)?;
                values(
                    [
                        scalar(t.pval),
                        scalar(t.stat),
                        scalar(t.params.unwrap_or(f64::NAN)),
                    ],
                    nargout,
                )
            }
            "sign_test" => {
                if !(2..=3).contains(&args.len()) {
                    return err("Invalid call to sign_test");
                }
                let (x, y) = (real_arg(name, &args[0])?, real_arg(name, &args[1])?);
                let alt = alt_arg(name, args, 2)?;
                let (p, b, n) = stat_tests::sign_test(&x, &y, alt).map_err(test_error)?;
                values([scalar(p), scalar(b), scalar(n)], nargout)
            }
            "t_test" => {
                if !(2..=3).contains(&args.len()) {
                    return err("Invalid call to t_test");
                }
                let x = real_arg(name, &args[0])?;
                let m = scalar_value(&real_arg(name, &args[1])?, name, "M")?;
                let alt = alt_arg(name, args, 2)?;
                let (p, t, d) = stat_tests::t_test(&x, m, alt).map_err(test_error)?;
                values([scalar(p), scalar(t), scalar(d)], nargout)
            }
            "t_test_2" => {
                if !(2..=3).contains(&args.len()) {
                    return err("Invalid call to t_test_2");
                }
                let (x, y) = (real_arg(name, &args[0])?, real_arg(name, &args[1])?);
                let alt = alt_arg(name, args, 2)?;
                let (p, t, d) = stat_tests::t_test_2(&x, &y, alt).map_err(test_error)?;
                values([scalar(p), scalar(t), scalar(d)], nargout)
            }
            "t_test_regression" => {
                if !(3..=5).contains(&args.len()) {
                    return err("Invalid call to t_test_regression");
                }
                let (y, x, rr) = (
                    real_arg(name, &args[0])?,
                    real_arg(name, &args[1])?,
                    real_arg(name, &args[2])?,
                );
                let (r, alt) = match args.len() {
                    3 => (0.0, "!=".to_string()),
                    4 => match &args[3] {
                        Value::Str(s) => (0.0, s.clone()),
                        v => (
                            scalar_value(&real_arg(name, v)?, name, "R")?,
                            "!=".to_string(),
                        ),
                    },
                    _ => (
                        scalar_value(&real_arg(name, &args[3])?, name, "R")?,
                        text_arg(name, &args[4], "ALT")?,
                    ),
                };
                let (p, t, d) =
                    stat_tests::t_test_regression(&y, &x, &rr, r, &alt).map_err(test_error)?;
                values([scalar(p), scalar(t), scalar(d)], nargout)
            }
            "u_test" | "welch_test" | "wilcoxon_test" | "kolmogorov_smirnov_test_2" => {
                if !(2..=3).contains(&args.len()) {
                    return err(format!("Invalid call to {name}"));
                }
                let (x, y) = (real_arg(name, &args[0])?, real_arg(name, &args[1])?);
                let alt = alt_arg(name, args, 2)?;
                match name {
                    "u_test" => {
                        let (p, z) = stat_tests::u_test(&x, &y, alt).map_err(test_error)?;
                        values([scalar(p), scalar(z)], nargout)
                    }
                    "welch_test" => {
                        let (p, t, d) = stat_tests::welch_test(&x, &y, alt).map_err(test_error)?;
                        values([scalar(p), scalar(t), scalar(d)], nargout)
                    }
                    "wilcoxon_test" => {
                        let (p, z) = stat_tests::wilcoxon_test(&x, &y, alt).map_err(test_error)?;
                        values([scalar(p), scalar(z)], nargout)
                    }
                    _ => {
                        let (p, ks, d) = stat_tests::kolmogorov_smirnov_test_2(&x, &y, alt)
                            .map_err(test_error)?;
                        values([scalar(p), scalar(ks), scalar(d)], nargout)
                    }
                }
            }
            "var_test" => {
                if !(2..=3).contains(&args.len()) {
                    return err("Invalid call to var_test");
                }
                let (x, y) = (real_arg(name, &args[0])?, real_arg(name, &args[1])?);
                let alt = alt_arg(name, args, 2)?;
                let (p, f, a, b) = stat_tests::var_test(&x, &y, alt).map_err(test_error)?;
                values([scalar(p), scalar(f), scalar(a), scalar(b)], nargout)
            }
            "z_test" => {
                if !(3..=4).contains(&args.len()) {
                    return err("Invalid call to z_test");
                }
                let x = real_arg(name, &args[0])?;
                let m = scalar_value(&real_arg(name, &args[1])?, name, "M")?;
                let v = scalar_value(&real_arg(name, &args[2])?, name, "V")?;
                let alt = alt_arg(name, args, 3)?;
                let (p, z) = stat_tests::z_test(&x, m, v, alt).map_err(test_error)?;
                values([scalar(p), scalar(z)], nargout)
            }
            "z_test_2" => {
                if !(4..=5).contains(&args.len()) {
                    return err("Invalid call to z_test_2");
                }
                let (x, y) = (real_arg(name, &args[0])?, real_arg(name, &args[1])?);
                let vx = scalar_value(&real_arg(name, &args[2])?, name, "V_X")?;
                let vy = scalar_value(&real_arg(name, &args[3])?, name, "V_Y")?;
                let alt = alt_arg(name, args, 4)?;
                let (p, z) = stat_tests::z_test_2(&x, &y, vx, vy, alt).map_err(test_error)?;
                values([scalar(p), scalar(z)], nargout)
            }
            "prop_test_2" => {
                if !(4..=5).contains(&args.len()) {
                    return err("Invalid call to prop_test_2");
                }
                let mut nums = [0.0; 4];
                for (i, slot) in nums.iter_mut().enumerate() {
                    *slot = scalar_value(&real_arg(name, &args[i])?, name, "X1, N1, X2 and N2")?;
                }
                let alt = alt_arg(name, args, 4)?;
                let (p, z) = stat_tests::prop_test_2(nums[0], nums[1], nums[2], nums[3], alt)
                    .map_err(test_error)?;
                values([scalar(p), scalar(z)], nargout)
            }
            _ => unreachable!("every string-option test is covered"),
        };
        Ok(out)
    }

    /// `kolmogorov_smirnov_test (x, dist, params..., alt)`: looks up `<dist>cdf` or
    /// `<dist>_cdf`, evaluates it on the sorted sample and computes the one- or two-sided test.
    fn kolmogorov_smirnov_test(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        if args.len() < 2 {
            return err("Invalid call to kolmogorov_smirnov_test");
        }
        let x = real_arg("kolmogorov_smirnov_test", &args[0])?;
        let dist = text_arg("kolmogorov_smirnov_test", &args[1], "DIST")?;
        let (params, alt) = match args.last() {
            Some(Value::Str(s)) if args.len() > 2 => (&args[2..args.len() - 1], s.clone()),
            _ => (&args[2..], "!=".to_string()),
        };
        if !((x.nrows() == 1 || x.ncols() == 1) && !x.is_empty()) {
            return err("kolmogorov_smirnov_test: X must be a vector");
        }
        let Some(fname) = self.distribution_function(&dist, "cdf") else {
            return err(format!(
                "kolmogorov_smirnov_test: no {dist}cdf or {dist}_cdf function found"
            ));
        };
        let mut sorted: Vec<f64> = x.t().iter().copied().collect();
        sorted.sort_by(nan_last);
        let input = rustmatic::col(sorted.clone());
        let z = self.call_distribution(&fname, input, params, "kolmogorov_smirnov_test")?;
        let (p, ks) =
            stat_tests::kolmogorov_smirnov_test_from_cdf(&sorted, &z, &alt).map_err(test_error)?;
        Ok(values([scalar(p), scalar(ks)], nargout))
    }

    /// `manova (x, g)`: prints the MANOVA table as the Octave statistics package does.
    fn manova(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        if args.len() != 2 {
            return err("Invalid call to manova");
        }
        if nargout > 0 {
            return err("manova: function called with too many outputs");
        }
        let x = real_arg("manova", &args[0])?;
        let g = real_arg("manova", &args[1])?;
        let r = stat_tests::manova(&x, &g).map_err(test_error)?;
        let text = format!(
            "\nMANOVA Results:\n\n# of groups:    {}\n# of samples:   {}\n# of variables: {}\n\nWilks' Lambda:  {:>5.4}\nApproximate p:  {:>10.9} (chisquare approximation)\n                 {:>10.9} (F approximation)\n\n",
            r.groups, r.samples, r.variables, r.wilks_lambda, r.pval_chisq, r.pval_f
        );
        self.write(&text)?;
        Ok(vec![])
    }
}
