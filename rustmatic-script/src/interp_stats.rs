//! Interpreter support for statistical tests whose script forms take string options
//! (alternatives, correlation methods, distribution names) and for `manova`, which prints its
//! results like Octave's statistics-package implementation.

use super::*;
use rustmatic::scalar;
use rustmatic::stat_tests;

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
        other => err(format!("{name}: wrong type argument '{}'", cells::type_desc(other))),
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
    out.into_iter().take(nargout.max(1)).map(Value::Num).collect()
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
            _ => return err(format!("{name}: distribution function must return a numeric array")),
        };
        if m.len() != len {
            return err(format!("{name}: distribution function returned the wrong number of values"));
        }
        Ok(m.t().iter().copied().collect())
    }

    /// Dispatches statistical tests with string options and `manova`. Returns `Ok(None)` for
    /// all-numeric calls of the core tests so the numeric dispatcher handles them.
    pub(super) fn call_stats(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if TEST_BUILTINS.contains(&name)
            && args.iter().any(|a| matches!(a, Value::Str(_)))
        {
            return self.call_test_with_strings(name, args, nargout).map(Some);
        }
        match name {
            "kolmogorov_smirnov_test" => self.kolmogorov_smirnov_test(args, nargout).map(Some),
            "manova" => self.manova(args, nargout).map(Some),
            _ => Ok(None),
        }
    }

    fn call_test_with_strings(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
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
                values([scalar(t.pval), scalar(t.stat), scalar(t.params.unwrap_or(f64::NAN))], nargout)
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
                let (y, x, rr) = (real_arg(name, &args[0])?, real_arg(name, &args[1])?, real_arg(name, &args[2])?);
                let (r, alt) = match args.len() {
                    3 => (0.0, "!=".to_string()),
                    4 => match &args[3] {
                        Value::Str(s) => (0.0, s.clone()),
                        v => (scalar_value(&real_arg(name, v)?, name, "R")?, "!=".to_string()),
                    },
                    _ => (
                        scalar_value(&real_arg(name, &args[3])?, name, "R")?,
                        text_arg(name, &args[4], "ALT")?,
                    ),
                };
                let (p, t, d) = stat_tests::t_test_regression(&y, &x, &rr, r, &alt).map_err(test_error)?;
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
                        let (p, ks, d) = stat_tests::kolmogorov_smirnov_test_2(&x, &y, alt).map_err(test_error)?;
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
                let (p, z) = stat_tests::prop_test_2(nums[0], nums[1], nums[2], nums[3], alt).map_err(test_error)?;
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
            return err(format!("kolmogorov_smirnov_test: no {dist}cdf or {dist}_cdf function found"));
        };
        let mut sorted: Vec<f64> = x.t().iter().copied().collect();
        sorted.sort_by(nan_last);
        let input = rustmatic::col(sorted.clone());
        let z = self.call_distribution(&fname, input, params, "kolmogorov_smirnov_test")?;
        let (p, ks) = stat_tests::kolmogorov_smirnov_test_from_cdf(&sorted, &z, &alt).map_err(test_error)?;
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
