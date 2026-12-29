//! Numeric compatibility with GNU Octave through the `mocktave` crate.
//!
//! Each curated expression is assigned to a variable in one script; mocktave evaluates the script
//! in Octave and parses the saved workspace, and the same script runs in the rustmatic
//! interpreter. Values are compared with a relative tolerance, independent of display format.
//!
//! The Octave part is opt-in (`RUSTMATIC_OCTAVE_TESTS=1`); checking that rustmatic evaluates every
//! expression always runs.

use rustmatic_octave_compat::{Octave, octave_for_tests};
use rustmatic_script::{Interpreter, Value};

const EXPRESSIONS: &[(&str, &str)] = &[
    ("inv", "inv([4 7; 2 6])"),
    ("det", "det([2 1 0; 1 3 1; 0 1 4])"),
    ("solve", "[4 -2 1; -2 4 -2; 1 -2 4] \\ [11; -16; 17]"),
    ("eig_sym", "eig([2 1; 1 2])"),
    ("svd", "svd([3 2 2; 2 3 -2])"),
    ("chol", "chol([4 2; 2 3])"),
    ("pinv", "pinv([1 2; 3 4; 5 6])"),
    ("expm", "expm([0 1; -1 0])"),
    ("norm2", "norm([1 2; 3 4])"),
    ("norm_fro", "norm([1 2; 3 4], 'fro')"),
    ("norm1", "norm([1 -2 3], 1)"),
    ("norm_inf_matrix", "norm([1 2; 3 4], Inf)"),
    ("lstsq_over", "[1 1; 1 2; 1 3] \\ [1; 2; 2]"),
    ("lstsq_under", "[1 2 3] \\ 6"),
    ("lstsq_rank_deficient", "[1 2; 2 4; 3 6] \\ [1; 2; 3]"),
    ("mrdivide_rect", "[1 2 3; 4 5 6] / [1 0 1; 0 1 1]"),
    ("rank", "rank(magic(4))"),
    ("trace", "trace(magic(3))"),
    ("kron", "kron([1 2], [1; 1])"),
    ("magic4", "magic(4)"),
    ("cumsum", "cumsum([1 2; 3 4])"),
    ("cumprod", "cumprod(1:5)"),
    ("prod", "prod([1 2; 3 4])"),
    ("sum_dim2", "sum(magic(4), 2)"),
    ("mean", "mean([1 2; 3 5])"),
    ("median", "median([3 1 4 1 5])"),
    ("std", "std([2 4 4 4 5 5 7 9])"),
    ("var", "var([1 2 3 4])"),
    ("var_population", "var([1 3], 1)"),
    ("var_weighted", "var([1 2 3], [1 2 1])"),
    ("std_weighted_dim2", "std([1 2 3; 4 5 6], [1 2 1], 2)"),
    ("var_all", "var([1 2; 3 4], [], 'all')"),
    ("var_complex", "var([1+2i; 3i])"),
    ("std_complex_population", "std([1+2i; 3i], 1)"),
    ("cov_complex_real", "real(cov([1+2i, 2-i; 3i, 4+2i]))"),
    ("cov_complex_imag", "imag(cov([1+2i, 2-i; 3i, 4+2i]))"),
    ("meansq_complex", "meansq([1+2i; 3i])"),
    ("sort_desc", "sort([3 1 2], 'descend')"),
    ("max_cols", "max([1 5; 7 2])"),
    ("min_dim2", "min([4 2 8; 1 9 3], [], 2)"),
    ("polyfit", "polyfit(1:5, [2.1 3.9 6.2 7.8 10.1], 1)"),
    ("polyval", "polyval([1 -3 2], 0:3)"),
    ("roots", "sort(roots([1 -6 11 -6]))"),
    ("conv", "conv([1 2], [1 3])"),
    ("filter", "filter(1, [1 -0.5], [1 1 1])"),
    ("interp1", "interp1([1 2 3], [10 20 30], [1.5 2.5])"),
    ("trapz", "trapz([1 2 3])"),
    ("diff", "diff([1 4 9 16])"),
    ("fft_abs", "abs(fft([1 2 3 4]))"),
    ("ifft_roundtrip", "real(ifft(fft([1 2 3])))"),
    ("linspace", "linspace(0, 1, 5)"),
    ("cross", "cross([1 0 0], [0 1 0])"),
    ("dot", "dot([1 2 3], [4 5 6])"),
    ("mod_neg", "mod(-7, 3)"),
    ("rem_neg", "rem(-7, 3)"),
    ("round_half", "round([-2.5 -1.5 0.5 1.5 2.5])"),
    ("fix", "fix([-2.5 2.5])"),
    ("nchoosek", "nchoosek(5, 2)"),
    ("factorial", "factorial(5)"),
    ("gamma", "gamma(0.5)"),
    ("erf", "erf(0.5)"),
    ("primes", "primes(20)"),
    ("gcd_lcm", "[gcd(12, 18), lcm(4, 6)]"),
    ("reshape", "reshape(1:6, 2, 3)"),
    ("repmat", "repmat([1 2], 2, 2)"),
    ("circshift", "circshift(1:5, 2)"),
    ("find", "find([0 1 0 1])"),
    ("hypot_atan2", "[hypot(3, 4), atan2(1, -1)]"),
    ("elementary", "[exp(1), log(10), log2(8), sqrt(2), 2 ^ 0.5]"),
    ("triu", "triu(magic(3))"),
    ("eye_rect", "eye(2, 3)"),
    ("diag", "diag([1 2])"),
    ("unique", "unique([3 1 2 3 1])"),
    ("logical_ops", "double([1 2 3] > 2 & [1 0 1])"),
    ("any_all", "[any([0 0 1]), all([1 1 0])]"),
    ("transpose", "[1 2; 3 4]'"),
    ("power", "[1 2; 3 4] ^ 2"),
    ("elementwise", "[1 2; 3 4] .* [5 6; 7 8] ./ 2"),
];

/// Further expressions, one `name | expression` per line (`#` starts a comment line).
const EXPRESSION_FILES: &[&str] = &[
    include_str!("../cases/numeric_linalg_more.txt"),
    include_str!("../cases/numeric_signal_more.txt"),
    include_str!("../cases/numeric_array_more.txt"),
    include_str!("../cases/numeric_numeric_more.txt"),
];

fn expressions() -> impl Iterator<Item = (&'static str, &'static str)> {
    let lines = EXPRESSION_FILES.iter().flat_map(|f| f.lines()).map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'));
    EXPRESSIONS.iter().copied().chain(lines.map(|l| {
        let (name, expr) = l.split_once('|').expect("`name | expression`");
        (name.trim(), expr.trim())
    }))
}

/// Expressions whose rustmatic result is known to differ from Octave.
const KNOWN_MISMATCHES: &[&str] = &[];

fn var_name(name: &str) -> String {
    format!("r_{name}")
}

fn script() -> String {
    expressions().map(|(name, expr)| format!("try\n  {} = double({expr});\ncatch\n  {0} = 'ERROR';\nend\n", var_name(name))).collect()
}

/// Rows of `m`, or the error/unsupported type as text.
type Numeric = Result<Vec<Vec<f64>>, String>;

fn rustmatic_values() -> Vec<(&'static str, Numeric)> {
    rustmatic_script::with_big_stack(|| {
        let mut it = Interpreter::with_io(Box::new(std::io::sink()), Box::new(std::io::empty()));
        it.run_source(&script()).expect("curated script runs");
        expressions()
            .map(|(name, _)| {
                let v = match it.get_var(&var_name(name)) {
                    Some(Value::Num(m)) => Ok(m.rows().into_iter().map(|r| r.to_vec()).collect()),
                    Some(Value::Str(s)) => Err(s.clone()),
                    Some(_) => Err("non-real result".into()),
                    None => Err("missing".into()),
                };
                (name, v)
            })
            .collect()
    })
}

fn octave_eval(octave: &Octave, code: &str) -> mocktave::InterpreterResults {
    match octave {
        Octave::Native(exe) => mocktave::NativeInterpreter::with_executable(exe).try_eval(code).unwrap_or_else(|e| panic!("{e}")),
        #[cfg(feature = "docker")]
        Octave::Docker(_) => mocktave::Interpreter::new(mocktave::Backend::Docker)
            .and_then(|i| i.try_eval(code))
            .unwrap_or_else(|e| panic!("{e}")),
        #[cfg(not(feature = "docker"))]
        Octave::Docker(_) => panic!("mocktave's Docker backend needs `--features docker`"),
    }
}

fn octave_value(results: &mocktave::InterpreterResults, name: &str) -> Numeric {
    use mocktave::OctaveType;
    match results.get(&var_name(name)) {
        Some(OctaveType::Scalar(x)) => Ok(vec![vec![x]]),
        Some(OctaveType::Matrix(m)) => Ok(m),
        Some(OctaveType::Empty) => Ok(vec![]),
        Some(OctaveType::String(s)) => Err(s),
        other => Err(format!("unsupported Octave value {other:?}")),
    }
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn same(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
    let rows = |m: &[Vec<f64>]| m.iter().filter(|r| !r.is_empty()).count();
    rows(a) == rows(b) && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| close(*p, *q)))
}

#[test]
fn rustmatic_evaluates_every_curated_expression() {
    let failures: Vec<_> = rustmatic_values().into_iter().filter(|(_, v)| v.is_err()).collect();
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn numeric_results_match_octave() {
    let Some(octave) = octave_for_tests() else { return };
    let results = octave_eval(&octave, &script());
    let mut mismatches = vec![];
    let mut fixed = vec![];
    for (name, ours) in rustmatic_values() {
        let theirs = octave_value(&results, name);
        let matches = matches!((&ours, &theirs), (Ok(a), Ok(b)) if same(a, b));
        let known = KNOWN_MISMATCHES.contains(&name);
        if matches && known {
            fixed.push(name);
        } else if !matches && !known {
            mismatches.push(format!("{name}: rustmatic {ours:?} vs Octave {theirs:?}"));
        }
    }
    if !fixed.is_empty() {
        eprintln!("note: these known mismatches now match Octave; remove them from KNOWN_MISMATCHES: {fixed:?}");
    }
    assert!(mismatches.is_empty(), "{} numeric mismatches:\n{}", mismatches.len(), mismatches.join("\n"));
}
