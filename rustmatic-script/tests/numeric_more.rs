//! Script-level tests for `rustmatic::numeric_more`. Values are compared with Octave in
//! `parity/numeric_more.m` and in the numeric compatibility cases.

use rustmatic_script::{run_to_string, transpile};

fn error_of(src: &str) -> String {
    run_to_string(src).unwrap_err().to_string()
}

#[test]
fn numeric_forms_use_the_numeric_backend() {
    let rust = transpile("q = quantile([1 2 3 4], .3, 2, 8); z = interp2([1 2; 3 4], 1); [x, y] = treelayout([0 1 1]);").unwrap();
    assert!(!rust.contains("rustmatic_script::runtime"), "{rust}");
}

#[test]
fn invalid_calls_are_rejected() {
    for (src, expect) in [
        ("quantile([1 2 3], .5, 2, 10)", "quantile: Unknown METHOD, '10'"),
        ("quantile([], .5, 1, 1)", "quantile: X must be a non-empty numeric vector or matrix"),
        ("interp2([1 2 3], 1)", "interp2: Z must be a 2-D matrix"),
        ("interp2([1 2; 3 4], -1)", "interp2: N must be an integer >= 0"),
        ("interp2([1 1], [1 2], [1 2; 3 4], 1, 1)", "interp2: X must be strictly monotonic"),
        ("treelayout()", "Invalid call to treelayout"),
        ("treelayout([0; 1])", "treelayout: the first input argument must be a vector of predecessors"),
        ("treelayout([2 1])", "treelayout: vector of predecessors has bad format"),
        ("quadcc(@(x) x)", "Invalid call to quadcc"),
        ("quadcc(@(x) [1 2 3], 0, 1)", "single, real-valued vector of the same size as the input"),
        ("quadcc(@(x) undefined_name(x), 0, 1)", "undefined_name"),
        ("splinefit(1:3, 1:3, 1, 'robust', true)", "splinefit: option \"robust\" is not supported"),
        ("schur([1 2; 3 4], 'a')", "schur: ordered Schur decompositions are not supported"),
    ] {
        let message = error_of(src);
        assert!(message.contains(expect), "{src}: {message}");
    }
}

#[test]
fn quadcc_integrand_may_use_quadcc() {
    let src = "g = @(y) quadcc(@(x) x + y, 0, 1); \
               printf('%.6f %d\\n', quadcc(@(y) arrayfun(g, y), 0, 2), quadcc(@(x) 1 ./ x .^ 2, 0, 1));";
    assert_eq!(run_to_string(src).unwrap(), "3.000000 Inf\n");
}

#[test]
fn only_the_third_mode_output_needs_the_dynamic_backend() {
    let numeric = rustmatic_script::transpile("[m, f] = mode([1 1 2]);").unwrap();
    assert!(!numeric.contains("rustmatic_script::runtime"), "{numeric}");
    let dynamic = rustmatic_script::transpile("[m, f, c] = mode([1 1 2]);").unwrap();
    assert!(dynamic.contains("rustmatic_script::runtime"), "{dynamic}");
}
