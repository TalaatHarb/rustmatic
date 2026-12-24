use rustmatic_script::{run_to_string, transpile};

fn fails_with(src: &str, message: &str) {
    let error = run_to_string(src).unwrap_err().to_string();
    assert!(error.contains(message), "{src}: {error}");
}

#[test]
fn statement_calls_that_would_plot_are_rejected() {
    fails_with("freqz([1 2])", "freqz: plotting is not supported");
    fails_with("periodogram([1 2 3])", "periodogram: plotting is not supported");
    fails_with("periodogram([1 2 3], 'onesided')", "periodogram: plotting is not supported");
    assert_eq!(run_to_string("h = freqz([1 2], 1, 1); disp(h)").unwrap(), "3\n");
}

#[test]
fn argument_and_output_counts_are_checked() {
    fails_with("[a, b, c] = filter(1, 1, [1 2])", "called with too many outputs");
    fails_with("hurst([1 2 3], 1)", "called with too many inputs");
    fails_with("[a, b] = fft2([1 2 3])", "Invalid call to fft2");
    fails_with("arch_test([1 2 3], 1)", "3 input arguments required");
    fails_with("yulewalker({1})", "yulewalker");
}

#[test]
fn arch_test_outputs() {
    let src = "y = [1.2 -.5 2 .3 -1.1 .7 1.9 -.4 .8 -2 .6 1.5 .2 -.9 1.1 .4 -1.6 .5 2.2 -.3]';
        [p, lm] = arch_test(y, (1:20)', 1); printf('%.6f %.6f', p, lm)";
    assert_eq!(run_to_string(src).unwrap(), "0.051665 3.786598");
}

#[test]
fn numeric_calls_use_the_standalone_backend() {
    let dynamic = |src: &str| transpile(src).unwrap().contains("rustmatic_script::runtime");
    assert!(!dynamic("[y, sf] = filter([1 2], 1, [1 2 3], 1, 2); x = detrend(y, 2); disp(fractdiff(x, .5))"));
    assert!(!dynamic("[p, w] = periodogram([1 2 3]); a = yulewalker([3 1 .5]); disp(filter2(a, p))"));
    assert!(dynamic("disp(hamming(4, 'periodic'))"));
    assert!(dynamic("x = fft2([1 2; 3 4]); disp(x)"));
}
