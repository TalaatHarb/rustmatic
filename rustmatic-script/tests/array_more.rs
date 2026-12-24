//! Script-level tests of the array_more functions. Forms that Octave can check are in
//! `parity/array_more.m` and the `numeric_array_more.txt` cases.

use rustmatic_script::{run_to_string, transpile};

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("{src}: {e}"))
}

#[test]
fn which_describes_functions() {
    let out = run("function f(), end\nwhich('sin', 'f'); disp(which('sin')); disp(which('f'))");
    assert_eq!(
        out,
        "'sin' is a built-in function\n'f' is a command-line function\nbuilt-in function\ncommand-line function\n"
    );
}

#[test]
fn vectorize_keeps_captured_variables() {
    assert_eq!(run("c = 2; f = vectorize(@(x) c*x^2); printf('%d\\n', f([1 3]))"), "2\n18\n");
}

#[test]
fn unsupported_forms_are_reported() {
    for (src, message) in [
        ("divergence(1, 2, 3)", "divergence: 3-D vector fields are not supported"),
        ("curl(1, 2, 3, 4, 5, 6)", "curl: 3-D vector fields are not supported"),
        ("vec(1, 3)", "vec: DIM greater than 2 is not supported"),
        ("randg(1, 2, 2, 2)", "randg: N-D arrays are not supported"),
        ("gallery('randsvd', 3)", "gallery: random matrix randsvd is not supported"),
        ("[a, b] = gallery('minij', 3)", "minij: function called with too many outputs"),
        ("list_primes('a')", "list_primes"),
        ("accumdim([1 2], [1; 2], 1, 2, 'sum')", "accumdim: FCN must be a function handle"),
        ("which(3)", "Invalid call to which"),
        ("gallery()", "Invalid call to gallery"),
    ] {
        let e = run_to_string(src).expect_err(src).to_string();
        assert!(e.contains(message), "{src}: {e}");
    }
}

#[test]
fn reducer_errors_propagate() {
    let e = run_to_string("accumdim([1 1], [1; 2], 1, 1, @(x, d) error('boom'))").unwrap_err().to_string();
    assert!(e.contains("boom"), "{e}");
}

#[test]
fn numeric_functions_transpile_standalone() {
    let src = "a = list_primes(5); b = roundb(a / 2); c = accumdim([1 1 2 2 2], a); d = divergence(a, b);
        [e, f] = curl(a, b); g = vec(a, 2); h = logspace(0, Inf, 3); k = randp(2, 1, 3) + randg(1, 1, 3); m = cplxpair(a);";
    let code = transpile(src).unwrap();
    assert!(!code.contains("rustmatic_script::runtime"), "{code}");
}

#[test]
fn which_accepts_command_syntax() {
    assert_eq!(run("which sin"), "'sin' is a built-in function\n");
}
