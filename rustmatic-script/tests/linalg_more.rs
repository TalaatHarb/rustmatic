//! Script-level tests for `rustmatic::linalg_more` that the parity and Octave case files cannot cover.
use rustmatic_script::{run_to_string, transpile};

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

#[test]
fn argument_counts_are_checked_with_and_without_options() {
    for call in [
        "cholupdate(1)",
        "[a, b, c] = cholupdate(1, 1, '+')",
        "qrinsert(1, 1, 1)",
        "qrdelete(1, 1)",
        "[a, b] = bandwidth(1, 'lower')",
        "dot(1i)",
        "dot(1, 2, 3, 4)",
        "krylov(1, 1)",
        "rsf2csf(1)",
        "matrix_type()",
        "svd_driver('gesvd', 'local', 1)",
        "issymmetric(1, 'skew', 1, 1)",
    ] {
        let name = call.split('(').next().unwrap().rsplit(' ').next().unwrap();
        assert!(run_err(call).contains(&format!("Invalid call to {name}")), "{call}: {}", run_err(call));
    }
}

#[test]
fn only_forms_with_options_need_the_dynamic_backend() {
    let dynamic = |src: &str| transpile(src).unwrap().contains("rustmatic_script::runtime");
    for src in ["x = dot([1 2; 3 4], [1 2; 3 4], 2);", "x = issymmetric([1 2; 2 1], 0.1);", "[q, r] = qrdelete(eye(2), eye(2), 1);"] {
        assert!(!dynamic(src), "{src}");
    }
    for src in ["x = issymmetric([1 2; 2 1], 'skew');", "[q, r] = qrdelete(eye(2), eye(2), 1, 'row');", "disp(matrix_type(1))"] {
        assert!(dynamic(src), "{src}");
    }
}

#[test]
fn tall_luupdate_survives_dependent_leading_rows() {
    // The updated pivot block is singular, so a row of the tail has to become a pivot.
    let src = "A = [4 1; 2 3; 1 1]; [L, U, P] = lu(A); x = [-4; 0; 0]; y = [1; 0.25];
        [l, u, p] = luupdate(L, U, P, x, y); disp(norm(p'*l*u - A - x*y') < 1e-12)";
    assert_eq!(run(src), "1\n");
}

#[test]
fn complex_linsolve_has_no_options() {
    assert_eq!(run("x = linsolve([1 1i; 0 2], [1; 2]); printf('%g ', real(x), imag(x))"), "1 1 -1 0 ");
    assert!(run_err("linsolve([1 1i; 0 2], [1; 2], struct('UT', true))").contains("only without OPTS"));
}
