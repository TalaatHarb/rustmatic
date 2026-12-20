use rustmatic_script::{run_to_string, transpile};

#[test]
fn evaluates_and_manipulates_polynomials() {
    let src = "\
disp(isequal(polyval([1 0 -4], [-2 0 2]), [0 -4 0]));
disp(isequal(polyder([1 0 -4]), [2 0]));
disp(isequal(polyder([1 1], [1 -1]), [2 0]));
disp(isequal(polyint([2 0], 3), [1 0 3]));
disp(isequal(conv([1 1], [1 -1]), [1 0 -1]));
disp(isequal(compan([2; -6; 4; -8]), [3 -2 4; 1 0 0; 0 1 0]));
disp(isempty(compan(4)));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n1\n1\n1\n1\n1\n1\n");
}

#[test]
fn transpiles_polynomial_calls_through_shared_builtins() {
    let rust =
        transpile("x = polyval([1 0 -4], 2); p = polyder([1 0 -4]); c = compan(p);").unwrap();
    assert!(rust.contains("__call1(\"polyval\""));
    assert!(rust.contains("__call1(\"polyder\""));
    assert!(rust.contains("__call1(\"compan\""));
}

#[test]
fn rejects_unsupported_polynomial_forms() {
    for src in [
        "polyval([1 2], 3, 4)",
        "polyder([1 2], [3 4], [5 6])",
        "polyint([1 2], 0, 1)",
        "conv([1 2], [3 4], 1)",
        "compan([])",
        "compan([1 2], [3 4])",
        "compan([1 2; 3 4])",
        "[a, b] = polyval([1 2], 3)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}
