use rustmatic_script::{run_to_string, transpile};

#[test]
fn evaluates_matrix_construction_and_rotation() {
    let src = "\
disp(norm(hilb(2) - [1 0.5; 0.5 1/3]) < 1e-12);
disp(isequal(vander([1 2], 3), [1 1 1; 4 2 1]));
disp(isequal(vander([2 3]), [2 1; 3 1]));
disp(isequal(rot90([1 2 3; 4 5 6]), [3 6; 2 5; 1 4]));
disp(isequal(rot90([1 2 3; 4 5 6], -1), [4 1; 5 2; 6 3]));
disp(isequal(toeplitz([1; 2; 3], [9 4]), [1 4; 2 1; 3 2]));
disp(isequal(toeplitz([1 2]), [1 2; 2 1]));
disp(isequal(hankel([1 2 3], [9; 4; 5; 6]), [1 2 3 4; 2 3 4 5; 3 4 5 6]));
disp(isequal(hankel([1 2]), [1 2; 2 0]));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n1\n1\n1\n1\n1\n1\n1\n1\n");
}

#[test]
fn rejects_unsupported_matrix_call_forms() {
    for src in [
        "hilb()",
        "hilb(-1)",
        "hilb(2, 1)",
        "vander([1 2], 2, 3)",
        "rot90([1 2], 0.5)",
        "toeplitz()",
        "toeplitz([1 2; 3 4])",
        "hankel([1 2], [1 2], [3 4])",
        "[a, b] = hankel([1 2])",
        "[a, b] = hilb(2)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn transpiles_matrix_calls_through_shared_builtins() {
    let rust = transpile(
        "a = hilb(3); b = vander([1 2]); c = rot90(a); d = toeplitz([1 2]); e = hankel([1 2]);",
    )
    .unwrap();
    assert!(rust.contains("__call1(\"hilb\""));
    assert!(rust.contains("__call1(\"vander\""));
    assert!(rust.contains("__call1(\"rot90\""));
    assert!(rust.contains("__call1(\"toeplitz\""));
    assert!(rust.contains("__call1(\"hankel\""));
}
