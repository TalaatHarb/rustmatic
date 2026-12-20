use rustmatic_script::{run_to_string, transpile};

#[test]
fn evaluates_real_functions_and_matrix_bandwidths() {
    let src = "\
disp(isequal(realsqrt([0 4; 9 16]), [0 2; 3 4]));
disp(isinf(reallog(0)));
[lo, hi] = bandwidth([0 0 2; 1 0 0; 0 0 0]);
disp(isequal([lo hi], [1 2]));
disp(isdiag([1 0; 0 2]));
disp(istril([1 0; 2 3]));
disp(istriu([1 2; 0 3]));
disp(isbanded([0 0 2; 1 0 0; 0 0 0], 1, 2));
disp(isempty(isbanded([], 0, 0)));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n1\n1\n1\n1\n1\n1\n1\n");
}

#[test]
fn rejects_invalid_real_and_bandwidth_calls() {
    for src in [
        "reallog([-1 2])",
        "realsqrt(-1)",
        "reallog('x')",
        "realsqrt(1+2i)",
        "isbanded(eye(2), -1, 1)",
        "isbanded(eye(2), 1.5, 1)",
        "[a, b] = reallog(1)",
        "bandwidth(eye(2), 'upper')",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn transpiles_real_and_bandwidth_calls() {
    let rust = transpile("a = realsqrt(4); [l, u] = bandwidth(eye(2));").unwrap();
    assert!(rust.contains("__call1(\"realsqrt\""));
    assert!(rust.contains("__call(\"bandwidth\""));
}

#[test]
fn evaluates_grid_and_polynomial_operations() {
    let src = "\
disp(isequal(logspace(0, 2, 3), [1 10 100]));
disp(isequal(logspace(0, 2, 1), 100));
disp(isempty(logspace(0, 2, 0)));
disp(length(logspace(0, 2, 3.9)) == 3);
[x, y] = meshgrid([1 2], [3 4 5]);
disp(isequal(x, [1 2; 1 2; 1 2]) && isequal(y, [3 3; 4 4; 5 5]));
[x, y] = ndgrid([1 2], [3 4 5]);
disp(isequal(x, [1 1 1; 2 2 2]) && isequal(y, [3 4 5; 3 4 5]));
disp(isequal(ndgrid([1 2]), [1; 2]));
[x, y] = ndgrid([1 2]);
disp(isequal(x, [1 1; 2 2]) && isequal(y, [1 2; 1 2]));
[q, r] = deconv([3 6 9 9], [1 2 3]);
disp(isequal(q, [3 0]) && isequal(r, [0 0 0 9]));
disp(isequal(polyvalm([1 2 3], [1 2; 3 4]), [12 14; 21 33]));
disp(isequal(polyreduce([0 0 1 0]), [1 0]));
disp(isequal(polyaffine([2 3 4], [1 2]), [0.5 0.5 3]));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(12));
}

#[test]
fn rejects_unsupported_grid_and_polynomial_forms() {
    for src in [
        "meshgrid([1 2; 3 4])",
        "meshgrid(1, 2, 3)",
        "[a, b, c] = ndgrid([1 2])",
        "logspace(0, Inf)",
        "polyvalm([1 2], [1 2])",
        "deconv([1 2], [0 1])",
        "polyaffine([1 2], [0 0])",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn transpiles_grid_and_polynomial_calls() {
    let rust = transpile(
        "[x, y] = meshgrid([1 2]); [q, r] = deconv([1 2], 1); a = polyvalm([1 2], eye(2));",
    )
    .unwrap();
    assert!(rust.contains("__call(\"meshgrid\""));
    assert!(rust.contains("__call(\"deconv\""));
    assert!(rust.contains("__call1(\"polyvalm\""));
}

#[test]
fn evaluates_sorted_sets_and_indices() {
    let src = "\
[u, idx] = unique([3 1; 1 3]);
disp(isequal(u, [1; 3]) && isequal(idx, [2; 1]));
disp(isequal(union([3 1], [2 3]), [1 2 3]));
disp(isequal(intersect([3 1], [2 3]), 3));
disp(isequal(setdiff([3 1], 3), 1));
disp(isequal(setxor([1 2], [2 3]), [1 3]));
[tf, idx] = ismember([3 9 1], [1 3 3]);
disp(isequal(tf, [1 0 1]) && isequal(idx, [2 0 1]));
disp(length(unique([1 NaN NaN])) == 3);
disp(ismember(NaN, NaN) == 0);
disp(isempty(intersect(NaN, NaN)));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(9));
}

#[test]
fn evaluates_integration_and_statistics() {
    let src = "\
disp(isequal(cumtrapz([1 2 3]), [0 1.5 4]));
disp(isequal(cumtrapz(2, [1 2 3]), [0 3 8]));
disp(isequal(cumtrapz([0 2 4], [1 2 3]), [0 3 8]));
disp(isequal(cumtrapz([1 2; 3 4], 2), [0 1.5; 0 3.5]));
disp(isequal(cumtrapz([0 0; 2 3], [1 2; 3 4]), [0 0; 4 9]));
disp(isequal(cov([1; 2; 3]), 1));
disp(abs(cov([1; 2; 3], 1) - 2/3) < 1e-12);
disp(isequal(cov([1 2 3], [3 2 1]), [1 -1; -1 1]));
disp(isnan(cov(NaN)));
disp(abs(corr([1; 2; 3], [3; 2; 1]) + 1) < 1e-12);
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(10));
}

#[test]
fn rejects_unsupported_set_and_statistical_calls() {
    for src in [
        "unique([1 2], 'stable')",
        "[a, b, c] = unique([1 2])",
        "[a, b] = union([1 2], [2 3])",
        "ismember('a', 'abc')",
        "cumtrapz([1 2], 3)",
        "cumtrapz([1 2], [1 2 3])",
        "cov([1 2], [2 3], 2)",
        "corr([1; 2], [1; 2; 3])",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn transpiles_set_and_statistical_calls() {
    let rust = transpile(
        "[u, i] = unique([2 1]); [tf, j] = ismember(u, [1 2]); c = cov(u); a = cumtrapz(u);",
    )
    .unwrap();
    assert!(rust.contains("__call(\"unique\""));
    assert!(rust.contains("__call(\"ismember\""));
    assert!(rust.contains("__call1(\"cov\""));
    assert!(rust.contains("__call1(\"cumtrapz\""));
}
