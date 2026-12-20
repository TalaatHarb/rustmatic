use rustmatic_script::{run_to_string, transpile};

#[test]
fn evaluates_filtering_and_detrending() {
    let src = "\
disp(isequal(filter([1 1], 1, [1 2 3]), [1 3 5]));
disp(isequal(filter([1 1], 1, [1 2; 3 4], [], 2), [1 3; 3 7]));
disp(norm(detrend([3 5 7 9])) < 1e-12);
disp(isequal(detrend([1 3 5], 0), [-2 0 2]));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(4));
    for src in [
        "filter(1, 0, [1 2])",
        "filter(1, 1, [1 2], 1)",
        "[a,b] = filter(1, 1, [1 2])",
        "detrend([1 2], 2)",
        "filter(1+2i, 1, 3)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn evaluates_convolution_shapes_and_quotient_derivatives() {
    let src = "\
disp(isequal(conv([1 2 3], [4 5], 'same'), [13 22 15]));
disp(isequal(conv([1 2 3], [4 5], 'valid'), [13 22]));
[q, d] = polyder(6, [2 4]);
disp(isequal(q, -3) && isequal(d, [1 4 4]));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(3));
    for src in [
        "conv([1 2], [1 2], 'wrong')",
        "conv('x', [1 2], 'same')",
        "conv([1 2], [1 2], 1)",
        "conv([1 2], [1 2], 1+2i)",
        "[q,d] = polyder([1 2], [1 1])",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }

    let rust = transpile("a = conv([1 2], [1 1], 'same'); [q,d] = polyder(6, [2 4]);").unwrap();
    assert!(rust.contains("polynomial_options::conv_shape("));
    assert!(rust.contains("__call(\"polyder\""));
}

#[test]
fn evaluates_resizing_shifting_and_padding() {
    let src = "\
disp(isequal(resize([1 2; 3 4], [3; 1]), [1; 3; 0]));
disp(isequal(resize(3, 2), [3 0; 0 0]));
disp(isequal(shift([1 2 3], -1), [2 3 1]));
disp(isequal(shift([1 2; 3 4], 1, 2), [2 1; 4 3]));
disp(isequal(prepad([1 2 3], 5, 9), [9 9 1 2 3]));
disp(isequal(postpad([1 2; 3 4], 1), [1; 3]));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(6));
    for src in [
        "resize(1, [1 2 3])",
        "resize(1, -1)",
        "shift([1 2], .5)",
        "prepad([1 2], -1)",
        "postpad([1 2], 3, 0, 3)",
        "shift('abc', 1)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}
