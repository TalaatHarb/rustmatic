use rustmatic_script::{run_to_string, transpile};

#[test]
fn coordinate_conversions_handle_multiple_outputs_and_scalars() {
    let src = "\
[t, r] = cart2pol([3 0], [4 1]);
disp(isequal(r, [5 1]));
[x, y] = pol2cart(t, r);
disp(norm(x - [3 0]) < 1e-12 && norm(y - [4 1]) < 1e-12);
[t, r, z] = cart2pol(0, 1, [2 3]);
disp(isequal(r, [1 1]) && isequal(z, [2 3]));
[t, p, r] = cart2sph([1 0], [1 0], 1);
[x, y, z] = sph2cart(t, p, r);
disp(norm(x - [1 0]) < 1e-12 && norm(y - [1 0]) < 1e-12 && norm(z - [1 1]) < 1e-12);
[t, r] = cart2pol([3 4; 0 1]);
disp(isequal(r, [5; 1]));
disp(abs(cart2pol(0, 1) - pi/2) < 1e-12);
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(6));
}

#[test]
fn invalid_coordinate_inputs_are_rejected() {
    for src in [
        "cart2pol([1 2], [1; 2])",
        "cart2sph(1, 2)",
        "pol2cart([1 2 3 4])",
        "cart2pol('a', 2)",
        "cart2sph(1+2i, 1, 1)",
        "[a, b, c, d] = sph2cart(1, 2, 3)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn transpiles_multiple_coordinate_outputs() {
    let rust = transpile("[x, y, z] = sph2cart(0, 0, 1);").unwrap();
    assert!(rust.contains("__call(\"sph2cart\""));
}

#[test]
fn transpiles_new_single_and_multiple_output_builtins() {
    let rust = transpile(
        "p = polyfit([0 2 4], [1 5 9], 1); y = interp1([0 1], [0 2], .5); \
         w = hanning(3); [s, i] = sortrows([1 2; 3 4], -2); \
         [m, f] = mode([1 1 2]); [n, j] = histc([1 2], [1 2]);",
    )
    .unwrap();
    for name in ["polyfit", "interp1", "hanning"] {
        assert!(rust.contains(&format!("__call1(\"{name}\"")), "{name}");
    }
    for name in ["sortrows", "mode", "histc"] {
        assert!(rust.contains(&format!("__call(\"{name}\"")), "{name}");
    }
}

#[test]
fn evaluates_real_reciprocal_trigonometric_functions() {
    let src = "\
disp(sech(0) == 1 && coth(Inf) == 1);
disp(acotd(0) == 90 && atand(1) == 45);
disp(atan2d(1, -1) == 135);
disp(isinf(secd(90)) && isinf(cscd(180)) && cotd(90) == 0);
disp(norm(atan2d([1; -1], [1 -1]) - [45 135; -45 -135]) < 1e-12);
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(5));
    for src in ["sech('a')", "acot(1+2i)", "atan2d(1)", "[a, b] = atand(1)"] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn evaluates_geometric_areas() {
    let src = "\
disp(polyarea([0 2 2 0], [0 0 3 3]) == 6);
disp(isequal(rectint([0 0 1 1; .5 .5 1 1], [1 1 2 2]), [0; .25]));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n1\n");
    for src in [
        "polyarea([1 2], [1; 2])",
        "rectint([1 2 3], [1 2 3])",
        "polyarea('x', 1)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn evaluates_interpolation_fitting_and_signal_functions() {
    let src = "\
disp(isequal(interp1([0 1 2], [0 2 4], [.5 1.5]), [1 3]));
p = polyfit([0 2 4], [1 5 9], 1);
disp(norm(p - [2 1]) < 1e-10);
disp(abs(sinc(.5) - 2/pi) < 1e-12);
u = unwrap([0 4 8]);
disp(abs(u(3) - (8 - 4*pi)) < 1e-12);
disp(norm(hanning(3) - [0; 1; 0]) < 1e-12);
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(5));
    for src in [
        "interp1([0 1 1], [0 1 2], .5)",
        "polyfit([0 1], [1 2], 2)",
        "unwrap('a')",
        "hamming(0)",
        "[a, b] = polyfit([0 1], [1 2], 1)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}

#[test]
fn evaluates_rearrangements_and_descriptive_statistics() {
    let src = "\
[s, i] = sortrows([1 2; 3 2; 2 1], -2);
disp(isequal(s, [1 2; 3 2; 2 1]) && isequal(i, [1; 2; 3]));
disp(isequal(vec([1 2; 3 4]), [1; 3; 2; 4]));
disp(isequal(vech([1 2; 3 4]), [1; 3; 4]));
disp(isequal(blkdiag([1 2], 3), [1 2 0; 0 0 3]));
[m, f] = mode([3 2 3 2]);
disp(m == 2 && f == 2);
[n, idx] = histc([0 .5 1 3 4], [0 1 3]);
disp(isequal(n, [2 1 1]) && isequal(idx, [1 1 2 3 0]));
disp(meansq([1 2 3]) == 14/3);
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(7));
    for src in [
        "sortrows([1 2], 0)",
        "vech([1 2])",
        "mode('a')",
        "[a,b,c] = mode([1 2])",
        "histc([1 2], [2 1])",
        "meansq(1+2i)",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
}
