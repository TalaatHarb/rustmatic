use rustmatic_script::run_to_string;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

#[test]
fn piecewise_polynomial_structs() {
    assert_eq!(run("pp = spline(0:3, [0 1 8 27]); disp(pp.form); disp(pp.pieces); disp(ppval(pp, 1.5))"), "pp\n3\n3.3750\n");
    assert_eq!(run("pp = pchip(0:2, [0 1 1]); disp(ppval(pp, [0 2]))"), "   0   1\n");
    assert_eq!(run("q = ppint(mkpp([0 1], [1 0])); disp(ppval(q, 1))"), "0.5000\n");
    assert_eq!(run("d = ppder(mkpp([0 2], [1 0 0])); disp(ppval(d, 2))"), "4\n");
    assert_eq!(run("[x, p, n, k, d] = unmkpp(mkpp([0 1 2], [1 2; 3 4])); disp([n k d]); disp(x)"), "   2   2   1\n   0   1   2\n");
}

#[test]
fn complex_roots() {
    assert_eq!(run("r = roots([1 0 1]); disp(iscomplex(r)); disp(round(imag(r))')"), "1\n   1  -1\n");
    assert_eq!(run("disp(roots([1 -3 2]))"), "   2\n   1\n");
}

#[test]
fn handle_based_solvers() {
    assert_eq!(
        run("[x, obj, info] = sqp([1; 1], @(x) (x(1) - 2)^2 + (x(2) + 1)^2); printf('%.4f %.4f %d\\n', x, info)"),
        "2.0000 -1.0000 101\n"
    );
    assert_eq!(
        run("x = sqp([0; 0], @(x) x(1)^2 + x(2)^2, @(x) x(1) + x(2) - 1); printf('%.4f %.4f\\n', x)"),
        "0.5000 0.5000\n"
    );
    assert_eq!(run("A = [4 1; 1 3]; [x, flag] = pcg(@(v) A * v, [1; 2]); printf('%.5f %.5f %d\\n', x, flag)"), "0.09091 0.63636 0\n");
    assert_eq!(run("A = [4 1; 1 3]; x = gmres(@(v) A * v, [1; 2]); printf('%.5f %.5f\\n', x)"), "0.09091 0.63636\n");
    assert_eq!(run("A = [4 1; 1 3]; x = bicgstab(A, [1; 2], 1e-10, 10, @(v) v ./ diag(A)); printf('%.5f %.5f\\n', x)"), "0.09091 0.63636\n");
}
