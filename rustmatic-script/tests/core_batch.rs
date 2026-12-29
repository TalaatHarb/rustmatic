use rustmatic_script::run_to_string;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

#[test]
fn elementwise_and_bit_functions() {
    assert_eq!(
        run(
            "disp(bitand(12, 10)); disp(bitor(12, 10)); disp(bitxor(12, 10)); disp(bitshift(1, 3))"
        ),
        "8\n14\n6\n8\n"
    );
    assert_eq!(
        run("disp(bitget(5, 1:3)); disp(bitset(0, 2))"),
        "   1   0   1\n2\n"
    );
    assert_eq!(
        run("disp(asind(1)); disp(acosd(0)); disp(pow2(3)); disp(signbit(-2))"),
        "90\n90\n8\n1\n"
    );
    assert_eq!(run("[n, d] = rat(0.75); printf('%d/%d\\n', n, d)"), "3/4\n");
    assert_eq!(
        run("disp(perms([1 2 3]))"),
        "   3   2   1\n   3   1   2\n   2   3   1\n   2   1   3\n   1   3   2\n   1   2   3\n"
    );
    assert_eq!(run("disp(tand(90)); disp(tand(45))"), "Inf\n1.0000\n");
}

#[test]
fn matrix_functions() {
    assert_eq!(run("disp(sqrtm([4 0; 0 9]))"), "   2   0\n   0   3\n");
    assert_eq!(run("disp(rref([1 2; 3 4]))"), "   1   0\n   0   1\n");
    assert_eq!(
        run("disp(pascal(3))"),
        "   1   1   1\n   1   2   3\n   1   3   6\n"
    );
    assert_eq!(run("disp(invhilb(2))"), "    4   -6\n   -6   12\n");
    assert_eq!(run("disp(hadamard(2))"), "   1   1\n   1  -1\n");
    assert_eq!(
        run("x = linsolve([2 0; 0 4], [2; 8]); disp(x')"),
        "   1   2\n"
    );
    assert_eq!(
        run("printf('%.4f\\n', logm(expm([1 2; 0 3])))"),
        "1.0000\n0.0000\n2.0000\n3.0000\n"
    );
}

#[test]
fn array_utilities() {
    assert_eq!(run("disp(gradient([1 4 9 16]))"), "   3   4   6   7\n");
    assert_eq!(
        run("disp(accumarray([1; 2; 1], [10; 20; 30])')"),
        "   40   20\n"
    );
    assert_eq!(run("disp(nonzeros([0 3; 4 0])')"), "   4   3\n");
    assert_eq!(run("disp(cat(1, [1 2], [3 4]))"), "   1   2\n   3   4\n");
    assert_eq!(run("disp(lookup([1 2 3], [0.5 2.5 9]))"), "   0   2   3\n");
    assert_eq!(
        run("disp(issorted([1 2 2 5])); disp(iqr([1 2 3 4]))"),
        "1\n2\n"
    );
    assert_eq!(run("disp(skewness([1 2 3]))"), "0\n");
    assert_eq!(
        run("p = randperm(5); disp(sort(p))"),
        "   1   2   3   4   5\n"
    );
}

#[test]
fn variance_and_complex_statistics_work_through_the_interpreter() {
    let src = "\
z = [1+2i; 3i];
[v, m] = var([1 3], 1);
disp(v == 1 && m == 2);
disp(std([1 3], 1) == 1);
[v, m] = var(z);
disp(abs(v - 1) < 1e-12);
disp(abs(real(m) - 0.5) < 1e-12 && abs(imag(m) - 2.5) < 1e-12);
disp(abs(std(z, 1) - sqrt(0.5)) < 1e-12);
disp(abs(var(z, [], 'all') - 1) < 1e-12);
disp(abs(var(z, 'all') - 1) < 1e-12);
disp(abs(cov(z) - 1) < 1e-12);
disp(abs(corr(z) - 1) < 1e-12);
disp(meansq(1+2i) == 5);
disp(abs(mean(z, 'all') - (0.5 + 2.5i)) < 1e-12);
disp(abs(quantile(z, 0.5) - (0.5 + 2.5i)) < 1e-12);
";
    assert_eq!(run(src), "1\n".repeat(12));
}

#[test]
fn covariance_nan_row_options_are_available_to_scripts() {
    let src = "\
x = [1 1; 2 NaN; 3 3; NaN 4];
disp(isequal(cov(x, 'omitrows'), [2 2; 2 2]));
disp(all(all(abs(cov(x, 'partialrows') - [1 2; 2 7/3]) < 1e-12)));
disp(isequal(cov(x, 1, 'omitrows'), [1 1; 1 1]));
";
    assert_eq!(run(src), "1\n1\n1\n");
}
