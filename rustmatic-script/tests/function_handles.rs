use rustmatic_script::{run_to_string, transpile};
use rustmatic_script::transpile::transpile_numeric;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

fn num(src: &str) -> f64 {
    run(src).trim().parse().unwrap_or_else(|_| panic!("not a number: {:?}", run(src)))
}

#[test]
fn creation_display_and_calls() {
    assert_eq!(run("f = @sin"), "f = @sin\n");
    assert_eq!(run("f = @(x) x.^2 + 1"), "f =\n\n@(x) x .^ 2 + 1\n\n");
    assert_eq!(run("f = @(x) x.^2 + 1; disp(f(3))"), "10\n");
    assert_eq!(run("a = 2; f = @(x, y) a*x + y; a = 100; disp(f(3, 1))"), "7\n");
    assert_eq!(run("f = @() 42; disp(f())"), "42\n");
    assert_eq!(run("g = @max; [m, i] = g([3 9 2]); printf('%d %d\\n', m, i)"), "9 2\n");
    assert_eq!(run("function y = sq(x)\n y = x * x;\nend\nf = @sq; disp(f(5))"), "25\n");
    assert_eq!(run("f = @(v) v(end); disp(f([4 5 6]))"), "6\n");
    assert_eq!(run("f = @(x) x + 1; g = @(x) f(x) * 2; disp(g(1))"), "4\n");
}

#[test]
fn handle_builtins() {
    assert_eq!(run("disp(feval(@plus, 2, 3)); disp(feval('minus', 5, 1))"), "5\n4\n");
    assert_eq!(run("disp(func2str(@(x) sin(x) + 1)); disp(func2str(@cos))"), "@(x) sin (x) + 1\ncos\n");
    assert_eq!(run("f = str2func('@(t) 3*t'); disp(f(2)); g = str2func('sqrt'); disp(g(16))"), "6\n4\n");
    assert_eq!(run("f = @sin; disp(is_function_handle(f)); disp(is_function_handle(1)); disp(class(f)); disp(isa(f, 'function_handle'))"), "1\n0\nfunction_handle\n1\n");
    assert_eq!(run("disp(arrayfun(@(x) x^2, [1 2; 3 4]))"), "    1    4\n    9   16\n");
    assert_eq!(run("[m, i] = arrayfun(@(v) max([v 0 2*v]), [1 2]); disp([m; i])"), "   2   4\n   3   3\n");
    assert_eq!(run("disp(bsxfun(@plus, [1; 2], [10 20]))"), "   11   21\n   12   22\n");
}

#[test]
fn handle_errors() {
    assert!(run_err("f = @(x) x; f(1, 2)").contains("f"));
    assert!(run_err("f = @sin; f + 1").contains("function handle"));
    assert!(run_err("arrayfun(@(x) [x x], 1:3)").to_lowercase().contains("uniform"));
}

#[test]
fn quadrature_from_scripts() {
    assert!((num("disp(quad(@(x) x.^2, 0, 3))") - 9.0).abs() < 1e-4);
    assert!((num("disp(quadgk(@(x) exp(-x.^2), -Inf, Inf))") - std::f64::consts::PI.sqrt()).abs() < 1e-4);
    assert!((num("disp(integral(@(x) 1 ./ x, 1, e))") - 1.0).abs() < 1e-4);
    assert!((num("disp(quadl(@(x) cos(x), 0, pi/2))") - 1.0).abs() < 1e-4);
    assert_eq!(run("disp(quadv(@(x) [x, 2*x], 0, 1))"), "   0.5000   1.0000\n");
    assert!((num("disp(dblquad(@(x, y) x .* y, 0, 1, 0, 2))") - 1.0).abs() < 1e-4);
    assert!((num("disp(integral2(@(x, y) x + y, 0, 1, 0, 1))") - 1.0).abs() < 1e-4);
    assert!((num("disp(triplequad(@(x, y, z) x + 0*y + 0*z, 0, 1, 0, 1, 0, 1))") - 0.5).abs() < 1e-4);
}

#[test]
fn optimization_from_scripts() {
    assert!((num("disp(fzero(@(x) x^2 - 2, [0 2]))") - 2f64.sqrt()).abs() < 1e-4);
    assert!((num("disp(fminbnd(@(x) (x - 1)^2, -3, 3))") - 1.0).abs() < 1e-3);
    assert_eq!(run("x = fminsearch(@(v) (v(1) - 1)^2 + (v(2) + 2)^2, [0 0]); printf('%.2f %.2f\\n', x)"), "1.00 -2.00\n");
    assert_eq!(run("x = fsolve(@(v) [v(1) + v(2) - 3; v(1) - v(2) - 1], [0; 0]); printf('%.3f %.3f\\n', x)"), "2.000 1.000\n");
    assert_eq!(run("x = lsqnonneg([1 0; 0 1], [1; -1]); disp(x')"), "   1   0\n");
}

#[test]
fn ode_from_scripts() {
    let out = run("[t, y] = ode45(@(t, y) -y, [0 1], 1); printf('%.4f %.3f\\n', t(end), y(end))");
    assert_eq!(out, "1.0000 0.368\n");
    let out = run("[t, y] = ode23(@(t, y) [y(2); -y(1)], [0 pi], [0; 1]); printf('%.2f %.2f\\n', y(end, 1), y(end, 2))");
    assert_eq!(out.replace("-0.00", "0.00"), "0.00 -1.00\n");
}

#[test]
fn option_and_handle_forms() {
    assert_eq!(run("disp(plus(1, 2)); disp(mtimes([1 2], [3; 4])); disp(uminus(3)); disp(not(0))"), "3\n11\n-3\n1\n");
    assert_eq!(run("disp(accumarray([1; 2; 1], [10; 20; 30], [], @max))"), "   30\n   20\n");
    assert_eq!(run("disp(accumarray([1; 3], [5; 6], [4 1], [], -1)')"), "   5  -1   6  -1\n");
    assert_eq!(run("disp(issorted([3 2 1], 'descend')); disp(issorted([1 2; 1 3], 'rows'))"), "1\n1\n");
    assert_eq!(run("disp(moment([1 2 3 4], 2, 'r'))"), "7.5000\n");
    assert_eq!(run("disp(lookup([1 2 3], [2 5], 'm'))"), "   2   0\n");
    assert_eq!(run("disp(rat(pi)); disp(rat(0.75))"), "3 + 1/(7 + 1/16)\n1 + 1/(-4)\n");
    assert_eq!(run("printf('%.4f\\n', gammainc(1, 2, 'upper') + gammainc(1, 2))"), "1.0000\n");
    assert_eq!(run("printf('%.4f\\n', betainc(0.5, 2, 3, 'upper'))"), "0.3125\n");
}

#[test]
fn special_functions_from_scripts() {
    assert_eq!(run("printf('%.6f\\n', erf(0.5), erfinv(erf(0.3)), gammaln(5), beta(2, 3))"), "0.520500\n0.300000\n3.178054\n0.083333\n");
    assert_eq!(run("printf('%.6f\\n', psi(1), expint(1), bincoeff(5, 2))"), "-0.577216\n0.219384\n10.000000\n");
    assert_eq!(run("[k, e] = ellipke(0); printf('%.6f %.6f\\n', k, e)"), "1.570796 1.570796\n");
    assert_eq!(run("disp(legendre(1, 0.5)')"), "   0.5000  -0.8660\n");
}

#[test]
fn transpiler_rejects_handles() {
    let e = transpile_numeric("f = @(x) x + 1;").unwrap_err();
    assert!(e.message.contains("function handles"));
    assert!(transpile_numeric("f = @sin;").is_err());
    assert!(transpile_numeric("x = quad('sin', 0, 1);").unwrap_err().message.contains("quad"));
    assert!(transpile_numeric("x = plus(1, 2);").is_err());
    // Anonymous function bodies are compiled to Rust functions by the dynamic backend.
    let rs = transpile("f = @(x) x + 1; disp(f(2))").unwrap();
    assert!(rs.contains("rt.rt_anon(") && rs.contains("fn __anon"));
}
