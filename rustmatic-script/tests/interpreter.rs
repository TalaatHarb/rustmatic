use rustmatic_script::{Interpreter, SharedBuffer, run_to_string};

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

#[test]
fn output_and_display() {
    assert_eq!(run("x = 5\ny = [1 2; 3 4]\nz = 2.5;\nz"), "x = 5\ny =\n\n   1   2\n   3   4\n\nz = 2.5000\n");
    assert_eq!(run("disp(pi)\ndisp('hi')\ndisp([1 2 3])"), "3.1416\nhi\n   1   2   3\n");
    assert_eq!(run("printf('%d-%s\\n', 3, 'a'); fprintf('%5.2f\\n', pi); fprintf(1, 'x=%d\\n', 2);"), "3-a\n 3.14\nx=2\n");
    assert_eq!(run("3 + 4"), "ans = 7\n");
    assert_eq!(run("s = sprintf('%d,', [1 2 3]); disp(s)"), "1,2,3,\n");
    assert_eq!(run("disp(num2str(pi)); disp(num2str(42)); disp(['a=' num2str(1.5)])"), "3.1416\n42\na=1.5\n");
}

#[test]
fn conditionals_and_loops() {
    assert_eq!(run("x = 3; if x > 5, disp('big'), elseif x > 2, disp('mid'), else, disp('small'), end"), "mid\n");
    assert_eq!(run("s = 0; for i = 1:5, s += i; end; disp(s)"), "15\n");
    assert_eq!(run("i = 0; while true, i++; if i >= 3, break; end, end, disp(i)"), "3\n");
    assert_eq!(run("n = 0; for i = 1:10\n if mod(i,2)==0, continue; end\n n = n + i;\nend\ndisp(n)"), "25\n");
    assert_eq!(run("k = 0; do k = k + 1; until k >= 3\ndisp(k)"), "3\n");
    assert_eq!(run("switch 'b'\ncase 'a'\n disp(1)\ncase {'b','c'}\n disp(2)\notherwise\n disp(3)\nend"), "2\n");
    assert_eq!(run("for v = [1 2; 3 4], disp(v'), end"), "   1   3\n   2   4\n");
    assert_eq!(run("x = 5; y = (x > 3) && (x < 10) || false; disp(y)"), "1\n");
}

#[test]
fn matrix_and_basic_math() {
    assert_eq!(run("a = [1 2; 3 4]; b = a * a; disp(b)"), "    7   10\n   15   22\n");
    assert_eq!(run("disp([1 2 3] .* [4 5 6])\ndisp([1 2 3]')\ndisp(2 ^ 10)\ndisp(-2^2)"), "    4   10   18\n   1\n   2\n   3\n1024\n-4\n");
    assert_eq!(run("a = [4 3; 6 3]; disp(det(a)); disp(a \\ [1; 2])"), "-6\n   0.5000\n  -0.3333\n");
    assert_eq!(run("x = 1:5; disp(sum(x)); disp(mean(x)); disp(max(x)); disp(numel(x))"), "15\n3\n5\n5\n");
    assert_eq!(run("x = [3 1 2]; [m, i] = max(x); printf('%d %d\\n', m, i);"), "3 1\n");
    assert_eq!(run("disp(mod(-1, 3)); disp(rem(-1, 3)); disp(floor(2.7)); disp(round(2.5)); disp(abs(-3))"), "2\n-1\n2\n3\n3\n");
    assert_eq!(run("A = eye(2) * 3; disp(A); disp(zeros(1,3)); disp(linspace(0,1,3))"), "   3   0\n   0   3\n   0   0   0\n        0   0.5000   1.0000\n");
    assert_eq!(run("disp(size(ones(2,3)))\n[r,c] = size(ones(2,3)); disp(r*10+c)"), "   2   3\n23\n");
}

#[test]
fn indexing_and_assignment() {
    assert_eq!(run("a = [10 20 30]; disp(a(2)); disp(a(end)); disp(a(2:3)); disp(a([1 end]))"), "20\n30\n   20   30\n   10   30\n");
    assert_eq!(run("a = magic(3); disp(a(2,:)); disp(a(:,1)'); disp(a(end,end))"), "   3   5   7\n   8   3   4\n2\n");
    assert_eq!(run("x = []; for i = 1:3, x(end+1) = i^2; end; disp(x)"), "   1   4   9\n");
    assert_eq!(run("a = zeros(2); a(2,2) = 7; a(1,:) = [1 2]; disp(a)"), "   1   2\n   0   7\n");
    assert_eq!(run("a = 1:5; a(a > 2) = 0; disp(a); b = a(a == 0); disp(numel(b))"), "   1   2   0   0   0\n3\n");
    assert_eq!(run("a = 1:5; a(2) = []; disp(a)"), "   1   3   4   5\n");
    assert_eq!(run("s = 'hello'; disp(s(1)); disp(s(end:-1:1)); disp(length(s))"), "h\nolleh\n5\n");
}

#[test]
fn trigonometry() {
    assert_eq!(run("printf('%.4f %.4f %.4f\\n', sin(pi/2), cos(0), tan(pi/4));"), "1.0000 1.0000 1.0000\n");
    assert_eq!(run("printf('%.4f\\n', atan2(1, 1) * 4); printf('%.1f\\n', sind(30)); printf('%.4f\\n', asin(1));"), "3.1416\n0.5\n1.5708\n");
    assert_eq!(run("x = sin(linspace(0, pi, 3)); printf('%.2f ', x); printf('\\n');"), "0.00 1.00 0.00 \n");
}

#[test]
fn functions() {
    let src = "function r = sq(x)\n r = x .^ 2;\nend\nfunction [a, b] = two(x)\n a = x; b = x * 2;\nend\nfunction fact_loop()\n disp('hi')\nend\ndisp(sq(4)); [p, q] = two(3); disp([p q]); fact_loop();\nfunction r = fact(n)\n if n <= 1, r = 1; else r = n * fact(n - 1); end\nend\ndisp(fact(5))";
    assert_eq!(run(src), "16\n   3   6\nhi\n120\n");
    assert!(run_err("function r = f()\n r = f();\nend\nf()").contains("max_recursion_depth"));
    assert_eq!(run("function r = d(a, b)\n if nargin < 2, b = 10; end\n r = a + b;\nend\ndisp(d(1)); disp(d(1, 2))"), "11\n3\n");
}

#[test]
fn errors_and_try() {
    assert_eq!(run("try\n error('boom %d', 3);\ncatch err\n disp(err.message);\nend"), "boom 3\n");
    assert_eq!(run("try, x = [1 2 3](7); catch e, disp('caught'), end").trim(), "caught");
    assert!(run_err("undefined_fn(1)").contains("'undefined_fn' undefined"));
    assert!(run_err("[1 2 3] + [1 2]").contains("nonconformant"));
    assert!(run_err("x = 1 +").contains("parse error"));
    assert!(run_err("error('custom: %s', 'bad')").contains("custom: bad"));
}

#[test]
fn input_reads_numbers_and_strings() {
    let out = SharedBuffer::new();
    let input = std::io::Cursor::new("21\nbob\n[1 2 3]\n");
    let mut it = Interpreter::with_io(Box::new(out.clone()), Box::new(input));
    it.run_source("a = input('n? '); name = input('name: ', 's'); v = input(''); printf('%d %s %d\\n', a * 2, name, sum(v));").unwrap();
    assert_eq!(out.take(), "n? name: 42 bob 6\n");
    let mut it = Interpreter::with_io(Box::new(SharedBuffer::new()), Box::new(std::io::empty()));
    assert!(it.run_source("x = input('');").is_err());
}

#[test]
fn plotting_commands_build_a_figure() {
    let dir = std::env::temp_dir().join("rustmatic_plot_test.svg");
    let path = dir.to_string_lossy().replace('\\', "/");
    run(&format!("x = linspace(0, 2*pi, 20); plot(x, sin(x), 'r'); hold on; plot(x, cos(x)); title('Trig'); xlabel('x'); ylabel('y'); legend('sin', 'cos'); grid on; print('{path}');"));
    let svg = std::fs::read_to_string(&dir).unwrap();
    assert!(svg.contains("Trig") && svg.matches("<polyline").count() == 2 && svg.contains("sin"));
    std::fs::remove_file(&dir).ok();
    assert!(run_err("plot(1:3, 1:2)").contains("same length"));
    assert!(run_err("print('x.png')").contains("SVG"));
}

#[test]
fn type_command() {
    assert_eq!(run("x = 5;\ntype x"), "x is a variable\n\nx = 5\n\n");
    assert_eq!(run("type sin\ntype('disp')"), "sin is a built-in function\ndisp is a built-in function\n");
    assert_eq!(
        run("function r = f(a)\n  r = a + 1;\nend\ntype f"),
        "f is the command-line function:\n\nfunction r = f(a)\n  r = a + 1;\nend\n\n"
    );
    assert_eq!(run("s = type('pi'); printf('%d', ischar(s));"), "1");
    assert!(run_err("type nosuchthing").contains("undefined"));
}

#[test]
fn complex_numbers() {
    assert_eq!(run("z = 3 + 4i"), "z = 3 + 4i\n");
    assert_eq!(run("printf('%g %g', abs(3+4i), angle(1i))"), "5 1.5708");
    assert_eq!(run("w = [1+2i, 3-1i]; disp(w'); disp(real(w .* w))"), "   1 - 2i\n   3 + 1i\n  -3   8\n");
    assert_eq!(run("disp(1i^2); disp(sqrt(-4)); x = (1+2i) * (1-2i)"), "-1\n0 + 2i\nx = 5\n");
    assert_eq!(run("v = zeros(1,2); v(2) = 2i; disp(v); v(2) = 0; disp(isreal(v))"), "   0 + 0i   0 + 2i\n1\n");
    assert_eq!(run("y = fft([1 2 3 4]); disp(y); disp(ifft(y))"), "   10 + 0i   -2 + 2i   -2 + 0i   -2 - 2i\n   1   2   3   4\n");
    assert_eq!(run("disp(max([1i 2])); [m, k] = min([3i, -2, 1 + 1i]); disp(m); disp(k)"), "2\n1 + 1i\n3\n");
    assert!(run_err("[1+1i 2] ^ 2").contains("scalar"));
}

#[test]
fn eigen_and_decompositions() {
    assert_eq!(run("printf('%g %g', eig([2 1; 1 2]))"), "1 3");
    assert_eq!(run("e = eig([0 1; -1 0]); printf('%g %g %g', real(e(1)), imag(e(1)), imag(e(2)))"), "0 1 -1");
    let check = |src: &str| assert_eq!(run(src), "1\n", "{src}");
    check("A = [2 -1 0 3; 1 5 2 0; 0 1 1 1; 4 0 -2 3]; [V, D] = eig(A); disp(norm(A*V - V*D) < 1e-10)");
    check("C = [1+2i 2; 3-1i 4i]; [V, D] = eig(C); disp(norm(C*V - V*D) < 1e-12)");
    check("A = [4 1; 2 3]; [L, U, P] = lu(A); disp(norm(P*A - L*U) < 1e-12)");
    check("A = [1 2; 3 4; 5 6]; [Q, R] = qr(A); disp(norm(Q*R - A) < 1e-12 && norm(Q'*Q - eye(3)) < 1e-12)");
    check("A = [4 2; 2 3]; R = chol(A); disp(norm(R'*R - A) < 1e-12)");
    check("A = [1+1i 2 0; 0 3 1i]; [U, S, V] = svd(A); disp(norm(U*S*V' - A) < 1e-12)");
    check("A = [1 2; 3 4; 5 6]; disp(norm(pinv(A)*A - eye(2)) < 1e-12)");
    check("A = [1+1i 2; 3 4]; disp(norm(A \\ A - eye(2)) < 1e-12 && norm(A / A - eye(2)) < 1e-12)");
    check("A = [2 1; 1 2]; B = A^0.5; disp(norm(B*B - A) < 1e-12)");
    assert_eq!(run("disp(rank([1 2; 2 4])); disp(svd([3 0; 0 4]))"), "1\n   4\n   3\n");
    assert_eq!(run("printf('%.6f', expm([0 pi; -pi 0])(1, 1))"), "-1.000000");
    assert_eq!(run("disp(det([1+1i 2; 3 4]))"), "-2 + 4i\n");
    assert!(run_err("chol([1 2; 2 1])").contains("positive definite"));
    assert!(run_err("eig([1 2 3])").contains("square"));
    assert!(run_err("lu()").contains("Invalid call"));
}

#[test]
fn workspace_commands() {
    let out = run("a = 1; bb = [1 2 3];\nwho\nwhos\nprintf('%d %d\\n', exist('a'), exist('zz'));\nclear a\nprintf('%d\\n', exist('a'));\nclear\nprintf('%d\\n', exist('bb'));");
    assert!(out.contains("a  bb"), "{out}");
    assert!(out.contains("1x3") && out.contains("24"), "{out}");
    assert!(out.contains("1 0\n0\n0\n"), "{out}");
}
