use rustmatic_script::{run_to_string, transpile};

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

fn p_from_ks(ks: f64) -> f64 {
    let mut sum = 0.0;
    for k in 1..=1000 {
        let term = if k % 2 == 0 { -1.0 } else { 1.0 } * (-2.0 * (k as f64).powi(2) * ks * ks).exp();
        sum += term;
        if term.abs() < 1e-16 {
            break;
        }
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

#[test]
fn one_sided_test_alternatives() {
    let src = "\
x = [1 2 3 4 5]; y = [2 4 6 8 10];
p = t_test_2(x, y, '!='); p1 = t_test_2(x, y, '<'); p2 = t_test_2(x, y, '>');
printf('%.12f %.12f %.12f\\n', p, p1, p2);
[p, t, df] = t_test(x, 2, '>');
printf('%.12f %.12f %g\\n', p, t, df);
printf('%.12f\\n', welch_test(x, y, '<'));
printf('%.12f\\n', var_test(x, y, '>'));
printf('%.12f\\n', sign_test([1 2 3 4 5], [0 0 0 0 0], '>'));
printf('%.12f\\n', u_test([1 2 3], [4 5 6], '<'));
printf('%.12f\\n', z_test([1 2 3], 1, 1, '>'));
printf('%.12f\\n', z_test_2(x, [1 2 3 4 6], 2, 2, '<'));
printf('%.12f\\n', prop_test_2(10, 20, 10, 20, '!='));
printf('%.12f\\n', kolmogorov_smirnov_test_2([.1 .2 .3], [.4 .5 .6], '>'));
";
    let out = run(src);
    let lines: Vec<&str> = out.lines().collect();
    let vals: Vec<f64> = lines[0].split_whitespace().map(|s| s.parse().unwrap()).collect();
    assert!((vals[0] - 0.094350).abs() < 1e-5, "{out}");
    assert!((vals[1] - 0.047175).abs() < 1e-5, "{out}");
    assert!((vals[2] - 0.952825).abs() < 1e-5, "{out}");
    let vals: Vec<f64> = lines[1].split_whitespace().map(|s| s.parse().unwrap()).collect();
    assert!((vals[0] - 0.115100).abs() < 1e-5, "{out}");
    assert!((vals[2] - 4.0).abs() < 1e-12, "{out}");
    assert!((lines[2].parse::<f64>().unwrap() - 0.053765597465).abs() < 1e-9, "{out}");
    assert!((lines[3].parse::<f64>().unwrap() - 0.896).abs() < 1e-9, "{out}");
    assert!((lines[4].parse::<f64>().unwrap() - 1.0).abs() < 1e-12, "{out}");
    // The statistics package swaps the tails for sign_test and u_test.
    assert!((lines[5].parse::<f64>().unwrap() - 0.975232693282).abs() < 1e-9, "{out}");
    assert!((lines[6].parse::<f64>().unwrap() - 0.041632258332).abs() < 1e-9, "{out}");
    assert!((lines[7].parse::<f64>().unwrap() - 0.411531636879).abs() < 1e-9, "{out}");
    assert!((lines[8].parse::<f64>().unwrap() - 1.0).abs() < 1e-12, "{out}");
    let ks2: f64 = lines[9].parse().unwrap();
    assert!(ks2 > 0.0 && ks2 < 1.0, "{out}");
    let err = run_err("t_test_2([1 2 3], [2 4 6], '?')");
    assert!(err.contains("not recognized"), "{err}");
    let err = run_err("sign_test([1 2], [1 2], 1)");
    assert!(err.contains("Invalid call"), "{err}");
    let err = run_err("cor_test([1 2 3], [1 2 3], '!=' , 'bogus')");
    assert!(err.contains("bogus") || err.contains("method"), "{err}");
}

#[test]
fn kolmogorov_smirnov_test_with_distribution_functions() {
    let src = "\
function c = myunif_cdf (x)
  c = x;
end
function c = myunift_cdf (x, a, b)
  c = (x - a) / (b - a);
end
function c = mynorm_cdf (x)
  c = 0.5 * erfc(-x / sqrt(2));
end
[p, ks] = kolmogorov_smirnov_test([0.1 0.4 0.5 0.9], 'myunif');
printf('%.12f %.12f\\n', p, ks);
[p, ks] = kolmogorov_smirnov_test([0.1 0.4 0.5 0.9], 'myunif', '<');
printf('%.12f %.12f\\n', p, ks);
[p, ks] = kolmogorov_smirnov_test([-1 0 1], 'mynorm');
printf('%.12f %.12f\\n', p, ks);
[p, ks] = kolmogorov_smirnov_test([1 2 3], 'myunift', 0, 4);
printf('%.12f %.12f\\n', p, ks);
";
    let out = run(src);
    let lines: Vec<Vec<f64>> = out
        .lines()
        .map(|l| l.split_whitespace().map(|s| s.parse::<f64>().unwrap()).collect())
        .collect();
    let expect = |sample: &[f64], cdf: &dyn Fn(f64) -> f64| -> (f64, f64) {
        let n = sample.len() as f64;
        let d_plus = sample
            .iter()
            .enumerate()
            .map(|(i, &x)| (i as f64 + 1.0) / n - cdf(x))
            .fold(f64::NEG_INFINITY, f64::max);
        let d_minus = sample
            .iter()
            .enumerate()
            .map(|(i, &x)| cdf(x) - i as f64 / n)
            .fold(f64::NEG_INFINITY, f64::max);
        let ks = n.sqrt() * d_plus.max(d_minus);
        (p_from_ks(ks), ks)
    };
    let (p, ks) = expect(&[0.1, 0.4, 0.5, 0.9], &|x| x);
    assert!((lines[0][0] - p).abs() < 1e-9 && (lines[0][1] - ks).abs() < 1e-12, "{out}");
    // One-sided "<" uses only the upper CDF deviation and p = exp(-2 ks^2).
    let ks1: f64 = 2.0 * 0.25;
    assert!((lines[1][0] - (-2.0 * ks1 * ks1).exp()).abs() < 1e-12, "{out}");
    assert!((lines[1][1] - ks1).abs() < 1e-12, "{out}");
    // Normal CDF values at -1, 0, 1.
    let phi = |x: f64| {
        let v = match x {
            -1.0 => 0.15865525393145707,
            0.0 => 0.5,
            _ => 0.8413447460685429,
        };
        v
    };
    let (p, ks) = expect(&[-1.0, 0.0, 1.0], &phi);
    assert!((lines[2][0] - p).abs() < 1e-8 && (lines[2][1] - ks).abs() < 1e-10, "{out}");
    // Parameters are forwarded to the CDF function.
    let (p, ks) = expect(&[1.0, 2.0, 3.0], &|v| v / 4.0);
    assert!((lines[3][0] - p).abs() < 1e-9 && (lines[3][1] - ks).abs() < 1e-12, "{out}");
    assert!(run_err("kolmogorov_smirnov_test([1 2], 'nosuchdist')").contains("nosuchdist"));
    assert!(run_err("kolmogorov_smirnov_test([1 2; 3 4], 'myunif')").contains("vector"));
    assert!(run_err(
        "function c = myunif_cdf (x)\n c = x;\nend\nkolmogorov_smirnov_test([1 2], 'myunif', '?')"
    )
    .contains("alternative"));
}

#[test]
fn manova_prints_octave_style_table() {
    let src = "\
x = [1 2; 2 3; 3 4; 5 6; 6 7; 7 8];
g = [1; 1; 1; 2; 2; 2];
manova(x, g);
";
    let out = run(src);
    assert!(out.contains("MANOVA Results:"), "{out}");
    assert!(out.contains("# of groups:    2"), "{out}");
    assert!(out.contains("# of samples:   6"), "{out}");
    assert!(out.contains("# of variables: 2"), "{out}");
    assert!(out.contains("Wilks' Lambda:"), "{out}");
    assert!(out.contains("chisquare approximation"), "{out}");
    assert!(out.contains("F approximation"), "{out}");
    let out = run("manova([-1 -1; -1 1; 1 -1; 1 1; 1 -1; 1 1; 3 -1; 3 1], [1;1;1;1;2;2;2;2]);");
    assert!(out.contains("Wilks' Lambda:  0.5000"), "{out}");
    assert!(out.contains("0.176776695"), "{out}");
    assert!(run_err("manova([1 2 3], [1 1 1])").contains("vector"));
    assert!(run_err("manova([1 2; 3 4], [1 1 1])").contains("length"));
    assert!(run_err("manova([1 2; 3 4], [1 1])").contains("at least 2 groups"));
    assert!(run_err("y = manova([1 2; 2 3; 3 4; 5 6; 6 7; 7 8], [1;1;1;2;2;2])").contains("outputs"));
}

#[test]
fn isargout_tracks_requested_and_ignored_outputs() {
    let src = "\
function [a, b, c] = probe ()
  disp([isargout(1) isargout(2) isargout(3)]);
  a = 1; b = 2; c = 3;
end
function [r, q] = grid ()
  r = 0; q = 0;
  disp(isargout([1 2; 2 1]));
end
probe();
a = probe();
[a, b] = probe();
[~, b] = probe();
[~, ~] = probe();
[a, ~] = grid();
";
    let out = run(src);
    assert_eq!(
        out,
        "   1   0   0\n   1   0   0\n   1   1   0\n   0   1   0\n   0   0   0\n   1   0\n   0   1\n"
    );
    assert_eq!(
        run("function r = f()\n r = 0; disp([isargout(1) isargout(2) isargout(Inf) isargout(1+1i)]);\nend\ny = f();"),
        "   1   0   0   1\n"
    );
    for k in ["0", "-1", "2.5", "NaN", "[1 0]"] {
        let err = run_err(&format!("function r = f(), r = isargout({k}); end; f()"));
        assert!(err.contains("positive integer"), "{err}");
    }
    let err = run_err("isargout(1)");
    assert!(err.contains("only valid inside a function"), "{err}");
    let err = run_err("function r = f(), r = isargout({1}); end; f()");
    assert!(err.contains("numeric array"), "{err}");
}

#[test]
fn isargout_transpiles_through_dynamic_backend() {
    let src = "\
function r = probe ()
  r = [isargout(1) isargout(2)];
end
[~, b] = probe();
disp(b);
";
    let rust = transpile(src).unwrap();
    assert!(rust.contains("rt_eval_ignored"), "{rust}");
}
