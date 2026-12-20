use rustmatic_script::{run_to_string, transpile};

#[test]
fn evaluates_quantiles_and_percentiles() {
    let src = "\
disp(isequal(quantile([1; 2; 3; 4]), [1 1.5 2.5 3.5 4]));
disp(isequal(quantile([1; 2; 3; 4], [.25 .75]), [1.5 3.5]));
disp(isequal(quantile([1 2 3 4], [.25; .75]), [1.5; 3.5]));
disp(isequal(prctile([1 NaN 3 5], [0 50 100]), [1 3 5]));
disp(isequal(quantile([1 2; 3 4], .5, 2), [1.5; 3.5]));
disp(isequal(quantile([1 2 3], 2), [1.5 2.5]));
disp(all(isnan(quantile([]))));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(7));
}

#[test]
fn validates_quantiles_and_emits_shared_dispatch() {
    for src in [
        "quantile([1 2], -.1)",
        "prctile([1 2], 101)",
        "quantile([1 2], .5, 3)",
        "quantile('abc')",
        "[a,b] = quantile([1 2])",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
    let rust = transpile("a = quantile([1 2 3], .5); b = prctile([1 2], 25);").unwrap();
    assert!(rust.contains("__call1(\"quantile\""));
    assert!(rust.contains("__call1(\"prctile\""));
}
