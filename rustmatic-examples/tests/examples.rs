use rustmatic_script::{Interpreter, SharedBuffer, load_project, transpile};
use std::path::{Path, PathBuf};

fn examples() -> Vec<(String, PathBuf)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts");
    let mut found = vec![];
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        if p.is_dir() && p.join("main.m").is_file() {
            found.push((name, p.join("main.m")));
        } else if p.extension().is_some_and(|x| x == "m") {
            found.push((name, p));
        }
    }
    found.sort();
    found
}

fn run(path: &Path) -> String {
    let src = load_project(path).unwrap();
    rustmatic_script::with_big_stack(move || {
        let out = SharedBuffer::new();
        let mut it = Interpreter::with_io(Box::new(out.clone()), Box::new(std::io::Cursor::new("5\n")));
        it.run_source(&src).unwrap_or_else(|e| panic!("example failed: {e}"));
        out.take()
    })
}

#[test]
fn every_example_runs_and_produces_expected_output() {
    // Plots are written relative to the working directory; keep them out of the source tree.
    let tmp = std::env::temp_dir().join("rustmatic-example-tests");
    std::fs::create_dir_all(&tmp).unwrap();
    std::env::set_current_dir(&tmp).unwrap();
    let all = examples();
    assert!(all.len() >= 8, "expected the bundled examples, found {}", all.len());
    for (name, path) in &all {
        let out = run(path);
        assert!(!out.is_empty(), "{name} printed nothing");
        match name.as_str() {
            "hello" => assert!(out.contains("rustmatic has 9 characters")),
            "control_flow" => assert!(out.contains("FizzBuzz") && out.contains("sum 1..100 = 5050") && out.contains("midweek")),
            "statistics" => assert!(out.contains("mean = 18.000, std = 13.491")),
            "projectile" => assert!(out.contains("flight time: 2.883 s")),
            "fft_spectrum" => assert!(out.contains("strongest tone: 50 Hz") && out.contains("second tone:    120 Hz")),
            "fft_complex" => assert!(out.contains("|z| = 5") && out.contains("phase 60.0 degrees") && out.contains("sqrt(-4) = 0+2i")),
            "fft_filter" => assert!(out.contains("filter removed most of the noise")),
            "fft_sizes" => assert!(out.contains("padded N = 1024") && out.contains("padded: 12.500 Hz")),
            "decompositions" => assert!(out.contains("eigenvalues: 1.855 3.476 6.669") && !out.contains(": 0\n")),
            "interactive" => assert!(out.contains("5 squared is 25")),
            "strings" => assert!(out.contains("names match") && out.contains("custom failure: 42")),
            "plot_gallery" => assert!(out.contains("tallest histogram bin: 5 values near 3.50") && out.contains("surface peak: 1.000")),
            _ => {}
        }
    }
    assert!(tmp.join("sine_cosine.svg").is_file() && tmp.join("projectile.svg").is_file());
    let gallery = std::fs::read_to_string(tmp.join("plot_gallery.svg")).unwrap();
    assert!(gallery.contains(">rustmatic plot gallery</text>") && gallery.contains("<polygon"), "gallery panels render");
    let spectrum = std::fs::read_to_string(tmp.join("fft_spectrum.svg")).unwrap();
    assert_eq!(spectrum.matches("<polyline").count(), 2, "one series per subplot panel");
}

#[test]
fn transpilable_examples_translate() {
    for (name, path) in examples() {
        if name == "strings" {
            continue; // uses string variables, which the transpiler rejects by design
        }
        if name.starts_with("fft") || name == "decompositions" {
            continue; // fft results are complex, which the transpiler rejects by design
        }
        let rs = transpile(&load_project(&path).unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(rs.contains("fn main()"), "{name}");
    }
}
