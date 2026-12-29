//! Compile exported projects with local release-equivalent dependencies, offline.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn exported_numeric_and_interactive_projects_build_and_run() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let work = root
        .join("target")
        .join("exported-project-tests")
        .join(std::process::id().to_string());
    let target = root.join("target").join("exported-project-build");
    for (name, source, expected) in [
        ("numeric", "x = ones(2); disp(sum(x(:)));", "4\n"),
        ("interactive", "x = input('value: '); disp(x * 2)", "value: 10\n"),
    ] {
        let dir = work.join(name);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        for (path, mut text) in rustmatic_script::transpile_project(source, name).unwrap() {
            if path == "Cargo.toml" {
                text.push_str(&format!(
                    "\n[patch.crates-io]\nrustmatic = {{ path = {:?} }}\nrustmatic-script = {{ path = {:?} }}\n",
                    root.join("rustmatic"),
                    root.join("rustmatic-script"),
                ));
            }
            std::fs::write(dir.join(path), text).unwrap();
        }
        std::fs::copy(root.join("Cargo.lock"), dir.join("Cargo.lock")).unwrap();
        let mut child = Command::new(env!("CARGO"))
            .args(["run", "--offline", "--quiet"])
            .current_dir(&dir)
            .env("CARGO_TARGET_DIR", &target)
            .env("CARGO_PROFILE_DEV_DEBUG", "0")
            .env_remove("RUSTFLAGS")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"5\n").unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(String::from_utf8(output.stdout).unwrap().replace("\r\n", "\n"), expected);
    }
    std::fs::remove_dir_all(&work).unwrap();
}
