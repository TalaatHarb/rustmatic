//! Printed-output compatibility with GNU Octave.
//!
//! Runs every case from `cases/*.m`, `rustmatic-script/tests/parity/*.m` and the bundled examples
//! through Octave (one batch process) and through the rustmatic interpreter, then compares what
//! they printed. Cases listed in `known_mismatches.txt` may differ; any other difference fails.
//! A Markdown report is written to `target/octave-compat/report.md`.
//!
//! Opt-in: `RUSTMATIC_OCTAVE_TESTS=1`. Set `RUSTMATIC_OCTAVE_BLESS=1` to rewrite
//! `known_mismatches.txt` from the current results.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use rustmatic_octave_compat::{Outcome, Verdict, compare, corpus, octave_for_tests, read_name_list, run_rustmatic, skip_reason, work_dir};

fn excerpt(s: &str) -> String {
    let lines: Vec<_> = s.lines().collect();
    let mut out = lines.iter().take(40).copied().collect::<Vec<_>>().join("\n");
    if lines.len() > 40 {
        let _ = write!(out, "\n... ({} more lines)", lines.len() - 40);
    }
    out
}

fn describe(o: &Outcome) -> String {
    let mut s = excerpt(&o.output);
    if let Some(e) = &o.error {
        let _ = write!(s, "\nerror: {e}");
    }
    s
}

#[test]
fn printed_output_matches_octave() {
    let Some(octave) = octave_for_tests() else { return };
    let known_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("known_mismatches.txt");
    let known: BTreeSet<String> = read_name_list(&known_path).into_iter().collect();

    let (cases, skipped): (Vec<_>, Vec<_>) = corpus().into_iter().partition(|c| skip_reason(&c.src).is_none());
    let work = work_dir();
    let octave_results = octave.run_batch(&cases, &work.join("octave")).unwrap_or_else(|e| panic!("{e}"));

    let mut verdicts: BTreeMap<String, Verdict> = BTreeMap::new();
    let mut details = String::new();
    for c in &cases {
        let r = run_rustmatic(&c.src, &work.join("rustmatic").join(&c.name));
        let o = octave_results.get(&c.name).cloned().unwrap_or(Outcome {
            output: String::new(),
            error: Some("case missing from Octave output (crash or timeout?)".into()),
        });
        let v = compare(&o, &r);
        verdicts.insert(c.name.clone(), v);
        if !v.passes() || v == Verdict::ErrorMessage {
            let _ = write!(
                details,
                "\n### `{}` — {v:?}\n\n<details><summary>source</summary>\n\n```octave\n{}\n```\n</details>\n\nOctave:\n```text\n{}\n```\nrustmatic:\n```text\n{}\n```\n",
                c.name,
                excerpt(c.src.trim_end()),
                describe(&o),
                describe(&r)
            );
        }
    }

    let failing: BTreeSet<_> = verdicts.iter().filter(|(_, v)| !v.passes()).map(|(n, _)| n.clone()).collect();
    let regressions: Vec<_> = failing.difference(&known).cloned().collect();
    let fixed: Vec<_> = known.iter().filter(|n| verdicts.get(*n).is_some_and(|v| v.passes())).cloned().collect();

    let mut counts: BTreeMap<Verdict, usize> = BTreeMap::new();
    for v in verdicts.values() {
        *counts.entry(*v).or_default() += 1;
    }
    let mut report = format!("# rustmatic vs {}\n\n| verdict | cases |\n|---|---|\n", octave.version().unwrap_or_default());
    for (v, n) in &counts {
        let _ = writeln!(report, "| {v:?} | {n} |");
    }
    let _ = writeln!(report, "| skipped | {} |\n", skipped.len());
    let _ = writeln!(report, "New mismatches (not in known_mismatches.txt): {}\n", regressions.len());
    for n in &regressions {
        let _ = writeln!(report, "- `{n}` ({:?})", verdicts[n]);
    }
    let _ = writeln!(report, "\nKnown mismatches that now pass (remove from known_mismatches.txt): {}\n", fixed.len());
    for n in &fixed {
        let _ = writeln!(report, "- `{n}`");
    }
    let _ = writeln!(report, "\n## Skipped\n");
    for c in &skipped {
        let _ = writeln!(report, "- `{}`: {}", c.name, skip_reason(&c.src).unwrap());
    }
    let _ = writeln!(report, "\n## Differences\n{details}");
    std::fs::create_dir_all(&work).unwrap();
    let report_path = work.join("report.md");
    std::fs::write(&report_path, &report).unwrap();
    eprintln!("{counts:?}; {} skipped; report: {}", skipped.len(), report_path.display());

    if std::env::var_os("RUSTMATIC_OCTAVE_BLESS").is_some() {
        let mut list = String::from(
            "# Cases whose output is known to differ from GNU Octave (see target/octave-compat/report.md).\n\
             # Regenerate with RUSTMATIC_OCTAVE_TESTS=1 RUSTMATIC_OCTAVE_BLESS=1 cargo test -p rustmatic-octave-compat\n",
        );
        // Entries for cases that did not run (filtered out) are kept.
        let mut entries: BTreeSet<String> = known.iter().filter(|n| !verdicts.contains_key(*n)).cloned().collect();
        entries.extend(failing.iter().cloned());
        for n in &entries {
            match verdicts.get(n) {
                Some(v) => writeln!(list, "{n} # {v:?}").unwrap(),
                None => writeln!(list, "{n}").unwrap(),
            }
        }
        std::fs::write(&known_path, list).unwrap();
        eprintln!("wrote {} known mismatches to {}", entries.len(), known_path.display());
        return;
    }
    if !fixed.is_empty() {
        eprintln!("note: these known mismatches now match Octave; remove them from known_mismatches.txt: {fixed:?}");
    }
    assert!(regressions.is_empty(), "{} new Octave mismatches: {regressions:?}\nsee {}", regressions.len(), report_path.display());
}
