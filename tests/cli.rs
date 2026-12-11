use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    process::{Command, Stdio},
};

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_hintweave"))
        .args(args)
        .output()
        .unwrap()
}
fn success(args: &[&str]) -> Vec<u8> {
    let res = cli(args);
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    res.stdout
}

#[test]
fn train_extract_enrich_evaluate_and_time_via_binary() {
    let cache = "examples/smoke-cache.json";
    let report = success(&["train", cache, "axis-a", "axis-b", "axis-c"]);
    let tmp = std::env::temp_dir().join(format!("hintweave-cli-{}", std::process::id()));
    fs::create_dir_all(&tmp).unwrap();
    let report_path = tmp.join("fit.json");
    fs::write(&report_path, report).unwrap();
    let report_path = report_path.to_str().unwrap();
    let checkpoint = success(&["checkpoint", report_path]);
    let cp_path = tmp.join("scorer.json");
    fs::write(&cp_path, checkpoint).unwrap();
    let request = "examples/request.json";
    assert_eq!(
        success(&["enrich", request, report_path]),
        success(&["enrich", request, cp_path.to_str().unwrap()])
    );
    let enriched: Value =
        serde_json::from_slice(&success(&["enrich", request, report_path])).unwrap();
    assert_eq!(enriched["trace"]["turns"][0]["disposition"], "superseded");
    let evaluation: Value =
        serde_json::from_slice(&success(&["eval", cache, report_path])).unwrap();
    assert_eq!(evaluation["families"].as_array().unwrap().len(), 3);
    success(&["bench", cache, report_path, "10", "20", "axis-c"]);
    fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn rejects_a_wrong_index_from_stdin() {
    let req =
        json!({"query":[1.,0.],"space":{"id":"a","dimension":2},"target":{"id":"b","dimension":2}});
    let mut child = Command::new(env!("CARGO_BIN_EXE_hintweave"))
        .args(["enrich", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(req.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8(out.stderr)
        .unwrap()
        .contains("different embedding configurations"));
}

#[test]
fn fixture_and_bm25_share_the_checked_input() {
    let generated: Value = serde_json::from_slice(&success(&["fixture"])).unwrap();
    let checked: Value = serde_json::from_slice(include_bytes!("../data/support.json")).unwrap();
    assert_eq!(generated, checked);
    let bm25: Value = serde_json::from_slice(&success(&["bm25", "data/support.json"])).unwrap();
    assert_eq!(bm25["bm25_query"]["cases"], 216);
}

#[test]
fn published_weighted_reference_matches_the_benchmarked_baseline() {
    use hintweave::{Checkpoint, Decay};
    let reference =
        Checkpoint::from_json(include_str!("../checkpoints/weighted-recency.json")).unwrap();
    assert_eq!(reference, Checkpoint::weighted(Decay::Recency));
    success(&[
        "enrich",
        "examples/request.json",
        "checkpoints/weighted-recency.json",
    ]);
}
