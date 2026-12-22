use std::process::Command;

#[test]
fn times_a_verified_block_not_tokens() {
    let result = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["bench", "--small"])
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    let text = String::from_utf8(result.stdout).unwrap();
    let field = |key: &str| -> f64 {
        text.split_whitespace()
            .find_map(|part| part.strip_prefix(key))
            .unwrap_or_else(|| panic!("missing {key} in {text}"))
            .parse()
            .unwrap()
    };
    assert!(text.contains("device="));
    assert!(text.contains("resident_moe_block"));
    assert_eq!(field("width="), 320.0);
    assert_eq!(field("top_k="), 8.0);
    assert!(field("warmup=") > 0.0 && field("samples=") >= 20.0);
    assert!(field("p50_us=") > 0.0);
    assert!(field("p95_us=") >= field("p50_us="));
    assert!((0.0..0.001).contains(&field("max_abs_error=")));
    assert!(!text.contains("tokens/s"));
}

#[test]
fn refuses_unknown_benchmark_options() {
    let result = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["bench", "--unknown"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Usage:"));
}

#[test]
fn help_and_version_commands_succeed_cleanly() {
    for args in [
        &["--help"][..],
        &["-h"],
        &["help"],
        &["help", "serve"],
        &["help", "chat"],
        &["serve", "--help"],
        &["chat", "--help"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "args={args:?} out={out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("Usage:"), "args={args:?} stdout={text}");
    }
    let ver = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8(ver.stdout).unwrap().contains("inferrax"));
}
