//! `--lm-head-quant` and `BITTY_LM_HEAD_QUANT` overrides.

use bitllm_runtime::EmbedDType;
use bitllm_server::loader::{load_model, ModelLoadOptions};
use std::process::Command;

fn bench_dtype(cli: Option<&str>, env: Option<&str>) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_bitllm"));
    cmd.args([
        "bench",
        "--model",
        "tiny",
        "--quantize",
        "ternary",
        "--prompt-len",
        "4",
        "--decode-len",
        "2",
        "--batch-sizes",
        "2",
        "--warmup",
        "0",
        "--iters",
        "1",
        "--threads",
        "2",
        "--json",
    ])
    .env_remove("BITTY_LM_HEAD_QUANT");
    if let Some(v) = cli {
        cmd.args(["--lm-head-quant", v]);
    }
    if let Some(v) = env {
        cmd.env("BITTY_LM_HEAD_QUANT", v);
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    v["model"]["lm_head_dtype"].as_str().unwrap().to_string()
}

#[test]
fn bench_cli_and_env_overrides() {
    assert_eq!(bench_dtype(None, None), "fp32");
    assert_eq!(bench_dtype(Some("int8"), None), "int8");
    assert_eq!(bench_dtype(Some("f16"), None), "f16");
    assert_eq!(bench_dtype(None, Some("int8")), "int8");
    assert_eq!(bench_dtype(Some("fp32"), Some("int8")), "fp32");
}

#[test]
fn generate_accepts_flag_and_rejects_unknown() {
    let run = |mode: &str| {
        Command::new(env!("CARGO_BIN_EXE_bitllm"))
            .args([
                "generate",
                "--quantize",
                "ternary",
                "--max-tokens",
                "2",
                "--lm-head-quant",
                mode,
            ])
            .env_remove("BITTY_LM_HEAD_QUANT")
            .output()
            .unwrap()
    };
    let ok = run("int8");
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(!run("bogus").status.success());
}

#[test]
fn loader_applies_lm_head_quant() {
    let opts = ModelLoadOptions {
        quantize: Some("ternary".into()),
        quant_group_size: Some(8),
        lm_head_quant: Some("int8".into()),
        ..Default::default()
    };
    let loaded = load_model(&opts).unwrap();
    assert_eq!(loaded.model.lm_head_dtype(), EmbedDType::Q8);
    assert!(loaded.model.lm_head_int8_acts());
}
