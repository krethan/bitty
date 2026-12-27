//! CLI coverage for inspect/info, directory quantize, and chat-template
//! auto-detection across Llama 3, Qwen 2.5, and Gemma 2.

use bitllm_runtime::config::{Architecture, ModelConfig};
use bitllm_server::chat_template::{format_chat, ChatTemplateKind};
use bitllm_tokenizer::BpeTokenizer;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bitty_cli_arch_{tag}_{:?}",
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn seq(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed) % 997) as f32;
            (x / 997.0 - 0.5) * 0.2
        })
        .collect()
}

fn write_safetensors(path: &Path, tensors: &[(String, Vec<f32>, Vec<usize>)]) {
    let mut header_map = serde_json::Map::new();
    let mut data = Vec::new();
    let mut offset = 0usize;
    for (name, values, shape) in tensors {
        let bytes: Vec<u8> = values.iter().flat_map(|f| f.to_le_bytes()).collect();
        header_map.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()]
            }),
        );
        offset += bytes.len();
        data.extend_from_slice(&bytes);
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(&header);
    file.extend_from_slice(&data);
    fs::write(path, file).unwrap();
}

fn tiny_hf_dir(dir: &Path, arch: &str) {
    let (architectures, model_type, extra) = match arch {
        "llama" => (
            "LlamaForCausalLM",
            "llama",
            serde_json::json!({
                "rope_theta": 500000.0,
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8
                },
                "tie_word_embeddings": false
            }),
        ),
        "qwen2" => (
            "Qwen2ForCausalLM",
            "qwen2",
            serde_json::json!({
                "rope_theta": 1000000.0,
                "tie_word_embeddings": true
            }),
        ),
        _ => (
            "Gemma2ForCausalLM",
            "gemma2",
            serde_json::json!({
                "sliding_window": 4,
                "attn_logit_softcapping": 50.0,
                "final_logit_softcapping": 30.0,
                "query_pre_attn_scalar": 16.0,
                "tie_word_embeddings": true,
                "hidden_act": "gelu_pytorch_tanh",
                "head_dim": 4
            }),
        ),
    };
    let mut cfg = serde_json::json!({
        "architectures": [architectures],
        "model_type": model_type,
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64
    });
    if let (Some(dst), Some(src)) = (cfg.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    fs::write(
        dir.join("config.json"),
        serde_json::to_string(&cfg).unwrap(),
    )
    .unwrap();

    let hidden = 16usize;
    let vocab = 32usize;
    let q = 16usize;
    let kv = 8usize;
    let ff = 32usize;
    let mut tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            seq(vocab * hidden, 1),
            vec![vocab, hidden],
        ),
        ("model.norm.weight".into(), vec![1.0; hidden], vec![hidden]),
    ];
    if arch == "llama" {
        tensors.push((
            "lm_head.weight".into(),
            seq(vocab * hidden, 2),
            vec![vocab, hidden],
        ));
    }
    for i in 0..2 {
        tensors.push((
            format!("model.layers.{i}.self_attn.q_proj.weight"),
            seq(q * hidden, 10 + i),
            vec![q, hidden],
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.k_proj.weight"),
            seq(kv * hidden, 20 + i),
            vec![kv, hidden],
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.v_proj.weight"),
            seq(kv * hidden, 30 + i),
            vec![kv, hidden],
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.o_proj.weight"),
            seq(hidden * q, 40 + i),
            vec![hidden, q],
        ));
        if arch == "qwen2" {
            tensors.push((
                format!("model.layers.{i}.self_attn.q_proj.bias"),
                vec![0.05; q],
                vec![q],
            ));
            tensors.push((
                format!("model.layers.{i}.self_attn.k_proj.bias"),
                vec![-0.02; kv],
                vec![kv],
            ));
            tensors.push((
                format!("model.layers.{i}.self_attn.v_proj.bias"),
                vec![0.03; kv],
                vec![kv],
            ));
        }
        tensors.push((
            format!("model.layers.{i}.mlp.gate_proj.weight"),
            seq(ff * hidden, 50 + i),
            vec![ff, hidden],
        ));
        tensors.push((
            format!("model.layers.{i}.mlp.up_proj.weight"),
            seq(ff * hidden, 60 + i),
            vec![ff, hidden],
        ));
        tensors.push((
            format!("model.layers.{i}.mlp.down_proj.weight"),
            seq(hidden * ff, 70 + i),
            vec![hidden, ff],
        ));
        tensors.push((
            format!("model.layers.{i}.input_layernorm.weight"),
            vec![1.0; hidden],
            vec![hidden],
        ));
        if arch == "gemma2" {
            tensors.push((
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                vec![0.1; hidden],
                vec![hidden],
            ));
            tensors.push((
                format!("model.layers.{i}.pre_feedforward_layernorm.weight"),
                vec![0.2; hidden],
                vec![hidden],
            ));
            tensors.push((
                format!("model.layers.{i}.post_feedforward_layernorm.weight"),
                vec![0.3; hidden],
                vec![hidden],
            ));
        } else {
            tensors.push((
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                vec![1.0; hidden],
                vec![hidden],
            ));
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

fn bitllm() -> Command {
    Command::new(env!("CARGO_BIN_EXE_bitllm"))
}

#[test]
fn chat_templates_auto_detect_llama_qwen_gemma() {
    let llama = ModelConfig {
        architecture: Architecture::Llama,
        ..ModelConfig::tiny_test()
    };
    let qwen = ModelConfig {
        architecture: Architecture::Qwen2,
        ..ModelConfig::tiny_test()
    };
    let gemma = ModelConfig {
        architecture: Architecture::Gemma,
        ..ModelConfig::tiny_test()
    };
    let tok = BpeTokenizer::from_vocab_and_merges(std::collections::HashMap::new(), vec![]);
    assert_eq!(
        ChatTemplateKind::Auto.resolve(&tok, &llama.architecture),
        ChatTemplateKind::Llama3
    );
    assert_eq!(
        ChatTemplateKind::Auto.resolve(&tok, &qwen.architecture),
        ChatTemplateKind::ChatMl
    );
    assert_eq!(
        ChatTemplateKind::Auto.resolve(&tok, &gemma.architecture),
        ChatTemplateKind::Gemma
    );
    let user = [bitllm_server::api::ChatMessage {
        role: "user".into(),
        content: "Hi".into(),
    }];
    assert!(format_chat(&user, ChatTemplateKind::Llama3).contains("<|start_header_id|>user"));
    assert!(format_chat(&user, ChatTemplateKind::ChatMl).contains("<|im_start|>user"));
    assert!(format_chat(&user, ChatTemplateKind::Gemma).contains("<start_of_turn>user"));
}

#[test]
fn cli_inspect_and_quantize_hf_directories() {
    for (arch, needle) in [
        ("llama", "architecture: Llama"),
        ("qwen2", "architecture: Qwen2"),
        ("gemma2", "architecture: Gemma2"),
    ] {
        let dir = temp_dir(arch);
        tiny_hf_dir(&dir, arch);
        let inspect = bitllm()
            .args(["inspect", dir.to_str().unwrap()])
            .output()
            .expect("run inspect");
        assert!(
            inspect.status.success(),
            "inspect {arch} failed: {}",
            String::from_utf8_lossy(&inspect.stderr)
        );
        let stdout = String::from_utf8_lossy(&inspect.stdout);
        assert!(
            stdout.contains("format: SafeTensors"),
            "{arch} inspect format:\n{stdout}"
        );
        assert!(stdout.contains(needle), "{arch} inspect arch:\n{stdout}");
        if arch == "llama" {
            assert!(stdout.contains("llama3"), "llama3 rope missing:\n{stdout}");
            assert!(stdout.contains("chat_template: llama3"));
        }
        if arch == "qwen2" {
            assert!(stdout.contains("qkv_bias=true"), "qwen bias:\n{stdout}");
            assert!(stdout.contains("chat_template: chatml"));
        }
        if arch == "gemma2" {
            assert!(stdout.contains("post_attn_norm=true"), "gemma2:\n{stdout}");
            assert!(stdout.contains("chat_template: gemma"));
        }

        let info = bitllm()
            .args(["info", dir.to_str().unwrap()])
            .output()
            .expect("run info");
        assert!(info.status.success(), "info {arch} failed");

        let out = dir.join("model.bittyq");
        let quant = bitllm()
            .args([
                "quantize",
                "--model",
                dir.to_str().unwrap(),
                "--quantize",
                "ternary",
                "--quant-group-size",
                "8",
                "--embed-dtype",
                "f16",
                "--output",
                out.to_str().unwrap(),
            ])
            .output()
            .expect("run quantize");
        assert!(
            quant.status.success(),
            "quantize {arch} failed: {}\n{}",
            String::from_utf8_lossy(&quant.stderr),
            String::from_utf8_lossy(&quant.stdout)
        );
        let qout = String::from_utf8_lossy(&quant.stdout);
        assert!(qout.contains("compression="), "quantize summary:\n{qout}");
        assert!(out.exists());

        let packed = bitllm()
            .args(["inspect", out.to_str().unwrap()])
            .output()
            .expect("inspect packed");
        assert!(packed.status.success());
        let pout = String::from_utf8_lossy(&packed.stdout);
        assert!(pout.contains(".bittyq v"), "packed format:\n{pout}");
        let _ = fs::remove_dir_all(&dir);
    }
}
