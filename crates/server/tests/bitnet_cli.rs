//! `bitllm inspect` / `convert` on a tiny packed HuggingFace BitNet checkpoint.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bitty_bitnet_cli_{tag}_{:?}",
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn hf_pack_ternary(ternary: &[i8], out_features: usize, cols: usize) -> Vec<u8> {
    let packed_rows = out_features / 4;
    let mut packed = vec![0u8; packed_rows * cols];
    for r in 0..packed_rows {
        for c in 0..cols {
            let mut byte = 0u8;
            for i in 0..4 {
                let out_row = r + i * packed_rows;
                let code = match ternary[out_row * cols + c] {
                    -1 => 0u8,
                    0 => 1,
                    _ => 2,
                };
                byte |= code << (2 * i);
            }
            packed[r * cols + c] = byte;
        }
    }
    packed
}

fn write_tiny_hf_bitnet(dir: &Path) {
    let hidden = 8usize;
    let ff = 16usize;
    let vocab = 16usize;
    let mut header_map = serde_json::Map::new();
    let mut data = Vec::new();
    let mut push = |name: String, dtype: &str, bytes: Vec<u8>, shape: Vec<usize>| {
        let offset = data.len();
        header_map.insert(
            name,
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()]
            }),
        );
        data.extend_from_slice(&bytes);
    };

    let embed: Vec<f32> = (0..vocab * hidden).map(|i| (i as f32) * 0.01).collect();
    push(
        "model.embed_tokens.weight".into(),
        "F32",
        f32_bytes(&embed),
        vec![vocab, hidden],
    );
    push(
        "model.norm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; hidden]),
        vec![hidden],
    );
    let projections = [
        ("self_attn.q_proj", hidden, hidden),
        ("self_attn.k_proj", hidden, hidden),
        ("self_attn.v_proj", hidden, hidden),
        ("self_attn.o_proj", hidden, hidden),
        ("mlp.gate_proj", ff, hidden),
        ("mlp.up_proj", ff, hidden),
        ("mlp.down_proj", hidden, ff),
    ];
    for (i, (name, out, inn)) in projections.iter().enumerate() {
        let ternary: Vec<i8> = (0..out * inn)
            .map(|j| match (j + i) % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        push(
            format!("model.layers.0.{name}.weight"),
            "U8",
            hf_pack_ternary(&ternary, *out, *inn),
            vec![out / 4, *inn],
        );
        push(
            format!("model.layers.0.{name}.weight_scale"),
            "F32",
            f32_bytes(&[1.21875]),
            vec![1],
        );
    }
    push(
        "model.layers.0.input_layernorm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; hidden]),
        vec![hidden],
    );
    push(
        "model.layers.0.post_attention_layernorm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; hidden]),
        vec![hidden],
    );
    push(
        "model.layers.0.self_attn.attn_sub_norm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; hidden]),
        vec![hidden],
    );
    push(
        "model.layers.0.mlp.ffn_sub_norm.weight".into(),
        "F32",
        f32_bytes(&vec![1.0; ff]),
        vec![ff],
    );

    let header = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(&header);
    file.extend_from_slice(&data);
    fs::write(dir.join("model.safetensors"), file).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "architectures": ["BitNetForCausalLM"],
            "model_type": "bitnet",
            "hidden_act": "relu2",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 32,
            "rope_theta": 500000.0,
            "tie_word_embeddings": true,
            "vocab_size": 16
        }"#,
    )
    .unwrap();
}

fn bitllm() -> Command {
    Command::new(env!("CARGO_BIN_EXE_bitllm"))
}

#[test]
fn inspect_and_convert_tiny_hf_bitnet() {
    let dir = temp_dir("inspect");
    write_tiny_hf_bitnet(&dir);

    let inspect = bitllm()
        .args(["inspect", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        inspect.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let stdout = String::from_utf8_lossy(&inspect.stdout);
    assert!(stdout.contains("architecture: BitNet"), "{stdout}");
    assert!(stdout.contains("sub_ln=true"), "{stdout}");
    assert!(stdout.contains("Relu2Gated"), "{stdout}");
    assert!(stdout.contains("native_ternary=true"), "{stdout}");
    assert!(stdout.contains("chat_template: bitnet"), "{stdout}");

    let out = dir.join("model.bittyq");
    let convert = bitllm()
        .args([
            "convert",
            "--model",
            dir.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        convert.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&convert.stderr)
    );
    assert!(out.exists());

    let inspect_packed = bitllm()
        .args(["info", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect_packed.status.success());
    let packed_out = String::from_utf8_lossy(&inspect_packed.stdout);
    assert!(packed_out.contains("architecture: BitNet"), "{packed_out}");
    assert!(packed_out.contains(".bittyq v3"), "{packed_out}");
}
