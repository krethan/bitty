//! Offline mock-Hub tests for `bitllm pull` / `list` and end-to-end `bench`.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn bitllm() -> Command {
    Command::new(env!("CARGO_BIN_EXE_bitllm"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bitty_pull_bench_{tag}_{:?}_{}",
        std::thread::current().id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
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

fn tiny_llama_tensors() -> Vec<(String, Vec<f32>, Vec<usize>)> {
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
        (
            "lm_head.weight".into(),
            seq(vocab * hidden, 2),
            vec![vocab, hidden],
        ),
    ];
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
        tensors.push((
            format!("model.layers.{i}.post_attention_layernorm.weight"),
            vec![1.0; hidden],
            vec![hidden],
        ));
    }
    tensors
}

fn write_tiny_config(dir: &Path) {
    let cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "tie_word_embeddings": false
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string(&cfg).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
    )
    .unwrap();
    fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
    fs::write(dir.join("generation_config.json"), "{}").unwrap();
}

fn write_tiny_hf_dir(dir: &Path) {
    write_tiny_config(dir);
    write_safetensors(&dir.join("model.safetensors"), &tiny_llama_tensors());
}

fn write_tiny_sharded_dir(dir: &Path) {
    write_tiny_config(dir);
    let tensors = tiny_llama_tensors();
    let mid = tensors.len() / 2;
    let shard_a = "model-00001-of-00002.safetensors";
    let shard_b = "model-00002-of-00002.safetensors";
    write_safetensors(&dir.join(shard_a), &tensors[..mid]);
    write_safetensors(&dir.join(shard_b), &tensors[mid..]);
    let mut weight_map = serde_json::Map::new();
    for (name, _, _) in &tensors[..mid] {
        weight_map.insert(name.clone(), serde_json::json!(shard_a));
    }
    for (name, _, _) in &tensors[mid..] {
        weight_map.insert(name.clone(), serde_json::json!(shard_b));
    }
    let index = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string(&index).unwrap(),
    )
    .unwrap();
}

fn w_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn w_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn w_str(buf: &mut Vec<u8>, s: &str) {
    w_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}
fn w_kv_string(buf: &mut Vec<u8>, key: &str, val: &str) {
    w_str(buf, key);
    w_u32(buf, 8);
    w_str(buf, val);
}
fn w_kv_u64(buf: &mut Vec<u8>, key: &str, val: u64) {
    w_str(buf, key);
    w_u32(buf, 10);
    w_u64(buf, val);
}
fn w_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    w_str(buf, key);
    w_u32(buf, 6);
    buf.extend_from_slice(&val.to_le_bytes());
}

fn write_tiny_gguf(path: &Path) {
    let hidden = 16u64;
    let kv = 8u64;
    let ff = 32u64;
    let vocab = 32u64;
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
        (
            "token_embd.weight".into(),
            vec![hidden, vocab],
            seq((hidden * vocab) as usize, 1),
        ),
        (
            "output_norm.weight".into(),
            vec![hidden],
            vec![1.0; hidden as usize],
        ),
        (
            "output.weight".into(),
            vec![hidden, vocab],
            seq((hidden * vocab) as usize, 2),
        ),
    ];
    for i in 0..2 {
        tensors.push((
            format!("blk.{i}.attn_q.weight"),
            vec![hidden, hidden],
            seq((hidden * hidden) as usize, 10 + i),
        ));
        tensors.push((
            format!("blk.{i}.attn_k.weight"),
            vec![hidden, kv],
            seq((kv * hidden) as usize, 20 + i),
        ));
        tensors.push((
            format!("blk.{i}.attn_v.weight"),
            vec![hidden, kv],
            seq((kv * hidden) as usize, 30 + i),
        ));
        tensors.push((
            format!("blk.{i}.attn_output.weight"),
            vec![hidden, hidden],
            seq((hidden * hidden) as usize, 40 + i),
        ));
        tensors.push((
            format!("blk.{i}.ffn_gate.weight"),
            vec![hidden, ff],
            seq((ff * hidden) as usize, 50 + i),
        ));
        tensors.push((
            format!("blk.{i}.ffn_down.weight"),
            vec![ff, hidden],
            seq((hidden * ff) as usize, 70 + i),
        ));
        tensors.push((
            format!("blk.{i}.ffn_up.weight"),
            vec![hidden, ff],
            seq((ff * hidden) as usize, 60 + i),
        ));
        tensors.push((
            format!("blk.{i}.attn_norm.weight"),
            vec![hidden],
            vec![1.0; hidden as usize],
        ));
        tensors.push((
            format!("blk.{i}.ffn_norm.weight"),
            vec![hidden],
            vec![1.0; hidden as usize],
        ));
    }

    let mut buf = Vec::new();
    w_u32(&mut buf, 0x4655_4747);
    w_u32(&mut buf, 3);
    w_u64(&mut buf, tensors.len() as u64);
    w_u64(&mut buf, 8);
    w_kv_string(&mut buf, "general.architecture", "llama");
    w_kv_u64(&mut buf, "general.alignment", 32);
    w_kv_u64(&mut buf, "llama.block_count", 2);
    w_kv_u64(&mut buf, "llama.embedding_length", hidden);
    w_kv_u64(&mut buf, "llama.attention.head_count", 4);
    w_kv_u64(&mut buf, "llama.attention.head_count_kv", 2);
    w_kv_u64(&mut buf, "llama.feed_forward_length", ff);
    w_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);

    let mut data_offset = 0u64;
    for (name, dims, data) in &tensors {
        w_str(&mut buf, name);
        w_u32(&mut buf, dims.len() as u32);
        for &d in dims {
            w_u64(&mut buf, d);
        }
        w_u32(&mut buf, 0);
        w_u64(&mut buf, data_offset);
        data_offset += (data.len() * 4) as u64;
    }
    let header_end = buf.len() as u64;
    let data_start = (header_end + 31) & !31;
    buf.extend(std::iter::repeat_n(0u8, (data_start - header_end) as usize));
    for (_name, _dims, data) in &tensors {
        for &val in data {
            buf.extend_from_slice(&val.to_le_bytes());
        }
    }
    fs::write(path, buf).unwrap();
}

struct MockHub {
    addr: String,
    gets: Arc<AtomicUsize>,
    last_auth: Arc<Mutex<Option<String>>>,
    _thread: thread::JoinHandle<()>,
}

impl MockHub {
    fn endpoint(&self) -> String {
        format!("http://{}", self.addr)
    }
}

fn start_mock(repo: &str, files: HashMap<String, Vec<u8>>, token: Option<String>) -> MockHub {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let gets = Arc::new(AtomicUsize::new(0));
    let last_auth = Arc::new(Mutex::new(None));
    let gets_t = Arc::clone(&gets);
    let auth_t = Arc::clone(&last_auth);
    let repo = repo.to_string();
    let handle = thread::spawn(move || {
        listener.set_nonblocking(false).unwrap();
        loop {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut buf = vec![0u8; 16 * 1024];
            let n = match stream.read(&mut buf) {
                Ok(0) | Err(_) => continue,
                Ok(n) => n,
            };
            let req = String::from_utf8_lossy(&buf[..n]);
            let mut lines = req.lines();
            let start = lines.next().unwrap_or("");
            let mut parts = start.split_whitespace();
            let method = parts.next().unwrap_or("GET");
            let path = parts.next().unwrap_or("/");
            let mut range = None;
            let mut auth = None;
            for line in lines {
                if line.is_empty() {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("range:") {
                    range = Some(v.trim().to_string());
                }
                if lower.starts_with("authorization:") {
                    auth = Some(line.split_once(':').unwrap().1.trim().to_string());
                }
            }
            *auth_t.lock().unwrap() = auth.clone();
            if let Some(expected) = token.as_deref() {
                let want = format!("Bearer {expected}");
                if auth.as_deref() != Some(want.as_str()) {
                    let body = b"unauthorized";
                    let resp = format!(
                        "HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                    continue;
                }
            }

            let decoded = url_decode(path);
            let api = format!("/api/models/{repo}/revision/");
            if decoded.starts_with(&api) {
                let siblings: Vec<_> = files
                    .keys()
                    .map(|name| {
                        serde_json::json!({
                            "rfilename": name,
                            "size": files.get(name).map(|b| b.len()).unwrap_or(0)
                        })
                    })
                    .collect();
                let body = serde_json::json!({ "siblings": siblings }).to_string();
                write_http(&mut stream, 200, "application/json", body.as_bytes(), None);
                continue;
            }

            let prefix = format!("/{repo}/resolve/");
            if let Some(rest) = decoded.strip_prefix(&prefix) {
                let filename = rest.split_once('/').map(|(_, f)| f).unwrap_or("");
                if let Some(bytes) = files.get(filename) {
                    if method.eq_ignore_ascii_case("GET") {
                        gets_t.fetch_add(1, Ordering::SeqCst);
                    }
                    if method.eq_ignore_ascii_case("HEAD") {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            bytes.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    if let Some(range) = range {
                        if let Some(start) = parse_range_start(&range) {
                            if start >= bytes.len() {
                                write_http(&mut stream, 416, "text/plain", b"", None);
                                continue;
                            }
                            let slice = &bytes[start..];
                            let cr = format!("bytes {start}-{}/{}", bytes.len() - 1, bytes.len());
                            write_http(
                                &mut stream,
                                206,
                                "application/octet-stream",
                                slice,
                                Some(&cr),
                            );
                            continue;
                        }
                    }
                    write_http(&mut stream, 200, "application/octet-stream", bytes, None);
                    continue;
                }
            }
            write_http(&mut stream, 404, "text/plain", b"not found", None);
        }
    });
    // Give the listener thread a moment to enter accept().
    thread::sleep(Duration::from_millis(20));
    MockHub {
        addr,
        gets,
        last_auth,
        _thread: handle,
    }
}

fn write_http(
    stream: &mut std::net::TcpStream,
    status: u16,
    ctype: &str,
    body: &[u8],
    content_range: Option<&str>,
) {
    let reason = match status {
        200 => "OK",
        206 => "Partial Content",
        401 => "Unauthorized",
        404 => "Not Found",
        416 => "Range Not Satisfiable",
        _ => "Error",
    };
    let mut header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n",
        body.len()
    );
    if let Some(cr) = content_range {
        header.push_str(&format!("Content-Range: {cr}\r\n"));
    }
    header.push_str("\r\n");
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
}

fn parse_range_start(range: &str) -> Option<usize> {
    let range = range.trim();
    let spec = range.strip_prefix("bytes=")?;
    let start = spec.split('-').next()?;
    start.parse().ok()
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = &s[i + 1..i + 3];
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn files_from_dir(dir: &Path) -> HashMap<String, Vec<u8>> {
    let mut files = HashMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_file() {
            files.insert(
                entry.file_name().to_string_lossy().into_owned(),
                fs::read(entry.path()).unwrap(),
            );
        }
    }
    files
}

#[test]
fn pull_single_safetensors_from_mock_hub() {
    let src = temp_dir("st_src");
    write_tiny_hf_dir(&src);
    let hub = start_mock("acme/tiny-st", files_from_dir(&src), None);
    let out = temp_dir("st_out");
    let result = bitllm()
        .args([
            "pull",
            "acme/tiny-st",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "pull failed: {}\n{}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    assert!(out.join("model.safetensors").exists());
    assert!(out.join("config.json").exists());
    assert!(out.join("tokenizer.json").exists());
    let inspect = bitllm()
        .args(["inspect", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        inspect.status.success(),
        "inspect pulled dir: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn pull_sharded_safetensors_from_mock_hub() {
    let src = temp_dir("shard_src");
    write_tiny_sharded_dir(&src);
    let hub = start_mock("acme/tiny-shard", files_from_dir(&src), None);
    let out = temp_dir("shard_out");
    let result = bitllm()
        .args([
            "pull",
            "acme/tiny-shard",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "sharded pull failed: {}\n{}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    assert!(out.join("model.safetensors.index.json").exists());
    assert!(out.join("model-00001-of-00002.safetensors").exists());
    assert!(out.join("model-00002-of-00002.safetensors").exists());
    let inspect = bitllm()
        .args(["inspect", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect.status.success());
    let stdout = String::from_utf8_lossy(&inspect.stdout);
    assert!(
        stdout.contains("sharded SafeTensors"),
        "inspect format:\n{stdout}"
    );
    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn pull_gguf_requires_or_accepts_file_flag() {
    let src = temp_dir("gguf_src");
    write_tiny_gguf(&src.join("tiny.gguf"));
    fs::write(src.join("config.json"), "{}").unwrap();
    let hub = start_mock("acme/tiny-gguf", files_from_dir(&src), None);
    let out = temp_dir("gguf_out");
    let result = bitllm()
        .args([
            "pull",
            "acme/tiny-gguf",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
            "--file",
            "tiny.gguf",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "gguf pull failed: {}\n{}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    assert!(out.join("tiny.gguf").exists());
    let inspect = bitllm()
        .args(["inspect", out.join("tiny.gguf").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        inspect.status.success(),
        "inspect gguf: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn pull_sends_hf_token_bearer() {
    let src = temp_dir("tok_src");
    write_tiny_hf_dir(&src);
    let hub = start_mock(
        "acme/gated",
        files_from_dir(&src),
        Some("secret-token".into()),
    );
    let out = temp_dir("tok_out");
    let denied = bitllm()
        .args([
            "pull",
            "acme/gated",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!denied.status.success(), "expected gated pull to fail");

    let ok = bitllm()
        .env("HF_TOKEN", "secret-token")
        .args([
            "pull",
            "acme/gated",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "token pull failed: {}\n{}",
        String::from_utf8_lossy(&ok.stderr),
        String::from_utf8_lossy(&ok.stdout)
    );
    let auth = hub.last_auth.lock().unwrap().clone();
    assert_eq!(auth.as_deref(), Some("Bearer secret-token"));
    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn pull_cache_hit_and_range_resume() {
    let src = temp_dir("resume_src");
    write_tiny_hf_dir(&src);
    let files = files_from_dir(&src);
    let weights = files.get("model.safetensors").unwrap().clone();
    let hub = start_mock("acme/resume", files, None);
    let out = temp_dir("resume_out");

    let first = bitllm()
        .args([
            "pull",
            "acme/resume",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let gets_after_first = hub.gets.load(Ordering::SeqCst);
    assert!(gets_after_first > 0);

    let second = bitllm()
        .args([
            "pull",
            "acme/resume",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(second.status.success());
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(
        stderr.contains("cache hit"),
        "expected cache hit on second pull:\n{stderr}"
    );
    assert_eq!(
        hub.gets.load(Ordering::SeqCst),
        gets_after_first,
        "cache hit should not re-GET weight files"
    );

    // Resume: keep a prefix of the weights in a .part file.
    fs::remove_file(out.join("model.safetensors")).unwrap();
    let part = out.join("model.safetensors.part");
    let prefix = weights.len() / 2;
    fs::write(&part, &weights[..prefix]).unwrap();
    let resumed = bitllm()
        .args([
            "pull",
            "acme/resume",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        resumed.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let got = fs::read(out.join("model.safetensors")).unwrap();
    assert_eq!(got, weights);
    assert!(!part.exists());
    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn pull_quantize_ternary_writes_bittyq() {
    let src = temp_dir("q_src");
    write_tiny_hf_dir(&src);
    let hub = start_mock("acme/quant", files_from_dir(&src), None);
    let out = temp_dir("q_out");
    let bittyq = out.join("model.bittyq");
    let result = bitllm()
        .args([
            "pull",
            "acme/quant",
            "--endpoint",
            &hub.endpoint(),
            "--output",
            out.to_str().unwrap(),
            "--quantize",
            "ternary",
            "--quant-group-size",
            "8",
            "--embed-dtype",
            "q8",
            "--bittyq-output",
            bittyq.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "pull --quantize failed: {}\n{}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    assert!(bittyq.exists());
    let inspect = bitllm()
        .args(["inspect", bittyq.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect.status.success());
    let stdout = String::from_utf8_lossy(&inspect.stdout);
    assert!(stdout.contains(".bittyq v"), "{stdout}");
    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&out);
}

fn assert_bench_table(stdout: &str) {
    assert!(stdout.contains("bitllm bench"), "{stdout}");
    assert!(stdout.contains("prefill:"), "{stdout}");
    assert!(stdout.contains("decode:"), "{stdout}");
    assert!(stdout.contains("tok/s"), "{stdout}");
}

fn assert_bench_json(stdout: &str) {
    let v: serde_json::Value = serde_json::from_str(stdout).expect("bench --json");
    assert!(v["prefill_tok_s"].as_f64().unwrap() > 0.0, "{v}");
    assert!(v["decode_tok_s"].as_f64().unwrap() > 0.0, "{v}");
    assert!(v["ttft_ms"].as_f64().unwrap() > 0.0, "{v}");
    assert!(v["itl_ms"].as_f64().unwrap() > 0.0, "{v}");
    assert!(v["load_ms"].as_f64().unwrap() >= 0.0, "{v}");
    assert!(v["model"]["architecture"].as_str().is_some(), "{v}");
    assert!(v["model"]["simd_backend"].as_str().is_some(), "{v}");
    assert!(v["batched"].as_array().unwrap().len() >= 2, "{v}");
    for row in v["batched"].as_array().unwrap() {
        assert!(row["tok_s"].as_f64().unwrap() > 0.0, "{v}");
    }
}

#[test]
fn bench_safetensors_table_and_json() {
    let dir = temp_dir("bench_st");
    write_tiny_hf_dir(&dir);
    let table = bitllm()
        .args([
            "bench",
            "--model",
            dir.to_str().unwrap(),
            "--prompt-len",
            "8",
            "--decode-len",
            "4",
            "--batch-sizes",
            "1,2",
            "--warmup",
            "0",
            "--iters",
            "1",
            "--prefix-len",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        table.status.success(),
        "bench table failed: {}\n{}",
        String::from_utf8_lossy(&table.stderr),
        String::from_utf8_lossy(&table.stdout)
    );
    let stdout = String::from_utf8_lossy(&table.stdout);
    assert_bench_table(&stdout);
    assert!(stdout.contains("prefix-cache:"), "{stdout}");

    let json = bitllm()
        .args([
            "bench",
            "--model",
            dir.to_str().unwrap(),
            "--prompt-len",
            "8",
            "--decode-len",
            "4",
            "--batch-sizes",
            "1,2",
            "--warmup",
            "0",
            "--iters",
            "1",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        json.status.success(),
        "bench json failed: {}",
        String::from_utf8_lossy(&json.stderr)
    );
    assert_bench_json(&String::from_utf8_lossy(&json.stdout));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bench_bittyq_table_and_json() {
    let dir = temp_dir("bench_q");
    write_tiny_hf_dir(&dir);
    let bittyq = dir.join("model.bittyq");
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
            bittyq.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        quant.status.success(),
        "quantize: {}",
        String::from_utf8_lossy(&quant.stderr)
    );

    let table = bitllm()
        .args([
            "bench",
            "--model",
            bittyq.to_str().unwrap(),
            "--prompt-len",
            "8",
            "--decode-len",
            "4",
            "--batch-sizes",
            "1,2",
            "--warmup",
            "0",
            "--iters",
            "1",
            "--markdown",
        ])
        .output()
        .unwrap();
    assert!(
        table.status.success(),
        "bench bittyq: {}\n{}",
        String::from_utf8_lossy(&table.stderr),
        String::from_utf8_lossy(&table.stdout)
    );
    let stdout = String::from_utf8_lossy(&table.stdout);
    assert!(stdout.contains("| prefill |"), "{stdout}");
    assert!(
        stdout.contains(".bittyq v") || stdout.contains("quantization"),
        "{stdout}"
    );

    let json = bitllm()
        .args([
            "bench",
            "--model",
            bittyq.to_str().unwrap(),
            "--prompt-len",
            "8",
            "--decode-len",
            "4",
            "--warmup",
            "0",
            "--iters",
            "1",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(json.status.success());
    assert_bench_json(&String::from_utf8_lossy(&json.stdout));
    let parsed: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&json.stdout)).unwrap();
    assert!(
        parsed["model"]["format"]
            .as_str()
            .unwrap()
            .contains(".bittyq"),
        "{parsed}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn list_shows_cached_repo() {
    let cache = temp_dir("list_cache");
    let repo = cache.join("acme--listed");
    fs::create_dir_all(&repo).unwrap();
    write_tiny_hf_dir(&repo);
    let listed = bitllm()
        .env("BITTY_CACHE_DIR", cache.to_str().unwrap())
        .args(["list"])
        .output()
        .unwrap();
    assert!(listed.status.success());
    let stdout = String::from_utf8_lossy(&listed.stdout);
    assert!(stdout.contains("acme/listed"), "{stdout}");
    let models = bitllm()
        .env("BITTY_CACHE_DIR", cache.to_str().unwrap())
        .args(["models"])
        .output()
        .unwrap();
    assert!(models.status.success());
    let _ = fs::remove_dir_all(&cache);
}
