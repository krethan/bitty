//! HuggingFace Hub download, local model cache, and cache listing.
//!
//! `bitllm pull` talks to `{endpoint}/api/models/{repo}/revision/{rev}` for the
//! file list, then downloads weights and tokenizer files through
//! `{endpoint}/{repo}/resolve/{rev}/{file}`. Files land in
//! `$BITTY_CACHE_DIR` / `$XDG_CACHE_HOME/bitty/models` / `~/.cache/bitty/models`.

use anyhow::{bail, Context};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const USER_AGENT: &str = concat!("bitllm/", env!("CARGO_PKG_VERSION"));
const TOKENIZER_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
];

/// Options for [`pull_model`].
#[derive(Debug, Clone)]
pub struct PullOptions {
    pub repo_id: String,
    pub revision: String,
    pub token: Option<String>,
    pub endpoint: String,
    pub output: Option<PathBuf>,
    pub file: Option<String>,
    pub force: bool,
}

/// Result of a successful pull.
#[derive(Debug, Clone)]
pub struct PullResult {
    pub repo_id: String,
    pub revision: String,
    pub cache_dir: PathBuf,
    pub files: Vec<PathBuf>,
    pub weights: PathBuf,
}

/// One locally cached checkpoint directory.
#[derive(Debug, Clone)]
pub struct CachedModel {
    pub id: String,
    pub path: PathBuf,
    pub format: String,
    pub bytes: u64,
}

#[derive(Debug, Deserialize)]
struct RevisionInfo {
    #[serde(default)]
    siblings: Vec<Sibling>,
}

#[derive(Debug, Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
}

/// `$BITTY_CACHE_DIR`, else `$XDG_CACHE_HOME/bitty/models`, else `~/.cache/bitty/models`.
pub fn default_cache_root() -> PathBuf {
    if let Ok(dir) = std::env::var("BITTY_CACHE_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("bitty").join("models");
        }
    }
    home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("bitty")
        .join("models")
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// `org/repo` → `org--repo`. Nested slashes become `--` as well.
pub fn cache_key(repo_id: &str) -> String {
    repo_id.trim_matches('/').replace('/', "--")
}

/// Default cache directory for a Hub repo id.
pub fn cache_dir_for_repo(repo_id: &str) -> PathBuf {
    default_cache_root().join(cache_key(repo_id))
}

/// Resolve a CLI model argument to a local path.
///
/// Existing files and directories win. Otherwise `org/repo` (or `org--repo`)
/// is looked up in the local cache. Returns the original string when nothing
/// matches so callers keep their existing error messages.
pub fn resolve_model_arg(model: &str) -> String {
    let path = Path::new(model);
    if path.exists() {
        return model.to_string();
    }
    if let Some(cached) = lookup_cached(model) {
        return cached.display().to_string();
    }
    model.to_string()
}

/// Find a cached checkpoint for `org/repo` or `org--repo`.
pub fn lookup_cached(model: &str) -> Option<PathBuf> {
    let key = if model.contains('/') {
        cache_key(model)
    } else if model.contains("--") {
        model.trim_matches('/').to_string()
    } else {
        return None;
    };
    let dir = default_cache_root().join(key);
    dir.is_dir().then_some(dir)
}

/// HuggingFace token from `--token` or `HF_TOKEN`.
pub fn resolve_token(flag: Option<&str>) -> Option<String> {
    flag.map(|s| s.to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("HF_TOKEN")
                .ok()
                .filter(|s| !s.is_empty())
                .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
                .filter(|s| !s.is_empty())
        })
}

/// Hub endpoint from `--endpoint` or `HF_ENDPOINT` (default huggingface.co).
pub fn resolve_endpoint(flag: Option<&str>) -> String {
    flag.map(|s| s.trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("HF_ENDPOINT")
                .ok()
                .map(|s| s.trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

/// Download a Hub repo into the local cache (or `--output`).
pub fn pull_model(opts: &PullOptions) -> anyhow::Result<PullResult> {
    anyhow::ensure!(
        !opts.repo_id.trim().is_empty(),
        "repo id must be non-empty (example: HuggingFaceTB/SmolLM2-135M-Instruct)"
    );
    let dest = opts
        .output
        .clone()
        .unwrap_or_else(|| cache_dir_for_repo(&opts.repo_id));
    fs::create_dir_all(&dest).with_context(|| format!("create cache dir {}", dest.display()))?;

    let client = http_client()?;
    let siblings = fetch_revision(&client, opts)?;
    let names: Vec<String> = siblings.iter().map(|s| s.rfilename.clone()).collect();
    let selected = select_files(&names, opts.file.as_deref())?;

    let mut downloaded = Vec::new();
    let mut pending = selected;
    let mut seen = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let remote_size = siblings
            .iter()
            .find(|s| s.rfilename == name)
            .and_then(|s| s.size);
        let path = dest.join(&name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        download_file(&client, opts, &name, &path, remote_size, opts.force)?;
        if name.ends_with("safetensors.index.json") {
            for shard in shards_from_index(&path)? {
                if !seen.contains(&shard) {
                    pending.push(shard);
                }
            }
        }
        downloaded.push(path);
    }

    let weights = resolve_weights_path(&dest, opts.file.as_deref())?;
    Ok(PullResult {
        repo_id: opts.repo_id.clone(),
        revision: opts.revision.clone(),
        cache_dir: dest,
        files: downloaded,
        weights,
    })
}

/// List cached model directories under the default cache root.
pub fn list_cached_models() -> anyhow::Result<Vec<CachedModel>> {
    list_cached_models_in(&default_cache_root())
}

pub fn list_cached_models_in(root: &Path) -> anyhow::Result<Vec<CachedModel>> {
    let mut out = Vec::new();
    if !root.exists() {
        return Ok(out);
    }
    for entry in fs::read_dir(root).with_context(|| format!("read {}", root.display()))? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let key = entry.file_name().to_string_lossy().into_owned();
        let id = key.replacen("--", "/", 1);
        out.push(CachedModel {
            id,
            format: detect_cache_format(&path),
            bytes: dir_size(&path).unwrap_or(0),
            path,
        });
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

fn detect_cache_format(dir: &Path) -> String {
    if dir.join("model.bittyq").exists() {
        return ".bittyq".into();
    }
    if dir.join("model.safetensors.index.json").exists() {
        return "sharded SafeTensors".into();
    }
    if dir.join("model.safetensors").exists() {
        return "SafeTensors".into();
    }
    if first_ext(dir, "bittyq").is_some() {
        return ".bittyq".into();
    }
    if first_ext(dir, "gguf").is_some() {
        return "GGUF".into();
    }
    if first_ext(dir, "safetensors").is_some() {
        return "SafeTensors".into();
    }
    "unknown".into()
}

fn first_ext(dir: &Path, ext: &str) -> Option<PathBuf> {
    let mut matches: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some(ext))
        .collect();
    matches.sort();
    matches.into_iter().next()
}

fn dir_size(dir: &Path) -> io::Result<u64> {
    let mut total = 0u64;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_file() {
            total += meta.len();
        } else if meta.is_dir() {
            total += dir_size(&entry.path())?;
        }
    }
    Ok(total)
}

fn http_client() -> anyhow::Result<ureq::Agent> {
    Ok(ureq::AgentBuilder::new()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(60 * 30))
        .redirects(10)
        .build())
}

fn apply_auth(req: ureq::Request, token: Option<&str>) -> ureq::Request {
    match token {
        Some(t) if !t.is_empty() => req.set("Authorization", &format!("Bearer {t}")),
        _ => req,
    }
}

fn send(req: ureq::Request) -> anyhow::Result<ureq::Response> {
    match req.call() {
        Ok(resp) => Ok(resp),
        Err(ureq::Error::Status(_, resp)) => Ok(resp),
        Err(err) => Err(err.into()),
    }
}

fn fetch_revision(client: &ureq::Agent, opts: &PullOptions) -> anyhow::Result<Vec<Sibling>> {
    let url = format!(
        "{}/api/models/{}/revision/{}",
        opts.endpoint.trim_end_matches('/'),
        encode_repo_id(&opts.repo_id),
        encode_segment(&opts.revision)
    );
    let resp = send(apply_auth(client.get(&url), opts.token.as_deref()))
        .with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    if status == 401 || status == 403 {
        bail!(
            "HuggingFace returned {status} for {}. Pass --token or set HF_TOKEN for gated/private repos.",
            opts.repo_id
        );
    }
    if !(200..300).contains(&status) {
        let body = resp.into_string().unwrap_or_default();
        bail!(
            "failed to list {}@{}: HTTP {status} {body}",
            opts.repo_id,
            opts.revision
        );
    }
    let body = resp.into_string().context("read Hub revision body")?;
    let info: RevisionInfo = serde_json::from_str(&body).context("parse Hub revision JSON")?;
    anyhow::ensure!(
        !info.siblings.is_empty(),
        "Hub revision {}@{} listed no files",
        opts.repo_id,
        opts.revision
    );
    Ok(info.siblings)
}

fn select_files(names: &[String], requested: Option<&str>) -> anyhow::Result<Vec<String>> {
    let set: BTreeSet<&str> = names.iter().map(|s| s.as_str()).collect();
    let mut selected = Vec::new();
    for name in TOKENIZER_FILES {
        if set.contains(name) {
            selected.push((*name).to_string());
        }
    }

    if let Some(file) = requested {
        anyhow::ensure!(
            set.contains(file),
            "requested --file {file} is not in the repo"
        );
        selected.push(file.to_string());
        return Ok(selected);
    }

    if set.contains("model.safetensors") {
        selected.push("model.safetensors".into());
        return Ok(selected);
    }
    if set.contains("model.safetensors.index.json") {
        selected.push("model.safetensors.index.json".into());
        let index_shards = shard_names_from_listing(names);
        anyhow::ensure!(
            !index_shards.is_empty(),
            "repo has model.safetensors.index.json but no shard .safetensors files in the listing"
        );
        selected.extend(index_shards);
        return Ok(selected);
    }

    let ggufs: Vec<String> = names
        .iter()
        .filter(|n| n.ends_with(".gguf") && !n.contains('/'))
        .cloned()
        .collect();
    if ggufs.len() == 1 {
        selected.push(ggufs[0].clone());
        return Ok(selected);
    }
    if ggufs.len() > 1 {
        bail!(
            "repo has {} GGUF files; pass --file <name.gguf> (available: {})",
            ggufs.len(),
            ggufs.join(", ")
        );
    }

    let sts: Vec<String> = names
        .iter()
        .filter(|n| n.ends_with(".safetensors") && !n.contains('/'))
        .cloned()
        .collect();
    if sts.len() == 1 {
        selected.push(sts[0].clone());
        return Ok(selected);
    }

    bail!(
        "could not auto-select weights; pass --file. Repo files: {}",
        names.join(", ")
    );
}

fn shards_from_index(index_path: &Path) -> anyhow::Result<Vec<String>> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: std::collections::HashMap<String, String>,
    }
    let json =
        fs::read_to_string(index_path).with_context(|| format!("read {}", index_path.display()))?;
    let index: Index = serde_json::from_str(&json).context("parse safetensors index")?;
    let mut shards: Vec<String> = index.weight_map.into_values().collect();
    shards.sort();
    shards.dedup();
    anyhow::ensure!(
        !shards.is_empty(),
        "{} has an empty weight_map",
        index_path.display()
    );
    Ok(shards)
}

fn shard_names_from_listing(names: &[String]) -> Vec<String> {
    let mut shards: Vec<String> = names
        .iter()
        .filter(|n| {
            n.ends_with(".safetensors")
                && *n != "model.safetensors"
                && (n.starts_with("model-") || n.contains("of-") || n.contains('/'))
        })
        .cloned()
        .collect();
    if shards.is_empty() {
        shards = names
            .iter()
            .filter(|n| n.ends_with(".safetensors") && *n != "model.safetensors")
            .cloned()
            .collect();
    }
    shards.sort();
    shards
}

fn resolve_weights_path(dir: &Path, requested: Option<&str>) -> anyhow::Result<PathBuf> {
    if let Some(file) = requested {
        let p = dir.join(file);
        anyhow::ensure!(p.exists(), "downloaded --file missing: {}", p.display());
        return Ok(p);
    }
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(single);
    }
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        return Ok(dir.to_path_buf());
    }
    if let Some(gguf) = first_ext(dir, "gguf") {
        return Ok(gguf);
    }
    if let Some(st) = first_ext(dir, "safetensors") {
        return Ok(st);
    }
    bail!("pull finished but no weights found in {}", dir.display())
}

fn download_file(
    client: &ureq::Agent,
    opts: &PullOptions,
    filename: &str,
    dest: &Path,
    listed_size: Option<u64>,
    force: bool,
) -> anyhow::Result<()> {
    let url = format!(
        "{}/{}/resolve/{}/{}",
        opts.endpoint.trim_end_matches('/'),
        encode_repo_id(&opts.repo_id),
        encode_segment(&opts.revision),
        encode_path(filename)
    );

    let remote_size = listed_size.or_else(|| head_size(client, opts, &url).ok().flatten());

    if !force && dest.exists() {
        let local = dest.metadata()?.len();
        if remote_size.map(|s| s == local).unwrap_or(true) {
            eprintln!("cache hit  {filename} ({local} bytes)");
            return Ok(());
        }
    }

    let part = part_path(dest);
    let mut existing = if !force && part.exists() {
        part.metadata()?.len()
    } else {
        if part.exists() {
            fs::remove_file(&part)?;
        }
        0
    };

    if let Some(total) = remote_size {
        if existing > total {
            fs::remove_file(&part).ok();
            existing = 0;
        } else if existing == total && total > 0 {
            fs::rename(&part, dest)?;
            eprintln!("resumed    {filename} ({total} bytes)");
            return Ok(());
        }
    }

    let mut req = apply_auth(client.get(&url), opts.token.as_deref());
    if existing > 0 {
        req = req.set("Range", &format!("bytes={existing}-"));
    }
    let mut resp = send(req).with_context(|| format!("GET {url}"))?;
    let mut status = resp.status();
    if status == 401 || status == 403 {
        bail!(
            "HuggingFace returned {status} downloading {filename}. Pass --token or set HF_TOKEN."
        );
    }

    let mut append = false;
    if existing > 0 && status == 206 {
        append = true;
    } else if existing > 0 && (200..300).contains(&status) {
        // Server ignored Range; restart.
        existing = 0;
    } else if status == 416 {
        // Range not satisfiable: treat existing part as complete if sizes match.
        if remote_size == Some(existing) {
            fs::rename(&part, dest)?;
            return Ok(());
        }
        existing = 0;
        resp = send(apply_auth(client.get(&url), opts.token.as_deref()))
            .with_context(|| format!("GET {url}"))?;
        status = resp.status();
        anyhow::ensure!(
            (200..300).contains(&status),
            "download {filename} failed: HTTP {status}"
        );
    } else if !(200..300).contains(&status) {
        bail!("download {filename} failed: HTTP {status}");
    }

    let total = remote_size.or_else(|| {
        resp.header("Content-Length")
            .and_then(|s| s.parse::<u64>().ok())
            .map(|n| if append { n + existing } else { n })
    });

    let mut file = if append {
        OpenOptions::new().create(true).append(true).open(&part)?
    } else {
        File::create(&part)?
    };

    let mut reader = resp.into_reader();
    let mut downloaded = existing;
    let mut buf = [0u8; 64 * 1024];
    let tty = io::stderr().is_terminal();
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        print_progress(filename, downloaded, total, tty);
    }
    file.flush()?;
    drop(file);
    if tty {
        eprintln!();
    }

    if let Some(total) = total {
        anyhow::ensure!(
            downloaded == total,
            "download {filename} truncated: got {downloaded} of {total} bytes"
        );
    }
    fs::rename(&part, dest)
        .with_context(|| format!("rename {} -> {}", part.display(), dest.display()))?;
    if !tty {
        eprintln!("downloaded {filename} ({downloaded} bytes)");
    }
    Ok(())
}

fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_os_string();
    p.push(".part");
    PathBuf::from(p)
}

fn head_size(client: &ureq::Agent, opts: &PullOptions, url: &str) -> anyhow::Result<Option<u64>> {
    let resp = send(apply_auth(client.head(url), opts.token.as_deref()))?;
    if !(200..300).contains(&resp.status()) {
        return Ok(None);
    }
    Ok(resp
        .header("Content-Length")
        .and_then(|s| s.parse::<u64>().ok()))
}

fn print_progress(name: &str, downloaded: u64, total: Option<u64>, tty: bool) {
    if !tty {
        return;
    }
    match total {
        Some(total) if total > 0 => {
            let pct = (downloaded as f64 / total as f64) * 100.0;
            eprint!(
                "\r{name}: {} / {} ({pct:5.1}%)",
                fmt_bytes(downloaded),
                fmt_bytes(total)
            );
        }
        _ => eprint!("\r{name}: {}", fmt_bytes(downloaded)),
    }
    let _ = io::stderr().flush();
}

fn fmt_bytes(n: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    if n >= 1024 * 1024 {
        format!("{:.2} MiB", n as f64 / MIB)
    } else if n >= 1024 {
        format!("{:.1} KiB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

fn encode_repo_id(repo: &str) -> String {
    repo.split('/')
        .map(encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn encode_path(path: &str) -> String {
    path.split('/')
        .map(encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn encode_segment(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Locate `tokenizer.json` next to a model file or inside a model directory.
pub fn find_tokenizer(model: &str) -> Option<PathBuf> {
    let resolved = resolve_model_arg(model);
    let path = Path::new(&resolved);
    let dir = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()?.to_path_buf()
    };
    let tok = dir.join("tokenizer.json");
    tok.exists().then_some(tok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_replaces_slash() {
        assert_eq!(
            cache_key("HuggingFaceTB/SmolLM2-135M-Instruct"),
            "HuggingFaceTB--SmolLM2-135M-Instruct"
        );
    }

    #[test]
    fn select_prefers_single_safetensors() {
        let names = vec![
            "config.json".into(),
            "tokenizer.json".into(),
            "model.safetensors".into(),
            "README.md".into(),
        ];
        let selected = select_files(&names, None).unwrap();
        assert!(selected.contains(&"model.safetensors".into()));
        assert!(selected.contains(&"config.json".into()));
        assert!(!selected.iter().any(|s| s == "README.md"));
    }

    #[test]
    fn select_sharded_index_and_shards() {
        let names = vec![
            "config.json".into(),
            "model.safetensors.index.json".into(),
            "model-00001-of-00002.safetensors".into(),
            "model-00002-of-00002.safetensors".into(),
        ];
        let selected = select_files(&names, None).unwrap();
        assert!(selected.contains(&"model.safetensors.index.json".into()));
        assert!(selected.contains(&"model-00001-of-00002.safetensors".into()));
        assert!(selected.contains(&"model-00002-of-00002.safetensors".into()));
    }

    #[test]
    fn select_requires_file_when_multiple_gguf() {
        let names = vec!["a.gguf".into(), "b.gguf".into()];
        let err = select_files(&names, None).unwrap_err().to_string();
        assert!(err.contains("--file"), "{err}");
        let selected = select_files(&names, Some("b.gguf")).unwrap();
        assert!(selected.contains(&"b.gguf".into()));
    }
}
