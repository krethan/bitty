use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<usize>,
    pub top_k: Option<usize>,
    pub stream: Option<bool>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<usize>,
    pub top_k: Option<usize>,
    pub stream: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub owned_by: String,
    pub architecture: String,
    pub quantization: String,
}

/// Body of `POST /v1/model` (hot swap). At least one source must be present.
#[derive(Debug, Deserialize)]
pub struct ModelSwapRequest {
    /// Packed quantized checkpoint, GGUF, or SafeTensors path (auto-detected).
    #[serde(default)]
    pub model: Option<String>,
    /// Path to a GGUF model file.
    pub gguf: Option<String>,
    /// Path to a SafeTensors model file.
    pub safetensors: Option<String>,
    /// `config.json` path (used when loading SafeTensors).
    pub config_json: Option<String>,
    /// Built-in config name: `"tiny"` or `"small"`.
    pub config: Option<String>,
    /// Optional on-load weight quantization: `"ternary"`, `"q4"`, or `"binary"`.
    pub quantize: Option<String>,
    #[serde(default)]
    pub quant_group_size: Option<usize>,
    #[serde(default)]
    pub quant_a8: Option<bool>,
    #[serde(default)]
    pub quant_bitnet: bool,
    #[serde(default)]
    pub quant_zero_threshold: Option<f32>,
    #[serde(default)]
    pub quant_outlier_frac: Option<f64>,
    /// Optional QAT latent checkpoint restored before quantization.
    #[serde(default)]
    pub latent: Option<String>,
    /// KV-cache storage: `"fp32"` (default) or `"q8"`.
    #[serde(default)]
    pub kv_cache: Option<String>,
    /// Token embedding dtype after on-load quantization: `"fp32"`, `"f16"`, or `"q8"`.
    #[serde(default)]
    pub embed_dtype: Option<String>,
    /// Untied `lm_head` dtype. Defaults to `embed_dtype` when omitted.
    #[serde(default)]
    pub lm_head_dtype: Option<String>,
    /// Memory-map packed `.bittyq` files. Defaults to true when omitted.
    #[serde(default)]
    pub mmap: Option<bool>,
    /// Optional new model id reported by `/v1/models`.
    pub name: Option<String>,
}

/// First frame of the WebSocket streaming protocol: a prompt plus sampling
/// options (mirrors the OpenAI-compatible REST endpoints).
#[derive(Debug, Deserialize)]
pub struct WsRequest {
    pub prompt: Option<String>,
    pub messages: Option<Vec<ChatMessage>>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<usize>,
    pub top_k: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: usize,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Delta {
    pub role: Option<String>,
    pub content: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChunkChoice>,
}

#[derive(Debug, Serialize)]
pub struct CompletionChunkChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: Option<String>,
}
