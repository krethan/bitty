//! Axum router and request handlers for the BitLLM inference server.

use crate::api::*;
use crate::chat_template::{
    find_stop, format_chat, stop_holdback_len, template_adds_bos, ChatTemplateKind,
};
use crate::loader::{load_model, ModelLoadOptions};
use crate::metrics::Metrics;
use crate::worker::{GenerateParams, InferenceWorker, WorkerError, WorkerEvent};
use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::State,
    http::{header, StatusCode},
    response::sse::{Event, KeepAlive, Sse},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use bitllm_runtime::FinishReason;
use bitllm_tensor::Device;
use bitllm_tokenizer::BpeTokenizer;
use futures::stream::Stream;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub struct AppState {
    pub worker: InferenceWorker,
    pub tokenizer: Arc<BpeTokenizer>,
    pub metrics: Arc<Metrics>,
    pub model_name: Arc<tokio::sync::RwLock<String>>,
    pub model_source: Arc<tokio::sync::RwLock<String>>,
    pub chat_template: ChatTemplateKind,
    pub eos_token: Option<u32>,
}

pub fn create_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(handle_chat_completion))
        .route("/v1/completions", post(handle_completion))
        .route("/v1/models", get(handle_list_models))
        .route("/v1/model", get(handle_get_model).post(handle_swap_model))
        .route("/v1/ws", get(handle_ws))
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .with_state(state)
}

/// Records request count, in-flight gauge, and latency histogram. Dropping the
/// guard (end of request, or end of the wrapped stream for SSE) records the
/// duration.
struct RequestGuard {
    metrics: Arc<Metrics>,
    start: Instant,
}

impl RequestGuard {
    fn new(metrics: &Arc<Metrics>, endpoint: &str) -> Self {
        metrics.inc_requests(endpoint);
        metrics.in_flight_inc();
        Self {
            metrics: Arc::clone(metrics),
            start: Instant::now(),
        }
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.metrics.in_flight_dec();
        self.metrics
            .observe_duration(self.start.elapsed().as_secs_f64());
    }
}

/// Wraps an SSE stream so the latency guard lives until the response finishes.
struct GuardedStream {
    inner: futures::stream::BoxStream<'static, Result<Event, Infallible>>,
    _guard: RequestGuard,
}

impl Stream for GuardedStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

fn error_response(message: &str) -> ErrorResponse {
    ErrorResponse {
        error: ErrorDetail {
            message: message.to_string(),
            error_type: "server_error".to_string(),
        },
    }
}

fn service_unavailable(e: WorkerError) -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(error_response(&e.to_string())),
    )
}

fn encode_prompt(tokenizer: &BpeTokenizer, prompt: &str, add_bos: bool) -> Vec<u32> {
    tokenizer.encode_with_special(prompt, add_bos, false)
}

async fn handle_chat_completion(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let prompt = format_chat(&request.messages, state.chat_template);
    let max_tokens = resolve_max_tokens(request.max_tokens, request.max_completion_tokens);
    let stream = request.stream.unwrap_or(false);
    let include_usage = request
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let stop = request.stop.map(|s| s.into_vec()).unwrap_or_default();
    let sampler = make_sampler(
        request.top_k,
        request.top_p,
        request.temperature.unwrap_or(0.7),
        request.seed,
    );
    let tokens = encode_prompt(
        &state.tokenizer,
        &prompt,
        !template_adds_bos(state.chat_template),
    );
    let prompt_tokens = tokens.len();
    let params = GenerateParams {
        prompt_tokens: tokens,
        max_tokens,
        sampler,
        stop: stop.clone(),
        eos: state.eos_token,
    };

    if stream {
        let guard = RequestGuard::new(&state.metrics, "/v1/chat/completions");
        let event_rx = state
            .worker
            .generate_streaming_with(params)
            .await
            .map_err(service_unavailable)?;
        let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
        let model_name = state.model_name.read().await.clone();
        let created = chrono::Utc::now().timestamp();
        let sse = chat_sse_stream(
            event_rx,
            id,
            model_name,
            created,
            Arc::clone(&state.tokenizer),
            stop,
            include_usage,
            prompt_tokens,
        );
        Ok(Sse::new(GuardedStream {
            inner: sse,
            _guard: guard,
        })
        .keep_alive(KeepAlive::default())
        .into_response())
    } else {
        let _guard = RequestGuard::new(&state.metrics, "/v1/chat/completions");
        let (generated, reason) = state
            .worker
            .generate_with(params)
            .await
            .map_err(service_unavailable)?;
        let mut text = state.tokenizer.decode(&generated).unwrap_or_default();
        if let Some(idx) = find_stop(&text, &stop) {
            text.truncate(idx);
        }
        let response = ChatCompletionResponse {
            id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp(),
            model: state.model_name.read().await.clone(),
            choices: vec![Choice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: text,
                },
                finish_reason: Some(reason.as_str().to_string()),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens: generated.len(),
                total_tokens: prompt_tokens + generated.len(),
            },
        };
        Ok(Json(response).into_response())
    }
}

async fn handle_completion(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CompletionRequest>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let max_tokens = request.max_tokens.unwrap_or(256);
    let stream = request.stream.unwrap_or(false);
    let include_usage = request
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let stop = request.stop.map(|s| s.into_vec()).unwrap_or_default();
    let sampler = make_sampler(
        request.top_k,
        request.top_p,
        request.temperature.unwrap_or(0.7),
        request.seed,
    );
    let tokens = encode_prompt(&state.tokenizer, &request.prompt, true);
    let prompt_tokens = tokens.len();
    let params = GenerateParams {
        prompt_tokens: tokens,
        max_tokens,
        sampler,
        stop: stop.clone(),
        eos: state.eos_token,
    };

    if stream {
        let guard = RequestGuard::new(&state.metrics, "/v1/completions");
        let event_rx = state
            .worker
            .generate_streaming_with(params)
            .await
            .map_err(service_unavailable)?;
        let id = format!("cmpl-{}", uuid::Uuid::new_v4());
        let model_name = state.model_name.read().await.clone();
        let created = chrono::Utc::now().timestamp();
        let sse = completion_sse_stream(
            event_rx,
            id,
            model_name,
            created,
            Arc::clone(&state.tokenizer),
            stop,
            include_usage,
            prompt_tokens,
        );
        Ok(Sse::new(GuardedStream {
            inner: sse,
            _guard: guard,
        })
        .keep_alive(KeepAlive::default())
        .into_response())
    } else {
        let _guard = RequestGuard::new(&state.metrics, "/v1/completions");
        let (generated, reason) = state
            .worker
            .generate_with(params)
            .await
            .map_err(service_unavailable)?;
        let mut text = state.tokenizer.decode(&generated).unwrap_or_default();
        if let Some(idx) = find_stop(&text, &stop) {
            text.truncate(idx);
        }
        let response = CompletionResponse {
            id: format!("cmpl-{}", uuid::Uuid::new_v4()),
            object: "text_completion".to_string(),
            created: chrono::Utc::now().timestamp(),
            model: state.model_name.read().await.clone(),
            choices: vec![CompletionChoice {
                index: 0,
                text,
                finish_reason: Some(reason.as_str().to_string()),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens: generated.len(),
                total_tokens: prompt_tokens + generated.len(),
            },
        };
        Ok(Json(response).into_response())
    }
}

#[allow(clippy::too_many_arguments)]
fn chat_sse_stream(
    event_rx: mpsc::Receiver<WorkerEvent>,
    id: String,
    model: String,
    created: i64,
    tokenizer: Arc<BpeTokenizer>,
    stop: Vec<String>,
    include_usage: bool,
    prompt_tokens: usize,
) -> futures::stream::BoxStream<'static, Result<Event, Infallible>> {
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
    tokio::spawn(async move {
        let role = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant".to_string()),
                    content: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if send_json(&tx, &role).await.is_err() {
            return;
        }

        let mut event_rx = event_rx;
        let mut generated: Vec<u32> = Vec::new();
        let mut emitted = String::new();
        let mut finish = FinishReason::Stop;
        while let Some(ev) = event_rx.recv().await {
            match ev {
                WorkerEvent::Token(t) => {
                    generated.push(t);
                    let text = tokenizer.decode(&generated).unwrap_or_default();
                    if let Some(idx) = find_stop(&text, &stop) {
                        let visible = text[..idx].to_string();
                        if visible.len() > emitted.len() {
                            let delta = visible[emitted.len()..].to_string();
                            let _ = send_chat_delta(&tx, &id, &model, created, &delta).await;
                        }
                        finish = FinishReason::Stop;
                        break;
                    }
                    let hold = stop_holdback_len(&text, &stop);
                    let visible_end = text.len().saturating_sub(hold);
                    if visible_end > emitted.len() {
                        let delta = text[emitted.len()..visible_end].to_string();
                        emitted.push_str(&delta);
                        if send_chat_delta(&tx, &id, &model, created, &delta)
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                WorkerEvent::Finished {
                    tokens,
                    finish_reason,
                    ..
                } => {
                    generated = tokens;
                    finish = finish_reason;
                    let mut text = tokenizer.decode(&generated).unwrap_or_default();
                    if let Some(idx) = find_stop(&text, &stop) {
                        text.truncate(idx);
                        finish = FinishReason::Stop;
                    }
                    if text.len() > emitted.len() {
                        let delta = text[emitted.len()..].to_string();
                        let _ = send_chat_delta(&tx, &id, &model, created, &delta).await;
                    }
                    break;
                }
            }
        }

        let final_chunk = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                },
                finish_reason: Some(finish.as_str().to_string()),
            }],
            usage: None,
        };
        if send_json(&tx, &final_chunk).await.is_err() {
            return;
        }
        if include_usage {
            let usage_chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model.clone(),
                choices: vec![],
                usage: Some(Usage {
                    prompt_tokens,
                    completion_tokens: generated.len(),
                    total_tokens: prompt_tokens + generated.len(),
                }),
            };
            if send_json(&tx, &usage_chunk).await.is_err() {
                return;
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });
    Box::pin(ReceiverStream::new(rx))
}

#[allow(clippy::too_many_arguments)]
fn completion_sse_stream(
    event_rx: mpsc::Receiver<WorkerEvent>,
    id: String,
    model: String,
    created: i64,
    tokenizer: Arc<BpeTokenizer>,
    stop: Vec<String>,
    include_usage: bool,
    prompt_tokens: usize,
) -> futures::stream::BoxStream<'static, Result<Event, Infallible>> {
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
    tokio::spawn(async move {
        let mut event_rx = event_rx;
        let mut generated: Vec<u32> = Vec::new();
        let mut emitted = String::new();
        let mut finish = FinishReason::Stop;
        while let Some(ev) = event_rx.recv().await {
            match ev {
                WorkerEvent::Token(t) => {
                    generated.push(t);
                    let text = tokenizer.decode(&generated).unwrap_or_default();
                    if let Some(idx) = find_stop(&text, &stop) {
                        let visible = text[..idx].to_string();
                        if visible.len() > emitted.len() {
                            let delta = visible[emitted.len()..].to_string();
                            let _ = send_completion_delta(&tx, &id, &model, created, &delta).await;
                        }
                        finish = FinishReason::Stop;
                        break;
                    }
                    let hold = stop_holdback_len(&text, &stop);
                    let visible_end = text.len().saturating_sub(hold);
                    if visible_end > emitted.len() {
                        let delta = text[emitted.len()..visible_end].to_string();
                        emitted.push_str(&delta);
                        if send_completion_delta(&tx, &id, &model, created, &delta)
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                WorkerEvent::Finished {
                    tokens,
                    finish_reason,
                    ..
                } => {
                    generated = tokens;
                    finish = finish_reason;
                    let mut text = tokenizer.decode(&generated).unwrap_or_default();
                    if let Some(idx) = find_stop(&text, &stop) {
                        text.truncate(idx);
                        finish = FinishReason::Stop;
                    }
                    if text.len() > emitted.len() {
                        let delta = text[emitted.len()..].to_string();
                        let _ = send_completion_delta(&tx, &id, &model, created, &delta).await;
                    }
                    break;
                }
            }
        }

        let final_chunk = CompletionChunk {
            id: id.clone(),
            object: "text_completion".to_string(),
            created,
            model: model.clone(),
            choices: vec![CompletionChunkChoice {
                index: 0,
                text: String::new(),
                finish_reason: Some(finish.as_str().to_string()),
            }],
            usage: None,
        };
        if send_json(&tx, &final_chunk).await.is_err() {
            return;
        }
        if include_usage {
            let usage_chunk = CompletionChunk {
                id: id.clone(),
                object: "text_completion".to_string(),
                created,
                model: model.clone(),
                choices: vec![],
                usage: Some(Usage {
                    prompt_tokens,
                    completion_tokens: generated.len(),
                    total_tokens: prompt_tokens + generated.len(),
                }),
            };
            if send_json(&tx, &usage_chunk).await.is_err() {
                return;
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });
    Box::pin(ReceiverStream::new(rx))
}

async fn send_chat_delta(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    id: &str,
    model: &str,
    created: i64,
    delta: &str,
) -> Result<(), ()> {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta {
                role: None,
                content: Some(delta.to_string()),
            },
            finish_reason: None,
        }],
        usage: None,
    };
    send_json(tx, &chunk).await
}

async fn send_completion_delta(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    id: &str,
    model: &str,
    created: i64,
    delta: &str,
) -> Result<(), ()> {
    let chunk = CompletionChunk {
        id: id.to_string(),
        object: "text_completion".to_string(),
        created,
        model: model.to_string(),
        choices: vec![CompletionChunkChoice {
            index: 0,
            text: delta.to_string(),
            finish_reason: None,
        }],
        usage: None,
    };
    send_json(tx, &chunk).await
}

async fn send_json<T: serde::Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    value: &T,
) -> Result<(), ()> {
    let data = serde_json::to_string(value).map_err(|_| ())?;
    tx.send(Ok(Event::default().data(data)))
        .await
        .map_err(|_| ())
}

async fn handle_list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_name.read().await.clone(),
            "object": "model",
            "created": chrono::Utc::now().timestamp(),
            "owned_by": "bitllm"
        }]
    }))
}

async fn handle_get_model(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "model",
        "id": state.model_name.read().await.clone(),
        "source": state.model_source.read().await.clone(),
        "owned_by": "bitllm"
    }))
}

/// Hot-swap the inference model. The new weights are loaded off the async
/// runtime, then the worker replaces its model between requests and acks.
async fn handle_swap_model(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ModelSwapRequest>,
) -> Result<Json<Value>, (StatusCode, Json<ErrorResponse>)> {
    let has_source = request.model.is_some()
        || request.gguf.is_some()
        || request.safetensors.is_some()
        || request.config.is_some();
    if !has_source {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(error_response(
                "model swap requires model, gguf, safetensors, or config",
            )),
        ));
    }

    let opts = ModelLoadOptions {
        model: request.model.clone(),
        gguf: request.gguf.clone(),
        safetensors: request.safetensors.clone(),
        config_json: request.config_json.clone(),
        config: request.config.clone().unwrap_or_else(|| "tiny".to_string()),
        quantize: request.quantize.clone(),
        quant_group_size: request.quant_group_size,
        quant_a8: request.quant_a8,
        quant_bitnet: request.quant_bitnet,
        quant_zero_threshold: request.quant_zero_threshold,
        quant_outlier_frac: request.quant_outlier_frac,
        latent: request.latent.clone(),
        kv_cache: request.kv_cache.clone(),
        embed_dtype: request.embed_dtype.clone(),
        lm_head_dtype: request.lm_head_dtype.clone(),
        lm_head_quant: None,
        mmap: request.mmap.unwrap_or(true),
        device: Device::Cpu,
    };

    let (model, name, source) = tokio::task::spawn_blocking(move || {
        let loaded = load_model(&opts)?;
        anyhow::Ok((loaded.model, loaded.name, loaded.source))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(error_response(&format!("model swap task failed: {}", e))),
        )
    })?
    .map_err(|e: anyhow::Error| {
        (
            StatusCode::BAD_REQUEST,
            Json(error_response(&format!("model load failed: {}", e))),
        )
    })?;

    state
        .worker
        .swap(model)
        .await
        .map_err(service_unavailable)?;

    let final_name = request.name.unwrap_or_else(|| name.clone());
    *state.model_name.write().await = final_name.clone();
    *state.model_source.write().await = source.clone();

    log::info!("Model hot-swapped: {} ({})", final_name, source);
    Ok(Json(json!({
        "status": "ok",
        "model": final_name,
        "source": source,
    })))
}

/// WebSocket streaming endpoint. The client sends one JSON frame
/// (`WsRequest`) and receives `{"type":"token","text":...}` frames followed by
/// a `{"type":"done",...}` or `{"type":"error",...}` frame.
async fn handle_ws(ws: WebSocketUpgrade, State(state): State<Arc<AppState>>) -> Response {
    ws.on_upgrade(move |socket| handle_ws_session(socket, state))
}

async fn handle_ws_session(mut socket: WebSocket, state: Arc<AppState>) {
    let _guard = RequestGuard::new(&state.metrics, "/v1/ws");

    let request: WsRequest = loop {
        match socket.recv().await {
            Some(Ok(Message::Text(txt))) => match serde_json::from_str(&txt) {
                Ok(req) => break req,
                Err(e) => {
                    let _ = send_ws_frame(&mut socket, "error", &format!("invalid request: {}", e))
                        .await;
                    return;
                }
            },
            Some(Ok(Message::Close(_))) => return,
            Some(Ok(_)) => continue,
            Some(Err(e)) => {
                log::warn!("WebSocket receive error: {}", e);
                return;
            }
            None => return,
        }
    };

    let prompt = match (&request.prompt, &request.messages) {
        (Some(p), _) => p.clone(),
        (None, Some(messages)) => format_chat(messages, state.chat_template),
        (None, None) => {
            let _ = send_ws_frame(&mut socket, "error", "expected `prompt` or `messages`").await;
            return;
        }
    };
    let max_tokens = request.max_tokens.unwrap_or(256);
    let temperature = request.temperature.unwrap_or(0.7);
    let sampler = make_sampler(request.top_k, None, temperature, None);
    let tokens = encode_prompt(&state.tokenizer, &prompt, true);

    let token_rx = match state
        .worker
        .generate_streaming(tokens.clone(), max_tokens, sampler)
        .await
    {
        Ok(rx) => rx,
        Err(e) => {
            let _ = send_ws_frame(&mut socket, "error", &e.to_string()).await;
            return;
        }
    };

    let tokenizer = Arc::clone(&state.tokenizer);
    let mut emitted = 0usize;
    let mut token_rx = token_rx;
    while let Some(token) = token_rx.recv().await {
        emitted += 1;
        let text = tokenizer.decode(&[token]).unwrap_or_default();
        if send_ws_frame(&mut socket, "token", &text).await.is_err() {
            return;
        }
    }

    let done = json!({
        "type": "done",
        "finish_reason": "stop",
        "usage": {
            "prompt_tokens": tokens.len(),
            "completion_tokens": emitted,
        }
    });
    let _ = socket.send(Message::Text(done.to_string())).await;
}

async fn send_ws_frame(socket: &mut WebSocket, kind: &str, text: &str) -> Result<(), ()> {
    let frame = json!({ "type": kind, "text": text });
    socket
        .send(Message::Text(frame.to_string()))
        .await
        .map_err(|_| ())
}

async fn handle_health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let scheduler = state.worker.scheduler_metrics();
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "queue_depth": state.worker.queue_depth(),
        "prefix_cache": state.metrics.prefix_cache_health(),
        "continuous_batching": state.metrics.continuous_batching_health(&scheduler),
        "speculative": state.metrics.speculative_health(),
        "chat_template": state.chat_template.as_str(),
    }))
}

async fn handle_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = state.metrics.render();
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

fn make_sampler(
    top_k: Option<usize>,
    top_p: Option<f32>,
    temperature: f32,
    seed: Option<u64>,
) -> bitllm_runtime::Sampler {
    let mut sampler = if let Some(k) = top_k {
        bitllm_runtime::Sampler::top_k(k, temperature)
    } else if let Some(p) = top_p {
        bitllm_runtime::Sampler::top_p(p, temperature)
    } else if temperature <= 0.0 {
        bitllm_runtime::Sampler::greedy()
    } else {
        bitllm_runtime::Sampler::temperature(temperature)
    };
    if let Some(seed) = seed {
        sampler = sampler.with_seed(seed);
    }
    sampler
}
